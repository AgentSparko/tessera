//! Pipelined CUDA BF16/F16 Tensor-Core convolution over gathered neighbours.

use tessera_device::epilogue::{
    self, EPI_ADD, EPI_BIAS, EPI_BIAS_ADD, EPI_BIAS_BF16, EPI_BIAS_SILU, EPI_MUL,
    EPI_ROW_SCALE_ADD, EPI_SIGMOID, EPI_SILU, has_bias2, has_other,
};
use tessera_graph::{Act, Op, Order, Stage};
use tessera_linear::io::{THREADS, cuda_needs, epi_accepts, push_epi_reads_sized};
use tessera_linear::{Epi, MmDims, match_cuda_scaled_site};
use tessera_lower::form::{F16_FORM, Load as Stored};
use tessera_lower::module::Target;
use tessera_lower::sites::Near;
use tessera_lower::{Arg, Draft, Kernel, Launch, Load, Needs, Shape, Step, T, Term, Tree};

tessera_registry::knob_table! {
    kernel "fast_mm_bf16_near" as NearTune;
    min_blocks = 2, knob 1..=8;
    min_blocks = 1, chip "sm_75";
    swizzle = 8, knob 1..=64;
    store_cs = 1, knob 0..=1;
    min_n = 1, knob 1..=512;
    min_m = 1, knob 1..=4096;
    tile_64_max_n = 0, knob 0..=512;
    tile_64_max_n = 64, chip "sm_75";
}

const SMEM_128: usize = 48 * 1024;
const SMEM_64: usize = 64 * 68 * 4;
const MAX_MN: usize = (u32::MAX as usize) - 128;
const MAX_K: usize = (u32::MAX as usize) - 32;
const NEAR_BF16: &str = include_str!("near.cu");

tessera_device::device_module!(
    near_bf16_src,
    near_bf16_with = Cuda("near_bf16.kernel", NEAR_BF16, &[])
);

fn fmt_name(code: u8) -> &'static str {
    match code {
        1 => "bf16",
        2 => "f16",
        _ => "f32",
    }
}

fn fmt_code(name: &str) -> Option<u8> {
    match name {
        "f32" => Some(0),
        "bf16" => Some(1),
        "f16" => Some(2),
        _ => None,
    }
}

/// Pipelined half Tensor-Core near conv, 128x128 or 64x64 per block.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.w_f16 { "fast_mm_f16_near" } else { "fast_mm_bf16_near" },
    sizes = [self.dims[0], self.dims[1], self.dims[2]],
    work = self.dims[0] * self.dims[1] * self.dims[2],
    accepts = near_accepts,
    emits = form.name() == fmt_name(self.fmts[1]),
    needs = Needs {
        fp16_tile: true,
        bf16_tile: false,
        ..cuda_needs(near_smem(self))
    },
    order = Order::PerConfig,
    source = near_source(self),
    launches = near_launches,
    shape = near_shape(self),
    load = near_load,
    load_key = tessera_lower::load_key((
        self.dims, self.pre_pixels, self.mode, self.w_f16, self.tile64, self.k_unaligned,
        self.store_cs, self.fmts, self.cfg,
    )),
    unproven,
)]
struct FastMmNear {
    dims: [usize; 7],
    pre_pixels: usize,
    mode: u32,
    w_f16: bool,
    tile64: bool,
    k_unaligned: bool,
    store_cs: bool,
    /// `[x_fmt, y_fmt, o_fmt]`: 0=f32, 1=bf16, 2=f16.
    fmts: [u8; 3],
    cfg: [usize; 2],
}

fn near_smem(k: &FastMmNear) -> usize {
    if k.tile64 { SMEM_64 } else { SMEM_128 }
}

fn near_shape(k: &FastMmNear) -> Shape {
    let tile = if k.tile64 { 64 } else { 128 };
    Shape::grid(
        (k.dims[1].div_ceil(tile), k.dims[0].div_ceil(tile)),
        THREADS,
    )
}

fn near_accepts(k: &FastMmNear, input: usize, form: &dyn Stored) -> bool {
    let x_want = fmt_name(k.fmts[0]);
    let w_want = if k.w_f16 { F16_FORM.name() } else { "bf16" };
    let epi_base = 3 + usize::from(k.pre_pixels > 0);
    match input {
        0 => form.name() == x_want,
        1 => form.name() == w_want,
        2 => !form.narrow(),
        3 if k.pre_pixels > 0 => form.name() == x_want,
        i if i == epi_base && has_other(k.mode) && k.fmts[2] == 2 => form.name() == "f16",
        _ => epi_accepts(k.mode, input, epi_base, k.fmts[2] == 1, form),
    }
}

fn near_source(k: &FastMmNear) -> tessera_lower::Source {
    let mut defs = vec![
        ("MM_NEAR_BLK", k.cfg[0]),
        ("MM_NEAR_SWIZZLE", k.cfg[1]),
        ("MM_NEAR_STORE_CS", usize::from(k.store_cs)),
    ];
    let opt = [
        (k.w_f16, "W_F16"),
        (k.fmts[0] == 1, "X_BF16"),
        (k.fmts[0] == 2, "X_F16"),
        (k.fmts[1] == 1, "Y_BF16"),
        (k.fmts[1] == 2, "Y_F16"),
        (k.fmts[2] == 1, "O_BF16"),
        (k.fmts[2] == 2, "O_F16"),
        (k.pre_pixels > 0, "HAS_PRE"),
        (k.k_unaligned, "K_UNALIGNED"),
    ];
    defs.extend(opt.into_iter().filter(|(on, _)| *on).map(|(_, s)| (s, 1)));
    let entry = if k.tile64 {
        "tessera_mm_near_64x64"
    } else {
        "tessera_mm_bf128x128_near"
    };
    near_bf16_with(entry, defs)
}

fn near_load(k: &FastMmNear, _: usize) -> Option<Load> {
    let [m, n, kk, pixels, in_pixels, cin, taps] = k.dims;
    let x_elem = if k.fmts[0] == 0 { 4 } else { 2 };
    let y_elem = if k.fmts[1] == 0 { 4 } else { 2 };
    let o_elem = if k.fmts[2] == 0 { 4.0 } else { 2.0 };
    let tile = if k.tile64 { 64 } else { 128 };
    let mut reads = vec![
        (2 * n * kk) as f64,
        (x_elem * (m / pixels) * (in_pixels - k.pre_pixels) * cin) as f64,
        (4 * pixels * taps) as f64,
    ];
    if k.pre_pixels > 0 {
        reads.push((x_elem * (m / pixels) * k.pre_pixels * cin) as f64);
    }
    push_epi_reads_sized(&mut reads, k.mode, o_elem, m, n);
    let mut load = Load {
        threads: n.div_ceil(tile) * m.div_ceil(tile) * THREADS,
        group: THREADS,
        trips: kk.div_ceil(32) as f64,
        reads,
        written: (y_elem * m * n) as f64,
        flight: 1024.0,
        ..Load::default()
    };
    let t = &mut load.trip;
    let flops = if k.tile64 { 1024.0 } else { 4096.0 };
    (t.fresh, t.bf16_flops, t.loads, t.width) = (1.0, flops, 4.0, 16.0);
    Some(load)
}

fn near_launches(k: &FastMmNear, step: &Step) -> Vec<Launch> {
    let epi_base = 3 + usize::from(k.pre_pixels > 0);
    let pick = |ok, i| step.read(if ok { i } else { 0 });
    let mut args = vec![step.read(0), step.read(1), step.read(2)];
    if k.pre_pixels > 0 {
        args.push(step.read(3));
    }
    args.extend([
        pick(has_other(k.mode), epi_base),
        pick(has_bias2(k.mode), epi_base + 1),
        step.out(),
    ]);
    args.extend(k.dims.map(Arg::count));
    if k.pre_pixels > 0 {
        args.push(Arg::count(k.pre_pixels));
    }
    args.push(Arg::value(&k.mode));
    vec![Launch {
        args,
        shape: near_shape(k),
    }]
}

struct NearSite {
    nodes: [T; 3],
    pre: Option<(T, usize)>,
    dims: [usize; 7],
    w_f16: bool,
    x_fmt: u8,
}

impl MmDims for NearSite {
    fn dims(&self) -> (usize, usize) {
        (self.dims[0], self.dims[1])
    }
}

fn build_site(tree: &Tree, mat: T, allow_f16_io: bool) -> Option<NearSite> {
    let node = tree.node(mat);
    if node.term != Term::Op(Op::Matmul) {
        return None;
    }
    let [x, w] = node.args[..] else {
        return None;
    };
    let [n, k] = tree.node(w).shape[..] else {
        return None;
    };
    if n == 0 || k == 0 || !tree.leaf(w) {
        return None;
    }
    let elems = tree.elements(x);
    if !elems.is_multiple_of(k) {
        return None;
    }
    let m = elems / k;
    let w_f16 = match tree.node(w).form.name() {
        "bf16" => false,
        "f16" => true,
        _ => return None,
    };
    let y_fmt = fmt_code(node.form.name())?;
    if y_fmt == 2 && !allow_f16_io {
        return None;
    }
    if (!w_f16 && m < 2) || m > MAX_MN || n > MAX_MN || k > MAX_K {
        return None;
    }
    let near: Near = tree.site(x)?;
    let x_fmt = fmt_code(tree.node(near.src).form.name())?;
    let x_ok = matches!((w_f16, x_fmt), (true, 0 | 2) | (false, 0 | 1));
    let ok_dims = [near.pixels, near.in_pixels, near.cin, near.taps]
        .into_iter()
        .all(|v| v > 0 && u32::try_from(v).is_ok());
    if !ok_dims
        || !x_ok
        || k != near.taps * near.cin
        || m.checked_mul(n).is_none()
        || tree.elements(mat) != m * n
    {
        return None;
    }
    let target = Target {
        rows: m as u64,
        chip: &tree.chip,
    };
    let tune = NearTune::at(&tree.knobs, target);
    if m < tune.min_m() || n < tune.min_n() {
        return None;
    }
    let (src, pre) = match near.peel_concat(tree) {
        Some((p, body, pp)) if u32::try_from(pp).is_ok() => (body, Some((p, pp))),
        _ => (near.src, None),
    };
    Some(NearSite {
        nodes: [src, w, near.ids],
        pre,
        dims: [m, n, k, near.pixels, near.in_pixels, near.cin, near.taps],
        w_f16,
        x_fmt,
    })
}

fn near_site(tree: &Tree, mat: T) -> Option<NearSite> {
    build_site(tree, mat, false)
}

type F16Hit = (NearSite, u32, Option<T>, Option<T>, u8);

/// Matches f16-output near conv with fused epilogue.
fn match_f16_site(tree: &Tree, at: T) -> Option<F16Hit> {
    let out = tree.node(at);
    if out.form.name() != "f16" {
        return None;
    }
    match out.term {
        Term::Op(Op::Matmul) => {
            let s = build_site(tree, at, true)?;
            s.w_f16.then_some((s, 0, None, None, 0))
        }
        Term::Stage(Stage::Act(act @ (Act::Silu | Act::Sigmoid))) => {
            let arg = *out.args.first()?;
            if tree.root(arg) {
                return None;
            }
            if let Some(s) = build_site(tree, arg, true).filter(|s| s.w_f16) {
                let code = if act == Act::Silu {
                    EPI_SILU
                } else {
                    EPI_SIGMOID
                };
                return Some((s, code, None, None, 0));
            }
            if act != Act::Silu || tree.node(arg).term != Term::Stage(Stage::Add) {
                return None;
            }
            let [a, b] = tree.node(arg).args[..] else {
                return None;
            };
            for (mat, bias) in [(a, b), (b, a)] {
                if mat == bias || tree.root(mat) {
                    continue;
                }
                let Some(s) = build_site(tree, mat, true).filter(|s| s.w_f16) else {
                    continue;
                };
                let n = s.dims[1];
                let bn = tree.node(bias);
                if tree.elements(bias) == n
                    && bn.shape.last() == Some(&n)
                    && let Some(bf) = fmt_code(bn.form.name())
                {
                    let flag = if bf == 1 { EPI_BIAS_BF16 } else { 0 };
                    return Some((s, EPI_BIAS_SILU | flag, Some(bias), None, bf));
                }
            }
            None
        }
        Term::Stage(Stage::Add | Stage::Mul) => {
            let is_mul = out.term == Term::Stage(Stage::Mul);
            let [a, b] = out.args[..] else {
                return None;
            };
            for (cand, rhs) in [(a, b), (b, a)] {
                if cand == rhs || tree.root(cand) {
                    continue;
                }
                if let Some(s) = build_site(tree, cand, true).filter(|s| s.w_f16) {
                    let [m, n, ..] = s.dims;
                    let rn = tree.node(rhs);
                    let rf = fmt_code(rn.form.name())?;
                    if tree.elements(rhs) == m * n && rn.shape == out.shape {
                        let code = if is_mul { EPI_MUL } else { EPI_ADD };
                        return Some((s, code, Some(rhs), None, rf));
                    }
                    if !is_mul && tree.elements(rhs) == n && rn.shape.last() == Some(&n) {
                        let flag = if rf == 1 { EPI_BIAS_BF16 } else { 0 };
                        return Some((s, EPI_BIAS | flag, Some(rhs), None, rf));
                    }
                    continue;
                }
                if is_mul || tree.node(cand).term != Term::Stage(Stage::Add) {
                    continue;
                }
                let rn = tree.node(rhs);
                let Some(rf) = fmt_code(rn.form.name()) else {
                    continue;
                };
                let [ia, ib] = tree.node(cand).args[..] else {
                    continue;
                };
                for (mat, bias) in [(ia, ib), (ib, ia)] {
                    if mat == bias || tree.root(mat) {
                        continue;
                    }
                    let Some(s) = build_site(tree, mat, true).filter(|s| s.w_f16) else {
                        continue;
                    };
                    let [m, n, ..] = s.dims;
                    let bn = tree.node(bias);
                    let bf = fmt_code(bn.form.name());
                    if tree.elements(rhs) == m * n
                        && rn.shape == out.shape
                        && tree.elements(bias) == n
                        && bn.shape.last() == Some(&n)
                        && matches!(bf, Some(0 | 1))
                    {
                        let flag = if bf == Some(1) { EPI_BIAS_BF16 } else { 0 };
                        return Some((s, EPI_BIAS_ADD | flag, Some(rhs), Some(bias), rf));
                    }
                }
            }
            None
        }
        _ => None,
    }
}

fn draft_near(
    tree: &Tree,
    site: NearSite,
    mode: u32,
    other: Option<T>,
    bias2: Option<T>,
    fmts: [u8; 3],
) -> Vec<Draft> {
    let target = Target {
        rows: site.dims[0] as u64,
        chip: &tree.chip,
    };
    let tune = NearTune::at(&tree.knobs, target);
    let [_, n, _, _, _, cin, _] = site.dims;
    let k_unaligned = !cin.is_multiple_of(32);
    let tile64 = k_unaligned || n < 64 || !n.is_multiple_of(16) || n <= tune.tile_64_max_n();
    let pre_pixels = site.pre.map_or(0, |(_, pp)| pp);
    let mm = FastMmNear {
        dims: site.dims,
        pre_pixels,
        mode,
        w_f16: site.w_f16,
        tile64,
        k_unaligned,
        store_cs: tune.store_cs() != 0,
        fmts,
        cfg: [tune.min_blocks(), tune.swizzle()],
    };
    let reads = site
        .nodes
        .into_iter()
        .chain(site.pre.map(|(p, _)| p))
        .chain(other)
        .chain(bias2);
    vec![Draft::new(mm, reads, site.dims[0] * site.dims[1])]
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if let Some((site, mode, other, bias2, o_fmt)) = match_f16_site(tree, at) {
        let fmts = [site.x_fmt, 2, o_fmt];
        return Some(draft_near(tree, site, mode, other, bias2, fmts));
    }
    let (site, epi): (NearSite, Epi) = match_cuda_scaled_site(tree, at, near_site)?;
    if epilogue::code(epi.mode) == EPI_ROW_SCALE_ADD {
        return None;
    }
    let fmts = [site.x_fmt, u8::from(epi.y_bf16), u8::from(epi.o_bf16)];
    Some(draft_near(tree, site, epi.mode, epi.other, epi.bias2, fmts))
}

tessera_device::cuda_rule!("fast_mm_near", propose);
