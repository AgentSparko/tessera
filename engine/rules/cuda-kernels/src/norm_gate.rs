//! Fused CUDA/ROCm RMSNorm with output activation gate.

use crate::kit::{flag_bf16, flag_bytes, form_bf16, kernel_file, plan_target, with_cuda_define};
use tessera_device::{Backend, cuda_prefixed, cuda_rule, needs, rocm_rule};
use tessera_graph::{Order, Stage};
use tessera_lower::form::{Load as Stored, plain, writable};
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Ops, Read, Shape, Source, Step, T, Term, Tree,
    load_key,
};

tessera_device::device_module!(
    rocm_text = Rocm("norm_gate.kernel", include_str!("norm_gate.cu"), &[])
);

tessera_lower::knob_table! {
    kernel "norm_gate_rocm" as RocmTune;
    small_row_limit = SMALL_ROW_LIMIT, knob 0..=4096;
    waves_per_eu, knob 1..=16, unset;
}

const WARP_LANES: usize = 32;
pub(crate) const SMALL_ROW_LIMIT: usize = 256;
pub(crate) const MAX_ROWS: usize = (u32::MAX as usize) - 4;
pub(crate) const MAX_WIDTH: usize = (u32::MAX as usize) - 128;

fn flag_slot(flags: u8) -> usize {
    match flags {
        0b0000 => 0,
        0b0010 => 1,
        0b1111 => 2,
        _ => 3,
    }
}

fn pick_entry(warps: usize, flags: u8) -> &'static str {
    const E: [[&str; 4]; 2] = [
        ["ng_w1_f32", "ng_w1_wbf16", "ng_w1_bf16", "ng_w1_mixed"],
        ["ng_w4_f32", "ng_w4_wbf16", "ng_w4_bf16", "ng_w4_mixed"],
    ];
    E[usize::from(warps != 1)][flag_slot(flags)]
}

fn kernel_name(rocm: bool, flags: u8) -> &'static str {
    const N: [[&str; 4]; 2] = [
        [
            "norm_gate_cuda",
            "norm_gate_cuda_wbf16",
            "norm_gate_cuda_bf16",
            "norm_gate_cuda_mixed",
        ],
        [
            "norm_gate_rocm",
            "norm_gate_rocm_wbf16",
            "norm_gate_rocm_bf16",
            "norm_gate_rocm_mixed",
        ],
    ];
    N[usize::from(rocm)][flag_slot(flags)]
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = kernel_name(self.rocm, self.flags),
    sizes = [self.rows, self.width, usize::from(self.silu)],
    work = self.rows * self.width,
    guess = GUESS * 0.2,
    order = Order::PerConfig,
    needs = if self.rocm { needs(Backend::Rocm, 0, self.warps * WARP_LANES) } else { PORT.module.needs(0, self.warps * WARP_LANES) },
    accepts = input < 3 && form_bf16(form) == Some(flag_bf16(self.flags, input as u8)),
    emits = form_bf16(form) == Some(flag_bf16(self.flags, 3)),
    source = ng_source(self),
    launches = ng_launches,
    shape = Shape::grid((self.rows.div_ceil(self.warps), 1), self.warps * WARP_LANES),
    load = ng_load,
    load_key = load_key((self.rows, self.width, self.warps, self.silu, self.flags, self.tune, self.rocm, self.rocm_waves)),
    row_slice = (rows, 1, 1, 5, 0, 0), stream_io = (if self.width == 128 { 5 } else { 4 }, 0),
)]
struct NormGateCuda {
    rows: usize,
    width: usize,
    warps: usize,
    eps: f32,
    silu: bool,
    /// Bitmask: bit0=x, bit1=w, bit2=z, bit3=out BF16 flags.
    flags: u8,
    tune: Option<base::Tune>,
    rocm: bool,
    rocm_waves: Option<usize>,
}

fn slot_tier(width: usize, step: usize) -> usize {
    let n = width.div_ceil(step).next_power_of_two();
    if n <= 8 { n } else { 0 }
}

fn ng_slots(width: usize, flags: u8) -> usize {
    let step = if flags == 0b1111 && width.is_multiple_of(8) {
        256
    } else {
        128
    };
    usize::from(width > 128) * slot_tier(width, step)
}

fn ng_source(k: &NormGateCuda) -> Source {
    let entry = pick_entry(k.warps, k.flags);
    match k.tune {
        Some(t) => with_cuda_define(
            PORT.source(t, entry),
            "NG_SLOTS",
            ng_slots(k.width, k.flags),
        ),
        None => Source::rocm(
            cuda_prefixed(rocm_text(), k.rocm_waves.map(|v| ("NG_WAVES", v))),
            entry,
        ),
    }
}

fn ng_load(k: &NormGateCuda, _: usize) -> Option<Load> {
    let elems = k.rows * k.width;
    let [x, w, z, o] = [
        flag_bytes(k.flags, 0, elems),
        flag_bytes(k.flags, 1, k.width),
        flag_bytes(k.flags, 2, elems),
        flag_bytes(k.flags, 3, elems),
    ];
    let reads = if k.width == 128 {
        vec![x, w, z]
    } else {
        vec![x, x, w, z]
    };
    let trip = Ops {
        float: 20.0,
        loads: 3.0,
        width: if k.flags == 0b1111 { 8.0 } else { 16.0 },
        fresh: 1.0,
        ..Ops::default()
    };
    Some(Load {
        threads: k.rows.div_ceil(k.warps) * k.warps * WARP_LANES,
        group: k.warps * WARP_LANES,
        trips: k.width.div_ceil(128) as f64,
        trip,
        reads,
        written: o,
        flight: 512.0,
        ..Load::default()
    })
}

fn ng_launches(k: &NormGateCuda, step: &Step) -> Vec<Launch> {
    let mode = u32::from(k.silu) | (u32::from(k.flags) << 1);
    let args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.out(),
        Arg::value(&k.eps),
        Arg::count(k.rows),
        Arg::count(k.width),
        Arg::value(&mode),
    ];
    vec![Launch {
        args,
        shape: k.shape().expect("a grid"),
    }]
}

pub(crate) fn check_bounds(rows: usize, width: usize) -> Option<usize> {
    if rows == 0 || width == 0 || rows > MAX_ROWS || width > MAX_WIDTH || !width.is_multiple_of(4) {
        return None;
    }
    let warps = if rows <= SMALL_ROW_LIMIT { 1 } else { 4 };
    u32::try_from(rows).ok()?;
    u32::try_from(width).ok()?;
    u32::try_from(rows.div_ceil(warps)).ok()?;
    rows.checked_mul(width)?;
    Some(warps)
}

/// The sigmoid and SiLU wants of one rule.
macro_rules! gate_wants {
    ($sigmoid:ident, $silu:ident, $rule:literal) => {
        tessera_composites::want! {
            const $sigmoid = $rule reads "norm_sigmoid_gate" {
                inputs: ["x", "w", "z"],
                outputs: ["y"],
                values: ["eps"],
                taps: ["norm", "gate"],
                bodies: [0x26a9_0ef3_d21b_c312],
            }
        }
        tessera_composites::want! {
            const $silu = $rule reads "norm_silu_gate" {
                inputs: ["x", "w", "z"],
                outputs: ["y"],
                values: ["eps"],
                taps: ["norm", "gate"],
                bodies: [0x46de_48b4_1d86_83e7],
            }
        }
    };
}
gate_wants!(CUDA_SIGMOID, CUDA_SILU, "norm_gate_cuda");
gate_wants!(ROCM_SIGMOID, ROCM_SILU, "norm_gate_rocm");

type Gated = tessera_composites::Named<3, 1, 1, 0, 2>;

fn match_site(tree: &Tree, at: T, rocm: bool) -> Option<(NormGateCuda, [T; 3])> {
    let [sigmoid, silu] = if rocm {
        [&ROCM_SIGMOID, &ROCM_SILU]
    } else {
        [&CUDA_SIGMOID, &CUDA_SILU]
    };
    let plain_gate = Gated::find(tree, at, sigmoid).map(|site| (site, false));
    let (site, silu) = plain_gate.or_else(|| Some((Gated::find(tree, at, silu)?, true)))?;
    let tessera_composites::Named {
        inputs: reads,
        outputs: [_],
        values: [eps],
        counts: [],
        taps: [norm, gate],
        compute: _,
        body: _,
    } = site;
    let [x, w, z] = reads;
    let len = tree.elements(at);
    let o_bf16 = form_bf16(writable(tree.node(at).form))?;
    let x_node = tree.node(x);
    form_bf16(norm.form)?;
    form_bf16(gate.form)?;
    let (xb, zb, wb) = (
        form_bf16(x_node.form)?,
        form_bf16(tree.node(z).form)?,
        form_bf16(plain(tree.node(w).form))?,
    );
    let width = *x_node.shape.last()?;
    let sized = eps.is_finite()
        && eps >= 0.0
        && len > 0
        && width > 0
        && tree.elements(x) == len
        && tree.elements(z) == len
        && len.is_multiple_of(width)
        && tree.elements(w) == width;
    sized.then_some(())?;
    let rows = len / width;
    let base_warps = check_bounds(rows, width)?;
    let warps = if rocm {
        let lim = RocmTune::at(&tree.knobs, plan_target(tree, rows)).small_row_limit();
        if rows <= lim { 1 } else { 4 }
    } else {
        base_warps
    };
    let flags = u8::from(xb) | (u8::from(wb) << 1) | (u8::from(zb) << 2) | (u8::from(o_bf16) << 3);
    let k = NormGateCuda {
        rows,
        width,
        warps,
        eps,
        silu,
        flags,
        tune: None,
        rocm,
        rocm_waves: None,
    };
    Some((k, reads))
}

fn propose_with(
    tree: &Tree,
    at: T,
    port: &'static base::Port,
    rocm: bool,
) -> Option<Result<Vec<Draft>, String>> {
    let (mut k, reads) = match_site(tree, at, rocm)?;
    let tgt = plan_target(tree, k.rows);
    if rocm {
        k.rocm_waves = RocmTune::at(&tree.knobs, tgt).waves_per_eu();
    } else {
        k.tune = Some(port.tune(&tree.knobs, &tgt));
    }
    Some(Ok(vec![Draft::new(k, reads, k.rows * k.width)]))
}

fn propose(tree: &Tree, at: T, port: &'static base::Port) -> Option<Result<Vec<Draft>, String>> {
    propose_with(tree, at, port, false)
}

fn propose_rocm(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    propose_with(tree, at, &PORT, true)
}

kernel_file! {
    kernel = "norm_gate",
    file = "norm_gate.cu",
    rule = "norm_gate_cuda",
    check = propose,
    concrete {
        w1_threads: NG_W1_THREADS = 32;
        w1_min_groups: NG_W1_MIN_GROUPS = 8, knob 1..=16;
        w4_threads: NG_W4_THREADS = 128;
        w4_min_groups: NG_W4_MIN_GROUPS = 4, knob 1..=8;
        fast_path: NG_FAST_PATH = 1, knob 0..=1;
    }
}

/// Zero-SMEM fused CUDA grouped norm-after-gate with optional D skip.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_ssm_gate_norm",
    sizes = [self.spec.rows, self.spec.groups, self.spec.width, usize::from(self.spec.has_d)],
    work = self.spec.elem_count(),
    guess = GUESS * 0.15,
    order = Order::PerConfig,
    accepts = self.spec.accepts(input, form),
    emits = self.spec.emits(form),
    needs = PORT.module.needs(0, [4, 1][usize::from(self.small)] * WARP_LANES),
    source = with_cuda_define(
        PORT.source(self.tune, ["ng_post_w4", "ng_post_w1"][usize::from(self.small)]),
        "NG_POST_SLOTS",
        if self.tune.fast_path() == 0 {
            if self.spec.width <= 512 { 4 } else { 0 }
        } else {
            slot_tier(self.spec.width, 128)
        },
    ),
    launches = vec![self.spec.launch(step, [4, 1][usize::from(self.small)])],
    load = Some(self.spec.load([4, 1][usize::from(self.small)])),
    load_key = load_key((self.spec.load_key_bits([4, 1][usize::from(self.small)]), self.tune)),
    pdl,
)]
struct PostGateNormCuda {
    spec: tessera_composites::gate_norm::PostGateNorm,
    small: bool,
    tune: base::Tune,
}

fn propose_post(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let spec = tessera_composites::gate_norm::PostGateNorm::find_io(tree, at, true)?;
    let small = spec.groups_total() <= SMALL_ROW_LIMIT;
    let tune = PORT.tune(&tree.knobs, &plan_target(tree, spec.rows));
    let k = PostGateNormCuda { spec, small, tune };
    Some(vec![Draft::new(
        k,
        spec.read_slice().iter().copied(),
        spec.elem_count(),
    )])
}

rocm_rule!("norm_gate_rocm", check = propose_rocm);
cuda_rule!("cuda_ssm_gate_norm", propose_post);

tessera_kernel_registry::knob_table! {
    kernel "norm_post_cuda" as NormPostTune;
    enable = 1, knob 0..=1;
    small_rows = 64, knob 0..=512;
}

/// Fused CUDA pre-scale, RMSNorm, residual add, and scalar multiply.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = ["scale_norm_cuda", "norm_post_cuda", "norm_add_cuda", "norm_add_scale_cuda"]
        [usize::from(self.flags & 64 != 0) * 2 + usize::from(self.flags & 128 != 0)],
    sizes = [self.dims[0], self.dims[1], usize::from(self.small)],
    work = self.dims[0] * self.dims[1],
    guess = GUESS * 0.2,
    order = Order::PerConfig,
    accepts = resid_accepts(self.flags, input, form),
    emits = form_bf16(form) == Some(flag_bf16(self.flags, 4)),
    needs = PORT.module.needs(0, [4, 1][usize::from(self.small)] * WARP_LANES),
    source = with_cuda_define(
        with_cuda_define(
            PORT.source(self.tune, ["ng_resid_w4", "ng_resid_w1"][usize::from(self.small)]),
            "NG_POST_SLOTS",
            slot_tier(self.dims[1], 128),
        ),
        "NG_RESID_FLAGS",
        self.flags as usize,
    ),
    launches = resid_launches,
    load = resid_load,
    load_key = load_key((self.dims, self.small, self.flags, self.tune)),
    pdl,
)]
struct NormPostCuda {
    dims: [usize; 2],
    small: bool,
    vals: [f32; 2],
    /// Bits 0..4 hold BF16 flags, bits 5..7 hold feature flags.
    flags: u8,
    tune: base::Tune,
}

fn resid_accepts(f: u8, i: usize, form: &dyn Stored) -> bool {
    let bit = match (i, f & 64 != 0, f & 128 != 0) {
        (0 | 1, ..) => i as u8,
        (2, true, _) => 2,
        (2, false, true) | (3, true, true) => 3,
        _ => return false,
    };
    form_bf16(form) == Some(flag_bf16(f, bit))
}

fn resid_load(k: &NormPostCuda, _: usize) -> Option<Load> {
    let ([r, wd], w, f) = (k.dims, [4, 1][usize::from(k.small)], k.flags);
    let e = r * wd;
    let mut reads = vec![flag_bytes(f, 0, e), flag_bytes(f, 1, wd)];
    reads.extend((f & 64 != 0).then(|| flag_bytes(f, 2, e)));
    reads.extend((f & 128 != 0).then(|| flag_bytes(f, 3, 1)));
    let (group, threads) = (w * WARP_LANES, r.div_ceil(w) * w * WARP_LANES);
    let (trips, written, flight) = ((wd / 128).max(1) as f64, flag_bytes(f, 4, e), 128.0);
    Some(Load {
        threads,
        group,
        trips,
        reads,
        written,
        flight,
        ..Load::default()
    })
}

fn resid_launches(k: &NormPostCuda, s: &Step) -> Vec<Launch> {
    let ([r, wd], f, w) = (k.dims, k.flags, [4, 1][usize::from(k.small)]);
    let (a, c) = (usize::from(f & 64 != 0), f & 128 != 0);
    let idx = [0, 1, a * 2, if c { 2 + a } else { 0 }];
    let mut args: Vec<Arg> = idx.map(|i| s.read(i)).into();
    args.extend([s.out(), Arg::value(&k.vals[0]), Arg::value(&k.vals[1])]);
    args.extend([r, wd].map(Arg::count));
    let shape = Shape::grid((r.div_ceil(w), 1), w * WARP_LANES);
    vec![Launch { args, shape }]
}

fn propose_resid(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (node, elems) = (tree.node(at), tree.elements(at));
    let width = *node.shape.last()?;
    if width == 0 || !width.is_multiple_of(4) || elems == 0 || !elems.is_multiple_of(width) {
        return None;
    }
    let rows = elems / width;
    let _ = (u32::try_from(rows).ok()?, u32::try_from(width).ok()?);
    let (ob, target) = (form_bf16(writable(node.form))?, plan_target(tree, rows));
    let pt = NormPostTune::at(&tree.knobs, target);
    if pt.enable() == 0 {
        return None;
    }
    let free = |t| !tree.root(t) && !tree.outputs.iter().any(|(o, _)| *o == t) && !tree.appends(t);
    let rms = |t: T| -> Option<(T, T, f32, Option<f32>)> {
        let n = tree.node(t);
        let (Term::Stage(Stage::RmsNorm { eps }), &[mut y, wt]) = (&n.term, &n.args[..]) else {
            return None;
        };
        let sz = [tree.elements(t), tree.elements(y), tree.elements(wt)];
        if n.shape.last() != Some(&width) || sz != [elems, elems, width] {
            return None;
        }
        let mut ins = None;
        let yn = tree.node(y);
        if free(y)
            && let (Term::Stage(Stage::Scale(by)), &[u]) = (&yn.term, &yn.args[..])
            && tree.elements(u) == elems
            && form_bf16(tree.node(u).form).is_some()
        {
            (y, ins) = (u, Some(*by));
        }
        Some((y, wt, *eps, ins))
    };
    let (core, sc_t) = match (&node.term, &node.args[..]) {
        (Term::Stage(Stage::Mul), &[a, b]) => {
            let mut p = [(a, b), (b, a)].into_iter();
            let (u, v) =
                p.find(|&(u, v)| tree.elements(v) == 1 && tree.elements(u) == elems && free(u))?;
            (u, Some(v))
        }
        (Term::Stage(Stage::Mul), _) => return None,
        _ => (at, None),
    };
    let cn = tree.node(core);
    let (y, w, eps, ins, res_t) = match (&cn.term, &cn.args[..]) {
        (Term::Stage(Stage::Add), &[a, b]) => [(a, b), (b, a)].into_iter().find_map(|(u, v)| {
            (free(u) && tree.elements(v) == elems)
                .then(|| rms(u).map(|r| (r.0, r.1, r.2, r.3, Some(v))))
                .flatten()
        })?,
        _ => {
            let (y, w, e, s) = rms(core)?;
            (s.is_some() || sc_t.is_some()).then_some((y, w, e, s, None))?
        }
    };
    let bf = |t: Option<T>| t.map_or(Some(false), |x| form_bf16(tree.node(x).form));
    let mut flags = u8::from(ob) << 4 | u8::from(ins.is_some()) << 5;
    flags |= u8::from(res_t.is_some()) << 6 | u8::from(sc_t.is_some()) << 7;
    for (i, b) in [bf(Some(y))?, bf(Some(w))?, bf(res_t)?, bf(sc_t)?]
        .into_iter()
        .enumerate()
    {
        flags |= u8::from(b) << i;
    }
    let dims = [rows, width];
    let (small, vals) = (rows <= pt.small_rows(), [eps, ins.unwrap_or(1.0)]);
    let tune = PORT.tune(&tree.knobs, &target);
    let k = NormPostCuda {
        dims,
        small,
        vals,
        flags,
        tune,
    };
    let reads = [y, w].into_iter().chain(res_t).chain(sc_t).map(Read::Node);
    Some(vec![Draft::new(k, reads, elems)])
}

cuda_rule!("norm_post_cuda", propose_resid);
