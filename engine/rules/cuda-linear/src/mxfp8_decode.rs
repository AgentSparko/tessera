//! High-occupancy direct-FMA MXFP8 thin-decode (M = 1..4) CUDA rules.

use crate::mxfp8_narrow::{feeds_epilogue, find_multi_group, finish_multi};
use crate::{MatmulSite, match_matmul_with};
use tessera_device::epilogue::{
    self, EPI_BIAS_ADD, EPI_BIAS_SILU, EPI_GELU, EPI_GELU_TANH, EPI_ROW_SCALE_ADD, EPI_SILU_MUL,
    has_bias2, has_other,
};
use tessera_device::{Backend, cuda_rule, io_defs, needs};
use tessera_graph::{Op, Order};
use tessera_linear::io::{
    epi_accepts, mx8_code, mx8_weight, push_epi_reads, weight_x_accepts, x_accepts,
};
use tessera_linear::{Epi, MmDims, epi_mid_bf16, match_cuda_site};
use tessera_lower::form::Load as Stored;
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Ops, Shape, Source, Step, T, Term, Tree, load_key,
    plan_target,
};

pub(crate) const SRC: &str = include_str!("mxfp8_decode.cu");
const WIDE_WARPS: usize = 4;
const SMEM_U32_PER_WARP: usize = 136;

pub(crate) const MAX_M: usize = 4;
pub(crate) const MAX_N: usize = (u32::MAX as usize) - 16;
pub(crate) const MAX_K: usize = (u32::MAX as usize) - 1024;

tessera_device::device_module!(
    mxfp8_decode_source,
    mxfp8_decode_source_with = Cuda("mxfp8_decode.kernel", SRC, crate::LINEAR_UTIL)
);

tessera_kernel_registry::knob_table! {
    kernel "cuda_mxfp8_decode" as DecodeTune;
    max_rows = MAX_M, knob 0..=4;
    max_rows = 2, chip "sm_120";
    evict, knob 0..=2, unset;
    evict = 1, chip "sm_121";
    wide_warps = WIDE_WARPS, knob 1..=8;
    narrow_max_n = 512, knob 0..=u32::MAX as u64;
    narrow_max_n = u32::MAX as usize, rows 2..=4, chip "sm_121";
    narrow_min_k = 2048, knob 256..=16384;
    narrow_min_k = 2560, rows 2..=4, chip "sm_121";
    narrow8_max_n = 512, knob 0..=u32::MAX as u64;
    narrow8_max_n = u32::MAX as usize, rows 2..=4, chip "sm_121";
    narrow8_min_k = 4096, knob 256..=16384;
    narrow8_min_k = 6144, rows 3..=4, chip "sm_121";
    wide_m1_min_blocks, knob 1..=12, unset;
    wide_mn_min_blocks, knob 1..=7, unset;
    nar4_min_blocks, knob 1..=8, unset;
    nar8_min_blocks, knob 1..=4, unset;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum DecKind {
    Wide,
    Nar4,
    Nar8,
}

impl DecKind {
    fn name(self) -> &'static str {
        ["cuda_mxfp8_decode_narrow", "cuda_mxfp8_decode"][usize::from(self == Self::Wide)]
    }
    fn warps(self, w: usize) -> usize {
        match self {
            Self::Wide => w,
            Self::Nar4 => 4,
            Self::Nar8 => 8,
        }
    }
    fn smem(self, m: usize, w: usize, planar: bool) -> usize {
        let nw = self.warps(w);
        let stage = if planar { 0 } else { nw * SMEM_U32_PER_WARP };
        (stage + if self == Self::Wide { 0 } else { m * nw }) * 4
    }
    fn entry(self, m: usize, planar: bool) -> &'static str {
        const WIDE: [[&str; 4]; 2] = [
            [
                "cuda_mxfp8_dec_wide_m1",
                "cuda_mxfp8_dec_wide_m2",
                "cuda_mxfp8_dec_wide_m3",
                "cuda_mxfp8_dec_wide_m4",
            ],
            [
                "cuda_mxfp8p_dec_wide_m1",
                "cuda_mxfp8p_dec_wide_m2",
                "cuda_mxfp8p_dec_wide_m3",
                "cuda_mxfp8p_dec_wide_m4",
            ],
        ];
        const NAR4: [[&str; 3]; 2] = [
            [
                "cuda_mxfp8_dec_nar4_m2",
                "cuda_mxfp8_dec_nar4_m3",
                "cuda_mxfp8_dec_nar4_m4",
            ],
            [
                "cuda_mxfp8p_dec_nar4_m2",
                "cuda_mxfp8p_dec_nar4_m3",
                "cuda_mxfp8p_dec_nar4_m4",
            ],
        ];
        const NAR8: [[&str; 3]; 2] = [
            [
                "cuda_mxfp8_dec_nar8_m2",
                "cuda_mxfp8_dec_nar8_m3",
                "cuda_mxfp8_dec_nar8_m4",
            ],
            [
                "cuda_mxfp8p_dec_nar8_m2",
                "cuda_mxfp8p_dec_nar8_m3",
                "cuda_mxfp8p_dec_nar8_m4",
            ],
        ];
        let p = usize::from(planar);
        match self {
            Self::Wide if (1..=4).contains(&m) => WIDE[p][m - 1],
            Self::Nar4 if (2..=4).contains(&m) => NAR4[p][m - 2],
            Self::Nar8 if (2..=4).contains(&m) => NAR8[p][m - 2],
            _ => unreachable!("mxfp8_decode invalid (kind, m)"),
        }
    }
    fn groups(self, n: usize, w: usize) -> usize {
        if self == Self::Wide { n.div_ceil(w) } else { n }
    }
}

pub(crate) fn check_bounds(m: usize, n: usize, k: usize) -> Option<()> {
    let ok = (1..=MAX_M).contains(&m) && (1..=MAX_N).contains(&n);
    let k_ok =
        (256..=MAX_K).contains(&k) && (k.is_multiple_of(256) || (k >= 512 && k.is_multiple_of(32)));
    if !ok || !k_ok {
        return None;
    }
    m.checked_mul(n)?.checked_mul(k)?;
    n.checked_mul((k / 32).checked_mul(33)?)?;
    m.checked_mul(k)?.checked_mul(4)?;
    m.checked_mul(n)?.checked_mul(4)?;
    Some(())
}

/// Direct-FMA MXFP8 thin-decode kernel for `M = 1..4`.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.kind.name(),
    sizes = self.dims,
    work = self.dims[0] * self.dims[1] * self.dims[2],
    accepts = if input >= 2 { epi_accepts(self.mode, input, 2, self.bf16[2], form) } else { weight_x_accepts(input, self.bf16[0], self.form, form) },
    emits = x_accepts(self.bf16[1], form),
    needs = needs(Backend::Cuda, self.kind.smem(self.dims[0], self.wide_warps, self.form.name() == "mxfp8p"), self.kind.warps(self.wide_warps) * 32),
    order = Order::PerConfig,
    source = dec_source_for(self, self.kind.entry(self.dims[0], self.form.name() == "mxfp8p")),
    launches = dec_launches,
    shape = Shape::grid(
        (self.kind.groups(self.dims[1], self.wide_warps), 1),
        self.kind.warps(self.wide_warps) * 32,
    ),
    load = dec_load,
    load_key = load_key((
        (self.kind, self.dims, self.mode, self.bf16, self.sm12x_gemv_bias, self.early),
        (self.mid_bf16, self.act_bf16, self.form.name(), self.wide_warps, self.evict, self.min_blocks),
    )),
    unproven,
    pdl,
)]
struct CudaMxfp8Decode {
    kind: DecKind,
    dims: [usize; 3],
    mode: u32,
    bf16: [bool; 3],
    mid_bf16: bool,
    act_bf16: bool,
    form: &'static dyn Stored,
    wide_warps: usize,
    evict: Option<u32>,
    min_blocks: Option<u32>,
    sm12x_gemv_bias: bool,
    early: bool,
}

fn dec_source_for(k: &CudaMxfp8Decode, entry: &'static str) -> Source {
    let flags = [
        (k.mode == 0, "MXD_PLAIN"),
        (k.dims[2].is_multiple_of(512), "MXD_NO_T256"),
        (k.mid_bf16, "MXD_MID_BF16"),
        (k.act_bf16, "MXD_ACT_BF16"),
        (k.early, "MXD_EARLY"),
        (k.form.name() == "mxfp8p", "MXD_PLANAR"),
    ];
    let mut defs = Vec::new();
    for (on, name) in flags {
        if on {
            defs.push((name, 1));
        }
    }
    defs.extend(k.evict.map(|v| ("MXD_EVICT", v as usize)));
    defs.extend(mx8_code(k.form));
    let wide = k.kind == DecKind::Wide && k.wide_warps != WIDE_WARPS;
    defs.extend(wide.then_some(("MXD_WIDE_WARPS", k.wide_warps)));
    if let Some(blk) = k.min_blocks {
        let name = match (k.kind, k.dims[0]) {
            (DecKind::Wide, 1) => "MXD_WIDE_M1_BLK",
            (DecKind::Wide, _) => "MXD_WIDE_MN_BLK",
            (DecKind::Nar4, _) => "MXD_NAR4_BLK",
            (DecKind::Nar8, _) => "MXD_NAR8_BLK",
        };
        defs.push((name, blk as usize));
    }
    mxfp8_decode_source_with(entry, io_defs(defs, k.bf16[0], k.bf16[1], k.bf16[2]))
}

pub(crate) fn decode_launches(
    mode: u32,
    dims: [usize; 3],
    shape: Option<Shape>,
    step: &Step,
) -> Vec<Launch> {
    let o = step.read(if has_other(mode) { 2 } else { 0 });
    let args = vec![
        step.read(0),
        step.read(1),
        o,
        step.out(),
        Arg::count(dims[1]),
        Arg::count(dims[2]),
        Arg::value(&mode),
    ];
    vec![Launch {
        args,
        shape: shape.expect("a grid"),
    }]
}

fn dec_launches(k: &CudaMxfp8Decode, step: &Step) -> Vec<Launch> {
    decode_launches(k.mode, k.dims, k.shape(), step)
}

fn dec_load(k: &CudaMxfp8Decode, _: usize) -> Option<Load> {
    const HELD: [[f64; 8]; 3] = [
        [42.0, 53.0, 56.0, 72.0, 68.0, 80.0, 72.0, 80.0],
        [60.0, 72.0, 60.0, 72.0, 71.0, 80.0, 77.0, 80.0],
        [54.0, 55.0, 54.0, 55.0, 63.0, 64.0, 71.0, 76.0],
    ];
    let (m, n, kk) = (k.dims[0], k.dims[1], k.dims[2]);
    let (x_bf16, y_bf16, o_bf16) = (k.bf16[0], k.bf16[1], k.bf16[2]);
    let (groups, threads) = (
        k.kind.groups(n, k.wide_warps),
        k.kind.warps(k.wide_warps) * 32,
    );
    let (x_e, y_e) = (if x_bf16 { 2 } else { 4 }, if y_bf16 { 2 } else { 4 });
    let mut reads = vec![k.form.bytes(n * kk) as f64, (x_e * m * kk) as f64];
    push_epi_reads(&mut reads, k.mode, o_bf16, m, n);
    let (ki, step_k) = match k.kind {
        DecKind::Wide => (0, 512.0),
        DecKind::Nar4 => (1, 2048.0),
        DecKind::Nar8 => (2, 4096.0),
    };
    let held = HELD[ki][(m - 1).min(3) * 2 + usize::from(!x_bf16)];
    let sm12x_m1 = k.sm12x_gemv_bias && m == 1 && kk >= 1024 && kk.is_multiple_of(512);
    let x_vl = [0.03125 * m as f64, [4.0, 2.0][usize::from(x_bf16)]][usize::from(sm12x_m1)];
    let (rem, wpg) = (kk % 512, step_k / 512.0);
    let (vt, tt) = (
        (kk / 512) as f64 / wpg,
        if rem != 0 {
            (rem as f64 / 256.0) / wpg
        } else {
            0.0
        },
    );
    let (trips, tail_r) = ((vt + tt).max(0.125), tt / (vt + tt).max(0.125));
    let (vl, tl) = (1.03125 + x_vl, 9.0 + 8.0 * m as f64);
    let (tot, tb) = (vt * vl + tt * tl, 9.0 + 8.0 * (m * x_e) as f64);
    let trip = Ops {
        float: (20 * m) as f64 * (1.0 - 0.5 * tail_r),
        int: 16.0 + 24.0 * tail_r,
        loads: tot / trips,
        width: (vt * vl * 16.0 + tt * tb) / tot,
        fresh: [1.0, 0.9][usize::from(sm12x_m1)],
        shared: 1.0 - tail_r,
        held,
        e4m3: 16.0 * (1.0 - tail_r) + 8.0 * tail_r,
        ..Ops::default()
    };
    Some(Load {
        threads: groups * threads,
        group: threads,
        trips,
        trip,
        reads,
        written: (y_e * m * n) as f64,
        flight: 256.0,
        group_bytes: k.kind.smem(m, k.wide_warps, k.form.name() == "mxfp8p") as f64,
    })
}

pub(crate) fn has_blocking_knobs(tree: &Tree, m: usize) -> bool {
    let k = &tree.knobs;
    if m == 1 {
        const G: [&str; 7] = [
            "warps",
            "narrow_max_n",
            "narrow_warps",
            "prefetch",
            "load_hint",
            "unroll",
            "min_blocks",
        ];
        return G.iter().any(|n| k.get("fast_gemv_mxfp8", n).is_some());
    }
    ["splits", "min_blocks", "wide_rows", "target_groups"]
        .iter()
        .any(|n| k.get("fast_mm_mxfp8", n).is_some() || k.get("fast_mm_mxfp8_sk", n).is_some())
}

fn clamp_blk(v: Option<usize>, cap: usize, w: usize) -> Option<u32> {
    v.map(|b| b.min((cap / w).max(1)) as u32)
}

struct DecSite(MatmulSite);

impl MmDims for DecSite {
    fn dims(&self) -> (usize, usize) {
        (self.0.m, self.0.n)
    }
}

fn mx8_or_planar(f: &dyn Stored) -> bool {
    mx8_weight(f) || f.name() == "mxfp8p"
}

fn planar_sm120(tree: &Tree, form: &dyn Stored) -> bool {
    form.name() == "mxfp8p" && tree.chip.starts_with("sm_120")
}

fn sm12x_gemv_bias(tree: &Tree, form: &dyn Stored) -> bool {
    (tree.chip.starts_with("sm_120") && form.name() != "mxfp8p") || tree.chip.starts_with("sm_121")
}

fn dec_target<'a>(tree: &'a Tree, form: &dyn Stored, m: usize) -> Target<'a> {
    if planar_sm120(tree, form) {
        plan_target(tree, m)
    } else {
        Target {
            rows: m as u64,
            chip: &tree.chip,
        }
    }
}

fn dec_max_rows(tree: &Tree, form: &dyn Stored, t: &Target, tune: &DecodeTune<'_>) -> usize {
    if planar_sm120(tree, form) {
        tree.knobs
            .read_or("cuda_mxfp8_decode", "max_rows", Some(t), &[], || MAX_M)
    } else {
        tune.max_rows()
    }
}

fn dec_evict(tree: &Tree, form: &dyn Stored, t: &Target, tune: &DecodeTune<'_>) -> Option<u32> {
    if planar_sm120(tree, form) {
        Some(
            tree.knobs
                .read_or("cuda_mxfp8_decode", "evict", Some(t), &[], || 2) as u32,
        )
    } else {
        tune.evict().map(|v| v as u32)
    }
}

fn pick_mm_site(tree: &Tree, mat: T) -> Option<DecSite> {
    let s = match_matmul_with(tree, mat, mx8_or_planar, 32)?;
    if s.form.name() == "mxfp8p" && !s.k.is_multiple_of(256) {
        return None;
    }
    (!has_blocking_knobs(tree, s.m)).then_some(())?;
    check_bounds(s.m, s.n, s.k)?;
    Some(DecSite(s))
}

pub(crate) fn dec_mid_bf16(
    tree: &Tree,
    at: T,
    skip: [Option<T>; 3],
    c: u32,
) -> Option<(bool, bool)> {
    if c == EPI_SILU_MUL {
        let act = tree
            .node(at)
            .args
            .iter()
            .copied()
            .find(|a| !skip.contains(&Some(*a)))?;
        let act_n = tree.node(act);
        if act_n.form.name() == "bf16" && act_n.args.len() == 1 {
            let mat_n = tree.node(act_n.args[0]);
            if mat_n.term == Term::Op(Op::Matmul) && matches!(mat_n.form.name(), "f32" | "bf16") {
                return Some((mat_n.form.name() == "bf16", true));
            }
        }
    }
    epi_mid_bf16(tree, at, skip).map(|mid| (mid, false))
}

fn draft_mm(
    tree: &Tree,
    at: T,
    site: DecSite,
    epi: Epi,
    kind: DecKind,
    t: &Target,
    tune: DecodeTune<'_>,
) -> Option<Vec<Draft>> {
    let (base, c) = (site.0, epilogue::code(epi.mode));
    let bad = matches!(
        c,
        EPI_BIAS_ADD | EPI_BIAS_SILU | EPI_GELU | EPI_GELU_TANH | EPI_ROW_SCALE_ADD
    );
    if epi.y_mx8 || epi.o_mx8 || has_bias2(epi.mode) || bad {
        return None;
    }
    let (mid_bf16, act_bf16) = if epi.mode == 0 {
        (false, false)
    } else {
        dec_mid_bf16(tree, at, [Some(base.x_t), Some(base.w_t), epi.other], c)?
    };
    let wide_warps = [WIDE_WARPS, tune.wide_warps()][usize::from(kind == DecKind::Wide)];
    (kind.groups(base.n, wide_warps) <= i32::MAX as usize).then_some(())?;
    let min_blocks = match (kind, base.m) {
        (DecKind::Wide, 1) => clamp_blk(tune.wide_m1_min_blocks(), 48, wide_warps),
        (DecKind::Wide, _) => clamp_blk(tune.wide_mn_min_blocks(), 28, wide_warps),
        (DecKind::Nar4, _) => tune.nar4_min_blocks().map(|v| v as u32),
        (DecKind::Nar8, _) => tune.nar8_min_blocks().map(|v| v as u32),
    };
    let kernel = CudaMxfp8Decode {
        kind,
        dims: [base.m, base.n, base.k],
        mode: epi.mode,
        bf16: [base.x_bf16, epi.y_bf16, epi.o_bf16],
        mid_bf16,
        act_bf16,
        form: base.form,
        wide_warps,
        evict: dec_evict(tree, base.form, t, &tune),
        min_blocks,
        sm12x_gemv_bias: sm12x_gemv_bias(tree, base.form),
        early: tree.weighed(base.w_t),
    };
    let reads = [base.x_t, base.w_t].into_iter().chain(epi.other);
    Some(vec![Draft::new(kernel, reads, base.m * base.n)])
}

fn propose_mode<const NARROW: bool>(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (site, epi) = match_cuda_site(tree, at, pick_mm_site)?;
    let (m, n, k) = (site.0.m, site.0.n, site.0.k);
    let t = dec_target(tree, site.0.form, m);
    let (tune, has) = (DecodeTune::at(&tree.knobs, t), |nm| {
        tree.knobs.at("cuda_mxfp8_decode", nm, &t).is_some()
    });
    let max_rows = dec_max_rows(tree, site.0.form, &t, &tune);
    (m <= max_rows).then_some(())?;
    let max_n = tune.narrow_max_n();
    let n8 =
        [tune.narrow8_max_n(), max_n][usize::from(has("narrow_max_n") && !has("narrow8_max_n"))];
    let nk = if m < 2 || k < tune.narrow_min_k() {
        None
    } else if n <= n8 && k >= tune.narrow8_min_k() {
        Some(DecKind::Nar8)
    } else {
        (n <= max_n).then_some(DecKind::Nar4)
    };
    let kind = if NARROW {
        nk?
    } else {
        (!(m == 1 && epi.mode != 0) && nk.is_none()).then_some(DecKind::Wide)?
    };
    draft_mm(tree, at, site, epi, kind, &t, tune)
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_mxfp8_decode_multi",
    sizes = [self.m, self.total_n(), self.k],
    work = self.m * self.total_n() * self.k,
    guess = GUESS * 0.1,
    accepts = (input == 0 && x_accepts(self.x_bf16, form)) || ((1..=self.count as usize).contains(&input) && form.name() == self.form.name()),
    emits = x_accepts(self.y_bf16, form),
    emits_at = output >= self.count as usize || x_accepts(self.y_bf16, form),
    needs = needs(Backend::Cuda, if self.form.name() == "mxfp8p" { 0 } else { self.wide_warps * SMEM_U32_PER_WARP * 4 }, self.wide_warps * 32),
    order = Order::PerConfig,
    source = dm_source(self),
    launches = dm_launches,
    shape = Shape::grid((self.total_n().div_ceil(self.wide_warps), 1), self.wide_warps * 32),
    load = dec_load(&self.as_single(), len),
    load_key = load_key(((self.count, self.m, self.ns, self.k, self.form.name()), (self.x_bf16, self.y_bf16, self.wide_warps, self.evict, self.min_blocks, self.early))),
    pdl,
)]
struct CudaMxfp8DecodeMulti {
    count: u8,
    m: usize,
    ns: [usize; 3],
    k: usize,
    x_bf16: bool,
    y_bf16: bool,
    form: &'static dyn Stored,
    wide_warps: usize,
    evict: Option<u32>,
    min_blocks: Option<u32>,
    early: bool,
}

impl CudaMxfp8DecodeMulti {
    fn total_n(&self) -> usize {
        self.ns[..self.count as usize].iter().sum()
    }
    fn as_single(&self) -> CudaMxfp8Decode {
        CudaMxfp8Decode {
            kind: DecKind::Wide,
            dims: [self.m, self.total_n(), self.k],
            mode: 0,
            bf16: [self.x_bf16, self.y_bf16, false],
            mid_bf16: false,
            act_bf16: false,
            form: self.form,
            wide_warps: self.wide_warps,
            evict: self.evict,
            min_blocks: self.min_blocks,
            sm12x_gemv_bias: false,
            early: self.early,
        }
    }
}

fn dm_source(k: &CudaMxfp8DecodeMulti) -> Source {
    const ENTRIES: [[[&str; 3]; 2]; 2] = [
        [
            [
                "cuda_mxfp8_dec_m2_c2",
                "cuda_mxfp8_dec_m3_c2",
                "cuda_mxfp8_dec_m4_c2",
            ],
            [
                "cuda_mxfp8_dec_m2_c3",
                "cuda_mxfp8_dec_m3_c3",
                "cuda_mxfp8_dec_m4_c3",
            ],
        ],
        [
            [
                "cuda_mxfp8p_dec_m2_c2",
                "cuda_mxfp8p_dec_m3_c2",
                "cuda_mxfp8p_dec_m4_c2",
            ],
            [
                "cuda_mxfp8p_dec_m2_c3",
                "cuda_mxfp8p_dec_m3_c3",
                "cuda_mxfp8p_dec_m4_c3",
            ],
        ],
    ];
    let p = usize::from(k.form.name() == "mxfp8p");
    let entry = if (2..=4).contains(&k.m) && (2..=3).contains(&k.count) {
        ENTRIES[p][(k.count - 2) as usize][k.m - 2]
    } else {
        unreachable!("mxfp8_decode_multi invalid (m, c)")
    };
    dec_source_for(&k.as_single(), entry)
}

fn dm_launches(k: &CudaMxfp8DecodeMulti, step: &Step) -> Vec<Launch> {
    let c = k.count as usize;
    let mut args = vec![step.read(0)];
    args.extend((1..=3).map(|i| step.read(i.min(c))));
    args.extend((0..3).map(|i| step.out_at(i.min(c - 1))));
    args.extend([k.ns[0], k.ns[1], k.ns[2], k.k].map(Arg::count));
    vec![Launch {
        args,
        shape: k.shape().expect("a grid"),
    }]
}

fn propose_multi(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let head = match_matmul_with(tree, at, mx8_or_planar, 256)?;
    let t = dec_target(tree, head.form, head.m);
    let tune = DecodeTune::at(&tree.knobs, t);
    let w = tune.wide_warps();
    let max_rows = dec_max_rows(tree, head.form, &t, &tune);
    if head.m < 2
        || head.m > max_rows.min(MAX_M)
        || has_blocking_knobs(tree, head.m)
        || head.n == 0
        || !head.n.is_multiple_of(w)
        || feeds_epilogue(tree, at)
    {
        return None;
    }
    let group = find_multi_group(tree, at, &head, w)?;
    let early = group.iter().all(|&(_, wt, _)| tree.weighed(wt));
    let evict = dec_evict(tree, head.form, &t, &tune);
    finish_multi(&head, &group, |count, ns| {
        let tot: usize = ns[..count as usize].iter().sum();
        (tot.div_ceil(w) <= i32::MAX as usize).then_some(CudaMxfp8DecodeMulti {
            count,
            m: head.m,
            ns,
            k: head.k,
            x_bf16: head.x_bf16,
            y_bf16: head.y_bf16,
            form: head.form,
            wide_warps: w,
            evict,
            min_blocks: clamp_blk(tune.wide_mn_min_blocks(), 28, w),
            early,
        })
    })
}

cuda_rule!("cuda_mxfp8_decode", propose_mode::<false>);
cuda_rule!("cuda_mxfp8_decode_narrow", propose_mode::<true>);
cuda_rule!("cuda_mxfp8_decode_multi", propose_multi);
