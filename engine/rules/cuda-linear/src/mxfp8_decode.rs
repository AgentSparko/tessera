//! High-occupancy direct-FMA MXFP8 thin-decode (M = 1..4) CUDA rules.

use crate::mxfp8_narrow::{feeds_epilogue, find_multi_group};
use crate::{MatmulSite, match_matmul_with};
use tessera_device::epilogue::{
    self, EPI_BIAS_ADD, EPI_BIAS_SILU, EPI_GELU, EPI_GELU_TANH, EPI_ROW_SCALE_ADD, has_bias2,
    has_other,
};
use tessera_device::{Backend, cuda_rule, io_defs, needs};
use tessera_graph::Order;
use tessera_linear::io::{
    epi_accepts, mx8_code, mx8_weight, push_epi_reads, weight_x_accepts, x_accepts,
};
use tessera_linear::{Epi, MmDims, epi_mid_bf16, match_cuda_site};
use tessera_lower::form::Load as Stored;
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Ops, Read, Shape, Source, Step, T, Tree, load_key,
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
    evict = 2, chip "sm_121";
    wide_warps = WIDE_WARPS, knob 1..=8;
    narrow_max_n = 512, knob 0..=u32::MAX as u64;
    narrow_max_n = u32::MAX as usize, rows 2..=4, chip "sm_121";
    narrow_min_k = 2048, knob 256..=16384;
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
    fn smem(self, m: usize, w: usize) -> usize {
        let nw = self.warps(w);
        (nw * SMEM_U32_PER_WARP + if self == Self::Wide { 0 } else { m * nw }) * 4
    }
    fn entry(self, m: usize) -> &'static str {
        match (self, m) {
            (Self::Wide, 1) => "cuda_mxfp8_dec_wide_m1",
            (Self::Wide, 2) => "cuda_mxfp8_dec_wide_m2",
            (Self::Wide, 3) => "cuda_mxfp8_dec_wide_m3",
            (Self::Wide, 4) => "cuda_mxfp8_dec_wide_m4",
            (Self::Nar4, 2) => "cuda_mxfp8_dec_nar4_m2",
            (Self::Nar4, 3) => "cuda_mxfp8_dec_nar4_m3",
            (Self::Nar4, 4) => "cuda_mxfp8_dec_nar4_m4",
            (Self::Nar8, 2) => "cuda_mxfp8_dec_nar8_m2",
            (Self::Nar8, 3) => "cuda_mxfp8_dec_nar8_m3",
            (Self::Nar8, 4) => "cuda_mxfp8_dec_nar8_m4",
            _ => unreachable!("mxfp8_decode invalid (kind, m)"),
        }
    }
    fn groups(self, n: usize, w: usize) -> usize {
        if self == Self::Wide { n.div_ceil(w) } else { n }
    }
}

pub(crate) fn check_bounds(m: usize, n: usize, k: usize) -> Option<()> {
    let ok = (1..=MAX_M).contains(&m) && (1..=MAX_N).contains(&n);
    if !ok || !(256..=MAX_K).contains(&k) || !k.is_multiple_of(256) {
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
    accepts = dec_accepts,
    emits = x_accepts(self.bf16[1], form),
    needs = needs(Backend::Cuda, self.kind.smem(self.dims[0], self.wide_warps), self.kind.warps(self.wide_warps) * 32),
    order = Order::PerConfig,
    source = dec_source(self),
    launches = dec_launches,
    shape = Shape::grid(
        (self.kind.groups(self.dims[1], self.wide_warps), 1),
        self.kind.warps(self.wide_warps) * 32,
    ),
    load = dec_load,
    load_key = load_key((
        (self.kind, self.dims, self.mode, self.bf16, self.sm12x, self.early),
        (self.mid_bf16, self.form.name(), self.wide_warps, self.evict, self.min_blocks),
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
    form: &'static dyn Stored,
    wide_warps: usize,
    evict: Option<u32>,
    min_blocks: Option<u32>,
    sm12x: bool,
    early: bool,
}

fn dec_source(k: &CudaMxfp8Decode) -> Source {
    let flags = [
        (k.mode == 0, "MXD_PLAIN"),
        (k.dims[2].is_multiple_of(512), "MXD_NO_T256"),
        (k.mid_bf16, "MXD_MID_BF16"),
        (k.early, "MXD_EARLY"),
    ];
    let mut defs: Vec<_> = flags
        .into_iter()
        .filter(|f| f.0)
        .map(|f| (f.1, 1))
        .collect();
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
    mxfp8_decode_source_with(
        k.kind.entry(k.dims[0]),
        io_defs(defs, k.bf16[0], k.bf16[1], k.bf16[2]),
    )
}

fn dec_accepts(k: &CudaMxfp8Decode, input: usize, form: &dyn Stored) -> bool {
    match input >= 2 {
        true => epi_accepts(k.mode, input, 2, k.bf16[2], form),
        false => weight_x_accepts(input, k.bf16[0], k.form, form),
    }
}

fn dec_launches(k: &CudaMxfp8Decode, step: &Step) -> Vec<Launch> {
    let o = step.read(if has_other(k.mode) { 2 } else { 0 });
    let args = vec![
        step.read(0),
        step.read(1),
        o,
        step.out(),
        Arg::count(k.dims[1]),
        Arg::count(k.dims[2]),
        Arg::value(&k.mode),
    ];
    vec![Launch {
        args,
        shape: k.shape().expect("a grid"),
    }]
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
    let sm12x_m1 = k.sm12x && m == 1 && kk >= 1024 && kk.is_multiple_of(512);
    let x_vl = [0.03125 * m as f64, [4.0, 2.0][usize::from(x_bf16)]][usize::from(sm12x_m1)];
    let (tail, wpg) = (!kk.is_multiple_of(512), step_k / 512.0);
    let (vt, tt) = ((kk / 512) as f64 / wpg, if tail { 1.0 / wpg } else { 0.0 });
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
        group_bytes: k.kind.smem(m, k.wide_warps) as f64,
    })
}

fn has_blocking_knobs(tree: &Tree, m: usize) -> bool {
    let k = &tree.knobs;
    if m == 1 {
        let g = [
            "warps",
            "narrow_max_n",
            "narrow_warps",
            "prefetch",
            "load_hint",
            "unroll",
            "min_blocks",
        ];
        return g.iter().any(|n| k.get("fast_gemv_mxfp8", n).is_some());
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

fn pick_mm_site(tree: &Tree, mat: T) -> Option<DecSite> {
    let s = match_matmul_with(tree, mat, mx8_weight, 256)?;
    (!has_blocking_knobs(tree, s.m)).then_some(())?;
    check_bounds(s.m, s.n, s.k)?;
    Some(DecSite(s))
}

fn draft_mm(
    tree: &Tree,
    at: T,
    site: DecSite,
    epi: Epi,
    kind: DecKind,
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
    let mid_bf16 =
        epi.mode != 0 && epi_mid_bf16(tree, at, [Some(base.x_t), Some(base.w_t), epi.other])?;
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
        form: base.form,
        wide_warps,
        evict: tune.evict().map(|v| v as u32),
        min_blocks,
        sm12x: tree.chip.starts_with("sm_120") || tree.chip.starts_with("sm_121"),
        early: tree.weighed(base.w_t),
    };
    let reads = [base.x_t, base.w_t].into_iter().chain(epi.other);
    Some(vec![Draft::new(kernel, reads, base.m * base.n)])
}

fn propose_mode<const NARROW: bool>(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (site, epi) = match_cuda_site(tree, at, pick_mm_site)?;
    let (m, n, k) = (site.0.m, site.0.n, site.0.k);
    let t = Target {
        rows: m as u64,
        chip: &tree.chip,
    };
    let (tune, has) = (DecodeTune::at(&tree.knobs, t), |nm| {
        tree.knobs.at("cuda_mxfp8_decode", nm, &t).is_some()
    });
    (m <= tune.max_rows()).then_some(())?;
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
    draft_mm(tree, at, site, epi, kind, tune)
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_mxfp8_decode_multi",
    sizes = [self.m, self.total_n(), self.k],
    work = self.m * self.total_n() * self.k,
    guess = GUESS * 0.1,
    accepts = dm_accepts,
    emits = x_accepts(self.y_bf16, form),
    emits_at = output >= self.count as usize || x_accepts(self.y_bf16, form),
    needs = needs(Backend::Cuda, self.wide_warps * SMEM_U32_PER_WARP * 4, self.wide_warps * 32),
    order = Order::PerConfig,
    source = dm_source(self),
    launches = dm_launches,
    shape = Shape::grid((self.total_n().div_ceil(self.wide_warps), 1), self.wide_warps * 32),
    load = dm_load,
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
    sm12x: bool,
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
            form: self.form,
            wide_warps: self.wide_warps,
            evict: self.evict,
            min_blocks: self.min_blocks,
            sm12x: self.sm12x,
            early: self.early,
        }
    }
}

fn dm_accepts(k: &CudaMxfp8DecodeMulti, input: usize, form: &dyn Stored) -> bool {
    (input == 0 && x_accepts(k.x_bf16, form))
        || ((1..=k.count as usize).contains(&input) && form.name() == k.form.name())
}

fn dm_source(k: &CudaMxfp8DecodeMulti) -> Source {
    let entry = match (k.m, k.count) {
        (2, 2) => "cuda_mxfp8_dec_m2_c2",
        (3, 2) => "cuda_mxfp8_dec_m3_c2",
        (4, 2) => "cuda_mxfp8_dec_m4_c2",
        (2, 3) => "cuda_mxfp8_dec_m2_c3",
        (3, 3) => "cuda_mxfp8_dec_m3_c3",
        (4, 3) => "cuda_mxfp8_dec_m4_c3",
        _ => unreachable!("mxfp8_decode_multi invalid (m, c)"),
    };
    let mut defs = vec![("MXD_PLAIN", 1)];
    if k.k.is_multiple_of(512) {
        defs.push(("MXD_NO_T256", 1));
    }
    if k.early {
        defs.push(("MXD_EARLY", 1));
    }
    defs.extend(k.evict.map(|v| ("MXD_EVICT", v as usize)));
    defs.extend(mx8_code(k.form));
    if k.wide_warps != WIDE_WARPS {
        defs.push(("MXD_WIDE_WARPS", k.wide_warps));
    }
    defs.extend(k.min_blocks.map(|b| ("MXD_WIDE_MN_BLK", b as usize)));
    mxfp8_decode_source_with(entry, io_defs(defs, k.x_bf16, k.y_bf16, false))
}

fn dm_launches(k: &CudaMxfp8DecodeMulti, step: &Step) -> Vec<Launch> {
    let c3 = k.count == 3;
    let w2 = if c3 { step.read(3) } else { step.read(2) };
    let y2 = if c3 { step.out_at(2) } else { step.out_at(1) };
    let args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        w2,
        step.out_at(0),
        step.out_at(1),
        y2,
        Arg::count(k.ns[0]),
        Arg::count(k.ns[1]),
        Arg::count(k.ns[2]),
        Arg::count(k.k),
    ];
    vec![Launch {
        args,
        shape: k.shape().expect("a grid"),
    }]
}

fn dm_load(k: &CudaMxfp8DecodeMulti, depth: usize) -> Option<Load> {
    dec_load(&k.as_single(), depth)
}

fn propose_multi(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let head = match_matmul_with(tree, at, mx8_weight, 256)?;
    let tgt = Target {
        rows: head.m as u64,
        chip: &tree.chip,
    };
    let tune = DecodeTune::at(&tree.knobs, tgt);
    let w = tune.wide_warps();
    if head.m < 2
        || head.m > tune.max_rows().min(MAX_M)
        || has_blocking_knobs(tree, head.m)
        || head.n == 0
        || !head.n.is_multiple_of(w)
        || feeds_epilogue(tree, at)
    {
        return None;
    }
    let group = find_multi_group(tree, at, &head, w)?;
    let (mut ns, mut reads) = ([0usize; 3], vec![Read::Node(head.x_t)]);
    for (i, &(_, wt, n)) in group.iter().enumerate() {
        (ns[i], _) = (n, reads.push(Read::Node(wt)));
    }
    let tot: usize = ns[..group.len()].iter().sum();
    if tot.div_ceil(w) > i32::MAX as usize {
        return None;
    }
    let early = group.iter().all(|&(_, wt, _)| tree.weighed(wt));
    let k = CudaMxfp8DecodeMulti {
        count: group.len() as u8,
        m: head.m,
        ns,
        k: head.k,
        x_bf16: head.x_bf16,
        y_bf16: head.y_bf16,
        form: head.form,
        wide_warps: w,
        evict: tune.evict().map(|v| v as u32),
        min_blocks: clamp_blk(tune.wide_mn_min_blocks(), 28, w),
        sm12x: tree.chip.starts_with("sm_120") || tree.chip.starts_with("sm_121"),
        early,
    };
    let d = group[1..]
        .iter()
        .fold(Draft::new(k, reads, head.m * ns[0]), |d, &(t, _, n)| {
            d.also(t, head.m * n)
        });
    Some(vec![d])
}

cuda_rule!("cuda_mxfp8_decode", propose_mode::<false>);
cuda_rule!("cuda_mxfp8_decode_narrow", propose_mode::<true>);
cuda_rule!("cuda_mxfp8_decode_multi", propose_multi);
