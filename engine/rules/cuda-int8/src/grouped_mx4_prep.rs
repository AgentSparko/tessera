//! Prep helpers and kernel descriptors for grouped MXFP4 MoE.

use tessera_cuda_linear::mxfp8_prefill as pf;
use tessera_device::{Backend, needs};
use tessera_graph::{Act, Op, Order, Select, Stage};
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Draft, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Term, Tree, load_key,
};

pub(crate) const KERNEL: &str = include_str!("grouped_mx4.cu");
const RES_CUH: &str = include_str!("grouped_mx4_res.cuh");
const DM256_CUH: &str = include_str!("grouped_mx4_dm256.cuh");
const WIDE_CUH: &str = include_str!("grouped_mx4_wide.cuh");
const PLANAR_CUH: &str = include_str!("grouped_mx4_planar.cuh");
const T3_RES_CUH: &str = include_str!("grouped_mx4_t3_res.cuh");
const MX4_LOCAL: &[(&str, &str)] = &[
    ("grouped_mx4_res.cuh", RES_CUH),
    ("grouped_mx4_dm256.cuh", DM256_CUH),
    ("grouped_mx4_planar.cuh", PLANAR_CUH),
    ("grouped_mx4_wide.cuh", WIDE_CUH),
    ("grouped_mx4_t3_res.cuh", T3_RES_CUH),
];
pub(crate) const MAX_EXPERTS: usize = 1024;
pub(crate) const THREADS: usize = 256;
pub(crate) const THREADS_RES256: usize = 512;
pub(crate) const BN_WIDE: usize = 256;
pub(crate) const SMEM_RES256: usize = 97_024;
pub(crate) const SMEM_RES128: usize = 49_408;
pub(crate) const SMEM_HQ64: usize = 48_128;
pub(crate) const DMR_MAX_M: usize = 1024;
pub(crate) const RES_MAX_K: usize = 576;
pub(crate) const BN_WIDE384: usize = 384;
pub(crate) const DMIX_GN_AUTO: u32 = 5;
pub(crate) fn planar_dmix_ok(
    s: &PickSite,
    out: &dyn Stored,
    req: usize,
    hq: usize,
    hq_max_rpe: usize,
) -> bool {
    let (res, stripe) = planar_dmix_cfg(s, req, hq, hq_max_rpe);
    let align = if res == 2 { stripe } else { TILE };
    out.name() == "bf16"
        && s.n().is_multiple_of(align)
        && s.k().is_multiple_of(64)
        && s.k() <= RES_MAX_K
}
pub(crate) fn planar_dmix_cfg(
    s: &PickSite,
    req: usize,
    hq: usize,
    hq_max_rpe: usize,
) -> (u8, usize) {
    if req == 3 {
        return (3, TILE);
    }
    if hq != 0
        && req != 2
        && s.rows <= s.count().saturating_mul(hq_max_rpe)
        && s.n().is_multiple_of(TILE)
    {
        let stripe = hq.max(TILE);
        return (4, stripe.next_multiple_of(TILE).min(s.n()));
    }
    (2, BN_WIDE)
}
pub(crate) fn dmix_gn_eff(
    req: usize,
    planar: bool,
    res: u8,
    rows: usize,
    count: usize,
    max_rpe: usize,
) -> u32 {
    if req > 0 {
        req as u32
    } else if planar && res == 2 && max_rpe != 0 && rows <= count.saturating_mul(max_rpe) {
        DMIX_GN_AUTO
    } else {
        0
    }
}
pub(crate) fn use_dmix_res_raw(req: usize, out: &dyn Stored, n: usize, k: usize, tm: usize) -> u8 {
    if req == 0 || k > RES_MAX_K || !n.is_multiple_of(TILE) {
        return 0;
    }
    let bf = out.name() == "bf16" && k.is_multiple_of(64) && tm.is_multiple_of(64);
    if req == 3 && bf {
        3
    } else if req >= 2 && bf && n.is_multiple_of(BN_WIDE) {
        2
    } else {
        1
    }
}
pub(crate) fn use_dmix_bn256_raw(on: usize, n: usize, tile_m: usize) -> bool {
    on != 0
        && n.is_multiple_of(BN_WIDE)
        && ((n >= 2048 && tile_m == TILE) || (on >= 2 && matches!(tile_m, 64 | 128)))
}
const WIDE_MIN_X_ROWS: usize = 256;
const SMEM_WIDE_M64_N256: usize = 66_368;
const SMEM_WIDE_M128_N256: usize = 83_520;
const SMEM_WIDE_M64_N384: usize = 90_944;
pub(crate) const TILE: usize = 128;
pub(crate) const BM_SMALL: usize = 64;
pub(crate) const BM_LARGE: usize = 256;
pub(crate) const BK: usize = 32;
const SMEM_BN256: usize = 41_792;
const SMEM_R2Q_BM64: usize = 44_368;
const SMEM_DM256_SQM64: usize = 47_184;
const SMEM_RES: usize = 47_520;
const SMEM_GU256: usize = 46_144;

pub(crate) const fn mx4_smem(
    tile_m: usize,
    gu_q: bool,
    relu2: bool,
    dmix_bn256: bool,
    sq_f32: bool,
    dmix_res: bool,
) -> usize {
    if dmix_res {
        SMEM_RES
    } else if gu_q && tile_m == BM_LARGE {
        SMEM_GU256
    } else if gu_q && relu2 && tile_m == BM_SMALL {
        SMEM_R2Q_BM64
    } else if dmix_bn256 && sq_f32 && tile_m == BM_SMALL {
        SMEM_DM256_SQM64
    } else if dmix_bn256 {
        SMEM_BN256
    } else {
        2 * tile_m * 16 * 4 + 2 * TILE * 20 * 4 + 3 * tile_m * 4 + 64
    }
}

macro_rules! mx4_entries {
    ($($base:literal),+) => {[$(
        concat!($base, "_bf16"),
        concat!($base, "_f32"),
    )+]};
}

const GEMM_ENTRIES: [&str; 28] = mx4_entries!(
    "ds41_mx4_gemm",
    "ds41_mx4_gemm_bm64",
    "ds41_mx4_gu",
    "ds41_mx4_gu_bm64",
    "ds41_mx4_dmix",
    "ds41_mx4_dmix_bm64",
    "ds41_mx4_dmix_sq",
    "ds41_mx4_dmix_sq_bm64",
    "ds41_mx4_dm256",
    "ds41_mx4_dm256_m64",
    "ds41_mx4_dm256_sq",
    "ds41_mx4_dm256_sqm64",
    "ds41_mx4_r2",
    "ds41_mx4_r2_bm64"
);

pub(crate) fn gemm_entry(out_f32: bool, mode: usize, tile_m: usize) -> &'static str {
    let idx = (mode << 2) | (usize::from(tile_m == BM_SMALL) << 1) | usize::from(out_f32);
    GEMM_ENTRIES[idx]
}

pub(crate) fn dmres_entry(mode: u8, sorted: bool, planar: bool, out_f32: bool) -> &'static str {
    match (mode, sorted, planar, out_f32) {
        (4, false, true, _) => "ds41_mx4_dmhq64p_bf16",
        (4, true, true, _) => "ds41_mx4_dmhq64p_sq",
        (3, false, true, _) => "ds41_mx4_dmr128p_bf16",
        (3, true, true, _) => "ds41_mx4_dmr128p_sq",
        (3, false, false, _) => "ds41_mx4_dmr128_bf16",
        (3, true, false, _) => "ds41_mx4_dmr128_sq",
        (2, false, true, _) => "ds41_mx4_dmr256p_bf16",
        (2, true, true, _) => "ds41_mx4_dmr256p_sq",
        (2, false, false, _) => "ds41_mx4_dmr256_bf16",
        (2, true, false, _) => "ds41_mx4_dmr256_sq",
        (_, false, _, false) => "ds41_mx4_dmres_bf16",
        (_, false, _, true) => "ds41_mx4_dmres_f32",
        (_, true, _, false) => "ds41_mx4_dmres_sq_bf16",
        (_, true, _, true) => "ds41_mx4_dmres_sq_f32",
    }
}

pub(crate) fn use_r2w(wide: usize, x_rows: usize, n: usize, k: usize, tm: usize) -> bool {
    (wide & 1) != 0
        && x_rows >= WIDE_MIN_X_ROWS
        && n.is_multiple_of(256)
        && k.is_multiple_of(TILE)
        && matches!(tm, 64 | 128)
}

pub(crate) fn use_dmw(
    eligible: bool,
    wide: usize,
    x_rows: usize,
    site: &PickSite,
    tm: usize,
) -> u8 {
    if site.planar
        || !eligible
        || (wide & 2) == 0
        || x_rows < WIDE_MIN_X_ROWS
        || !site.k().is_multiple_of(TILE)
    {
        return 0;
    }
    if tm == BM_SMALL && site.n().is_multiple_of(BN_WIDE384) {
        2
    } else if matches!(tm, 64 | 128) && site.n().is_multiple_of(256) {
        1
    } else {
        0
    }
}

pub(crate) fn gu_entry(tm: usize, wide: bool, relu2: bool, planar: bool, bn96: u8) -> &'static str {
    match tm {
        BM_SMALL if wide => "ds41_mx4_r2w256_m64",
        _ if wide => "ds41_mx4_r2w256_m128",
        BM_SMALL if relu2 => "ds41_mx4_r2q_bm64",
        _ if relu2 => "ds41_mx4_r2q",
        _ if planar => "ds41_mx4_guq_bn96p",
        _ if bn96 >= 2 => "ds41_mx4_guq_bn96s3",
        _ if bn96 != 0 => "ds41_mx4_guq_bn96",
        BM_LARGE => "ds41_mx4_guq_bm256",
        BM_SMALL => "ds41_mx4_gu_q_bm64",
        _ => "ds41_mx4_gu_q",
    }
}

const DMW_ENTRIES: [&str; 12] = mx4_entries!(
    "ds41_mx4_dm256k",
    "ds41_mx4_dm256ks",
    "ds41_mx4_dm256m64",
    "ds41_mx4_dm256s64",
    "ds41_mx4_dm384",
    "ds41_mx4_dm384sq"
);

pub(crate) fn dmw_entry(mode: u8, sorted: bool, out_f32: bool, tm: usize) -> &'static str {
    let base = match (mode, tm == BM_SMALL) {
        (2, _) => 4,
        (_, true) => 2,
        _ => 0,
    };
    DMW_ENTRIES[((base + usize::from(sorted)) << 1) | usize::from(out_f32)]
}

pub(crate) const fn wide_smem(r2w: bool, dmw: u8, tm: usize) -> usize {
    if dmw == 2 {
        SMEM_WIDE_M64_N384
    } else if r2w || dmw == 1 {
        if tm == BM_SMALL {
            SMEM_WIDE_M64_N256
        } else {
            SMEM_WIDE_M128_N256
        }
    } else {
        0
    }
}

tessera_device::device_module!(
    pub(crate) mx4_source = Cuda("ds41_grouped_mx4.cu", KERNEL, MX4_LOCAL)
);

pub(crate) fn plain_float(form: &dyn Stored) -> bool {
    matches!(form.name(), "f32" | "bf16")
}

pub(crate) fn u32_only<K>(_: &K, form: &dyn Stored) -> bool {
    form.name() == "u32"
}

fn u32_accept<K>(_: &K, _: usize, form: &dyn Stored) -> bool {
    form.name() == "u32"
}

fn one_launch(args: Vec<Arg>, shape: Shape) -> Vec<Launch> {
    vec![Launch { args, shape }]
}

fn sort_needs(bytes: usize, threads: usize) -> Needs {
    needs(Backend::Cuda, bytes, threads)
}

#[derive(Clone, Copy, Debug, Hash)]
pub(crate) enum SortPass {
    Hist {
        rows: usize,
        first: usize,
    },
    Prefix {
        max_tiles: usize,
        max_tiles_cap: usize,
        tile_m: usize,
    },
    Scatter {
        rows: usize,
        first: usize,
    },
}

impl SortPass {
    fn entry(self) -> &'static str {
        match self {
            Self::Hist { .. } => "ds41_mx4_sort_hist",
            Self::Prefix { .. } => "ds41_mx4_sort_prefix",
            Self::Scatter { .. } => "ds41_mx4_sort_scatter",
        }
    }

    fn threads(self) -> usize {
        match self {
            Self::Scatter { .. } => 32,
            Self::Hist { .. } | Self::Prefix { .. } => THREADS,
        }
    }

    fn smem(self) -> usize {
        match self {
            Self::Prefix { .. } => MAX_EXPERTS * 16,
            Self::Hist { .. } | Self::Scatter { .. } => MAX_EXPERTS * 4,
        }
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.pass.entry(),
    sizes = [self.size0(), self.size1(), self.sort_blocks],
    work = self.work(),
    accepts = u32_accept,
    emits = u32_only,
    needs = sort_needs(self.pass.smem(), self.pass.threads()),
    order = Order::PerConfig,
    source = tessera_device::cuda_source_with(mx4_source(), self.pass.entry(), []),
    launches = sort_launches,
    load = sort_load,
    load_key = load_key((self.count, self.sort_blocks, self.pass)),
    shared,
    unproven,
)]
pub(crate) struct SortStep {
    pub(crate) count: usize,
    pub(crate) sort_blocks: usize,
    pub(crate) pass: SortPass,
}

impl SortStep {
    fn size0(&self) -> usize {
        match self.pass {
            SortPass::Hist { rows, .. } | SortPass::Scatter { rows, .. } => rows,
            SortPass::Prefix { .. } => self.count,
        }
    }

    fn size1(&self) -> usize {
        match self.pass {
            SortPass::Hist { .. } | SortPass::Scatter { .. } => self.count,
            SortPass::Prefix { max_tiles, .. } => max_tiles,
        }
    }

    fn work(&self) -> usize {
        match self.pass {
            SortPass::Hist { rows, .. } | SortPass::Scatter { rows, .. } => rows,
            SortPass::Prefix { .. } => self.count * self.sort_blocks,
        }
    }
}

fn sort_load(k: &SortStep, _: usize) -> Option<Load> {
    let group = k.pass.threads();
    let hist_bytes = (4 * k.sort_blocks * k.count) as f64;
    let (blocks, trips, reads, written, flight) = match k.pass {
        SortPass::Hist { rows, .. } => (
            k.sort_blocks,
            (rows / k.sort_blocks).max(1) as f64,
            vec![(4 * rows) as f64],
            hist_bytes,
            256.0,
        ),
        SortPass::Prefix {
            max_tiles,
            max_tiles_cap,
            ..
        } => {
            let extra = if max_tiles_cap > 0 {
                1 + 2 * max_tiles_cap
            } else {
                0
            };
            let words = k.sort_blocks * k.count + k.count + 2 + 2 * max_tiles + extra;
            (
                1,
                k.sort_blocks as f64,
                vec![hist_bytes],
                (4 * words) as f64,
                128.0,
            )
        }
        SortPass::Scatter { rows, .. } => (
            k.sort_blocks,
            (rows / k.sort_blocks).max(1) as f64,
            vec![(4 * rows) as f64, hist_bytes],
            (4 * rows) as f64,
            256.0,
        ),
    };
    Some(Load {
        threads: blocks * group,
        group,
        trips,
        reads,
        written,
        flight,
        ..Load::default()
    })
}

fn sort_launches(k: &SortStep, step: &Step) -> Vec<Launch> {
    let off = k.sort_blocks * k.count;
    let (args, grid_x) = match k.pass {
        SortPass::Hist { rows, first } => (
            vec![
                step.read(0),
                step.out(),
                Arg::count(rows),
                Arg::count(k.count),
                Arg::count(first),
                Arg::count(k.sort_blocks),
            ],
            k.sort_blocks,
        ),
        SortPass::Prefix {
            max_tiles,
            max_tiles_cap,
            tile_m,
        } => (
            vec![
                step.read(0),
                step.out(),
                Arg::at(step.write, off),
                Arg::at(step.write, off + k.count + 1),
                Arg::at(
                    step.write,
                    if max_tiles_cap > 0 {
                        off + k.count + 2 + 2 * max_tiles
                    } else {
                        off + k.count + 1
                    },
                ),
                Arg::count(k.count),
                Arg::count(k.sort_blocks),
                Arg::count(tile_m),
            ],
            1,
        ),
        SortPass::Scatter { rows, first } => (
            vec![
                step.read(0),
                step.read(1),
                Arg::at(step.reads[1], off),
                step.out(),
                Arg::count(rows),
                Arg::count(k.count),
                Arg::count(first),
                Arg::count(k.sort_blocks),
            ],
            k.sort_blocks,
        ),
    };
    one_launch(args, Shape::grid((grid_x, 1), k.pass.threads()))
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "ds41_mx4_quant",
    sizes = [self.x_rows, self.k],
    work = self.x_rows * self.k,
    accepts = quant_accepts,
    emits = u32_only,
    needs = Needs { mxfp8_tile: true, ..needs(Backend::Cuda, 0, THREADS) },
    order = Order::PerConfig,
    source = quant_source(self),
    launches = quant_launches,
    load = quant_load,
    load_key = load_key((self.x_rows, self.k, self.x_f32)),
    shared,
    unproven,
)]
pub(crate) struct QuantX {
    pub(crate) x_rows: usize,
    pub(crate) k: usize,
    pub(crate) x_f32: bool,
}

fn quant_accepts(k: &QuantX, input: usize, form: &dyn Stored) -> bool {
    input == 0 && form.name() == if k.x_f32 { "f32" } else { "bf16" }
}

fn quant_source(k: &QuantX) -> Source {
    let entry = if k.x_f32 {
        "ds41_mx4_quant_f32"
    } else {
        "ds41_mx4_quant_bf16"
    };
    tessera_device::cuda_source_with(mx4_source(), entry, [])
}

fn quant_launches(k: &QuantX, step: &Step) -> Vec<Launch> {
    let half_blks = k.x_rows * (k.k / BK) * 2;
    one_launch(
        vec![
            step.read(0),
            step.out(),
            Arg::count(k.x_rows),
            Arg::count(k.k),
        ],
        Shape::grid((half_blks.div_ceil(THREADS), 1), THREADS),
    )
}

fn quant_load(k: &QuantX, _: usize) -> Option<Load> {
    let in_bytes = if k.x_f32 { 4 } else { 2 } * k.x_rows * k.k;
    let out_bytes = k.x_rows * (k.k + k.k / BK);
    Some(Load {
        threads: k.x_rows * (k.k / BK) * 2,
        group: THREADS,
        trips: 1.0,
        reads: vec![in_bytes as f64],
        written: out_bytes as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn has_mx8_reader(tree: &Tree, x: T, k: usize) -> bool {
    tree.readers_of(x).into_iter().any(|u| {
        let n = tree.node(u);
        n.term == Term::Op(Op::Matmul)
            && n.args.first() == Some(&x)
            && n.args.get(1).is_some_and(|&w| {
                let name = tree.node(w).form.name();
                name == "mxfp8" || (name == "mxfp8p" && k.is_multiple_of(256))
            })
    })
}

fn shared_prep(
    tree: &Tree,
    (x, in_rows, k, x_f32): (T, usize, usize, bool),
    (can_tile, can_flat_row): (bool, bool),
) -> Option<(Vec<Draft>, u8)> {
    if in_rows < TILE || !k.is_multiple_of(TILE) || pf::check_bounds(in_rows, 16, k, 1).is_none() {
        return None;
    }
    let kp = pf::prefill_knobs(tree, in_rows);
    if in_rows < kp.min_rows_128 {
        return None;
    }
    if can_flat_row
        && kp.flat_prep >= 2
        && let Some(fg) = pf::flat_gather_info(tree, x, in_rows, k, !x_f32)
    {
        let [prep, gather] = pf::flat_gather_drafts(fg, k, !x_f32, kp.evict, kp.prep_blk);
        return Some((vec![prep, gather], 2));
    }
    if !has_mx8_reader(tree, x, k) {
        return None;
    }
    if can_tile {
        return Some((
            vec![pf::prep_draft_for(
                x,
                in_rows,
                k,
                !x_f32,
                kp.evict,
                kp.prep_blk,
            )],
            1,
        ));
    }
    (kp.flat_prep >= 1 && k.is_multiple_of(256)).then(|| {
        (
            vec![pf::flat_prep_draft_for(
                x,
                in_rows,
                k,
                !x_f32,
                kp.evict,
                kp.prep_blk,
            )],
            0,
        )
    })
}

/// Builds quantize and sort drafts shared by grouped MXFP4 kernels.
pub(crate) fn prep_drafts_raw(
    tree: &Tree,
    (x, ids): (T, T),
    (rows, in_rows, k, count, first, x_f32): (usize, usize, usize, usize, usize, bool),
    (sort_blocks, tile_m, can_tile, can_flat_row, need_cap): (usize, usize, bool, bool, bool),
) -> (Vec<Draft>, usize, u8) {
    let max_tiles = count + rows.div_ceil(tile_m);
    let max_tiles_cap = if need_cap {
        count + rows.div_ceil(DMR_MAX_M)
    } else {
        0
    };
    let extra = if need_cap { 1 + 2 * max_tiles_cap } else { 0 };
    let q_words = in_rows * (k / 4) + (in_rows * (k / BK)).div_ceil(4);
    let prefix_len = sort_blocks * count + count + 2 + 2 * max_tiles + extra;
    let sort = |pass| SortStep {
        count,
        sort_blocks,
        pass,
    };
    let (mut drafts, x_mode) = if let Some((x_drafts, mode)) =
        shared_prep(tree, (x, in_rows, k, x_f32), (can_tile, can_flat_row))
    {
        (x_drafts, mode)
    } else {
        (
            vec![Draft::new(
                QuantX {
                    x_rows: in_rows,
                    k,
                    x_f32,
                },
                [Read::Node(x)],
                q_words,
            )],
            0,
        )
    };
    let hist = drafts.len();
    drafts.push(Draft::new(
        sort(SortPass::Hist { rows, first }),
        [Read::Node(ids)],
        sort_blocks * count,
    ));
    drafts.push(Draft::new(
        sort(SortPass::Prefix {
            max_tiles,
            max_tiles_cap,
            tile_m,
        }),
        [Read::Draft(hist)],
        prefix_len,
    ));
    drafts.push(Draft::new(
        sort(SortPass::Scatter { rows, first }),
        [Read::Node(ids), Read::Draft(hist + 1)],
        rows,
    ));
    (drafts, max_tiles, x_mode)
}

pub struct PickSite {
    pub x: T,
    pub w: T,
    pub ids: T,
    pub rows: usize,
    pub dims: [usize; 3],
    pub share: Option<usize>,
    pub repeat: usize,
    pub x_f32: bool,
    pub planar: bool,
}

impl PickSite {
    pub fn count(&self) -> usize {
        self.dims[0]
    }
    pub fn n(&self) -> usize {
        self.dims[1]
    }
    pub fn k(&self) -> usize {
        self.dims[2]
    }
    pub fn first(&self) -> usize {
        self.share.unwrap_or(0)
    }
    pub fn shared(&self) -> bool {
        self.share.is_some()
    }
    pub(crate) fn grid_fits_u32(&self) -> bool {
        let max_y = self
            .count()
            .saturating_add(self.rows.div_ceil(BM_SMALL))
            .saturating_mul(2);
        self.n().div_ceil(32).saturating_mul(max_y) <= u32::MAX as usize
    }
}

pub struct MixMatch {
    pub down: T,
    pub gates: T,
    pub x_rows: usize,
    pub top_k: usize,
    pub n: usize,
    pub g_bf16: bool,
}

pub(crate) struct Relu2Site {
    pub(crate) pick: PickSite,
    pub(crate) mat: T,
    pub(crate) clamp_bits: u32,
    pub(crate) flags: u32,
}

pub fn match_mix(tree: &Tree, at: T) -> Option<MixMatch> {
    let node = tree.node(at);
    let Term::Op(Op::Mix(axis)) = node.term else {
        return None;
    };
    let &[down, gates] = node.args.as_slice() else {
        return None;
    };
    if tree.root(down) {
        return None;
    }
    let g_bf16 = tessera_device::form_bf16(tree.node(gates).form)?;
    let dsh = &tree.node(down).shape;
    let ax = axis as usize;
    if ax + 2 != dsh.len() {
        return None;
    }
    let x_rows: usize = dsh[..ax].iter().product();
    let (top_k, n) = (dsh[ax], dsh[ax + 1]);
    if x_rows == 0 || top_k == 0 || tree.elements(gates) != x_rows * top_k {
        return None;
    }
    Some(MixMatch {
        down,
        gates,
        x_rows,
        top_k,
        n,
        g_bf16,
    })
}

pub(crate) fn match_mx4_pick(
    tree: &Tree,
    mat: T,
    n_align: usize,
    max_count: Option<usize>,
) -> Option<PickSite> {
    match_mx4_pick_form(tree, mat, n_align, max_count, false)
}

/// Matches a gathered MXFP4 (or optional planar `mxfp4p`) matmul.
pub fn match_mx4_pick_any(
    tree: &Tree,
    mat: T,
    n_align: usize,
    max_count: Option<usize>,
) -> Option<PickSite> {
    match_mx4_pick_form(tree, mat, n_align, max_count, true)
}

fn match_mx4_pick_form(
    tree: &Tree,
    mat: T,
    n_align: usize,
    max_count: Option<usize>,
    allow_planar: bool,
) -> Option<PickSite> {
    let node = tree.node(mat);
    if node.term != Term::Op(Op::Matmul) {
        return None;
    }
    let &[x, pick] = node.args.as_slice() else {
        return None;
    };
    let pnode = tree.node(pick);
    if pnode.term != Term::Op(Op::Select(Select::Gather)) || tree.root(pick) {
        return None;
    }
    let &[w, ids] = pnode.args.as_slice() else {
        return None;
    };
    let wnode = tree.node(w);
    let wname = wnode.form.name();
    let planar = wname == "mxfp4p";
    if (wname != "mxfp4" && !(allow_planar && planar))
        || !tree.leaf(w)
        || tree.node(ids).form.name() != "u32"
    {
        return None;
    }
    let x_bf16 = tessera_device::form_bf16(tree.node(x).form)?;
    let &[count, n, k] = wnode.shape.as_slice() else {
        return None;
    };
    if count == 0
        || max_count.is_some_and(|cap| count > cap)
        || n == 0
        || k == 0
        || !n.is_multiple_of(n_align)
        || !k.is_multiple_of(BK)
    {
        return None;
    }
    let rows = tree.elements(ids);
    let x_rows = tree.elements(x) / k;
    if rows == 0 || x_rows == 0 || !rows.is_multiple_of(x_rows) {
        return None;
    }
    Some(PickSite {
        x,
        w,
        ids,
        rows,
        dims: [count, n, k],
        share: tree.share(w).and_then(|s| s.first_axis0()),
        repeat: rows / x_rows,
        x_f32: !x_bf16,
        planar,
    })
}

/// Matches clamped or plain ReLU^2 over MXFP4 picked matmul.
pub(crate) fn match_clamped_relu2_pick(tree: &Tree, at: T, n_align: usize) -> Option<Relu2Site> {
    let node = tree.node(at);
    if node.term != Term::Stage(Stage::Mul)
        || node.args.len() != 2
        || node.args[0] != node.args[1]
        || !plain_float(node.form)
    {
        return None;
    }
    let relu = node.args[0];
    let rnode = tree.node(relu);
    if !tree.joins_square(relu)
        || rnode.term != Term::Stage(Stage::Act(Act::Relu))
        || !plain_float(rnode.form)
    {
        return None;
    }
    let &src = rnode.args.first()?;
    let (mat, clamp_bits) = match tessera_lower::sites::Coded::softcap(tree, src) {
        Some((x, cap)) => {
            let tanh = tree.node(src).args[0];
            let scale = tree.node(tanh).args[0];
            if tree.node(scale).term != Term::Stage(Stage::Scale(cap.recip())) {
                return None;
            }
            (x, cap.to_bits())
        }
        None => (src, 0),
    };
    if tree.root(mat) || !plain_float(tree.node(mat).form) {
        return None;
    }
    let pick = match_mx4_pick(tree, mat, n_align, Some(MAX_EXPERTS))?;
    let up_bf16 = tree.node(mat).form.name() == "bf16";
    let inner_bf16 = node.form.name() == "bf16";
    let flags = u32::from(up_bf16) | (u32::from(inner_bf16) << 1);
    Some(Relu2Site {
        pick,
        mat,
        clamp_bits,
        flags,
    })
}

pub(crate) fn peel_up_clamp(tree: &Tree, node: T, lim: f32) -> Option<T> {
    let eps = 1e-6;
    let n1 = tree.node(node);
    match n1.term {
        Term::Stage(Stage::Max(lo)) if (lo + lim).abs() <= eps => {
            let mid = n1.args[0];
            if tree.root(mid) {
                return None;
            }
            match tree.node(mid).term {
                Term::Stage(Stage::Min(hi)) if (hi - lim).abs() <= eps => {
                    Some(tree.node(mid).args[0])
                }
                _ => None,
            }
        }
        Term::Stage(Stage::Min(hi)) if (hi - lim).abs() <= eps => {
            let mid = n1.args[0];
            if tree.root(mid) {
                return None;
            }
            match tree.node(mid).term {
                Term::Stage(Stage::Max(lo)) if (lo + lim).abs() <= eps => {
                    Some(tree.node(mid).args[0])
                }
                _ => None,
            }
        }
        _ => None,
    }
}

pub fn match_swiglu_pair(tree: &Tree, at: T) -> Option<(PickSite, T, f32)> {
    let node = tree.node(at);
    if node.term != Term::Stage(Stage::Mul) {
        return None;
    }
    let (a, b) = (node.args[0], *node.args.get(1)?);
    let silu = Term::Stage(Stage::Act(Act::Silu));
    for (cand, other) in [(a, b), (b, a)] {
        let cnode = tree.node(cand);
        if cand == other || tree.root(cand) || tree.root(other) || cnode.term != silu {
            continue;
        }
        let g_in = cnode.args[0];
        if tree.root(g_in) {
            continue;
        }
        let (gate_mat, up_mat, lim) = match tree.node(g_in).term {
            Term::Stage(Stage::Min(hi)) if hi > 0.0 => {
                let gmat = tree.node(g_in).args[0];
                let Some(umat) = peel_up_clamp(tree, other, hi) else {
                    continue;
                };
                if tree.root(gmat) || tree.root(umat) {
                    continue;
                }
                (gmat, umat, hi)
            }
            _ => (g_in, other, 0.0f32),
        };
        let (Some(gs), Some(us)) = (
            match_mx4_pick_any(tree, gate_mat, 1, Some(MAX_EXPERTS)),
            match_mx4_pick_any(tree, up_mat, 1, Some(MAX_EXPERTS)),
        ) else {
            continue;
        };
        let key = |s: &PickSite| (s.x, s.ids, s.dims, s.share, s.planar);
        if key(&gs) == key(&us) {
            return Some((gs, us.w, lim));
        }
    }
    None
}

pub(crate) fn use_dmr_bm64(
    bm: Option<usize>,
    bm128_rpe: Option<usize>,
    rows: usize,
    count: usize,
) -> bool {
    match bm {
        Some(v) => v < TILE,
        None => rows < count.saturating_mul(bm128_rpe.unwrap_or(49)),
    }
}
