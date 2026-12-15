//! Expert-grouped BM=4 warp-cooperative CUDA MXFP8 picked kernels.

use super::{
    DecSourceSpec, PickKind, PickedBf16Tune, picked_bf16_source_with, picked_dec_source, plain_bf16,
};
use tessera_device::{Backend, needs};
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::sites;
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Ops, Read, Shape, Source, Step, T, load_key,
};

const SORT_THREADS: usize = 256;
const SORT_SMEM: usize = 2064 * 4;
pub(crate) const GRP_BM: usize = 4;

pub(crate) fn tile_layout(rows: usize, count: usize, bm: usize) -> Option<(usize, usize)> {
    let buckets = count.checked_add(1)?;
    let max_tiles = rows.min((rows / bm).checked_add(buckets)?);
    let core = 1usize
        .checked_add(max_tiles.checked_mul(3)?)?
        .checked_add(rows)?;
    let words = if buckets <= 1024 {
        core
    } else {
        core.checked_add(buckets.checked_mul(2)?)?
    };
    Some((max_tiles, words))
}

/// Single-CTA expert grouper shared across MoE projections via CSE.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_picked_mxfp8_group",
    sizes = [self.rows, self.count],
    work = self.rows + self.count,
    accepts = form.name() == "u32",
    emits = form.name() == "u32",
    needs = needs(Backend::Cuda, SORT_SMEM, SORT_THREADS),
    order = Order::PerConfig,
    source = picked_bf16_source_with("cuda_picked_mxfp8_group", []),
    launches = group_launches,
    shape = Shape::grid((1, 1), SORT_THREADS),
    load = group_load,
    load_key = load_key((self.rows, self.count, self.first, self.bm)),
    unproven,
)]
struct CudaPickedMx8Group {
    rows: usize,
    count: usize,
    first: usize,
    bm: usize,
}

fn group_launches(k: &CudaPickedMx8Group, step: &Step) -> Vec<Launch> {
    let counts = [k.rows, k.count, k.first, k.bm];
    vec![Launch {
        args: [step.read(0), step.out()]
            .into_iter()
            .chain(counts.into_iter().map(Arg::count))
            .collect(),
        shape: Shape::grid((1, 1), SORT_THREADS),
    }]
}

fn group_load(k: &CudaPickedMx8Group, _: usize) -> Option<Load> {
    let (_, words) = tile_layout(k.rows, k.count, k.bm)?;
    Some(Load {
        threads: SORT_THREADS,
        group: SORT_THREADS,
        trips: (k.rows.div_ceil(SORT_THREADS) + k.count.div_ceil(SORT_THREADS)).max(1) as f64,
        trip: Ops {
            int: 8.0,
            loads: 2.0,
            width: 4.0,
            fresh: 1.0,
            ..Ops::default()
        },
        reads: vec![(4 * k.rows) as f64],
        written: (4 * words) as f64,
        flight: 64.0,
        group_bytes: SORT_SMEM as f64,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct GrpCfg {
    dims: [usize; 8],
    flags: u8,
    warps: usize,
    rn: usize,
    min_blocks: usize,
    evict: Option<usize>,
}

impl GrpCfg {
    fn rows(self) -> usize {
        self.dims[0]
    }
    fn n(self) -> usize {
        self.dims[1]
    }
    fn k(self) -> usize {
        self.dims[2]
    }
    fn count(self) -> usize {
        self.dims[3]
    }
    fn stride(self) -> usize {
        self.dims[4]
    }
    fn offset(self) -> usize {
        self.dims[5]
    }
    fn repeat(self) -> usize {
        self.dims[6]
    }
    fn max_tiles(self) -> usize {
        self.dims[7]
    }
    fn x_bf16(self) -> bool {
        (self.flags & 1) != 0
    }
    fn y_bf16(self) -> bool {
        (self.flags & 2) != 0
    }
    fn fused(self) -> bool {
        (self.flags & 4) != 0
    }
    fn col_groups(self) -> usize {
        self.n().div_ceil(self.warps * self.rn)
    }
}

/// Expert-grouped BM=4 warp-cooperative MXFP8 matmul or fused SwiGLU.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.cfg.fused() { "cuda_picked_mxfp8_gu_grp4" } else { "cuda_picked_mxfp8_grp4" },
    sizes = [self.cfg.rows(), self.cfg.n(), self.cfg.k()],
    work = self.cfg.rows() * self.cfg.n() * self.cfg.k() * if self.cfg.fused() { 2 } else { 1 },
    guess = GUESS * 0.25,
    accepts = grp_accepts,
    emits = plain_bf16(form) == Some(self.cfg.y_bf16()),
    needs = needs(Backend::Cuda, self.cfg.warps * 136 * 4, self.cfg.warps * 32),
    order = Order::PerConfig,
    source = grp_source(self),
    launches = grp_launches,
    shape = Shape::grid((self.cfg.col_groups(), self.cfg.max_tiles()), self.cfg.warps * 32),
    load = grp_load,
    load_key = load_key(self.cfg),
)]
struct CudaPickedMx8Grp {
    cfg: GrpCfg,
}

fn grp_accepts(k: &CudaPickedMx8Grp, input: usize, form: &dyn Stored) -> bool {
    match (k.cfg.fused(), input) {
        (_, 0) => plain_bf16(form) == Some(k.cfg.x_bf16()),
        (false, 1) => form.name() == "mxfp8",
        (false, 2) => form.name() == "u32",
        (true, 1 | 2) => form.name() == "mxfp8",
        (true, 3) => form.name() == "u32",
        _ => false,
    }
}

fn grp_source(k: &CudaPickedMx8Grp) -> Source {
    let entry = if k.cfg.fused() {
        "cuda_picked_mxfp8_gu_grp4"
    } else {
        "cuda_picked_mxfp8_grp4"
    };
    let spec = DecSourceSpec {
        warps: k.cfg.warps,
        min_blocks: k.cfg.min_blocks,
        x_bf16: k.cfg.x_bf16(),
        y_bf16: k.cfg.y_bf16(),
        w_mxfp8: true,
        evict: k.cfg.evict,
    };
    let rn = [("PBF16_GRP_RN", k.cfg.rn)];
    picked_dec_source(entry, spec, if k.cfg.rn > 1 { &rn } else { &[] })
}

fn grp_launches(k: &CudaPickedMx8Grp, step: &Step) -> Vec<Launch> {
    let c = k.cfg;
    let mut args = if c.fused() {
        vec![
            step.read(0),
            step.read(1),
            step.read(2),
            step.read(3),
            step.out(),
        ]
    } else {
        vec![step.read(0), step.read(1), step.read(2), step.out()]
    };
    let counts = [
        c.n(),
        c.k(),
        c.count(),
        c.stride(),
        c.offset(),
        c.repeat(),
        c.max_tiles(),
    ];
    args.extend(counts.into_iter().map(Arg::count));
    vec![Launch {
        args,
        shape: Shape::grid((c.col_groups(), c.max_tiles()), c.warps * 32),
    }]
}

fn grp_load(k: &CudaPickedMx8Grp, _: usize) -> Option<Load> {
    let c = k.cfg;
    let (_, words) = tile_layout(c.rows(), c.count(), GRP_BM)?;
    let w_factor = if c.fused() { 2 } else { 1 };
    let x_elem = if c.x_bf16() { 2 } else { 4 };
    let y_elem = if c.y_bf16() { 2 } else { 4 };
    let x_rows = c.rows() / c.repeat();
    let active = c.rows().min(c.count());
    let est_tiles = c.rows().div_ceil(GRP_BM).max(active);
    let groups = c.col_groups() * est_tiles;
    let threads = c.warps * 32;
    let w_row_bytes = (c.k() / 32) * 33;
    let w_bytes = (est_tiles * c.n() * w_row_bytes) as f64;
    let mut reads = vec![w_bytes];
    if c.fused() {
        reads.push(w_bytes);
    }
    reads.push((x_elem * x_rows * c.k()) as f64);
    reads.push((4 * words) as f64);
    Some(Load {
        threads: groups * threads,
        group: threads,
        trips: ((c.k().div_ceil(256) * c.rn) as f64).max(1.0),
        trip: Ops {
            float: 16.0,
            int: 8.0,
            loads: 2.0,
            width: (16 * w_factor) as f64,
            fresh: 1.0,
            ..Ops::default()
        },
        reads,
        written: (y_elem * c.rows() * c.n()) as f64,
        flight: (512 * w_factor) as f64,
        group_bytes: (c.warps * 136 * 4) as f64,
    })
}

pub(crate) fn grp_eligible(rows: usize, count: usize, tune: &PickedBf16Tune<'_>) -> bool {
    let max_rpe = tune.grp_max_rpe();
    let min_rows = tune.grp_min_rows();
    max_rpe > 0 && rows >= min_rows && rows <= count.saturating_mul(max_rpe)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn make_grouped_draft(
    site: &sites::Matmul,
    pick: &sites::Picked,
    x_bf16: bool,
    y_bf16: bool,
    kind: PickKind,
    extra: Option<T>,
    tune: &PickedBf16Tune<'_>,
) -> Option<Vec<Draft>> {
    if !matches!(kind, PickKind::Plain | PickKind::Swiglu)
        || !grp_eligible(site.m, pick.count, tune)
    {
        return None;
    }
    let (mt, mlen) = tile_layout(site.m, pick.count, GRP_BM)?;
    u16::try_from(mt).ok()?;
    u32::try_from(mlen).ok()?;
    let warps = tune.grp_warps();
    let fused = kind == PickKind::Swiglu;
    let rn = if fused { 1 } else { tune.grp_rn() };
    let first = pick.first.unwrap_or(0);
    let group = CudaPickedMx8Group {
        rows: site.m,
        count: pick.count,
        first,
        bm: GRP_BM,
    };
    let flags = u8::from(x_bf16) | (u8::from(y_bf16) << 1) | (u8::from(fused) << 2);
    let cfg = GrpCfg {
        dims: [
            site.m,
            site.n,
            site.k,
            pick.count,
            pick.stride,
            pick.offset,
            pick.repeat,
            mt,
        ],
        flags,
        warps,
        rn,
        min_blocks: tune.grp_min_blocks(),
        evict: tune.evict(),
    };
    u32::try_from(cfg.col_groups()).ok()?;
    let grp = CudaPickedMx8Grp { cfg };
    let reads = if fused {
        vec![
            Read::Node(site.x),
            Read::Node(site.w),
            Read::Node(extra?),
            Read::Draft(0),
        ]
    } else {
        vec![Read::Node(site.x), Read::Node(site.w), Read::Draft(0)]
    };
    Some(vec![
        Draft::new(group, [Read::Node(pick.ids)], mlen),
        Draft::new(grp, reads, site.m * site.n),
    ])
}
