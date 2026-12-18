//! Prep helpers and kernel descriptors for grouped MXFP4 MoE.

use tessera_cuda_linear::mxfp8_prefill as pf;
use tessera_device::{Backend, needs};
use tessera_graph::{Op, Order};
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Draft, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Term, Tree, load_key,
};

pub(crate) const KERNEL: &str = include_str!("grouped_mx4.cu");
const RES_CUH: &str = include_str!("grouped_mx4_res.cuh");
const MX4_LOCAL: &[(&str, &str)] = &[("grouped_mx4_res.cuh", RES_CUH)];
pub(crate) const MAX_EXPERTS: usize = 1024;
pub(crate) const THREADS: usize = 256;
pub(crate) const TILE: usize = 128;
pub(crate) const BM_SMALL: usize = 64;
pub(crate) const BM_LARGE: usize = 256;
pub(crate) const BK: usize = 32;
const SMEM_BN256: usize = 41_792;
const SMEM_RES: usize = 47_520;
const SMEM_GU256: usize = 46_144;

pub(crate) const fn mx4_smem(tile_m: usize, gu_q: bool, dmix_bn256: bool, dmix_res: bool) -> usize {
    if dmix_res {
        SMEM_RES
    } else if gu_q && tile_m == BM_LARGE {
        SMEM_GU256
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

const GEMM_ENTRIES: [&str; 24] = mx4_entries!(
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
    "ds41_mx4_dm256_sqm64"
);

pub(crate) fn gemm_entry(out_f32: bool, mode: usize, tile_m: usize) -> &'static str {
    let idx = (mode << 2) | (usize::from(tile_m == BM_SMALL) << 1) | usize::from(out_f32);
    GEMM_ENTRIES[idx]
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
    Hist { rows: usize, first: usize },
    Prefix { max_tiles: usize, tile_m: usize },
    Scatter { rows: usize, first: usize },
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
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.pass.entry(),
    sizes = [self.size0(), self.size1(), self.sort_blocks],
    work = self.work(),
    accepts = u32_accept,
    emits = u32_only,
    needs = sort_needs(MAX_EXPERTS * 4, self.pass.threads()),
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
        SortPass::Prefix { max_tiles, .. } => {
            let words = k.sort_blocks * k.count + k.count + 2 + 2 * max_tiles;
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
        SortPass::Prefix { tile_m, .. } => (
            vec![
                step.read(0),
                step.out(),
                Arg::at(step.write, off),
                Arg::at(step.write, off + k.count + 1),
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

fn shared_prep(
    tree: &Tree,
    (x, in_rows, k, x_f32): (T, usize, usize, bool),
    can_tile: bool,
) -> Option<Draft> {
    if !can_tile
        || in_rows < TILE
        || !k.is_multiple_of(TILE)
        || pf::check_bounds(in_rows, 16, k, 1).is_none()
    {
        return None;
    }
    let has_mx8 = tree.readers_of(x).into_iter().any(|u| {
        let n = tree.node(u);
        n.term == Term::Op(Op::Matmul)
            && n.args.first() == Some(&x)
            && n.args
                .get(1)
                .is_some_and(|&w| tree.node(w).form.name() == "mxfp8")
    });
    if !has_mx8 {
        return None;
    }
    let kp = pf::prefill_knobs(tree, in_rows);
    (in_rows >= kp.min_rows_128)
        .then(|| pf::prep_draft_for(x, in_rows, k, !x_f32, kp.evict, kp.prep_blk))
}

/// Builds quantize and sort drafts shared by grouped MXFP4 kernels.
pub(crate) fn prep_drafts_raw(
    tree: &Tree,
    (x, ids): (T, T),
    (rows, in_rows, k, count, first, x_f32): (usize, usize, usize, usize, usize, bool),
    (sort_blocks, tile_m, can_tile): (usize, usize, bool),
) -> (Vec<Draft>, usize, bool) {
    let max_tiles = count + rows.div_ceil(tile_m);
    let q_words = in_rows * (k / 4) + (in_rows * (k / BK)).div_ceil(4);
    let prefix_len = sort_blocks * count + count + 1 + 1 + 2 * max_tiles;
    let sort = |pass| SortStep {
        count,
        sort_blocks,
        pass,
    };
    let mut drafts = vec![
        Draft::new(
            QuantX {
                x_rows: in_rows,
                k,
                x_f32,
            },
            [Read::Node(x)],
            q_words,
        ),
        Draft::new(
            sort(SortPass::Hist { rows, first }),
            [Read::Node(ids)],
            sort_blocks * count,
        ),
        Draft::new(
            sort(SortPass::Prefix { max_tiles, tile_m }),
            [Read::Draft(1)],
            prefix_len,
        ),
        Draft::new(
            sort(SortPass::Scatter { rows, first }),
            [Read::Node(ids), Read::Draft(2)],
            rows,
        ),
    ];
    let tiled = if let Some(d) = shared_prep(tree, (x, in_rows, k, x_f32), can_tile) {
        drafts[0] = d;
        true
    } else {
        false
    };
    (drafts, max_tiles, tiled)
}
