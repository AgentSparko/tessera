//! Sort and MXFP8 quantization helper kernels for grouped MXFP4 MoE.

use tessera_device::{Backend, needs};
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::{Arg, Draft, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, load_key};

pub(crate) const KERNEL: &str = include_str!("grouped_mx4.cu");
const RES_CUH: &str = include_str!("grouped_mx4_res.cuh");
const MX4_LOCAL: &[(&str, &str)] = &[("grouped_mx4_res.cuh", RES_CUH)];
pub(crate) const MAX_EXPERTS: usize = 1024;
pub(crate) const THREADS: usize = 256;
pub(crate) const BK: usize = 32;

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

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "ds41_mx4_sort_hist",
    sizes = [self.rows, self.count, self.sort_blocks],
    work = self.rows,
    accepts = u32_accept,
    emits = u32_only,
    needs = sort_needs(MAX_EXPERTS * 4, THREADS),
    order = Order::PerConfig,
    source = tessera_device::cuda_source_with(mx4_source(), "ds41_mx4_sort_hist", []),
    launches = hist_launches,
    load = hist_load,
    load_key = load_key((self.rows, self.count, self.first, self.sort_blocks)),
    shared,
    unproven,
)]
pub(crate) struct SortHist {
    pub(crate) rows: usize,
    pub(crate) count: usize,
    pub(crate) first: usize,
    pub(crate) sort_blocks: usize,
}

fn hist_load(k: &SortHist, _: usize) -> Option<Load> {
    Some(Load {
        threads: k.sort_blocks * THREADS,
        group: THREADS,
        trips: (k.rows / k.sort_blocks).max(1) as f64,
        reads: vec![(4 * k.rows) as f64],
        written: (4 * k.sort_blocks * k.count) as f64,
        flight: 256.0,
        ..Load::default()
    })
}

fn hist_launches(k: &SortHist, step: &Step) -> Vec<Launch> {
    one_launch(
        vec![
            step.read(0),
            step.out(),
            Arg::count(k.rows),
            Arg::count(k.count),
            Arg::count(k.first),
            Arg::count(k.sort_blocks),
        ],
        Shape::grid((k.sort_blocks, 1), THREADS),
    )
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "ds41_mx4_sort_prefix",
    sizes = [self.count, self.max_tiles, self.sort_blocks],
    work = self.count * self.sort_blocks,
    accepts = u32_accept,
    emits = u32_only,
    needs = sort_needs(MAX_EXPERTS * 4, THREADS),
    order = Order::PerConfig,
    source = tessera_device::cuda_source_with(mx4_source(), "ds41_mx4_sort_prefix", []),
    launches = prefix_launches,
    load = prefix_load,
    load_key = load_key((self.count, self.max_tiles, self.sort_blocks, self.tile_m)),
    shared,
    unproven,
)]
pub(crate) struct SortPrefix {
    pub(crate) count: usize,
    pub(crate) max_tiles: usize,
    pub(crate) sort_blocks: usize,
    pub(crate) tile_m: usize,
}

fn prefix_load(k: &SortPrefix, _: usize) -> Option<Load> {
    let words = k.sort_blocks * k.count + k.count + 1 + 1 + 2 * k.max_tiles;
    Some(Load {
        threads: THREADS,
        group: THREADS,
        trips: k.sort_blocks as f64,
        reads: vec![(4 * k.sort_blocks * k.count) as f64],
        written: (4 * words) as f64,
        flight: 128.0,
        ..Load::default()
    })
}

fn prefix_launches(k: &SortPrefix, step: &Step) -> Vec<Launch> {
    let off_start = k.sort_blocks * k.count;
    one_launch(
        vec![
            step.read(0),
            step.out(),
            Arg::at(step.write, off_start),
            Arg::at(step.write, off_start + k.count + 1),
            Arg::count(k.count),
            Arg::count(k.sort_blocks),
            Arg::count(k.tile_m),
        ],
        Shape::grid((1, 1), THREADS),
    )
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "ds41_mx4_sort_scatter",
    sizes = [self.rows, self.count, self.sort_blocks],
    work = self.rows,
    accepts = u32_accept,
    emits = u32_only,
    needs = sort_needs(MAX_EXPERTS * 4, 32),
    order = Order::PerConfig,
    source = tessera_device::cuda_source_with(mx4_source(), "ds41_mx4_sort_scatter", []),
    launches = scatter_launches,
    load = scatter_load,
    load_key = load_key((self.rows, self.count, self.first, self.sort_blocks)),
    shared,
    unproven,
)]
pub(crate) struct SortScatter {
    pub(crate) rows: usize,
    pub(crate) count: usize,
    pub(crate) first: usize,
    pub(crate) sort_blocks: usize,
}

fn scatter_load(k: &SortScatter, _: usize) -> Option<Load> {
    Some(Load {
        threads: k.sort_blocks * 32,
        group: 32,
        trips: (k.rows / k.sort_blocks).max(1) as f64,
        reads: vec![(4 * k.rows) as f64, (4 * k.sort_blocks * k.count) as f64],
        written: (4 * k.rows) as f64,
        flight: 256.0,
        ..Load::default()
    })
}

fn scatter_launches(k: &SortScatter, step: &Step) -> Vec<Launch> {
    one_launch(
        vec![
            step.read(0),
            step.read(1),
            Arg::at(step.reads[1], k.sort_blocks * k.count),
            step.out(),
            Arg::count(k.rows),
            Arg::count(k.count),
            Arg::count(k.first),
            Arg::count(k.sort_blocks),
        ],
        Shape::grid((k.sort_blocks, 1), 32),
    )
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

/// Builds quantize and sort drafts shared by grouped MXFP4 kernels.
pub(crate) fn prep_drafts_raw(
    (x, ids): (tessera_lower::T, tessera_lower::T),
    (rows, in_rows, k, count, first, x_f32): (usize, usize, usize, usize, usize, bool),
    sort_blocks: usize,
    tile_m: usize,
) -> (Vec<Draft>, usize) {
    let max_tiles = count + rows.div_ceil(tile_m);
    let q_words = in_rows * (k / 4) + (in_rows * (k / BK)).div_ceil(4);
    let prefix_len = sort_blocks * count + count + 1 + 1 + 2 * max_tiles;
    let drafts = vec![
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
            SortHist {
                rows,
                count,
                first,
                sort_blocks,
            },
            [Read::Node(ids)],
            sort_blocks * count,
        ),
        Draft::new(
            SortPrefix {
                count,
                max_tiles,
                sort_blocks,
                tile_m,
            },
            [Read::Draft(1)],
            prefix_len,
        ),
        Draft::new(
            SortScatter {
                rows,
                count,
                first,
                sort_blocks,
            },
            [Read::Node(ids), Read::Draft(2)],
            rows,
        ),
    ];
    (drafts, max_tiles)
}
