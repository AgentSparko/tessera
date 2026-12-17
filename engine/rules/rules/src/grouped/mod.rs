//! Grouped SYRK and deterministic expert sort kernels and CPU references.

use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::{Act, Bf16, Op, Order, Select, Stage};
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Compute, Draft, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Term, Tree,
};

#[cfg(test)]
mod test;

const KERNEL: &str = include_str!("grouped.cu");

/// Block count for deterministic chunked expert counting sort.
pub const SORT_BLOCKS: usize = 64;
/// Maximum routed experts supported in shared-memory histograms.
pub const MAX_EXPERTS: usize = 1024;
/// Tile side length for grouped SYRK and BF16 GEMM.
pub const TILE: usize = 128;

tessera_device::device_module!(
    /// Flattened CUDA source for calibration SYRK and BF16 grouped MoE.
    pub cuda_source = Cuda("calib_grouped.kernel", KERNEL)
);

/// Deterministic stable counting sort matching `calib_sort_*` kernels.
pub fn sort_cpu(ids: &[u32], experts: usize, first: u32) -> (Vec<u32>, Vec<u32>, Vec<i64>) {
    let slot = |raw: u32| {
        raw.checked_sub(first)
            .map(|e| e as usize)
            .filter(|&e| e < experts)
    };
    let mut counts = vec![0u32; experts];
    for &raw in ids {
        if let Some(e) = slot(raw) {
            counts[e] += 1;
        }
    }
    let mut offsets = vec![0u32; experts + 1];
    for e in 0..experts {
        offsets[e + 1] = offsets[e] + counts[e];
    }
    let mut perm = vec![0u32; offsets[experts] as usize];
    let mut cur = offsets[..experts].to_vec();
    for (i, &raw) in ids.iter().enumerate() {
        if let Some(e) = slot(raw) {
            perm[cur[e] as usize] = i as u32;
            cur[e] += 1;
        }
    }
    (offsets, perm, counts.into_iter().map(i64::from).collect())
}

/// Rounds `v` to BF16 and widens back to `f32`.
pub(crate) fn round_bf16(v: f32) -> f32 {
    f32::from(Bf16::from(v))
}

/// Accumulates packed upper-triangle tiles `X_e^T X_e` in fixed order.
pub fn syrk_tiles_cpu(
    x: &[f32],
    perm: &[u32],
    offsets: &[u32],
    dim: usize,
    tile: usize,
    repeat: usize,
    acc: &mut [f64],
) {
    assert!(tile > 0 && dim.is_multiple_of(tile));
    let experts = offsets.len() - 1;
    let blocks = dim / tile;
    let total_tiles = blocks * (blocks + 1) / 2;
    assert_eq!(acc.len(), experts * total_tiles * tile * tile);
    for e in 0..experts {
        let start = offsets[e] as usize;
        let end = offsets[e + 1] as usize;
        if start == end {
            continue;
        }
        let mut tidx = 0usize;
        for br in 0..blocks {
            for bc in br..blocks {
                let dst = &mut acc[(e * total_tiles + tidx) * tile * tile..][..tile * tile];
                for &pick in &perm[start..end] {
                    let row = (pick as usize) / repeat;
                    let xr = &x[row * dim + br * tile..][..tile];
                    let xc = &x[row * dim + bc * tile..][..tile];
                    for lr in 0..tile {
                        let a = f64::from(round_bf16(xr[lr]));
                        for lc in 0..tile {
                            dst[lr * tile + lc] += a * f64::from(round_bf16(xc[lc]));
                        }
                    }
                }
                tidx += 1;
            }
        }
    }
}

/// Accumulates full symmetric `[dim, dim]` dense Gram `X^T X`.
pub fn syrk_dense_cpu(x: &[f32], rows: usize, dim: usize, acc: &mut [f64]) {
    assert_eq!(x.len(), rows * dim);
    assert_eq!(acc.len(), dim * dim);
    for r in 0..rows {
        let xr = &x[r * dim..(r + 1) * dim];
        for i in 0..dim {
            let a = f64::from(round_bf16(xr[i]));
            for j in i..dim {
                let prod = a * f64::from(round_bf16(xr[j]));
                acc[i * dim + j] += prod;
                if i != j {
                    acc[j * dim + i] += prod;
                }
            }
        }
    }
}

const THREADS: usize = 256;
const MIN_ROWS: usize = 16;
const BM_SMALL: usize = 64;
/// `CALIB_BK` and `CALIB_GEMM_STRIDE` in `grouped.cu`.
const BK: usize = 32;
const GEMM_STRIDE: usize = BK + 8;

/// Static shared bytes for `gemm_smem<BM>`.
const fn gemm_smem(tile_m: usize, w_mxfp8: bool, mx8_tc: bool) -> usize {
    if w_mxfp8 && mx8_tc {
        2 * tile_m * 16 * 4 + 2 * TILE * 24 * 4 + 3 * tile_m * 4
    } else if w_mxfp8 {
        tile_m * BK * 2 + TILE * 72 * 4 + tile_m * 4
    } else {
        2 * tile_m * GEMM_STRIDE * 2 + 2 * TILE * GEMM_STRIDE * 2 + tile_m * 4
    }
}

tessera_kernel_registry::knob_table! {
    kernel "picked_bf16";
    min_rows = MIN_ROWS, knob 1..=1024;
    min_rows_per_expert = 0, knob 0..=1024;
    sort_blocks = SORT_BLOCKS, knob 1..=1024;
    min_blocks, knob 1..=16, unset;
    hist_min_blocks, knob 1..=16, unset;
    prefix_min_blocks, knob 1..=16, unset;
    scatter_min_blocks, knob 1..=16, unset;
    group_m, knob 1..=64, unset;
    bm, knob 64..=128, unset;
    bm128_rows_per_expert, knob 0..=4096, unset;
    bm128_rows_per_expert = 49, chip "sm_121";
    mx8_tc = 1, knob 0..=1;
    mx8_tc_min_rpe = 48, knob 0..=4096;
}

fn is_plain_float(form: &dyn Stored) -> bool {
    matches!(form.name(), "f32" | "bf16")
}

fn tile_needs(group_bytes: usize, group_threads: usize, mx8_tc: bool) -> Needs {
    Needs {
        fp16_tile: !mx8_tc,
        mxfp8_tile: mx8_tc,
        ..needs(Backend::Cuda, group_bytes, group_threads)
    }
}

fn sort_source(entry: &'static str, def: &'static str, min_blocks: Option<u32>) -> Source {
    let defs = min_blocks.map(|mb| (def, mb as usize));
    tessera_device::cuda_source_with(cuda_source(), entry, defs)
}

fn picked_bm(tune: Tune<'_>, chip: &str, rows: usize, count: usize) -> usize {
    match (tune.bm(), tune.bm128_rows_per_expert()) {
        (Some(v), _) if v >= TILE => TILE,
        (Some(_), _) => BM_SMALL,
        (None, Some(r)) if rows < count.saturating_mul(r) => BM_SMALL,
        (None, None) if chip == "sm_70" => BM_SMALL,
        (None, _) => TILE,
    }
}

fn gemm_source(k: &PickedBf16) -> Source {
    let entry = gemm_entry(k.x_f32, k.out_form.name() == "f32", k.fused, k.tile_m);
    let defs = [
        k.w_mxfp8.then_some(("PBF16_W_MXFP8", 1)),
        k.mx8_tc.then_some(("PBF16_MX8_TC", 1)),
        k.min_blocks.map(|mb| ("PBF16_MIN_BLOCKS", mb as usize)),
        k.group_m.map(|gm| ("PBF16_GM", gm as usize)),
    ]
    .into_iter()
    .flatten();
    tessera_device::cuda_source_with(cuda_source(), entry, defs)
}

/// Pass 1 of deterministic expert sort: per-block histograms.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "calib_sort_hist",
    sizes = [self.rows, self.count, self.sort_blocks],
    work = self.rows,
    accepts = u32_accept,
    emits = u32_only,
    needs = tile_needs(MAX_EXPERTS * 4, THREADS, false),
    order = Order::PerConfig,
    source = sort_source("calib_sort_hist", "PBF16_HIST_MIN_BLOCKS", self.min_blocks),
    launches = hist_launches,
    load = hist_load, load_key = tessera_lower::load_key((self.rows, self.count, self.first, self.sort_blocks, self.min_blocks)),
    unproven,
)]
struct SortHist {
    rows: usize,
    count: usize,
    first: usize,
    sort_blocks: usize,
    min_blocks: Option<u32>,
}

fn u32_only<K>(_: &K, form: &dyn Stored) -> bool {
    form.name() == "u32"
}

fn u32_accept<K>(_: &K, _: usize, form: &dyn Stored) -> bool {
    form.name() == "u32"
}

fn sort_load(
    group: usize,
    rows: usize,
    sort_blocks: usize,
    reads: Vec<f64>,
    written: f64,
) -> Option<Load> {
    Some(Load {
        threads: sort_blocks * group,
        group,
        trips: (rows / sort_blocks).max(1) as f64,
        reads,
        written,
        flight: 256.0,
        ..Load::default()
    })
}

fn hist_load(k: &SortHist, _: usize) -> Option<Load> {
    sort_load(
        THREADS,
        k.rows,
        k.sort_blocks,
        vec![(4 * k.rows) as f64],
        (4 * k.sort_blocks * k.count) as f64,
    )
}

fn hist_launches(k: &SortHist, step: &Step) -> Vec<Launch> {
    let args = vec![
        step.read(0),
        step.out(),
        Arg::count(k.rows),
        Arg::count(k.count),
        Arg::count(k.first),
        Arg::count(k.sort_blocks),
    ];
    vec![Launch {
        args,
        shape: Shape::grid((k.sort_blocks, 1), THREADS),
    }]
}

/// Pass 2 of deterministic sort: prefix sums and tile schedule.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "calib_sort_prefix",
    sizes = [self.count, self.max_tiles, self.sort_blocks],
    work = self.count * self.sort_blocks,
    accepts = u32_accept,
    emits = u32_only,
    needs = tile_needs(MAX_EXPERTS * 4, THREADS, false),
    order = Order::PerConfig,
    source = sort_source("calib_sort_prefix", "PBF16_PREFIX_MIN_BLOCKS", self.min_blocks),
    launches = prefix_launches,
    load = prefix_load, load_key = tessera_lower::load_key((self.count, self.max_tiles, self.sort_blocks, self.tile_m, self.min_blocks)),
    unproven,
)]
struct SortPrefix {
    count: usize,
    max_tiles: usize,
    sort_blocks: usize,
    tile_m: usize,
    min_blocks: Option<u32>,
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
    let zero: u64 = 0;
    let args = vec![
        step.read(0),
        step.out(),
        Arg::at(step.write, off_start),
        Arg::value(&zero),
        Arg::at(step.write, off_start + k.count + 1),
        Arg::count(k.count),
        Arg::count(k.sort_blocks),
        Arg::count(k.tile_m),
    ];
    vec![Launch {
        args,
        shape: Shape::grid((1, 1), THREADS),
    }]
}

/// Pass 3 of deterministic sort: stable scatter into `perm`.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "calib_sort_scatter",
    sizes = [self.rows, self.count, self.sort_blocks],
    work = self.rows,
    accepts = u32_accept,
    emits = u32_only,
    needs = tile_needs(MAX_EXPERTS * 4, 32, false),
    order = Order::PerConfig,
    source = sort_source("calib_sort_scatter", "PBF16_SCATTER_MIN_BLOCKS", self.min_blocks),
    launches = scatter_launches,
    load = scatter_load, load_key = tessera_lower::load_key((self.rows, self.count, self.first, self.sort_blocks, self.min_blocks)),
    unproven,
)]
struct SortScatter {
    rows: usize,
    count: usize,
    first: usize,
    sort_blocks: usize,
    min_blocks: Option<u32>,
}

fn scatter_load(k: &SortScatter, _: usize) -> Option<Load> {
    sort_load(
        32,
        k.rows,
        k.sort_blocks,
        vec![(4 * k.rows) as f64, (4 * k.sort_blocks * k.count) as f64],
        (4 * k.rows) as f64,
    )
}

fn scatter_launches(k: &SortScatter, step: &Step) -> Vec<Launch> {
    let args = vec![
        step.read(0),
        step.read(1),
        Arg::at(step.reads[1], k.sort_blocks * k.count),
        step.out(),
        Arg::count(k.rows),
        Arg::count(k.count),
        Arg::count(k.first),
        Arg::count(k.sort_blocks),
    ];
    vec![Launch {
        args,
        shape: Shape::grid((k.sort_blocks, 1), 32),
    }]
}

macro_rules! io_entries {
    ($($base:literal),+) => {[$(
        concat!($base, "_bf16_bf16"),
        concat!($base, "_bf16_f32"),
        concat!($base, "_f32_bf16"),
        concat!($base, "_f32_f32"),
    )+]};
}

const GEMM_ENTRIES: [&str; 16] =
    io_entries!("pbf16_gemm", "pbf16_gemm_bm64", "pbf16_gu", "pbf16_gu_bm64");

fn gemm_entry(x_f32: bool, out_f32: bool, fused: bool, tile_m: usize) -> &'static str {
    let idx = (usize::from(fused) << 3)
        | (usize::from(tile_m == BM_SMALL) << 2)
        | (usize::from(x_f32) << 1)
        | usize::from(out_f32);
    GEMM_ENTRIES[idx]
}

/// Grouped BF16/MXFP8 Tensor-Core GEMM over expert-sorted picks.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.fused { "pbf16_gu" } else { "pbf16_gemm" },
    sizes = [self.rows, self.n, self.k],
    work = self.rows * self.n * self.k * if self.fused { 2 } else { 1 },
    accepts = gemm_accepts,
    emits = gemm_emits,
    needs = tile_needs(gemm_smem(self.tile_m, self.w_mxfp8, self.mx8_tc), THREADS, self.mx8_tc),
    order = Order::PerConfig,
    source = gemm_source(self),
    launches = gemm_launches,
    load = gemm_load, load_key = tessera_lower::load_key(((self.rows, self.n, self.k, self.count, self.stride, self.offset, self.repeat), (self.tile_m, self.max_tiles, self.sort_blocks, self.min_blocks, self.group_m, self.fused, self.x_f32, self.w_mxfp8, self.mx8_tc, self.shared), self.out_form.name())),
    unproven,
)]
struct PickedBf16 {
    rows: usize,
    n: usize,
    k: usize,
    count: usize,
    stride: usize,
    offset: usize,
    repeat: usize,
    tile_m: usize,
    max_tiles: usize,
    sort_blocks: usize,
    min_blocks: Option<u32>,
    group_m: Option<u32>,
    fused: bool,
    x_f32: bool,
    w_mxfp8: bool,
    mx8_tc: bool,
    shared: bool,
    out_form: &'static dyn Stored,
}

fn gemm_accepts(k: &PickedBf16, input: usize, form: &dyn Stored) -> bool {
    let sort_idx = if k.fused { 3 } else { 2 };
    if input == 0 {
        form.name() == if k.x_f32 { "f32" } else { "bf16" }
    } else if input < sort_idx {
        form.name() == if k.w_mxfp8 { "mxfp8" } else { "bf16" }
    } else {
        form.name() == "u32"
    }
}

fn gemm_emits(k: &PickedBf16, form: &dyn Stored) -> bool {
    form.name() == k.out_form.name()
}

fn gemm_load(k: &PickedBf16, _: usize) -> Option<Load> {
    let n_tile = if k.fused { 64 } else { TILE };
    let active = k.count.min(k.rows);
    let est_tiles = k.rows.div_ceil(k.tile_m).max(active);
    let groups = k.n.div_ceil(n_tile) * est_tiles;
    let w_factor = if k.fused { 2 } else { 1 };
    let w_row = if k.w_mxfp8 { (k.k / 32) * 33 } else { 2 * k.k };
    let x_bytes = if k.x_f32 { 4 } else { 2 };
    let reads = vec![
        (w_factor * active * k.n * w_row) as f64,
        (x_bytes * (k.rows / k.repeat) * k.k) as f64,
    ];
    let is_mx8 = k.w_mxfp8;
    let x_loads = (k.tile_m / BM_SMALL) as f64 * if k.x_f32 { 2.0 } else { 1.0 };
    let w_loads = if is_mx8 { 1.0 } else { 2.0 };
    let mut load = Load {
        threads: groups * THREADS,
        group: THREADS,
        trips: (k.k / BK) as f64,
        reads,
        written: k.out_form.bytes(k.rows * k.n) as f64,
        flight: 1024.0,
        ..Load::default()
    };
    load.trip.loads = x_loads + w_loads;
    load.trip.width = 16.0;
    load.trip.fresh = 1.0;
    if is_mx8 && !k.mx8_tc {
        load.trip.e4m3 = 16.0;
    }
    Some(load)
}

fn gemm_launches(k: &PickedBf16, step: &Step) -> Vec<Launch> {
    let (n_tile, pre_idx) = if k.fused { (64, 3) } else { (TILE, 2) };
    let off_start = k.sort_blocks * k.count;
    let make_args = |k_arg: usize, repeat_arg: usize| {
        let mut args = vec![step.read(0), step.read(1)];
        if k.fused {
            args.push(step.read(2));
        }
        args.extend([
            Arg::at(step.reads[pre_idx], off_start),
            step.read(pre_idx + 1),
            Arg::at(step.reads[pre_idx], off_start + k.count + 1),
            step.out(),
            Arg::count(k.n),
            Arg::count(k_arg),
            Arg::count(k.stride),
        ]);
        if !k.fused {
            args.push(Arg::count(k.offset));
        }
        args.push(Arg::count(repeat_arg));
        args
    };
    let main = Launch {
        args: make_args(k.k, k.repeat),
        shape: Shape::grid((k.n.div_ceil(n_tile), k.max_tiles), THREADS),
    };
    if !k.shared {
        return vec![main];
    }
    let total_v4 = (k.rows * k.n) >> if k.out_form.name() == "f32" { 2 } else { 3 };
    let zero = Launch {
        args: make_args(k.rows, 0),
        shape: Shape::grid((total_v4.div_ceil(THREADS), 1), THREADS),
    };
    vec![zero, main]
}

struct PickSite {
    x: T,
    w: T,
    ids: T,
    rows: usize,
    n: usize,
    k: usize,
    count: usize,
    first: usize,
    shared: bool,
    repeat: usize,
    x_f32: bool,
    w_mxfp8: bool,
    mx8_tc_ok: bool,
}

fn match_bf16_pick(tree: &Tree, mat: T, n_align: usize) -> Option<PickSite> {
    let node = tree.node(mat);
    if node.term != Term::Op(Op::Matmul) {
        return None;
    }
    let (x, pick) = (node.args[0], node.args[1]);
    let pnode = tree.node(pick);
    if pnode.term != Term::Op(Op::Select(Select::Gather)) || tree.root(pick) {
        return None;
    }
    let (w, ids) = (pnode.args[0], pnode.args[1]);
    let w_name = tree.node(w).form.name();
    if !matches!(w_name, "bf16" | "mxfp8") || !tree.leaf(w) || tree.node(ids).form.name() != "u32" {
        return None;
    }
    let w_mxfp8 = w_name == "mxfp8";
    let (first, shared) = match tree.share(w).and_then(|s| s.first_axis0()) {
        Some(f) => (f, true),
        None => (0, false),
    };
    let x_form = tree.node(x).form;
    if !is_plain_float(x_form) {
        return None;
    }
    let x_f32 = x_form.name() == "f32";
    let &[count, n, k] = tree.node(w).shape.as_slice() else {
        return None;
    };
    if count == 0 || count > MAX_EXPERTS || !n.is_multiple_of(n_align) || !k.is_multiple_of(BK) {
        return None;
    }
    let rows = tree.elements(ids);
    let x_rows = tree.elements(x) / k;
    let tune = Tune::at(&tree.knobs, crate::plan_target(tree, x_rows));
    if rows < tune.min_rows()
        || rows < count.saturating_mul(tune.min_rows_per_expert())
        || x_rows == 0
        || !rows.is_multiple_of(x_rows)
    {
        return None;
    }
    let mx8_tc_ok = w_mxfp8
        && tree.compute_at(mat) == Compute::Bf16
        && tessera_device::sm_arch(&tree.chip).is_some_and(|v| v >= 120);
    Some(PickSite {
        x,
        w,
        ids,
        rows,
        n,
        k,
        count,
        first,
        shared,
        repeat: rows / x_rows,
        x_f32,
        w_mxfp8,
        mx8_tc_ok,
    })
}

fn build_drafts(
    tree: &Tree,
    site: &PickSite,
    out_form: &'static dyn Stored,
    w_up: Option<T>,
    mx8_tc_ok: bool,
) -> Vec<Draft> {
    let tune = Tune::at(
        &tree.knobs,
        crate::plan_target(tree, site.rows / site.repeat),
    );
    let u = |v: Option<usize>| v.map(|x| x as u32);
    let sort_blocks = tune.sort_blocks();
    let tile_m = picked_bm(tune, &tree.chip, site.rows, site.count);
    let max_tiles = site.count + site.rows.div_ceil(tile_m);
    let mx8_tc = mx8_tc_ok
        && tune.mx8_tc() != 0
        && site.rows >= site.count.saturating_mul(tune.mx8_tc_min_rpe());
    let hist = SortHist {
        rows: site.rows,
        count: site.count,
        first: site.first,
        sort_blocks,
        min_blocks: u(tune.hist_min_blocks()),
    };
    let prefix = SortPrefix {
        count: site.count,
        max_tiles,
        sort_blocks,
        tile_m,
        min_blocks: u(tune.prefix_min_blocks()),
    };
    let scatter = SortScatter {
        rows: site.rows,
        count: site.count,
        first: site.first,
        sort_blocks,
        min_blocks: u(tune.scatter_min_blocks()),
    };
    let gemm = PickedBf16 {
        rows: site.rows,
        n: site.n,
        k: site.k,
        count: site.count,
        stride: site.n,
        offset: 0,
        repeat: site.repeat,
        tile_m,
        max_tiles,
        sort_blocks,
        min_blocks: u(tune.min_blocks()),
        group_m: u(tune.group_m()),
        fused: w_up.is_some(),
        x_f32: site.x_f32,
        w_mxfp8: site.w_mxfp8,
        mx8_tc,
        shared: site.shared,
        out_form,
    };
    let prefix_len = sort_blocks * site.count + site.count + 1 + 1 + 2 * max_tiles;
    let mut gemm_reads = vec![Read::Node(site.x), Read::Node(site.w)];
    if let Some(wu) = w_up {
        gemm_reads.push(Read::Node(wu));
    }
    gemm_reads.extend([Read::Draft(1), Read::Draft(2)]);
    vec![
        Draft::new(hist, [Read::Node(site.ids)], sort_blocks * site.count),
        Draft::new(prefix, [Read::Draft(0)], prefix_len),
        Draft::new(scatter, [Read::Node(site.ids), Read::Draft(1)], site.rows),
        Draft::new(gemm, gemm_reads, site.rows * site.n),
    ]
}

fn match_fused_gu(tree: &Tree, at: T, out_form: &'static dyn Stored) -> Option<Vec<Draft>> {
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
        let gate_mat = cnode.args[0];
        if tree.root(gate_mat) {
            continue;
        }
        let (Some(gs), Some(us)) = (
            match_bf16_pick(tree, gate_mat, 64),
            match_bf16_pick(tree, other, 64),
        ) else {
            continue;
        };
        let key = |s: &PickSite| (s.x, s.ids, s.n, s.k, s.count, s.first, s.shared, s.w_mxfp8);
        if key(&gs) == key(&us) {
            let mx8_ok = gs.mx8_tc_ok && us.mx8_tc_ok;
            return Some(build_drafts(tree, &gs, out_form, Some(us.w), mx8_ok));
        }
    }
    None
}

/// Proposes grouped BF16 Tensor-Core MoE matmuls on CUDA.
pub(crate) fn propose_picked_bf16(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let out_form = tree.node(at).form;
    if !is_plain_float(out_form) {
        return None;
    }
    if let Some(drafts) = match_fused_gu(tree, at, out_form) {
        return Some(drafts);
    }
    let site = match_bf16_pick(tree, at, 64)?;
    Some(build_drafts(tree, &site, out_form, None, site.mx8_tc_ok))
}

cuda_rule!("picked_bf16", propose_picked_bf16);
