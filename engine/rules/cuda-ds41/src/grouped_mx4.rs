//! Blackwell MXFP4 grouped MoE Tensor-Core rule with clamped SwiGLU.

use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::{Act, Op, Order, Select, Stage};
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Compute, Draft, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Term, Tree,
    load_key, plan_target,
};

const KERNEL: &str = include_str!("grouped_mx4.cu");
const SORT_BLOCKS: usize = 64;
const MAX_EXPERTS: usize = 1024;
const TILE: usize = 128;
const BM_SMALL: usize = 64;
const THREADS: usize = 256;
const BK: usize = 32;

tessera_device::device_module!(mx4_source = Cuda("ds41_grouped_mx4.cu", KERNEL));

tessera_registry::knob_table! {
    kernel "cuda_grouped_mx4" as Mx4Tune;
    enabled = 1, knob 0..=1;
    min_rows = 16, knob 1..=1024;
    min_rows = 32, chip "sm_121";
    min_rpe = 4, knob 0..=4096;
    min_rpe = 1, chip "sm_121";
    sort_blocks = SORT_BLOCKS, knob 1..=1024;
    min_blocks, knob 1..=16, unset;
    group_m, knob 1..=64, unset;
    bm, knob 64..=128, unset;
    bm128_rpe, knob 0..=4096, unset;
    bm128_rpe = 49, chip "sm_121";
    down_mix = 1, knob 0..=1;
}

const fn mx4_smem(tile_m: usize) -> usize {
    2 * tile_m * 16 * 4 + 2 * TILE * 16 * 4 + 3 * tile_m * 4
}

fn plain_float(form: &dyn Stored) -> bool {
    matches!(form.name(), "f32" | "bf16")
}

fn u32_only<K>(_: &K, form: &dyn Stored) -> bool {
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
struct SortHist {
    rows: usize,
    count: usize,
    first: usize,
    sort_blocks: usize,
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
struct SortPrefix {
    count: usize,
    max_tiles: usize,
    sort_blocks: usize,
    tile_m: usize,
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
struct SortScatter {
    rows: usize,
    count: usize,
    first: usize,
    sort_blocks: usize,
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
struct QuantX {
    x_rows: usize,
    k: usize,
    x_f32: bool,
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

macro_rules! mx4_entries {
    ($($base:literal),+) => {[$(
        concat!($base, "_bf16"),
        concat!($base, "_f32"),
    )+]};
}

const GEMM_ENTRIES: [&str; 12] = mx4_entries!(
    "ds41_mx4_gemm",
    "ds41_mx4_gemm_bm64",
    "ds41_mx4_gu",
    "ds41_mx4_gu_bm64",
    "ds41_mx4_dmix",
    "ds41_mx4_dmix_bm64"
);

fn gemm_entry(out_f32: bool, mode: usize, tile_m: usize) -> &'static str {
    let idx = (mode << 2) | (usize::from(tile_m == BM_SMALL) << 1) | usize::from(out_f32);
    GEMM_ENTRIES[idx]
}

fn gemm_source(k: &GroupedMx4) -> Source {
    let mode = if k.fused {
        1
    } else if k.dmix_topk > 0 {
        2
    } else {
        0
    };
    let entry = gemm_entry(k.out_form.name() == "f32", mode, k.tile_m);
    let defs = [
        k.min_blocks.map(|mb| ("DS41_MX4_MIN_BLOCKS", mb as usize)),
        k.group_m.map(|gm| ("DS41_MX4_GM", gm as usize)),
    ]
    .into_iter()
    .flatten();
    tessera_device::cuda_source_with(mx4_source(), entry, defs)
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.fused { "ds41_mx4_gu" } else if self.dmix_topk > 0 { "ds41_mx4_dmix" } else { "ds41_mx4_gemm" },
    sizes = [self.rows, self.n, self.k],
    work = self.rows * self.n * self.k * if self.fused { 2 } else { 1 },
    accepts = gemm_accepts,
    emits = gemm_emits,
    needs = Needs { mxfp8_tile: true, ..needs(Backend::Cuda, mx4_smem(self.tile_m), THREADS) },
    order = Order::PerConfig,
    source = gemm_source(self),
    launches = gemm_launches,
    load = gemm_load,
    load_key = load_key((
        (self.rows, self.n, self.k, self.count, self.stride, self.offset, self.repeat),
        (self.tile_m, self.max_tiles, self.sort_blocks, self.min_blocks, self.group_m),
        (self.fused, self.shared, self.swiglu_lim, self.dmix_topk, self.g_bf16, self.out_form.name()),
    )),
    unproven,
)]
struct GroupedMx4 {
    out_form: &'static dyn Stored,
    fused: bool,
    shared: bool,
    g_bf16: bool,
    swiglu_lim: u32,
    dmix_topk: usize,
    tile_m: usize,
    max_tiles: usize,
    sort_blocks: usize,
    min_blocks: Option<u32>,
    group_m: Option<u32>,
    rows: usize,
    n: usize,
    k: usize,
    count: usize,
    stride: usize,
    offset: usize,
    repeat: usize,
}

fn gemm_accepts(k: &GroupedMx4, input: usize, form: &dyn Stored) -> bool {
    let sort_idx = if k.fused || k.dmix_topk > 0 { 3 } else { 2 };
    if input == 0 {
        form.name() == "u32"
    } else if input == 2 && k.dmix_topk > 0 {
        form.name() == if k.g_bf16 { "bf16" } else { "f32" }
    } else if input < sort_idx {
        form.name() == "mxfp4"
    } else {
        form.name() == "u32"
    }
}

fn gemm_emits(k: &GroupedMx4, form: &dyn Stored) -> bool {
    form.name() == k.out_form.name()
}

fn gemm_load(k: &GroupedMx4, _: usize) -> Option<Load> {
    let n_tile = if k.fused { 64 } else { TILE };
    let active = k.count.min(k.rows);
    let est_tiles = k.rows.div_ceil(k.tile_m).max(active);
    let groups = k.n.div_ceil(n_tile) * est_tiles;
    let w_factor = if k.fused { 2 } else { 1 };
    let w_row = (k.k / 32) * 17;
    let in_rows = k.rows / k.repeat;
    let reads = vec![
        (w_factor * active * k.n * w_row) as f64,
        (in_rows * (k.k + k.k / BK)) as f64,
    ];
    let x_loads = (k.tile_m / BM_SMALL) as f64 * 0.5;
    let out_rows = k.rows.checked_div(k.dmix_topk).unwrap_or(k.rows);
    let mut load = Load {
        threads: groups * THREADS,
        group: THREADS,
        trips: (k.k / BK) as f64,
        reads,
        written: k.out_form.bytes(out_rows * k.n) as f64,
        flight: 1024.0,
        ..Load::default()
    };
    load.trip.loads = x_loads + 0.5;
    load.trip.width = 16.0;
    load.trip.fresh = 1.0;
    Some(load)
}

fn gemm_launches(k: &GroupedMx4, step: &Step) -> Vec<Launch> {
    let n_tile = if k.fused { 64 } else { TILE };
    let pre_idx = if k.fused || k.dmix_topk > 0 { 3 } else { 2 };
    let off_start = k.sort_blocks * k.count;
    let in_rows = k.rows / k.repeat;
    let xs_off = in_rows * (k.k / 4);
    let lim = f32::from_bits(k.swiglu_lim);
    let make_args = |k_arg: usize, repeat_arg: usize| {
        let mut args = vec![step.read(0), Arg::at(step.reads[0], xs_off), step.read(1)];
        if k.fused || k.dmix_topk > 0 {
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
        if k.fused {
            args.push(Arg::value(&lim));
        } else if k.dmix_topk > 0 {
            args.push(Arg::count(usize::from(k.g_bf16)));
            args.push(Arg::count(k.dmix_topk));
        }
        args
    };
    let main = Launch {
        args: make_args(k.k, k.repeat),
        shape: Shape::grid((k.n.div_ceil(n_tile), k.max_tiles), THREADS),
    };
    if !k.shared && k.dmix_topk == 0 {
        return vec![main];
    }
    let out_rows = k.rows.checked_div(k.dmix_topk).unwrap_or(k.rows);
    let total_v4 = (out_rows * k.n) >> if k.out_form.name() == "f32" { 2 } else { 3 };
    let zero = Launch {
        args: make_args(out_rows, 0),
        shape: Shape::grid((total_v4.div_ceil(THREADS), 1), THREADS),
    };
    vec![zero, main]
}

pub(crate) struct PickSite {
    pub(crate) x: T,
    pub(crate) w: T,
    pub(crate) ids: T,
    pub(crate) rows: usize,
    pub(crate) n: usize,
    pub(crate) k: usize,
    pub(crate) count: usize,
    pub(crate) first: usize,
    pub(crate) shared: bool,
    pub(crate) repeat: usize,
    pub(crate) x_f32: bool,
}

fn match_pick_raw(tree: &Tree, mat: T, n_align: usize) -> Option<PickSite> {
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
    if tree.node(w).form.name() != "mxfp4" || !tree.leaf(w) || tree.node(ids).form.name() != "u32" {
        return None;
    }
    let (first, shared) = match tree.share(w).and_then(|s| s.first_axis0()) {
        Some(f) => (f, true),
        None => (0, false),
    };
    let x_form = tree.node(x).form;
    if !plain_float(x_form) {
        return None;
    }
    let &[count, n, k] = tree.node(w).shape.as_slice() else {
        return None;
    };
    if count == 0 || count > MAX_EXPERTS || !n.is_multiple_of(n_align) || !k.is_multiple_of(BK) {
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
        n,
        k,
        count,
        first,
        shared,
        repeat: rows / x_rows,
        x_f32: x_form.name() == "f32",
    })
}

fn match_pick(tree: &Tree, mat: T, n_align: usize) -> Option<PickSite> {
    if !tessera_device::sm_arch(&tree.chip).is_some_and(|v| v >= 120)
        || tree.compute_at(mat) != Compute::Bf16
    {
        return None;
    }
    let site = match_pick_raw(tree, mat, n_align)?;
    let x_rows = site.rows / site.repeat;
    let tune = Mx4Tune::at(&tree.knobs, plan_target(tree, x_rows));
    if tune.enabled() == 0
        || site.rows < tune.min_rows()
        || site.rows < site.count.saturating_mul(tune.min_rpe())
    {
        return None;
    }
    Some(site)
}

fn build_drafts(
    tree: &Tree,
    site: &PickSite,
    out_form: &'static dyn Stored,
    w_up: Option<T>,
    swiglu_lim: f32,
    dmix: Option<(T, bool, usize)>,
) -> Vec<Draft> {
    let x_rows = dmix.map_or(site.rows / site.repeat, |(_, _, tk)| site.rows / tk);
    let tune = Mx4Tune::at(&tree.knobs, plan_target(tree, x_rows));
    let u = |v: Option<usize>| v.map(|x| x as u32);
    let sort_blocks = tune.sort_blocks();
    let tile_m = match (tune.bm(), tune.bm128_rpe()) {
        (Some(v), _) if v >= TILE => TILE,
        (Some(_), _) => BM_SMALL,
        (None, Some(r)) if site.rows < site.count.saturating_mul(r) => BM_SMALL,
        (None, _) => TILE,
    };
    let max_tiles = site.count + site.rows.div_ceil(tile_m);
    let in_rows = site.rows / site.repeat;
    let quant = QuantX {
        x_rows: in_rows,
        k: site.k,
        x_f32: site.x_f32,
    };
    let q_words = in_rows * (site.k / 4) + (in_rows * (site.k / BK)).div_ceil(4);
    let hist = SortHist {
        rows: site.rows,
        count: site.count,
        first: site.first,
        sort_blocks,
    };
    let prefix = SortPrefix {
        count: site.count,
        max_tiles,
        sort_blocks,
        tile_m,
    };
    let scatter = SortScatter {
        rows: site.rows,
        count: site.count,
        first: site.first,
        sort_blocks,
    };
    let (g_bf16, dmix_topk) = dmix.map_or((false, 0), |(_, gb, tk)| (gb, tk));
    let gemm = GroupedMx4 {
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
        shared: site.shared,
        g_bf16,
        swiglu_lim: swiglu_lim.to_bits(),
        dmix_topk,
        out_form,
    };
    let prefix_len = sort_blocks * site.count + site.count + 1 + 1 + 2 * max_tiles;
    let mut gemm_reads = vec![Read::Draft(0), Read::Node(site.w)];
    if let Some(wu) = w_up {
        gemm_reads.push(Read::Node(wu));
    } else if let Some((g, _, _)) = dmix {
        gemm_reads.push(Read::Node(g));
    }
    gemm_reads.extend([Read::Draft(2), Read::Draft(3)]);
    let out_elems = if dmix_topk > 0 {
        x_rows * site.n
    } else {
        site.rows * site.n
    };
    vec![
        Draft::new(quant, [Read::Node(site.x)], q_words),
        Draft::new(hist, [Read::Node(site.ids)], sort_blocks * site.count),
        Draft::new(prefix, [Read::Draft(1)], prefix_len),
        Draft::new(scatter, [Read::Node(site.ids), Read::Draft(2)], site.rows),
        Draft::new(gemm, gemm_reads, out_elems),
    ]
}

fn peel_up_clamp(tree: &Tree, node: T, lim: f32) -> Option<T> {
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

pub(crate) fn match_swiglu_pair(tree: &Tree, at: T) -> Option<(PickSite, T, f32)> {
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
            match_pick_raw(tree, gate_mat, 1),
            match_pick_raw(tree, up_mat, 1),
        ) else {
            continue;
        };
        let key = |s: &PickSite| (s.x, s.ids, s.n, s.k, s.count, s.first, s.shared);
        if key(&gs) == key(&us) {
            return Some((gs, us.w, lim));
        }
    }
    None
}

fn match_fused(tree: &Tree, at: T, out_form: &'static dyn Stored) -> Option<Vec<Draft>> {
    let (gs, w_up, lim) = match_swiglu_pair(tree, at)?;
    if !tessera_device::sm_arch(&tree.chip).is_some_and(|v| v >= 120)
        || !gs.n.is_multiple_of(64)
        || tree.compute_at(at) != Compute::Bf16
    {
        return None;
    }
    let x_rows = gs.rows / gs.repeat;
    let tune = Mx4Tune::at(&tree.knobs, plan_target(tree, x_rows));
    if tune.enabled() == 0
        || gs.rows < tune.min_rows()
        || gs.rows < gs.count.saturating_mul(tune.min_rpe())
    {
        return None;
    }
    Some(build_drafts(tree, &gs, out_form, Some(w_up), lim, None))
}

fn match_down_mix(tree: &Tree, at: T, out_form: &'static dyn Stored) -> Option<Vec<Draft>> {
    if !tessera_device::sm_arch(&tree.chip).is_some_and(|v| v >= 120)
        || tree.compute_at(at) != Compute::Bf16
    {
        return None;
    }
    let node = tree.node(at);
    let Term::Op(Op::Mix(axis)) = node.term else {
        return None;
    };
    let down = node.args[0];
    let gates = *node.args.get(1)?;
    if tree.root(down) {
        return None;
    }
    let g_form = tree.node(gates).form;
    if !plain_float(g_form) {
        return None;
    }
    let dnode = tree.node(down);
    let ax = axis as usize;
    if ax + 2 != dnode.shape.len() {
        return None;
    }
    let x_rows: usize = dnode.shape[..ax].iter().product();
    let top_k = dnode.shape[ax];
    let n = dnode.shape[ax + 1];
    if x_rows == 0 || top_k == 0 || tree.elements(gates) != x_rows * top_k {
        return None;
    }
    let site = match_pick_raw(tree, down, 64)?;
    if site.repeat != 1 || site.rows != x_rows * top_k || site.n != n {
        return None;
    }
    let tune = Mx4Tune::at(&tree.knobs, plan_target(tree, x_rows));
    if tune.enabled() == 0
        || tune.down_mix() == 0
        || site.rows < tune.min_rows()
        || site.rows < site.count.saturating_mul(tune.min_rpe())
    {
        return None;
    }
    let g_bf16 = g_form.name() == "bf16";
    Some(build_drafts(
        tree,
        &site,
        out_form,
        None,
        0.0,
        Some((gates, g_bf16, top_k)),
    ))
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let out_form = tree.node(at).form;
    if !plain_float(out_form) {
        return None;
    }
    if let Some(drafts) = match_fused(tree, at, out_form) {
        return Some(drafts);
    }
    if let Some(drafts) = match_down_mix(tree, at, out_form) {
        return Some(drafts);
    }
    let site = match_pick(tree, at, 64)?;
    Some(build_drafts(tree, &site, out_form, None, 0.0, None))
}

cuda_rule!("cuda_grouped_mx4", propose);
