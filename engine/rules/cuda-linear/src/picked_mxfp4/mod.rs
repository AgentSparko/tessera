//! CUDA warp-cooperative direct and expert-grouped MXFP4 picked matmul rules.

use crate::gemv_mxfp8::match_relu2;
use crate::plain_bf16;
use tessera_device::{Backend, cuda_rule, io_defs, needs};
use tessera_graph::Order;
use tessera_linear::io::x_accepts;
use tessera_lower::form::{Load as Stored, writable};
use tessera_lower::sites;
use tessera_lower::{
    Draft, Kernel, Launch, Load, Ops, Read, Shape, Source, Step, T, Tree, load_key, plan_target,
};

const SRC: &str = include_str!("picked_mxfp4.cu");
const WIDE_WARPS: usize = 4;
const SMEM_U32_PER_WARP: usize = 140;
const WIDE_SMEM: usize = WIDE_WARPS * SMEM_U32_PER_WARP * 4;
const SORT_THREADS: usize = 256;
const SORT_SMEM: usize = 2064 * 4;
const GRP_BM: usize = 4;
const GRP_MAX_BLK: u32 = 4;

pub(crate) const MAX_ROWS: usize = (u32::MAX as usize) - 256;
pub(crate) const MAX_N: usize = (u32::MAX as usize) - 256;
pub(crate) const MAX_K: usize = (u32::MAX as usize) - 1024;

tessera_device::device_module!(
    picked_mxfp4_source,
    picked_mxfp4_source_with = Cuda("picked_mxfp4.kernel", SRC, crate::LINEAR_UTIL)
);

tessera_kernel_registry::knob_table! {
    kernel "cuda_picked_mxfp4" as PickedMx4Tune;
    group_min_rows = 16, knob 1..=4096;
    narrow_max_n = 256, knob 0..=1024;
    bf16_narrow_n, knob 0..=1024, unset;
    bf16_narrow_n = 1024, chip "sm_121";
    evict = 1, knob 0..=2;
    evict = 2, chip "sm_121";
    min_blocks, knob 1..=6, unset;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum DecKind {
    Wide,
    Nar4,
    Nar8,
}

impl DecKind {
    fn warps(self) -> usize {
        match self {
            Self::Wide | Self::Nar4 => 4,
            Self::Nar8 => 8,
        }
    }

    fn threads(self) -> usize {
        self.warps() * 32
    }

    fn smem(self) -> usize {
        match self {
            Self::Wide => WIDE_SMEM,
            Self::Nar4 | Self::Nar8 => (self.warps() * SMEM_U32_PER_WARP + self.warps()) * 4,
        }
    }

    fn meta(self) -> (&'static str, usize, &'static str, u32) {
        match self {
            Self::Wide => ("cuda_picked_mxfp4_dec_wide", 1, "MX4_WIDE_BLK", 6),
            Self::Nar4 => ("cuda_picked_mxfp4_dec_nar4", 2, "MX4_NAR4_BLK", 6),
            Self::Nar8 => ("cuda_picked_mxfp4_dec_nar8", 3, "MX4_NAR8_BLK", 3),
        }
    }

    fn across(self, n: usize) -> usize {
        match self {
            Self::Wide => n.div_ceil(WIDE_WARPS),
            Self::Nar4 | Self::Nar8 => n,
        }
    }
}

pub(crate) fn max_tiles(rows: usize, count: usize) -> Option<usize> {
    let buckets = count.checked_add(1)?;
    let bound = (rows / GRP_BM).checked_add(buckets)?;
    Some(rows.min(bound))
}

pub(crate) fn meta_len(rows: usize, count: usize) -> Option<usize> {
    let tiles = max_tiles(rows, count)?;
    let buckets = count.checked_add(1)?;
    let base = 1usize
        .checked_add(tiles.checked_mul(3)?)?
        .checked_add(rows)?;
    if buckets <= 1024 {
        Some(base)
    } else {
        base.checked_add(buckets.checked_mul(2)?)
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn check_bounds(
    rows: usize,
    n: usize,
    k: usize,
    count: usize,
    stride: usize,
    offset: usize,
    repeat: usize,
    first: usize,
) -> Option<()> {
    if rows == 0
        || rows > MAX_ROWS
        || n == 0
        || n > MAX_N
        || k == 0
        || k > MAX_K
        || !k.is_multiple_of(32)
        || count == 0
        || stride == 0
        || repeat == 0
        || !rows.is_multiple_of(repeat)
    {
        return None;
    }
    if offset.checked_add(n)? > stride {
        return None;
    }
    u32::try_from(rows).ok()?;
    u32::try_from(n).ok()?;
    u32::try_from(k).ok()?;
    u32::try_from(count).ok()?;
    u32::try_from(stride).ok()?;
    u32::try_from(offset).ok()?;
    u32::try_from(repeat).ok()?;
    u32::try_from(first).ok()?;
    let x_rows = rows / repeat;
    x_rows.checked_mul(k)?.checked_mul(4)?;
    let row_bytes = (k / 32).checked_mul(17)?;
    count.checked_mul(stride)?.checked_mul(row_bytes)?;
    rows.checked_mul(n)?.checked_mul(4)?;
    Some(())
}

fn common_defs(
    base: Vec<(&'static str, usize)>,
    k: usize,
    x_bf16: bool,
    y_bf16: bool,
    relu2: bool,
    mid_bf16: bool,
    evict: u32,
) -> Vec<(&'static str, usize)> {
    let mut defs = io_defs(base, x_bf16, y_bf16, false);
    if evict != 1 {
        defs.push(("MX4_EVICT", evict as usize));
    }
    if relu2 {
        defs.push(("MX4_RELU2", 1));
        if mid_bf16 {
            defs.push(("MID_BF16", 1));
        }
    }
    if k < 1024 {
        defs.push(("MX4_NO_MAIN", 1));
    }
    if k.is_multiple_of(512) {
        defs.push(("MX4_K512", 1));
    }
    if k.is_multiple_of(1024) {
        defs.push(("MX4_K1024", 1));
    }
    defs
}

/// Direct warp-cooperative CUDA picked MXFP4 kernel (thin rows / ungrouped).
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_picked_mxfp4",
    sizes = [self.rows, self.n, self.k],
    work = self.rows * self.n * self.k,
    accepts = dec_accepts,
    emits = x_accepts(self.y_bf16, form),
    needs = needs(Backend::Cuda, self.kind.smem(), self.kind.threads()),
    order = Order::PerConfig,
    source = dec_source(self),
    launches = dec_launches,
    shape = Shape::grid((self.kind.across(self.n), self.rows), self.kind.threads()),
    load = dec_load,
    load_key = load_key((
        (self.kind, self.rows, self.n, self.k, self.count, self.stride, self.offset, self.repeat),
        (self.first, self.x_bf16, self.y_bf16, self.relu2, self.mid_bf16, self.evict, self.min_blocks, self.form.name()),
    )),
    unproven,
)]
struct CudaPickedMxfp4Dec {
    kind: DecKind,
    rows: usize,
    n: usize,
    k: usize,
    count: usize,
    stride: usize,
    offset: usize,
    repeat: usize,
    first: usize,
    x_bf16: bool,
    y_bf16: bool,
    relu2: bool,
    mid_bf16: bool,
    evict: u32,
    min_blocks: Option<u32>,
    form: &'static dyn Stored,
}

fn dec_accepts(k: &CudaPickedMxfp4Dec, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => plain_bf16(form) == Some(k.x_bf16),
        1 => form.name() == k.form.name(),
        2 => form.name() == "u32",
        _ => false,
    }
}

fn dec_source(k: &CudaPickedMxfp4Dec) -> Source {
    let (entry, kind, blk_def, _) = k.kind.meta();
    let mut defs = vec![("MX4_ONLY_KIND", kind)];
    if let Some(mb) = k.min_blocks {
        defs.push((blk_def, mb as usize));
    }
    let defs = common_defs(defs, k.k, k.x_bf16, k.y_bf16, k.relu2, k.mid_bf16, k.evict);
    picked_mxfp4_source_with(entry, defs)
}

fn dec_launches(k: &CudaPickedMxfp4Dec, step: &Step) -> Vec<Launch> {
    let counts = [k.n, k.k, k.count, k.stride, k.offset, k.repeat, k.first];
    vec![Launch::plain(step, &counts, k.shape().expect("a grid"))]
}

fn mx4_trip_ops(float: f64, held: f64) -> Ops {
    Ops {
        float,
        int: 20.0,
        loads: 1.5,
        width: 16.0,
        fresh: 1.0,
        shared: 1.0,
        held,
        e2m1: 32.0,
        ..Ops::default()
    }
}

fn dec_load(k: &CudaPickedMxfp4Dec, _: usize) -> Option<Load> {
    let x_elem = if k.x_bf16 { 2 } else { 4 };
    let y_elem = if k.y_bf16 { 2 } else { 4 };
    let x_rows = k.rows / k.repeat;
    let groups = k.kind.across(k.n) * k.rows;
    let threads = k.kind.threads();
    let step_k = match k.kind {
        DecKind::Wide => 1024.0,
        DecKind::Nar4 => 4096.0,
        DecKind::Nar8 => 8192.0,
    };
    Some(Load {
        threads: groups * threads,
        group: threads,
        trips: (k.k as f64 / step_k).max(1.0),
        trip: mx4_trip_ops(24.0, 48.0),
        reads: vec![
            k.form.bytes(k.rows * k.n * k.k) as f64,
            (x_elem * x_rows * k.k) as f64,
            (4 * k.rows) as f64,
        ],
        written: (y_elem * k.rows * k.n) as f64,
        flight: 256.0,
        group_bytes: k.kind.smem() as f64,
    })
}

/// Groups routed MXFP4 picks into `BM=4` tiles plus OOB.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_picked_mxfp4_group",
    sizes = [self.rows, self.count, GRP_BM],
    work = self.rows + self.count,
    accepts = grp_meta_accepts,
    emits = u32_only,
    needs = needs(Backend::Cuda, SORT_SMEM, SORT_THREADS),
    order = Order::PerConfig,
    source = picked_mxfp4_source_with("cuda_picked_mxfp4_group", [("MX4_ONLY_KIND", 4)]),
    launches = grp_meta_launches,
    shape = Shape::grid((1, 1), SORT_THREADS),
    load = grp_meta_load,
    load_key = load_key((self.rows, self.count, self.first)),
    shared,
    unproven,
)]
struct CudaPickedMxfp4Group {
    rows: usize,
    count: usize,
    first: usize,
}

fn grp_meta_accepts(_: &CudaPickedMxfp4Group, input: usize, form: &dyn Stored) -> bool {
    input == 0 && form.name() == "u32"
}

fn u32_only<K>(_: &K, form: &dyn Stored) -> bool {
    form.name() == "u32"
}

fn grp_meta_launches(g: &CudaPickedMxfp4Group, step: &Step) -> Vec<Launch> {
    let counts = [g.rows, g.count, g.first, GRP_BM];
    vec![Launch::plain(step, &counts, g.shape().expect("a grid"))]
}

fn grp_meta_load(g: &CudaPickedMxfp4Group, _: usize) -> Option<Load> {
    let out_words = meta_len(g.rows, g.count)?;
    Some(Load {
        threads: SORT_THREADS,
        group: SORT_THREADS,
        trips: g.rows.div_ceil(SORT_THREADS).max(1) as f64,
        reads: vec![(4 * g.rows) as f64],
        written: (4 * out_words) as f64,
        flight: 64.0,
        group_bytes: SORT_SMEM as f64,
        ..Load::default()
    })
}

/// Expert-grouped `BM=4` warp-cooperative CUDA picked MXFP4 kernel.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_picked_mxfp4_grp",
    sizes = [self.rows, self.n, self.k],
    work = self.rows * self.n * self.k,
    accepts = grp_accepts,
    emits = x_accepts(self.y_bf16, form),
    needs = needs(Backend::Cuda, WIDE_SMEM, WIDE_WARPS * 32),
    order = Order::PerConfig,
    source = grp_source(self),
    launches = grp_launches,
    shape = Shape::grid((self.n.div_ceil(WIDE_WARPS), self.max_tiles), WIDE_WARPS * 32),
    load = grp_load,
    load_key = load_key((
        (self.rows, self.n, self.k, self.count, self.stride, self.offset, self.repeat, self.max_tiles),
        (self.x_bf16, self.y_bf16, self.relu2, self.mid_bf16, self.evict, self.min_blocks, self.form.name()),
    )),
    unproven,
)]
struct CudaPickedMxfp4Grp {
    rows: usize,
    n: usize,
    k: usize,
    count: usize,
    stride: usize,
    offset: usize,
    repeat: usize,
    max_tiles: usize,
    x_bf16: bool,
    y_bf16: bool,
    relu2: bool,
    mid_bf16: bool,
    evict: u32,
    min_blocks: Option<u32>,
    form: &'static dyn Stored,
}

fn grp_accepts(k: &CudaPickedMxfp4Grp, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => plain_bf16(form) == Some(k.x_bf16),
        1 => form.name() == k.form.name(),
        2 => form.name() == "u32",
        _ => false,
    }
}

fn grp_source(k: &CudaPickedMxfp4Grp) -> Source {
    let mut defs = vec![("MX4_ONLY_KIND", 5usize)];
    if let Some(mb) = k.min_blocks {
        defs.push(("MX4_GRP_BLK", mb as usize));
    }
    let defs = common_defs(defs, k.k, k.x_bf16, k.y_bf16, k.relu2, k.mid_bf16, k.evict);
    picked_mxfp4_source_with("cuda_picked_mxfp4_grp4", defs)
}

fn grp_launches(k: &CudaPickedMxfp4Grp, step: &Step) -> Vec<Launch> {
    let counts = [k.n, k.k, k.count, k.stride, k.offset, k.repeat, k.max_tiles];
    vec![Launch::plain(step, &counts, k.shape().expect("a grid"))]
}

fn grp_load(k: &CudaPickedMxfp4Grp, _: usize) -> Option<Load> {
    let x_elem = if k.x_bf16 { 2 } else { 4 };
    let y_elem = if k.y_bf16 { 2 } else { 4 };
    let x_rows = k.rows / k.repeat;
    let active = k.rows.min(k.count);
    let est_tiles = k.rows.div_ceil(GRP_BM).max(active);
    let groups = k.n.div_ceil(WIDE_WARPS) * est_tiles;
    let threads = WIDE_WARPS * 32;
    Some(Load {
        threads: groups * threads,
        group: threads,
        trips: (k.k as f64 / 1024.0).max(1.0),
        trip: mx4_trip_ops(40.0, 64.0),
        reads: vec![
            k.form.bytes(est_tiles * k.n * k.k) as f64,
            (x_elem * x_rows * k.k) as f64,
            (4 * meta_len(k.rows, k.count)?) as f64,
        ],
        written: (y_elem * k.rows * k.n) as f64,
        flight: 256.0,
        group_bytes: WIDE_SMEM as f64,
    })
}

fn propose_picked_mxfp4(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let y_bf16 = plain_bf16(writable(tree.node(at).form))?;
    let (mat_t, relu2, mid_bf16) = match match_relu2(tree, at) {
        Some((m, mid)) => (m, true, mid),
        None => (at, false, false),
    };
    let site: sites::Matmul = tree.site(mat_t)?;
    let pick = site.picked?;
    if site.form.name() != "mxfp4" || tree.node(pick.ids).form.name() != "u32" {
        return None;
    }
    let x_bf16 = plain_bf16(tree.node(site.x).form)?;
    let first = pick.first.unwrap_or(0);
    let x_elems = tree.elements(site.x);
    if site.k == 0 || !x_elems.is_multiple_of(site.k) {
        return None;
    }
    let x_rows = x_elems / site.k;
    if x_rows == 0 || !site.m.is_multiple_of(x_rows) || site.m / x_rows != pick.repeat {
        return None;
    }
    if tree.elements(pick.ids) != site.m || tree.elements(at) != site.m.checked_mul(site.n)? {
        return None;
    }
    check_bounds(
        site.m,
        site.n,
        site.k,
        pick.count,
        pick.stride,
        pick.offset,
        pick.repeat,
        first,
    )?;

    let target = plan_target(tree, x_rows);
    let tune = PickedMx4Tune::at(&tree.knobs, target);
    let evict = tune.evict() as u32;
    let min_blocks = tune.min_blocks().map(|v| v as u32);
    let use_grouped = site.m >= tune.group_min_rows();
    if use_grouped
        && let (Some(mt), Some(mlen)) =
            (max_tiles(site.m, pick.count), meta_len(site.m, pick.count))
        && u16::try_from(mt).is_ok()
        && u32::try_from(mlen).is_ok()
        && u32::try_from(site.n.div_ceil(WIDE_WARPS)).is_ok()
    {
        let group = CudaPickedMxfp4Group {
            rows: site.m,
            count: pick.count,
            first,
        };
        let grp = CudaPickedMxfp4Grp {
            rows: site.m,
            n: site.n,
            k: site.k,
            count: pick.count,
            stride: pick.stride,
            offset: pick.offset,
            repeat: pick.repeat,
            max_tiles: mt,
            x_bf16,
            y_bf16,
            relu2,
            mid_bf16,
            evict,
            min_blocks: min_blocks.map(|v| v.min(GRP_MAX_BLK)),
            form: site.form,
        };
        return Some(vec![
            Draft::new(group, [Read::Node(pick.ids)], mlen),
            Draft::new(
                grp,
                [Read::Node(site.x), Read::Node(site.w), Read::Draft(0)],
                site.m * site.n,
            ),
        ]);
    }

    let explicit_narrow = tree
        .knobs
        .lookup_at("cuda_picked_mxfp4", "narrow_max_n", &target)
        .is_some();
    let narrow_max_n = if !explicit_narrow && x_bf16 {
        tune.bf16_narrow_n().unwrap_or(tune.narrow_max_n())
    } else {
        tune.narrow_max_n()
    };
    let kind = if site.n <= narrow_max_n && site.k >= 2048 {
        if site.k >= 4096 {
            DecKind::Nar8
        } else {
            DecKind::Nar4
        }
    } else {
        DecKind::Wide
    };
    u32::try_from(kind.across(site.n)).ok()?;
    u16::try_from(site.m).ok()?;
    let dec = CudaPickedMxfp4Dec {
        kind,
        rows: site.m,
        n: site.n,
        k: site.k,
        count: pick.count,
        stride: pick.stride,
        offset: pick.offset,
        repeat: pick.repeat,
        first,
        x_bf16,
        y_bf16,
        relu2,
        mid_bf16,
        evict,
        min_blocks: min_blocks.map(|v| v.min(kind.meta().3)),
        form: site.form,
    };
    Some(vec![Draft::new(
        dec,
        [site.x, site.w, pick.ids],
        site.m * site.n,
    )])
}

cuda_rule!("cuda_picked_mxfp4", propose_picked_mxfp4);
