//! Fused MXFP4 gate+up+SwiGLU and down+mix CUDA decode rules.

mod zskip;

use crate::picked_group::{GRP_BM, SORT_SMEM, SORT_THREADS, tile_layout};
use tessera_cuda_int8::{match_mix, match_mx4_pick_any, match_swiglu_pair};
use tessera_device::trellis_form::{PickGroup, PickGroupBackend};
use tessera_device::{Backend, cuda_rule, form_bf16, io_defs, needs};
use tessera_graph::Order;
use tessera_lower::form::{Load as Stored, writable};
use tessera_lower::{
    Arg, Compute, Draft, Kernel, Launch, Load, Needs, Ops, Read, Shape, Source, Step, T, Tree,
    load_key, plan_target,
};

const KERNEL: &str = concat!(
    include_str!("picked_mx4.cu"),
    "\n",
    include_str!("picked_mx4/zskip.cuh"),
);
const TC_CUH: &str = include_str!("picked_mx4_tc.cuh");
const PLANAR_CUH: &str = include_str!("picked_mx4_planar.cuh");
const PMX4_LOCAL: &[(&str, &str)] = &[
    ("picked_mx4_tc.cuh", TC_CUH),
    ("picked_mx4_planar.cuh", PLANAR_CUH),
];
const WARPS: usize = 4;
const THREADS: usize = WARPS * 32;
const GU_TC_THREADS: usize = 64;
const GU_SMEM: usize = WARPS * 272 * 4;
const DMIX_COLS: usize = WARPS * 2;
const DMIX_SMEM: usize = WARPS * 164 * 4;
const TC_BM: usize = 16;
const GRP_SMEM: usize = (WARPS * 272 + 4 * 16 + 16) * 4;
const GU_TC_SMEM: usize = 2 * 16 * 68 * 4 * 2 + 2 * 16 * 64 * 2 + 16 * 12;
const DGRP_BN128_THREADS: usize = 256;
const DGRP_BN128_W_SMEM: usize = 8 * 16 * 18 * 17;
const DGRP_TC_SMEM: usize = 16 * 576 * 2 + 4908 * 4 + 16 * 8;

fn dgrp_smem(x_bf16: bool, tc: bool, bn128: bool) -> usize {
    if tc {
        DGRP_TC_SMEM
    } else if bn128 {
        4 * 576 * if x_bf16 { 2 } else { 4 } + DGRP_BN128_W_SMEM + 32
    } else {
        4 * 576 * if x_bf16 { 2 } else { 4 } + (WARPS * 164 + 4 * 64 + 16) * 4
    }
}

tessera_device::device_module!(
    pmx4_src,
    pmx4_src_with = Cuda("ds41_picked_mx4.cu", KERNEL, PMX4_LOCAL)
);

tessera_lower::knob_table! {
    kernel "cuda_ds41_pmx4" as Pmx4Tune;
    enabled = 1, knob 0..=1;
    group_min_rows = 16, knob 1..=4096;
    gu_max_rpe = 4, knob 0..=64;
    gu_max_rpe = 6, chip "sm_121";
    down_mix_max_rows = 16, knob 0..=256;
    dmix_grp = 1, knob 0..=1;
    dmix_min_rows = 16, knob 1..=4096;
    dmix_max_rpe = 4, knob 0..=64;
    dmix_max_rpe = 6, chip "sm_121";
    dgrp_bn128 = 1, knob 0..=1;
    tc = 0, knob 0..=1;
    gu_tc = 0, knob 0..=1;
    evict, knob 0..=3, unset;
    gu_min_blocks, knob 1..=6, unset;
    dmix_min_blocks, knob 1..=6, unset;
    zskip = 0, knob 0..=1;
    zskip_ks = 4, knob 1..=64;
    zskip_max_layers = 0, knob 0..=256;
}

fn mx4_ops(float: f64) -> Ops {
    Ops {
        float,
        int: 16.0,
        loads: 1.2,
        width: 16.0,
        fresh: 1.0,
        shared: 1.0,
        e2m1: 32.0,
        ..Ops::default()
    }
}

#[derive(Clone, Copy, Debug)]
struct Pmx4GroupBackend;

impl PickGroupBackend for Pmx4GroupBackend {
    const NAME: &'static str = "ds41_pmx4_group";
    const THREADS: usize = SORT_THREADS;
    const EMITS: &'static str = "u32";
    const SHARED: bool = true;
    const PDL: bool = true;

    fn shape() -> Option<Shape> {
        Some(Shape::grid((1, 1), SORT_THREADS))
    }

    fn needs() -> Needs {
        needs(Backend::Cuda, SORT_SMEM, SORT_THREADS)
    }

    fn source() -> Source {
        pmx4_src_with("ds41_pmx4_group", [("PMX4_KIND", 1)])
    }

    fn load(rows: usize, count: usize, bm: usize) -> Option<Load> {
        let (_, words) = tile_layout(rows, count, bm)?;
        Some(Load {
            threads: SORT_THREADS,
            group: SORT_THREADS,
            trips: rows.div_ceil(SORT_THREADS).max(1) as f64,
            reads: vec![(4 * rows) as f64],
            written: (4 * words) as f64,
            flight: 64.0,
            group_bytes: SORT_SMEM as f64,
            ..Load::default()
        })
    }

    fn load_key(rows: usize, count: usize, first: usize, bm: usize) -> Option<u64> {
        Some(load_key((rows, count, first, bm)))
    }
}

type Pmx4Group = PickGroup<Pmx4GroupBackend>;

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.tc { "ds41_pmx4_grp_tc" } else if self.grouped { "ds41_pmx4_grp" } else { "ds41_pmx4_gu" },
    sizes = [self.rows, self.n, self.k],
    work = self.rows * self.n * self.k * 2,
    accepts = gu_accepts,
    emits = form_bf16(form) == Some(self.y_bf16),
    needs = needs(
        Backend::Cuda,
        if self.tc { GU_TC_SMEM } else if self.grouped { GRP_SMEM } else { GU_SMEM },
        if self.tc { GU_TC_THREADS } else { THREADS },
    ),
    order = Order::PerConfig,
    source = gu_source(self),
    launches = gu_launches,
    load = gu_load,
    load_key = load_key((
        (self.grouped, self.tc, self.planar, self.rows, self.n, self.k, self.count, self.stride, self.offset),
        (self.repeat, self.first, self.max_tiles, self.x_bf16, self.y_bf16, self.lim, self.mb, self.evict),
    )),
    pdl,
    unproven,
)]
struct Pmx4Gu {
    grouped: bool,
    tc: bool,
    planar: bool,
    rows: usize,
    n: usize,
    k: usize,
    count: usize,
    stride: usize,
    offset: usize,
    repeat: usize,
    first: usize,
    max_tiles: usize,
    x_bf16: bool,
    y_bf16: bool,
    lim: u32,
    mb: Option<u32>,
    evict: u8,
}

fn gu_accepts(k: &Pmx4Gu, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form_bf16(form) == Some(k.x_bf16),
        1 | 2 => form.name() == if k.planar { "mxfp4p" } else { "mxfp4" },
        3 => form.name() == "u32",
        _ => false,
    }
}

const F_K32: u8 = 1;
const F_K18: u8 = 2;
const F_ALIGN16: u8 = 4;
const F_PLANAR: u8 = 8;
const F_BN128: u8 = 16;

fn pmx4_align16(count: usize, stride: usize, offset: usize, n: usize, k: usize) -> bool {
    let total = count
        .checked_mul(stride)
        .and_then(|v| v.checked_mul(k / 32))
        .and_then(|v| v.checked_mul(17));
    offset.saturating_add(n) <= stride && total.is_some_and(|v| v.is_multiple_of(16))
}

fn pmx4_source(
    entry: &'static str,
    kind: usize,
    evict: u8,
    mb: Option<u32>,
    x_bf16: bool,
    y_bf16: bool,
    flags: u8,
) -> Source {
    let mut base = vec![
        ("PMX4_KIND", kind),
        ("PMX4_EVICT", usize::from(evict)),
        ("PMX4_K32", usize::from((flags & F_K32) != 0)),
        ("PMX4_K18", usize::from((flags & F_K18) != 0)),
        ("PMX4_ALIGN16", usize::from((flags & F_ALIGN16) != 0)),
        ("PMX4_PLANAR", usize::from((flags & F_PLANAR) != 0)),
        ("PMX4_DGRP_BN128", usize::from((flags & F_BN128) != 0)),
    ];
    if let Some(v) = mb {
        base.push(("PMX4_BLK", v as usize));
    }
    pmx4_src_with(entry, io_defs(base, x_bf16, y_bf16, false))
}

fn planar_align16(stride: usize, offset: usize, n: usize, k: usize) -> bool {
    let kb = k / 32;
    offset.saturating_add(n) <= stride
        && (stride * kb).is_multiple_of(16)
        && (offset * kb).is_multiple_of(16)
}

fn gu_source(k: &Pmx4Gu) -> Source {
    let (entry, kind) = if k.tc {
        ("ds41_pmx4_grp_tc", 6usize)
    } else if k.grouped {
        ("ds41_pmx4_grp", 3usize)
    } else {
        ("ds41_pmx4_gu", 2usize)
    };
    let aln = if k.planar {
        planar_align16(k.stride, k.offset, k.n, k.k)
    } else {
        k.tc && k.n.is_multiple_of(16)
            && k.k.is_multiple_of(512)
            && pmx4_align16(k.count, k.stride, k.offset, k.n, k.k)
    };
    let k32 = !k.tc
        && (k.k / 32).is_multiple_of(32)
        && k.offset.saturating_add(k.n) <= k.stride
        && (!k.planar || aln);
    let flags = if k32 { F_K32 } else { 0 }
        | if aln { F_ALIGN16 } else { 0 }
        | if k.planar { F_PLANAR } else { 0 };
    pmx4_source(entry, kind, k.evict, k.mb, k.x_bf16, k.y_bf16, flags)
}

fn down_flags(k18: bool, aln: bool, planar: bool) -> u8 {
    (if k18 { F_K18 } else { 0 })
        | if aln { F_ALIGN16 } else { 0 }
        | if planar { F_PLANAR } else { 0 }
}

fn dmix_source(k: &Pmx4DownMix) -> Source {
    let k18 = (k.k / 32) <= 18 && k.n.is_multiple_of(2);
    let aln = if k.planar {
        planar_align16(k.stride, k.offset, k.n, k.k)
    } else {
        pmx4_align16(k.count, k.stride, k.offset, k.n, k.k)
    };
    let flags = down_flags(k18, aln, k.planar);
    pmx4_source(
        "ds41_pmx4_dmix",
        4,
        k.evict,
        k.mb,
        k.x_bf16,
        k.y_bf16,
        flags,
    )
}

fn dgrp_source(k: &Pmx4DownGrp) -> Source {
    let (entry, kind) = if k.tc {
        ("ds41_pmx4_dgrp_tc", 7)
    } else {
        ("ds41_pmx4_dgrp", 5)
    };
    let k18 = !k.tc && (k.k / 32) <= 18;
    let aln = if k.planar {
        planar_align16(k.stride, k.offset, k.n, k.k)
    } else {
        (!k.tc || k.n.is_multiple_of(64)) && pmx4_align16(k.count, k.stride, k.offset, k.n, k.k)
    };
    let flags = down_flags(k18, aln, k.planar) | if k.bn128 { F_BN128 } else { 0 };
    let mb = if k.bn128 {
        k.mb.map(|v| v.min(2))
    } else {
        k.mb
    };
    pmx4_source(entry, kind, k.evict, mb, k.x_bf16, k.y_bf16, flags)
}

fn gu_launches(k: &Pmx4Gu, step: &Step) -> Vec<Launch> {
    let lim = f32::from_bits(k.lim);
    let last = if k.grouped { k.max_tiles } else { k.first };
    let args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.read(3),
        step.out(),
        Arg::count(k.n),
        Arg::count(k.k),
        Arg::count(k.count),
        Arg::count(k.stride),
        Arg::count(k.offset),
        Arg::count(k.repeat),
        Arg::count(last),
        Arg::value(&lim),
    ];
    let gy = if k.grouped { k.max_tiles } else { k.rows };
    let cols_cta = if k.grouped { 16 } else { WARPS };
    let threads = if k.tc { GU_TC_THREADS } else { THREADS };
    vec![Launch {
        args,
        shape: Shape::grid((k.n.div_ceil(cols_cta), gy), threads),
    }]
}

fn gu_load(k: &Pmx4Gu, _: usize) -> Option<Load> {
    let xb = if k.x_bf16 { 2 } else { 4 };
    let yb = if k.y_bf16 { 2 } else { 4 };
    let x_rows = k.rows / k.repeat;
    let active = k.rows.min(k.count);
    let bm = if k.tc { TC_BM } else { GRP_BM };
    let tiles = if k.grouped {
        k.rows.div_ceil(bm).max(active)
    } else {
        k.rows
    };
    let w_row = (k.k / 32) * 17;
    let w_bytes = 2 * tiles * k.n * w_row;
    let cols_cta = if k.grouped { 16 } else { WARPS };
    let threads = if k.tc { GU_TC_THREADS } else { THREADS };
    let smem = if k.tc {
        GU_TC_SMEM
    } else if k.grouped {
        GRP_SMEM
    } else {
        GU_SMEM
    };
    Some(Load {
        threads: k.n.div_ceil(cols_cta) * tiles * threads,
        group: threads,
        trips: (k.k as f64 / 512.0).max(1.0)
            * if k.tc {
                1.0
            } else if k.grouped {
                4.0
            } else {
                1.0
            },
        trip: mx4_ops(if k.tc { 8.0 } else { 32.0 }),
        reads: vec![w_bytes as f64, (xb * x_rows * k.k) as f64],
        written: (yb * k.rows * k.n) as f64,
        flight: 256.0,
        group_bytes: smem as f64,
    })
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "ds41_pmx4_dmix",
    sizes = [self.x_rows, self.n, self.k, self.top_k],
    work = self.x_rows * self.top_k * self.n * self.k,
    accepts = dmix_accepts,
    emits = form_bf16(form) == Some(self.y_bf16),
    needs = needs(Backend::Cuda, DMIX_SMEM, THREADS),
    order = Order::PerConfig,
    source = dmix_source(self),
    launches = dmix_launches,
    load = dmix_load,
    load_key = load_key((
        (self.planar, self.x_rows, self.top_k, self.n, self.k, self.count, self.stride, self.offset),
        (self.first, self.x_bf16, self.g_bf16, self.y_bf16, self.mb, self.evict),
    )),
    pdl,
    unproven,
)]
struct Pmx4DownMix {
    planar: bool,
    x_rows: usize,
    top_k: usize,
    n: usize,
    k: usize,
    count: usize,
    stride: usize,
    offset: usize,
    first: usize,
    x_bf16: bool,
    g_bf16: bool,
    y_bf16: bool,
    mb: Option<u32>,
    evict: u8,
}

fn dmix_accepts(k: &Pmx4DownMix, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form_bf16(form) == Some(k.x_bf16),
        1 => form.name() == if k.planar { "mxfp4p" } else { "mxfp4" },
        2 => form.name() == "u32",
        3 => form_bf16(form) == Some(k.g_bf16),
        _ => false,
    }
}

fn dmix_launches(k: &Pmx4DownMix, step: &Step) -> Vec<Launch> {
    let counts = [
        k.n,
        k.k,
        k.count,
        k.stride,
        k.offset,
        k.top_k,
        k.first,
        usize::from(k.g_bf16),
    ];
    let grid = Shape::grid((k.n.div_ceil(DMIX_COLS), k.x_rows), THREADS);
    vec![Launch::plain(step, &counts, grid)]
}

fn dmix_load(k: &Pmx4DownMix, _: usize) -> Option<Load> {
    let xb = if k.x_bf16 { 2 } else { 4 };
    let yb = if k.y_bf16 { 2 } else { 4 };
    let rows = k.x_rows * k.top_k;
    let w_row = (k.k / 32) * 17;
    Some(Load {
        threads: k.n.div_ceil(DMIX_COLS) * k.x_rows * THREADS,
        group: THREADS,
        trips: (k.top_k as f64) * (k.k as f64 / 1024.0).max(0.5),
        trip: mx4_ops(20.0),
        reads: vec![
            (rows * k.n * w_row) as f64,
            (xb * rows * k.k) as f64,
            (4 * rows) as f64,
        ],
        written: (yb * k.x_rows * k.n) as f64,
        flight: 256.0,
        group_bytes: DMIX_SMEM as f64,
    })
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.tc { "ds41_pmx4_dgrp_tc" } else { "ds41_pmx4_dgrp" },
    sizes = [self.x_rows, self.n, self.k, self.top_k],
    work = self.x_rows * self.top_k * self.n * self.k,
    accepts = dgrp_accepts,
    emits = form_bf16(form) == Some(self.y_bf16),
    needs = needs(
        Backend::Cuda,
        dgrp_smem(self.x_bf16, self.tc, self.bn128),
        if self.bn128 { DGRP_BN128_THREADS } else { THREADS },
    ),
    order = Order::PerConfig,
    source = dgrp_source(self),
    launches = dgrp_launches,
    load = dgrp_load,
    load_key = load_key((
        (self.tc, self.planar, self.bn128, self.x_rows, self.top_k, self.n, self.k, self.count, self.stride, self.offset),
        (self.max_tiles, self.x_bf16, self.g_bf16, self.y_bf16, self.mb, self.evict),
    )),
    pdl,
    unproven,
)]
struct Pmx4DownGrp {
    tc: bool,
    planar: bool,
    bn128: bool,
    x_rows: usize,
    top_k: usize,
    n: usize,
    k: usize,
    count: usize,
    stride: usize,
    offset: usize,
    max_tiles: usize,
    x_bf16: bool,
    g_bf16: bool,
    y_bf16: bool,
    mb: Option<u32>,
    evict: u8,
}

fn dgrp_accepts(k: &Pmx4DownGrp, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form_bf16(form) == Some(k.x_bf16),
        1 => form.name() == if k.planar { "mxfp4p" } else { "mxfp4" },
        2 => form_bf16(form) == Some(k.g_bf16),
        3 => form.name() == "u32",
        _ => false,
    }
}

fn dgrp_launches(k: &Pmx4DownGrp, step: &Step) -> Vec<Launch> {
    let threads = if k.bn128 { DGRP_BN128_THREADS } else { THREADS };
    let cols = if k.bn128 { 128 } else { WARPS * 16 };
    let total_v4 = (k.x_rows * k.n) >> if k.y_bf16 { 3 } else { 2 };
    let z_counts = [
        k.n,
        k.x_rows,
        k.count,
        k.stride,
        k.offset,
        0,
        k.max_tiles,
        usize::from(k.g_bf16),
    ];
    let zero = Launch::plain(
        step,
        &z_counts,
        Shape::grid((total_v4.div_ceil(threads), 1), threads),
    );
    let m_counts = [
        k.n,
        k.k,
        k.count,
        k.stride,
        k.offset,
        k.top_k,
        k.max_tiles,
        usize::from(k.g_bf16),
    ];
    let main = Launch::plain(
        step,
        &m_counts,
        Shape::grid((k.n.div_ceil(cols), k.max_tiles), threads),
    );
    vec![zero, main]
}

fn dgrp_load(k: &Pmx4DownGrp, _: usize) -> Option<Load> {
    let xb = if k.x_bf16 { 2 } else { 4 };
    let yb = if k.y_bf16 { 2 } else { 4 };
    let threads = if k.bn128 { DGRP_BN128_THREADS } else { THREADS };
    let cols = if k.bn128 { 128 } else { WARPS * 16 };
    let rows = k.x_rows * k.top_k;
    let active = rows.min(k.count);
    let bm = if k.tc { TC_BM } else { GRP_BM };
    let tiles = rows.div_ceil(bm).max(active);
    let w_row = (k.k / 32) * 17;
    Some(Load {
        threads: k.n.div_ceil(cols) * tiles * threads,
        group: threads,
        trips: (k.k as f64 / 512.0).max(1.0) * if k.tc || k.bn128 { 1.0 } else { 2.0 },
        trip: mx4_ops(if k.tc {
            8.0
        } else if k.bn128 {
            16.0
        } else {
            24.0
        }),
        reads: vec![
            (active * k.n * w_row) as f64,
            (xb * rows * k.k) as f64,
            (4 * rows) as f64,
        ],
        written: (yb * k.x_rows * k.n) as f64,
        flight: 256.0,
        group_bytes: dgrp_smem(k.x_bf16, k.tc, k.bn128) as f64,
    })
}

fn propose_gu(tree: &Tree, at: T, y_bf16: bool) -> Option<Vec<Draft>> {
    let (gs, w_up, lim) = match_swiglu_pair(tree, at)?;
    let (count, n, k, first) = (gs.count(), gs.n(), gs.k(), gs.first());
    let x_rows = gs.rows / gs.repeat;
    let tune = Pmx4Tune::at(&tree.knobs, plan_target(tree, x_rows));
    let gu_lim = count.saturating_mul(tune.gu_max_rpe()).max(32);
    if tune.enabled() == 0
        || tune.gu_max_rpe() == 0
        || gs.rows >= gu_lim
        || u32::try_from(gs.rows).is_err()
        || u32::try_from(n).is_err()
        || u32::try_from(k).is_err()
    {
        return None;
    }
    let mb = tune.gu_min_blocks().map(|v| v as u32);
    let planar = gs.planar;
    let tc = !planar
        && tune.gu_tc() != 0
        && tree.compute_at(at) == Compute::Bf16
        && tessera_device::sm_arch(&tree.chip).is_some_and(|v| v >= 80)
        && n.is_multiple_of(16)
        && k.is_multiple_of(512);
    let bm = if tc { TC_BM } else { GRP_BM };
    if gs.rows >= tune.group_min_rows()
        && let Some((mt, mlen)) = tile_layout(gs.rows, count, bm)
        && u16::try_from(mt).is_ok()
        && u32::try_from(mlen).is_ok()
    {
        let group = Pmx4Group::new(gs.rows, count, first, bm);
        let kern = Pmx4Gu {
            grouped: true,
            tc,
            planar,
            rows: gs.rows,
            n,
            k,
            count,
            stride: n,
            offset: 0,
            repeat: gs.repeat,
            first,
            max_tiles: mt,
            x_bf16: !gs.x_f32,
            y_bf16,
            lim: lim.to_bits(),
            mb,
            evict: tune.evict().unwrap_or(1) as u8,
        };
        return Some(vec![
            Draft::new(group, [Read::Node(gs.ids)], mlen),
            Draft::new(
                kern,
                [
                    Read::Node(gs.x),
                    Read::Node(gs.w),
                    Read::Node(w_up),
                    Read::Draft(0),
                ],
                gs.rows * n,
            ),
        ]);
    }
    u16::try_from(gs.rows).ok()?;
    let kern = Pmx4Gu {
        grouped: false,
        tc: false,
        planar,
        rows: gs.rows,
        n,
        k,
        count,
        stride: n,
        offset: 0,
        repeat: gs.repeat,
        first,
        max_tiles: 0,
        x_bf16: !gs.x_f32,
        y_bf16,
        lim: lim.to_bits(),
        mb,
        evict: tune.evict().unwrap_or(1) as u8,
    };
    Some(vec![Draft::new(
        kern,
        [gs.x, gs.w, w_up, gs.ids],
        gs.rows * n,
    )])
}

fn propose_down_mix(tree: &Tree, at: T, y_bf16: bool) -> Option<Vec<Draft>> {
    let m = match_mix(tree, at)?;
    let site = match_mx4_pick_any(tree, m.down, 1, None)?;
    let (count, n, k, first) = (site.count(), site.n(), site.k(), site.first());
    if site.repeat != 1
        || site.rows != m.x_rows * m.top_k
        || tree.elements(site.x) != site.rows * k
        || n != m.n
        || (site.planar && (k > 576 || !k.is_multiple_of(64) || !n.is_multiple_of(8)))
    {
        return None;
    }
    let tune = Pmx4Tune::at(&tree.knobs, plan_target(tree, m.x_rows));
    if tune.enabled() == 0 {
        return None;
    }
    if let Some(drafts) = zskip::propose(tree, &m, &site, &tune, y_bf16) {
        return Some(drafts);
    }
    let mb = tune.dmix_min_blocks().map(|v| v as u32);
    let bf16_red_ok = !y_bf16 || tessera_device::sm_arch(&tree.chip).is_some_and(|v| v >= 90);
    let tc = tune.tc() != 0
        && tree.compute_at(m.down) == Compute::Bf16
        && tessera_device::sm_arch(&tree.chip).is_some_and(|v| v >= 80)
        && n.is_multiple_of(64)
        && k <= 576;
    let bm = if tc { TC_BM } else { GRP_BM };
    let dmix_lim = count.saturating_mul(tune.dmix_max_rpe()).max(32);
    if tune.dmix_grp() != 0
        && tune.dmix_max_rpe() > 0
        && bf16_red_ok
        && n.is_multiple_of(8)
        && site.rows >= tune.dmix_min_rows()
        && site.rows < dmix_lim
        && u32::try_from(site.rows).is_ok()
        && u32::try_from(n).is_ok()
        && u32::try_from(k).is_ok()
        && let Some((mt, mlen)) = tile_layout(site.rows, count, bm)
        && u16::try_from(mt).is_ok()
        && u32::try_from(mlen).is_ok()
    {
        let group = Pmx4Group::new(site.rows, count, first, bm);
        let bn128 = site.planar && !tc && tune.dgrp_bn128() != 0;
        let kern = Pmx4DownGrp {
            tc,
            planar: site.planar,
            bn128,
            x_rows: m.x_rows,
            top_k: m.top_k,
            n,
            k,
            count,
            stride: n,
            offset: 0,
            max_tiles: mt,
            x_bf16: !site.x_f32,
            g_bf16: m.g_bf16,
            y_bf16,
            mb,
            evict: tune.evict().unwrap_or(1) as u8,
        };
        return Some(vec![
            Draft::new(group, [Read::Node(site.ids)], mlen),
            Draft::new(
                kern,
                [
                    Read::Node(site.x),
                    Read::Node(site.w),
                    Read::Node(m.gates),
                    Read::Draft(0),
                ],
                m.x_rows * n,
            ),
        ]);
    }
    if m.x_rows > tune.down_mix_max_rows() || u16::try_from(m.x_rows).is_err() {
        return None;
    }
    let kern = Pmx4DownMix {
        planar: site.planar,
        x_rows: m.x_rows,
        top_k: m.top_k,
        n,
        k,
        count,
        stride: n,
        offset: 0,
        first,
        x_bf16: !site.x_f32,
        g_bf16: m.g_bf16,
        y_bf16,
        mb,
        evict: tune.evict().unwrap_or(1) as u8,
    };
    Some(vec![Draft::new(
        kern,
        [site.x, site.w, site.ids, m.gates],
        m.x_rows * n,
    )])
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let y_bf16 = form_bf16(writable(tree.node(at).form))?;
    propose_gu(tree, at, y_bf16).or_else(|| propose_down_mix(tree, at, y_bf16))
}

cuda_rule!("cuda_ds41_pmx4", propose);
