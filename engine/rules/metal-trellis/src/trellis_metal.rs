//! Metal tile-streaming trellis matmul for decode and prefill.

use crate::trellis_picked_sk::{
    PickedTrellisMetal, fixed_pick, split_k_picked, split_way, why_picked,
};
use crate::trellis_tensor::{mma_flops, pick_turn_draft, tensor_way, tier_bm};
use tessera_graph::Order;
use tessera_linear::io::{BLOCK, THREADS};
use tessera_linear::trellis_form::{PickGroup, PickGroupBackend, max_tiles, meta_len};
use tessera_lower::Backend;
use tessera_lower::form::Load as Stored;
use tessera_lower::sites::{Coded, group_load};
use tessera_lower::{Arg, Draft, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Tree};
use tessera_mem::trellis::{MUL1_F16_BOOK, parse_form_half, parse_mix_half};

pub(crate) const LACKS: &[Backend] = Backend::Metal.others();
const SOURCE: &str = concat!(
    include_str!("trellis_metal.metal"),
    "\n",
    include_str!("trellis_metal_picked.metal")
);
pub(crate) const SK_SMEM: usize = 8 * 128 * 2;
pub(crate) const DEC_SMEM: usize = SK_SMEM + 128 * 4;
pub(crate) const LUT_SMEM: usize = 1024 * 2;
pub(crate) fn lut_smem(book: u32) -> usize {
    if matches!(book, 1 | 4) { LUT_SMEM } else { 0 }
}
/// Expert buckets that fit in threadgroup memory, as `TM_GROUP_BUCKETS`.
const GROUP_BUCKETS: usize = 1025;
const GROUP_SMEM: usize = (2 * GROUP_BUCKETS + 18) * 4;
const GRP_BM: usize = 4;
const GRP_SMEM: usize = 8 * BLOCK * 2 + GRP_BM * BLOCK * 4 + GRP_BM * 4;
pub(crate) const GUESS: f64 = 2.0e-11;
pub(crate) const EPI_BIAS: u32 = 1;
pub(crate) const EPI_GELU: u32 = 2;
pub(crate) const EPI_GELU_TANH: u32 = 4;
pub(crate) const EPI_MUL: u32 = 8;
tessera_lower::knob_table! {
    kernel "picked_trellis_metal" as PickedTune;
    group_min_rows = 16, knob 1..=512;
    pf_min_rows = 64, knob 1..=2048;
    pf_density = 2, knob 1..=32;
    pf_bm32_per_expert = 16, knob 1..=1024;
    pf_bm64_per_expert = 32, knob 1..=1024;
    tx_bm32_per_expert = 16, knob 1..=1024;
    tx_bm64_per_expert = 32, knob 1..=1024;
    dec_splits, knob 1..=16, unset;
    dec_split_goal = 128, knob 1..=1024;
    dec_split_goal = 320, chip "applegpu_g17d";
    dec_split_min_k = 1024, knob 256..=8192;
    dec_split_cap = 8, knob 1..=16;
}

/// Storage form of routed Hadamard scales.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
#[repr(u32)]
pub(crate) enum ScaleForm {
    F32 = 0,
    F16 = 1,
    B128F16 = 2,
}

impl ScaleForm {
    pub(crate) fn of(form: &dyn Stored) -> Self {
        match form.name() {
            "f16" => Self::F16,
            "b128_f16" => Self::B128F16,
            _ => Self::F32,
        }
    }

    pub(crate) fn matches(self, form: &dyn Stored) -> bool {
        form.name()
            == match self {
                Self::F32 => "f32",
                Self::F16 => "f16",
                Self::B128F16 => "b128_f16",
            }
    }

    pub(crate) fn bytes(self, elements: usize) -> f64 {
        let per = match self {
            Self::F32 => 4.0,
            Self::F16 => 2.0,
            Self::B128F16 => 2.0 / 128.0,
        };
        per * elements as f64
    }

    pub(crate) fn code(self) -> u32 {
        self as u32
    }
}

pub(crate) fn picked_accepts(
    site: &Coded,
    scales: [ScaleForm; 2],
    input: usize,
    form: &dyn Stored,
) -> bool {
    match input {
        3 if site.turned => scales[0].matches(form),
        4 if site.turned => scales[1].matches(form),
        _ => site.accepts(input, form),
    }
}

pub(crate) fn picked_scale_args(
    site: &Coded,
    scales: [ScaleForm; 2],
    step: &Step,
    bits: u32,
    book: u32,
) -> Vec<Arg> {
    let mut args = site.args(step, bits, book);
    if site.turned {
        let flags = 1 | ((scales[0].code() as usize) << 1) | ((scales[1].code() as usize) << 3);
        args[15] = Arg::count(flags);
    }
    args
}

pub(crate) fn fixed(entry: &'static str) -> Source {
    tessera_lower::Source::metal(SOURCE, entry)
}

#[derive(Clone, Copy, Debug)]
struct MetalGroupBackend;

impl PickGroupBackend for MetalGroupBackend {
    const NAME: &'static str = "picked_metal_group";
    const THREADS: usize = THREADS;
    const EMITS: &'static str = "f32";
    const GUESS: f64 = GUESS;
    const SHARED: bool = true;

    fn needs() -> Needs {
        Needs::metal(THREADS, GROUP_SMEM)
    }

    fn source() -> Source {
        Source::metal(include_str!("group.metal"), "tm_pick_group")
    }

    fn load(rows: usize, count: usize, bm: usize) -> Option<Load> {
        let tiles = max_tiles(rows, count, bm);
        Some(group_load(rows, tiles, THREADS, GROUP_SMEM))
    }
}

/// Grouping draft over the routed ids at `ids`.
pub fn group_draft(rows: usize, count: usize, first: usize, bm: usize, ids: Read) -> Draft {
    let group = PickGroup::<MetalGroupBackend>::new(rows, count, first, bm);
    Draft::new(group, [ids], meta_len(rows, count, bm))
}

/// Grouped decode (`bm = 4`) and MMA prefill on Metal.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.site.form.suffixed(picked_grouped_name(self)),
    sizes = [self.site.rows, self.site.n, self.site.k],
    work = self.site.rows * self.site.n * self.site.k,
    guess = GUESS,
    accepts = picked_pf_accepts,
    emits = tessera_linear::f32_only,
    needs = picked_pf_needs(self),
    order = Order::PerConfig,
    source = fixed(picked_pf_entry(self)),
    launches = picked_pf_launches,
    load = picked_pf_load,
)]
struct PickedTrellisPfMetal {
    site: Coded,
    bits: u32,
    book: u32,
    bm: usize,
    scales: [ScaleForm; 2],
    turned_at: Option<usize>,
}

fn picked_grouped_name(p: &PickedTrellisPfMetal) -> &'static str {
    match (p.bm == GRP_BM, p.site.turned) {
        (true, true) => "picked_metal_grp_t",
        (true, false) => "picked_metal_grp",
        (false, true) => "picked_metal_pf_t",
        (false, false) => "picked_metal_pf",
    }
}

/// Grouped picked inputs: ids and `turned_at` rows are f32.
pub(crate) fn grouped_accepts(
    site: &Coded,
    scales: [ScaleForm; 2],
    turned_at: Option<usize>,
    input: usize,
    form: &dyn Stored,
) -> bool {
    match input {
        2 => form.name() == "f32",
        i if Some(i) == turned_at => form.name() == "f32",
        _ => picked_accepts(site, scales, input, form),
    }
}

fn picked_pf_accepts(p: &PickedTrellisPfMetal, input: usize, form: &dyn Stored) -> bool {
    grouped_accepts(&p.site, p.scales, p.turned_at, input, form)
}

fn picked_pf_entry(p: &PickedTrellisPfMetal) -> &'static str {
    const ROWS: [[&str; 5]; 4] = [
        book_row!("pickgrp"),
        book_row!("pickmix_pf16"),
        book_row!("pickmix_pf32"),
        book_row!("pickmix_pf64"),
    ];
    let tier = match p.bm {
        GRP_BM => 0,
        16 => 1,
        64 => 3,
        _ => 2,
    };
    if p.site.turned {
        if tier == 0
            && let Some(entry) = fixed_pick(p.book, p.bits, 2)
        {
            return entry;
        }
        return ROWS[tier][p.book as usize];
    }
    match p.bm {
        GRP_BM => "tm_pickgrp_gen",
        16 => "tm_pick_pf16_gen",
        _ => "tm_pick_pf32_gen",
    }
}

fn picked_pf_smem(p: &PickedTrellisPfMetal) -> usize {
    let lut = usize::from(p.site.turned) * lut_smem(p.book);
    if p.bm == GRP_BM {
        GRP_SMEM + lut
    } else if p.site.turned {
        (p.bm * 136 + 8 * 16 * 20) * 2 + p.bm * 4 + lut
    } else {
        (p.bm * 132 + 8 * 16 * 20) * 4 + p.bm * 4
    }
}

fn picked_pf_needs(p: &PickedTrellisPfMetal) -> Needs {
    Needs {
        tile: p.bm != GRP_BM,
        ..Needs::metal(THREADS, picked_pf_smem(p))
    }
}

/// Grouped picked load over tiles of `bm` rows, without flops.
pub(crate) fn grouped_load(s: &Coded, scales: [ScaleForm; 2], bm: usize, turned_x: bool) -> Load {
    let tiles = max_tiles(s.rows, s.count, bm);
    let active = if bm == GRP_BM {
        let c = s.count.max(1) as f64;
        (c * (1.0 - (1.0 - 1.0 / c).powi(s.rows as i32)))
            .ceil()
            .max(1.0) as usize
    } else {
        s.count * s.rows.div_ceil(s.count.max(1)).div_ceil(bm)
    };
    let groups = (s.n / BLOCK) * tiles;
    let out = s.rows * s.n;
    let x_bytes = if turned_x {
        2 * tiles * bm * s.k
    } else {
        4 * (s.rows / s.repeat) * s.k
    };
    let mut reads = vec![
        s.form.bytes(active * s.n * s.k) as f64,
        x_bytes as f64,
        (4 * (1 + 3 * tiles + s.rows)) as f64,
    ];
    if s.turned {
        if !turned_x {
            reads.push(scales[0].bytes(active * s.k));
        }
        reads.push(scales[1].bytes(active * s.n));
    }
    match s.post {
        1 => reads.push((4 * s.n) as f64),
        2 | 4 | 7 => reads.push((4 * out) as f64),
        _ => {}
    }
    Load {
        threads: groups * THREADS,
        group: THREADS,
        trips: (s.k / BLOCK) as f64,
        reads,
        written: (4 * out) as f64,
        flight: if bm == GRP_BM { 512.0 } else { 1024.0 },
        ..Load::default()
    }
}

fn picked_pf_load(p: &PickedTrellisPfMetal, _: usize) -> Option<Load> {
    let mut load = grouped_load(&p.site, p.scales, p.bm, p.turned_at.is_some());
    // Last tile rounds rows to 8 (16 for pf64).
    let step = match (p.site.turned, p.bm) {
        (true, 64) => 16,
        (true, _) => 8,
        (false, bm) => bm,
    };
    let flops = mma_flops(&p.site, p.bm, step, &load);
    match (p.bm == GRP_BM, p.site.turned) {
        (true, _) => {}
        (false, true) => load.trip.bf16_flops = flops,
        (false, false) => load.trip.tile_flops = flops,
    }
    Some(load)
}

fn picked_pf_launches(p: &PickedTrellisPfMetal, step: &Step) -> Vec<Launch> {
    let tiles = max_tiles(p.site.rows, p.site.count, p.bm);
    let nblk = p.site.n / BLOCK;
    let (across, down) = if p.bm == 64 {
        (tiles, nblk)
    } else {
        (nblk, tiles)
    };
    let shape = Shape::grid((across, down), THREADS);
    let mut args = picked_scale_args(&p.site, p.scales, step, p.bits, p.book);
    if p.site.turned {
        args.push(Arg::value(&p.site.cap));
    }
    if let Some(at) = p.turned_at {
        args.push(step.read(at));
    }
    vec![Launch { args, shape }]
}

/// Matches rotated or plain picked trellis matmuls of either kind.
fn propose_picked(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (site, reads) = Coded::find_capped(tree, at, BLOCK)?;
    if site.any_bf16() || site.post > 8 {
        return None;
    }
    let name = site.form.name();
    let mixed = parse_mix_half(name).map(|book| (0, book));
    let (bits, book) = parse_form_half(name)
        .filter(|&(_, b)| b != MUL1_F16_BOOK)
        .or(mixed)?;
    let scales = if site.turned {
        [
            ScaleForm::of(tree.node(reads[3]).form),
            ScaleForm::of(tree.node(reads[4]).form),
        ]
    } else {
        [ScaleForm::F32; 2]
    };
    let tune = PickedTune::at(&tree.knobs, tessera_lower::plan_target(tree, site.rows));
    let prefill = site.rows >= tune.pf_min_rows()
        && site.rows >= site.count.saturating_mul(tune.pf_density());
    let grouped = site.rows >= tune.group_min_rows();
    if grouped {
        let fast_pf = prefill && site.turned;
        let bm = if !prefill {
            GRP_BM
        } else {
            let t = tier_bm(
                site.rows,
                site.count,
                tune.pf_bm32_per_expert(),
                tune.pf_bm64_per_expert(),
            );
            if fast_pf { t } else { t.min(32) }
        };
        let mut grouped_reads: Vec<Read> = reads.iter().copied().map(Read::Node).collect();
        let node_reads = grouped_reads.clone();
        grouped_reads[2] = Read::Draft(0);
        let group = group_draft(site.rows, site.count, site.first, bm, node_reads[2]);
        let mut drafts = vec![group];
        let turned_at = fast_pf.then(|| {
            drafts.push(pick_turn_draft(site, scales[0], &node_reads, bm));
            grouped_reads.push(Read::Draft(1));
            grouped_reads.len() - 1
        });
        let grouped = PickedTrellisPfMetal {
            site,
            bits,
            book,
            bm,
            scales,
            turned_at,
        };
        drafts.push(Draft::new(grouped, grouped_reads, site.rows * site.n));
        if fast_pf {
            let tx_bm = tier_bm(
                site.rows,
                site.count,
                tune.tx_bm32_per_expert(),
                tune.tx_bm64_per_expert(),
            );
            drafts.extend(tensor_way(site, scales, &node_reads, (bits, book), tx_bm));
        }
        return Some(drafts);
    }
    if site.turned {
        let splits = split_k_picked(tune, site.rows, site.n, site.k);
        if splits > 1 {
            return Some(split_way(site, scales, &reads, (bits, book), splits));
        }
    }
    let kernel = PickedTrellisMetal {
        site,
        bits,
        book,
        scales,
    };
    Some(vec![Draft::new(kernel, reads, site.rows * site.n)])
}

tessera_lower::rule!(
    "picked_trellis_metal",
    propose_picked,
    why = why_picked,
    lacks = LACKS
);
