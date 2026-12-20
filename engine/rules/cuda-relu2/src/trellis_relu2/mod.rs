//! Fused CUDA decode 2-projection ReLU^2 rotated trellis MoE.

use crate::relu2::{group_draft, match_relu2_chain, whole_experts};
use tessera_cuda_rocm_trellis::{dtr_needs, prefill_min_rows};
use tessera_cuda_trellis_moe::relu2_defers;
use tessera_device::io::{BLOCK, THREADS, x_accepts};
use tessera_device::trellis_form::{global_experts, is_k2_form, max_tiles, meta_len};
use tessera_device::{cuda_rule, f32_only, sm_arch};
use tessera_graph::Order;
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Draft, Kernel, Launch, Load, Read, Shape, Source, Step, T, Tree, form::Load as Stored,
};

const MOE_RELU2: &str = include_str!("decode.cu");
const DEC_BM: usize = 8;

const DEC_UP_K2_SMEM_12K: usize = (1024 + 2 * 1024) * 4;
const DEC_UP_K2_SMEM: usize = (2048 + 2 * 1024) * 4;
const DEC_UP2_K2_SMEM: usize = (2048 + 4 * 1024) * 4;
const DEC_UP_K3_SMEM: usize = (1024 + 2 * 1536) * 4 + 48;
const DEC_UP_GEN_SMEM: usize = (1024 + 2 * 2048) * 4 + 48;
const DEC_DN_K2_SMEM: usize = (2 * 1024 + 1024) * 4;
const DEC_DN2_K2_SMEM: usize = (4 * 1024 + 2048) * 4;
const DEC_DN_K3_SMEM: usize = (2 * 1536 + 2 * 512) * 4 + 32;
const DEC_DN_GEN_SMEM: usize = (2 * 2048 + 2 * 512) * 4 + 32;

const R2_GROUPED: u32 = 1 << 0;
const R2_X_BF16: u32 = 1 << 1;
const R2_HAS_SIGNS_IN: u32 = 1 << 2;
const R2_SIGNS_IN_BF16: u32 = 1 << 3;
const R2_X_ROUND_BF16: u32 = 1 << 4;
const R2_UP_Y_BF16: u32 = 1 << 5;
const R2_RELU_BF16: u32 = 1 << 6;
const R2_INNER_BF16: u32 = 1 << 7;
const R2_BM4: u32 = 1 << 8;

const R2_HAS_SIGNS_OUT: u32 = 1 << 1;
const R2_SIGNS_OUT_BF16: u32 = 1 << 2;
const R2_OUT_BF16: u32 = 1 << 3;

tessera_device::device_module!(
    pub(crate) moe_relu2_source,
    pub(crate) moe_relu2_source_with = Cuda("moe_relu2.kernel", MOE_RELU2)
);

tessera_lower::knob_table! {
    kernel "picked_trellis_relu2_decode" as DecodeRelu2Tune;
    max_rows = 72, knob 1..=256;
    k2_max_rows_per_expert = 0, knob 0..=64;
    group_min_rows = 2, knob 2..=257;
    dual_ob_min_rows = 48, knob 1..=257;
    up_split_k = 0, knob 0..=8;
    dual_up, knob 0..=1, unset;
    evict, knob 0..=1, unset;
    bm, knob 4..=8, unset;
    k2_min_blocks, knob 1..=4, unset;
    k3_min_blocks, knob 1..=4, unset;
    gen_min_blocks, knob 1..=3, unset;
    group_min_blocks, knob 1..=8, unset;
    k2_max_rows_per_expert = 9, chip "sm_121";
    evict = 1, rows 1..=4, chip "sm_121";
    k2_min_blocks = 2, rows 1..=4, chip "sm_121";
}

/// True when `m` fits the decode row cap.
pub(crate) fn decode_allows(tree: &Tree, m: &crate::relu2::Relu2Chain, target: Target<'_>) -> bool {
    let tune = DecodeRelu2Tune::at(&tree.knobs, target);
    let explicit_max = tree
        .knobs
        .lookup_at("picked_trellis_relu2_decode", "max_rows", &target)
        .is_some();
    let is_k2 = m.ubook == 1 && m.uk2 == 4 && m.dbook == 1 && m.dk2 == 4;
    let k2_rpe = tune.k2_max_rows_per_expert();
    if !explicit_max && is_k2 && k2_rpe > 0 {
        let whole = whole_experts(tree, m.down_reads[1], m.down.count);
        let pre_min = prefill_min_rows(tree, m.total_rows, whole);
        return m.total_rows <= whole.saturating_mul(k2_rpe) && m.total_rows < pre_min;
    }
    m.x_rows <= tune.max_rows() && m.total_rows < m.pre_min
}

fn active_slot_count(tree: &Tree, weight: T, count: usize, max_slots: usize) -> usize {
    tree.share(weight)
        .map(|share| {
            let whole = if share.axis == 0 {
                share.whole
            } else {
                share.outer_axis.map_or(count, |[_, _, w]| w)
            };
            if whole > count {
                (max_slots * count).div_ceil(whole)
            } else {
                max_slots
            }
        })
        .unwrap_or(max_slots)
}

fn split_k_choices(
    hidden: usize,
    chunks: usize,
    active_slots: usize,
    total_rows: usize,
    grouped: bool,
    knob_sk: usize,
) -> Vec<usize> {
    let blk_per = hidden / BLOCK;
    if blk_per <= 1 {
        return vec![1];
    }
    if knob_sk > 0 {
        return vec![knob_sk.min(blk_per)];
    }
    let active_base = chunks * active_slots;
    if grouped {
        if total_rows > 192 || blk_per < 8 {
            return vec![1];
        }
        let sk = if active_base <= 1024 && blk_per >= 12 {
            3
        } else if total_rows <= 160 && active_base * 2 <= 2560 {
            2
        } else {
            1
        };
        return vec![sk.min(blk_per)];
    }
    if active_base <= 256 && blk_per >= 12 {
        return vec![3usize.min(blk_per)];
    }
    let mut ways = vec![1usize];
    for sk in [2usize, 3, 4, 6, 8] {
        if sk <= blk_per && active_base * sk <= 1024 {
            ways.push(sk);
        }
    }
    ways
}

fn btab_words(grouped: bool, bm: usize) -> usize {
    if !grouped {
        64
    } else if bm == 4 {
        256
    } else {
        512
    }
}

fn dec_blk_macro(book: u32, k2: u32) -> &'static str {
    if is_k2_form(k2, book) {
        return "R2_DEC_GEN_BLK";
    }
    match (book, k2) {
        (1, 4) => "R2_DEC_K2_BLK",
        (1 | 2, 6) => "R2_DEC_K3_BLK",
        _ => "R2_DEC_GEN_BLK",
    }
}

fn read_min_blocks(tune: &DecodeRelu2Tune, book: u32, k2: u32) -> Option<usize> {
    match dec_blk_macro(book, k2) {
        "R2_DEC_K2_BLK" => tune.k2_min_blocks(),
        "R2_DEC_K3_BLK" => tune.k3_min_blocks(),
        _ => tune.gen_min_blocks(),
    }
}

#[derive(Clone, Copy, Debug, Hash)]
struct DecOpts {
    k2: u32,
    book: u32,
    evict: Option<usize>,
    min_blocks: Option<usize>,
}

fn push_tune_defs(defs: &mut Vec<(&'static str, usize)>, opts: DecOpts) {
    let spec_k2 = is_k2_form(opts.k2, opts.book) && matches!(opts.k2, 3 | 4 | 5 | 6 | 8 | 10 | 12);
    if spec_k2 {
        defs.extend([
            ("R2_ONLY_K2", opts.k2 as usize),
            ("R2_ONLY_BOOK", opts.book as usize),
        ]);
    }
    if let Some(v) = opts.evict {
        defs.push(("R2_DEC_EVICT", v));
    }
    if let Some(v) = opts.min_blocks {
        let val = if is_k2_form(opts.k2, opts.book) && !spec_k2 {
            v.min(2)
        } else {
            v
        };
        defs.push((dec_blk_macro(opts.book, opts.k2), val));
    }
}

fn elem_bytes(bf16: bool) -> usize {
    if bf16 { 2 } else { 4 }
}

fn ids_read_bytes(grouped: bool, total_rows: usize, count: usize, bm: usize) -> f64 {
    let words = if grouped {
        meta_len(total_rows, count, bm)
    } else {
        total_rows
    };
    (4 * words) as f64
}

fn grid_launch(args: Vec<Arg>, across: usize, down: usize) -> Vec<Launch> {
    vec![Launch {
        args,
        shape: Shape::Grid {
            across,
            down,
            threads: THREADS,
        },
    }]
}

fn apply_r2_trip(factor: f64, load: &mut Load) {
    load.trip.fresh = 1.0;
    load.trip.shared = factor * 2.0;
    load.trip.held = 64.0;
}

const UP1_NAMES: [&str; 7] = [
    "r2c_dec_up_k2_mul1",
    "r2c_dec_up_k3_mul1",
    "r2c_dec_up_k4_mul1",
    "r2c_dec_up_k3_pmcgx",
    "r2c_dec_up_k4_pmcgx",
    "r2c_dec_up_gen",
    "r2c_dec_up_k2_gen",
];
const UP2_NAMES: [&str; 7] = [
    "r2c_dec_up2_k2_mul1",
    "r2c_dec_up2_k3_mul1",
    "r2c_dec_up2_k4_mul1",
    "r2c_dec_up2_k3_pmcgx",
    "r2c_dec_up2_k4_pmcgx",
    "r2c_dec_up2_gen",
    "r2c_dec_up2_k2_gen",
];
const DN1_NAMES: [&str; 7] = [
    "r2c_dec_dn1_k2_mul1",
    "r2c_dec_dn1_k3_mul1",
    "r2c_dec_dn1_k4_mul1",
    "r2c_dec_dn1_k3_pmcgx",
    "r2c_dec_dn1_k4_pmcgx",
    "r2c_dec_dn1_gen",
    "r2c_dec_dn1_k2_gen",
];
const DN2_NAMES: [&str; 7] = [
    "r2c_dec_dn2_k2_mul1",
    "r2c_dec_dn2_k3_mul1",
    "r2c_dec_dn2_k4_mul1",
    "r2c_dec_dn2_k3_pmcgx",
    "r2c_dec_dn2_k4_pmcgx",
    "r2c_dec_dn2_gen",
    "r2c_dec_dn2_k2_gen",
];

fn dec_entry(
    book: u32,
    k2: u32,
    names: &[&'static str; 7],
    smems: [usize; 3],
) -> (&'static str, bool, usize) {
    if is_k2_form(k2, book) {
        return (names[6], true, smems[2]);
    }
    let (idx, smem) = match (book, k2) {
        (1, 4) => (0, smems[0]),
        (1, 6) => (1, smems[1]),
        (1, 8) => (2, smems[2]),
        (2, 6) => (3, smems[1]),
        (2, 8) => (4, smems[2]),
        _ => (5, smems[2]),
    };
    (names[idx], false, smem)
}

fn k2_gen_smem(k2: u32, dual: bool) -> usize {
    if matches!(k2, 8 | 10 | 12) {
        return (1024 + 2 * 256 * k2 as usize) * 4;
    }
    if !matches!(k2, 3..=6) {
        return 20_480;
    }
    let wt = 256 * k2 as usize;
    let (btab, wbufs) = if dual { (2048, 4) } else { (1024, 2) };
    (btab + wbufs * wt) * 4
}

fn dec_up_entry(k: &Relu2DecUp) -> (&'static str, bool, usize) {
    let names = if k.dual_up { &UP2_NAMES } else { &UP1_NAMES };
    let grouped = (k.flags & R2_GROUPED) != 0;
    let k2_smem = if k.dual_up {
        DEC_UP2_K2_SMEM
    } else if !grouped {
        DEC_UP_K2_SMEM_12K
    } else {
        DEC_UP_K2_SMEM
    };
    let gen_smem = if is_k2_form(k.opts.k2, k.opts.book) {
        k2_gen_smem(k.opts.k2, k.dual_up)
    } else {
        DEC_UP_GEN_SMEM
    };
    dec_entry(
        k.opts.book,
        k.opts.k2,
        names,
        [k2_smem, DEC_UP_K3_SMEM, gen_smem],
    )
}

fn dec_up_source(k: &Relu2DecUp) -> Source {
    let (entry, k2_gen, _) = dec_up_entry(k);
    let mut defs = vec![("R2_ONLY_KIND", if k.dual_up { 4 } else { 1 })];
    let ungrouped = !k.dual_up && (k.flags & R2_GROUPED) == 0;
    if k2_gen {
        defs.push(("R2_ONLY_K2_GEN", 1));
    } else if ungrouped && k.opts.book == 1 && k.opts.k2 == 4 {
        defs.push(("R2_UP_BTAB", 1024));
    }
    if k.clamp_bits != 0 {
        defs.push(("R2_CLAMP_BITS", k.clamp_bits as usize));
    }
    push_tune_defs(&mut defs, k.opts);
    moe_relu2_source_with(entry, defs)
}

/// Fused decode rotated trellis up projection, ReLU^2, and down prep.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "picked_trellis_r2_dec_up",
    order = Order::PerConfig,
    source = dec_up_source(self),
    launches = dec_up_launches,
    load = dec_up_load,
    load_key = tessera_lower::load_key((
        (self.rows, self.total_rows, self.hidden, self.ffn, self.count, self.repeat),
        (self.max_slots, self.active_slots, self.split_k, self.dual_up, self.flags, self.clamp_bits, self.up_form.name(), self.opts),
    )),
    sizes = [self.rows, self.hidden, self.ffn, self.split_k],
    work = self.max_slots * self.hidden * self.ffn,
    accepts = dec_up_accepts,
    emits = f32_only,
    needs = dtr_needs(dec_up_entry(self).2),
    unproven, pdl,
)]
struct Relu2DecUp {
    rows: usize,
    total_rows: usize,
    hidden: usize,
    ffn: usize,
    count: usize,
    repeat: usize,
    first: usize,
    max_slots: usize,
    active_slots: usize,
    split_k: usize,
    dual_up: bool,
    flags: u32,
    clamp_bits: u32,
    opts: DecOpts,
    up_form: &'static dyn Stored,
    scale_firsts: [usize; 3],
}

fn dec_up_accepts(k: &Relu2DecUp, input: usize, form: &dyn Stored) -> bool {
    let has_sg = (k.flags & R2_HAS_SIGNS_IN) != 0;
    match input {
        0 => x_accepts((k.flags & R2_X_BF16) != 0, form),
        1 => form.name() == "u32",
        2 => form.name() == k.up_form.name(),
        3..=5 => form.name() == "f32",
        6 if has_sg => x_accepts((k.flags & R2_SIGNS_IN_BF16) != 0, form),
        _ => false,
    }
}

fn dec_up_launches(k: &Relu2DecUp, step: &Step) -> Vec<Launch> {
    let has_sg = (k.flags & R2_HAS_SIGNS_IN) != 0;
    let chunks = k.ffn / BLOCK;
    let across = if k.dual_up {
        chunks.div_ceil(2)
    } else {
        chunks * k.split_k
    };
    let part = if k.split_k > 1 {
        step.out_at(1)
    } else {
        step.out()
    };
    let cnt = if k.split_k > 1 {
        step.out_at(2)
    } else {
        step.out()
    };
    grid_launch(
        vec![
            step.read(0),
            step.read(1),
            step.read(2),
            Arg::at(step.reads[3], k.scale_firsts[0] * k.hidden),
            Arg::at(step.reads[4], k.scale_firsts[1] * k.ffn),
            Arg::at(step.reads[5], k.scale_firsts[2] * k.ffn),
            step.read(if has_sg { 6 } else { 0 }),
            step.out(),
            part,
            cnt,
            Arg::count(k.total_rows),
            Arg::count(k.hidden),
            Arg::count(k.ffn),
            Arg::count(k.count),
            Arg::count(k.repeat),
            Arg::count(k.first),
            Arg::count(k.split_k),
            Arg::value(&k.opts.k2),
            Arg::value(&k.opts.book),
            Arg::value(&k.flags),
        ],
        across,
        k.max_slots,
    )
}

fn dec_up_load(k: &Relu2DecUp, _: usize) -> Option<Load> {
    let x_rows = k.total_rows / k.repeat;
    let grouped = (k.flags & R2_GROUPED) != 0;
    let bm = if (k.flags & R2_BM4) != 0 { 4 } else { DEC_BM };
    let chunks = k.ffn / BLOCK;
    let across = if k.dual_up {
        chunks.div_ceil(2)
    } else {
        chunks * k.split_k
    };
    let slots = k.active_slots;
    let btab_bytes = (4 * slots * chunks * btab_words(grouped, bm)) as f64;
    let mid_bytes = if k.split_k > 1 {
        (4 * k.split_k * slots * k.ffn) as f64
    } else {
        0.0
    };
    let mut reads = vec![
        k.up_form.bytes(slots * k.hidden * k.ffn) as f64,
        (elem_bytes((k.flags & R2_X_BF16) != 0) * x_rows * k.hidden) as f64,
        ids_read_bytes(grouped, k.total_rows, k.count, bm),
        (4 * slots * k.hidden) as f64,
        (8 * slots * k.ffn) as f64,
    ];
    if mid_bytes > 0.0 {
        reads.push(mid_bytes);
    }
    if (k.flags & R2_HAS_SIGNS_IN) != 0 {
        reads.push((elem_bytes((k.flags & R2_SIGNS_IN_BF16) != 0) * k.hidden) as f64);
    }
    let mut load = Load {
        threads: across * slots * THREADS,
        group: THREADS,
        trips: (k.hidden / BLOCK).div_ceil(k.split_k) as f64,
        reads,
        written: btab_bytes + mid_bytes,
        flight: 1024.0,
        group_bytes: dec_up_entry(k).2 as f64,
        ..Load::default()
    };
    apply_r2_trip(if k.dual_up { 1.5 } else { 1.0 }, &mut load);
    Some(load)
}

fn dec_dn_entry(k: &Relu2DecDown) -> (&'static str, bool, usize) {
    let names = if k.dual_ob { &DN2_NAMES } else { &DN1_NAMES };
    let k2_smem = if k.dual_ob {
        DEC_DN2_K2_SMEM
    } else {
        DEC_DN_K2_SMEM
    };
    let gen_smem = if is_k2_form(k.opts.k2, k.opts.book) {
        k2_gen_smem(k.opts.k2, k.dual_ob)
    } else {
        DEC_DN_GEN_SMEM
    };
    dec_entry(
        k.opts.book,
        k.opts.k2,
        names,
        [k2_smem, DEC_DN_K3_SMEM, gen_smem],
    )
}

fn dec_dn_source(k: &Relu2DecDown) -> Source {
    let (entry, k2_gen, _) = dec_dn_entry(k);
    let mut defs = vec![("R2_ONLY_KIND", if k.dual_ob { 3 } else { 2 })];
    if k2_gen {
        defs.push(("R2_ONLY_K2_GEN", 1));
    }
    push_tune_defs(&mut defs, k.opts);
    moe_relu2_source_with(entry, defs)
}

/// Fused decode rotated trellis down projection with direct output store.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "picked_trellis_r2_dec_down",
    order = Order::PerConfig,
    source = dec_dn_source(self),
    launches = dec_dn_launches,
    load = dec_dn_load,
    load_key = tessera_lower::load_key((
        (self.rows, self.total_rows, self.out_dim, self.ffn, self.count, self.max_slots),
        (self.active_slots, self.dual_ob, self.flags, self.down_form.name(), self.opts),
    )),
    sizes = [self.rows, self.out_dim, self.ffn],
    work = self.max_slots * self.out_dim * self.ffn,
    accepts = dec_dn_accepts,
    emits = dec_dn_emits,
    needs = dtr_needs(dec_dn_entry(self).2),
    unproven, pdl,
)]
struct Relu2DecDown {
    rows: usize,
    total_rows: usize,
    out_dim: usize,
    ffn: usize,
    count: usize,
    first: usize,
    max_slots: usize,
    active_slots: usize,
    dual_ob: bool,
    flags: u32,
    opts: DecOpts,
    down_form: &'static dyn Stored,
    sv_first: usize,
}

fn dec_dn_accepts(k: &Relu2DecDown, input: usize, form: &dyn Stored) -> bool {
    let has_sg = (k.flags & R2_HAS_SIGNS_OUT) != 0;
    match input {
        0 | 3 => form.name() == "f32",
        1 => form.name() == "u32",
        2 => form.name() == k.down_form.name(),
        4 if has_sg => x_accepts((k.flags & R2_SIGNS_OUT_BF16) != 0, form),
        _ => false,
    }
}

fn dec_dn_emits(k: &Relu2DecDown, form: &dyn Stored) -> bool {
    x_accepts((k.flags & R2_OUT_BF16) != 0, form)
}

fn dec_dn_launches(k: &Relu2DecDown, step: &Step) -> Vec<Launch> {
    let has_sg = (k.flags & R2_HAS_SIGNS_OUT) != 0;
    let n_ob = k.out_dim / BLOCK;
    let across = if k.dual_ob { n_ob.div_ceil(2) } else { n_ob };
    grid_launch(
        vec![
            step.read(0),
            step.read(1),
            step.read(2),
            Arg::at(step.reads[3], k.sv_first * k.out_dim),
            step.read(if has_sg { 4 } else { 0 }),
            step.out(),
            Arg::count(k.total_rows),
            Arg::count(k.out_dim),
            Arg::count(k.ffn),
            Arg::count(k.count),
            Arg::count(k.first),
            Arg::value(&k.opts.k2),
            Arg::value(&k.opts.book),
            Arg::value(&k.flags),
        ],
        across,
        k.max_slots,
    )
}

fn dec_dn_load(k: &Relu2DecDown, _: usize) -> Option<Load> {
    let n_ob = k.out_dim / BLOCK;
    let across = if k.dual_ob { n_ob.div_ceil(2) } else { n_ob };
    let grouped = (k.flags & R2_GROUPED) != 0;
    let bm = if (k.flags & R2_BM4) != 0 { 4 } else { DEC_BM };
    let chunks = k.ffn / BLOCK;
    let slots = k.active_slots;
    let y_elem = elem_bytes((k.flags & R2_OUT_BF16) != 0);
    let mut reads = vec![
        k.down_form.bytes(slots * k.out_dim * k.ffn) as f64,
        (4 * slots * chunks * btab_words(grouped, bm)) as f64,
        ids_read_bytes(grouped, k.total_rows, k.count, bm),
        (4 * slots * k.out_dim) as f64,
    ];
    if (k.flags & R2_HAS_SIGNS_OUT) != 0 {
        reads.push((elem_bytes((k.flags & R2_SIGNS_OUT_BF16) != 0) * k.out_dim) as f64);
    }
    let mut load = Load {
        threads: across * slots * THREADS,
        group: THREADS,
        trips: chunks as f64,
        reads,
        written: (y_elem * k.total_rows * k.out_dim) as f64,
        flight: 1024.0,
        group_bytes: dec_dn_entry(k).2 as f64,
        ..Load::default()
    };
    apply_r2_trip(if k.dual_ob { 1.5 } else { 1.0 }, &mut load);
    Some(load)
}

/// Fuses decode rotated trellis 2-projection ReLU^2 MoE stages.
fn propose_relu2_decode(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let m = match_relu2_chain(tree, at, false)?;
    let target = crate::plan_target(tree, m.x_rows);
    let tune = DecodeRelu2Tune::at(&tree.knobs, target);
    let k2_plain = (is_k2_form(m.uk2, m.ubook) || is_k2_form(m.dk2, m.dbook)) && m.up.repeat > 1;
    let ex = global_experts(tree, m.down_reads[1], m.down.count);
    if !decode_allows(tree, &m, target)
        || (k2_plain && relu2_defers(tree, m.x_rows, m.total_rows, ex))
    {
        return None;
    }
    let grouped = m.x_rows >= tune.group_min_rows() && m.total_rows >= 4;
    let bm = match (grouped, tune.bm()) {
        (true, Some(4)) => 4,
        (true, Some(DEC_BM)) | (false, _) => DEC_BM,
        (true, _)
            if m.x_rows <= 4
                && max_tiles(m.total_rows, m.down.count, 4)
                    <= max_tiles(m.total_rows, m.down.count, DEC_BM) =>
        {
            4
        }
        _ => DEC_BM,
    };
    let evict = tune.evict();
    let dual_ob = m.x_rows >= tune.dual_ob_min_rows();
    let smem_budget = if sm_arch(&tree.chip).is_some_and(|v| v < 80) {
        65_536
    } else {
        tree.group_bytes.max(98_304)
    };
    let blk_cap = |k2: u32, book: u32, dual: bool, v: Option<usize>| {
        v.map(|b| {
            if is_k2_form(k2, book) {
                b.min((smem_budget / k2_gen_smem(k2, dual)).max(1))
            } else {
                b
            }
        })
    };

    let flag = |on: bool, bit: u32| if on { bit } else { 0 };
    let mut base_up_flags = flag(m.x_bf16, R2_X_BF16)
        | flag(m.up.y_bf16, R2_UP_Y_BF16)
        | flag(m.relu_bf16, R2_RELU_BF16)
        | flag(m.down.x_bf16, R2_INNER_BF16);
    if let Some((_, sg_bf16)) = m.signs_in {
        base_up_flags |=
            R2_HAS_SIGNS_IN | flag(sg_bf16, R2_SIGNS_IN_BF16) | flag(m.up.x_bf16, R2_X_ROUND_BF16);
    }
    let base_down_flags = flag(m.down.post == 1, R2_HAS_SIGNS_OUT)
        | flag(m.down.post == 1 && m.down.o_bf16, R2_SIGNS_OUT_BF16)
        | flag(m.down.y_bf16, R2_OUT_BF16);

    let chunks = m.up.n / BLOCK;
    let out_len = m.total_rows * m.down.n;
    let max_slots = if grouped {
        max_tiles(m.total_rows, m.down.count, bm)
    } else {
        m.total_rows
    };
    let active_slots = active_slot_count(tree, m.up_reads[1], m.down.count, max_slots);
    let grp_flags = if grouped {
        R2_GROUPED | if bm == 4 { R2_BM4 } else { 0 }
    } else {
        0
    };
    let up_flags = base_up_flags | grp_flags;
    let down_flags = base_down_flags | grp_flags;
    let btab_len = max_slots * chunks * btab_words(grouped, bm);

    let sk_ways = split_k_choices(
        m.up.k,
        chunks,
        active_slots,
        m.total_rows,
        grouped,
        tune.up_split_k(),
    );
    let dual_up = match tune.dual_up() {
        Some(v) => v != 0 && grouped && chunks >= 2,
        None => grouped && chunks >= 2 && (chunks >= 16 || (chunks / 2) * active_slots >= 96),
    };
    let raw_up_min_blocks = read_min_blocks(&tune, m.ubook, m.uk2);
    let dn_min_blocks = blk_cap(
        m.dk2,
        m.dbook,
        dual_ob,
        read_min_blocks(&tune, m.dbook, m.dk2),
    );
    let ways: Vec<(usize, bool)> = sk_ways
        .into_iter()
        .map(|sk| (sk, sk == 1 && dual_up))
        .collect();
    let multi = ways.len() > 1;
    let mut drafts = Vec::with_capacity(3 * ways.len());
    for (way, (sk, dual_up)) in ways.into_iter().enumerate() {
        let up_min_blocks = blk_cap(m.uk2, m.ubook, dual_up, raw_up_min_blocks);
        let mut local = 0usize;
        let ids_read = if grouped {
            let mut g = group_draft(
                [m.total_rows, m.down.count, m.down.first, bm],
                Read::Node(m.down_reads[2]),
                tune.group_min_blocks().map(|v| v as u32),
            );
            if multi {
                g = g.choice(way);
            }
            drafts.push(g);
            local += 1;
            Read::Draft(0)
        } else {
            Read::Node(m.down_reads[2])
        };

        let up_idx = local;
        let mut up_reads = vec![
            Read::Node(m.x_in),
            ids_read,
            Read::Node(m.up_reads[1]),
            Read::Node(m.up_reads[3]),
            Read::Node(m.up_reads[4]),
            Read::Node(m.down_reads[3]),
        ];
        if let Some((sg_t, _)) = m.signs_in {
            up_reads.push(Read::Node(sg_t));
        }
        let mut up_draft = Draft::new(
            Relu2DecUp {
                rows: m.x_rows,
                total_rows: m.total_rows,
                hidden: m.up.k,
                ffn: m.up.n,
                count: m.down.count,
                repeat: m.up.repeat,
                first: m.down.first,
                scale_firsts: [m.up.su_first, m.up.sv_first, m.down.su_first],
                max_slots,
                active_slots,
                split_k: sk,
                dual_up,
                flags: up_flags,
                clamp_bits: m.clamp_bits,
                opts: DecOpts {
                    k2: m.uk2,
                    book: m.ubook,
                    evict,
                    min_blocks: up_min_blocks,
                },
                up_form: m.up.form,
            },
            up_reads,
            btab_len,
        );
        if sk > 1 {
            up_draft = up_draft
                .scratch(sk * m.total_rows * m.up.n)
                .counters(max_slots * chunks);
        }
        if multi {
            up_draft = up_draft.choice(way);
        }
        drafts.push(up_draft);

        let mut down_reads = vec![
            Read::Draft(up_idx),
            ids_read,
            Read::Node(m.down_reads[1]),
            Read::Node(m.down_reads[4]),
        ];
        if m.down.post == 1 {
            down_reads.push(Read::Node(m.down_reads[5]));
        }
        let mut dn_draft = Draft::new(
            Relu2DecDown {
                rows: m.x_rows,
                total_rows: m.total_rows,
                out_dim: m.down.n,
                ffn: m.down.k,
                count: m.down.count,
                first: m.down.first,
                sv_first: m.down.sv_first,
                max_slots,
                active_slots,
                dual_ob,
                flags: down_flags,
                opts: DecOpts {
                    k2: m.dk2,
                    book: m.dbook,
                    evict,
                    min_blocks: dn_min_blocks,
                },
                down_form: m.down.form,
            },
            down_reads,
            out_len,
        );
        if multi {
            dn_draft = dn_draft.choice(way);
        }
        drafts.push(dn_draft);
    }
    Some(drafts)
}

cuda_rule!("picked_trellis_relu2_decode", propose_relu2_decode);
