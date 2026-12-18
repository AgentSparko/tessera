//! RDNA 3/3.5 ROCm picked trellis matmul for MoE experts.

use crate::{plan_target, reduce_accepts, rocm_source};
use tessera_cuda_rocm_trellis::{DOT_CUH, match_mix};
use tessera_device::{f32_only, rocm_rule};
use tessera_graph::Order;
use tessera_linear::io::{BLOCK, THREADS, rocm_needs};
use tessera_lower::form::Load as Stored;
use tessera_lower::module::Target;
use tessera_lower::sites::{Coded, group_launch, group_load};
use tessera_lower::{Arg, Draft, Kernel, Knobs, Launch, Load, Read, Shape, Source, Step, T, Tree};
use tessera_mem::trellis::{parse_form, parse_form_half, parse_mix_half};

/// Parses ROCm-supported picked trellis forms as `(2*k, book)`.
pub(crate) fn parse_rocm_moe(name: &str) -> Option<(u32, u32)> {
    parse_form(name)
        .map(|(k, b)| (2 * k, b))
        .or_else(|| parse_mix_half(name).map(|b| (0, b)))
        .or_else(|| {
            let (k2, book) = parse_form_half(name)?;
            (book == 3 && matches!(k2, 4 | 6 | 8 | 9)).then_some((k2, book))
        })
}

pub(crate) const MAX_GROUP_EXPERTS: usize = 2047;
pub(crate) const GROUPED_BM: usize = 8;
const GROUP_SMEM: usize = (MAX_GROUP_EXPERTS + 1) * 2 * 4 + 3 * 8 * 4;
pub(crate) const DECODE_SMEM: usize = 16 * 1024 + 512;
const ROCM_MOE: &str = include_str!("moe.cu");

/// Helpers that the picked trellis kernels share.
pub(crate) const MOE_LOCAL: &[(&str, &str)] = &[("moe.cuh", include_str!("moe.cuh")), DOT_CUH];

tessera_device::device_module!(pub(crate) rocm_moe_source = Rocm("rocm_moe.kernel", ROCM_MOE, MOE_LOCAL));

tessera_kernel_registry::knob_table! {
    kernel "rocm_picked_trellis";
    split_goal = 400, knob 1..=4096;
    split_goal = 128, chip "gfx1151";
    split_max_groups = 256, knob 1..=4096;
    group_min_rows = 16, knob 1..=256;
    shared_splits = 8, knob 1..=16;
    pf_atomic_mix = 1, knob 0..=1;
    a8 = 0, knob 0..=1;
    a8 = 1, chip "gfx1151";
    a8_waves = 0, knob 0..=16;
    a8_waves = 8, chip "gfx1151";
    waves_per_eu, knob 1..=16, unset;
    prep_waves_per_eu, knob 1..=16, unset;
    reduce_waves_per_eu, knob 1..=16, unset;
}

pub(crate) fn max_pick_tiles(rows: usize, count: usize, bm: usize) -> usize {
    rows.min(rows / bm + count + 1)
}

pub(crate) fn max_pick_subtiles(rows: usize, count: usize) -> usize {
    rows.min(rows / 16 + count)
}

pub(crate) fn pre_len(rows: usize, count: usize, k: usize, a8: bool) -> usize {
    max_pick_subtiles(rows, count) * if a8 { 33 * (k / 8) } else { 8 * k }
}

pub(crate) fn use_pf_a8(tree: &Tree, tune: &Tune, site: &Coded, book: u32) -> bool {
    tune.a8() != 0 && site.turned && book == 3 && tree.chip.starts_with("gfx11")
}

pub(crate) fn pf_waves(tune: &Tune, a8: bool) -> Option<usize> {
    tune.waves_per_eu()
        .or_else(|| (a8 && tune.a8_waves() > 0).then(|| tune.a8_waves()))
}

fn moe_src(def: &'static str, waves: Option<usize>, entry: &'static str) -> Source {
    rocm_source(rocm_moe_source(), def, waves, entry)
}

/// Group meta words: two counts, tiles of four, row order.
pub(crate) fn meta_len(rows: usize, count: usize, bm: usize) -> usize {
    2 + 4 * max_pick_tiles(rows, count, bm) + rows
}

/// K splits so that low-row decode fills the device.
pub(crate) fn pick_ks(knobs: &Knobs, target: Target<'_>, s: &Coded) -> usize {
    let tune = Tune::at(knobs, target);
    let blocks = s.k / BLOCK;
    let groups = s.rows * (s.n / BLOCK);
    let most = tune.split_max_groups();
    if blocks <= 1 || groups >= most || (groups >= 128 && (blocks <= 4 || s.rows >= 32)) {
        return 1;
    }
    let goal = tune.split_goal();
    let cap = if groups >= 64 { blocks / 2 } else { blocks };
    let want = goal.div_ceil(groups.max(1)).min(cap);
    let mut best = 1;
    for d in 2..=want {
        if blocks.is_multiple_of(d) {
            best = d;
        }
    }
    best
}

pub(crate) fn decode_smem(k2: u32) -> usize {
    if k2 == 9 {
        18 * 1024 + 512
    } else {
        DECODE_SMEM
    }
}

fn decode_entry(s: &Coded, k2: u32, book: u32, grouped: bool) -> &'static str {
    match (grouped, s.turned, book, k2) {
        (false, true, 2, _) => "rocm_pick_pmcgx_t",
        (false, true, 1, _) => "rocm_pick_mul1_t",
        (false, true, 3, 9) => "rocm_pick_p16k9_t",
        (false, true, 3, _) => "rocm_pick_p16_t",
        (false, _, _, _) => "rocm_pick_gen",
        (true, true, 2, _) => "rocm_pick_grp_pmcgxt",
        (true, true, 1, _) => "rocm_pick_grp_mul1t",
        (true, true, 3, 9) => "rocm_pick_grp_p16k9",
        (true, true, 3, _) => "rocm_pick_grp_p16t",
        (true, _, _, _) => "rocm_pick_grp_gen",
    }
}

fn decode_name(s: &Coded, grouped: bool, ks: usize) -> &'static str {
    match (grouped, ks > 1, s.turned) {
        (false, false, true) => "rocm_picked_trellis_t",
        (false, false, false) => "rocm_picked_trellis",
        (false, true, true) => "rocm_picked_trellis_sk_t",
        (false, true, false) => "rocm_picked_trellis_sk",
        (true, false, true) => "rocm_picked_trellis_grp_t",
        (true, false, false) => "rocm_picked_trellis_grp",
        (true, true, true) => "rocm_picked_trellis_grp_sk_t",
        (true, true, false) => "rocm_picked_trellis_grp_sk",
    }
}

macro_rules! pf_row {
    ($s:literal) => {
        [
            concat!("rocm_pick_pf16_", $s),
            concat!("rocm_pick_pf32_", $s),
            concat!("rocm_pick_pf64_", $s),
            concat!("rocm_pick_pf128_", $s),
        ]
    };
}

fn prefill_entry(k: &RocmPickedPrefill) -> &'static str {
    const T: [[&str; 4]; 7] = [
        pf_row!("pmcgx"),
        pf_row!("mul1"),
        pf_row!("p16k9"),
        pf_row!("p16"),
        pf_row!("p16k9_a8"),
        pf_row!("p16_a8"),
        pf_row!("gen"),
    ];
    let r = match (k.site.turned, k.book, k.bits, k.a8) {
        (true, 2, _, _) => 0,
        (true, 1, _, _) => 1,
        (true, 3, 9, false) => 2,
        (true, 3, _, false) => 3,
        (true, 3, 9, true) => 4,
        (true, 3, _, true) => 5,
        _ => 6,
    };
    T[r][(k.bm / 16).ilog2().min(3) as usize]
}

pub(crate) fn tile_smem(bm: usize, k2: u32, a8: bool) -> usize {
    let kb = match (a8, k2 == 9) {
        (true, true) => 25,
        (true, false) => 24,
        (false, true) => 22,
        (false, false) => 20,
    };
    kb * 1024 + 4 * bm
}

fn prep_tag(pair: bool, a8: bool) -> [&'static str; 2] {
    match (pair, a8) {
        (false, false) => ["rocm_picked_prep", "rocm_pick_prep"],
        (true, false) => ["rocm_picked_prep_pair", "rocm_pick_prep_pair"],
        (false, true) => ["rocm_picked_prep_a8", "rocm_pick_prep_a8"],
        (true, true) => ["rocm_picked_prep_pair_a8", "rocm_pick_prep_pair_a8"],
    }
}

pub(crate) fn tile_key(s: &Coded, bm: usize, ks: usize) -> u64 {
    let f = (s.rows, s.n, s.k, s.count, s.repeat, s.turned, s.post);
    tessera_lower::load_key((f, s.form.name(), (s.x_bf16, s.y_bf16, s.o_bf16), bm, ks))
}

/// Appends the reads of the post-op operand.
fn post_reads(s: &Coded, reads: &mut Vec<f64>) {
    if s.post == 1 {
        reads.push((4 * s.n) as f64);
    } else if matches!(s.post, 2 | 4 | 7) {
        reads.push((4 * s.rows * s.n) as f64);
    }
}

/// Spreads a load over `ks` K splits of partial outputs.
pub(crate) fn split_load(mut load: Load, s: &Coded, ks: usize) -> Load {
    load.threads *= ks;
    load.trips = ((s.k / BLOCK) / ks).max(1) as f64;
    load.written *= ks as f64;
    load
}

/// Load of one grouped tile. Split tiles skip post-ops.
fn tile_load(s: &Coded, bm: usize, k2: u32, a8: bool, ks: usize, mut reads: Vec<f64>) -> Load {
    if ks == 1 {
        post_reads(s, &mut reads);
    }
    let load = Load {
        threads: (s.n / BLOCK) * max_pick_tiles(s.rows, s.count, bm) * THREADS,
        group: THREADS,
        reads,
        written: (4 * s.rows * s.n) as f64,
        flight: 1024.0,
        group_bytes: tile_smem(bm, k2, a8) as f64,
        ..Load::default()
    };
    split_load(load, s, ks)
}

pub(crate) fn tile_shape(s: &Coded, down: usize, ks: usize) -> Shape {
    Shape::Grid {
        across: (s.n / BLOCK) * ks,
        down,
        threads: THREADS,
    }
}

/// Decode launch: site arguments, cap and split count.
fn decode_launches(
    s: &Coded,
    step: &Step,
    bits: u32,
    book: u32,
    ks: usize,
    down: usize,
) -> Vec<Launch> {
    let mut args = s.args(step, bits, book);
    args.extend([Arg::value(&s.cap), Arg::count(ks)]);
    vec![Launch {
        args,
        shape: tile_shape(s, down, ks),
    }]
}

/// Picked trellis decode, one row per tile, split over K.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.site.form.suffixed(decode_name(&self.site, false, self.ks)),
    sizes = [self.site.rows, self.site.n, self.site.k],
    work = self.site.rows * self.site.n * self.site.k,
    accepts = self.site.accepts(input, form),
    emits = self.site.emits(form),
    needs = rocm_needs(decode_smem(self.bits), THREADS, false),
    order = Order::PerConfig,
    source = moe_src("ROCM_MOE_WAVES", self.min_blocks, decode_entry(&self.site, self.bits, self.book, false)),
    launches = decode_launches(&self.site, step, self.bits, self.book, self.ks, self.site.rows),
    load = decode_load,
    load_key = tile_key(&self.site, 0, self.ks),
    unproven,
)]
struct RocmPickedDecode {
    site: Coded,
    bits: u32,
    book: u32,
    ks: usize,
    min_blocks: Option<usize>,
}

fn decode_load(k: &RocmPickedDecode, _: usize) -> Option<Load> {
    let mut load = k.site.load(BLOCK, THREADS);
    load.group_bytes = decode_smem(k.bits) as f64;
    Some(split_load(load, &k.site, k.ks))
}

pub(crate) fn mix_source(min_blocks: Option<usize>, book: u32, shared: bool) -> Source {
    let entry = match (shared, book) {
        (false, 1) => "rocm_pick_mix_mul1t",
        (false, 3) => "rocm_pick_mix_p16t",
        (false, _) => "rocm_pick_mix_pmcgxt",
        (true, 1) => "rocm_mix_sh_mul1t",
        (true, 3) => "rocm_mix_sh_p16t",
        (true, _) => "rocm_mix_sh_pmcgxt",
    };
    rocm_source(rocm_moe_source(), "ROCM_MOE_WAVES", min_blocks, entry)
}

/// Fused picked trellis decode and weighted expert Mix.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.site.form.suffixed("rocm_picked_trellis_mix_t"),
    sizes = [self.site.rows, self.site.n, self.site.k, self.k_top],
    work = self.site.rows * self.site.n * self.site.k,
    accepts = mix_accepts,
    emits = self.site.emits(form),
    needs = rocm_needs(DECODE_SMEM, THREADS, false),
    order = Order::PerConfig,
    source = mix_source(self.min_blocks, self.book, false),
    launches = mix_launches,
    load = mix_load,
    load_key = tessera_lower::load_key((tile_key(&self.site, 0, 1), self.k_top, self.book)),
    unproven,
)]
struct RocmPickedMix {
    site: Coded,
    bits: u32,
    book: u32,
    k_top: usize,
    min_blocks: Option<usize>,
}

fn mix_accepts(k: &RocmPickedMix, input: usize, form: &dyn Stored) -> bool {
    if input >= 5 {
        form.name() == "f32"
    } else {
        k.site.accepts(input, form)
    }
}

fn mix_load(k: &RocmPickedMix, _: usize) -> Option<Load> {
    let mut load = k.site.load(BLOCK, THREADS);
    load.group_bytes = DECODE_SMEM as f64;
    load.reads.push((4 * k.site.rows) as f64);
    load.written = (4 * (k.site.rows / k.k_top) * k.site.n) as f64;
    Some(load)
}

fn mix_launches(k: &RocmPickedMix, step: &Step) -> Vec<Launch> {
    let s = k.site;
    let mut args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        s.su_arg(step, 3),
        s.sv_arg(step, 4),
        step.read(5),
        step.read(if s.post == 1 { 6 } else { 0 }),
        step.out(),
        step.out_at(1),
        step.out_at(2),
    ];
    for c in [s.rows, s.n, s.k, s.count, s.repeat, s.first] {
        args.push(Arg::count(c));
    }
    args.extend([
        Arg::value(&k.bits),
        Arg::count(k.k_top),
        Arg::value(&s.post),
    ]);
    vec![Launch {
        args,
        shape: tile_shape(&s, s.rows, 1),
    }]
}

/// Expert-grouped picked trellis decode, eight rows per tile.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.site.form.suffixed(decode_name(&self.site, true, self.ks)),
    sizes = [self.site.rows, self.site.n, self.site.k],
    work = self.site.rows * self.site.n * self.site.k,
    accepts = grouped_accepts,
    emits = self.site.emits(form),
    needs = rocm_needs(tile_smem(GROUPED_BM, self.bits, false), THREADS, false),
    order = Order::PerConfig,
    source = moe_src("ROCM_MOE_WAVES", self.min_blocks, decode_entry(&self.site, self.bits, self.book, true)),
    launches = decode_launches(&self.site, step, self.bits, self.book, self.ks, max_pick_tiles(self.site.rows, self.site.count, GROUPED_BM)),
    load = grouped_load,
    load_key = tile_key(&self.site, GROUPED_BM, self.ks),
    unproven,
)]
struct RocmPickedGrouped {
    site: Coded,
    bits: u32,
    book: u32,
    ks: usize,
    min_blocks: Option<usize>,
}

fn grouped_accepts(k: &RocmPickedGrouped, input: usize, form: &dyn Stored) -> bool {
    match input {
        2 => form.name() == "f32",
        _ => k.site.accepts(input, form),
    }
}

fn grouped_load(k: &RocmPickedGrouped, _: usize) -> Option<Load> {
    let s = k.site;
    let spread = s.rows * s.count / (s.count + s.rows / 2).max(1);
    let active = spread.max(s.rows.div_ceil(GROUPED_BM));
    let mut reads = vec![
        s.form.bytes(active * s.n * s.k) as f64,
        (4 * (s.rows / s.repeat) * s.k) as f64,
        (4 * meta_len(s.rows, s.count, GROUPED_BM)) as f64,
    ];
    if s.turned {
        reads.push((4 * active * s.k) as f64);
        if k.ks == 1 {
            reads.push((4 * active * s.n) as f64);
        }
    }
    Some(tile_load(&s, GROUPED_BM, k.bits, false, k.ks, reads))
}

const PREP_SMEM: usize = 4 * 1024;

/// Grouped-expert WMMA picked trellis matmul for prefill.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.site.form.suffixed(match (self.mix_k > 0, self.a8, self.site.turned) {
        (true, true, _) => "rocm_picked_pf_mix_a8_t",
        (true, false, _) => "rocm_picked_pf_mix_t",
        (false, true, _) => "rocm_picked_pf_a8_t",
        (false, false, true) => "rocm_picked_pf_t",
        (false, false, false) => "rocm_picked_pf",
    }),
    sizes = [self.site.rows, self.site.n, self.site.k, self.mix_k],
    work = self.site.rows * self.site.n * self.site.k,
    accepts = prefill_accepts,
    emits = self.site.emits(form),
    needs = rocm_needs(tile_smem(self.bm, self.bits, self.a8), THREADS, true),
    order = Order::PerConfig,
    source = moe_src("ROCM_MOE_WAVES", self.min_blocks, prefill_entry(self)),
    launches = prefill_launches,
    load = prefill_load,
    load_key = tessera_lower::load_key((tile_key(&self.site, self.bm, 1), self.pre_off, self.mix_k, self.a8)),
    unproven,
)]
pub(crate) struct RocmPickedPrefill {
    pub(crate) site: Coded,
    pub(crate) bits: u32,
    pub(crate) book: u32,
    pub(crate) bm: usize,
    pub(crate) min_blocks: Option<usize>,
    pub(crate) pre_off: usize,
    pub(crate) mix_k: usize,
    pub(crate) a8: bool,
}

fn prefill_accepts(k: &RocmPickedPrefill, input: usize, form: &dyn Stored) -> bool {
    match input {
        1 => form.name() == k.site.form.name(),
        _ => form.name() == "f32",
    }
}

fn prefill_load(k: &RocmPickedPrefill, _: usize) -> Option<Load> {
    let s = k.site;
    let passes = s.rows.div_ceil(s.count.max(1)).div_ceil(k.bm);
    let mut reads = vec![
        s.form.bytes(s.count * passes * s.n * s.k) as f64,
        (if k.a8 { 33.0 / 32.0 } else { 2.0 }) * (s.rows * s.k) as f64,
        (4 * meta_len(s.rows, s.count, k.bm)) as f64,
    ];
    if s.turned {
        reads.push((4 * s.count * s.n) as f64);
    }
    if let Some(toks) = s.rows.checked_div(k.mix_k) {
        reads.push((4 * s.rows) as f64);
        let mut load = tile_load(&s, k.bm, k.bits, k.a8, 1, reads);
        load.written = (4 * toks * s.n) as f64;
        return Some(load);
    }
    Some(tile_load(&s, k.bm, k.bits, k.a8, 1, reads))
}

fn prefill_launches(k: &RocmPickedPrefill, step: &Step) -> Vec<Launch> {
    let s = k.site;
    let read = |on: bool, i: usize| step.read(if on { i } else { 0 });
    let mut args = vec![
        Arg::at(step.reads[0], k.pre_off),
        step.read(1),
        step.read(2),
        s.read_sv(step, 3),
        read(s.has_extra(), 4),
        step.out(),
    ];
    for c in [s.rows, s.n, s.k, s.count] {
        args.push(Arg::count(c));
    }
    args.extend([
        Arg::value(&k.bits),
        Arg::value(&k.book),
        Arg::count(usize::from(s.turned)),
        Arg::value(&s.post),
        Arg::value(&s.cap),
        read(k.mix_k > 0, 4 + usize::from(s.has_extra())),
        Arg::count(k.mix_k),
    ]);
    let main = Launch {
        args: args.clone(),
        shape: tile_shape(&s, max_pick_tiles(s.rows, s.count, k.bm), 1),
    };
    if k.mix_k == 0 {
        return vec![main];
    }
    let zero_flag = (k.mix_k as u32) | 0x8000_0000;
    args[16] = Arg::value(&zero_flag);
    let shape = Shape::Grid {
        across: ((s.rows / k.mix_k) * s.n).div_ceil(1024),
        down: 1,
        threads: THREADS,
    };
    vec![Launch { args, shape }, main]
}

/// Pre-rotates active 16-row subtiles into packed WMMA f16 layout.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = prep_tag(self.su2_first.is_some(), self.a8)[0],
    sizes = [self.rows, self.k, self.count, self.bm],
    work = self.rows * self.k * if self.su2_first.is_some() { 2 } else { 1 },
    accepts = prep_accepts,
    emits = f32_only,
    needs = rocm_needs(PREP_SMEM, THREADS, false),
    order = Order::PerConfig,
    source = moe_src("ROCM_MOE_PREP_WAVES", self.min_blocks, prep_tag(self.su2_first.is_some(), self.a8)[1]),
    launches = prep_launches,
    load = prep_load,
    load_key = tessera_lower::load_key(((self.rows, self.k, self.count, self.repeat), (self.bm, self.turned, self.su2_first.is_some(), self.a8))),
    shared,
    unproven,
)]
pub(crate) struct RocmPickPrep {
    pub(crate) rows: usize,
    pub(crate) k: usize,
    pub(crate) count: usize,
    pub(crate) repeat: usize,
    pub(crate) su_first: usize,
    pub(crate) su2_first: Option<usize>,
    pub(crate) bm: usize,
    pub(crate) turned: bool,
    pub(crate) min_blocks: Option<usize>,
    pub(crate) a8: bool,
}

fn prep_accepts(_: &RocmPickPrep, _: usize, form: &dyn Stored) -> bool {
    form.name() == "f32"
}

fn prep_load(p: &RocmPickPrep, _: usize) -> Option<Load> {
    let tiles = max_pick_tiles(p.rows, p.count, p.bm);
    let mult = if p.su2_first.is_some() { 2 } else { 1 };
    let mut reads = vec![
        (4 * (p.rows / p.repeat) * p.k) as f64,
        (4 * meta_len(p.rows, p.count, p.bm)) as f64,
    ];
    if p.turned {
        reads.push((4 * mult * p.count * p.k) as f64);
    }
    Some(Load {
        threads: (p.k / BLOCK) * tiles * THREADS,
        group: THREADS,
        trips: (mult * (p.bm / 16)) as f64,
        reads,
        written: (if p.a8 { 33.0 / 32.0 } else { 2.0 }) * (mult * p.rows * p.k) as f64,
        flight: 512.0,
        group_bytes: PREP_SMEM as f64,
        ..Load::default()
    })
}

fn prep_launches(p: &RocmPickPrep, step: &Step) -> Vec<Launch> {
    let shape = Shape::Grid {
        across: p.k / BLOCK,
        down: max_pick_tiles(p.rows, p.count, p.bm),
        threads: THREADS,
    };
    let su = if p.turned {
        Arg::at(step.reads[2], p.su_first * p.k)
    } else {
        step.read(0)
    };
    let mut args = vec![step.read(0), step.read(1), su];
    if let Some(su2) = p.su2_first {
        args.push(Arg::at(step.reads[3], su2 * p.k));
    }
    let last = if p.su2_first.is_some() {
        max_pick_subtiles(p.rows, p.count)
    } else {
        usize::from(p.turned)
    };
    args.extend([
        step.out(),
        Arg::count(p.rows),
        Arg::count(p.k),
        Arg::count(p.count),
        Arg::count(p.repeat),
        Arg::count(p.bm),
        Arg::count(last),
    ]);
    vec![Launch { args, shape }]
}

/// Sums split-K picked partials and applies the rotated epilogue.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "rocm_picked_reduce",
    sizes = [self.site.rows, self.site.n, self.ks],
    work = self.site.rows * self.site.n * self.ks,
    accepts = reduce_accepts,
    emits = self.site.emits(form),
    needs = rocm_needs(0, 32, false),
    order = Order::PerConfig,
    source = moe_src("ROCM_MOE_RED_WAVES", self.min_blocks, "rocm_pick_reduce"),
    launches = reduce_launches,
    load = reduce_load,
    load_key = tile_key(&self.site, 0, self.ks),
    unproven,
)]
struct RocmPickReduce {
    site: Coded,
    ks: usize,
    min_blocks: Option<usize>,
}

fn reduce_load(r: &RocmPickReduce, _: usize) -> Option<Load> {
    let s = r.site;
    let out = s.rows * s.n;
    let mut reads = vec![(4 * r.ks * out) as f64, (4 * s.rows) as f64];
    if s.turned {
        reads.push((4 * out) as f64);
    }
    post_reads(&s, &mut reads);
    Some(Load {
        threads: (s.n / BLOCK) * s.rows * 32,
        group: 32,
        trips: r.ks as f64,
        reads,
        written: (4 * out) as f64,
        flight: 256.0,
        ..Load::default()
    })
}

fn reduce_launches(r: &RocmPickReduce, step: &Step) -> Vec<Launch> {
    let s = r.site;
    let shape = Shape::Grid {
        across: s.n / BLOCK,
        down: s.rows,
        threads: 32,
    };
    let extra = step.read(if s.has_extra() {
        2 + usize::from(s.turned)
    } else {
        0
    });
    let mut args = vec![
        step.read(0),
        step.read(1),
        s.read_sv(step, 2),
        extra,
        step.out(),
    ];
    for c in [s.rows, s.n, s.count, s.first, r.ks, usize::from(s.turned)] {
        args.push(Arg::count(c));
    }
    args.extend([Arg::value(&s.post), Arg::value(&s.cap)]);
    vec![Launch { args, shape }]
}

/// Adds a reduce of the `ks` partials of draft `part`.
fn split_drafts(
    mut drafts: Vec<Draft>,
    site: &Coded,
    reads: &[T],
    part: usize,
    ks: usize,
    red_min_blocks: Option<usize>,
) -> Vec<Draft> {
    if ks == 1 {
        return drafts;
    }
    let mut red_reads = vec![Read::Draft(part), Read::Node(reads[2])];
    if site.turned {
        red_reads.push(Read::Node(reads[4]));
    }
    if site.has_extra() {
        red_reads.push(Read::Node(reads[5]));
    }
    let reduce = RocmPickReduce {
        site: *site,
        ks,
        min_blocks: red_min_blocks,
    };
    drafts.push(Draft::new(reduce, red_reads, site.rows * site.n));
    drafts
}

/// Groups routed row indices by expert into WMMA work tiles.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "rocm_picked_group",
    sizes = [self.rows, self.count, self.bm],
    work = self.rows + self.count,
    accepts = group_accepts,
    emits = f32_only,
    needs = rocm_needs(GROUP_SMEM, THREADS, false),
    order = Order::PerConfig,
    source = Source::rocm(rocm_moe_source(), "rocm_pick_group"),
    launches = pick_group_launches,
    load = pick_group_load,
    shared,
    unproven,
)]
struct RocmPickGroup {
    rows: usize,
    count: usize,
    first: usize,
    bm: usize,
}

fn group_accepts(_: &RocmPickGroup, _: usize, form: &dyn Stored) -> bool {
    form.name() == "u32"
}

fn pick_group_load(g: &RocmPickGroup, _: usize) -> Option<Load> {
    let tiles = max_pick_tiles(g.rows, g.count, g.bm);
    let mut load = group_load(g.rows, tiles, THREADS, GROUP_SMEM);
    load.written = (4 * meta_len(g.rows, g.count, g.bm)) as f64;
    Some(load)
}

fn pick_group_launches(g: &RocmPickGroup, step: &Step) -> Vec<Launch> {
    group_launch(step, [g.rows, g.count, g.first, g.bm], THREADS)
}

/// Groups routed rows into tiles of `bm` rows.
pub(crate) fn group_draft_raw(rows: usize, count: usize, first: usize, ids: T, bm: usize) -> Draft {
    let group = RocmPickGroup {
        rows,
        count,
        first,
        bm,
    };
    Draft::new(group, [Read::Node(ids)], meta_len(rows, count, bm))
}

/// Groups coded site rows into `bm`-row tiles.
pub(crate) fn group_draft(site: &Coded, ids: T, bm: usize) -> Draft {
    group_draft_raw(site.rows, site.count, site.first, ids, bm)
}

/// Grouped prefill tile height, if the grouped path fits.
pub(crate) fn prefill_bm(site: &Coded) -> Option<usize> {
    let (r, c) = (site.rows, site.count);
    if c > MAX_GROUP_EXPERTS || r < 64 || r < c * 6 {
        return None;
    }
    Some(if r > c * 48 {
        128
    } else if r > c * 24 {
        64
    } else if r > c * 10 {
        32
    } else {
        16
    })
}

pub(crate) fn shared_tune(knobs: &Knobs, target: Target<'_>) -> (usize, Option<usize>) {
    let tune = Tune::at(knobs, target);
    (tune.shared_splits(), tune.waves_per_eu())
}

pub(crate) struct MixMatch {
    pub(crate) site: Coded,
    pub(crate) reads: Vec<T>,
    pub(crate) w_t: T,
    pub(crate) bits: u32,
    pub(crate) book: u32,
    pub(crate) k_top: usize,
    pub(crate) toks: usize,
}

fn match_mix_raw(tree: &Tree, at: T) -> Option<MixMatch> {
    let m = match_mix(tree, at)?;
    if m.w_bf16 || m.out_bf16 {
        return None;
    }
    let (site, reads) = Coded::find_capped(tree, m.down_at, BLOCK)?;
    if !site.turned
        || site.any_bf16()
        || !matches!(site.post, 0 | 1)
        || site.rows != m.rows * m.k_top
        || site.n != m.out_dim
    {
        return None;
    }
    let (bits, book) = parse_rocm_moe(site.form.name())?;
    matches!(book, 1..=3).then_some(MixMatch {
        site,
        reads,
        w_t: m.w_t,
        bits,
        book,
        k_top: m.k_top,
        toks: m.rows,
    })
}

pub(crate) fn match_mix_site(tree: &Tree, at: T) -> Option<MixMatch> {
    let m = match_mix_raw(tree, at)?;
    let target = plan_target(tree, m.site.rows);
    let tune = Tune::at(&tree.knobs, target);
    if m.bits == 9
        || m.site.rows >= tune.group_min_rows()
        || pick_ks(&tree.knobs, target, &m.site) != 1
    {
        return None;
    }
    Some(m)
}

/// Emits group, prep, and prefill matmul steps.
fn prefill_drafts(
    tree: &Tree,
    site: Coded,
    reads: &[T],
    (bits, book, bm): (u32, u32, usize),
    tune: &Tune,
    mix: Option<(T, usize)>,
) -> Vec<Draft> {
    let (w_t, mix_k) = mix.map_or((None, 0), |(w, k)| (Some(w), k));
    let a8 = use_pf_a8(tree, tune, &site, book);
    let kernel = RocmPickedPrefill {
        site,
        bits,
        book,
        bm,
        min_blocks: pf_waves(tune, a8),
        pre_off: 0,
        mix_k,
        a8,
    };
    let prep = RocmPickPrep {
        rows: site.rows,
        k: site.k,
        count: site.count,
        repeat: site.repeat,
        su_first: site.su_first,
        su2_first: None,
        bm,
        turned: site.turned,
        min_blocks: tune.prep_waves_per_eu(),
        a8,
    };
    let [prep_reads, mut pf_reads] = site.prep_pf_reads(reads);
    if let Some(w) = w_t {
        pf_reads.push(Read::Node(w));
    }
    let out_len = site.rows.checked_div(mix_k).unwrap_or(site.rows) * site.n;
    vec![
        group_draft(&site, reads[2], bm),
        Draft::new(prep, prep_reads, pre_len(site.rows, site.count, site.k, a8)),
        Draft::new(kernel, pf_reads, out_len),
    ]
}

/// Matches picked trellis decode or prefill feeding Mix.
fn propose_mix(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let m = match_mix_raw(tree, at)?;
    let (site, reads) = (m.site, m.reads);
    let target = plan_target(tree, site.rows);
    let tune = Tune::at(&tree.knobs, target);
    if tune.pf_atomic_mix() != 0
        && let Some(bm) = prefill_bm(&site)
    {
        return Some(prefill_drafts(
            tree,
            site,
            &reads,
            (m.bits, m.book, bm),
            &tune,
            Some((m.w_t, m.k_top)),
        ));
    }
    if m.bits == 9 || site.rows >= tune.group_min_rows() || pick_ks(&tree.knobs, target, &site) != 1
    {
        return None;
    }
    let kernel = RocmPickedMix {
        site,
        bits: m.bits,
        book: m.book,
        k_top: m.k_top,
        min_blocks: tune.waves_per_eu(),
    };
    let mut mix_reads = vec![reads[0], reads[1], reads[2], reads[3], reads[4], m.w_t];
    if site.post == 1 {
        mix_reads.push(reads[5]);
    }
    let draft = Draft::new(kernel, mix_reads, m.toks * site.n)
        .scratch(site.rows * site.n)
        .counters(m.toks * (site.n / BLOCK));
    Some(vec![draft])
}

/// Matches rotated or plain picked trellis matmuls on ROCm.
fn propose_rocm(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if let Some(mixed) = crate::moe_shared::propose_mix_shared(tree, at) {
        return Some(mixed);
    }
    if let Some(mixed) = propose_mix(tree, at) {
        return Some(mixed);
    }
    let (site, reads) = Coded::find_capped(tree, at, BLOCK)?;
    if site.any_bf16() {
        return None;
    }
    let (bits, book) = parse_rocm_moe(site.form.name())?;
    if bits == 9 && !site.turned {
        return None;
    }
    if let Some(glu) = crate::moe_glu::propose_glu(tree, &site, &reads, bits, book) {
        return Some(glu);
    }
    let target = plan_target(tree, site.rows);
    let tune = Tune::at(&tree.knobs, target);
    let min_blocks = tune.waves_per_eu();
    let red_blk = tune.reduce_waves_per_eu();
    if let Some(bm) = prefill_bm(&site) {
        return Some(prefill_drafts(
            tree,
            site,
            &reads,
            (bits, book, bm),
            &tune,
            None,
        ));
    }
    let ks = pick_ks(&tree.knobs, target, &site);
    let len = ks * site.rows * site.n;
    if site.count <= MAX_GROUP_EXPERTS && site.rows >= tune.group_min_rows() {
        let kernel = RocmPickedGrouped {
            site,
            bits,
            book,
            ks,
            min_blocks,
        };
        let mut grp_reads: Vec<Read> = reads.iter().copied().map(Read::Node).collect();
        grp_reads[2] = Read::Draft(0);
        let drafts = vec![
            group_draft(&site, reads[2], GROUPED_BM),
            Draft::new(kernel, grp_reads, len),
        ];
        return Some(split_drafts(drafts, &site, &reads, 1, ks, red_blk));
    }
    let kernel = RocmPickedDecode {
        site,
        bits,
        book,
        ks,
        min_blocks,
    };
    let drafts = vec![Draft::new(kernel, reads.iter().copied(), len)];
    Some(split_drafts(drafts, &site, &reads, 0, ks, red_blk))
}

rocm_rule!("rocm_picked_trellis", propose_rocm);
