//! Intel Xe2 EXLR8 trellis DPAS BF16 prefill.

use tessera_device::f32_only;
use tessera_graph::Order;
use tessera_linear::Dense;
use tessera_linear::io::x_accepts;
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Backend, Draft, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Tree, load_key,
};

use crate::tune::PrefillTune;
use crate::{BLOCK, COMMON, INTEL_LACKS, MAX_ROWS, PREFILL, ROUTE, parse_book, prefill_half_ok};

/// Rows one prefill tile covers.
pub(crate) const PRE_BM: usize = 64;
/// Columns one prefill tile covers.
pub(crate) const PRE_BN: usize = 128;
/// Threads one prefill launch schedules.
pub(crate) const PRE_THREADS: usize = 256;
/// u32 words per `(tile, 128-channel block)` A fragment.
pub(crate) const PRE_FRAG: usize = 4096;
/// Widest half-width one picked build carries at runtime.
pub(crate) const WT_MAX_K2: u32 = 8;
/// Threads one route launch schedules.
pub(crate) const GROUP_THREADS: usize = 256;
/// Shared bytes one route launch stages.
pub(crate) const GROUP_SLM: usize = 12288;

pub(crate) const PTR_PREP: &str = "intel_ptr_prep";
pub(crate) const PTR_PREP1: &str = "intel_ptr_prep1";
pub(crate) const DTR_PREP: &str = "intel_dtr_prep";
pub(crate) const PTR_PRE: &str = "intel_ptr_pre";
pub(crate) const PTR_GROUP: &str = "intel_ptr_group";
pub(crate) const PTR_MIX: &str = "intel_ptr_mix";

/// Post bits shared with the kernel.
pub(crate) const PTR_XSLOT1: u32 = 8;
pub(crate) const PTR_TILE_OUT: u32 = 16;
pub(crate) const PTR_TILE_EXTRA: u32 = 32;
pub(crate) const PTR_ROT_OUT: u32 = 64;
pub(crate) const PTR_MIX_OUT: u32 = 128;
/// Output is stored as bf16.
pub(crate) const PTR_OUT_BF16: u32 = 1 << 28;
/// The broadcast scale operand is stored as bf16.
pub(crate) const PTR_OTHER_BF16: u32 = 1 << 29;
/// Low post bits select the epilogue.
pub(crate) const PTR_OP_MASK: u32 = 7;
pub(crate) const PTR_KTOP_SHIFT: u32 = 8;

/// Prefill output flags.
pub(crate) const PRE_YBF16: u32 = 2;
pub(crate) const PRE_WBF16: u32 = 32;

/// Reads inputs `0..n` in order.
fn reads(step: &Step, n: usize) -> Vec<Arg> {
    (0..n).map(|i| step.read(i)).collect()
}

/// Appends the trailing scalars to the reads.
pub(crate) fn args_of(step: &Step, n: usize, tail: Vec<Arg>) -> Vec<Arg> {
    let mut args = reads(step, n);
    args.extend(tail);
    args
}

/// One source per `(k2, book, dense, pair, plain)` tuple.
pub(crate) fn pre_source_pair(
    k2: u32,
    book: u32,
    dense: bool,
    pair: bool,
    plain: bool,
    entry: &'static str,
) -> Source {
    type Key = (u32, u32, bool, bool, bool);
    type Cache = std::sync::Mutex<std::collections::HashMap<Key, &'static str>>;
    static CACHE: std::sync::OnceLock<Cache> = std::sync::OnceLock::new();
    let map = CACHE.get_or_init(Default::default);
    let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
    let text = *guard
        .entry((k2, book, dense, pair, plain))
        .or_insert_with(|| {
            let mut prefix = format!("#define TRELLIS_K2 {k2}\n#define TRELLIS_BOOK {book}\n");
            if dense {
                prefix.push_str("#define INTEL_TRELLIS_DENSE 1\n");
            }
            if pair {
                prefix.push_str("#define PRE_PAIR 1\n");
            }
            if plain {
                prefix.push_str("#define PRE_PLAIN 1\n");
            }
            Box::leak(format!("{prefix}{COMMON}{PREFILL}").into_boxed_str())
        });
    Source::only(Backend::Intel, text, entry)
}

/// One unpaired source per `(k2, book, dense)` triple.
pub(crate) fn pre_source(k2: u32, book: u32, dense: bool, entry: &'static str) -> Source {
    pre_source_pair(k2, book, dense, false, false, entry)
}

/// Words the kernel's `SA_WORDS` A staging reserves.
const SA_WORDS: usize = 4 * PRE_BM * 16 * 2 / 4;
/// Words the kernel's `SB_WORDS` DPAS B staging reserves.
const SB_WORDS: usize = 4 * (PRE_BN / 16) * 128;

/// Shared bytes one tile stages inside a 32 KiB window.
pub(crate) fn pre_bytes(k2: u32, pair: bool) -> usize {
    let wt = 256 * k2.max(WT_MAX_K2) as usize;
    let half = PRE_BM / 2;
    let out = half * PRE_BN;
    let xrot = half * PRE_BN / 2;
    let ids = 2 * PRE_BM * if pair { 2 } else { 1 };
    (SA_WORDS + SB_WORDS + wt).max(out + xrot + ids) * 4
}

pub(crate) fn pre_needs(bytes: usize) -> Needs {
    Needs {
        group_bytes: bytes,
        group_threads: PRE_THREADS,
        compiler: true,
        lacks: INTEL_LACKS,
        ..Needs::default()
    }
}

pub(crate) fn prep_bytes() -> usize {
    prep_bytes_pair(false)
}

pub(crate) fn prep_bytes_pair(pair: bool) -> usize {
    PRE_BM * PRE_BN * 2 + PRE_BM * 4 * if pair { 2 } else { 1 }
}

/// Fragments one prep pass writes.
pub(crate) fn frag_len(tiles: usize, blocks: usize, slots: usize) -> usize {
    tiles * blocks * PRE_FRAG * slots
}

/// Upper bound on the expert tiles a prefill pass schedules.
pub(crate) fn max_tiles(total_rows: usize, count: usize) -> usize {
    max_tiles_bm(total_rows, count, PRE_BM)
}

/// Upper bound on tiles when a bucket holds `bm` rows.
pub(crate) fn max_tiles_bm(total_rows: usize, count: usize, bm: usize) -> usize {
    (total_rows / bm + count + 1).min(total_rows.max(1))
}

/// Upper bound on paired entries a prefill pass schedules.
pub(crate) fn max_pairs(total_rows: usize, count: usize) -> usize {
    (total_rows / (2 * PRE_BM) + count + 1).min(total_rows.max(1))
}

/// Fragment slots one paired pass reserves.
pub(crate) fn pair_slots(total_rows: usize, count: usize) -> usize {
    2 * max_pairs(total_rows, count)
}

/// The route kernel's source text, paired or unpaired.
pub(crate) fn group_source_pair(pair: bool) -> Source {
    if !pair {
        return Source::only(Backend::Intel, ROUTE, PTR_GROUP);
    }
    static PAIRED: std::sync::OnceLock<&'static str> = std::sync::OnceLock::new();
    let text =
        *PAIRED.get_or_init(|| Box::leak(format!("#define PRE_PAIR 1\n{ROUTE}").into_boxed_str()));
    Source::only(Backend::Intel, text, PTR_GROUP)
}

/// Expert row groups: `(b, off, nr)` tiles and slot order.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = PTR_GROUP,
    sizes = [self.total_rows, self.count],
    work = self.total_rows + self.count,
    guess = 1.0e-12,
    emits = f32_only,
    accepts = group_accepts,
    needs = pre_needs(GROUP_SLM),
    order = Order::Any,
    source = group_source_pair(self.pair),
    launches = group_launches,
    shape = group_shape(self),
    load = group_load,
    load_key = load_key((self.total_rows, self.count, self.first, self.bm, self.pair)),
)]
pub(crate) struct PreGroup {
    pub total_rows: usize,
    pub count: usize,
    pub first: usize,
    pub bm: usize,
    pub pair: bool,
}

fn group_entries(k: &PreGroup) -> usize {
    if k.pair {
        max_pairs(k.total_rows, k.count)
    } else {
        max_tiles_bm(k.total_rows, k.count, k.bm)
    }
}

fn group_shape(_: &PreGroup) -> Shape {
    Shape::grid((1, 1), GROUP_THREADS)
}

fn group_accepts(_: &PreGroup, input: usize, form: &dyn Stored) -> bool {
    input == 0 && form.name() == "u32"
}

fn group_launches(k: &PreGroup, step: &Step) -> Vec<Launch> {
    let tail = vec![
        step.out(),
        Arg::count(k.total_rows),
        Arg::count(k.count),
        Arg::count(k.first),
        Arg::count(k.bm),
        Arg::count(group_entries(k)),
    ];
    vec![Launch {
        args: args_of(step, 1, tail),
        shape: group_shape(k),
    }]
}

fn group_load(k: &PreGroup, _: usize) -> Option<Load> {
    let stride = usize::from(k.pair) + 3;
    Some(Load {
        threads: GROUP_THREADS,
        group: GROUP_THREADS,
        trips: k.total_rows.div_ceil(GROUP_THREADS) as f64,
        reads: vec![(4 * k.total_rows) as f64],
        written: (4 * (1 + stride * group_entries(k) + k.total_rows)) as f64,
        flight: 64.0,
        group_bytes: GROUP_SLM as f64,
        ..Load::default()
    })
}

/// Dense prep: rotate rows into DPAS A fragments.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = DTR_PREP,
    sizes = [self.rows, self.hidden],
    work = self.rows * self.hidden,
    guess = 1.0e-12,
    emits = f32_only,
    accepts = dtr_accepts,
    needs = pre_needs(prep_bytes()),
    order = Order::PerConfig,
    source = pre_source(self.k2, self.book, false, DTR_PREP),
    launches = dtr_launches,
    shape = dtr_shape(self),
    load = dtr_load,
    load_key = load_key((self.rows, self.hidden, self.k2, self.book, self.x_bf16, self.turned)),
)]
pub(crate) struct DensePrep {
    pub rows: usize,
    pub hidden: usize,
    pub k2: u32,
    pub book: u32,
    pub x_bf16: bool,
    pub turned: u32,
}

fn dtr_shape(k: &DensePrep) -> Shape {
    Shape::grid((k.hidden / BLOCK, k.rows.div_ceil(PRE_BM)), PRE_THREADS)
}

pub(crate) fn dtr_accepts(k: &DensePrep, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => x_accepts(k.x_bf16, form),
        // Unturned sites hand `x` in as the unread scale filler.
        1 if k.turned == 0 => matches!(form.name(), "f32" | "bf16"),
        // The kernel reads the per-channel scale as `const float *`.
        1 => form.name() == "f32",
        _ => false,
    }
}

fn dtr_launches(k: &DensePrep, step: &Step) -> Vec<Launch> {
    let tail = vec![
        step.out(),
        Arg::count(k.rows),
        Arg::count(k.hidden),
        Arg::count(k.turned as usize),
        Arg::value(&u32::from(k.x_bf16)),
    ];
    vec![Launch {
        args: args_of(step, 2, tail),
        shape: dtr_shape(k),
    }]
}

fn dtr_load(k: &DensePrep, _: usize) -> Option<Load> {
    let tiles = k.rows.div_ceil(PRE_BM);
    Some(Load {
        threads: (k.hidden / BLOCK) * tiles * PRE_THREADS,
        group: PRE_THREADS,
        trips: (k.hidden / BLOCK) as f64,
        reads: vec![
            ((if k.x_bf16 { 2 } else { 4 }) * k.rows * k.hidden) as f64,
            (4 * k.hidden) as f64,
        ],
        written: (4 * frag_len(tiles, k.hidden / BLOCK, 1)) as f64,
        flight: 1024.0,
        group_bytes: prep_bytes() as f64,
        ..Load::default()
    })
}

/// Picked prep: expert rows into up and gate fragment slots.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = PTR_PREP,
    sizes = [self.total_rows, self.hidden, self.count],
    work = self.total_rows * self.hidden * 2,
    guess = 1.0e-12,
    emits = f32_only,
    accepts = ptr_prep_accepts,
    needs = pre_needs(prep_bytes_pair(self.pair)),
    order = Order::PerConfig,
    source = pre_source_pair(self.k2, self.book, false, self.pair, false, PTR_PREP),
    launches = ptr_prep_launches,
    shape = ptr_prep_shape(self),
    load = ptr_prep_load,
    load_key = load_key((self.total_rows, self.hidden, self.count, self.first, self.repeat, self.x_bf16, self.pair)),
)]
pub(crate) struct PickedPrep {
    pub total_rows: usize,
    pub hidden: usize,
    pub count: usize,
    pub first: usize,
    pub su_up_first: usize,
    pub su_gate_first: usize,
    pub repeat: usize,
    pub x_bf16: bool,
    pub k2: u32,
    pub book: u32,
    pub pair: bool,
    pub up_form: &'static dyn Stored,
    pub gate_form: &'static dyn Stored,
}

/// Grid shape shared by two-slot and single-slot picked prep.
pub(crate) fn prep_shape(hidden: usize, total_rows: usize, count: usize, pair: bool) -> Shape {
    let entries = if pair {
        max_pairs(total_rows, count)
    } else {
        max_tiles(total_rows, count)
    };
    Shape::grid((hidden / BLOCK, entries), PRE_THREADS)
}

fn ptr_prep_shape(k: &PickedPrep) -> Shape {
    prep_shape(k.hidden, k.total_rows, k.count, k.pair)
}

fn ptr_prep_accepts(k: &PickedPrep, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => x_accepts(k.x_bf16, form),
        1 => form.name() == "u32",
        2 => form.name() == k.up_form.name(),
        3 => form.name() == k.gate_form.name(),
        _ => false,
    }
}

fn ptr_prep_launches(k: &PickedPrep, step: &Step) -> Vec<Launch> {
    let tail = vec![
        step.out(),
        Arg::count(k.total_rows),
        Arg::count(k.hidden),
        Arg::count(k.count),
        Arg::count(k.repeat),
        Arg::count(k.first),
        Arg::count(PRE_BM),
        Arg::value(&u32::from(k.x_bf16)),
    ];
    let mut args = vec![
        step.read(0),
        step.read(1),
        Arg::at(step.reads[2], k.su_up_first * k.hidden),
        Arg::at(step.reads[3], k.su_gate_first * k.hidden),
    ];
    args.extend(tail);
    vec![Launch {
        args,
        shape: ptr_prep_shape(k),
    }]
}

fn ptr_prep_load(k: &PickedPrep, _: usize) -> Option<Load> {
    let sizes = [k.total_rows, k.hidden, k.count];
    let scale = 8 * k.hidden * k.count;
    Some(prep_cost(sizes, k.pair, k.x_bf16, scale, 2))
}

/// Load of one prep: `scale` bytes read, `per_slot` fragments.
pub(crate) fn prep_cost(
    [total_rows, hidden, count]: [usize; 3],
    pair: bool,
    x_bf16: bool,
    scale: usize,
    per_slot: usize,
) -> Load {
    let (entries, slots, stride) = if pair {
        (
            max_pairs(total_rows, count),
            pair_slots(total_rows, count),
            4,
        )
    } else {
        let t = max_tiles(total_rows, count);
        (t, t, 3)
    };
    Load {
        threads: (hidden / BLOCK) * entries * PRE_THREADS,
        group: PRE_THREADS,
        trips: (hidden / BLOCK) as f64,
        reads: vec![
            ((if x_bf16 { 2 } else { 4 }) * total_rows * hidden) as f64,
            (4 * (1 + stride * entries + total_rows)) as f64,
            scale as f64,
        ],
        written: (4 * frag_len(slots, hidden / BLOCK, per_slot)) as f64,
        flight: 1024.0,
        group_bytes: prep_bytes_pair(pair) as f64,
        ..Load::default()
    }
}

/// DPAS BF16 tile over an expert pass or dense rows.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = PTR_PRE,
    sizes = [self.rows, self.n, self.k],
    work = self.rows * self.n * self.k,
    guess = 1.0e-12,
    emits = pre_emits,
    accepts = pre_accepts,
    needs = pre_needs(pre_bytes(self.k2, self.pair)),
    order = Order::PerConfig,
    source = pre_source_pair(self.k2, self.book, self.dense, self.pair, self.turned == 0, PTR_PRE),
    launches = pre_launches,
    shape = pre_shape(self),
    load = pre_load,
    load_key = load_key((self.rows, self.n, self.k, self.count, self.first, self.bits, self.turned, pre_tag(self), self.pair, self.form.name(), self.cap.to_bits())),
)]
pub(crate) struct PreMma {
    pub rows: usize,
    pub n: usize,
    pub k: usize,
    pub count: usize,
    pub first: usize,
    pub sv_first: usize,
    pub aux_first: usize,
    pub bits: u32,
    pub turned: u32,
    pub post: u32,
    pub cap: f32,
    pub k_top: usize,
    pub k2: u32,
    pub book: u32,
    pub dense: bool,
    pub pair: bool,
    pub out_bf16: bool,
    pub form: &'static dyn Stored,
}

fn pre_tag(k: &PreMma) -> u64 {
    (k.post as u64)
        | ((k.k2 as u64) << 32)
        | ((k.book as u64) << 40)
        | ((u64::from(k.dense)) << 48)
        | ((u64::from(k.out_bf16)) << 49)
        | ((k.k_top as u64) << 50)
}

fn pre_tiles(k: &PreMma) -> usize {
    if k.dense {
        k.rows.div_ceil(PRE_BM)
    } else if k.pair {
        max_pairs(k.rows, k.count)
    } else {
        max_tiles(k.rows, k.count)
    }
}

fn pre_shape(k: &PreMma) -> Shape {
    Shape::grid((k.n / PRE_BN, pre_tiles(k)), PRE_THREADS)
}

fn pre_emits(k: &PreMma, form: &dyn Stored) -> bool {
    form.name() == if k.out_bf16 { "bf16" } else { "f32" }
}

pub(crate) fn pre_accepts(k: &PreMma, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == "u32",
        1 => form.name() == k.form.name(),
        2 => k.dense || form.name() == "u32",
        // Unturned sites never read `sv`: any small filler passes.
        3 if k.turned == 0 => matches!(form.name(), "f32" | "bf16"),
        // The broadcast scale is read at its stored width.
        4 if k.post & PTR_OTHER_BF16 != 0 => form.name() == "bf16",
        _ => form.name() == "f32",
    }
}

fn pre_launches(k: &PreMma, step: &Step) -> Vec<Launch> {
    let filler = step.read(0);
    let meta = if k.dense {
        filler.clone()
    } else {
        step.read(2)
    };
    let wants_extra = k.post & (PTR_TILE_EXTRA | PTR_MIX_OUT) != 0
        || matches!(k.post & PTR_OP_MASK, 1 | 2 | 4 | 7);
    let extra = if wants_extra {
        step.read(4)
    } else {
        filler.clone()
    };
    let aux = if k.post & PTR_ROT_OUT != 0 {
        Arg::at(step.reads[5], k.aux_first * k.n)
    } else if k.post & PTR_MIX_OUT != 0 {
        step.read(5)
    } else {
        filler.clone()
    };
    let sv = if !k.dense && k.turned != 0 {
        Arg::at(step.reads[3], k.sv_first * k.n)
    } else {
        step.read(3)
    };
    let post =
        k.post | (u32::from(k.out_bf16) * PTR_OUT_BF16) | ((k.k_top as u32) << PTR_KTOP_SHIFT);
    let tail = vec![
        extra,
        aux,
        step.out(),
        Arg::count(k.rows),
        Arg::count(k.n),
        Arg::count(k.k),
        Arg::count(if k.dense { 1 } else { k.count }),
        Arg::count(k.first),
        Arg::value(&k.bits),
        Arg::value(&k.k2),
        Arg::value(&k.turned),
        Arg::value(&post),
        Arg::value(&k.cap),
    ];
    let mut args = reads(step, 2);
    args.push(meta);
    args.push(sv);
    args.extend(tail);
    vec![Launch {
        args,
        shape: pre_shape(k),
    }]
}

fn pre_load(k: &PreMma, _: usize) -> Option<Load> {
    let blocks = k.k / BLOCK;
    let tiles = pre_tiles(k);
    let slots = if k.pair { 2 * tiles } else { tiles };
    let stride = usize::from(k.pair) + 3;
    let mut reads = vec![
        (4 * frag_len(slots, blocks, 1)) as f64,
        k.form.bytes(k.count * k.n * k.k) as f64,
        (4 * (1 + stride * tiles + k.rows)) as f64,
        (4 * k.count * k.n) as f64,
    ];
    if k.post != 0 {
        reads.push((4 * k.rows * k.n) as f64);
        reads.push((4 * k.count * k.n) as f64);
    }
    Some(Load {
        threads: (k.n / PRE_BN) * tiles * PRE_THREADS,
        group: PRE_THREADS,
        trips: blocks as f64,
        reads,
        written: ((if k.out_bf16 { 2 } else { 4 }) * k.rows * k.n) as f64,
        flight: 1024.0,
        group_bytes: pre_bytes(k.k2, k.pair) as f64,
        ..Load::default()
    })
}

/// Weighted sum of per-expert partials into token outputs.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = PTR_MIX,
    sizes = [self.rows, self.out_dim, self.k_top],
    work = self.rows * self.out_dim * self.k_top,
    guess = 1.0e-12,
    emits = mix_emits,
    accepts = mix_accepts,
    needs = pre_needs(128 * 4),
    order = Order::Any,
    source = pre_source(self.k2, self.book, false, PTR_MIX),
    launches = mix_launches,
    shape = mix_shape(self),
    load = mix_load,
    load_key = load_key((self.rows, self.out_dim, self.total_rows, self.k_top, self.flags)),
)]
pub(crate) struct PreMix {
    pub rows: usize,
    pub total_rows: usize,
    pub out_dim: usize,
    pub k_top: usize,
    pub flags: u32,
    pub k2: u32,
    pub book: u32,
    pub y_form: &'static dyn Stored,
    pub w_form: &'static dyn Stored,
}

fn mix_shape(k: &PreMix) -> Shape {
    Shape::grid((k.out_dim / PRE_BN, k.rows), 128)
}

fn mix_emits(k: &PreMix, form: &dyn Stored) -> bool {
    form.name() == k.y_form.name()
}

fn mix_accepts(k: &PreMix, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == "f32",
        1 => form.name() == k.w_form.name(),
        _ => false,
    }
}

fn mix_launches(k: &PreMix, step: &Step) -> Vec<Launch> {
    let tail = vec![
        step.out(),
        Arg::count(k.total_rows),
        Arg::count(k.out_dim),
        Arg::count(k.k_top),
        Arg::value(&k.flags),
    ];
    vec![Launch {
        args: args_of(step, 2, tail),
        shape: mix_shape(k),
    }]
}

fn mix_load(k: &PreMix, _: usize) -> Option<Load> {
    let wb = if k.flags & PRE_WBF16 != 0 { 2 } else { 4 };
    Some(Load {
        threads: (k.out_dim / PRE_BN) * k.rows * 128,
        group: 128,
        trips: k.k_top as f64,
        reads: vec![
            (4 * k.total_rows * k.out_dim) as f64,
            (wb * k.total_rows) as f64,
        ],
        written: ((if k.flags & PRE_YBF16 != 0 { 2 } else { 4 }) * k.rows * k.out_dim) as f64,
        flight: 8.0,
        group_bytes: (128 * 4) as f64,
        ..Load::default()
    })
}

/// One dense prefill site.
struct DensePlan {
    x: T,
    w: T,
    turn: Option<[T; 2]>,
    m: usize,
    n: usize,
    k: usize,
    k2: u32,
    book: u32,
    x_bf16: bool,
    y_bf16: bool,
    form: &'static dyn Stored,
}

fn check_dense_pre(tree: &Tree, at: T) -> Option<Result<DensePlan, String>> {
    let site = match Dense::find_half(tree, at, BLOCK, true)? {
        Ok(site) => site,
        Err(e) => return Some(Err(e)),
    };
    let cap = crate::decode::DenseTune::of(&tree.knobs)
        .max_rows()
        .min(MAX_ROWS);
    if site.m <= cap {
        return Some(Err(format!("m={} fits the decode cap {cap}", site.m)));
    }
    let Some((k2, book)) = parse_book(site.form.name()) else {
        return Some(Err(format!(
            "form {} is not an EXLR8 trellis form",
            site.form.name()
        )));
    };
    // Half-widths 4, 6 and 8 fill the two weight passes.
    if !prefill_half_ok(k2) {
        return Some(Err(format!("k2={k2} is outside the prefill half-widths")));
    }
    if !site.n.is_multiple_of(PRE_BN) || !site.k.is_multiple_of(BLOCK) {
        return Some(Err(format!(
            "n={} k={} must be multiples of {PRE_BN}/{BLOCK}",
            site.n, site.k
        )));
    }
    let turned = site.turn.is_some();
    let min_rows = PrefillTune::of(&tree.knobs).pre_min_rows();
    let min_rows = if turned { min_rows } else { min_rows.max(256) };
    if site.m < min_rows {
        return Some(Err(format!(
            "m={} is below pre_min_rows={min_rows}",
            site.m
        )));
    }
    Some(Ok(DensePlan {
        x: site.x,
        w: site.w,
        turn: site.turn,
        m: site.m,
        n: site.n,
        k: site.k,
        k2,
        book,
        x_bf16: site.x_bf16,
        y_bf16: site.y_bf16,
        form: site.form,
    }))
}

fn why_dense_pre(tree: &Tree, at: T) -> Option<String> {
    check_dense_pre(tree, at)?.err()
}

fn propose_dense_pre(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let plan = check_dense_pre(tree, at)?.ok()?;
    let turned = u32::from(plan.turn.is_some());
    let prep = DensePrep {
        rows: plan.m,
        hidden: plan.k,
        k2: plan.k2,
        book: plan.book,
        x_bf16: plan.x_bf16,
        turned,
    };
    let mma = PreMma {
        rows: plan.m,
        n: plan.n,
        k: plan.k,
        count: 1,
        first: 0,
        sv_first: 0,
        aux_first: 0,
        bits: plan.k2,
        turned,
        post: PTR_TILE_OUT,
        cap: 0.0,
        k_top: 0,
        k2: plan.k2,
        book: plan.book,
        dense: true,
        pair: false,
        out_bf16: plan.y_bf16,
        form: plan.form,
    };
    let frags = frag_len(plan.m.div_ceil(PRE_BM), plan.k / BLOCK, 1);
    let turn = plan.turn.unwrap_or([plan.x, plan.x]);
    Some(vec![
        Draft::new(prep, vec![Read::Node(plan.x), Read::Node(turn[0])], frags),
        Draft::new(
            mma,
            vec![
                Read::Draft(0),
                Read::Node(plan.w),
                Read::Node(plan.x),
                Read::Node(turn[1]),
            ],
            plan.m * plan.n,
        ),
    ])
}

tessera_device::device_rule!(
    INTEL_LACKS,
    "intel_trellis_prefill",
    propose_dense_pre,
    why = why_dense_pre
);

/// One picked MoE prefill chain.
pub(crate) struct PickedPlan {
    pub total_rows: usize,
    pub rows: usize,
    pub hidden: usize,
    pub ffn: usize,
    pub out_dim: usize,
    pub count: usize,
    pub first: usize,
    pub su_firsts: [usize; 3],
    pub sv_firsts: [usize; 3],
    pub repeat: usize,
    pub k_top: usize,
    pub x_bf16: bool,
    pub out_bf16: bool,
    pub w_bf16: bool,
    pub gk2: u32,
    pub gbook: u32,
    pub gbits: u32,
    pub gate_cap: f32,
    pub uk2: u32,
    pub ubook: u32,
    pub ubits: u32,
    pub up_cap: f32,
    pub gate_post: u32,
    pub up_post: u32,
    pub dk2: u32,
    pub dbook: u32,
    pub dbits: u32,
    pub gate_form: &'static dyn Stored,
    pub up_form: &'static dyn Stored,
    pub down_form: &'static dyn Stored,
    pub y_form: &'static dyn Stored,
    pub w_form: &'static dyn Stored,
    pub pair: bool,
    pub reads: Vec<T>,
}

/// Drafts for the picked chain, group through mix.
pub(crate) fn picked_drafts(plan: &PickedPlan) -> Vec<Draft> {
    let pair = plan.pair;
    let entries = if pair {
        max_pairs(plan.total_rows, plan.count)
    } else {
        max_tiles(plan.total_rows, plan.count)
    };
    let slots = if pair {
        pair_slots(plan.total_rows, plan.count)
    } else {
        entries
    };
    let stride = usize::from(pair) + 3;
    let blocks = plan.hidden / BLOCK;
    let group = PreGroup {
        total_rows: plan.total_rows,
        count: plan.count,
        first: plan.first,
        bm: PRE_BM,
        pair,
    };
    let prep = PickedPrep {
        total_rows: plan.total_rows,
        hidden: plan.hidden,
        count: plan.count,
        first: plan.first,
        su_up_first: plan.su_firsts[0],
        su_gate_first: plan.su_firsts[1],
        repeat: plan.repeat,
        x_bf16: plan.x_bf16,
        k2: plan.gk2,
        book: plan.gbook,
        pair,
        up_form: plan.up_form,
        gate_form: plan.gate_form,
    };
    let up = PreMma {
        rows: plan.total_rows,
        n: plan.ffn,
        k: plan.hidden,
        count: plan.count,
        first: plan.first,
        sv_first: plan.sv_firsts[0],
        aux_first: 0,
        bits: plan.ubits,
        turned: 1,
        post: PTR_TILE_OUT | (plan.up_post & PTR_OP_MASK),
        cap: plan.up_cap,
        k_top: 0,
        k2: plan.uk2,
        book: plan.ubook,
        dense: false,
        pair,
        out_bf16: false,
        form: plan.up_form,
    };
    let gate_post = PTR_ROT_OUT | PTR_TILE_EXTRA | (plan.gate_post & PTR_OP_MASK) | PTR_XSLOT1;
    let gate = PreMma {
        rows: plan.total_rows,
        n: plan.ffn,
        k: plan.hidden,
        count: plan.count,
        first: plan.first,
        sv_first: plan.sv_firsts[1],
        aux_first: plan.su_firsts[2],
        bits: plan.gbits,
        turned: 1,
        post: gate_post,
        cap: plan.gate_cap,
        k_top: 0,
        k2: plan.gk2,
        book: plan.gbook,
        dense: false,
        pair,
        out_bf16: false,
        form: plan.gate_form,
    };
    let down = PreMma {
        rows: plan.total_rows,
        n: plan.out_dim,
        k: plan.ffn,
        count: plan.count,
        first: plan.first,
        sv_first: plan.sv_firsts[2],
        aux_first: 0,
        bits: plan.dbits,
        turned: 1,
        post: 0,
        cap: 0.0,
        k_top: plan.k_top,
        k2: plan.dk2,
        book: plan.dbook,
        dense: false,
        pair,
        out_bf16: false,
        form: plan.down_form,
    };
    let flags = (u32::from(plan.out_bf16) * PRE_YBF16) | (u32::from(plan.w_bf16) * PRE_WBF16);
    let mix = PreMix {
        rows: plan.rows,
        total_rows: plan.total_rows,
        out_dim: plan.out_dim,
        k_top: plan.k_top,
        flags,
        k2: plan.dk2,
        book: plan.dbook,
        y_form: plan.y_form,
        w_form: plan.w_form,
    };
    let r = &plan.reads;
    vec![
        Draft::new(
            group,
            vec![Read::Node(r[0])],
            1 + stride * entries + plan.total_rows,
        ),
        Draft::new(
            prep,
            vec![
                Read::Node(r[1]),
                Read::Draft(0),
                Read::Node(r[2]),
                Read::Node(r[3]),
            ],
            frag_len(slots, blocks, 2),
        ),
        Draft::new(
            up,
            vec![
                Read::Draft(1),
                Read::Node(r[4]),
                Read::Draft(0),
                Read::Node(r[5]),
            ],
            plan.total_rows * plan.ffn,
        ),
        Draft::new(
            gate,
            vec![
                Read::Draft(1),
                Read::Node(r[6]),
                Read::Draft(0),
                Read::Node(r[7]),
                Read::Draft(2),
                Read::Node(r[8]),
            ],
            frag_len(slots, plan.ffn / BLOCK, 1),
        ),
        Draft::new(
            down,
            vec![
                Read::Draft(3),
                Read::Node(r[9]),
                Read::Draft(0),
                Read::Node(r[10]),
            ],
            plan.total_rows * plan.out_dim,
        ),
        Draft::new(
            mix,
            vec![Read::Draft(4), Read::Node(r[11])],
            plan.rows * plan.out_dim,
        ),
    ]
}
