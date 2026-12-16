//! Each row's largest entries, best first.

use tessera_codegen::prelude::*;
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored};
use tessera_lower::module::Target;
use tessera_lower::{
    Draft, Kernel, Knobs, Launch, Load, Needs, Read, Shape, Step, T, Tree, load_key, sites,
};

use crate::radix::{HIST_BINS, RADIX_MAX_K, RADIX_THREADS, RadixTopK};

tessera_lower::knob_table! {
    kernel "argmax" as ArgmaxTune;
    parts = 512, knob 1..=4096;
    chunk_min_width = 512, knob 1..=1_048_576;
    chunk_max_k = 32, knob 1..=64;
    radix_min_k = 33, knob 2..=8192;
    argmax_threads = 256, knob 32..=1024;
    chunk_threads = 128, knob 32..=1024;
    merge_threads = 256, knob 32..=1024;
    merge_max = 1024, knob 32..=4096;
    radix_threads = RADIX_THREADS as usize, knob 64..=1024;
    cache_keys, knob 0..=1, unset;
    parts = 384, chip "sm_121";
    parts = 192, rows 1..=32, chip "sm_121";
    merge_threads = 512, chip "sm_121";
    radix_threads = 512, chip "sm_121";
    radix_threads = 1024, rows 1..=32, chip "sm_121";
}

#[derive(Clone, Copy)]
struct ArgmaxCfg {
    parts: usize,
    chunk_min_width: usize,
    chunk_max_k: usize,
    radix_min_k: usize,
    argmax_threads: u32,
    chunk_threads: u32,
    merge_threads: u32,
    merge_max: u32,
    radix_threads: u32,
    cache_keys: Option<bool>,
}

impl ArgmaxCfg {
    fn at(knobs: &Knobs, target: Target<'_>) -> Option<Self> {
        let tune = ArgmaxTune::at(knobs, target);
        let cfg = Self {
            parts: tune.parts(),
            chunk_min_width: tune.chunk_min_width(),
            chunk_max_k: tune.chunk_max_k(),
            radix_min_k: tune.radix_min_k(),
            argmax_threads: tune.argmax_threads() as u32,
            chunk_threads: tune.chunk_threads() as u32,
            merge_threads: tune.merge_threads() as u32,
            merge_max: tune.merge_max() as u32,
            radix_threads: tune.radix_threads() as u32,
            cache_keys: tune.cache_keys().map(|v| v != 0),
        };
        let pow2 = cfg.argmax_threads.is_power_of_two()
            && cfg.chunk_threads.is_power_of_two()
            && cfg.radix_threads.is_power_of_two()
            && HIST_BINS.is_multiple_of(cfg.radix_threads);
        pow2.then_some(cfg)
    }
}

/// The best index in each piece of each row.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(peaks, threads = self.rows * self.parts, work = self.rows * self.width)]
pub(crate) struct Peaks {
    pub rows: usize,
    pub width: usize,
    pub parts: usize,
}

/// Coalesced warp-per-chunk peaks scan matching `Peaks` layout.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    peaks_chunk,
    sizes = [self.rows, self.width, self.parts],
    work = self.rows * self.width,
    needs = group_needs(8 * 128, 128),
    launches = peaks_chunk_launches,
)]
pub(crate) struct PeaksChunk {
    pub rows: usize,
    pub width: usize,
    pub parts: usize,
}

fn peaks_chunk_launches(p: &PeaksChunk, step: &Step) -> Vec<Launch> {
    grid_launch(
        step,
        &[p.rows, p.width, p.parts],
        p.rows * p.parts.div_ceil(4),
        128,
    )
}

/// The best of each row's peaks.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    argmax(self.threads, self.threads.trailing_zeros(), self.threads / 2),
    sizes = [self.rows, self.width, self.parts],
    work = self.rows * self.parts,
    needs = group_needs(8 * self.threads as usize, self.threads),
    launches = argmax_launches,
)]
pub(crate) struct Argmax {
    pub rows: usize,
    pub width: usize,
    pub parts: usize,
    pub first: usize,
    pub whole: usize,
    pub threads: u32,
}

/// Group memory of `bytes` for `threads`.
pub(super) fn group_needs(bytes: usize, threads: u32) -> Needs {
    Needs {
        group_bytes: bytes,
        group_threads: threads as usize,
        ..Needs::default()
    }
}

/// One launch of `across` blocks of `threads`.
pub(super) fn grid_launch(
    step: &Step,
    sizes: &[usize],
    across: usize,
    threads: u32,
) -> Vec<Launch> {
    let shape = Shape::grid((across, 1), threads as usize);
    vec![Launch::plain(step, sizes, shape)]
}

fn argmax_launches(k: &Argmax, step: &Step) -> Vec<Launch> {
    grid_launch(
        step,
        &[k.rows, k.width, k.parts, k.first, k.whole],
        k.rows,
        k.threads,
    )
}

/// One thread per entry or pick, whichever is more.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    top_k,
    threads = self.rows * self.width.max(self.k),
    work = self.rows.saturating_mul(self.width).saturating_mul(self.width.max(self.k)),
)]
pub(crate) struct TopK {
    pub rows: usize,
    pub width: usize,
    pub k: usize,
    pub first: usize,
    pub whole: usize,
}

/// Top `k` indices inside each winning chunk of each row.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    chunk_top(self.threads, self.threads.trailing_zeros(), self.threads / 2),
    sizes = [self.rows, self.width, self.parts, self.k],
    work = self.rows * self.width * self.k / self.parts.max(1),
    needs = group_needs(8 * self.threads as usize, self.threads),
    launches = chunk_launches,
)]
pub(crate) struct ChunkTop {
    pub rows: usize,
    pub width: usize,
    pub parts: usize,
    pub k: usize,
    pub threads: u32,
}

fn chunk_launches(c: &ChunkTop, step: &Step) -> Vec<Launch> {
    grid_launch(
        step,
        &[c.rows, c.width, c.parts, c.k],
        c.rows * c.k,
        c.threads,
    )
}

/// Selects top `k` from `total` distinct row candidates.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    merge_top(self.threads, self.merge_max),
    sizes = [self.rows, self.width, self.total, self.k],
    work = self.rows * self.total * self.total,
    needs = group_needs(8 * self.merge_max as usize, self.threads),
    launches = merge_launches,
)]
pub(crate) struct MergeTop {
    pub rows: usize,
    pub width: usize,
    pub total: usize,
    pub k: usize,
    pub first: usize,
    pub whole: usize,
    pub threads: u32,
    pub merge_max: u32,
}

fn merge_launches(m: &MergeTop, step: &Step) -> Vec<Launch> {
    grid_launch(
        step,
        &[m.rows, m.width, m.total, m.k, m.first, m.whole],
        m.rows,
        m.threads,
    )
}

/// Picks go by value, then index. Spare picks hold `whole`.
#[kernel]
fn top_k(x: Buf<F32>, mut out: BufMut<U32>, rows: u32, width: u32, k: u32, first: u32, whole: u32) {
    let span = if width > k { width } else { k };
    if gid() >= rows * span {
        return;
    }
    let row = gid() / span;
    let t = gid() % span;
    let at = row as u64 * width as u64;
    let mut v = 0u32;
    if t < width {
        v = crate::radix::float_key(x[at + t as u64]);
    }
    // An entry's place counts the entries ahead of it.
    let mut place = 0u32;
    let mut finite = 0u32;
    for i in 0..width {
        let w = crate::radix::float_key(x[at + i as u64]);
        if w > 0u32 {
            finite += 1;
        }
        if w > v || (w == v && i < t) {
            place += 1;
        }
    }
    if v > 0u32 && place < k {
        out[(row * k + place) as u64] = first + t;
    }
    if t >= finite && t < k {
        out[(row * k + t) as u64] = whole;
    }
}

/// Best entry ends in slot 0. Lowest index wins ties.
#[kernel]
fn best_of(val_s: &mut Shared<u32>, idx_s: &mut Shared<u32>, steps: u32, half: u32) {
    let l = lid();
    for shift in 0..steps {
        let s = half >> shift;
        if l < s {
            let ov = val_s[l + s];
            let oi = idx_s[l + s];
            if ov > val_s[l] || (ov == val_s[l] && oi < idx_s[l]) {
                val_s[l] = ov;
                idx_s[l] = oi;
            }
        }
        barrier();
    }
}

/// Strictly greater, so the lowest index wins ties.
#[kernel]
fn peaks(x: Buf<F32>, mut out: BufMut<U32>, rows: u32, width: u32, parts: u32) {
    if gid() >= rows * parts {
        return;
    }
    let span = (width + parts - 1) / parts;
    let from = (gid() % parts) * span;
    let to = if from + span < width {
        from + span
    } else {
        width
    };
    let at = (gid() / parts) as u64 * width as u64;
    let mut arg = width;
    let mut best = 0u32;
    for i in from..to {
        let v = crate::radix::float_key(x[at + i as u64]);
        if v > best {
            best = v;
            arg = i;
        }
    }
    out[gid() as u64] = arg;
}

/// Coalesced warp-per-chunk peaks scan with lowest-index tie breaking.
#[kernel]
fn peaks_chunk(x: Buf<F32>, mut out: BufMut<U32>, rows: u32, width: u32, parts: u32) {
    let blk = gid() / 128;
    let groups = (parts + 3) / 4;
    let row = blk / groups;
    if row >= rows {
        return;
    }
    let l = lid();
    let warp = l / 32;
    let lane = l % 32;
    let p = (blk % groups) * 4 + warp;
    let mut arg = width;
    let mut best = 0u32;
    if p < parts {
        let span = (width + parts - 1) / parts;
        let from = p * span;
        let to = if from + span < width {
            from + span
        } else {
            width
        };
        let at = row as u64 * width as u64;
        for i in (from + lane..to).by(32) {
            let v = crate::radix::float_key(x[at + i as u64]);
            if v > best {
                best = v;
                arg = i;
            }
        }
    }
    let mut val_s = shared::<u32>(128);
    let mut idx_s = shared::<u32>(128);
    val_s[l] = best;
    idx_s[l] = arg;
    barrier();
    let base = warp * 32;
    for shift in 0..5u32 {
        let s = 16u32 >> shift;
        if lane < s {
            let ov = val_s[base + lane + s];
            let oi = idx_s[base + lane + s];
            let cv = val_s[l];
            let ci = idx_s[l];
            if ov > cv || (ov == cv && oi < ci) {
                val_s[l] = ov;
                idx_s[l] = oi;
            }
        }
        barrier();
    }
    if lane == 0 && p < parts {
        out[(row * parts + p) as u64] = idx_s[base];
    }
}

/// A piece with nothing finite holds `whole`.
#[kernel]
fn argmax(
    x: Buf<F32>,
    peaks: Buf<U32>,
    mut out: BufMut<U32>,
    rows: u32,
    width: u32,
    parts: u32,
    first: u32,
    whole: u32,
    #[build] threads: u32,
    #[build] steps: u32,
    #[build] half: u32,
) {
    let row = gid() / threads;
    if row >= rows {
        return;
    }
    let l = lid();
    let at = row as u64 * width as u64;
    let mut arg = width;
    let mut best = 0u32;
    for p in (l..parts).by(threads) {
        let i = peaks[(row * parts + p) as u64];
        if i < width {
            let v = crate::radix::float_key(x[at + i as u64]);
            if v > best || (v == best && i < arg) {
                best = v;
                arg = i;
            }
        }
    }
    let mut val_s = shared::<u32>(threads);
    let mut idx_s = shared::<u32>(threads);
    val_s[l] = best;
    idx_s[l] = arg;
    barrier();
    best_of(&mut val_s, &mut idx_s, steps, half);
    if l == 0 {
        let win = idx_s[0];
        out[row as u64] = if win < width { first + win } else { whole };
    }
}

/// Top `k` indices inside each winning chunk.
#[kernel]
fn chunk_top(
    x: Buf<F32>,
    winners: Buf<U32>,
    mut out: BufMut<U32>,
    rows: u32,
    width: u32,
    parts: u32,
    k: u32,
    #[build] threads: u32,
    #[build] steps: u32,
    #[build] half: u32,
) {
    let item = gid() / threads;
    if item >= rows * k {
        return;
    }
    let l = lid();
    let row = item / k;
    let win = winners[item as u64];
    let dst = (item * k) as u64;
    if win >= width {
        for p in (l..k).by(threads) {
            out[dst + p as u64] = width;
        }
        return;
    }
    let span = (width + parts - 1) / parts;
    let from = (win / span) * span;
    let to = if from + span < width {
        from + span
    } else {
        width
    };
    let at = row as u64 * width as u64;
    let mut val_s = shared::<u32>(threads);
    let mut idx_s = shared::<u32>(threads);
    if l == 0 {
        out[dst] = win;
    }
    let mut cap = crate::radix::float_key(x[at + win as u64]);
    let mut prev = win;
    for p in 1..k {
        let mut arg = width;
        let mut best = 0u32;
        for i in (from + l..to).by(threads) {
            let v = crate::radix::float_key(x[at + i as u64]);
            if v > 0u32 {
                let under = v < cap || (v == cap && i > prev);
                if under && (v > best || (v == best && i < arg)) {
                    best = v;
                    arg = i;
                }
            }
        }
        val_s[l] = best;
        idx_s[l] = arg;
        barrier();
        best_of(&mut val_s, &mut idx_s, steps, half);
        cap = val_s[0];
        prev = idx_s[0];
        if l == 0 {
            out[dst + p as u64] = prev;
        }
        barrier();
    }
}

/// Selects top `k` from `total` distinct row candidates.
#[kernel]
fn merge_top(
    x: Buf<F32>,
    cands: Buf<U32>,
    mut out: BufMut<U32>,
    rows: u32,
    width: u32,
    total: u32,
    k: u32,
    first: u32,
    whole: u32,
    #[build] threads: u32,
    #[build] merge_max: u32,
) {
    let row = gid() / threads;
    if row >= rows {
        return;
    }
    let l = lid();
    let at = row as u64 * width as u64;
    let base = (row * total) as u64;
    let mut vals = shared::<u32>(merge_max);
    let mut idxs = shared::<u32>(merge_max);
    for m in (l..total).by(threads) {
        let idx = cands[base + m as u64];
        idxs[m] = idx;
        vals[m] = 0u32;
        if idx < width {
            vals[m] = crate::radix::float_key(x[at + idx as u64]);
        }
    }
    barrier();
    for t in (l..total).by(threads) {
        let idx = idxs[t];
        let val = vals[t];
        let mut rank = 0u32;
        let mut seen = 0u32;
        for m in 0..total {
            let other = vals[m];
            let j = idxs[m];
            if other > 0u32 {
                seen += 1;
            }
            if other > val || (other == val && j < idx) {
                rank += 1;
            }
        }
        if val > 0u32 && rank < k {
            out[(row * k + rank) as u64] = first + idx;
        }
        if t >= seen && t < k {
            out[(row * k + t) as u64] = whole;
        }
    }
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let sites::Top {
        x,
        rows,
        width,
        k,
        first,
        whole,
    } = tree.site(at)?;
    let cfg = ArgmaxCfg::at(&tree.knobs, crate::plan_target(tree, rows))?;
    let parts = cfg.parts.min(width);
    let first_peaks = |parts: usize| {
        if width >= parts * 16 && rows <= (1 << 25) / parts.div_ceil(4) {
            Draft::new(PeaksChunk { rows, width, parts }, [x], rows * parts)
        } else {
            Draft::new(Peaks { rows, width, parts }, [x], rows * parts)
        }
    };
    if k > 1 {
        let can_chunk = width > cfg.chunk_min_width
            && k <= cfg.chunk_max_k
            && k * k <= cfg.merge_max as usize
            && parts >= k
            && parts <= cfg.merge_max as usize;
        if can_chunk {
            let merge = |total, first, whole, src| {
                Draft::new(
                    MergeTop {
                        rows,
                        width,
                        total,
                        k,
                        first,
                        whole,
                        threads: cfg.merge_threads,
                        merge_max: cfg.merge_max,
                    },
                    [Read::Node(x), Read::Draft(src)],
                    rows * k,
                )
            };
            return Some(vec![
                first_peaks(parts),
                merge(parts, 0, width, 0),
                Draft::new(
                    ChunkTop {
                        rows,
                        width,
                        parts,
                        k,
                        threads: cfg.chunk_threads,
                    },
                    [Read::Node(x), Read::Draft(1)],
                    rows * k * k,
                ),
                merge(k * k, first, whole, 2),
            ]);
        }
        let mut drafts = vec![Draft::new(
            TopK {
                rows,
                width,
                k,
                first,
                whole,
            },
            [x],
            rows * k,
        )];
        if k >= cfg.radix_min_k && k <= RADIX_MAX_K {
            drafts.push(
                Draft::new(
                    RadixTopK {
                        rows,
                        width,
                        k,
                        first,
                        whole,
                        threads: cfg.radix_threads,
                        cache_keys: cfg.cache_keys.unwrap_or(k <= 2048),
                    },
                    [x],
                    rows * k,
                )
                .choice(1),
            );
        }
        return Some(drafts);
    }
    let parts = parts.max(1);
    let both = [Read::Node(x), Read::Draft(0)];
    Some(vec![
        first_peaks(parts),
        Draft::new(
            Argmax {
                rows,
                width,
                parts,
                first,
                whole,
                threads: cfg.argmax_threads,
            },
            both,
            rows,
        ),
    ])
}

tessera_lower::rule!("argmax", propose);

/// Splits apply below this row count.
const SPLIT_ROWS: usize = 32;

/// Rows wider than this split across groups.
const SPLIT_MIN_WIDTH: usize = 8192;

/// Fewest logits one split part scans.
const PART_MIN: usize = 1024;

/// The most parts in one split row.
const PART_MAX: usize = 64;

/// Lanes that share one slot of group memory.
const LANES: usize = 32;

/// One entry in a backend kernel file.
#[derive(Debug, PartialEq, Eq)]
pub struct Entry {
    pub name: &'static str,
    pub entry: &'static str,
    /// Its own threads and group bytes.
    pub size: Option<(usize, usize)>,
}

impl Entry {
    /// An entry with the base's thread count.
    pub const fn new(name: &'static str, entry: &'static str) -> Self {
        Self {
            name,
            entry,
            size: None,
        }
    }

    pub const fn sized(
        name: &'static str,
        entry: &'static str,
        threads: usize,
        group_bytes: usize,
    ) -> Self {
        Self {
            name,
            entry,
            size: Some((threads, group_bytes)),
        }
    }

    /// Threads and group bytes. Each lane group keeps eight bytes.
    fn size(&self, tune: Tune) -> (usize, usize) {
        self.size.unwrap_or_else(|| {
            let threads = tune.threads();
            (threads, threads / LANES * 8)
        })
    }
}

/// Small `k` top-k entries beside the argmax entries.
#[derive(Debug, PartialEq, Eq)]
pub struct Top {
    pub small: Entry,
    pub select: Entry,
    pub max_k: usize,
    /// The widest row that fits `small` group memory.
    pub max_width: usize,
    /// Most `select` parts, and the narrowest part.
    pub parts: usize,
}

/// An entry without its own size reads the thread count.
const fn required(port: &Port) -> &'static [&'static str] {
    let top = match &port.top {
        Some(top) => top.small.size.is_none() || top.select.size.is_none(),
        None => false,
    };
    let bare = port.row.size.is_none() || port.part.size.is_none() || port.fin.size.is_none();
    if bare || top { &["threads"] } else { &[] }
}

tessera_lower::kernel_base! {
    kernel "argmax";
    abstract {
        row: Entry,
        part: Entry,
        fin: Entry,
        // Groups a split launch aims to fill.
        groups: usize,
        guess: f64,
    }
    default {
        top: Option<Top> = None;
        // Entries take bf16 logits and a form flag.
        bf16: bool = false;
    }
    concrete {
        // Threads in a group of an unsized entry.
        threads: ARGMAX_THREADS = 256;
    }
}

#[derive(Clone, Copy, Debug)]
enum Stage {
    Row,
    Part,
    Fin,
    Small,
    Select,
}

/// One argmax or small top-k entry of a backend file.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.entry.name,
    sizes = self.sizes(),
    work = self.work(),
    guess = self.port.guess,
    needs = self.port.module.needs(self.group_bytes, self.threads),
    accepts = picked_accepts,
    emits = u32_out,
    source = self.port.source(self.tune, self.entry.entry),
    launches = picked_launches,
    load = picked_load,
    load_key = load_key((self.sizes(), self.bf16, self.threads, self.group_bytes)),
)]
struct Picked {
    stage: Stage,
    entry: &'static Entry,
    port: &'static Port,
    tune: Tune,
    threads: usize,
    group_bytes: usize,
    rows: usize,
    width: usize,
    parts: usize,
    k: usize,
    first: usize,
    whole: usize,
    bf16: bool,
}

impl Picked {
    fn sizes(&self) -> Vec<usize> {
        let (rows, width, parts, k) = (self.rows, self.width, self.parts, self.k);
        match self.stage {
            Stage::Row => vec![rows, width],
            Stage::Part | Stage::Fin => vec![rows, width, parts],
            Stage::Small => vec![rows, width, k],
            Stage::Select => vec![rows, width, parts, k],
        }
    }

    fn work(&self) -> usize {
        let (rows, width, parts, k) = (self.rows, self.width, self.parts, self.k);
        match self.stage {
            Stage::Row | Stage::Part => rows * width,
            Stage::Fin => rows * parts,
            Stage::Small => rows * width * k,
            Stage::Select => rows * k * width.div_ceil(parts.max(1)),
        }
    }

    /// Bytes per logit.
    fn elem(&self) -> usize {
        if self.bf16 { 2 } else { 4 }
    }

    /// Logits one group reads per trip.
    fn stride(&self) -> usize {
        self.threads * 16 / self.elem()
    }
}

/// Accepts only `u32` outputs.
pub(crate) fn u32_out<K>(_: &K, form: &dyn Stored) -> bool {
    form.name() == "u32"
}

fn picked_accepts(p: &Picked, input: usize, form: &dyn Stored) -> bool {
    let want = match (input, p.bf16) {
        (0, true) => BF16_FORM.name(),
        (0, false) => F32_FORM.name(),
        _ => "u32",
    };
    form.name() == want
}

fn picked_launches(p: &Picked, step: &Step) -> Vec<Launch> {
    let (rows, width, parts, k) = (p.rows, p.width, p.parts, p.k);
    let (first, whole) = (p.first, p.whole);
    let (mut counts, across, down) = match p.stage {
        Stage::Row => (vec![rows, width, first, whole], rows, 1),
        Stage::Part => (vec![rows, width, parts], parts, rows),
        Stage::Fin => (vec![rows, width, parts, first, whole], rows, 1),
        Stage::Small => (vec![rows, width, k, first, whole], rows, 1),
        Stage::Select => (vec![rows, width, parts, k, first, whole], rows, 1),
    };
    if p.port.bf16 {
        counts.push(usize::from(p.bf16));
    }
    let shape = Shape::grid((across, down), p.threads);
    vec![Launch::plain(step, &counts, shape)]
}

fn picked_load(p: &Picked, _: usize) -> Option<Load> {
    let (rows, width, parts, k) = (p.rows, p.width, p.parts, p.k);
    let (elem, threads) = (p.elem(), p.threads);
    let chunk = width.div_ceil(parts.max(1));
    let (groups, trips, read, written) = match p.stage {
        Stage::Row => (rows, width.div_ceil(p.stride()), elem * rows * width, rows),
        Stage::Part => {
            let trips = chunk.div_ceil(p.stride());
            (rows * parts, trips, elem * rows * width, rows * parts)
        }
        Stage::Fin => (
            rows,
            parts.div_ceil(threads),
            (4 + elem) * rows * parts,
            rows,
        ),
        Stage::Small => (
            rows,
            k * width.div_ceil(threads),
            elem * rows * width,
            rows * k,
        ),
        Stage::Select => {
            let trips = k * chunk.div_ceil(p.stride());
            (rows, trips, elem * rows * k * chunk, rows * k)
        }
    };
    Some(Load {
        threads: groups * threads,
        group: threads,
        trips: trips as f64,
        reads: vec![read as f64],
        written: (4 * written) as f64,
        flight: threads as f64,
        group_bytes: p.group_bytes as f64,
        ..Load::default()
    })
}

/// Two drafts: `part` peaks, then `end` reads them.
fn split(part: Picked, end: Picked, x: T, len: usize) -> Vec<Draft> {
    let peaks = Draft::new(part, [x], part.rows * part.parts);
    vec![peaks, Draft::new(end, [Read::Node(x), Read::Draft(0)], len)]
}

/// Drafts `port`'s argmax, or its small top-k, at `at`.
pub fn check(tree: &Tree, at: T, port: &'static Port) -> Option<Result<Vec<Draft>, String>> {
    let sites::Top {
        x,
        rows,
        width,
        k,
        first,
        whole,
    } = tree.site(at)?;
    let max_k = port.top.as_ref().map_or(1, |t| t.max_k);
    if rows == 0 || width == 0 || k == 0 || k > max_k {
        return None;
    }
    let form = tree.node(x).form.name();
    let bf16 = port.bf16 && form == BF16_FORM.name();
    if port.bf16 && !bf16 && form != F32_FORM.name() {
        return Some(Err(format!("{} unsupported form {form}", port.row.name)));
    }
    let target = crate::plan_target(tree, rows);
    let tune = port.tune(&tree.knobs, &target);
    let pick = |stage, entry: &'static Entry, parts| {
        let (threads, group_bytes) = entry.size(tune);
        Picked {
            stage,
            entry,
            port,
            tune,
            threads,
            group_bytes,
            rows,
            width,
            parts,
            k,
            first,
            whole,
            bf16,
        }
    };
    if k == 1 && rows < SPLIT_ROWS && width > SPLIT_MIN_WIDTH {
        let parts = (port.groups / rows).clamp(2, width.div_ceil(PART_MIN));
        let parts = parts.min(PART_MAX);
        let part = pick(Stage::Part, &port.part, parts);
        return Some(Ok(split(part, pick(Stage::Fin, &port.fin, parts), x, rows)));
    }
    if k == 1 {
        let row = pick(Stage::Row, &port.row, 0);
        return Some(Ok(vec![Draft::new(row, [x], rows)]));
    }
    let top = port.top.as_ref()?;
    if width <= top.max_width {
        let small = pick(Stage::Small, &top.small, 0);
        return Some(Ok(vec![Draft::new(small, [x], rows * k)]));
    }
    let parts = width.div_ceil(top.parts).clamp(2, top.parts);
    let part = pick(Stage::Part, &port.part, parts);
    let select = pick(Stage::Select, &top.select, parts);
    Some(Ok(split(part, select, x, rows * k)))
}
