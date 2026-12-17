//! Runners that count the bytes of plans, and allocate nothing.

use crate::Error;
use crate::run::{Base, Run};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::marker::PhantomData;
use std::ops::{Add, Range};
use std::sync::{Arc, Mutex};
use tessera_codegen::Precision;
use tessera_engine_settings::{Memory, Settings};
use tessera_gpukit::platform::{host_available, host_headroom as platform_headroom, host_memory};
use tessera_gpukit::{Limits, Platform};
use tessera_lower::{Plan, Slot, Tensor, Weight};
use tessera_mem::View;

/// Bytes of runner buffers, by contents.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Sizes {
    pub weights: u64,
    pub kept: u64,
    /// Scratch, in power-of-two allocations.
    pub scratch: u64,
    /// The largest weight, which a load may copy.
    pub largest: u64,
    /// Host PLE cache and resident scale tables.
    pub ple: u64,
}

impl Add for Sizes {
    type Output = Sizes;

    fn add(self, o: Sizes) -> Sizes {
        Sizes {
            weights: self.weights + o.weights,
            kept: self.kept + o.kept,
            scratch: self.scratch + o.scratch,
            largest: self.largest.max(o.largest),
            ple: self.ple + o.ple,
        }
    }
}

impl Sizes {
    fn total(self) -> u64 {
        self.weights + self.kept + self.scratch + self.largest + self.ple
    }
}

/// Live runner byte counts and their peak sum.
#[derive(Default)]
struct Tracked {
    live: Vec<Option<Sizes>>,
    peak: Sizes,
}

impl Tracked {
    fn clear(&mut self, at: usize) {
        if let Some(entry) = self.live.get_mut(at) {
            *entry = None;
        }
    }

    fn record(&mut self, at: usize, sizes: Sizes) {
        if let Some(entry) = self.live.get_mut(at) {
            let merged = match *entry {
                Some(prev) => Sizes {
                    weights: sizes.weights.max(prev.weights),
                    kept: sizes.kept.max(prev.kept),
                    scratch: sizes.scratch,
                    largest: sizes.largest.max(prev.largest),
                    ple: prev.ple.max(sizes.ple),
                },
                None => sizes,
            };
            *entry = Some(merged);
            let now = (self.live.iter().flatten().copied()).fold(Sizes::default(), Add::add);
            if now.total() >= self.peak.total() {
                self.peak = now;
            }
        }
    }
}

struct Entry {
    id: u64,
    tracked: Arc<Mutex<Tracked>>,
}

thread_local! {
    static NEXT_ID: Cell<u64> = const { Cell::new(1) };
    static ACTIVE: RefCell<Vec<Entry>> = const { RefCell::new(Vec::new()) };
}

fn push_active(tracked: Arc<Mutex<Tracked>>) -> u64 {
    let id = NEXT_ID.with(|cell| {
        let id = cell.get();
        cell.set(id.wrapping_add(1));
        id
    });
    ACTIVE.with(|cell| cell.borrow_mut().push(Entry { id, tracked }));
    id
}

fn remove_active(id: u64) {
    ACTIVE.with(|cell| {
        let mut stack = cell.borrow_mut();
        if let Some(pos) = stack.iter().rposition(|e| e.id == id) {
            stack.remove(pos);
        }
    });
}

fn top_active() -> Option<Arc<Mutex<Tracked>>> {
    ACTIVE.with(|cell| cell.borrow().last().map(|e| e.tracked.clone()))
}

/// Active sizing tracker that worker threads may inherit.
#[derive(Clone)]
pub struct Scope(Arc<Mutex<Tracked>>);

impl Scope {
    /// Runs `f` with this sizing tracker active on this thread.
    pub fn run<R>(self, f: impl FnOnce() -> R) -> R {
        struct Reset(u64);
        impl Drop for Reset {
            fn drop(&mut self) {
                remove_active(self.0);
            }
        }
        let _reset = Reset(push_active(self.0));
        f()
    }
}

/// Active sizing scope on the current thread, if any.
pub fn current_scope() -> Option<Scope> {
    top_active().map(Scope)
}

/// Captured check and sizing scopes for a spawned thread.
#[derive(Clone)]
pub struct Scopes {
    check: Option<crate::check::Scope>,
    sizer: Option<Scope>,
}

impl Scopes {
    /// Captures the current thread's check and sizing scopes.
    pub fn current() -> Self {
        Self {
            check: crate::check::current_scope(),
            sizer: current_scope(),
        }
    }

    /// Runs `f` inside the captured scopes.
    pub fn run<R>(self, f: impl FnOnce() -> R) -> R {
        let f = || match self.sizer {
            Some(scope) => scope.run(f),
            None => f(),
        };
        match self.check {
            Some(scope) => scope.run(f),
            None => f(),
        }
    }
}

/// Guard keeping byte-counting sizing mode active on this thread.
#[must_use]
pub struct SizerGuard {
    id: u64,
    tracked: Arc<Mutex<Tracked>>,
    /// Keeps the guard on its creating thread.
    _thread: PhantomData<*const ()>,
}

impl SizerGuard {
    /// Peak bytes of runners live together under this guard.
    pub fn sized(&self) -> Sizes {
        self.tracked.lock().expect("sizes").peak
    }
}

impl Drop for SizerGuard {
    fn drop(&mut self) {
        remove_active(self.id);
    }
}

/// Turns on byte-counting runners until the returned guard drops.
pub fn sizing() -> SizerGuard {
    let tracked = Arc::new(Mutex::new(Tracked::default()));
    let id = push_active(tracked.clone());
    SizerGuard {
        id,
        tracked,
        _thread: PhantomData,
    }
}

/// Whether `open` gives runners that only count bytes.
pub fn counting() -> bool {
    top_active().is_some() || crate::check::active()
}

/// Live host PLE allocation tracked until dropped.
pub struct PleGuard(Arc<Mutex<Tracked>>, usize);

impl Drop for PleGuard {
    fn drop(&mut self) {
        if let Ok(mut t) = self.0.lock() {
            t.clear(self.1);
        }
    }
}

/// Tracks host PLE bytes until the guard drops.
pub fn track_ple(bytes: u64) -> Option<PleGuard> {
    let tracked = (bytes > 0).then(top_active).flatten()?;
    let (mut t, mut s) = (tracked.lock().expect("sizes"), Sizes::default());
    let at = t.live.len();
    t.live.push(None);
    s.ple = bytes;
    t.record(at, s);
    drop(t);
    Some(PleGuard(tracked, at))
}

/// Post-reuse buffer sum of `base` after staging `plan`.
pub(crate) fn reused_plan_bytes(base: &Plan, plan: &Plan) -> u64 {
    type Key = (u32, Option<u8>, usize);
    let mut by_plan: Vec<std::collections::HashSet<Key>> =
        vec![std::collections::HashSet::new(); plan.buffers.len()];
    for p in &plan.weights {
        by_plan[p.slot.buffer as usize].insert((p.weight, p.part, p.bytes()));
    }
    let mut by_base: Vec<Vec<Key>> = vec![Vec::new(); base.buffers.len()];
    for l in &base.weights {
        by_base[l.slot.buffer as usize].push((l.weight, l.part, l.bytes()));
    }
    let mut sizes = base.buffers.clone();
    for (b, entries) in by_base.iter().enumerate() {
        if entries.is_empty() {
            continue;
        }
        let zone = base.zone(b as u32);
        if let Some((pb, _)) = by_plan.iter().enumerate().find(|&(pb, set)| {
            !set.is_empty()
                && plan.zone(pb as u32) == zone
                && entries.iter().all(|k| set.contains(k))
        }) {
            sizes[b] = sizes[b].max(plan.buffers[pb]);
        }
    }
    sizes.into_iter().map(|b| b as u64).sum()
}

/// Net extra weight bytes `plan` adds over `base`.
pub fn stage_plan_delta(base: &Plan, plan: &Plan) -> u64 {
    let held = crate::held::Held::default();
    let base = held.split_var_weights(base, true);
    let plan = held.split_var_weights(plan, true);
    let (base, plan) = (base.as_ref(), plan.as_ref());
    type Key = (u32, Option<u8>, usize);
    let collect = |p: &Plan| -> Vec<(u32, usize, std::collections::HashSet<Key>)> {
        let mut by_buf: Vec<std::collections::HashSet<Key>> =
            vec![std::collections::HashSet::new(); p.buffers.len()];
        for l in &p.weights {
            by_buf[l.slot.buffer as usize].insert((l.weight, l.part, l.bytes()));
        }
        by_buf
            .into_iter()
            .enumerate()
            .filter(|(_, e)| !e.is_empty())
            .map(|(b, e)| (p.zone(b as u32), p.buffers[b], e))
            .collect()
    };
    let old = collect(base);
    let new = collect(plan);
    let mut added = 0u64;
    let mut freed = 0u64;
    let mut replaced = vec![false; old.len()];
    for (zone, bytes, entries) in &new {
        let covered = old
            .iter()
            .any(|(oz, _, oe)| oz == zone && entries.iter().all(|k| oe.contains(k)));
        if covered {
            continue;
        }
        added = added.saturating_add(*bytes as u64);
        for (i, (oz, obytes, oe)) in old.iter().enumerate() {
            if !replaced[i]
                && oz == zone
                && *obytes <= *bytes
                && oe.iter().all(|k| entries.contains(k))
            {
                replaced[i] = true;
                freed = freed.saturating_add(*obytes as u64);
            }
        }
    }
    added.saturating_sub(freed)
}

/// Largest temporary weight-load copy across `base` and `staged`.
pub fn largest_full_weight(
    graph: &tessera_graph::Graph,
    base: &Plan,
    staged: &Plan,
    ranks: usize,
) -> u64 {
    // Covers full source + F32 decode/transpose + packed destination.
    let peak = |n: u64, dst: u64| {
        n.saturating_mul(8)
            .saturating_add(dst)
            .max(n.saturating_mul(4).saturating_add(dst.saturating_mul(2)))
    };
    let full_w = |l: &tessera_lower::Loaded| -> u64 {
        let slot = l.bytes() as u64;
        if l.part.is_some() {
            return slot.saturating_mul(ranks as u64);
        }
        if l.slot.form.block() > 1 || l.slot.form.narrow() {
            // Packed and narrow weights stream without F32 decode.
            return slot;
        }
        let Some(w) = graph.weights.get(l.weight as usize) else {
            return peak(l.slot.len as u64, slot);
        };
        let elems = w.ty.shape.0.iter().try_fold(1u64, |acc, d| {
            d.value(&graph.dims, &|_| None)
                .and_then(|n| acc.checked_mul(n))
        });
        let n = elems.unwrap_or(l.slot.len as u64);
        let full = elems.map_or(slot, |e| (l.slot.form.bytes(e as usize) as u64).max(slot));
        peak(n, full)
    };
    base.weights
        .iter()
        .chain(&staged.weights)
        .map(full_w)
        .max()
        .unwrap_or(0)
}

/// Host memory: total, then available without swapping.
pub fn host() -> [u64; 2] {
    [host_memory(), host_available()]
}

/// Available host memory under any cgroup v2 ancestor limit.
pub fn host_headroom() -> u64 {
    #[cfg(not(target_os = "linux"))]
    {
        platform_headroom()
    }
    #[cfg(target_os = "linux")]
    {
        let mut best = platform_headroom();
        if let Ok(own) = std::fs::read_to_string("/proc/self/cgroup")
            && let Some(group) = own.lines().find_map(|l| l.strip_prefix("0::"))
        {
            let root = std::path::Path::new("/sys/fs/cgroup");
            let mut dir = root.join(group.trim_start_matches('/'));
            loop {
                let read = |name: &str| std::fs::read_to_string(dir.join(name)).ok();
                let num = |name: &str| read(name)?.trim().parse::<u64>().ok();
                if let (Some(max), Some(used)) = (num("memory.max"), num("memory.current")) {
                    let cache = read("memory.stat")
                        .and_then(|s| {
                            s.lines()
                                .find_map(|l| l.strip_prefix("inactive_file "))
                                .and_then(|v| v.trim().parse::<u64>().ok())
                        })
                        .unwrap_or(0);
                    let left = max.saturating_sub(used.saturating_sub(cache));
                    best = if best == 0 && host_available() == 0 {
                        left
                    } else {
                        best.min(left)
                    };
                }
                if dir == root || !dir.pop() {
                    break;
                }
            }
        }
        best
    }
}

/// Stable identifier for this physical host's memory domain.
pub fn host_id() -> u64 {
    let fnv = |bytes: &[u8]| {
        bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| {
            (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
        })
    };
    if let Ok(boot) = std::fs::read("/proc/sys/kernel/random/boot_id") {
        fnv(&boot)
    } else {
        #[cfg(unix)]
        {
            unsafe extern "C" {
                fn gethostname(name: *mut u8, len: usize) -> i32;
            }
            let mut buf = [0u8; 256];
            // SAFETY: `buf` is valid for `buf.len()` writable bytes.
            if unsafe { gethostname(buf.as_mut_ptr(), buf.len()) } == 0 {
                let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
                fnv(&buf[..end])
            } else {
                0
            }
        }
        #[cfg(not(unix))]
        {
            0
        }
    }
}

/// Projected unified-RAM peak if staging `net_extra` fits, else `None`.
pub fn stage_fits(
    runner: &dyn Run,
    (net_extra, largest): (u64, u64),
    full: [u64; 5],
    (knob_reserve, held_reserve): (u64, u64),
) -> Option<u64> {
    let pending = runner.held().pending_var_bytes();
    if net_extra == 0 && pending == 0 {
        return Some(0);
    }
    let Some(budget) = runner.base().budget() else {
        return Some(0);
    };
    let platform = runner.platform();
    let beside = runner.base().beside.saturating_add(runner.base().stage);
    let [bw, bk, bt, bn, bc, bp] = plan_parts(runner.plan());
    let rounded_base = [bw, pending, bk, bt, bn, bc, bp, beside]
        .into_iter()
        .fold(0u64, u64::saturating_add);
    let base_bytes = runner
        .held()
        .total()
        .saturating_add(pending)
        .saturating_add(beside)
        .max(rounded_base)
        .max(runner.base().planned().saturating_add(pending));
    // Non-zoned scratch drops before growing, avoiding overlap spikes.
    let grow = |full: u64, base: u64| {
        if full > base {
            full.saturating_mul(2).saturating_sub(base)
        } else {
            0
        }
    };
    let sgrow: fn(u64, u64) -> u64 = if runner.plan().zoned() {
        grow
    } else {
        u64::saturating_sub
    };
    let [fk, ft, fn_, fc, fp] = full;
    let (gk, gt, gn) = (grow(fk, bk), grow(ft, bt), grow(fn_, bn));
    let (gc, gp) = (sgrow(fc, bc), sgrow(fp, bp));
    let need_extra = [net_extra, gk, gt, gn, gc, gp]
        .into_iter()
        .fold(0u64, u64::saturating_add);
    let reserve = runner.base().reserve.max(knob_reserve);
    let mem = platform.memory;
    if platform.integrated || platform.backend == "host" {
        // Unified RAM also holds OS, load copies, and drafters.
        let spare = mem / 10;
        let base_cap = if mem > 0 {
            budget.min(mem.saturating_sub(spare))
        } else {
            budget
        };
        let mut cap = base_cap.saturating_sub(reserve);
        let live_check = !runner.device().contains("sizing") && host_memory() > 0;
        let unheld_reserve = reserve.saturating_sub(held_reserve);
        if live_check {
            let avail = host_headroom();
            let held = runner.held().total();
            let live_spare = spare.min(avail.saturating_add(held) / 10);
            let live = avail
                .saturating_add(held)
                .saturating_sub(live_spare)
                .saturating_sub(unheld_reserve);
            cap = cap.min(live);
        }
        let load_pk = base_bytes.saturating_add(net_extra).saturating_add(largest);
        let run_pk = base_bytes.saturating_add(need_extra);
        let projected = if runner.held().weights_loaded() {
            run_pk
        } else {
            load_pk.max(run_pk)
        };
        return (projected <= cap).then_some(if live_check {
            projected.saturating_add(unheld_reserve)
        } else {
            0
        });
    }
    (base_bytes.saturating_add(need_extra) <= budget.saturating_sub(reserve)).then_some(0)
}

/// Encodes one rank's owned-attention vote and unified-RAM need.
pub fn encode_owned_vote(used: bool, min: usize, host: u64, need: u64) -> [u8; 21] {
    let mut msg = [0u8; 21];
    msg[0] = u8::from(used);
    msg[1..5].copy_from_slice(&u32::try_from(min).unwrap_or(u32::MAX).to_le_bytes());
    msg[5..13].copy_from_slice(&host.to_le_bytes());
    msg[13..21].copy_from_slice(&need.to_le_bytes());
    msg
}

/// Reduces owned-attention votes into `(all_attn, agreed_min, any_shared, fit)`.
pub fn merge_owned_votes(votes: &[Vec<u8>], host: u64) -> (bool, usize, bool, bool) {
    let all_attn = votes.iter().all(|v| v.first().copied() == Some(1));
    let (mut agreed, mut zero_min) = (0usize, false);
    let (mut shared, mut peers, mut sum) = (false, 0usize, 0u64);
    let mut seen = std::collections::HashSet::new();
    let u64_at = |v: &[u8], r: std::ops::Range<usize>| {
        v.get(r)
            .and_then(|s| s.try_into().ok())
            .map_or(0, u64::from_le_bytes)
    };
    for v in votes {
        let m = v
            .get(1..5)
            .and_then(|s| s.try_into().ok())
            .map_or(0, u32::from_le_bytes) as usize;
        zero_min |= m == 0;
        agreed = agreed.max(m);
        let (h, n) = (u64_at(v, 5..13), u64_at(v, 13..21));
        if n > 0 && !seen.insert(h) {
            shared = true;
        }
        if h == host && n > 0 {
            peers += 1;
            sum = sum.saturating_add(n);
        }
    }
    if zero_min {
        agreed = 0;
    }
    let total = host_memory();
    let fit = if peers > 1 && total > 0 {
        let avail = host_headroom();
        sum <= avail.saturating_sub((total / 10).min(avail / 10))
    } else {
        true
    };
    (all_attn, agreed, shared, fit)
}

/// The platform a runner for `settings` would report.
pub fn platform(settings: &Settings) -> Platform {
    let host = || Platform::host(Limits::host(settings.host_lanes));
    crate::asked(settings).unwrap_or_else(host)
}

/// Free bytes on the GPU `settings` picks, if known.
pub fn free(settings: &Settings) -> Option<u64> {
    crate::free(settings)
}

/// Free display-carveout bytes `atticd` can lend now.
pub fn attic(settings: &Settings) -> u64 {
    if settings.gpu() != Some(tessera_engine_settings::Backend::Cuda) {
        return 0;
    }
    tessera_gpukit::attic::available(settings)
}

/// Callback invoked when a dry-run runner stages alternate-plan weights.
type StageHook = Box<dyn FnMut(&Plan, &Plan) + Send>;

/// Dry-run runner that adopts plans through `on_plan` without executing.
struct Passive<F> {
    base: Base,
    platform: Platform,
    label: &'static str,
    staged: bool,
    on_plan: F,
    on_stage: Option<StageHook>,
}

impl<F: FnMut(&Plan) + Send> Passive<F> {
    fn adopt(&mut self, plan: &Plan) {
        if self.staged {
            let stage = crate::run::stage_bytes(plan) as u64;
            self.base.stage = self.base.stage.max(stage);
        }
        self.base.adopt(plan);
        (self.on_plan)(plan);
    }
}

/// Opens a dry-run runner that never allocates or executes.
pub(crate) fn passive<F>(
    plan: &Plan,
    platform: Platform,
    label: &'static str,
    on_plan: F,
) -> Box<dyn Run>
where
    F: FnMut(&Plan) + Send + 'static,
{
    let mut runner = Passive {
        base: Base::default(),
        platform,
        label,
        staged: false,
        on_plan,
        on_stage: None,
    };
    runner.adopt(plan);
    Box::new(runner)
}

/// Byte counter dropped when its sizing runner closes.
struct Counter {
    tracked: Arc<Mutex<Tracked>>,
    at: usize,
    scratch: HashMap<u32, Vec<u64>>,
    /// Held weight bytes across base and staged alternate plans.
    held_weights: u64,
    /// Largest single weight slot across base and staged plans.
    held_largest: u64,
    /// GPU runners hold a state stage.
    staged: bool,
}

impl Counter {
    fn stage(&mut self, base: &Plan, plan: &Plan) {
        let largest = plan
            .weights
            .iter()
            .map(|l| l.bytes() as u64)
            .max()
            .unwrap_or(0);
        self.held_largest = self.held_largest.max(largest);
        let delta = stage_plan_delta(base, plan);
        if delta > 0 {
            self.held_weights = self.held_weights.saturating_add(delta);
        }
        self.count(base);
    }

    fn count(&mut self, plan: &Plan) {
        let plan = crate::held::Held::default().split_var_weights(plan, true);
        let plan = plan.as_ref();
        let mut owned = vec![0u8; plan.buffers.len()];
        for l in &plan.weights {
            owned[l.slot.buffer as usize] = 1;
        }
        for (_, s) in &plan.kept {
            owned[s.buffer as usize] = 2;
        }
        if let Some(s) = plan.table {
            owned[s.buffer as usize] = 2;
        }
        if let Some(s) = plan.counters {
            owned[s.buffer as usize] = 2;
        }
        let mut sizes = Sizes::default();
        let mut seen: HashMap<u32, usize> = HashMap::new();
        for (b, (&bytes, kind)) in plan.buffers.iter().zip(owned).enumerate() {
            let bytes = bytes as u64;
            match kind {
                1 => sizes.weights += bytes,
                2 => sizes.kept += bytes,
                _ => {
                    let zone = plan.zone(b as u32);
                    let slot = seen.entry(zone).or_insert(0);
                    let held = self.scratch.entry(zone).or_default();
                    if held.len() <= *slot {
                        held.push(0);
                    }
                    let want = bytes.max(4).next_power_of_two();
                    held[*slot] = held[*slot].max(want);
                    *slot += 1;
                }
            }
        }
        self.held_weights = self.held_weights.max(sizes.weights);
        sizes.weights = self.held_weights;
        sizes.scratch = self.scratch.values().flatten().sum();
        if self.staged {
            sizes.kept += crate::run::stage_bytes(plan) as u64;
        }
        let largest = plan
            .weights
            .iter()
            .map(|l| {
                if l.part.is_none() && crate::held::is_var_weight(l.slot.form.name()) {
                    crate::held::est_var_bytes(l.slot) as u64
                } else {
                    l.bytes() as u64
                }
            })
            .max()
            .unwrap_or(0);
        self.held_largest = self.held_largest.max(largest);
        sizes.largest = self.held_largest;
        self.tracked.lock().expect("sizes").record(self.at, sizes);
    }
}

impl Drop for Counter {
    fn drop(&mut self) {
        if let Ok(mut tracked) = self.tracked.lock() {
            tracked.clear(self.at);
        }
    }
}

/// Weight, kept, table, counters, control, and compute scratch bytes.
pub fn plan_parts(plan: &Plan) -> [u64; 6] {
    let mut kind = vec![5u8; plan.buffers.len()];
    for l in &plan.weights {
        kind[l.slot.buffer as usize] = 0;
    }
    for &(_, s) in &plan.kept {
        kind[s.buffer as usize] = 1;
    }
    for s in plan.table.iter().chain(&plan.index_table) {
        kind[s.buffer as usize] = 2;
    }
    if let Some(s) = plan.counters {
        kind[s.buffer as usize] = 3;
    }
    for s in &plan.inputs {
        if kind[s.buffer as usize] == 5 {
            kind[s.buffer as usize] = 4;
        }
    }
    let mut out = [0u64; 6];
    for (&bytes, k) in plan.buffers.iter().zip(kind) {
        let b = bytes as u64;
        let sz = match k {
            3 if b > 0 => b.next_power_of_two(),
            4 | 5 => crate::held::scratch_size(bytes) as u64,
            _ => b,
        };
        out[k as usize] = out[k as usize].saturating_add(sz);
    }
    out
}

/// Peak bytes a drafter needs across solo and batched launches.
pub fn probe_draft_peak(
    runner: &dyn Run,
    graph: &tessera_graph::Graph,
    wants: tessera_lower::Wants,
    device: &tessera_lower::Device,
    (slots, context, block, max_prefill): (usize, usize, usize, Option<usize>),
) -> u64 {
    use tessera_graph::DimName::{Context, Picks, Rows, Segments, Seqs};
    let pending = runner.held().pending_var_bytes();
    let beside = runner.base().beside + runner.base().stage;
    let peak = runner.base().planned().saturating_add(pending).max(
        runner
            .held()
            .total()
            .saturating_add(pending)
            .saturating_add(beside),
    );
    let base = plan_parts(runner.plan());
    let mut max = base;
    max[0] = max[0].saturating_add(pending);
    let chip = &device.platform.arch;
    let knob_rows = (0..=slots)
        .map(|rows| {
            let target = tessera_lower::module::Target {
                rows: rows as u64,
                chip,
            };
            device
                .knobs
                .at("batch", "rows", &target)
                .unwrap_or(tessera_engine_settings::FAST_MAX_ROWS)
        })
        .max()
        .unwrap_or(tessera_engine_settings::FAST_MAX_ROWS);
    let prefill = max_prefill
        .map_or(knob_rows, |floor| floor.max(knob_rows))
        .min(context)
        .max(1);
    let max_rows = context.max(slots.saturating_mul(block.saturating_add(1)));
    let dim_cap = |name, fallback: usize| {
        graph
            .dims
            .iter()
            .find(|d| d.name == name)
            .map_or(fallback, |d| {
                (d.size.max().min(fallback as u64) as usize).max(1)
            })
    };
    let row_cap = dim_cap(Rows, max_rows);
    let seg_cap = dim_cap(Segments, slots.max(1));
    let pick_cap = dim_cap(Picks, slots.max(1).next_power_of_two());
    let has_dim = |name| graph.dims.iter().any(|d| d.name == name);
    let bucket = |n: usize| {
        if n <= block {
            block
        } else {
            n.next_power_of_two().min(row_cap)
        }
        .min(row_cap)
        .max(1)
    };
    let solo = bucket(prefill.clamp(block.min(row_cap), row_cap));
    let batch = bucket(slots.saturating_mul(block.saturating_add(1)).min(row_cap));
    let dev = device.clone().with_kept_alloc(None);
    let combined = solo.max(batch);
    let jobs = slots.max(1);
    let mut rows_list = vec![block.min(row_cap).max(1), solo, batch, combined];
    let mut r = 1usize;
    while r <= combined {
        let b = if r <= 9 {
            r
        } else if r <= 16 {
            r.div_ceil(4) * 4
        } else if r <= 64 {
            r.div_ceil(8) * 8
        } else if r <= 256 {
            r.div_ceil(32) * 32
        } else if r <= 2048 {
            r.div_ceil(256) * 256
        } else {
            r.next_power_of_two()
        }
        .min(row_cap);
        rows_list.push(b);
        if b == row_cap {
            break;
        }
        r = b.saturating_add(1);
    }
    rows_list.sort_unstable();
    rows_list.dedup();
    let mut probe = |rows: usize, j: usize| {
        let picks = j.next_power_of_two().min(rows).min(pick_cap).max(1);
        let segs = j.min(rows).min(seg_cap).max(1);
        let mut sizes = vec![
            (Seqs, slots as u64),
            (Rows, rows as u64),
            (Context, context as u64),
            (Segments, segs as u64),
        ];
        if has_dim(Picks) {
            sizes.push((Picks, picks as u64));
        }
        let mut cache = tessera_lower::Cache::default();
        if let Ok((plan, _)) = cache.wanting(graph, 0, wants, &sizes, &[Context, Segments], &dev) {
            let p = plan_parts(plan);
            max = std::array::from_fn(|i| max[i].max(p[i]));
        }
    };
    for rows in rows_list {
        probe(rows, jobs);
        if jobs > 1 && rows == solo {
            probe(rows, 1);
        }
    }
    // Non-zoned scratch drops before growing, avoiding overlap spikes.
    let zoned = runner.plan().zoned();
    let peak_of = |i: usize, max: u64, base: u64| {
        if max > base && (zoned || i < 4) {
            max.saturating_mul(2)
        } else {
            max
        }
    };
    let high = (1..6)
        .fold(max[0], |a, i| a.saturating_add(peak_of(i, max[i], base[i])))
        .saturating_add(beside);
    peak.max(high)
}

/// Opens a sizing-only runner for `plan`.
pub(crate) struct Sizer;

impl Sizer {
    /// A sizer for `plan`, if sizing is on.
    pub(crate) fn open(plan: &Plan, settings: &Settings) -> Option<Box<dyn Run>> {
        let tracked = top_active()?;
        let (at, other_live) = {
            let mut guard = tracked.lock().expect("sizes");
            let other: u64 = guard
                .live
                .iter()
                .flatten()
                .map(|s| s.weights + s.kept + s.scratch)
                .sum();
            guard.live.push(None);
            (guard.live.len() - 1, other)
        };
        let plat = platform(settings);
        let mut base = Base::new(settings.memory, &plat);
        if settings.memory == Memory::Device {
            base.extend_budget(attic(settings));
            base.reserve = other_live;
        }
        let counter = Arc::new(Mutex::new(Counter {
            tracked,
            at,
            scratch: HashMap::new(),
            held_weights: 0,
            held_largest: 0,
            staged: settings.gpu().is_some(),
        }));
        let on_stage = {
            let counter = counter.clone();
            Box::new(move |base: &Plan, staged: &Plan| {
                counter.lock().expect("counter").stage(base, staged);
            }) as Box<dyn FnMut(&Plan, &Plan) + Send>
        };
        let mut runner = Passive {
            base,
            platform: plat,
            label: "sizing only",
            staged: settings.gpu().is_some(),
            on_plan: move |p: &Plan| {
                counter.lock().expect("counter").count(p);
            },
            on_stage: Some(on_stage),
        };
        runner.adopt(plan);
        Some(Box::new(runner))
    }
}

/// Trait methods that ignore their arguments and give `$v`.
macro_rules! stubs {
    ($($f:ident($($p:tt)+) -> $r:ty = $v:expr;)*) => {$(
        fn $f($($p)+) -> $r {
            $v
        }
    )*};
}

impl<F: FnMut(&Plan) + Send> Run for Passive<F> {
    fn base(&self) -> &Base {
        &self.base
    }

    fn base_mut(&mut self) -> &mut Base {
        &mut self.base
    }

    fn replan(&mut self, plan: &Plan) -> Result<(), Error> {
        self.adopt(plan);
        Ok(())
    }

    fn stage_weights(&mut self, plan: &Plan) -> Result<(), Error> {
        if let Some(on_stage) = &mut self.on_stage {
            on_stage(&self.base.plan, plan);
        }
        self.base.record_extra_weights(plan);
        Ok(())
    }

    stubs! {
        submit(&mut self, _: Range<usize>) -> Result<(), Error> = Err(Error::Sizing);
        repeat(&mut self, _: usize, _: usize) -> Result<f64, Error> = Err(Error::Sizing);
        precision(&self) -> Precision = Precision::EXACT;
        upload_weight(&mut self, _: u32, _: Slot, _: &[u8]) -> Result<(), Error> = Ok(());
        upload_held_weight(&mut self, _: u32, _: Option<u8>, _: Slot, _: usize, _: &[u8])
            -> Result<(), Error> = Ok(());
        load_weight(&mut self, _: u32, _: &Weight) -> Result<(), Error> = Ok(());
        load_packed(&mut self, _: u32, _: &[u8]) -> Result<(), Error> = Ok(());
        write(&mut self, _: Slot, _: View) -> Result<(), Error> = Err(Error::Sizing);
        read(&self, _: Slot) -> Result<Tensor, Error> = Err(Error::Sizing);
        ids(&self, _: Slot) -> Result<Vec<u32>, Error> = Err(Error::Sizing);
        load(&mut self, _: u32, _: View) -> Result<(), Error> = Ok(());
    }

    fn device(&self) -> String {
        format!(
            "{} {}, {}",
            self.platform.backend, self.platform.name, self.label
        )
    }

    fn platform(&self) -> Platform {
        self.platform.clone()
    }
}
