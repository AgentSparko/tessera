//! Hot-cold VRAM cache for stacked trellis expert weights.

use crate::lanes::{Lending, Source, Staging};
use std::collections::HashMap;
use tessera_gpukit::device::{COPY_LANE, Device, DeviceBuffer};
use tessera_lower::kernels::{Ring, place};
use tessera_lower::{Plan, Slot};
use tessera_mem::Backing;
use tessera_run::Error;
use tessera_run::held::Held;
use tessera_run::run::Base;
use tessera_steps::paging::{
    Decayed, Dense, Forecast, HEAD, Layout, Moves, Paged, Promote, Spec, TABLE, Unknown, shares,
};

mod host;

pub(crate) use host::KvMem;

/// Panics when `len` bytes at `off` escape an `alloc`-byte allocation.
pub(crate) fn bound(what: &str, off: usize, len: usize, alloc: usize) {
    assert!(
        off.checked_add(len).is_some_and(|end| end <= alloc),
        "{what} past allocation"
    );
}

/// Sum of `plan`'s buffer sizes.
fn planned(plan: &Plan) -> u64 {
    plan.buffers.iter().map(|&b| b as u64).sum()
}

/// Each spec's expert count and stride.
fn spec_sizes(layout: &Layout) -> Vec<(usize, usize)> {
    layout.specs.iter().map(|s| (s.experts, s.stride)).collect()
}

/// Shares slots and ring bytes across paged weights.
fn size_pool(
    layout: &Layout,
    avail: usize,
    ring_avail: usize,
    forecast: &dyn Forecast,
) -> (Vec<usize>, usize, Ring) {
    let widest = layout.specs.iter().map(|s| s.stride).max().unwrap_or(0);
    let sizes = spec_sizes(layout);
    let (mut ring, mut ring_bytes) = (Ring::default(), 0usize);
    let (mut counts, mut used) = shares(&sizes, avail);
    while forecast.parts() > 0 {
        let cold = |(s, h): (&Spec, &usize)| s.experts - h;
        let slots = layout
            .specs
            .iter()
            .zip(&counts)
            .map(cold)
            .max()
            .unwrap_or(0);
        let need = forecast.parts() * slots * widest;
        if need <= ring_bytes || need > ring_avail {
            break;
        }
        ring = Ring {
            parts: forecast.parts(),
            slots,
        };
        ring_bytes = need;
        (counts, used) = shares(&sizes, avail - ring_bytes);
    }
    (counts, used, ring)
}

/// Shared pager opening decision and pool sizing.
struct PagerFit {
    counts: Vec<usize>,
    pool_used: usize,
    ring: Ring,
    hits_bytes: usize,
    widest: usize,
}

/// Decides whether `plan` opens a pager at `limit`.
fn open_fit(
    layout: &Layout,
    held: &Held,
    plan: &Plan,
    limit: u64,
    forecast: &dyn Forecast,
) -> Option<PagerFit> {
    if layout.by_weight.keys().any(|&w| held.has_weight(w)) {
        return None;
    }
    let rewritten = layout.rewrite(plan);
    let non_paged_worst = planned(&rewritten);
    let non_paged_est = planned(&held.split_var_weights(&rewritten, true));
    let non_paged_min = planned(&held.split_var_weights(&rewritten, false));
    let reserve = RESERVE.min(limit / 8);
    let non_paged = [non_paged_worst, non_paged_est, non_paged_min]
        .into_iter()
        .find(|&n| n.saturating_add(reserve) < limit)?;
    let avail = (limit - non_paged - reserve) as usize;
    let ring_avail = limit.saturating_sub(non_paged_worst + reserve) as usize;
    let total_experts: usize = layout.specs.iter().map(|s| s.experts).sum();
    let hits_bytes = (total_experts * 4).max(16);
    let widest = layout.specs.iter().map(|s| s.stride).max().unwrap_or(0);
    let (counts, pool_used, ring) = size_pool(layout, avail, ring_avail, forecast);
    Some(PagerFit {
        counts,
        pool_used,
        ring,
        hits_bytes,
        widest,
    })
}

const PAGED_FLAG: u32 = 0x8000_0000;
const RESERVE: u64 = 512 << 20;

/// Per-weight backing store and VRAM hot slots.
struct Entry<D: Device> {
    spec: Spec,
    host_buf: DeviceBuffer<D>,
    vram_offset: usize,
    resident: usize,
    hits_offset: usize,
    hits_ptr: u64,
    desc_ptr: u64,
    slot_of: Vec<Option<usize>>,
}

impl<D: Device> Entry<D> {
    /// Device address of expert `m`'s pinned host copy.
    fn host_at(&self, m: usize) -> u64 {
        self.host_buf.device_ptr() + (m * self.spec.stride) as u64
    }

    /// Device address of VRAM `slot` in a pool at `pool_base`.
    fn pool_at(&self, pool_base: u64, slot: usize) -> u64 {
        pool_base + (self.vram_offset + slot * self.spec.stride) as u64
    }
}

/// Hot VRAM expert cache backed by pinned host memory.
pub(crate) struct Pager<D: Device> {
    layout: Layout,
    vram_pool: Option<DeviceBuffer<D>>,
    vram_bytes: u64,
    hits_buf: DeviceBuffer<D>,
    raw_hits: Vec<u8>,
    entries: Vec<Entry<D>>,
    hits: Vec<u32>,
    policy: Box<dyn Promote>,
    /// Swaps whose bytes copy during the next step.
    moves: Moves,
    staging: Staging<D>,
    /// Per plan id: the size of its expert launches.
    sizes: HashMap<u64, u64>,
    /// Whether cross-rank sums share the bus with copies.
    shared_bus: bool,
    lending: Lending,
    stale_desc: bool,
}

impl<D: Device> Pager<D> {
    /// Opens a pager when `plan` passes `budget`. Fails unless `streams`.
    pub(crate) fn open(
        ctx: &D,
        plan: &Plan,
        held: &tessera_run::held::Held,
        budget: u64,
        streams: bool,
        forecast: Box<dyn Forecast>,
    ) -> Result<Option<Self>, Error> {
        let planned_min = planned(&held.split_var_weights(plan, false));
        let planned_worst = planned(plan);
        if (if streams { planned_worst } else { planned_min }) <= budget {
            return Ok(None);
        }
        let Some(layout) = Layout::build(plan) else {
            return Ok(None);
        };
        let Some(fit) = open_fit(&layout, held, plan, budget, forecast.as_ref()) else {
            return Ok(None);
        };
        if !streams {
            return Err(Error::Streaming {
                planned: planned_min,
                budget,
            });
        }
        let PagerFit {
            counts,
            pool_used,
            ring,
            hits_bytes,
            widest,
        } = fit;
        let total_paged: usize = layout.specs.iter().map(|s| s.experts * s.stride).sum();
        let hits_buf = DeviceBuffer::alloc(ctx, hits_bytes)?;
        hits_buf.zero()?;
        let hits_base = hits_buf.device_ptr();

        // Ring and slot counts depend on each other.
        let staging = Staging::open(ctx, forecast, ring, widest)?;
        let vram_pool = if pool_used > 0 {
            Some(DeviceBuffer::alloc(ctx, pool_used)?)
        } else {
            None
        };
        let mut entries = Vec::with_capacity(layout.specs.len());
        let mut vram_cur = 0usize;
        let mut hits_cur = 0usize;
        for (s, resident) in layout.specs.iter().zip(counts) {
            let host_buf = DeviceBuffer::pinned(ctx, s.experts * s.stride)?;
            let mut slot_of = vec![None; s.experts];
            for (m, slot) in slot_of.iter_mut().enumerate().take(resident) {
                *slot = Some(m);
            }
            entries.push(Entry {
                spec: s.clone(),
                host_buf,
                vram_offset: vram_cur,
                resident,
                hits_offset: hits_cur,
                hits_ptr: hits_base + (hits_cur * 4) as u64,
                desc_ptr: 0,
                slot_of,
            });
            vram_cur += resident * s.stride;
            hits_cur += s.experts;
        }
        let pct = (pool_used as f64 / total_paged.max(1) as f64) * 100.0;
        let numa = ctx
            .numa_node()
            .map_or(String::new(), |n| format!(" (NUMA node {n})"));
        eprintln!(
            "tessera: paging {} expert weights: {:.1} GiB VRAM cache ({pct:.0}% resident) + {:.1} GiB pinned host{numa}",
            entries.len(),
            pool_used as f64 / (1u64 << 30) as f64,
            total_paged as f64 / (1u64 << 30) as f64,
        );
        Ok(Some(Self {
            layout,
            vram_pool,
            vram_bytes: (pool_used + hits_bytes + staging.bytes()) as u64,
            hits_buf,
            raw_hits: vec![0u8; hits_bytes],
            entries,
            hits: Vec::new(),
            policy: Box::new(Decayed::default()),
            moves: Moves::default(),
            staging,
            sizes: HashMap::new(),
            shared_bus: false,
            lending: Lending::default(),
            stale_desc: false,
        }))
    }

    pub(crate) fn vram_bytes(&self) -> u64 {
        self.vram_bytes
    }

    /// Non-shrinkable pager VRAM (hits table and staging ring).
    pub(crate) fn fixed_vram_bytes(&self) -> u64 {
        self.vram_bytes - self.vram_pool.as_ref().map_or(0, |p| p.size() as u64)
    }

    /// Cached launch size of `plan`, if any.
    #[cfg(test)]
    pub(crate) fn cached_size(&self, plan: u64) -> Option<u64> {
        self.sizes.get(&plan).copied()
    }

    /// Rewrites `plan` to descriptors without changing staging state.
    pub(crate) fn rewrite_layout(&self, plan: &Plan) -> Plan {
        self.layout.rewrite(plan)
    }

    /// Drops retained metadata when a plan is evicted.
    pub(crate) fn forget(&mut self, plan_id: u64) {
        self.sizes.remove(&plan_id);
    }

    /// Moves paged weights to descriptors and adds copy steps.
    pub(crate) fn rewrite(&mut self, plan: &Plan) -> Plan {
        let mut out = self.layout.rewrite(plan);
        let mut weights = vec![None; self.entries.len()];
        for l in out.weights.iter().filter(|l| l.part.is_none()) {
            if let Some(&idx) = self.layout.by_weight.get(&l.weight) {
                weights[idx] = Some((l.slot, self.entries[idx].spec.stride));
            }
        }
        // Plans that differ only in context read experts alike.
        let mut size = 0u64;
        for step in &out.steps[out.forward()] {
            let paged = |r: &Slot| {
                weights
                    .iter()
                    .flatten()
                    .any(|(w, _)| w.buffer == r.buffer && w.offset == r.offset)
            };
            if step.reads.iter().any(paged) {
                size += step.write.len as u64;
            }
        }
        self.sizes.insert(plan.id, size);
        let (entries, staging) = (&self.entries, &mut self.staging);
        // Every plan gets the steps. Each launch decides to copy.
        let pick = |idx: usize| {
            let cold = |(m, slot): (usize, &Option<usize>)| slot.is_none().then_some(m);
            entries[idx]
                .slot_of
                .iter()
                .enumerate()
                .filter_map(cold)
                .collect()
        };
        let turns = staging.forecast.turns() && self.shared_bus;
        place(
            &mut out,
            &weights,
            staging.ring,
            &mut staging.batches,
            turns,
            pick,
        );
        out
    }

    /// Frees lent slots in the scratch a plan will write.
    pub(crate) fn unlend(
        &mut self,
        ctx: &D,
        tail: Option<(u64, usize, usize)>,
    ) -> Result<(), Error> {
        if self.stale_desc {
            self.repair_host_descs(ctx)?;
        }
        let mut lending = std::mem::take(&mut self.lending);
        let fitted = lending.fit(ctx, tail, |idx| self.source(idx));
        self.lending = lending;
        if fitted.is_err() {
            self.stale_desc = true;
        }
        fitted
    }

    /// Whether copies wait for cross-rank steps.
    pub(crate) fn turns(&self) -> bool {
        self.staging.forecast.turns() && self.shared_bus
    }

    /// Whether `plan`'s launches copy cold experts ahead.
    pub(crate) fn stages(&self, plan: u64) -> bool {
        self.staging.forecast.stages(self.kind(plan))
    }

    /// The forecast's key for `plan`: its expert launch size.
    fn kind(&self, plan: u64) -> u64 {
        self.sizes.get(&plan).copied().unwrap_or(plan)
    }

    fn source(&self, idx: usize) -> Source<'_> {
        let entry = &self.entries[idx];
        let host = entry
            .host_buf
            .mapped()
            .expect("pinned buffer is host-mapped");
        Source {
            desc: entry.desc_ptr,
            table: TABLE,
            host,
            mapped: entry.host_buf.device_ptr(),
            stride: entry.spec.stride,
            slots: &entry.slot_of,
            pool: self.vram_pool.as_ref().map_or(0, DeviceBuffer::device_ptr)
                + entry.vram_offset as u64,
        }
    }

    /// Readies staged copies before steps from `start` run.
    pub(crate) fn enter(&mut self, ctx: &D, start: usize, ends: bool) -> Result<(), Error> {
        let mut staging = std::mem::replace(&mut self.staging, Staging::idle());
        let entered = staging.enter(ctx, start, ends, |idx| self.source(idx));
        self.staging = staging;
        entered
    }

    /// Queues one copy step's work on the active lane.
    pub(crate) fn stage(&self, ctx: &D, batch: usize, plan: u64) -> Result<(), Error> {
        self.staging
            .copy(ctx, batch, self.kind(plan), |idx| self.source(idx))
    }

    pub(crate) fn slot_bytes(&self, weight: u32, part: Option<u8>) -> Option<usize> {
        if part.is_some() {
            return None;
        }
        let &idx = self.layout.by_weight.get(&weight)?;
        Some(self.layout.specs[idx].desc_size)
    }

    /// Loads a paged weight into host, VRAM and descriptor.
    pub(crate) fn upload(
        &mut self,
        ctx: &D,
        weight: u32,
        slot: Slot,
        desc_ptr: u64,
        bytes: &[u8],
        held: &mut Held,
    ) -> Result<bool, Error> {
        let Some(&idx) = self.layout.by_weight.get(&weight) else {
            return Ok(false);
        };
        let entry = &mut self.entries[idx];
        let payload = &bytes[HEAD..];
        let expect = entry.spec.experts * entry.spec.stride;
        if bytes.len() < HEAD || payload.len() != expect {
            return Err(Error::WeightSize {
                weight,
                form: slot.form.name(),
            });
        }
        // Copy all experts into pinned host backing memory.
        let host = entry
            .host_buf
            .mapped_mut()
            .expect("pinned buffer is host-mapped");
        host.copy_from_slice(payload);
        // Copy initial hot experts into VRAM cache slots.
        if entry.resident > 0
            && let Some(pool) = &self.vram_pool
        {
            let hot_bytes = entry.resident * entry.spec.stride;
            bound("paged hot copy", entry.vram_offset, hot_bytes, pool.size());
            let dst = pool.device_ptr() + entry.vram_offset as u64;
            ctx.upload(dst, &payload[..hot_bytes])?;
        }
        // Build paged descriptor: 16-byte header, hits_ptr, then delta[E].
        bound("paged desc", 0, entry.spec.desc_size, held.span(slot));
        let mut desc = vec![0u8; entry.spec.desc_size];
        desc[..HEAD].copy_from_slice(&bytes[..HEAD]);
        let side = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) | PAGED_FLAG;
        desc[8..12].copy_from_slice(&side.to_le_bytes());
        desc[HEAD..TABLE].copy_from_slice(&entry.hits_ptr.to_le_bytes());
        let pool_base = self.vram_pool.as_ref().map_or(0, DeviceBuffer::device_ptr);
        for m in 0..entry.spec.experts {
            let eptr = match entry.slot_of[m] {
                Some(s) => entry.pool_at(pool_base, s),
                None => entry.host_at(m),
            };
            let delta = eptr.wrapping_sub(desc_ptr);
            let at = TABLE + m * 8;
            desc[at..at + 8].copy_from_slice(&delta.to_le_bytes());
        }
        entry.desc_ptr = desc_ptr;
        held.upload(slot, &desc)?;
        self.lending.forget(|loan| loan.weight == idx);
        Ok(true)
    }

    /// Rewrites expert descriptors to host buffers after failed shrink.
    fn repair_host_descs(&mut self, ctx: &D) -> Result<(), Error> {
        ctx.finish()?;
        self.moves.land();
        for entry in &mut self.entries {
            entry.slot_of.fill(None);
            entry.resident = 0;
            if entry.desc_ptr == 0 {
                continue;
            }
            let mut deltas = Vec::with_capacity(entry.spec.experts * 8);
            for m in 0..entry.spec.experts {
                deltas.extend(entry.host_at(m).wrapping_sub(entry.desc_ptr).to_le_bytes());
            }
            ctx.upload(entry.desc_ptr + TABLE as u64, &deltas)?;
        }
        if let Some(pool) = self.vram_pool.take() {
            self.vram_bytes = self.vram_bytes.saturating_sub(pool.size() as u64);
        }
        self.staging.reaim();
        self.lending.reset();
        self.stale_desc = false;
        Ok(())
    }

    /// Shrinks the resident expert cache so `need + vram_bytes <= budget`.
    pub(crate) fn fit_need(&mut self, ctx: &D, need: u64, budget: u64) -> Result<(), Error> {
        if self.stale_desc {
            self.repair_host_descs(ctx)?;
        }
        let Some(pool) = &self.vram_pool else {
            return Ok(());
        };
        if need + self.vram_bytes <= budget {
            return Ok(());
        }
        let held = pool.size();
        let fixed = self.vram_bytes - held as u64;
        let reserve = RESERVE.min(budget / 8);
        let avail = budget.saturating_sub(need + fixed + reserve) as usize;
        let (counts, used) = shares(&spec_sizes(&self.layout), avail);
        if used >= held {
            return Ok(());
        }
        // Copies in flight target the old slots.
        ctx.finish()?;
        self.moves.land();
        self.stale_desc = true;
        self.vram_pool = None;
        self.vram_bytes = fixed;
        let (pool, alloc_err, counts, used) = match used > 0 {
            true => match DeviceBuffer::alloc(ctx, used) {
                Ok(p) => (Some(p), None, counts, used),
                Err(e) => (None, Some(e), vec![0; self.entries.len()], 0),
            },
            false => (None, None, counts, 0),
        };
        let base = pool.as_ref().map_or(0, DeviceBuffer::device_ptr);
        let mut offset = 0usize;
        for (entry, count) in self.entries.iter_mut().zip(counts) {
            let stride = entry.spec.stride;
            let hot = |(m, slot): (usize, &Option<usize>)| slot.map(|s| (s, m));
            let mut kept: Vec<(usize, usize)> =
                entry.slot_of.iter().enumerate().filter_map(hot).collect();
            kept.sort_unstable();
            kept.truncate(count);
            entry.slot_of.fill(None);
            (entry.vram_offset, entry.resident) = (offset, count);
            offset += count * stride;
            for (slot, (_, m)) in kept.into_iter().enumerate() {
                entry.slot_of[m] = Some(slot);
            }
            // An unloaded weight fills its slots when it loads.
            if entry.desc_ptr == 0 {
                continue;
            }
            let host = entry
                .host_buf
                .mapped()
                .expect("pinned buffer is host-mapped");
            let mut spans = Vec::with_capacity(count);
            let mut deltas = Vec::with_capacity(entry.spec.experts * 8);
            for (m, slot) in entry.slot_of.iter().enumerate() {
                let at = match slot {
                    Some(slot) => {
                        bound(
                            "reaim slot",
                            entry.vram_offset + slot * stride,
                            stride,
                            used,
                        );
                        let at = entry.pool_at(base, *slot);
                        spans.push((at, &host[m * stride..][..stride]));
                        at
                    }
                    None => entry.host_at(m),
                };
                deltas.extend(at.wrapping_sub(entry.desc_ptr).to_le_bytes());
            }
            bound("reaim deltas", TABLE, deltas.len(), entry.spec.desc_size);
            ctx.upload_batch(&spans)?;
            ctx.upload(entry.desc_ptr + TABLE as u64, &deltas)?;
        }
        self.vram_pool = pool;
        self.vram_bytes = fixed + used as u64;
        self.staging.reaim();
        self.lending.reset();
        self.stale_desc = false;
        if let Some(err) = alloc_err {
            return Err(err.into());
        }
        let gib = |bytes: usize| bytes as f64 / (1u64 << 30) as f64;
        eprintln!(
            "tessera: expert VRAM cache {:.1} GiB -> {:.1} GiB for a larger plan",
            gib(held),
            gib(used)
        );
        Ok(())
    }

    /// Rewrites staged deltas of experts whose slots changed.
    fn retarget(&mut self, moved: Vec<(usize, usize)>) {
        let mut staging = std::mem::replace(&mut self.staging, Staging::idle());
        for (weight, expert) in moved {
            staging.retarget(weight, expert, self.source(weight));
        }
        self.staging = staging;
    }

    /// Hands each copied expert its VRAM slot.
    fn land(&mut self, ctx: &D, pool_base: u64) -> Result<(), Error> {
        let landed = self.moves.land();
        if landed.is_empty() {
            return Ok(());
        }
        ctx.finish()?;
        let mut moved = Vec::with_capacity(landed.len());
        for moving in landed {
            let entry = &mut self.entries[moving.weight];
            let hot_delta = entry
                .pool_at(pool_base, moving.slot)
                .wrapping_sub(entry.desc_ptr);
            bound(
                "land delta",
                TABLE + moving.cold * 8,
                8,
                entry.spec.desc_size,
            );
            let at = entry.desc_ptr + (TABLE + moving.cold * 8) as u64;
            ctx.upload(at, &hot_delta.to_le_bytes())?;
            entry.slot_of[moving.cold] = Some(moving.slot);
            moved.push((moving.weight, moving.cold));
        }
        self.retarget(moved);
        Ok(())
    }

    /// Reports hits, starts swaps. True when `plan`'s staging flips.
    pub(crate) fn maintain(&mut self, ctx: &D, plan: u64) -> Result<bool, Error> {
        let Some(pool) = self.vram_pool.as_ref() else {
            return Ok(false);
        };
        let (pool_base, pool_bytes) = (pool.device_ptr(), pool.size());
        self.land(ctx, pool_base)?;
        self.hits_buf.read_bytes(&mut self.raw_hits)?;
        self.hits_buf.zero()?;
        let (words, _) = self.raw_hits.as_chunks::<4>();
        let mut weights = Vec::with_capacity(self.entries.len());
        let (mut cold, mut read) = (0usize, 0usize);
        // The policy counts a lent expert as slotted.
        let mut views: Vec<_> = self.entries.iter().map(|e| e.slot_of.clone()).collect();
        self.lending.mark(&mut views);
        for (idx, entry) in self.entries.iter().enumerate() {
            let counts = &words[entry.hits_offset..][..entry.spec.experts];
            self.hits.clear();
            self.hits
                .extend(counts.iter().map(|w| u32::from_le_bytes(*w)));
            self.policy.observe(idx, &self.hits);
            // A weight with a hit is one the launch read.
            if self.hits.iter().any(|h| *h > 0) {
                for (hits, slot) in self.hits.iter().zip(&entry.slot_of) {
                    cold += usize::from(slot.is_none());
                    read += usize::from(slot.is_none() && *hits > 0);
                }
            }
            weights.push(Paged {
                slots: &views[idx],
                stride: entry.spec.stride,
                ready: entry.resident > 0
                    && entry.resident < entry.spec.experts
                    && entry.desc_ptr != 0,
            });
        }
        let plan = self.kind(plan);
        let staged = self.staging.forecast.stages(plan);
        if cold > 0 {
            let share = read as f64 / cold as f64;
            self.staging.forecast.observe(plan, share);
        }
        let flipped = self.staging.forecast.stages(plan) != staged;
        let swaps = self.policy.swaps(&weights);
        let picks = self.policy.fills(&weights);
        let (mut moved, mut ended) = (Vec::new(), Vec::new());
        // The copies run beside the next step.
        let lane = ctx.active_lane();
        ctx.set_lane(COPY_LANE);
        for swap in swaps {
            let (cold, hot) = (swap.cold, swap.hot);
            let entry = &mut self.entries[swap.weight];
            let Some(slot) = self.moves.begin(&mut entry.slot_of, &swap) else {
                // A lent expert gives its slot to a later fill.
                ended.push((swap.weight, hot));
                continue;
            };
            let stride = entry.spec.stride;
            bound("swap delta", TABLE + hot * 8, 8, entry.spec.desc_size);
            bound(
                "swap slot",
                entry.vram_offset + slot * stride,
                stride,
                pool_bytes,
            );
            let desc_ptr = entry.desc_ptr;
            // Point evicted expert back to its pinned host copy.
            let cold_delta = entry.host_at(hot).wrapping_sub(desc_ptr);
            let queued = ctx.upload(
                desc_ptr + (TABLE + hot * 8) as u64,
                &cold_delta.to_le_bytes(),
            );
            // Copy promoted expert from pinned host into VRAM slot.
            let vram_at = entry.pool_at(pool_base, slot);
            let host_mem = entry
                .host_buf
                .mapped()
                .expect("pinned buffer is host-mapped");
            let off = cold * stride;
            let queued =
                queued.and_then(|_| ctx.queue_upload(vram_at, &host_mem[off..off + stride]));
            if let Err(e) = queued {
                // The freed slots hold stale bytes, so drop the moves.
                self.moves.land();
                ctx.set_lane(lane);
                return Err(e.into());
            }
            moved.push((swap.weight, hot));
        }
        ctx.set_lane(lane);
        self.retarget(moved);
        let mut lending = std::mem::take(&mut self.lending);
        let filled = lending.end(ctx, &ended, |idx| self.source(idx));
        let filled = filled.and_then(|_| lending.fill(ctx, picks, |idx| self.source(idx)));
        self.lending = lending;
        filled.map(|_| flipped)
    }
}

/// Fixed pager bytes if `open` admits `plan`, without allocating.
pub(crate) fn fixed_bytes(
    layout: &Layout,
    held: &Held,
    plan: &Plan,
    limit: u64,
    stages: bool,
) -> Option<u64> {
    let forecast: Box<dyn Forecast> = match stages {
        true => Box::new(Dense::default()),
        false => Box::new(Unknown),
    };
    let fit = open_fit(layout, held, plan, limit, forecast.as_ref())?;
    let ring_bytes = fit.ring.parts * fit.ring.slots * fit.widest;
    Some((fit.hits_bytes + ring_bytes) as u64)
}

/// Opens `pager` if needed, returning the rewritten plan.
pub(crate) fn prepare<'a, D: Device>(
    pager: &mut Option<Pager<D>>,
    ctx: &D,
    plan: &'a Plan,
    base: &Base,
    reserve: u64,
) -> Result<std::borrow::Cow<'a, Plan>, Error> {
    if pager.is_none()
        && !ctx.unified()
        && let Some(limit) = base.avail_budget().map(|l| l.saturating_sub(reserve))
    {
        let forecast: Box<dyn Forecast> = match base.stages {
            true => Box::new(Dense::default()),
            false => Box::new(Unknown),
        };
        *pager = Pager::open(ctx, plan, &base.held, limit, base.streams, forecast)?;
    }
    match (pager.as_mut(), base.budget) {
        (Some(p), Some(_)) => {
            p.shared_bus = base.shared_bus;
            Ok(std::borrow::Cow::Owned(p.rewrite(plan)))
        }
        _ => Ok(std::borrow::Cow::Borrowed(plan)),
    }
}

/// Fits `pager` to `need` and `budget`, returning beside bytes.
pub(crate) fn fit<D: Device>(
    pager: &mut Option<Pager<D>>,
    ctx: &D,
    need: u64,
    budget: Option<u64>,
) -> Result<u64, Error> {
    match (pager.as_mut(), budget) {
        (Some(p), Some(limit)) => {
            p.fit_need(ctx, need, limit)?;
            Ok(p.vram_bytes())
        }
        _ => Ok(0),
    }
}
