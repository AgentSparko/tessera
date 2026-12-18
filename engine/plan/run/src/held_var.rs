//! Variable-size compressed weight buffer helpers for [`Held`].

use crate::Error;
use crate::held::Held;
use std::borrow::Cow;
use std::collections::HashMap;
use tessera_lower::{Loaded, Plan, Slot};
use tessera_mem::Buffer;

const LEAST: usize = 4;

/// Whether `form` uses variable compressed weight buffers.
pub fn is_var_weight(form: &str) -> bool {
    form == "ec_mxfp8" || tessera_mem::fitq::is_fitq(form)
}

/// Whether `l` is a whole variable-size compressed weight.
pub(crate) fn is_var_loaded(l: &Loaded) -> bool {
    l.part.is_none() && is_var_weight(l.slot.form.name())
}

/// Expected allocated bytes for a variable-size compressed weight slot.
pub(crate) fn est_var_bytes(slot: Slot) -> usize {
    let est = (slot.len as f64 * slot.form.element_bytes()).ceil() as usize;
    est.max(LEAST).next_multiple_of(256)
}

impl Held {
    /// Splits variable-size weights into dedicated per-weight buffers.
    pub fn split_var_weights<'a>(&self, plan: &'a Plan, estimate: bool) -> Cow<'a, Plan> {
        if !plan.weights.iter().any(is_var_loaded) {
            return Cow::Borrowed(plan);
        }
        let mut out = plan.clone();
        let mut by_buf: HashMap<u32, Vec<usize>> = HashMap::new();
        for (i, l) in out.weights.iter().enumerate() {
            by_buf.entry(l.slot.buffer).or_default().push(i);
        }
        let mut remap: HashMap<(u32, usize), (u32, usize)> = HashMap::new();
        let mut bufs: Vec<u32> = by_buf.keys().copied().collect();
        bufs.sort_unstable();
        for b in bufs {
            let idxs = &by_buf[&b];
            if !idxs.iter().any(|&i| is_var_loaded(&out.weights[i])) {
                continue;
            }
            let zone = out.zone(b);
            let has_keep = idxs.iter().any(|&i| !is_var_loaded(&out.weights[i]));
            let mut reuse_b = (!has_keep).then_some(b);
            let mut cursor = 0usize;
            let mut seen_keep: HashMap<usize, usize> = HashMap::new();
            let mut seen_var: HashMap<usize, u32> = HashMap::new();
            for &i in idxs {
                let l = &mut out.weights[i];
                let old_off = l.slot.offset;
                if is_var_loaded(l) {
                    let new_b = if let Some(&nb) = seen_var.get(&old_off) {
                        nb
                    } else {
                        let est = self
                            .var_weights
                            .get(&(l.weight, l.part, l.bytes()))
                            .copied()
                            .unwrap_or_else(|| {
                                if estimate {
                                    est_var_bytes(l.slot)
                                } else {
                                    LEAST
                                }
                            });
                        let nb = if let Some(rb) = reuse_b.take() {
                            out.buffers[rb as usize] = est;
                            rb
                        } else {
                            let nb = out.buffers.len() as u32;
                            if !out.zones.is_empty() {
                                out.zones.push(zone);
                            } else if zone != 0 {
                                out.zones.resize(out.buffers.len(), 0);
                                out.zones.push(zone);
                            }
                            out.buffers.push(est);
                            nb
                        };
                        seen_var.insert(old_off, nb);
                        nb
                    };
                    if new_b != b || old_off != 0 {
                        remap.insert((b, old_off), (new_b, 0));
                        l.slot.buffer = new_b;
                        l.slot.offset = 0;
                    }
                } else {
                    let new_off = *seen_keep.entry(old_off).or_insert_with(|| {
                        let off = cursor;
                        cursor += l.bytes().max(1).next_multiple_of(256);
                        off
                    });
                    if new_off != old_off {
                        remap.insert((b, old_off), (b, new_off));
                        l.slot.offset = new_off;
                    }
                }
            }
            if has_keep {
                out.buffers[b as usize] = cursor;
            }
        }
        crate::held::remap_reads(&mut out, &remap);
        Cow::Owned(out)
    }

    /// Whether any buffer is currently bound for `weight`.
    pub fn has_weight(&self, weight: u32) -> bool {
        self.weights.keys().any(|&(w, _)| w == weight)
    }

    /// Resolved byte span for `l` inside `plan`.
    fn plan_slot_bytes(
        &self,
        l: &Loaded,
        sized: &impl Fn(u32, Option<u8>) -> Option<usize>,
    ) -> usize {
        sized(l.weight, l.part)
            .or_else(|| self.paged_slots.get(&(l.weight, l.part)).copied())
            .unwrap_or_else(|| l.bytes())
    }

    /// Total physical buffer bytes live after binding `plan`.
    pub fn plan_bytes(&self, plan: &Plan, sized: impl Fn(u32, Option<u8>) -> Option<usize>) -> u64 {
        let count = plan.buffers.len();
        let (weights, var_only) =
            crate::held::weight_entries(plan, |l| self.plan_slot_bytes(l, &sized));
        let mut kept: Vec<Vec<(u32, usize)>> = vec![Vec::new(); count];
        for &(index, slot) in &plan.kept {
            kept[slot.buffer as usize].push((index, slot.start()));
        }
        let mut reused_w = std::collections::HashSet::new();
        let mut reused_k = std::collections::HashSet::new();
        let mut replaced_k = std::collections::HashSet::new();
        let mut seen_scratch: HashMap<(u32, bool), usize> = HashMap::new();
        let mut total = 0u64;
        for (b, &bytes) in plan.buffers.iter().enumerate() {
            let zone = plan.zone(b as u32);
            if !weights[b].is_empty() {
                let single_var = var_only[b] && weights[b].len() == 1;
                let uploaded = single_var
                    .then(|| {
                        let e = weights[b][0];
                        self.var_weights.get(&(e.0.0, e.0.1, e.2)).copied()
                    })
                    .flatten();
                let lazy = single_var && uploaded.is_none();
                let need = if lazy {
                    LEAST
                } else {
                    uploaded.unwrap_or(bytes).max(LEAST)
                };
                if let Some(ob) = self.match_weight_buf(zone, need, &weights[b]) {
                    if reused_w.insert(ob) {
                        total = total.saturating_add(self.all[ob].bytes() as u64);
                    }
                } else {
                    total = total.saturating_add(bytes as u64);
                }
            } else if !kept[b].is_empty() {
                let entries = crate::held::kept_spans(&mut kept[b], bytes);
                let need = bytes.max(LEAST);
                if let Some(at) = self.match_kept_buf(zone, need, &entries) {
                    if reused_k.insert(at) {
                        total = total.saturating_add(self.all[at].bytes() as u64);
                    }
                } else {
                    for &(index, _, _) in &entries {
                        replaced_k.insert(index);
                    }
                    total = total.saturating_add(need as u64);
                }
            } else if plan.table.is_some_and(|s| s.buffer as usize == b) {
                total = total.saturating_add(bytes.max(LEAST) as u64);
            } else if plan.counters.is_some_and(|s| s.buffer as usize == b) {
                let need = bytes.max(LEAST);
                let live = self
                    .counters
                    .filter(|&at| self.all[at].zone == zone && self.all[at].bytes() >= need)
                    .map_or_else(|| need.next_power_of_two(), |at| self.all[at].bytes());
                total = total.saturating_add(live as u64);
            } else {
                let at = self.next_scratch(&mut seen_scratch, plan, b);
                let held = at.map_or(0, |at| self.all[at].bytes());
                let live = if held > 0 && held >= bytes {
                    held
                } else {
                    crate::held::scratch_size(bytes)
                };
                total = total.saturating_add(live as u64);
            }
        }
        total = total.saturating_add(self.retained_extras(
            plan,
            &reused_w,
            &reused_k,
            &replaced_k,
            &seen_scratch,
        ));
        total
    }

    /// Held buffers staying live when not bound by `plan`.
    fn retained_extras(
        &self,
        plan: &Plan,
        reused_w: &std::collections::HashSet<usize>,
        reused_k: &std::collections::HashSet<usize>,
        replaced_k: &std::collections::HashSet<u32>,
        seen_scratch: &HashMap<(u32, bool), usize>,
    ) -> u64 {
        let mut total = 0u64;
        let mut extra_w = std::collections::HashSet::new();
        for places in self.weights.values() {
            for pl in places {
                if !reused_w.contains(&pl.buffer) && extra_w.insert(pl.buffer) {
                    total = total.saturating_add(self.all[pl.buffer].bytes() as u64);
                }
            }
        }
        let mut extra_k = std::collections::HashSet::new();
        for (&index, pl) in &self.kept {
            if !replaced_k.contains(&index)
                && !reused_k.contains(&pl.buffer)
                && extra_k.insert(pl.buffer)
            {
                total = total.saturating_add(self.all[pl.buffer].bytes() as u64);
            }
        }
        if plan.table.is_none()
            && let Some(at) = self.table
        {
            total = total.saturating_add(self.all[at].bytes() as u64);
        }
        if plan.counters.is_none()
            && let Some(at) = self.counters
        {
            total = total.saturating_add(self.all[at].bytes() as u64);
        }
        total.saturating_add(self.unseen_scratch(seen_scratch))
    }

    /// The held scratch for plan buffer `b`. Counts it seen.
    pub(crate) fn next_scratch(
        &self,
        seen: &mut HashMap<(u32, bool), usize>,
        plan: &Plan,
        b: usize,
    ) -> Option<usize> {
        let key = (plan.zone(b as u32), crate::held::is_control(plan, b));
        let slot = seen.entry(key).or_insert(0);
        let idx = *slot;
        *slot += 1;
        self.scratch.get(&key).and_then(|s| s.get(idx)).copied()
    }

    /// Bytes of held scratch buffers past those `seen` counts.
    fn unseen_scratch(&self, seen: &HashMap<(u32, bool), usize>) -> u64 {
        let mut total = 0u64;
        for (key, slots) in &self.scratch {
            let used = seen.get(key).copied().unwrap_or(0);
            for &at in slots.iter().skip(used) {
                total = total.saturating_add(self.all[at].bytes() as u64);
            }
        }
        total
    }

    /// Total bytes currently held by scratch buffers.
    pub fn scratch_bytes(&self) -> u64 {
        self.scratch
            .values()
            .flatten()
            .map(|&at| self.all[at].bytes() as u64)
            .sum()
    }

    /// Scratch bytes reclaimable for `plan` by dropping oversized scratch.
    pub fn scratch_reclaimable(&self, plan: &Plan) -> u64 {
        if self.scratch.is_empty() {
            return 0;
        }
        let special = crate::held::special_buffers(plan);
        let mut seen: HashMap<(u32, bool), usize> = HashMap::new();
        let mut saved = 0u64;
        for (b, &bytes) in plan.buffers.iter().enumerate() {
            if special[b] {
                continue;
            }
            let at = self.next_scratch(&mut seen, plan, b);
            let held = at.map_or(0, |at| self.all[at].bytes());
            if held > 0 && held >= bytes {
                saved = saved
                    .saturating_add(held.saturating_sub(crate::held::scratch_size(bytes)) as u64);
            }
        }
        saved.saturating_add(self.unseen_scratch(&seen))
    }

    /// Estimated pending growth of all held unloaded variable-size weights.
    pub fn pending_var_bytes(&self) -> u64 {
        let mut seen = std::collections::HashSet::new();
        let mut total = 0u64;
        for (&(w, p), places) in &self.weights {
            for pl in places {
                let key = (w, p, pl.bytes);
                if self.var_weights.contains_key(&key) || !seen.insert(pl.buffer) {
                    continue;
                }
                if let Some(&est) = self.var_est.get(&key) {
                    let cur = self.all[pl.buffer].bytes();
                    total = total.saturating_add(est.saturating_sub(cur) as u64);
                }
            }
        }
        total
    }

    /// Sorted unique buffers of `weight`'s whole places of `slot_bytes`.
    fn var_bufs(&self, weight: u32, slot_bytes: usize) -> Vec<usize> {
        let mut bufs = Vec::new();
        for p in self.weights.get(&(weight, None)).into_iter().flatten() {
            if p.offset == 0 && p.bytes == slot_bytes {
                bufs.push(p.buffer);
            }
        }
        bufs.sort_unstable();
        bufs.dedup();
        bufs
    }

    /// Checks that only `weight` binds variable-size buffer `at`.
    fn debug_unshared(&self, weight: u32, at: usize) {
        debug_assert!(
            self.weights
                .iter()
                .all(|(&k, ps)| k == (weight, None) || !ps.iter().any(|p| p.buffer == at)),
            "variable-size weight buffer {at} must not be shared"
        );
    }

    /// Bytes of `weight`'s whole place at buffer `at`, else `slot`'s.
    fn var_slot_bytes(&self, weight: u32, at: usize, slot: Slot) -> usize {
        self.weights
            .get(&(weight, None))
            .and_then(|ps| ps.iter().find(|p| p.buffer == at && p.offset == 0))
            .map_or_else(|| slot.bytes(), |p| p.bytes)
    }

    /// Peak bytes needed to replace matching variable-size places.
    pub fn var_delta(&self, weight: u32, slot_bytes: usize, need: usize) -> u64 {
        self.var_bufs(weight, slot_bytes)
            .into_iter()
            .map(|at| {
                let cur = self.all[at].bytes();
                if cur == need {
                    0
                } else if cur <= LEAST {
                    need.saturating_sub(cur) as u64
                } else {
                    need as u64
                }
            })
            .sum()
    }

    /// Uploads `bytes` in place when `slot`'s buffer matches `need`.
    pub fn upload_var_in_place(
        &mut self,
        weight: u32,
        slot: Slot,
        bytes: &[u8],
    ) -> Result<bool, Error> {
        let need = bytes.len().max(LEAST);
        let at = self.bound[slot.buffer as usize];
        if self.all[at].bytes() != need {
            return Ok(false);
        }
        self.all[at].backing_mut().upload(0, bytes)?;
        self.note_var(weight, slot, need);
        Ok(true)
    }

    /// Records `weight`'s dedicated buffer for `slot` at `alloc` bytes.
    fn note_var(&mut self, weight: u32, slot: Slot, alloc: usize) -> usize {
        let at = self.bound[slot.buffer as usize];
        self.debug_unshared(weight, at);
        let slot_bytes = self.var_slot_bytes(weight, at, slot);
        self.kept_spans.insert((at, 0), alloc);
        self.var_weights.insert((weight, None, slot_bytes), alloc);
        at
    }

    /// Replaces a dedicated variable-size weight buffer with exact `bytes`.
    pub fn replace_var_weight(
        &mut self,
        weight: u32,
        slot: Slot,
        mut buf: Buffer,
        bytes: &[u8],
    ) -> Result<Buffer, Error> {
        buf.backing_mut().upload(0, bytes)?;
        let at = self.note_var(weight, slot, buf.bytes());
        let old = std::mem::replace(&mut self.all[at], buf);
        self.generation = self.generation.wrapping_add(1);
        Ok(old)
    }

    /// Replaces matching held buffers for variable-size `weight` with `bytes`.
    pub fn replace_var_places(
        &mut self,
        weight: u32,
        slot_bytes: usize,
        bytes: &[u8],
        mut alloc: impl FnMut(u32, usize) -> Result<Buffer, Error>,
    ) -> Result<Vec<Buffer>, Error> {
        let bufs = self.var_bufs(weight, slot_bytes);
        let mut ready = Vec::new();
        let mut inplace = Vec::new();
        let need = bytes.len().max(LEAST);
        for at in bufs {
            self.debug_unshared(weight, at);
            if self.all[at].bytes() == need {
                inplace.push(at);
            } else {
                let zone = self.all[at].zone;
                let mut buf = alloc(zone, need)?;
                buf.backing_mut().upload(0, bytes)?;
                ready.push((at, buf));
            }
        }
        for at in inplace {
            self.all[at].backing_mut().upload(0, bytes)?;
            self.kept_spans.insert((at, 0), need);
            self.var_weights.insert((weight, None, slot_bytes), need);
        }
        let mut retired = Vec::with_capacity(ready.len());
        for (at, buf) in ready {
            let len = buf.bytes();
            retired.push(std::mem::replace(&mut self.all[at], buf));
            self.kept_spans.insert((at, 0), len);
            self.var_weights.insert((weight, None, slot_bytes), len);
            self.generation = self.generation.wrapping_add(1);
        }
        Ok(retired)
    }
}
