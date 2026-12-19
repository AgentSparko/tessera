//! Weight-arena staging and fallback cleanup for `Held`.

use super::{Held, Holds, Place, WeightKey, copy_span, plan_weight_entries, remap_reads};
use crate::Error;
use std::borrow::Cow;
use std::collections::HashMap;
use tessera_lower::{Loaded, Plan};
use tessera_mem::Buffer;

/// Rejects a repack allocation exceeding budget or free RAM.
pub fn check_repack_alloc(
    used: u64,
    bytes: usize,
    budget: Option<u64>,
    check_host: bool,
) -> Result<u64, Error> {
    let next = used.saturating_add(bytes as u64);
    if let Some(limit) = budget
        && next > limit
    {
        return Err(Error::OverBudget {
            planned: next,
            budget: limit,
        });
    }
    if check_host {
        let total = crate::sizer::host()[0];
        if total > 0 {
            let avail = crate::sizer::host_headroom();
            let spare = (total / 10).min(avail / 10);
            let allow = avail.saturating_sub(spare);
            if bytes as u64 > allow {
                return Err(Error::OverBudget {
                    planned: bytes as u64,
                    budget: allow,
                });
            }
        }
    }
    Ok(next)
}

type SplitReuse = Vec<(usize, Vec<(usize, usize)>)>;

impl Held {
    /// Remaps subset weight arenas to already-loaded offsets in place.
    pub fn reuse_weights<'a>(
        &self,
        plan: &'a Plan,
        sized: impl Fn(u32, Option<u8>) -> Option<usize>,
    ) -> Cow<'a, Plan> {
        let mut by_buf: HashMap<u32, Vec<&Loaded>> = HashMap::new();
        for l in &plan.weights {
            by_buf.entry(l.slot.buffer).or_default().push(l);
        }
        let mut remap: HashMap<(u32, usize), (u32, usize)> = HashMap::new();
        let mut sizes: HashMap<u32, usize> = HashMap::new();
        let mut extra: Vec<(u32, usize)> = Vec::new();
        let mut next_buf = plan.buffers.len() as u32;
        let mut bufs: Vec<u32> = by_buf.keys().copied().collect();
        bufs.sort_unstable();
        for b in bufs {
            let entries = &by_buf[&b];
            let zone = plan.zone(b);
            let first = (entries[0].weight, entries[0].part);
            let hit = self.weights.get(&first).and_then(|places| {
                places
                    .iter()
                    .filter_map(|p| {
                        let buf = &self.all[p.buffer];
                        if buf.zone != zone {
                            return None;
                        }
                        let mut moved = Vec::with_capacity(entries.len());
                        let mut shifted = false;
                        for l in entries {
                            let bytes = sized(l.weight, l.part).unwrap_or_else(|| l.bytes());
                            let q = self
                                .weights
                                .get(&(l.weight, l.part))?
                                .iter()
                                .find(|q| q.buffer == p.buffer && q.bytes == bytes)?;
                            shifted |= q.offset != l.slot.offset;
                            moved.push((l.slot.offset, q.offset));
                        }
                        let changed = shifted || buf.bytes() != plan.buffers[b as usize];
                        Some((changed, buf.bytes(), moved))
                    })
                    .min_by_key(|&(changed, bytes, _)| (changed, bytes))
            });
            if let Some((true, buf_bytes, moved)) = hit {
                sizes.insert(b, buf_bytes);
                for (old_off, new_off) in moved {
                    remap.insert((b, old_off), (b, new_off));
                }
            } else if hit.is_none()
                && let Some(groups) = self.split_reuse_buf(zone, entries, &sized)
            {
                for (gi, (hb, moved)) in groups.into_iter().enumerate() {
                    let target = if gi == 0 {
                        sizes.insert(b, self.all[hb].bytes());
                        b
                    } else {
                        let nb = next_buf;
                        next_buf += 1;
                        extra.push((zone, self.all[hb].bytes()));
                        nb
                    };
                    for (old_off, new_off) in moved {
                        remap.insert((b, old_off), (target, new_off));
                    }
                }
            }
        }
        if sizes.is_empty() && remap.is_empty() && extra.is_empty() {
            return Cow::Borrowed(plan);
        }
        let mut out = plan.clone();
        for (zone, bytes) in extra {
            if !out.zones.is_empty() {
                out.zones.push(zone);
            } else if zone != 0 {
                out.zones.resize(out.buffers.len(), 0);
                out.zones.push(zone);
            }
            out.buffers.push(bytes);
        }
        for (&b, &bytes) in &sizes {
            out.buffers[b as usize] = bytes;
        }
        for l in &mut out.weights {
            if let Some(&(buf, off)) = remap.get(&(l.slot.buffer, l.slot.offset)) {
                (l.slot.buffer, l.slot.offset) = (buf, off);
            }
        }
        remap_reads(&mut out, &remap);
        Cow::Owned(out)
    }

    /// Matches `entries` across multiple already-held weight arenas in `zone`.
    fn split_reuse_buf(
        &self,
        zone: u32,
        entries: &[&Loaded],
        sized: &impl Fn(u32, Option<u8>) -> Option<usize>,
    ) -> Option<SplitReuse> {
        let mut groups: SplitReuse = Vec::new();
        for l in entries {
            let bytes = sized(l.weight, l.part).unwrap_or_else(|| l.bytes());
            let found = self
                .weights
                .get(&(l.weight, l.part))?
                .iter()
                .filter(|q| self.all[q.buffer].zone == zone && q.bytes == bytes)
                .min_by_key(|q| {
                    let seen = groups.iter().any(|(b, _)| *b == q.buffer);
                    (!seen, self.all[q.buffer].bytes(), q.buffer)
                })?;
            if let Some((_, moved)) = groups.iter_mut().find(|(b, _)| *b == found.buffer) {
                moved.push((l.slot.offset, found.offset));
            } else {
                groups.push((found.buffer, vec![(l.slot.offset, found.offset)]));
            }
        }
        (groups.len() > 1).then_some(groups)
    }

    /// Held weight buffers covered by `entries` up to `max_bytes`.
    fn subset_weight_buffers(
        &self,
        (zone, max_bytes): (u32, usize),
        entries: &[(WeightKey, usize, usize)],
        skip: Option<usize>,
    ) -> Vec<usize> {
        let mut out = Vec::new();
        for &(key, _, bytes) in entries {
            for p in self.weights.get(&key).into_iter().flatten() {
                let b = &self.all[p.buffer];
                if Some(p.buffer) != skip
                    && p.bytes == bytes
                    && b.zone == zone
                    && b.bytes() <= max_bytes
                    && !out.contains(&p.buffer)
                {
                    out.push(p.buffer);
                }
            }
        }
        let set: std::collections::HashSet<(WeightKey, usize)> =
            entries.iter().map(|&(k, _, b)| (k, b)).collect();
        out.retain(|&ob| {
            self.weights.iter().all(|(key, list)| {
                list.iter()
                    .filter(|p| p.buffer == ob)
                    .all(|p| set.contains(&(*key, p.bytes)))
            })
        });
        out
    }

    /// Held buffer covering all `entries` in `zone`, if any.
    fn covered_weight_buffer(
        &self,
        zone: u32,
        entries: &[(WeightKey, usize, usize)],
    ) -> Option<usize> {
        self.weights
            .get(&entries[0].0)?
            .iter()
            .find(|p| {
                self.all[p.buffer].zone == zone
                    && entries.iter().all(|&(key, _, bytes)| {
                        self.weights.get(&key).is_some_and(|l| {
                            l.iter().any(|q| q.buffer == p.buffer && q.bytes == bytes)
                        })
                    })
            })
            .map(|p| p.buffer)
    }

    /// Added bytes and supersedable unloaded weight buffers for `plan`.
    fn stage_plan_diff(&self, plan: &Plan, estimate: bool) -> (u64, Vec<usize>) {
        let split = self.split_var_weights(plan, estimate);
        let plan = split.as_ref();
        let weights = plan_weight_entries(plan);
        let covered: Vec<_> = weights
            .iter()
            .enumerate()
            .map(|(b, e)| {
                (!e.is_empty())
                    .then(|| self.covered_weight_buffer(plan.zone(b as u32), e))
                    .flatten()
            })
            .collect();
        let (mut added, mut replaced) = (0u64, Vec::new());
        for (b, entries) in weights.iter().enumerate() {
            if entries.is_empty() || covered[b].is_some() {
                continue;
            }
            added = added.saturating_add(plan.buffers[b] as u64);
            if !self.weights_loaded {
                let key = (plan.zone(b as u32), plan.buffers[b]);
                for ob in self.subset_weight_buffers(key, entries, None) {
                    if !covered.contains(&Some(ob)) && !replaced.contains(&ob) {
                        replaced.push(ob);
                    }
                }
            }
        }
        (added, replaced)
    }

    /// Extra bytes `stage_weights(plan)` adds, or peak if weights loaded.
    pub fn stage_delta(&self, plan: &Plan) -> u64 {
        let (added, replaced) = self.stage_plan_diff(plan, true);
        let freed: u64 = replaced.iter().map(|&ob| self.all[ob].bytes() as u64).sum();
        added.saturating_sub(freed)
    }

    /// Removes weight placements pointing at buffers in `drop_bufs`.
    fn drop_weight_bufs(&mut self, drop_bufs: &[usize]) {
        self.weights
            .values_mut()
            .for_each(|l| l.retain(|p| !drop_bufs.contains(&p.buffer)));
        self.weights.retain(|_, list| !list.is_empty());
    }

    /// Retires unloaded weight arenas wholly superseded by `plan` before staging.
    pub fn release_subset_weights(&mut self, plan: &Plan, retired: &mut Vec<Buffer>) {
        let (_, drop_bufs) = self.stage_plan_diff(plan, false);
        if !drop_bufs.is_empty() {
            self.drop_weight_bufs(&drop_bufs);
            self.bound.clear();
            self.compact(retired);
        }
    }

    /// Stages missing weight arenas from `plan` without rebinding.
    pub fn stage_weights(
        &mut self,
        plan: &Plan,
        mut alloc: impl FnMut(u32, usize, Holds) -> Result<Buffer, Error>,
    ) -> Result<(), Error> {
        let split = self.split_var_weights(plan, false);
        let plan = split.as_ref();
        let (weights, var_only) = super::weight_entries(plan, |l| {
            if super::is_var_loaded(l) {
                self.var_est
                    .insert((l.weight, l.part, l.bytes()), super::est_var_bytes(l.slot));
            }
            l.bytes()
        });
        let mut staged = Vec::new();
        for (b, entries) in weights.iter().enumerate() {
            let zone = plan.zone(b as u32);
            if entries.is_empty() || self.covered_weight_buffer(zone, entries).is_some() {
                continue;
            }
            let lazy = self.lazy_var(var_only[b], entries);
            match self.bind_weights(zone, plan.buffers[b], entries, lazy, &mut alloc) {
                Ok(fresh) => staged.push((b, zone, fresh)),
                Err(err) => {
                    let added: Vec<_> = staged.iter().map(|&(_, _, id)| id).collect();
                    self.drop_weight_bufs(&added);
                    return Err(err);
                }
            }
        }
        for (b, zone, fresh) in staged {
            let drop =
                self.subset_weight_buffers((zone, plan.buffers[b]), &weights[b], Some(fresh));
            self.drop_weight_bufs(&drop);
        }
        Ok(())
    }

    /// Releases staged `extra` weights and shrinks merged base arenas.
    pub fn drop_extra_weights(
        &mut self,
        base: &Plan,
        extra: &[Loaded],
        retired: &mut Vec<Buffer>,
        mut alloc: impl FnMut(u32, usize, Holds) -> Result<Buffer, Error>,
    ) -> Result<(), Error> {
        if extra.is_empty() {
            return Ok(());
        }
        let split_base = self.split_var_weights(base, false);
        let base = split_base.as_ref();
        // Repack base weights out of oversized merged staged arenas.
        type ArenaGroup = (u32, Vec<(WeightKey, usize, usize)>);
        let mut by_ob: std::collections::HashMap<usize, Vec<ArenaGroup>> =
            std::collections::HashMap::new();
        for (pb, entries) in plan_weight_entries(base).into_iter().enumerate() {
            if entries.is_empty() {
                continue;
            }
            let zone = base.zone(pb as u32);
            if let Some(ob) = self.covered_weight_buffer(zone, &entries) {
                by_ob.entry(ob).or_default().push((zone, entries));
            }
        }
        let mut obs: Vec<_> = by_ob.into_iter().collect();
        obs.sort_unstable_by_key(|&(ob, _)| ob);
        let mut drop_obs = Vec::new();
        let mut pack_jobs = Vec::new();
        for (ob, groups) in obs {
            // Skip unaffected base arenas holding no staged extra weights.
            let has_extra = extra.iter().any(|l| {
                self.weights
                    .get(&(l.weight, l.part))
                    .is_some_and(|list| list.iter().any(|p| p.buffer == ob && p.bytes == l.bytes()))
            });
            if !has_extra {
                continue;
            }
            let mut plan_packs = Vec::new();
            let mut need_shrink = false;
            for (zone, entries) in groups {
                let mut compact_bytes = 0usize;
                let mut packed = Vec::with_capacity(entries.len());
                for (key, _, bytes) in entries {
                    let off = compact_bytes.next_multiple_of(256);
                    packed.push((key, off, bytes));
                    compact_bytes = off + bytes;
                }
                let compact_bytes = compact_bytes.next_multiple_of(256).max(super::LEAST);
                if self.all[ob].bytes() > compact_bytes {
                    need_shrink = true;
                }
                plan_packs.push((zone, compact_bytes, packed));
            }
            if need_shrink {
                drop_obs.push(ob);
                pack_jobs.push((ob, plan_packs));
            }
        }
        // Copy loaded base weights before mutating placements or retiring arenas.
        let mut replacements = Vec::new();
        if self.weights_loaded {
            for (ob, plan_packs) in pack_jobs {
                for (zone, compact_bytes, packed) in plan_packs {
                    let mut fresh = alloc(zone, compact_bytes, Holds::Weights)?;
                    for &(key, dst_off, bytes) in &packed {
                        let src_off = self
                            .weights
                            .get(&key)
                            .and_then(|l| {
                                l.iter()
                                    .find(|p| p.buffer == ob && p.bytes == bytes)
                                    .map(|p| p.offset)
                            })
                            .ok_or(Error::Inconsistent)?;
                        copy_span(&self.all[ob], src_off, &mut fresh, dst_off, bytes)?;
                    }
                    replacements.push((ob, fresh, packed));
                }
            }
        }
        let mut extra_bufs = std::collections::HashSet::new();
        for l in extra {
            if let Some(list) = self.weights.get(&(l.weight, l.part)) {
                for p in list {
                    if p.bytes == l.bytes() {
                        extra_bufs.insert(p.buffer);
                    }
                }
            }
        }
        for l in extra {
            let in_base = base
                .weights
                .iter()
                .any(|b| b.weight == l.weight && b.part == l.part && b.bytes() == l.bytes());
            if !in_base && let Some(list) = self.weights.get_mut(&(l.weight, l.part)) {
                list.retain(|p| p.bytes != l.bytes());
                self.var_weights.remove(&(l.weight, l.part, l.bytes()));
                self.var_est.remove(&(l.weight, l.part, l.bytes()));
            }
        }
        self.weights.retain(|_, list| !list.is_empty());
        if !self.weights_loaded {
            // Unloaded arenas drop directly before base rebinds.
            if !drop_obs.is_empty() {
                self.drop_weight_bufs(&drop_obs);
            }
        } else {
            for (ob, fresh, packed) in replacements {
                let new_id = self.all.len();
                self.all.push(fresh);
                self.generation += 1;
                for (key, dst_off, bytes) in packed {
                    if let Some(list) = self.weights.get_mut(&key) {
                        for p in list.iter_mut() {
                            if p.buffer == ob && p.bytes == bytes {
                                *p = Place {
                                    buffer: new_id,
                                    offset: dst_off,
                                    bytes,
                                };
                            }
                        }
                    }
                }
            }
        }
        // Drop duplicate base placements left in staged-only extra arenas.
        for list in self.weights.values_mut() {
            let clean: std::collections::HashSet<usize> = list
                .iter()
                .filter(|p| !extra_bufs.contains(&p.buffer))
                .map(|p| p.bytes)
                .collect();
            if !clean.is_empty() {
                list.retain(|p| !extra_bufs.contains(&p.buffer) || !clean.contains(&p.bytes));
            }
        }
        self.bound.clear();
        self.compact(retired);
        Ok(())
    }
}
