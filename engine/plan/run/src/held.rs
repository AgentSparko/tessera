//! Buffers a runner keeps across plans.

use crate::Error;
use std::borrow::Cow;
use std::collections::HashMap;
use tessera_lower::{Loaded, Plan, Slot};
use tessera_mem::{Buffer, View, ViewMut};

mod stage;
pub use stage::check_repack_alloc;

/// Bytes a buffer holds at least, as zero-byte allocations fail.
const LEAST: usize = 4;

pub use crate::held_var::is_var_weight;
pub(crate) use crate::held_var::{est_var_bytes, is_var_loaded};

type WeightKey = (u32, Option<u8>);
type WeightEntries = Vec<Vec<(WeightKey, usize, usize)>>;

/// One weight or kept entry's span inside a held buffer.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct Place {
    pub(crate) buffer: usize,
    pub(crate) offset: usize,
    pub(crate) bytes: usize,
}

impl Place {
    fn new(buffer: usize, offset: usize, bytes: usize) -> Self {
        Self {
            buffer,
            offset,
            bytes,
        }
    }
}

/// Copies `len` bytes from `src` at `src_at` into `dst`.
fn copy_span(
    src: &Buffer,
    src_at: usize,
    dst: &mut Buffer,
    dst_at: usize,
    len: usize,
) -> Result<(), Error> {
    if len == 0 {
        return Ok(());
    }
    if let Some(bytes) = src.backing().mapped() {
        return Ok(dst
            .backing_mut()
            .upload(dst_at, &bytes[src_at..src_at + len])?);
    }
    const CHUNK: usize = 16 << 20;
    let chunk = len.min(CHUNK);
    let mut tmp = Vec::new();
    tmp.try_reserve_exact(chunk)
        .map_err(|_| Error::OverBudget {
            planned: chunk as u64,
            budget: 0,
        })?;
    tmp.resize(chunk, 0);
    let mut done = 0;
    while done < len {
        let take = (len - done).min(chunk);
        src.backing().download(src_at + done, &mut tmp[..take])?;
        dst.backing_mut().upload(dst_at + done, &tmp[..take])?;
        done += take;
    }
    Ok(())
}

/// The contents of a new buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Holds {
    Weights,
    Kept,
    /// Host inputs, small outputs and the page table.
    Control,
    Other,
}

/// Buffers that outlive one plan.
#[derive(Default)]
pub struct Held {
    /// Every live buffer.
    pub(crate) all: Vec<Buffer>,
    /// Each weight's places in `all`, by `(weight, part)`.
    pub(crate) weights: HashMap<WeightKey, Vec<Place>>,
    /// Exact allocated bytes for uploaded variable-size weights.
    pub(crate) var_weights: HashMap<(u32, Option<u8>, usize), usize>,
    /// Estimated allocated bytes for bound variable-size weights.
    pub(crate) var_est: HashMap<(u32, Option<u8>, usize), usize>,
    /// Descriptor byte sizes for paged weights bound via `sized`.
    pub(crate) paged_slots: HashMap<WeightKey, usize>,
    /// Each kept tensor's place in `all`, by kept index.
    pub(crate) kept: HashMap<u32, Place>,
    /// Accessible bytes of each kept `(buffer, offset)`.
    pub(crate) kept_spans: HashMap<(usize, usize), usize>,
    /// The page table, when kept rows are paged.
    pub(crate) table: Option<usize>,
    /// Zero-initialized counter buffer shared across split-K kernels.
    pub(crate) counters: Option<usize>,
    /// Grow-only scratch buffers in `all`, per zone and control flag.
    pub(crate) scratch: HashMap<(u32, bool), Vec<usize>>,
    /// Where each of the plan's buffers lies in `all`.
    pub(crate) bound: Vec<usize>,
    /// Bumped whenever `all` allocates, replaces, or compacts a buffer.
    pub(crate) generation: u64,
    /// True once any weight bytes have been uploaded into `all`.
    weights_loaded: bool,
}

impl Held {
    pub fn get(&self, slot: Slot) -> &Buffer {
        &self.all[self.bound[slot.buffer as usize]]
    }

    /// Whether any weight bytes have been uploaded into held buffers.
    pub fn weights_loaded(&self) -> bool {
        self.weights_loaded
    }

    /// Marks that weight bytes have been uploaded into held buffers.
    pub fn mark_weights_loaded(&mut self) {
        self.weights_loaded = true;
    }

    /// Current buffer-layout generation for cached-plan reuse.
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Current buffer-index mapping into `all`.
    pub fn bound_indices(&self) -> &[usize] {
        &self.bound
    }

    /// Installs a saved buffer-index mapping from the same generation.
    pub fn restore_bound(&mut self, bound: Vec<usize>) {
        self.bound = bound;
    }

    /// The plan's largest scratch buffer, and the bytes it writes.
    pub fn scratch_tail(&self, plan: &Plan) -> Option<(&Buffer, usize)> {
        let mut best: Option<(&Buffer, usize)> = None;
        for (b, &need) in plan.buffers.iter().enumerate() {
            let at = self.bound[b];
            let scratch = self
                .scratch
                .iter()
                .any(|(&(_, ctl), s)| !ctl && s.contains(&at));
            if !scratch {
                continue;
            }
            let buf = &self.all[at];
            if best.is_none_or(|(held, _)| buf.bytes() > held.bytes()) {
                best = Some((buf, need));
            }
        }
        best
    }

    /// Bytes of every live buffer.
    pub fn total(&self) -> u64 {
        self.all.iter().map(|b| b.bytes() as u64).sum()
    }

    /// Buffers bound for the active plan, in plan order.
    pub fn bound(&self) -> impl Iterator<Item = &Buffer> + '_ {
        self.bound.iter().map(|&at| &self.all[at])
    }

    /// Accessible bytes of `slot`: kept room, else `slot.bytes()`.
    pub fn span(&self, slot: Slot) -> usize {
        let Some(&buf) = self.bound.get(slot.buffer as usize) else {
            return slot.bytes();
        };
        self.kept_spans
            .get(&(buf, slot.start()))
            .copied()
            .unwrap_or_else(|| slot.bytes())
    }

    /// Marks weights loaded when `slot` targets a weight buffer.
    pub fn mark_slot_written(&mut self, slot: Slot) {
        self.mark_if_weight(self.bound[slot.buffer as usize]);
    }

    /// Marks weights loaded when `at` belongs to a weight buffer.
    fn mark_if_weight(&mut self, at: usize) {
        if !self.weights_loaded && self.weights.values().flatten().any(|p| p.buffer == at) {
            self.weights_loaded = true;
        }
    }

    /// Disjoint byte slices `(buffer, start, len)` for the host.
    pub fn mapped_mut(&mut self, slices: &[(u32, usize, usize)]) -> Vec<&mut [u8]> {
        let mut by_buf: Vec<Vec<(usize, usize, usize)>> = vec![Vec::new(); self.all.len()];
        for (i, &(buf, start, len)) in slices.iter().enumerate() {
            let at = self.bound[buf as usize];
            self.mark_if_weight(at);
            by_buf[at].push((i, start, start + len));
        }
        let mut out: Vec<Option<&mut [u8]>> = (0..slices.len()).map(|_| None).collect();
        for (at, (buffer, reqs)) in self.all.iter_mut().zip(&mut by_buf).enumerate() {
            if reqs.is_empty() {
                continue;
            }
            reqs.sort_unstable_by_key(|&(_, start, _)| start);
            let mut rest = buffer.backing_mut().mapped_mut().expect("host memory");
            let mut cursor = 0usize;
            for &(i, start, end) in reqs.iter() {
                assert!(start >= cursor, "overlapping slices in buffer {at}");
                let (_, tail) = rest.split_at_mut(start - cursor);
                let (slice, after) = tail.split_at_mut(end - start);
                out[i] = Some(slice);
                rest = after;
                cursor = end;
            }
        }
        out.into_iter().map(|o| o.expect("host memory")).collect()
    }

    /// Underlying `(buffer_index, byte_offset, byte_len)` for `slot`.
    pub fn slot_id(&self, slot: Slot) -> (usize, usize, usize) {
        (self.bound[slot.buffer as usize], slot.start(), slot.bytes())
    }

    pub fn view(&self, slot: Slot) -> View<'_> {
        self.get(slot)
            .view(slot.start(), slot.form.dtype(), vec![slot.len])
    }

    /// Raw packed bytes of `slot`, copied onto the host.
    pub fn bytes(&self, slot: Slot) -> Result<Vec<u8>, Error> {
        let start = slot.start();
        let backing = self.get(slot).backing();
        let len = slot.bytes().min(backing.bytes().saturating_sub(start));
        if let Some(all) = backing.mapped() {
            return Ok(all[start..start + len].to_vec());
        }
        let mut out = vec![0u8; len];
        backing.download(start, &mut out)?;
        Ok(out)
    }

    /// Reads `count` little-endian `u32` values from `slot`'s start.
    pub fn read_u32s(&self, slot: Slot, count: usize) -> Result<Vec<u32>, Error> {
        let len = count * 4;
        assert!(len <= slot.bytes(), "read_u32s past slot");
        let start = slot.start();
        let backing = self.get(slot).backing();
        let raw = if let Some(all) = backing.mapped() {
            all[start..start + len].to_vec()
        } else {
            let mut out = vec![0u8; len];
            backing.download(start, &mut out)?;
            out
        };
        Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect())
    }

    /// `bytes`, packed in the form, into the slot.
    pub fn upload(&mut self, slot: Slot, bytes: &[u8]) -> Result<(), Error> {
        self.upload_at(slot, 0, bytes)
    }

    /// `bytes` into `slot` starting at byte `offset`.
    pub fn upload_at(&mut self, slot: Slot, offset: usize, bytes: &[u8]) -> Result<(), Error> {
        let span = self.span(slot);
        let ok = offset <= span && bytes.len() <= span - offset;
        assert!(ok, "upload_at past slot");
        let at = self.bound[slot.buffer as usize];
        self.mark_if_weight(at);
        let back = self.all[at].backing_mut();
        Ok(back.upload(slot.start() + offset, bytes)?)
    }

    /// Reads raw bytes from `slot` starting `offset` bytes in.
    pub fn download(&self, slot: Slot, offset: usize, dst: &mut [u8]) -> Result<(), Error> {
        let start = slot.start() + offset;
        let backing = self.get(slot).backing();
        if let Some(all) = backing.mapped() {
            dst.copy_from_slice(&all[start..start + dst.len()]);
            return Ok(());
        }
        Ok(backing.download(start, dst)?)
    }

    /// Paged kept-slot metadata `(index, width, bytes, form)` for `plan`.
    pub fn kept_page_meta(
        plan: &Plan,
        page: usize,
    ) -> Option<Vec<(u32, u32, usize, &'static str)>> {
        plan.table?;
        Some(
            plan.kept
                .iter()
                .zip(&plan.kept_info)
                .filter(|(_, i)| i.context > 1 && i.page_rows as usize == page)
                .map(|(&(id, s), i)| {
                    (
                        id,
                        i.width,
                        s.form.bytes(page * i.width as usize),
                        s.form.name(),
                    )
                })
                .collect(),
        )
    }

    fn page_spans(
        &self,
        plan: &Plan,
        phys: u32,
        page: usize,
    ) -> Option<Vec<(Slot, usize, usize, usize)>> {
        let (mut out, mut at) = (Vec::new(), 0usize);
        for (&(_, slot), info) in plan.kept.iter().zip(&plan.kept_info) {
            if info.context <= 1 || info.page_rows as usize != page {
                continue;
            }
            let elems = page * info.width as usize;
            let (off, len) = (
                slot.form.offset(phys as usize * elems),
                slot.form.bytes(elems),
            );
            if off + len > self.span(slot) {
                return None;
            }
            out.push((slot, off, at, len));
            at += len;
        }
        Some(out)
    }

    /// Downloads one physical KV page across all paged kept tensors.
    pub fn download_page(
        &self,
        plan: &Plan,
        phys: u32,
        page: usize,
        dst: &mut [u8],
    ) -> Result<bool, Error> {
        let Some(spans) = self.page_spans(plan, phys, page) else {
            return Ok(false);
        };
        for (slot, off, at, len) in spans {
            self.download(slot, off, &mut dst[at..at + len])?;
        }
        Ok(true)
    }

    /// Uploads one physical KV page across all paged kept tensors.
    pub fn upload_page(
        &mut self,
        plan: &Plan,
        phys: u32,
        page: usize,
        src: &[u8],
    ) -> Result<bool, Error> {
        let Some(spans) = self.page_spans(plan, phys, page) else {
            return Ok(false);
        };
        for (slot, off, at, len) in spans {
            self.upload_at(slot, off, &src[at..at + len])?;
        }
        Ok(true)
    }

    /// The slot's bytes in place, when the host addresses them.
    pub fn mapped_slot(&mut self, slot: Slot) -> Option<&mut [u8]> {
        let (at, span) = (self.bound[slot.buffer as usize], self.span(slot));
        self.mark_if_weight(at);
        self.all[at]
            .backing_mut()
            .mapped_mut()?
            .get_mut(slot.start()..slot.start() + span)
    }

    pub fn view_mut(&mut self, slot: Slot) -> ViewMut<'_> {
        let at = self.bound[slot.buffer as usize];
        self.mark_if_weight(at);
        self.all[at].view_mut(slot.start(), slot.form.dtype(), vec![slot.len])
    }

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
        for (&b, entries) in &by_buf {
            let zone = plan.zone(b);
            let first = (entries[0].weight, entries[0].part);
            let Some(places) = self.weights.get(&first) else {
                continue;
            };
            let hit = places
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
                .min_by_key(|&(changed, bytes, _)| (changed, bytes));
            if let Some((true, buf_bytes, moved)) = hit {
                sizes.insert(b, buf_bytes);
                for (old_off, new_off) in moved {
                    remap.insert((b, old_off), (b, new_off));
                }
            }
        }
        if sizes.is_empty() && remap.is_empty() {
            return Cow::Borrowed(plan);
        }
        let mut out = plan.clone();
        for (&b, &bytes) in &sizes {
            out.buffers[b as usize] = bytes;
        }
        for l in &mut out.weights {
            if let Some(&(_, off)) = remap.get(&(l.slot.buffer, l.slot.offset)) {
                l.slot.offset = off;
            }
        }
        remap_reads(&mut out, &remap);
        Cow::Owned(out)
    }

    /// Uploads `bytes` to every matching held place of `(weight, part)`.
    pub fn upload_held(
        &mut self,
        weight: u32,
        part: Option<u8>,
        slot_bytes: usize,
        bytes: &[u8],
    ) -> Result<(), Error> {
        self.weights_loaded = true;
        let Some(places) = self.weights.get(&(weight, part)) else {
            return Ok(());
        };
        let targets: Vec<Place> = places
            .iter()
            .copied()
            .filter(|p| p.bytes == slot_bytes && bytes.len() <= p.bytes)
            .collect();
        for p in targets {
            let buf_bytes = self.all[p.buffer].bytes();
            assert!(
                p.offset
                    .checked_add(bytes.len())
                    .is_some_and(|e| e <= buf_bytes),
                "upload_held past buffer"
            );
            self.all[p.buffer].backing_mut().upload(p.offset, bytes)?;
        }
        Ok(())
    }

    /// Binds `plan`'s buffers. Returns true if any buffer dropped.
    pub fn bind(
        &mut self,
        plan: &Plan,
        alloc: impl FnMut(u32, usize, Holds) -> Result<Buffer, Error>,
    ) -> Result<bool, Error> {
        let mut retired = Vec::new();
        let replaced = self.bind_sized(plan, |_, _| None, &mut retired, alloc)?;
        Ok(replaced || !retired.is_empty())
    }

    /// As `bind`, appending retired buffers for caller-deferred drop.
    pub fn bind_sized(
        &mut self,
        plan: &Plan,
        sized: impl Fn(u32, Option<u8>) -> Option<usize>,
        retired: &mut Vec<Buffer>,
        mut alloc: impl FnMut(u32, usize, Holds) -> Result<Buffer, Error>,
    ) -> Result<bool, Error> {
        let count = plan.buffers.len();
        let (weights, var_only) = weight_entries(plan, |l| {
            let custom = sized(l.weight, l.part);
            if let Some(desc) = custom {
                self.paged_slots.insert((l.weight, l.part), desc);
            }
            let bytes = custom.unwrap_or_else(|| l.bytes());
            if is_var_loaded(l) {
                self.var_est
                    .insert((l.weight, l.part, bytes), est_var_bytes(l.slot));
            }
            bytes
        });
        let mut kept: Vec<Vec<(u32, usize)>> = vec![Vec::new(); count];
        for &(index, slot) in &plan.kept {
            kept[slot.buffer as usize].push((index, slot.start()));
        }
        let mut dropped_scr = false;
        for &(index, _) in &plan.kept {
            if index & tessera_lower::QSA_SCREEN_TAG == 0 {
                let scr = tessera_lower::qsa_screen_kept(index);
                if !plan.kept.iter().any(|&(id, _)| id == scr) && self.kept.remove(&scr).is_some() {
                    dropped_scr = true;
                }
            }
        }
        if dropped_scr {
            self.generation = self.generation.wrapping_add(1);
        }
        let mut bound = Vec::with_capacity(count);
        let mut seen: HashMap<(u32, bool), usize> = HashMap::new();
        let mut replaced = dropped_scr;
        for (b, &bytes) in plan.buffers.iter().enumerate() {
            let zone = plan.zone(b as u32);
            let control = is_control(plan, b);
            let is_table = plan.table.is_some_and(|s| s.buffer as usize == b);
            let is_counters = plan.counters.is_some_and(|s| s.buffer as usize == b);
            let at = if !weights[b].is_empty() {
                let lazy = self.lazy_var(var_only[b], &weights[b]);
                self.bind_weights(zone, bytes, &weights[b], lazy, &mut alloc)?
            } else if !kept[b].is_empty() {
                let entries = kept_spans(&mut kept[b], bytes);
                self.bind_kept(zone, bytes, &entries, &mut alloc, &mut replaced)?
            } else if is_table {
                self.bind_table(zone, bytes, &mut alloc)?
            } else if is_counters {
                self.bind_counters(zone, bytes, &mut alloc, retired)?
            } else {
                let slot = seen.entry((zone, control)).or_insert(0);
                let idx = *slot;
                *slot += 1;
                self.bind_scratch((zone, control), idx, bytes, &mut alloc, retired)?
            };
            bound.push(at);
        }
        self.bound = bound;
        self.compact(retired);
        self.kept_spans.clear();
        for p in self.kept.values() {
            self.kept_spans.insert((p.buffer, p.offset), p.bytes);
        }
        for list in self.weights.values() {
            for p in list {
                let avail = self.all[p.buffer].bytes().saturating_sub(p.offset);
                self.kept_spans
                    .insert((p.buffer, p.offset), p.bytes.min(avail));
            }
        }
        Ok(replaced)
    }

    /// Whether a lone whole variable-size weight waits for its upload.
    fn lazy_var(&self, var_only: bool, entries: &[(WeightKey, usize, usize)]) -> bool {
        let ((weight, part), _, bytes) = entries[0];
        var_only && entries.len() == 1 && !self.var_weights.contains_key(&(weight, part, bytes))
    }

    /// Whether `plan` grows a large scratch slot past 256 MiB.
    pub fn grows_large_scratch(&self, plan: &Plan) -> bool {
        let special = special_buffers(plan);
        let mut seen: HashMap<(u32, bool), usize> = HashMap::new();
        for (b, &bytes) in plan.buffers.iter().enumerate() {
            if special[b] {
                continue;
            }
            if let Some(at) = self.next_scratch(&mut seen, plan, b)
                && bytes > SCRATCH_STEP_AT
                && self.all[at].bytes() < bytes
            {
                return true;
            }
        }
        false
    }

    /// Retires held scratch buffers before allocating larger replacements.
    pub fn drop_scratch(&mut self, retired: &mut Vec<Buffer>) {
        if self.scratch.is_empty() {
            return;
        }
        self.scratch.clear();
        self.bound.clear();
        self.compact(retired);
    }

    /// Reuses a scratch or control buffer, growing in place.
    fn bind_scratch(
        &mut self,
        (zone, control): (u32, bool),
        slot: usize,
        bytes: usize,
        alloc: &mut impl FnMut(u32, usize, Holds) -> Result<Buffer, Error>,
        retired: &mut Vec<Buffer>,
    ) -> Result<usize, Error> {
        let holds = if control {
            Holds::Control
        } else {
            Holds::Other
        };
        let slots = self.scratch.entry((zone, control)).or_default();
        if let Some(&at) = slots.get(slot) {
            if self.all[at].bytes() >= bytes {
                return Ok(at);
            }
            // Scratch grows in steps, so a growing context reuses it.
            let want = scratch_size(bytes);
            let fresh = alloc(zone, want, holds)?;
            retired.push(std::mem::replace(&mut self.all[at], fresh));
            self.generation = self.generation.wrapping_add(1);
            return Ok(at);
        }
        let want = scratch_size(bytes);
        let at = self.all.len();
        self.all.push(alloc(zone, want, holds)?);
        self.generation = self.generation.wrapping_add(1);
        slots.push(at);
        Ok(at)
    }

    /// Moves unreferenced buffers in `all` into `retired`.
    pub fn compact(&mut self, retired: &mut Vec<Buffer>) {
        let mut keep = vec![false; self.all.len()];
        for places in self.weights.values() {
            for p in places {
                keep[p.buffer] = true;
            }
        }
        for p in self.kept.values() {
            keep[p.buffer] = true;
        }
        if let Some(at) = self.table {
            keep[at] = true;
        }
        if let Some(at) = self.counters {
            keep[at] = true;
        }
        for slots in self.scratch.values() {
            for &at in slots {
                keep[at] = true;
            }
        }
        for &at in &self.bound {
            keep[at] = true;
        }
        if keep.iter().all(|&k| k) {
            return;
        }
        self.generation = self.generation.wrapping_add(1);
        let old = std::mem::take(&mut self.all);
        let mut remap = vec![0usize; old.len()];
        for (at, buf) in old.into_iter().enumerate() {
            if keep[at] {
                remap[at] = self.all.len();
                self.all.push(buf);
            } else {
                retired.push(buf);
            }
        }
        for places in self.weights.values_mut() {
            for p in places {
                p.buffer = remap[p.buffer];
            }
        }
        for p in self.kept.values_mut() {
            p.buffer = remap[p.buffer];
        }
        if let Some(at) = &mut self.table {
            *at = remap[*at];
        }
        if let Some(at) = &mut self.counters {
            *at = remap[*at];
        }
        for slots in self.scratch.values_mut() {
            for at in slots {
                *at = remap[*at];
            }
        }
        for at in &mut self.bound {
            *at = remap[*at];
        }
    }

    /// Held weight arena matching `zone`, `need`, and `entries`.
    pub(crate) fn match_weight_buf(
        &self,
        zone: u32,
        need: usize,
        entries: &[(WeightKey, usize, usize)],
    ) -> Option<usize> {
        self.weights.get(&entries[0].0)?.iter().find_map(|p| {
            let buf = &self.all[p.buffer];
            if buf.zone != zone || buf.bytes() < need {
                return None;
            }
            let matches = entries.iter().all(|&(key, offset, bytes)| {
                let want = Place::new(p.buffer, offset, bytes);
                self.weights
                    .get(&key)
                    .is_some_and(|list| list.contains(&want))
            });
            matches.then_some(p.buffer)
        })
    }

    /// Reuses a matching weight arena, else allocates and copies.
    fn bind_weights(
        &mut self,
        zone: u32,
        plan_bytes: usize,
        entries: &[(WeightKey, usize, usize)],
        lazy: bool,
        alloc: &mut impl FnMut(u32, usize, Holds) -> Result<Buffer, Error>,
    ) -> Result<usize, Error> {
        let need = if lazy { LEAST } else { plan_bytes.max(LEAST) };
        if let Some(at) = self.match_weight_buf(zone, need, entries) {
            return Ok(at);
        }
        let mut buf = alloc(zone, need, Holds::Weights)?;
        for &(key, offset, bytes) in entries {
            let found = self
                .weights
                .get(&key)
                .and_then(|list| list.iter().find(|p| p.bytes == bytes))
                .copied();
            if let Some(src) = found {
                let avail = self.all[src.buffer].bytes().saturating_sub(src.offset);
                let len = bytes.min(avail).min(buf.bytes().saturating_sub(offset));
                copy_span(&self.all[src.buffer], src.offset, &mut buf, offset, len)?;
            }
        }
        let at = self.all.len();
        self.all.push(buf);
        self.generation = self.generation.wrapping_add(1);
        for &(key, offset, bytes) in entries {
            let list = self.weights.entry(key).or_default();
            let place = Place::new(at, offset, bytes);
            if !list.contains(&place) {
                list.push(place);
            }
        }
        Ok(at)
    }

    /// Held kept arena in `zone` with `need` bytes and `entries`.
    pub(crate) fn match_kept_buf(
        &self,
        zone: u32,
        need: usize,
        entries: &[(u32, usize, usize)],
    ) -> Option<usize> {
        let first = self.kept.get(&entries[0].0)?;
        let buf = &self.all[first.buffer];
        let same = |&(index, offset, bytes): &(u32, usize, usize)| {
            self.kept.get(&index) == Some(&Place::new(first.buffer, offset, bytes))
        };
        let fits = buf.zone == zone && buf.bytes() >= need && entries.iter().all(same);
        fits.then_some(first.buffer)
    }

    /// Dedicated kept buffer that `bind_kept` replaces rather than reuses.
    fn dedicated_kept(&self, entries: &[(u32, usize, usize)]) -> Option<Place> {
        let old = (entries.len() == 1)
            .then(|| self.kept.get(&entries[0].0).copied())
            .flatten()?;
        let lone = self
            .kept
            .values()
            .filter(|p| p.buffer == old.buffer)
            .count()
            == 1;
        lone.then_some(old)
    }

    /// Dedicated kept buffers that `bind_sized` will replace.
    pub fn replaced_kept(&self, plan: &Plan) -> Vec<&Buffer> {
        let mut kept: Vec<Vec<(u32, usize)>> = vec![Vec::new(); plan.buffers.len()];
        for &(index, slot) in &plan.kept {
            kept[slot.buffer as usize].push((index, slot.start()));
        }
        let mut out = Vec::new();
        for (b, &bytes) in plan.buffers.iter().enumerate() {
            if kept[b].is_empty() {
                continue;
            }
            let zone = plan.zone(b as u32);
            let entries = kept_spans(&mut kept[b], bytes);
            let need = bytes.max(LEAST);
            if self.match_kept_buf(zone, need, &entries).is_none()
                && let Some(old) = self.dedicated_kept(&entries)
            {
                out.push(&self.all[old.buffer]);
            }
        }
        out
    }

    /// Reuses a matching kept arena, else copies live bytes.
    fn bind_kept(
        &mut self,
        zone: u32,
        plan_bytes: usize,
        entries: &[(u32, usize, usize)],
        alloc: &mut impl FnMut(u32, usize, Holds) -> Result<Buffer, Error>,
        replaced: &mut bool,
    ) -> Result<usize, Error> {
        let need = plan_bytes.max(LEAST);
        if let Some(at) = self.match_kept_buf(zone, need, entries) {
            return Ok(at);
        }
        let mut buf = alloc(zone, need, Holds::Kept)?;
        for &(index, offset, bytes) in entries {
            if let Some(old) = self.kept.get(&index).copied() {
                let len = old.bytes.min(bytes);
                copy_span(&self.all[old.buffer], old.offset, &mut buf, offset, len)?;
            }
        }
        // Replace dedicated mapped buffers in place to avoid peak spikes.
        let at = match self
            .dedicated_kept(entries)
            .filter(|old| self.all[old.buffer].backing().mapped().is_some())
        {
            Some(old) => {
                self.all[old.buffer] = buf;
                *replaced = true;
                old.buffer
            }
            None => {
                self.all.push(buf);
                self.all.len() - 1
            }
        };
        self.generation = self.generation.wrapping_add(1);
        for &(index, offset, bytes) in entries {
            self.kept.insert(index, Place::new(at, offset, bytes));
        }
        Ok(at)
    }

    /// Reuses the page table buffer when its size matches.
    fn bind_table(
        &mut self,
        zone: u32,
        plan_bytes: usize,
        alloc: &mut impl FnMut(u32, usize, Holds) -> Result<Buffer, Error>,
    ) -> Result<usize, Error> {
        let need = plan_bytes.max(LEAST);
        if let Some(at) = self.table
            && self.all[at].zone == zone
            && self.all[at].bytes() == need
        {
            return Ok(at);
        }
        let at = self.all.len();
        self.all.push(alloc(zone, need, Holds::Control)?);
        self.generation = self.generation.wrapping_add(1);
        self.table = Some(at);
        Ok(at)
    }

    /// Reuses the zeroed counter buffer, growing on demand.
    fn bind_counters(
        &mut self,
        zone: u32,
        plan_bytes: usize,
        alloc: &mut impl FnMut(u32, usize, Holds) -> Result<Buffer, Error>,
        retired: &mut Vec<Buffer>,
    ) -> Result<usize, Error> {
        let need = plan_bytes.max(LEAST);
        if let Some(at) = self.counters
            && self.all[at].zone == zone
            && self.all[at].bytes() >= need
        {
            return Ok(at);
        }
        let want = need.next_power_of_two();
        let fresh = alloc(zone, want, Holds::Other)?;
        self.generation = self.generation.wrapping_add(1);
        if let Some(at) = self.counters {
            retired.push(std::mem::replace(&mut self.all[at], fresh));
            return Ok(at);
        }
        let at = self.all.len();
        self.all.push(fresh);
        self.counters = Some(at);
        Ok(at)
    }
}

const SCRATCH_STEP_AT: usize = 256 << 20;

/// Groups `plan`'s weight entries by buffer index.
fn plan_weight_entries(plan: &Plan) -> WeightEntries {
    weight_entries(plan, |l| l.bytes()).0
}

/// Per-buffer weight entries, and whether only var weights fill it.
pub(crate) fn weight_entries(
    plan: &Plan,
    mut bytes: impl FnMut(&Loaded) -> usize,
) -> (WeightEntries, Vec<bool>) {
    let count = plan.buffers.len();
    let (mut weights, mut var_only) = (vec![Vec::new(); count], vec![false; count]);
    for l in &plan.weights {
        let (b, is_var) = (l.slot.buffer as usize, is_var_loaded(l));
        if weights[b].is_empty() || !is_var {
            var_only[b] = is_var;
        }
        weights[b].push(((l.weight, l.part), l.slot.start(), bytes(l)));
    }
    (weights, var_only)
}

/// Buffers of `plan` for weights, kept rows, table or counters.
pub(crate) fn special_buffers(plan: &Plan) -> Vec<bool> {
    let mut special = vec![false; plan.buffers.len()];
    let kept = plan.kept.iter().map(|&(_, s)| s);
    let slots = plan.weights.iter().map(|l| l.slot).chain(kept);
    for s in slots.chain(plan.table).chain(plan.counters) {
        special[s.buffer as usize] = true;
    }
    special
}

/// Moves step reads and outputs as `remap` says.
pub(crate) fn remap_reads(plan: &mut Plan, remap: &HashMap<(u32, usize), (u32, usize)>) {
    let reads = plan.steps.iter_mut().flat_map(|s| &mut s.reads);
    for slot in reads.chain(plan.outputs.iter_mut().map(|o| &mut o.slot)) {
        if let Some(&(buffer, offset)) = remap.get(&(slot.buffer, slot.offset)) {
            (slot.buffer, slot.offset) = (buffer, offset);
        }
    }
}

/// Whether plan buffer `b` holds host inputs.
pub(crate) fn is_control(plan: &Plan, b: usize) -> bool {
    plan.inputs.iter().any(|s| s.buffer as usize == b)
}

/// Rounds scratch bytes past 256 MiB in 64 MiB steps.
pub(crate) fn scratch_size(bytes: usize) -> usize {
    const STEP: usize = 64 << 20;
    let need = bytes.max(LEAST);
    if need <= SCRATCH_STEP_AT {
        need.next_power_of_two()
    } else {
        need.next_multiple_of(STEP)
    }
}

/// Computes each kept entry's byte span within its arena.
pub(crate) fn kept_spans(items: &mut [(u32, usize)], total: usize) -> Vec<(u32, usize, usize)> {
    items.sort_unstable_by_key(|&(_, offset)| offset);
    (0..items.len())
        .map(|i| {
            let (index, offset) = items[i];
            let end = items.get(i + 1).map_or(total, |x| x.1);
            (index, offset, end - offset)
        })
        .collect()
}
