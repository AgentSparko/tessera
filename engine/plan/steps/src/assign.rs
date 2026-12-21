//! Packs values into contiguous arenas, for one op order.

use crate::form::Load;
use crate::hazard::{COMM_LANE, overlaps};
use crate::selected::{Home, Selected, Val, qsa_kept_order};
use crate::{KeptInfo, KernelRef, Loaded, Output, Plan, Share, Slot, Step, pack_shape};
use crate::{Scratch, slot_span as span};
use std::collections::{BTreeMap, HashMap};
use tessera_graph::DType;

/// Makes the kernel that copies one form into another.
pub type CopyKernel = fn(&'static dyn Load, &'static dyn Load) -> KernelRef;

/// A last use that never comes: weights, inputs and outputs.
const FOREVER: usize = usize::MAX;

struct Buffers<'a> {
    s: &'a Selected,
    plan: Plan,
    slots: Vec<Option<Slot>>,
    /// Per value: the position of its last reader.
    last: Vec<usize>,
    /// Per value: the position of its last writer.
    last_write: Vec<usize>,
    /// Execution lane for each step in `order`.
    lanes: Vec<u8>,
    /// Temp values freed at a later join step.
    deferred: Vec<Vec<Val>>,
    /// One scratch arena per zone, made on first use.
    scratch: BTreeMap<u32, Scratch>,
    /// Defer scratch frees across concurrent wave steps.
    waves: bool,
    /// Buffer indices holding kept state.
    kept_bufs: Vec<bool>,
    /// First step index in the active concurrent wave.
    wave_start: usize,
    /// Scratch slots freed by steps in the active wave.
    wave_freed: Vec<Slot>,
    /// Skip step construction and compute only peak scratch bytes.
    scratch_only: bool,
    /// `(zone, write_bytes, spare_bytes)` for commits in `scratch_only` mode.
    commit_sizes: Vec<(u32, usize, Option<usize>)>,
    /// Largest single arena in bytes, if the backend caps it.
    max_buffer: Option<usize>,
    copy: CopyKernel,
}

/// Packing choices: wave reuse, router lane and arena cap.
#[derive(Clone, Copy, Debug, Default)]
pub struct Packing {
    /// Defer scratch reuse across wave steps.
    pub waves: bool,
    /// Move the MoE router to its side lane.
    pub side: bool,
    /// Split arenas above this many bytes.
    pub max_buf: Option<u64>,
}

/// Exact `assign(..).scratch()` bytes without building steps.
pub fn scratch_bytes(s: &Selected, order: &[usize]) -> usize {
    let copy: CopyKernel = |_, _| unreachable!("scratch-only packing emits no copies");
    assign_with(s, order, Packing::default(), true, copy).scratch()
}

/// Packs `s` in `order` as `how` says, copying with `copy`.
pub fn assign(s: &Selected, order: &[usize], how: Packing, copy: CopyKernel) -> Plan {
    assign_with(s, order, how, false, copy)
}

fn assign_with(
    s: &Selected,
    order: &[usize],
    how: Packing,
    scratch_only: bool,
    copy: CopyKernel,
) -> Plan {
    let Packing {
        waves,
        side,
        max_buf,
    } = how;
    let nvals = s.values.len();
    let (mut last, mut last_write) = (vec![0usize; nvals], vec![0usize; nvals]);
    for (at, &i) in order.iter().enumerate() {
        let op = &s.ops[i];
        for &v in &op.reads {
            last[s.base_val(v).0 as usize] = at;
        }
        for &v in std::iter::once(&op.write).chain(&op.also) {
            last_write[s.base_val(v).0 as usize] = at;
        }
    }
    // Keep overlapped comm inputs live until compute joins.
    let mut lanes = vec![0u8; order.len()];
    let mut extended = vec![false; nvals];
    for (at, &i) in order.iter().enumerate() {
        let op = &s.ops[i];
        if !op.kernel.crosses() {
            continue;
        }
        let join = order[at + 1..]
            .iter()
            .enumerate()
            .find_map(|(d, &j)| {
                let later = &s.ops[j];
                let reads_out = std::iter::once(op.write)
                    .chain(op.also.iter().copied())
                    .any(|w| later.reads.iter().any(|r| s.base_val(*r) == s.base_val(w)));
                (!later.kernel.crosses() && reads_out).then_some(at + 1 + d)
            })
            .unwrap_or(FOREVER);
        let end = join.min(order.len());
        if !order[at + 1..end]
            .iter()
            .any(|&j| !s.ops[j].kernel.crosses())
        {
            continue;
        }
        lanes[at] = COMM_LANE;
        for &v in &op.reads {
            let bv = s.base_val(v).0 as usize;
            if join > last[bv] {
                last[bv] = join;
                extended[bv] = true;
            }
        }
    }
    // Side steps keep what they touch until lane zero joins.
    let moved = match side {
        true => router_steps(s, order, &lanes),
        false => Vec::new(),
    };
    for (moved, join) in moved {
        for at in moved {
            lanes[at] = SIDE_LANE;
            let op = &s.ops[order[at]];
            for &v in op.reads.iter().chain([&op.write]).chain(&op.also) {
                let bv = s.base_val(v).0 as usize;
                if join > last[bv] {
                    last[bv] = join;
                    extended[bv] = true;
                }
            }
        }
    }
    for (v, value) in s.values.iter().enumerate() {
        if value.home != Home::Temp {
            last[v] = FOREVER;
        }
    }
    for &(v, _) in &s.outputs {
        last[s.base_val(v).0 as usize] = FOREVER;
    }
    // A commit reads its step's inputs again.
    for op in s.ops.iter().filter(|op| op.kernel.commit().is_some()) {
        for &v in &op.reads {
            last[s.base_val(v).0 as usize] = FOREVER;
        }
    }
    let mut deferred = vec![Vec::new(); order.len()];
    for (v, &end) in last.iter().enumerate() {
        let val = Val(v as u32);
        if extended[v]
            && end < order.len()
            && s.values[v].home == Home::Temp
            && !s.ops[order[end]]
                .reads
                .iter()
                .any(|r| s.base_val(*r) == val)
        {
            deferred[end].push(val);
        }
    }
    let plan = Plan {
        id: if scratch_only { 0 } else { Plan::fresh() },
        ranks: s.ranks,
        rank: s.rank,
        ..Plan::default()
    };
    let max_buffer =
        max_buf.and_then(|n| (n > 0).then(|| usize::try_from(n).unwrap_or(usize::MAX)));
    let mut b = Buffers {
        s,
        plan,
        slots: vec![None; nvals],
        last,
        last_write,
        lanes,
        deferred,
        scratch: BTreeMap::new(),
        waves,
        kept_bufs: Vec::new(),
        wave_start: 0,
        wave_freed: Vec::new(),
        scratch_only,
        commit_sizes: Vec::new(),
        max_buffer,
        copy,
    };
    if scratch_only {
        for (v, val) in s.values.iter().enumerate() {
            if matches!(
                val.home,
                Home::Weight(_) | Home::Part(..) | Home::Kept { .. }
            ) {
                b.slots[v] = Some(val.slot(u32::MAX, 0));
            }
        }
    } else {
        b.pack_weights();
        b.pack_kept();
        if s.counters > 0 {
            let buf = b.buffer(s.counters * 4, 0);
            b.plan.counters = Some(Slot::floats(buf, s.counters));
        }
        b.kept_bufs.resize(b.plan.buffers.len(), false);
        for (_, slot) in &b.plan.kept {
            b.kept_bufs[slot.buffer as usize] = true;
        }
    }
    b.pack_control();
    // Layer-boundary slicing only runs on single-rank plans.
    let track_live = !scratch_only && s.ranks <= 1;
    let mut defined = if track_live {
        let mut d = vec![false; s.values.len()];
        for &v in &s.inputs {
            d[s.base_val(v).0 as usize] = true;
        }
        d
    } else {
        Vec::new()
    };
    let mut prev_layer: Option<&str> = None;
    let mut strip_layer: Option<&str> = None;
    for (at, &i) in order.iter().enumerate() {
        if track_live {
            let cur_layer = Step::layer_tag(s.ops[i].site.as_deref());
            if s.strip_interior.get(i).copied().unwrap_or(false) {
                if cur_layer.is_some() && cur_layer != prev_layer {
                    strip_layer = cur_layer;
                }
            } else {
                let prev = prev_layer.or(strip_layer);
                let eff = cur_layer.or(strip_layer);
                if let (Some(a), Some(c)) = (prev, eff)
                    && a != c
                {
                    b.record_layer_live(at, &defined);
                }
                if eff.is_some() {
                    prev_layer = eff;
                }
                strip_layer = None;
            }
        }
        b.step(at, i);
        if track_live {
            defined[s.base_val(s.ops[i].write).0 as usize] = true;
            for &v in &s.ops[i].also {
                defined[s.base_val(v).0 as usize] = true;
            }
        }
    }
    b.flush_wave();
    b.commits();
    if !scratch_only {
        for (v, shape) in &s.outputs {
            let (slot, shape) = (b.slot(*v), shape.clone());
            b.plan.outputs.push(Output { slot, shape });
        }
    }
    for arena in b.scratch.values() {
        b.plan.buffers[arena.buffer as usize] = arena.size;
    }
    b.plan
}

impl Buffers<'_> {
    fn buffer(&mut self, bytes: usize, zone: u32) -> u32 {
        self.plan.buffers.push(bytes);
        self.plan.zones.push(zone);
        self.plan.buffers.len() as u32 - 1
    }

    fn slot(&self, v: Val) -> Slot {
        let val = self.s.values[v.0 as usize];
        let Home::Slice(of, skip) = val.home else {
            return self.slots[v.0 as usize].expect("written before it is read");
        };
        let mut s = self.slots[of.0 as usize].expect("base written before slice");
        (s.offset, s.len, s.dims, s.shape) = (s.at(skip), val.len, val.dims, val.shape);
        s
    }

    fn write_slot(&mut self, v: Val) -> Slot {
        let of = self.s.base_val(v);
        if self.slots[of.0 as usize].is_none() {
            self.alloc_scratch(of);
        }
        self.slot(v)
    }

    /// Places `step` bytes in `arena`, splitting past `max_buffer`.
    fn arena_slot(&mut self, arena: &mut (u32, usize), zone: u32, step: usize) -> (u32, usize) {
        if let Some(limit) = self.max_buffer
            && arena.1 > 0
            && arena.1.saturating_add(step) > limit
        {
            self.plan.buffers[arena.0 as usize] = arena.1;
            *arena = (self.buffer(0, zone), 0);
        }
        let offset = arena.1;
        arena.1 += step;
        (arena.0, offset)
    }

    /// Packs whole and sharded weights into separate arenas per zone.
    fn pack_weights(&mut self) {
        let mut items: Vec<(u32, bool, u32, Option<u8>, usize)> = Vec::new();
        for (v, value) in self.s.values.iter().enumerate() {
            let shared = value.share.is_some();
            match value.home {
                Home::Weight(w) => items.push((value.zone, shared, w, None, v)),
                Home::Part(w, p) => items.push((value.zone, shared, w, Some(p), v)),
                Home::Kept { .. } | Home::Input(_) | Home::Temp | Home::Slice(..) => {}
            }
        }
        items.sort_unstable();
        let mut arenas: BTreeMap<(u32, bool), (u32, usize)> = BTreeMap::new();
        type Key = (u32, u32, Option<u8>, &'static str, usize, Option<Share>);
        let mut seen: HashMap<Key, Slot> = HashMap::with_capacity(items.len());
        for (zone, shared, weight, part, v) in items {
            let value = self.s.values[v];
            let key: Key = (
                zone,
                weight,
                part,
                value.form.name(),
                value.len,
                value.share,
            );
            if let Some(&existing) = seen.get(&key) {
                self.slots[v] = Some(existing);
                continue;
            }
            let arena = match arenas.get_mut(&(zone, shared)) {
                Some(entry) => entry,
                None => {
                    let buf = self.buffer(0, zone);
                    arenas.entry((zone, shared)).or_insert((buf, 0))
                }
            };
            let alloc = value.bytes.unwrap_or_else(|| value.form.bytes(value.len));
            let (buffer, offset) = self.arena_slot(arena, zone, span(alloc));
            let slot = value.slot(buffer, offset);
            self.slots[v] = Some(slot);
            seen.insert(key, slot);
            self.plan.weights.push(Loaded {
                weight,
                slot,
                share: value.share,
                part,
                bytes: value.bytes,
            });
        }
        for (buffer, size) in arenas.into_values() {
            self.plan.buffers[buffer as usize] = size;
        }
    }

    /// Packs kept rows into contiguous arenas per zone.
    fn pack_kept(&mut self) {
        let mut items: Vec<(u32, u32, usize, KeptInfo, usize)> = Vec::new();
        for (v, value) in self.s.values.iter().enumerate() {
            if let Home::Kept { index, room, info } = value.home {
                items.push((value.zone, index, room, info, v));
            }
        }
        items.sort_unstable_by_key(|x| (x.0, qsa_kept_order(x.1), x.2, x.3, x.4));
        let mut arenas: BTreeMap<u32, (u32, usize)> = BTreeMap::new();
        for (zone, index, room, info, v) in items {
            let value = self.s.values[v];
            let step = span(value.form.bytes(room));
            let (buffer, offset) = if self.s.split_kept
                || (self.s.dynamic_kept && self.s.table > 0 && info.context > 1)
            {
                (self.buffer(step, zone), 0)
            } else {
                let arena = match arenas.get_mut(&zone) {
                    Some(entry) => entry,
                    None => {
                        let buf = self.buffer(0, zone);
                        arenas.entry(zone).or_insert((buf, 0))
                    }
                };
                self.arena_slot(arena, zone, step)
            };
            let slot = value.slot(buffer, offset);
            self.slots[v] = Some(slot);
            self.plan.kept.push((index, slot));
            self.plan.kept_info.push(info);
            // One table beside kept rows names every lane's pages.
            if self.s.table > 0 && self.plan.table.is_none() {
                let form = tessera_codegen::form::of(DType::U32);
                let split = self.s.index_table > 0;
                let total = self.s.table + usize::from(split) * self.s.index_table;
                let buffer = self.buffer(form.bytes(total), zone);
                let (dims, shape) = pack_shape(&[self.s.table], self.s.table);
                self.plan.table = Some(Slot {
                    buffer,
                    offset: 0,
                    len: self.s.table,
                    form,
                    dims,
                    shape,
                });
                self.plan.pool_pages = self.s.pool_pages;
                if split {
                    let (idims, ishape) = pack_shape(&[self.s.index_table], self.s.index_table);
                    self.plan.index_table = Some(Slot {
                        buffer,
                        offset: form.bytes(self.s.table),
                        len: self.s.index_table,
                        form,
                        dims: idims,
                        shape: ishape,
                    });
                    self.plan.index_pool_pages = self.s.index_pool_pages;
                }
            }
        }
        for (buffer, size) in arenas.into_values() {
            self.plan.buffers[buffer as usize] = size;
        }
    }

    /// Packs host inputs and u32 outputs per zone.
    fn pack_control(&mut self) {
        let mut arenas: BTreeMap<u32, (u32, usize)> = BTreeMap::new();
        let mut alloc = |this: &mut Self, v: Val| -> Slot {
            let value = this.s.values[v.0 as usize];
            let (buffer, cursor) = match arenas.get_mut(&value.zone) {
                Some(entry) => entry,
                None => {
                    let buf = this.buffer(0, value.zone);
                    arenas.entry(value.zone).or_insert((buf, 0))
                }
            };
            let offset = *cursor;
            *cursor += span(value.form.bytes(value.len));
            let slot = value.slot(*buffer, offset);
            this.slots[v.0 as usize] = Some(slot);
            slot
        };
        for &v in &self.s.inputs {
            let slot = alloc(self, v);
            self.plan.inputs.push(slot);
        }
        for &(v, _) in &self.s.outputs {
            let value = self.s.values[v.0 as usize];
            let plain_u32 = value.home == Home::Temp
                && value.form.dtype() == DType::U32
                && self.slots[v.0 as usize].is_none()
                && !self
                    .s
                    .ops
                    .iter()
                    .any(|op| self.s.base_val(op.write) == v && op.kernel.overwrites());
            if plain_u32 {
                alloc(self, v);
            }
        }
        for (buffer, size) in arenas.into_values() {
            self.plan.buffers[buffer as usize] = size;
        }
    }

    /// Sub-allocates `v` in its zone's scratch arena.
    fn alloc_scratch(&mut self, v: Val) -> Slot {
        let value = self.s.values[v.0 as usize];
        let (zone, bytes) = (value.zone, value.form.bytes(value.len));
        if !self.scratch.contains_key(&zone) {
            let buffer = self.buffer(0, zone);
            self.scratch.insert(zone, Scratch::new(buffer));
        }
        let arena = self.scratch.get_mut(&zone).expect("inserted above");
        let offset = arena.alloc(bytes);
        let slot = value.slot(arena.buffer, offset);
        self.slots[v.0 as usize] = Some(slot);
        slot
    }

    /// Gives each peeking step a spare, commit and promotion.
    fn commits(&mut self) {
        if self.scratch_only {
            for &(zone, wb, spare) in &self.commit_sizes {
                let arena = self.scratch.get_mut(&zone).expect("written in scratch");
                arena.alloc(wb);
                if let Some(sb) = spare {
                    arena.fresh(sb);
                }
            }
            return;
        }
        let (mut promotes, mut lane_by) = (Vec::new(), BTreeMap::<&'static str, usize>::new());
        for at in 0..self.plan.steps.len() {
            let Some(kernel) = self.plan.steps[at].kernel.commit() else {
                continue;
            };
            let mut step = self.plan.steps[at].clone();
            let state = *step.reads.last().expect("a kept state");
            let zone = self.plan.zone(step.write.buffer);
            let arena = self.scratch.get_mut(&zone).expect("written in scratch");
            step.write.offset = arena.alloc(step.write.bytes());
            step.kernel = kernel;
            let next = lane_by.len();
            let count = lane_by.entry(step.kernel.name()).or_insert(next);
            (step.lane, *count) = ((*count % 4) as u8, *count + 1);
            let head = if self.plan.steps[at].kernel.no_spare() {
                state
            } else {
                let mut spare = state;
                (spare.buffer, spare.offset) = (arena.buffer, arena.fresh(state.bytes()));
                let kept = self.plan.kept.iter().position(|(_, s)| *s == state);
                let lanes = self.plan.kept_info[kept.expect("a kept state")].slots as usize;
                let lane = |mut slot: Slot| {
                    slot.len /= lanes;
                    (slot.dims, slot.shape) = pack_shape(&[slot.len], slot.len);
                    slot
                };
                promotes.push(Step {
                    kernel: (self.copy)(spare.form, state.form),
                    reads: vec![lane(spare)],
                    write: lane(state),
                    also: Vec::new(),
                    covers: Vec::new(),
                    lane: (promotes.len() % 4) as u8,
                    ..step.clone()
                });
                spare
            };
            let is_extra = |&s: &Slot| self.is_kept_slot(s) && s != state;
            let mut also = vec![head];
            also.extend(step.reads.iter().copied().filter(is_extra));
            self.plan.steps[at].also.extend(also.iter().copied());
            also[0] = state;
            step.also = also;
            self.plan.steps.push(step);
            self.plan.commits += 1;
        }
        self.plan.promotes = promotes.len();
        self.plan.steps.extend(promotes);
    }

    fn free_scratch(&mut self, slot: Slot) {
        if slot.buffer == u32::MAX {
            return;
        }
        let zone = self.plan.zone(slot.buffer);
        if let Some(arena) = self.scratch.get_mut(&zone)
            && arena.buffer == slot.buffer
        {
            arena.free(slot.offset, slot.bytes());
        }
    }

    fn release_scratch(&mut self, slot: Slot) {
        if self.waves {
            self.wave_freed.push(slot);
        } else {
            self.free_scratch(slot);
        }
    }

    fn flush_wave(&mut self) {
        for slot in std::mem::take(&mut self.wave_freed) {
            self.free_scratch(slot);
        }
        self.wave_start = self.plan.steps.len();
    }

    fn is_kept_slot(&self, slot: Slot) -> bool {
        self.kept_bufs.get(slot.buffer as usize) == Some(&true)
    }

    /// Records exact SSA-live transient spans before step `at`.
    fn record_layer_live(&mut self, at: usize, defined: &[bool]) {
        let step_idx = self.plan.steps.len();
        let mut raw: Vec<(u32, usize, usize)> = Vec::new();
        for (v, val) in self.s.values.iter().enumerate() {
            if !defined[v] || self.last[v] < at {
                continue;
            }
            if !matches!(val.home, Home::Temp | Home::Input(_)) {
                continue;
            }
            if let Some(slot) = self.slots[v]
                && slot.bytes() > 0
            {
                raw.push((slot.buffer, slot.offset, slot.offset + slot.bytes()));
            }
        }
        raw.sort_unstable();
        let mut merged: Vec<(u32, usize, usize)> = Vec::with_capacity(raw.len());
        for (buf, lo, hi) in raw {
            if let Some(last) = merged.last_mut()
                && last.0 == buf
                && lo <= last.1 + last.2
            {
                let end = (last.1 + last.2).max(hi);
                last.2 = end - last.1;
            } else {
                merged.push((buf, lo, hi - lo));
            }
        }
        merged.shrink_to_fit();
        self.plan.layer_live.push((step_idx, merged));
    }

    /// True when `op` cannot share the active wave.
    fn breaks_wave(&self, at: usize, i: usize, reads: &[Slot], dying: &[bool]) -> bool {
        if !self.waves || self.plan.steps.len() <= self.wave_start {
            return false;
        }
        let op = &self.s.ops[i];
        if self.lanes[at] != 0 || op.kernel.crosses() {
            return true;
        }
        let active = &self.plan.steps[self.wave_start..];
        let written = |r: Slot| {
            let hit = |s: &Step| overlaps(s.write, r) || s.also.iter().any(|&w| overlaps(w, r));
            active.iter().any(hit)
        };
        let read = |r: Slot| {
            active
                .iter()
                .any(|s| s.reads.iter().any(|&p| overlaps(p, r)))
        };
        if reads
            .iter()
            .any(|&r| written(r) || (self.is_kept_slot(r) && read(r)))
        {
            return true;
        }
        // Overwriting a slot read in this wave creates WAR.
        if op.kernel.overwrites() && dying[0] && read(reads[0]) {
            return true;
        }
        // Pre-assigned kept writes must serialize against overlapping wave steps.
        let held_writes = std::iter::once(op.write)
            .chain(op.also.iter().copied())
            .filter_map(|v| self.slots[self.s.base_val(v).0 as usize].map(|_| self.slot(v)));
        held_writes.into_iter().any(|w| written(w) || read(w))
    }

    fn step(&mut self, at: usize, i: usize) {
        let op = &self.s.ops[i];
        let mut reads: Vec<Slot> = op.reads.iter().map(|v| self.slot(*v)).collect();
        let dying: Vec<bool> = op
            .reads
            .iter()
            .map(|v| self.last[self.s.base_val(*v).0 as usize] == at)
            .collect();
        if self.breaks_wave(at, i, &reads, &dying) {
            self.flush_wave();
        }
        let mut kept = None;
        let write = if op.kernel.overwrites() {
            let first = self.s.base_val(op.reads[0]);
            if dying[0] {
                // Nothing else reads it, so rotate where it lies.
                kept = Some(first);
                self.slots[op.write.0 as usize] = Some(reads[0]);
            } else {
                let copy = self.alloc_scratch(op.write);
                if !self.scratch_only {
                    let covers = op.covers.clone();
                    self.plan.steps.push(Step {
                        kernel: (self.copy)(reads[0].form, copy.form),
                        rule: op.rule,
                        site: op.site.clone(),
                        reads: vec![reads[0]],
                        write: copy,
                        also: Vec::new(),
                        covers,
                        zone: op.zone,
                        lane: 0,
                        table: self.plan.table,
                        index_table: self.plan.index_table,
                    });
                }
                if self.waves {
                    self.flush_wave();
                }
                reads[0] = copy;
            }
            reads[0]
        } else {
            self.write_slot(op.write)
        };
        let mut also: Vec<Slot> = op.also.iter().map(|&v| self.write_slot(v)).collect();
        if self.scratch_only {
            if op.kernel.commit().is_some() {
                let zone = self.plan.zone(write.buffer);
                let sp =
                    (!op.kernel.no_spare()).then(|| reads.last().expect("a kept state").bytes());
                self.commit_sizes.push((zone, write.bytes(), sp));
            }
        } else {
            if op.counters > 0 {
                let cnt = self.plan.counters.expect("counters buffer");
                also.push(Slot::floats(cnt.buffer, op.counters));
            }
            self.plan.steps.push(Step {
                kernel: op.kernel.clone(),
                rule: op.rule,
                site: op.site.clone(),
                reads,
                write,
                also,
                covers: op.covers.clone(),
                zone: op.zone,
                lane: self.lanes[at],
                table: self.plan.table,
                index_table: self.plan.index_table,
            });
        }
        for (k, v) in op.reads.iter().enumerate() {
            let bv = self.s.base_val(*v);
            let repeat = op.reads[..k].iter().any(|p| self.s.base_val(*p) == bv);
            if dying[k] && Some(bv) != kept && !repeat {
                self.release_scratch(self.slot(bv));
            }
        }
        // Unread temporary outputs free after their last writer.
        for &v in std::iter::once(&op.write).chain(&op.also) {
            let bv = self.s.base_val(v);
            let bi = bv.0 as usize;
            if self.last[bi] <= at
                && self.last_write[bi] == at
                && self.s.values[bi].home == Home::Temp
            {
                self.release_scratch(self.slot(bv));
            }
        }
        let deferred = std::mem::take(&mut self.deferred[at]);
        for v in deferred {
            if let Some(slot) = self.slots[v.0 as usize] {
                self.release_scratch(slot);
            }
        }
    }
}

/// The lane the MoE router runs on beside compute.
const SIDE_LANE: u8 = 3;

/// Each route step, its router and its picks' reader.
fn router_steps(s: &Selected, order: &[usize], lanes: &[u8]) -> Vec<([usize; 2], usize)> {
    let mut cur = lanes.to_vec();
    let mut found: Vec<([usize; 2], usize)> = Vec::new();
    for (at, &i) in order.iter().enumerate() {
        let op = &s.ops[i];
        if cur[at] != 0
            || op.kernel.crosses()
            || !op.kernel.side_route()
            || op.kernel.staged().is_some()
            || op.kernel.resident().is_some()
        {
            continue;
        }
        let Some(&scores) = op.reads.first() else {
            continue;
        };
        let scores_base = s.base_val(scores);
        let reads = |j: &&usize| {
            s.ops[**j]
                .reads
                .iter()
                .any(|&v| s.base_val(v) == scores_base)
        };
        let router = order[..at].iter().rposition(|&j| s.ops[j].write == scores);
        let picks: Vec<Val> = std::iter::once(op.write)
            .chain(op.also.iter().copied())
            .map(|v| s.base_val(v))
            .collect();
        let join = order[at + 1..].iter().position(|&j| {
            s.ops[j]
                .reads
                .iter()
                .any(|&v| picks.contains(&s.base_val(v)))
        });
        let Some((r, d)) = router.zip(join) else {
            continue;
        };
        let join = at + 1 + d;
        let rk = &s.ops[order[r]].kernel;
        let movable =
            cur[r] == 0 && !rk.crosses() && rk.staged().is_none() && rk.resident().is_none();
        // Every accepted window must keep a lane-zero witness.
        let has_lane0 = (at + 1..join).any(|k| cur[k] == 0);
        let keeps_prev = found.iter().all(|&([_, pa], pj)| {
            pj != r && pj != at && (pa + 1..pj).any(|k| k != r && k != at && cur[k] == 0)
        });
        if d > 0 && movable && has_lane0 && keeps_prev && order.iter().filter(reads).count() == 1 {
            cur[r] = SIDE_LANE;
            cur[at] = SIDE_LANE;
            found.push(([r, at], join));
        }
    }
    found
}
