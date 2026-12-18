//! A plan: kernel launches over buffers that stay on device.

use crate::abi::{Arg, Launch};
use crate::kernel::{KernelRef, Needs};
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};
use tessera_codegen::form::{F32_FORM, Load};
use tessera_codegen::kept::Layout;
use tessera_graph::{DType, NodeId, Order};

/// `len` elements of one buffer, `offset` bytes in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Slot {
    pub buffer: u32,
    pub offset: usize,
    pub len: usize,
    pub form: &'static dyn Load,
    pub dims: u8,
    pub shape: [u32; 4],
}

/// Packs up to four tensor axes.
pub fn pack_shape(axes: &[usize], len: usize) -> (u8, [u32; 4]) {
    if axes.is_empty() || axes.len() > 4 {
        return match u32::try_from(len) {
            Ok(n) if len > 0 => (1, [n, 0, 0, 0]),
            _ => (0, [0; 4]),
        };
    }
    let mut shape = [0u32; 4];
    for (dst, &src) in shape.iter_mut().zip(axes) {
        let Ok(n) = u32::try_from(src) else {
            return (0, [0; 4]);
        };
        *dst = n;
    }
    (axes.len() as u8, shape)
}

impl Slot {
    /// Elements from the start of a buffer, as f32.
    pub fn floats(buffer: u32, len: usize) -> Self {
        let (dims, shape) = pack_shape(&[len], len);
        Self {
            buffer,
            offset: 0,
            len,
            form: F32_FORM,
            dims,
            shape,
        }
    }

    /// Packed tensor axes, or `[len]` when unset.
    pub fn axes(&self) -> ([usize; 4], usize) {
        if self.dims > 0 && (self.dims as usize) <= 4 {
            let mut axes = [0usize; 4];
            for (dst, &src) in axes.iter_mut().zip(&self.shape[..self.dims as usize]) {
                *dst = src as usize;
            }
            (axes, self.dims as usize)
        } else {
            ([self.len, 0, 0, 0], 1)
        }
    }

    /// The first byte's offset.
    pub fn start(&self) -> usize {
        self.offset
    }

    pub fn bytes(&self) -> usize {
        self.form.bytes(self.len)
    }

    /// The byte offset of element `skip`.
    pub fn at(&self, skip: usize) -> usize {
        self.offset + self.form.offset(skip)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Step {
    pub kernel: KernelRef,
    /// The proposing rule.
    pub rule: &'static str,
    /// Lowered graph site description, when known.
    pub site: Option<String>,
    pub reads: Vec<Slot>,
    pub write: Slot,
    /// Extra outputs this launch writes.
    pub also: Vec<Slot>,
    /// The graph nodes this launch computes, or helps compute.
    pub covers: Vec<NodeId>,
    /// The zone it runs in.
    pub zone: u32,
    /// Execution lane (`0` = compute, `1` = comm, `2` = copy).
    pub lane: u8,
    /// The plan's page table, when kept rows are paged.
    pub table: Option<Slot>,
    /// Secondary page table for dense index keys, when split.
    pub index_table: Option<Slot>,
}

impl Step {
    /// A lane-0, zone-0 step with no extra outputs.
    pub fn new(kernel: KernelRef, rule: &'static str, reads: Vec<Slot>, write: Slot) -> Self {
        Self {
            kernel,
            rule,
            site: None,
            reads,
            write,
            also: Vec::new(),
            covers: Vec::new(),
            zone: 0,
            lane: 0,
            table: None,
            index_table: None,
        }
    }

    pub fn launches(&self) -> Vec<Launch> {
        self.kernel.launches(self)
    }

    /// Returns `layer.<n>` prefix from a lowered step site.
    pub fn layer_tag(site: Option<&str>) -> Option<&str> {
        let head = site?.split(['@', ':']).next()?;
        let rest = head.strip_prefix("layer.")?;
        let end = rest.find('.').unwrap_or(rest.len());
        (end > 0).then_some(&head[..6 + end])
    }

    /// Bytes it reads and writes.
    pub fn bytes(&self) -> usize {
        let read: usize = self.reads.iter().map(|r| r.bytes()).sum();
        read + self.write.bytes() + self.also.iter().map(|w| w.bytes()).sum::<usize>()
    }

    /// The `i`th input's buffer, from its start.
    pub fn read(&self, i: usize) -> Arg {
        Arg::at(self.reads[i], 0)
    }

    pub fn out(&self) -> Arg {
        Arg::at(self.write, 0)
    }

    /// Output `i`: `0` is `write`, `1..` are `also`.
    pub fn out_at(&self, i: usize) -> Arg {
        match i {
            0 => self.out(),
            n => Arg::at(self.also[n - 1], 0),
        }
    }

    /// The page table, if `layout` reads one.
    pub fn kept(&self, layout: &dyn Layout) -> Option<Arg> {
        self.kept_for(layout, false)
    }

    /// The page table for KV or dense index keys.
    pub fn kept_for(&self, layout: &dyn Layout, is_index: bool) -> Option<Arg> {
        let pick = || {
            if is_index {
                self.index_table.or(self.table)
            } else {
                self.table
            }
            .expect("a paged plan has a table")
        };
        layout.page().map(|_| Arg::at(pick(), 0))
    }
}

/// A rank's part of a split weight, `count` from `first`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Share {
    pub axis: u32,
    pub first: usize,
    pub count: usize,
    /// The axis's whole length, and the elements after it.
    pub whole: usize,
    pub inner: usize,
    /// Axis-0 `(first, count, whole)` when split on two axes.
    pub outer_axis: Option<[usize; 3]>,
}

/// One weight's slice on a rank, one or two axes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WeightShare {
    pub axis: u32,
    pub first: usize,
    pub count: usize,
    /// Axis-0 `(first, count)` when also split on axis 0.
    pub outer: Option<(usize, usize)>,
}

impl WeightShare {
    /// A slice along one `axis`.
    pub fn axis(axis: u32, first: usize, count: usize) -> Self {
        Self {
            axis,
            first,
            count,
            outer: None,
        }
    }
}

impl Share {
    /// First index along axis 0 when split on axis 0.
    pub fn first_axis0(&self) -> Option<usize> {
        if self.axis == 0 {
            Some(self.first)
        } else {
            self.outer_axis.map(|[first, _, _]| first)
        }
    }

    /// Elements before the split axis for `slot_len`.
    pub fn outer(&self, slot_len: usize) -> Option<usize> {
        let step = self.count.checked_mul(self.inner)?;
        (step > 0 && slot_len.is_multiple_of(step)).then(|| slot_len / step)
    }

    /// Whole-weight axes from a rank-local `slot`.
    pub fn whole_axes(&self, slot: Slot) -> Option<([usize; 4], usize)> {
        let (mut axes, dims) = slot.axes();
        let axis = self.axis as usize;
        if axis < dims && axes[axis] == self.count {
            axes[axis] = self.whole;
            if let Some([_, count0, whole0]) = self.outer_axis {
                if dims == 0 || axes[0] != count0 {
                    return None;
                }
                axes[0] = whole0;
            }
            return Some((axes, dims));
        }
        let outer = self.outer(slot.len)?;
        let outer = match self.outer_axis {
            Some([_, count0, whole0]) => {
                (count0 > 0 && outer.is_multiple_of(count0)).then(|| outer / count0 * whole0)?
            }
            None => outer,
        };
        let whole_len = outer.checked_mul(self.whole)?.checked_mul(self.inner)?;
        Some(([whole_len, 0, 0, 0], 1))
    }

    /// This rank's part of `bytes`, packed as `form`.
    pub fn of(&self, form: &dyn tessera_mem::form::Form, bytes: &[u8]) -> Option<Vec<u8>> {
        let total = form.count(bytes)?;
        if let Some([first0, count0, whole0]) = self.outer_axis {
            let per0 = (whole0 > 0 && total.is_multiple_of(whole0)).then(|| total / whole0)?;
            let mid = form.share(bytes, [1, whole0, per0], [first0, count0])?;
            let step = self.whole.checked_mul(self.inner)?.max(1);
            let outer = count0.checked_mul(per0)? / step;
            return form.share(
                &mid,
                [outer, self.whole, self.inner],
                [self.first, self.count],
            );
        }
        let step = self.whole.checked_mul(self.inner)?.max(1);
        let outer = total / step;
        form.share(
            bytes,
            [outer, self.whole, self.inner],
            [self.first, self.count],
        )
    }

    /// This rank's part of `bytes`, sized by `slot_len`.
    pub fn slice(
        &self,
        form: &dyn tessera_mem::form::Form,
        bytes: &[u8],
        slot_len: usize,
    ) -> Option<Vec<u8>> {
        let outer = self.outer(slot_len)?;
        if let Some([first0, count0, whole0]) = self.outer_axis {
            let per_outer = (count0 > 0 && outer.is_multiple_of(count0)).then(|| outer / count0)?;
            let per0 = per_outer.checked_mul(self.whole)?.checked_mul(self.inner)?;
            let mid = form.share(bytes, [1, whole0, per0], [first0, count0])?;
            return form.share(
                &mid,
                [outer, self.whole, self.inner],
                [self.first, self.count],
            );
        }
        form.share(
            bytes,
            [outer, self.whole, self.inner],
            [self.first, self.count],
        )
    }
}

/// A graph weight and where it loads, with its form.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Loaded {
    pub weight: u32,
    pub slot: Slot,
    /// Set when each rank loads its own slice.
    pub share: Option<Share>,
    /// This slot's part of a split file.
    pub part: Option<u8>,
    /// Exact byte span when tighter than `slot.bytes()`.
    pub bytes: Option<usize>,
}

impl Loaded {
    /// Allocated byte span of this loaded weight slot.
    pub fn bytes(&self) -> usize {
        self.bytes.unwrap_or_else(|| self.slot.bytes())
    }
}

/// Geometry of one kept-row buffer in `Plan::kept`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct KeptInfo {
    pub slots: u32,
    pub context: u32,
    pub width: u32,
    pub page_rows: u32,
    pub interleaved: bool,
    pub sparse: bool,
    pub replicated: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Output {
    pub slot: Slot,
    pub shape: Vec<usize>,
}

/// Layer boundary step and its live byte spans.
pub type LayerLive = (usize, Vec<(u32, usize, usize)>);

/// Equal plans run alike, whatever their ids.
#[derive(Clone, Debug, Default, derive_more::PartialEq)]
pub struct Plan {
    /// Tells plans apart without comparing them. Zero means unknown.
    #[partial_eq(skip)]
    pub id: u64,
    /// Bytes per buffer. Values that never overlap share one.
    pub buffers: Vec<usize>,
    /// The zone each buffer lies in. Empty means zone 0.
    pub zones: Vec<u32>,
    /// Ranks that run together. Zero means one.
    pub ranks: u32,
    /// Which of them this plan is for.
    pub rank: u32,
    pub steps: Vec<Step>,
    /// Copy steps, each with the step it runs before.
    pub staged: Vec<(usize, Step)>,
    /// Steps after the forward ones that replay accepted rows.
    pub commits: usize,
    /// Trailing steps that copy slot 0's spare into its state.
    pub promotes: usize,
    /// Each used graph weight.
    pub weights: Vec<Loaded>,
    /// Each kept-row buffer, holding this launch's rows too.
    pub kept: Vec<(u32, Slot)>,
    /// Geometry for each entry of `kept`, in order.
    pub kept_info: Vec<KeptInfo>,
    /// Each slot's pages, when kept rows are paged.
    pub table: Option<Slot>,
    /// Physical pages in the kept pool, when paged.
    pub pool_pages: usize,
    /// Secondary page table for dense index keys, when split.
    pub index_table: Option<Slot>,
    /// Physical pages in the index pool, when split.
    pub index_pool_pages: usize,
    /// Zeroed counter buffer shared by in-kernel split-K reductions.
    pub counters: Option<Slot>,
    /// One per input port of the entry.
    pub inputs: Vec<Slot>,
    pub outputs: Vec<Output>,
    /// Fixed plan row count, or `None` when runtime-bound.
    pub batch_rows: Option<u64>,
    /// Exact SSA-live transient spans at layer boundaries.
    #[partial_eq(skip)]
    pub layer_live: Vec<LayerLive>,
}

static IDS: AtomicU64 = AtomicU64::new(1);

impl Plan {
    /// An id unique among plans in this process.
    pub fn fresh() -> u64 {
        IDS.fetch_add(1, Ordering::Relaxed)
    }

    /// This rank's slice of `weight`, if split.
    pub fn share(&self, weight: u32) -> Option<WeightShare> {
        let l = self.weights.iter().find(|l| l.weight == weight)?;
        let s = l.share.filter(|_| l.part.is_none())?;
        Some(WeightShare {
            axis: s.axis,
            first: s.first,
            count: s.count,
            outer: s.outer_axis.map(|[f, c, _]| (f, c)),
        })
    }

    /// This rank's first-axis rows of `weight`, if split there.
    pub fn rows(&self, weight: u32) -> Option<(usize, usize)> {
        let s = self.share(weight)?;
        (s.axis == 0 && s.outer.is_none()).then_some((s.first, s.count))
    }

    /// The steps every launch runs.
    pub fn forward(&self) -> std::ops::Range<usize> {
        0..self.steps.len() - self.commits - self.promotes
    }

    /// Steps of `range` in launch order, copy steps unnumbered.
    pub fn sequence(&self, range: std::ops::Range<usize>) -> Vec<(Option<usize>, &Step)> {
        let ends = self.forward().end;
        let mut out = Vec::with_capacity(range.len());
        let mut next = 0;
        for i in range {
            while next < self.staged.len() && self.staged[next].0 < i {
                next += 1;
            }
            while next < self.staged.len() && self.staged[next].0 == i && i != ends {
                out.push((None, &self.staged[next].1));
                next += 1;
            }
            out.push((Some(i), &self.steps[i]));
            // Copies placed at the end follow the last forward step.
            while i + 1 == ends && next < self.staged.len() {
                out.push((None, &self.staged[next].1));
                next += 1;
            }
        }
        out
    }

    /// The steps that replay a launch's leading rows.
    pub fn commit(&self) -> std::ops::Range<usize> {
        let first = self.forward().end;
        first..first + self.commits
    }

    /// The steps that keep the state after every row.
    pub fn promote(&self) -> std::ops::Range<usize> {
        self.commit().end..self.steps.len()
    }

    /// The weakest order any of its kernels sums in.
    pub fn order(&self) -> Order {
        let orders = self.steps.iter().map(|s| s.kernel.order());
        orders.max().unwrap_or(Order::Fixed)
    }

    pub fn zone(&self, buffer: u32) -> u32 {
        self.zones.get(buffer as usize).copied().unwrap_or(0)
    }

    /// Bytes of every weight the plan reads.
    pub fn weight_bytes(&self) -> usize {
        self.weights.iter().map(Loaded::bytes).sum()
    }

    /// The exact bytes of each weight `step` reads.
    pub fn weight_reads(&self, step: &Step) -> Vec<usize> {
        let span = |r: &Slot| {
            let mut weights = self.weights.iter().filter(|w| w.slot.buffer == r.buffer);
            let exact = weights.clone().find(|w| w.slot.offset == r.offset);
            exact
                .map(Loaded::bytes)
                .or(weights.next().map(|_| r.bytes()))
        };
        step.reads.iter().filter_map(span).collect()
    }

    /// Whether any buffer lies outside zone 0.
    pub fn zoned(&self) -> bool {
        self.zones.iter().any(|z| *z != 0)
    }

    /// Bytes in buffers no weight, kept row or table owns.
    pub fn scratch(&self) -> usize {
        let mut owned = vec![false; self.buffers.len()];
        for l in &self.weights {
            owned[l.slot.buffer as usize] = true;
        }
        for (_, s) in &self.kept {
            owned[s.buffer as usize] = true;
        }
        if let Some(s) = self.table {
            owned[s.buffer as usize] = true;
        }
        if let Some(s) = self.counters {
            owned[s.buffer as usize] = true;
        }
        let mut total = 0;
        for (&bytes, held) in self.buffers.iter().zip(owned) {
            if !held {
                total += bytes;
            }
        }
        total
    }

    /// Deterministic digest of compiled kernels, launches, and buffers.
    pub fn fingerprint(&self) -> u64 {
        let mut h = Digest(0xcbf2_9ce4_8422_2325);
        self.buffers.hash(&mut h);
        self.zones.hash(&mut h);
        (
            self.ranks,
            self.rank,
            self.commits,
            self.promotes,
            self.batch_rows,
            self.pool_pages,
            self.index_pool_pages,
        )
            .hash(&mut h);
        hash_opt(&mut h, self.table.as_ref());
        hash_opt(&mut h, self.index_table.as_ref());
        hash_opt(&mut h, self.counters.as_ref());
        self.weights.len().hash(&mut h);
        for w in &self.weights {
            w.weight.hash(&mut h);
            hash_slot(&mut h, &w.slot);
            (w.share, w.part, w.bytes).hash(&mut h);
        }
        self.kept.len().hash(&mut h);
        for (id, s) in &self.kept {
            id.hash(&mut h);
            hash_slot(&mut h, s);
        }
        self.kept_info.hash(&mut h);
        hash_slots(&mut h, &self.inputs);
        self.outputs.len().hash(&mut h);
        for o in &self.outputs {
            hash_slot(&mut h, &o.slot);
            o.shape.hash(&mut h);
        }
        self.steps.len().hash(&mut h);
        for step in &self.steps {
            hash_step(&mut h, step);
        }
        self.staged.len().hash(&mut h);
        for (at, step) in &self.staged {
            at.hash(&mut h);
            hash_step(&mut h, step);
        }
        h.finish()
    }
}

struct Digest(u64);

impl Hasher for Digest {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        }
    }
}

fn hash_slot(h: &mut Digest, s: &Slot) {
    (s.buffer, s.offset, s.len, s.form.name(), s.dims, s.shape).hash(h);
}

fn hash_slots(h: &mut Digest, slots: &[Slot]) {
    slots.len().hash(h);
    for s in slots {
        hash_slot(h, s);
    }
}

fn hash_opt(h: &mut Digest, opt: Option<&Slot>) {
    match opt {
        Some(s) => {
            1u8.hash(h);
            hash_slot(h, s);
        }
        None => 0u8.hash(h),
    }
}

fn hash_arg(h: &mut Digest, arg: &Arg) {
    match arg {
        Arg::Buffer(slot, ext) => {
            0u8.hash(h);
            hash_slot(h, slot);
            ext.hash(h);
        }
        Arg::KeptHost(slot) => {
            1u8.hash(h);
            hash_slot(h, slot);
        }
        Arg::Value(bytes) => {
            2u8.hash(h);
            bytes.hash(h);
        }
        Arg::Size(ext) => {
            3u8.hash(h);
            ext.hash(h);
        }
        Arg::Mx4Kn(slot) => {
            4u8.hash(h);
            hash_slot(h, slot);
        }
    }
}

fn hash_needs(h: &mut Digest, n: &Needs) {
    (
        n.lanes,
        n.group_bytes,
        n.dynamic_shared,
        n.group_threads,
        n.compiler,
        n.tile,
        n.fp16_tile,
        n.bf16_tile,
        n.mxfp8_tile,
        n.msl_bfloat,
        n.tensor_ops,
    )
        .hash(h);
}

fn hash_step(h: &mut Digest, step: &Step) {
    let (entry, src_hash) = step.kernel.identity();
    (step.rule, step.kernel.name(), entry.as_ref(), src_hash).hash(h);
    hash_needs(h, &step.kernel.needs());
    (
        step.kernel.resident(),
        step.kernel.staged(),
        step.kernel.crosses(),
        step.kernel.overwrites(),
        step.kernel.no_spare(),
        step.kernel.wire().map(DType::name),
        step.kernel.sizes(),
    )
        .hash(h);
    match step.kernel.commit() {
        Some(twin) => {
            let (te, th) = twin.identity();
            (1u8, twin.name(), te.as_ref(), th).hash(h);
        }
        None => 0u8.hash(h),
    }
    let launches = step.launches();
    launches.len().hash(h);
    for launch in &launches {
        launch.shape.hash(h);
        launch.args.len().hash(h);
        for arg in &launch.args {
            hash_arg(h, arg);
        }
    }
    hash_slots(h, &step.reads);
    hash_slot(h, &step.write);
    hash_slots(h, &step.also);
    (step.zone, step.lane).hash(h);
    hash_opt(h, step.table.as_ref());
    hash_opt(h, step.index_table.as_ref());
}

/// Byte alignment for every sub-allocated slot.
const SLOT_ALIGN: usize = 256;

/// Aligned byte span of a slot.
pub fn slot_span(bytes: usize) -> usize {
    bytes.max(1).next_multiple_of(SLOT_ALIGN)
}

/// Free byte ranges in one zone's scratch arena.
pub struct Scratch {
    pub buffer: u32,
    pub size: usize,
    /// Disjoint, sorted, coalesced `[start, end)` ranges.
    free: Vec<(usize, usize)>,
}

impl Scratch {
    pub fn new(buffer: u32) -> Self {
        Self {
            buffer,
            size: 0,
            free: Vec::new(),
        }
    }

    /// Best-fit free range, else tail extension or growth.
    pub fn alloc(&mut self, bytes: usize) -> usize {
        let need = slot_span(bytes);
        let mut best: Option<(usize, usize)> = None;
        for (i, &(lo, hi)) in self.free.iter().enumerate() {
            let len = hi - lo;
            if len >= need && best.is_none_or(|(_, b)| len < b) {
                best = Some((i, len));
            }
        }
        if let Some((i, len)) = best {
            let (lo, hi) = self.free[i];
            if len == need {
                self.free.remove(i);
            } else {
                self.free[i] = (lo + need, hi);
            }
            return lo;
        }
        if let Some(&(lo, hi)) = self.free.last()
            && hi == self.size
        {
            self.free.pop();
            self.size = lo + need;
            return lo;
        }
        let lo = self.size;
        self.size += need;
        lo
    }

    /// A range past every other, free or used.
    pub fn fresh(&mut self, bytes: usize) -> usize {
        let lo = self.size;
        self.size += slot_span(bytes);
        lo
    }

    /// Returns a range and coalesces adjacent holes.
    pub fn free(&mut self, start: usize, bytes: usize) {
        let mut lo = start;
        let mut hi = start + slot_span(bytes);
        let mut pos = self.free.partition_point(|&(s, _)| s < lo);
        if pos > 0 && self.free[pos - 1].1 == lo {
            pos -= 1;
            lo = self.free[pos].0;
            self.free.remove(pos);
        }
        if pos < self.free.len() && self.free[pos].0 == hi {
            hi = self.free[pos].1;
            self.free.remove(pos);
        }
        self.free.insert(pos, (lo, hi));
    }
}
