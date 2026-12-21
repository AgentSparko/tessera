//! Lanes beside compute: their sync events and staged copies.

use crate::paged::bound;
use tessera_gpukit::Error as GpuError;
use tessera_gpukit::device::COPY_LANE;
use tessera_gpukit::device::{Device, DeviceBuffer};
use tessera_lower::kernels::{Batches, Ring};
use tessera_mem::Backing;
use tessera_run::Error;
pub(crate) use tessera_steps::hazard::LaneSync;
use tessera_steps::paging::{Forecast, Unknown};
use tessera_steps::paging::{Lent, Loan};

// The plan's copy lane is the device's copy stream.
const _: () = assert!(tessera_steps::hazard::COPY_LANE == tessera_gpukit::device::COPY_LANE);

/// Device calls that keep a [`LaneSync`]'s events.
pub(crate) trait LaneEvents {
    fn begin<D: Device>(&self, ctx: &D) -> Result<(), GpuError>;
    fn before<D: Device>(&self, ctx: &D, rel: usize, lane: u8) -> Result<(), GpuError>;
    fn after<D: Device>(&self, ctx: &D, rel: usize, lane: u8) -> Result<(), GpuError>;
    fn finish<D: Device>(&self, ctx: &D) -> Result<(), GpuError>;
}

impl LaneEvents for LaneSync {
    fn begin<D: Device>(&self, ctx: &D) -> Result<(), GpuError> {
        if !self.active {
            return Ok(());
        }
        for &(lane, ev) in &self.forks {
            ctx.record_lane(0, ev)?;
            ctx.wait_lane(lane, ev)?;
        }
        Ok(())
    }

    fn before<D: Device>(&self, ctx: &D, rel: usize, lane: u8) -> Result<(), GpuError> {
        if !self.active {
            return Ok(());
        }
        for &ev in &self.waits[rel] {
            ctx.wait_lane(lane, ev)?;
        }
        ctx.set_lane(lane);
        Ok(())
    }

    fn after<D: Device>(&self, ctx: &D, rel: usize, lane: u8) -> Result<(), GpuError> {
        if self.active
            && let Some(ev) = self.records[rel]
        {
            ctx.record_lane(lane, ev)?;
        }
        Ok(())
    }

    fn finish<D: Device>(&self, ctx: &D) -> Result<(), GpuError> {
        if !self.active {
            return Ok(());
        }
        for &ev in &self.joins {
            ctx.wait_lane(0, ev)?;
        }
        // Later launches, such as the end stamp, join lane 0.
        ctx.set_lane(0);
        Ok(())
    }
}

/// Where one paged weight lies now.
#[derive(Clone, Copy)]
pub(crate) struct Source<'a> {
    /// Its descriptor's device address. Zero before it loads.
    pub desc: u64,
    /// Byte offset of the delta table in the descriptor.
    pub table: usize,
    /// Its pinned host copy, as host and device addresses.
    pub host: &'a [u8],
    pub mapped: u64,
    pub stride: usize,
    /// Each expert's VRAM slot, and slot 0's address.
    pub slots: &'a [Option<usize>],
    pub pool: u64,
    /// Which paged weight this is.
    pub weight: usize,
    /// Its ready scratch-tail loans, and their buffer's address.
    pub loans: &'a [Loan],
    pub loan_base: u64,
}

impl Source<'_> {
    /// The device address of expert `m`'s ready loan, if any.
    fn loan_addr(&self, m: usize) -> Option<u64> {
        if self.loan_base == 0 {
            return None;
        }
        self.loans
            .iter()
            .find(|l| l.ready && l.weight == self.weight && l.expert == m)
            .map(|l| self.loan_base + l.at as u64)
    }

    /// Expert `m`'s staged and unstaged deltas.
    fn deltas(&self, m: usize, ring: u64) -> (u64, u64) {
        match self.slots[m] {
            // A hot expert keeps its VRAM slot either way.
            Some(slot) => {
                let hot = (self.pool + (slot * self.stride) as u64).wrapping_sub(self.desc);
                (hot, hot)
            }
            // A lent expert keeps its scratch-tail slot either way.
            None => match self.loan_addr(m) {
                Some(addr) => {
                    let loan = addr.wrapping_sub(self.desc);
                    (loan, loan)
                }
                None => {
                    let cold = self.mapped + (m * self.stride) as u64;
                    (ring.wrapping_sub(self.desc), cold.wrapping_sub(self.desc))
                }
            },
        }
    }
}

/// A batch's descriptor deltas: ring pointers, then host pointers.
struct Deltas<D: Device> {
    pinned: DeviceBuffer<D>,
    /// The descriptor address the deltas were made for.
    desc: u64,
}

/// The staging ring, its batches and its forecast.
pub(crate) struct Staging<D: Device> {
    pub(crate) forecast: Box<dyn Forecast>,
    pub(crate) ring: Ring,
    part_bytes: usize,
    pool: Option<DeviceBuffer<D>>,
    pub(crate) batches: Batches,
    deltas: Vec<Option<Deltas<D>>>,
    /// Set while a plan stopped with experts still staged.
    open: bool,
    /// Set when an external or skipped step deferred ring settlement.
    pending_settle: bool,
    /// Plan that opened the staging ring.
    open_plan: u64,
    /// Next contiguous step expected while the ring stays open.
    cursor: Option<usize>,
    /// Set when a gap skipped an interior step while open.
    skipped: bool,
}

impl<D: Device> Staging<D> {
    /// Allocates `ring` for experts of up to `stride` bytes.
    pub(crate) fn open(
        ctx: &D,
        forecast: Box<dyn Forecast>,
        ring: Ring,
        stride: usize,
    ) -> Result<Self, Error> {
        let part_bytes = ring.slots * stride;
        let bytes = ring.parts * part_bytes;
        let pool = match bytes > 0 {
            true => Some(DeviceBuffer::alloc(ctx, bytes)?),
            false => None,
        };
        Ok(Self {
            forecast,
            ring,
            part_bytes,
            pool,
            ..Self::idle()
        })
    }

    /// A staging with no ring. It copies nothing.
    pub(crate) fn idle() -> Self {
        Self {
            forecast: Box::new(Unknown),
            ring: Ring::default(),
            part_bytes: 0,
            pool: None,
            batches: Batches::default(),
            deltas: Vec::new(),
            open: false,
            pending_settle: false,
            open_plan: 0,
            cursor: None,
            skipped: false,
        }
    }

    /// Makes the next run rewrite every batch's deltas.
    pub(crate) fn reaim(&mut self) {
        self.close();
        self.invalidate();
    }

    /// Forces the next aim to rebuild every batch's deltas.
    pub(crate) fn invalidate(&mut self) {
        for deltas in self.deltas.iter_mut().flatten() {
            deltas.desc = 0;
        }
    }

    /// Marks the ring settled after a full pass.
    pub(crate) fn close(&mut self) {
        (
            self.open,
            self.pending_settle,
            self.open_plan,
            self.cursor,
            self.skipped,
        ) = (false, false, 0, None, false);
    }

    /// Keeps an open ring pending settlement after an unwaited pass.
    pub(crate) fn defer_settle(&mut self) {
        if self.open {
            self.pending_settle = true;
        }
    }

    pub(crate) fn is_open(&self) -> bool {
        self.open || self.pending_settle
    }

    pub(crate) fn pending_settle(&self) -> bool {
        self.pending_settle
    }

    pub(crate) fn needs_settle_on_close(&self) -> bool {
        self.skipped || self.pending_settle
    }

    pub(crate) fn note_ran(&mut self, steps: &std::ops::Range<usize>) {
        if self.open && !steps.is_empty() {
            if self.cursor != Some(steps.start) {
                self.skipped = true;
            }
            self.cursor = Some(steps.end);
        }
    }

    pub(crate) fn will_settle(&self, plan: u64, start: usize) -> bool {
        !self.batches.list().is_empty()
            && (self.pending_settle
                || (self.open
                    && (start == 0 || self.open_plan != plan || self.cursor != Some(start))))
    }

    /// Restores descriptors and closes the ring if open or pending.
    pub(crate) fn settle_open<'a>(
        &mut self,
        ctx: &D,
        source: impl Fn(usize) -> Source<'a>,
    ) -> Result<bool, Error> {
        if !(self.open || self.pending_settle) || self.batches.list().is_empty() {
            self.close();
            return Ok(false);
        }
        self.settle(ctx, &source)?;
        self.close();
        Ok(true)
    }

    /// Whether any batch's deltas are missing or stale.
    pub(crate) fn pending_aim<'a>(&self, source: impl Fn(usize) -> Source<'a>) -> bool {
        if self.pool.is_none() {
            return false;
        }
        self.batches.list().iter().enumerate().any(|(i, batch)| {
            let s = source(batch.weight);
            !batch.experts.is_empty()
                && s.desc != 0
                && self
                    .deltas
                    .get(i)
                    .and_then(Option::as_ref)
                    .is_none_or(|d| d.desc != s.desc)
        })
    }

    pub(crate) fn bytes(&self) -> usize {
        self.pool.as_ref().map_or(0, DeviceBuffer::size)
    }

    /// Readies the batches before a run of steps from `start`.
    pub(crate) fn enter<'a>(
        &mut self,
        ctx: &D,
        plan: u64,
        start: usize,
        open: bool,
        source: impl Fn(usize) -> Source<'a>,
    ) -> Result<bool, Error> {
        if self.batches.list().is_empty() || (!open && !self.is_open()) {
            return Ok(false);
        }
        self.aim(ctx, &source)?;
        let mut settled = false;
        if self.pending_settle
            || (self.open && (start == 0 || self.open_plan != plan || self.cursor != Some(start)))
        {
            self.settle(ctx, &source)?;
            self.close();
            settled = true;
        }
        if !self.open && open {
            (self.open, self.open_plan, self.cursor, self.skipped) =
                (true, plan, Some(start), start > 0);
        } else if self.open && self.cursor != Some(start) {
            self.skipped = true;
        }
        Ok(settled)
    }

    /// Writes each batch's deltas for the current addresses.
    fn aim<'a>(&mut self, ctx: &D, source: &impl Fn(usize) -> Source<'a>) -> Result<(), Error> {
        let Some(pool) = &self.pool else {
            return Ok(());
        };
        self.deltas.resize_with(self.batches.list().len(), || None);
        for (batch, held) in self.batches.list().iter().zip(&mut self.deltas) {
            let s = source(batch.weight);
            let count = batch.experts.len();
            if count == 0 || s.desc == 0 || held.as_ref().is_some_and(|d| d.desc == s.desc) {
                continue;
            }
            // Recorded copies keep reading this buffer, so reuse it.
            let mut pinned = match held.take() {
                Some(deltas) => deltas.pinned,
                None => DeviceBuffer::pinned(ctx, count * 16)?,
            };
            let words = pinned.mapped_mut().expect("pinned buffer is host-mapped");
            let ring = pool.device_ptr() + (batch.part * self.part_bytes) as u64;
            for (i, &m) in batch.experts.iter().enumerate() {
                put_deltas(words, count, i, s.deltas(m, ring + (i * s.stride) as u64));
            }
            *held = Some(Deltas {
                pinned,
                desc: s.desc,
            });
        }
        Ok(())
    }

    /// Rewrites `weight`'s deltas for `expert` after a swap.
    pub(crate) fn retarget(&mut self, weight: usize, expert: usize, s: Source<'_>) {
        let Some(pool) = &self.pool else {
            return;
        };
        for (batch, held) in self.batches.list().iter().zip(&mut self.deltas) {
            let at = batch.experts.iter().position(|&m| m == expert);
            let (Some(i), Some(deltas), true) = (at, held, batch.weight == weight) else {
                continue;
            };
            let count = batch.experts.len();
            let ring = pool.device_ptr() + (batch.part * self.part_bytes + i * s.stride) as u64;
            let words = deltas
                .pinned
                .mapped_mut()
                .expect("pinned buffer is host-mapped");
            put_deltas(words, count, i, s.deltas(expert, ring));
        }
    }

    /// Points every staged expert back at its unstaged destination, waiting.
    fn settle<'a>(&self, ctx: &D, source: &impl Fn(usize) -> Source<'a>) -> Result<(), Error> {
        ctx.finish()?;
        for (i, batch) in self.batches.list().iter().enumerate() {
            let s = source(batch.weight);
            if s.desc == 0 {
                continue;
            }
            let valid = self
                .deltas
                .get(i)
                .and_then(Option::as_ref)
                .filter(|d| d.desc == s.desc);
            let count = batch.experts.len();
            for (j, &m) in batch.experts.iter().enumerate() {
                assert!(m < s.slots.len(), "aim expert past table");
                let at = s.desc + (s.table + m * 8) as u64;
                if let Some(deltas) = valid {
                    let words = deltas
                        .pinned
                        .mapped()
                        .expect("pinned buffer is host-mapped");
                    bound("aim words", (count + j) * 8, 8, words.len());
                    ctx.upload(at, &words[(count + j) * 8..][..8])?;
                } else {
                    ctx.upload(at, &s.deltas(m, 0).1.to_le_bytes())?;
                }
            }
        }
        Ok(())
    }

    /// Queues one batch's descriptor deltas on the active lane.
    fn flip(&self, ctx: &D, id: usize, cold: bool, s: Source<'_>) -> Result<bool, Error> {
        let Some(Some(deltas)) = self.deltas.get(id) else {
            return Ok(false);
        };
        if deltas.desc == 0 || deltas.desc != s.desc {
            return Ok(false);
        }
        let experts = &self.batches.list()[id].experts;
        let words = deltas
            .pinned
            .mapped()
            .expect("pinned buffer is host-mapped");
        let first = if cold { experts.len() } else { 0 };
        for (i, &m) in experts.iter().enumerate() {
            assert!(m < s.slots.len(), "flip expert past table");
            bound("flip words", (first + i) * 8, 8, words.len());
            let at = deltas.desc + (s.table + m * 8) as u64;
            ctx.queue_upload(at, &words[(first + i) * 8..][..8])?;
        }
        Ok(!experts.is_empty())
    }

    /// Queues batch `id`'s copies on the active lane.
    pub(crate) fn copy<'a>(
        &self,
        ctx: &D,
        id: usize,
        plan: u64,
        source: impl Fn(usize) -> Source<'a>,
    ) -> Result<bool, Error> {
        if !self.forecast.stages(plan) {
            return Ok(false);
        }
        let (Some(batch), Some(pool)) = (self.batches.list().get(id), &self.pool) else {
            return Ok(false);
        };
        let mut queued = false;
        if let Some(evicts) = batch.evicts {
            let weight = self.batches.list()[evicts].weight;
            queued |= self.flip(ctx, evicts, true, source(weight))?;
        }
        // Unaimed and unstaged experts stay cold, with the same bytes.
        let s = source(batch.weight);
        let aimed = self
            .deltas
            .get(id)
            .is_some_and(|d| d.as_ref().is_some_and(|d| d.desc != 0 && d.desc == s.desc));
        if !aimed {
            return Ok(queued);
        }
        let ring = pool.device_ptr() + (batch.part * self.part_bytes) as u64;
        for (i, &m) in batch.experts.iter().enumerate() {
            bound("stage ring", i * s.stride, s.stride, self.part_bytes);
            bound("stage host", m * s.stride, s.stride, s.host.len());
            let at = ring + (i * s.stride) as u64;
            ctx.queue_upload(at, &s.host[m * s.stride..][..s.stride])?;
            queued = true;
        }
        queued |= self.flip(ctx, id, false, s)?;
        Ok(queued)
    }
}

/// Writes expert `i`'s staged and unstaged deltas of `count`.
fn put_deltas(words: &mut [u8], count: usize, i: usize, (staged, unstaged): (u64, u64)) {
    words[i * 8..][..8].copy_from_slice(&staged.to_le_bytes());
    words[(count + i) * 8..][..8].copy_from_slice(&unstaged.to_le_bytes());
}

/// Expert slots borrowed from the scratch buffer's idle end.
#[derive(Default)]
pub(crate) struct Lending {
    lent: Lent,
    /// The buffer's device address, and the bytes its plan writes.
    base: u64,
    need: usize,
}

impl Lending {
    /// Forgets every loan. The caller rewrote the descriptors.
    pub(crate) fn reset(&mut self) {
        self.lent.rebase(self.lent.bytes());
    }

    /// Forgets loans of experts that `gone` names.
    pub(crate) fn forget(&mut self, gone: impl Fn(&Loan) -> bool) {
        self.lent.forget(gone);
    }

    /// The scratch buffer's device address.
    pub(crate) fn base(&self) -> u64 {
        self.base
    }

    /// Every loan, highest slot first.
    pub(crate) fn loans(&self) -> &[Loan] {
        self.lent.loans()
    }

    /// Whether any loan's bytes still copy.
    pub(crate) fn has_pending(&self) -> bool {
        self.lent.loans().iter().any(|loan| !loan.ready)
    }

    /// Marks queued loans ready. Returns them.
    pub(crate) fn land(&mut self) -> Vec<Loan> {
        self.lent.land()
    }

    /// Marks lent experts as slotted in each weight's `views`.
    pub(crate) fn mark(&self, views: &mut [Vec<Option<usize>>]) {
        for loan in self.lent.loans() {
            views[loan.weight][loan.expert] = Some(usize::MAX);
        }
    }

    /// Ends the loans of `gone` experts. They read from host.
    pub(crate) fn end<'a, D: Device>(
        &mut self,
        ctx: &D,
        gone: &[(usize, usize)],
        source: impl Fn(usize) -> Source<'a>,
    ) -> Result<Vec<(usize, usize)>, Error> {
        let named = |loan: &Loan| gone.contains(&(loan.weight, loan.expert));
        let pairs: Vec<_> = self
            .lent
            .loans()
            .iter()
            .filter(|l| named(l))
            .map(|l| (l.weight, l.expert))
            .collect();
        Self::point_host(ctx, self.lent.loans().iter().filter(|l| named(l)), source)?;
        self.lent.forget(named);
        Ok(pairs)
    }

    /// Points each ready loan's expert back at host memory.
    fn point_host<'a, 'l, D: Device>(
        ctx: &D,
        loans: impl Iterator<Item = &'l Loan>,
        source: impl Fn(usize) -> Source<'a>,
    ) -> Result<(), Error> {
        for loan in loans.filter(|loan| loan.ready) {
            let s = source(loan.weight);
            let host = s.mapped + (loan.expert * s.stride) as u64;
            Self::point(ctx, loan, s, host)?;
        }
        Ok(())
    }

    /// Points one loan's expert at `addr`.
    pub(crate) fn point<D: Device>(
        ctx: &D,
        loan: &Loan,
        s: Source<'_>,
        addr: u64,
    ) -> Result<(), Error> {
        if s.desc == 0 || s.slots[loan.expert].is_some() {
            return Ok(());
        }
        assert!(loan.expert < s.slots.len(), "point expert past table");
        let at = s.desc + (s.table + loan.expert * 8) as u64;
        Ok(ctx.upload(at, &addr.wrapping_sub(s.desc).to_le_bytes())?)
    }

    /// Frees slots a plan writes. Returns evicted loans.
    pub(crate) fn fit<'a, D: Device>(
        &mut self,
        ctx: &D,
        // The scratch buffer's address and length, and the plan's bytes.
        tail: Option<(u64, usize, usize)>,
        source: impl Fn(usize) -> Source<'a>,
    ) -> Result<Vec<(usize, usize)>, Error> {
        let (base, bytes, need) = tail.unwrap_or((0, 0, 0));
        let moved = base != self.base || bytes != self.lent.bytes();
        let out = match moved {
            true => self.lent.rebase(bytes),
            false => self.lent.evict(need),
        };
        (self.base, self.need) = (base, need);
        if out.is_empty() {
            return Ok(Vec::new());
        }
        // Queued copies and steps may still use these slots.
        ctx.finish()?;
        let pairs: Vec<_> = out.iter().map(|l| (l.weight, l.expert)).collect();
        Self::point_host(ctx, out.iter(), source)?;
        Ok(pairs)
    }

    /// Starts loans for `picks`. Landing happens before any new copies.
    pub(crate) fn fill<'a, D: Device>(
        &mut self,
        ctx: &D,
        picks: Vec<(usize, usize)>,
        source: impl Fn(usize) -> Source<'a>,
    ) -> Result<(), Error> {
        if self.base == 0 {
            return Ok(());
        }
        let lane = ctx.active_lane();
        ctx.set_lane(COPY_LANE);
        let mut queued = Ok(());
        for (weight, m) in picks {
            let s = source(weight);
            if s.desc == 0 || s.slots[m].is_some() {
                continue;
            }
            let Some(at) = self.lent.take(weight, m, s.stride, self.need) else {
                break;
            };
            bound("loan tail", at, s.stride, self.lent.bytes());
            bound("loan host", m * s.stride, s.stride, s.host.len());
            queued = ctx.queue_upload(self.base + at as u64, &s.host[m * s.stride..][..s.stride]);
            if queued.is_err() {
                // The slot holds stale bytes, so drop the loan.
                self.lent
                    .forget(|loan| loan.weight == weight && loan.expert == m);
                break;
            }
        }
        ctx.set_lane(lane);
        Ok(queued?)
    }
}
