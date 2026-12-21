//! Pinned host staging for discrete GPU uploads and readbacks.

use super::{Runner, device_buf};
use crate::kv::Pinned;
use crate::{Grid, pause_grid};
use tessera_gpukit::device::Device;
use tessera_gpukit::launch::Launch;
use tessera_lower::Slot;
use tessera_mem::{Backing, Tensor, View, copy};
use tessera_run::Error;
use tessera_run::held::{Held, is_var_weight};

/// Minimum transfer size (64 KiB) staged through pinned memory.
pub(crate) const MIN_STAGE_BYTES: usize = 64 * 1024;
/// Maximum pinned host staging buffer size per runner (32 MiB).
const MAX_STAGE_BYTES: usize = 32 * 1024 * 1024;
/// Alignment between queued slices in the staging buffer.
const ALIGN: usize = 256;

/// Reusable pinned host staging buffer for discrete GPU async DMA.
pub(crate) struct IoStage<D: Device> {
    ctx: &'static D,
    pin: Option<Pinned<D>>,
    used: usize,
    failed: bool,
}

impl<D: Device> IoStage<D> {
    pub(crate) fn new(ctx: &'static D) -> Self {
        Self {
            ctx,
            pin: None,
            used: 0,
            failed: false,
        }
    }

    fn cap(&self) -> usize {
        self.pin.as_ref().map_or(0, |p| p.cap)
    }

    pub(crate) fn has_pending(&self) -> bool {
        self.used > 0
    }

    /// Whether the staging buffer holds a pinned allocation.
    pub(crate) fn has_pin(&self) -> bool {
        self.pin.is_some()
    }

    /// Marks previously queued async uploads complete after a stream sync.
    pub(crate) fn note_synced(&mut self) {
        self.used = 0;
    }

    /// Waits for any queued uploads reading from the staging buffer.
    pub(crate) fn drain(&mut self) -> Result<(), Error> {
        if self.used > 0 {
            self.ctx.finish()?;
            self.used = 0;
        }
        Ok(())
    }

    fn ensure(&mut self, want: usize, mut sum: Grid<'_>) -> Result<bool, Error> {
        if self.ctx.unified() || self.failed {
            return Ok(false);
        }
        let need = want
            .clamp(MIN_STAGE_BYTES, MAX_STAGE_BYTES)
            .next_power_of_two()
            .min(MAX_STAGE_BYTES);
        if self.cap() >= need {
            return Ok(true);
        }
        pause_grid(&mut sum)?;
        self.drain()?;
        self.pin = None;
        self.pin = Pinned::open(self.ctx, need);
        self.failed = self.pin.is_none();
        Ok(!self.failed)
    }

    fn slice(&self, off: usize, len: usize) -> &[u8] {
        &self.pin.as_ref().expect("pinned stage").bytes()[off..off + len]
    }

    fn slice_mut(&mut self, off: usize, len: usize) -> &mut [u8] {
        &mut self.pin.as_mut().expect("pinned stage").bytes_mut()[off..off + len]
    }

    fn queue_bytes(&mut self, dev_ptr: u64, src: &[u8]) -> Result<(), Error> {
        let mut off = 0usize;
        while off < src.len() {
            let len = (src.len() - off).min(self.cap());
            if self.used + len > self.cap() {
                self.drain()?;
            }
            let at = self.used;
            self.slice_mut(at, len)
                .copy_from_slice(&src[off..off + len]);
            self.used = (at + len).next_multiple_of(ALIGN);
            self.ctx
                .queue_upload(dev_ptr + off as u64, self.slice(at, len))?;
            off += len;
        }
        Ok(())
    }

    /// Queues a download and marks its stage range.
    fn queue_download(&mut self, dev_ptr: u64, off: usize, len: usize) -> Result<(), Error> {
        // Callers bound `off + len` by stage capacity.
        let end = off + len;
        self.used = self.used.max(end.next_multiple_of(ALIGN));
        self.ctx
            .queue_download(dev_ptr, self.slice_mut(off, len))?;
        Ok(())
    }

    /// Stages `src` in pinned memory and queues async H2D DMA.
    #[cfg(test)]
    pub(crate) fn upload(&mut self, dev_ptr: u64, src: &[u8]) -> Result<bool, Error> {
        if self.ctx.unified()
            || src.len() < MIN_STAGE_BYTES
            || self.ctx.capturing()
            || !self.ensure(src.len(), None)?
        {
            return Ok(false);
        }
        self.queue_bytes(dev_ptr, src)?;
        Ok(true)
    }

    /// Downloads plain `slots` via pinned async DMA with one sync.
    pub(crate) fn download_many(
        &mut self,
        held: &Held,
        slots: &[Slot],
        sum: Grid<'_>,
    ) -> Result<Option<Vec<Tensor>>, Error> {
        if self.ctx.unified() || self.ctx.capturing() || slots.is_empty() {
            return Ok(None);
        }
        let mut total = 0usize;
        for &s in slots {
            if s.form.narrow() || s.form.block() != 1 || s.form.bytes(1) != s.form.dtype().bytes() {
                return Ok(None);
            }
            total += s.len * s.form.dtype().bytes();
        }
        if total < MIN_STAGE_BYTES {
            return Ok(None);
        }
        let mut out: Vec<_> = slots
            .iter()
            .map(|&s| Tensor::zeros(vec![s.len], s.form.dtype()))
            .collect();
        let mut spans: Vec<_> = slots
            .iter()
            .zip(&mut out)
            .map(|(&s, t)| (s, 0, t.bytes_mut()))
            .collect();
        Ok(self.download_spans(held, &mut spans, sum)?.then_some(out))
    }

    fn span_ptrs(
        &self,
        held: &Held,
        items: impl Iterator<Item = (Slot, usize, usize)>,
    ) -> Option<(Vec<u64>, usize)> {
        if self.ctx.unified() || self.ctx.capturing() {
            return None;
        }
        let (mut ptrs, mut aligned) = (Vec::new(), 0usize);
        for (slot, off, len) in items {
            let (buf, end) = (device_buf::<D>(held.get(slot)), off.checked_add(len)?);
            if buf.mapped().is_some()
                || end > held.span(slot)
                || slot.start().checked_add(end)? > buf.bytes()
            {
                return None;
            }
            ptrs.push(buf.device_ptr() + (slot.start() + off) as u64);
            aligned = aligned.saturating_add(len.next_multiple_of(ALIGN));
        }
        (!ptrs.is_empty()).then_some((ptrs, aligned))
    }

    /// Downloads arbitrary `(slot, byte_off, dst)` spans with batched pinned DMA.
    pub(crate) fn download_spans(
        &mut self,
        held: &Held,
        spans: &mut [(Slot, usize, &mut [u8])],
        sum: Grid<'_>,
    ) -> Result<bool, Error> {
        let Some((ptrs, aligned)) =
            self.span_ptrs(held, spans.iter().map(|&(s, o, ref d)| (s, o, d.len())))
        else {
            return Ok(false);
        };
        if !self.ensure(aligned.max(MIN_STAGE_BYTES), sum)? {
            return Ok(false);
        }
        self.drain()?;
        let mut i = 0usize;
        while i < spans.len() {
            let (start, mut cursor, mut batch) = (i, 0usize, Vec::new());
            if spans[i].2.len() > self.cap() {
                let (ptr, dst, mut off) = (ptrs[i], &mut *spans[i].2, 0usize);
                while off < dst.len() {
                    let len = (dst.len() - off).min(self.cap());
                    self.queue_download(ptr + off as u64, 0, len)?;
                    self.drain()?;
                    dst[off..off + len].copy_from_slice(self.slice(0, len));
                    off += len;
                }
                i += 1;
                continue;
            }
            while i < spans.len() {
                let (len, step) = (spans[i].2.len(), spans[i].2.len().next_multiple_of(ALIGN));
                if cursor + step > self.cap() {
                    break;
                }
                if len > 0 {
                    self.queue_download(ptrs[i], cursor, len)?;
                }
                batch.push((cursor, len));
                cursor += step;
                i += 1;
            }
            self.drain()?;
            for (k, (at, len)) in batch.into_iter().enumerate() {
                if len > 0 {
                    spans[start + k].2.copy_from_slice(self.slice(at, len));
                }
            }
        }
        Ok(true)
    }

    /// Uploads arbitrary `(slot, byte_off, src)` spans with batched pinned DMA.
    pub(crate) fn upload_spans(
        &mut self,
        held: &Held,
        spans: &[(Slot, usize, &[u8])],
        sum: Grid<'_>,
    ) -> Result<bool, Error> {
        let Some((ptrs, aligned)) =
            self.span_ptrs(held, spans.iter().map(|&(s, o, d)| (s, o, d.len())))
        else {
            return Ok(false);
        };
        if !self.ensure(aligned.max(MIN_STAGE_BYTES), sum)? {
            return Ok(false);
        }
        for (&(_, _, src), ptr) in spans.iter().zip(ptrs) {
            self.queue_bytes(ptr, src)?;
        }
        Ok(true)
    }
}

impl<D: Device> Drop for IoStage<D> {
    fn drop(&mut self) {
        // Queued copies read the pinned stage until they finish.
        if self.pin.is_some() && self.used > 0 && self.drain().is_err()
            && let Some(pin) = self.pin.take()
        {
            // Keep memory pinned if sync fails.
            std::mem::forget(pin);
        }
    }
}

impl<D: Device + Launch<Kernel = <D as Device>::Kernel>> Runner<D> {
    pub(crate) fn write_staged(
        &mut self,
        slot: Slot,
        src: View,
        mut sum: Grid<'_>,
    ) -> Result<(), Error> {
        self.check_ready()?;
        if !self.mx4_kn.entries.is_empty() && slot.form.name() == "mxfp4" {
            let ptr = self.buffer(slot).device_ptr() + slot.start() as u64;
            let span = self.base.held.span(slot);
            self.invalidate_mx4_kn(Some((ptr, span)), &mut sum)?;
        }
        let plain = slot.form.block() == 1
            && src.dtype() == slot.form.dtype()
            && slot.form.bytes(1) == src.dtype().bytes();
        if plain {
            let bytes = src.len() * src.dtype().bytes();
            // Length mismatch falls through to copy() which reports the error.
            if src.len() == slot.len
                && !self.ctx.unified()
                && !self.ctx.capturing()
                && bytes >= MIN_STAGE_BYTES
            {
                let raw = src.packed()?;
                if self.io_stage.borrow_mut().upload_spans(
                    &self.base.held,
                    &[(slot, 0, &raw)],
                    sum.as_deref_mut(),
                )? {
                    self.base.held.mark_slot_written(slot);
                    return Ok(());
                }
            }
            return Ok(copy(src, &mut self.base.held.view_mut(slot))?);
        }
        let (axes, dims) = slot.axes();
        let packed = slot.form.pack_shape(&axes[..dims], &src.to_f32()?);
        if is_var_weight(slot.form.name())
            && let Some(l) = self.base.plan.weights.iter().find(|l| l.slot == slot)
        {
            // Thread the grid so var-weight upload can pause before invalidation.
            return self.upload_weight_impl(l.weight, slot, &packed, sum);
        }
        self.base.held.upload(slot, &packed)
    }

    /// Reads a slot, draining staging on a cache miss.
    pub(crate) fn read_staged(&self, slot: Slot, sum: Grid<'_>) -> Result<Tensor, Error> {
        self.check_ready()?;
        let mut io = self.io_stage.borrow_mut();
        if let Some(mut v) = io.download_many(&self.base.held, &[slot], sum)? {
            return Ok(v.pop().expect("one output slot"));
        }
        io.drain()?;
        if !slot.form.narrow() {
            return Ok(self.base.held.view(slot).to_tensor()?);
        }
        let bytes = self.base.held.bytes(slot)?;
        Ok(Tensor::f32(vec![slot.len], slot.form.unpack_all(&bytes)))
    }

    pub(crate) fn read_many_staged(
        &self,
        slots: &[Slot],
        mut sum: Grid<'_>,
    ) -> Result<Vec<Tensor>, Error> {
        self.check_ready()?;
        if let Some(v) =
            self.io_stage
                .borrow_mut()
                .download_many(&self.base.held, slots, sum.as_deref_mut())?
        {
            return Ok(v);
        }
        let mut out = Vec::with_capacity(slots.len());
        for &slot in slots {
            out.push(self.read_staged(slot, sum.as_deref_mut())?);
        }
        Ok(out)
    }

    /// Device-to-device copy with MX4 invalidation and optional grid pause.
    pub(crate) fn copy_from_impl(
        &mut self,
        dst: Slot,
        dst_byte_off: usize,
        src_addr: u64,
        bytes: usize,
        mut sum: Grid<'_>,
    ) -> Result<(), Error> {
        self.check_ready()?;
        let span = self.base.held.span(dst);
        assert!(
            dst_byte_off.checked_add(bytes).is_some_and(|e| e <= span),
            "copy_from past slot"
        );
        let at = self.buffer(dst).device_ptr() + (dst.at(0) + dst_byte_off) as u64;
        self.invalidate_mx4_kn(Some((at, bytes)), &mut sum)?;
        self.base.held.mark_slot_written(dst);
        self.ctx.copy_d2d(at, src_addr, bytes)?;
        if bytes > 0 && at != src_addr {
            self.fence.mark(self.ctx, self.ctx.note_queued());
        }
        Ok(())
    }
}
