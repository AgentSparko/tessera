//! Pinned host staging for discrete GPU uploads and readbacks.

use super::{Runner, device_buf};
use tessera_gpukit::device::Device;
use tessera_gpukit::launch::Launch;
use tessera_lower::Slot;
use tessera_mem::{Backing, Tensor, View, copy};
use tessera_run::held::{Held, is_var_weight};
use tessera_run::{Error, Run};

/// Minimum transfer size (64 KiB) staged through pinned memory.
pub(crate) const MIN_STAGE_BYTES: usize = 64 * 1024;
/// Maximum pinned host staging buffer size per runner (32 MiB).
const MAX_STAGE_BYTES: usize = 32 * 1024 * 1024;
/// Alignment between queued slices in the staging buffer.
const ALIGN: usize = 256;

/// Reusable pinned host staging buffer for discrete GPU async DMA.
pub(crate) struct IoStage<D: Device> {
    ctx: &'static D,
    host: u64,
    cap: usize,
    used: usize,
    failed: bool,
}

impl<D: Device> IoStage<D> {
    pub(crate) fn new(ctx: &'static D) -> Self {
        Self {
            ctx,
            host: 0,
            cap: 0,
            used: 0,
            failed: false,
        }
    }

    pub(crate) fn has_pending(&self) -> bool {
        self.used > 0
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

    fn ensure(&mut self, want: usize) -> bool {
        if self.ctx.unified() || self.failed {
            return false;
        }
        let need = want
            .clamp(MIN_STAGE_BYTES, MAX_STAGE_BYTES)
            .next_power_of_two()
            .min(MAX_STAGE_BYTES);
        if self.host != 0 && self.cap >= need {
            return true;
        }
        if self.used > 0 {
            if self.ctx.finish().is_err() {
                return false;
            }
            self.used = 0;
        }
        if self.host != 0 {
            self.ctx.unpin(self.host);
            self.host = 0;
            self.cap = 0;
        }
        match self.ctx.pin(need) {
            Ok((host, _)) => {
                self.host = host;
                self.cap = need;
                true
            }
            Err(_) => {
                self.failed = true;
                false
            }
        }
    }

    fn slice(&self, off: usize, len: usize) -> &[u8] {
        debug_assert!(self.host != 0 && off + len <= self.cap);
        // SAFETY: `self.host` is a live `self.cap`-byte pinned allocation.
        unsafe { std::slice::from_raw_parts((self.host as *const u8).add(off), len) }
    }

    fn slice_mut(&mut self, off: usize, len: usize) -> &mut [u8] {
        debug_assert!(self.host != 0 && off + len <= self.cap);
        // SAFETY: `self.host` is live and exclusively borrowed for `self.cap` bytes.
        unsafe { std::slice::from_raw_parts_mut((self.host as *mut u8).add(off), len) }
    }

    /// Stages `src` in pinned memory and queues async H2D DMA.
    pub(crate) fn upload(&mut self, dev_ptr: u64, src: &[u8]) -> Result<bool, Error> {
        if self.ctx.unified() || src.len() < MIN_STAGE_BYTES || self.ctx.capturing() {
            return Ok(false);
        }
        if !self.ensure(src.len()) {
            return Ok(false);
        }
        let mut off = 0usize;
        while off < src.len() {
            let len = (src.len() - off).min(self.cap);
            if self.used + len > self.cap {
                self.drain()?;
            }
            let at = self.used;
            self.slice_mut(at, len)
                .copy_from_slice(&src[off..off + len]);
            let pinned = self.slice(at, len);
            self.ctx.queue_upload(dev_ptr + off as u64, pinned)?;
            self.used = (at + len).next_multiple_of(ALIGN);
            off += len;
        }
        Ok(true)
    }

    /// Downloads plain `slots` via pinned async DMA with one sync.
    pub(crate) fn download_many(
        &mut self,
        held: &Held,
        slots: &[Slot],
    ) -> Result<Option<Vec<Tensor>>, Error> {
        if self.ctx.unified() || self.ctx.capturing() || slots.is_empty() {
            return Ok(None);
        }
        let mut metas = Vec::with_capacity(slots.len());
        let mut total = 0usize;
        let mut aligned = 0usize;
        for &slot in slots {
            let plain = !slot.form.narrow()
                && slot.form.block() == 1
                && slot.form.bytes(1) == slot.form.dtype().bytes();
            if !plain {
                return Ok(None);
            }
            let buf = device_buf::<D>(held.get(slot));
            if buf.mapped().is_some() {
                return Ok(None);
            }
            let bytes = slot.len * slot.form.dtype().bytes();
            if slot
                .start()
                .checked_add(bytes)
                .is_none_or(|e| e > buf.bytes())
            {
                return Ok(None);
            }
            metas.push((buf.device_ptr() + slot.start() as u64, bytes, slot));
            total += bytes;
            aligned += bytes.next_multiple_of(ALIGN);
        }
        if total < MIN_STAGE_BYTES {
            return Ok(None);
        }
        if aligned <= MAX_STAGE_BYTES && self.ensure(aligned) {
            self.drain()?;
            let ctx = self.ctx;
            let mut cursor = 0usize;
            let mut spans = Vec::with_capacity(metas.len());
            for &(ptr, bytes, _) in &metas {
                if bytes > 0 {
                    let dst = self.slice_mut(cursor, bytes);
                    ctx.queue_download(ptr, dst)?;
                }
                spans.push((cursor, bytes));
                cursor += bytes.next_multiple_of(ALIGN);
            }
            ctx.finish()?;
            let mut out = Vec::with_capacity(metas.len());
            for ((_, _, slot), (at, bytes)) in metas.into_iter().zip(spans) {
                let mut t = Tensor::zeros(vec![slot.len], slot.form.dtype());
                if bytes > 0 {
                    t.bytes_mut().copy_from_slice(self.slice(at, bytes));
                }
                out.push(t);
            }
            return Ok(Some(out));
        }
        if !self.ensure(MAX_STAGE_BYTES) {
            return Ok(None);
        }
        self.drain()?;
        let ctx = self.ctx;
        let mut out = Vec::with_capacity(metas.len());
        for (ptr, bytes, slot) in metas {
            let mut t = Tensor::zeros(vec![slot.len], slot.form.dtype());
            let dst_all = t.bytes_mut();
            let mut off = 0usize;
            while off < bytes {
                let len = (bytes - off).min(self.cap);
                let pinned = self.slice_mut(0, len);
                ctx.queue_download(ptr + off as u64, pinned)?;
                ctx.finish()?;
                dst_all[off..off + len].copy_from_slice(self.slice(0, len));
                off += len;
            }
            out.push(t);
        }
        Ok(Some(out))
    }
}

impl<D: Device> Drop for IoStage<D> {
    fn drop(&mut self) {
        if self.host != 0 {
            if self.used > 0 {
                let _ = self.ctx.finish();
                self.used = 0;
            }
            self.ctx.unpin(self.host);
        }
    }
}

impl<D: Device + Launch<Kernel = <D as Device>::Kernel>> Runner<D> {
    pub(super) fn write_staged(&mut self, slot: Slot, src: View) -> Result<(), Error> {
        self.check_ready()?;
        let plain = slot.form.block() == 1
            && src.dtype() == slot.form.dtype()
            && slot.form.bytes(1) == src.dtype().bytes();
        if plain {
            let bytes = src.len() * src.dtype().bytes();
            if !self.ctx.unified() && !self.ctx.capturing() && bytes >= MIN_STAGE_BYTES {
                let (mapped, ptr, cap) = {
                    let buf = self.buffer(slot);
                    (buf.mapped().is_some(), buf.device_ptr(), buf.bytes())
                };
                if !mapped && slot.start().checked_add(bytes).is_some_and(|e| e <= cap) {
                    let raw = src.packed()?;
                    if raw.len() <= self.base.held.span(slot)
                        && self
                            .io_stage
                            .borrow_mut()
                            .upload(ptr + slot.start() as u64, &raw)?
                    {
                        self.base.held.mark_slot_written(slot);
                        return Ok(());
                    }
                }
            }
            return Ok(copy(src, &mut self.base.held.view_mut(slot))?);
        }
        let (axes, dims) = slot.axes();
        let packed = slot.form.pack_shape(&axes[..dims], &src.to_f32()?);
        if is_var_weight(slot.form.name())
            && let Some(l) = self.base.plan.weights.iter().find(|l| l.slot == slot)
        {
            return self.upload_weight(l.weight, slot, &packed);
        }
        self.base.held.upload(slot, &packed)
    }

    pub(super) fn read_staged(&self, slot: Slot) -> Result<Tensor, Error> {
        self.check_ready()?;
        if let Some(mut v) = self
            .io_stage
            .borrow_mut()
            .download_many(&self.base.held, &[slot])?
        {
            return Ok(v.pop().expect("one output slot"));
        }
        if self.io_stage.borrow().has_pending() {
            self.io_stage.borrow_mut().drain()?;
        }
        if !slot.form.narrow() {
            return Ok(self.base.held.view(slot).to_tensor()?);
        }
        let bytes = self.base.held.bytes(slot)?;
        Ok(Tensor::f32(vec![slot.len], slot.form.unpack_all(&bytes)))
    }

    pub(super) fn read_many_staged(&self, slots: &[Slot]) -> Result<Vec<Tensor>, Error> {
        self.check_ready()?;
        if let Some(v) = self
            .io_stage
            .borrow_mut()
            .download_many(&self.base.held, slots)?
        {
            return Ok(v);
        }
        slots.iter().map(|&s| self.read_staged(s)).collect()
    }
}
