//! Draws and verify redraws from device logits.

use super::Runner;
mod screened;
pub(super) use screened::Samplers;
use screened::ScreenedHead;

use tessera_gpukit::backend::Backend;
use tessera_gpukit::device::Device;
use tessera_gpukit::launch::Launch;
use tessera_graph::DType;
use tessera_lower::Slot;
use tessera_run::run::Run;
use tessera_run::{DeviceSampler, Drawn, Error, SampleRow, VerifyRow};

const SCREEN_AB_KERNEL: &str = "cuda_dh_screen_ab";

impl<D: Device + Launch<Kernel = <D as Device>::Kernel>> Runner<D> {
    pub(super) fn can_sample_draws(&self) -> bool {
        matches!(D::BACKEND, Backend::Cuda | Backend::Rocm)
            && !matches!(self.sampler.plain, Some(None))
    }

    /// Prepares screened sampling state if supported on this device.
    pub(super) fn can_screen_draws(&mut self, rows: usize, vocab: usize) -> bool {
        self.sampler.ensure_screened(self.ctx, rows, vocab)
    }

    /// Device geometry if `slot` holds `cuda_dh_screen_ab` bounds.
    fn screened_head(&self, slot: Slot, vocab: usize) -> Result<Option<ScreenedHead>, Error> {
        self.check_ready()?;
        let (lo, hi) = (
            slot.at(0),
            slot.at(0).saturating_add(slot.form.bytes(slot.len)),
        );
        let overlaps = |w: Slot| {
            let (wl, wh) = (w.at(0), w.at(0).saturating_add(w.form.bytes(w.len)));
            w.buffer == slot.buffer && (lo == wl || (lo < wh && wl < hi))
        };
        let Some(step) = self
            .base
            .plan
            .steps
            .iter()
            .find(|s| s.kernel.name() == SCREEN_AB_KERNEL && overlaps(s.write))
        else {
            return Ok(None);
        };
        let bad = || tessera_gpukit::Error::Gpu("invalid screened head slot").into();
        if step.write != slot || D::BACKEND != Backend::Cuda || !self.can_sample_rows() {
            return Err(bad());
        }
        let [_, _, w_slot] = step.reads[..] else {
            return Err(bad());
        };
        let sizes = step.kernel.sizes();
        let [plan_rows, n, k] = sizes[..] else {
            return Err(bad());
        };
        if n != vocab || plan_rows == 0 || k == 0 || !slot.len.is_multiple_of(plan_rows) {
            return Err(bad());
        }
        let per_row = slot.len / plan_rows;
        let base = 2 * vocab + k;
        if per_row <= base || !(per_row - base).is_multiple_of(2) {
            return Err(bad());
        }
        let tiles = (per_row - base) / 2;
        Ok(Some(ScreenedHead {
            w_bf16_ptr: self.slot_ptr(w_slot),
            ab_ptr: self.slot_ptr(slot),
            plan_rows,
            vocab,
            k,
            tiles,
        }))
    }

    /// Device address and BF16 flag if logits fit.
    fn sample_ptr(&self, slot: Slot, len: usize) -> Result<Option<(u64, bool)>, Error> {
        self.check_ready()?;
        if len > slot.len {
            let short = tessera_gpukit::Error::Gpu("the logits slot is shorter than its rows");
            return Err(short.into());
        }
        let bf16 = match slot.form.dtype() {
            DType::F32 => false,
            DType::Bf16 if D::BACKEND == Backend::Cuda => true,
            _ => return Ok(None),
        };
        if !self.can_sample_rows() || slot.form.narrow() {
            return Ok(None);
        }
        Ok(Some((self.slot_ptr(slot), bf16)))
    }

    /// One draw per row, or `None` for the host.
    pub(super) fn draw_rows(
        &mut self,
        slot: Slot,
        vocab: usize,
        rows: &[SampleRow],
    ) -> Result<Option<Vec<u32>>, Error> {
        let head = self.screened_head(slot, vocab)?;
        let out = match head {
            Some(h) => self.sampler.draw_screened(self.ctx, h, rows)?,
            None => match self.sample_ptr(slot, rows.len() * vocab)? {
                Some((ptr, bf16)) => DeviceSampler::draw_in(
                    &mut self.sampler.plain,
                    self.ctx,
                    (ptr, vocab, bf16),
                    rows,
                )?,
                None => None,
            },
        };
        Ok(out)
    }

    /// Queues one draw per row into device pointer `dst`.
    pub(super) fn draw_rows_into(
        &mut self,
        slot: Slot,
        vocab: usize,
        rows: &[SampleRow],
        dst: u64,
        param_slot: (usize, usize),
    ) -> Result<bool, Error> {
        let Some((ptr, bf16)) = self.sample_ptr(slot, rows.len() * vocab)? else {
            return Ok(false);
        };
        let ok = DeviceSampler::draw_into_in(
            &mut self.sampler.plain,
            self.ctx,
            (ptr, vocab, bf16),
            rows,
            dst,
            param_slot,
        )?;
        if ok && !rows.is_empty() {
            self.fence.mark(self.ctx, self.ctx.note_queued());
        }
        Ok(ok)
    }

    /// Each verify row's redraw, or `None` for the host.
    pub(super) fn verify_draws(
        &mut self,
        slot: Slot,
        vocab: usize,
        rows: &[VerifyRow],
    ) -> Result<Option<Vec<Drawn>>, Error> {
        if let Some(h) = self.screened_head(slot, vocab)? {
            return Ok(self.sampler.verify_screened(self.ctx, h, rows)?);
        }
        let end = rows.iter().map(|r| r.row as usize + 1).max().unwrap_or(0);
        let Some((ptr, bf16)) = self.sample_ptr(slot, end * vocab)? else {
            return Ok(None);
        };
        Ok(DeviceSampler::verify_in(
            &mut self.sampler.plain,
            self.ctx,
            (ptr, vocab, bf16),
            rows,
        )?)
    }
}
