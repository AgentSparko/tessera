//! Device-side transient span stashing for sliced plan execution.

use crate::device::Runner;
use tessera_gpukit::device::{Device, DeviceBuffer};
use tessera_gpukit::launch::Launch;
use tessera_run::{Error, Run, slice};

/// Reusable device buffer holding live spans across slice boundaries.
pub(crate) struct FrameStash<D: Device> {
    buf: Option<DeviceBuffer<D>>,
    bytes: usize,
    token: Option<u64>,
}

impl<D: Device> Default for FrameStash<D> {
    fn default() -> Self {
        Self {
            buf: None,
            bytes: 0,
            token: None,
        }
    }
}

impl<D: Device> FrameStash<D> {
    /// Invalidates any saved token while keeping reusable capacity.
    pub(crate) fn invalidate(&mut self) {
        self.bytes = 0;
        self.token = None;
    }

    /// Drops the device allocation and invalidates any saved token.
    pub(crate) fn clear(&mut self) {
        self.buf = None;
        self.bytes = 0;
        self.token = None;
    }

    /// Drops the allocation when no slice token is active.
    pub(crate) fn drop_idle(&mut self) {
        if self.token.is_none() {
            self.clear();
        }
    }

    /// Bytes currently held by this stash buffer on device.
    pub(crate) fn alloc_bytes(&self) -> u64 {
        self.buf.as_ref().map_or(0, |b| b.size() as u64)
    }

    /// Allocated bytes held by a live stash token.
    pub(crate) fn live_bytes(&self) -> u64 {
        match self.token {
            Some(_) => self.alloc_bytes(),
            None => 0,
        }
    }

    fn ensure(&mut self, ctx: &D, need: usize, headroom: Option<usize>) -> Option<u64> {
        if need == 0 {
            if headroom.is_some_and(|h| self.alloc_bytes() > h as u64) {
                self.clear();
            }
            self.bytes = 0;
            return Some(0);
        }
        if let Some(cur) = self.buf.as_ref() {
            if cur.size() >= need && headroom.is_none_or(|h| cur.size() <= h) {
                self.bytes = need;
                return Some(cur.device_ptr());
            }
            self.clear();
        }
        let align = if need < (1 << 20) { 4096 } else { 1 << 20 };
        let cap = need.checked_next_multiple_of(align)?;
        if headroom.is_some_and(|h| cap > h) {
            return None;
        }
        self.buf = Some(DeviceBuffer::alloc(ctx, cap).ok()?);
        self.bytes = need;
        Some(self.buf.as_ref().expect("stash allocated").device_ptr())
    }
}

impl<D: Device + Launch<Kernel = <D as Device>::Kernel>> Runner<D> {
    fn validate_device_spans(&self, spans: &[(u32, usize, usize)]) -> Result<usize, Error> {
        let base = self.base();
        let total = slice::validate_spans(&base.plan.buffers, spans)?;
        let caps: Vec<usize> = base.held.bound().map(|b| b.bytes()).collect();
        slice::validate_spans(&caps, spans)?;
        for &(buf, _, _) in spans {
            if (buf as usize) >= self.ptrs.len() {
                return Err(Error::Sizing);
            }
        }
        Ok(total)
    }

    /// Copies `spans` from active plan buffers into device stash.
    pub(crate) fn stash_frame(
        &mut self,
        spans: &[(u32, usize, usize)],
    ) -> Result<Option<u64>, Error> {
        Run::check_ready(self)?;
        if self.pager.is_some() {
            self.stash.invalidate();
            return Ok(None);
        }
        let total = self.validate_device_spans(spans)?;
        let base = self.base();
        let plan_bytes: u64 = base.plan.buffers.iter().map(|&b| b as u64).sum();
        let used = plan_bytes.max(base.held.total())
            + base.beside
            + base.stage
            + self.mx4_kn.bytes()
            + self.tap_stage.alloc_bytes();
        let cur = self.stash.alloc_bytes();
        let target = if total == 0 {
            if cur > 0 && self.base.try_reserve(used.saturating_add(cur)).is_err() {
                self.stash.clear();
            }
            Some(0)
        } else if cur >= total as u64 && self.base.try_reserve(used.saturating_add(cur)).is_ok() {
            Some(cur as usize)
        } else {
            let align = if total < (1 << 20) { 4096 } else { 1 << 20 };
            total.checked_next_multiple_of(align).filter(|&cap| {
                self.base
                    .try_reserve(used.saturating_add(cap as u64))
                    .is_ok()
            })
        };
        let Some(headroom) = target else {
            self.stash.clear();
            self.sync_ledger();
            return Ok(None);
        };
        let Some(dst) = self.stash.ensure(self.ctx, total, Some(headroom)) else {
            self.stash.invalidate();
            self.sync_ledger();
            return Ok(None);
        };
        self.sync_ledger();
        let mut cursor = 0usize;
        for &(buf, off, len) in spans {
            if len == 0 {
                continue;
            }
            let src = self.ptrs[buf as usize] + off as u64;
            if let Err(e) = self.ctx.copy_d2d(dst + cursor as u64, src, len) {
                self.stash.invalidate();
                return Err(e.into());
            }
            cursor += len;
        }
        if total > 0
            && let Err(e) = self.ctx.finish()
        {
            self.stash.invalidate();
            return Err(e.into());
        }
        let tok = slice::next_stash_token();
        self.stash.token = Some(tok);
        Ok(Some(tok))
    }

    /// Restores stashed `spans` back into active plan buffers.
    pub(crate) fn restore_frame(
        &mut self,
        token: u64,
        spans: &[(u32, usize, usize)],
    ) -> Result<(), Error> {
        Run::check_ready(self)?;
        let total = self.validate_device_spans(spans)?;
        if self.stash.token != Some(token) || self.stash.bytes != total {
            return Err(Error::Sizing);
        }
        if total > 0 {
            let src = self
                .stash
                .buf
                .as_ref()
                .filter(|b| b.size() >= total)
                .ok_or(Error::Sizing)?
                .device_ptr();
            let mut cursor = 0usize;
            for &(buf, off, len) in spans {
                if len == 0 {
                    continue;
                }
                let dst = self.ptrs[buf as usize] + off as u64;
                self.ctx.copy_d2d(dst, src + cursor as u64, len)?;
                cursor += len;
            }
        }
        self.stash.invalidate();
        Ok(())
    }

    pub(crate) fn extra_bytes(&self) -> u64 {
        self.mx4_kn
            .bytes()
            .saturating_add(self.tap_stage.alloc_bytes())
            .saturating_add(self.stash.alloc_bytes())
    }

    pub(crate) fn sync_ledger(&self) {
        let attic = if self.base.device_memory {
            tessera_run::Run::attic_bytes(self)
        } else {
            0
        };
        self.base.sync_ledger_net(self.extra_bytes(), attic);
    }
}
