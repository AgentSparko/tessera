//! Per-slot device tap staging buffers for speculative skip cooldowns.

use crate::device::Runner;
use std::collections::HashMap;
use tessera_gpukit::device::{Device, DeviceBuffer};
use tessera_gpukit::launch::Launch;
use tessera_run::{Error, Run, Sum, TapStageOp, TapStageOut};

pub(crate) fn is_alloc_oom(err: &dyn std::fmt::Display) -> bool {
    tessera_gpukit::is_oom_message(&err.to_string())
}

struct SlotStage<D: Device> {
    buf: DeviceBuffer<D>,
    epoch: u64,
    live: bool,
}

/// Reusable per-slot device buffers holding skipped target taps.
pub(crate) struct TapStage<D: Device> {
    slots: HashMap<u32, SlotStage<D>>,
    next_epoch: u64,
}

impl<D: Device> Default for TapStage<D> {
    fn default() -> Self {
        Self {
            slots: HashMap::new(),
            next_epoch: 1,
        }
    }
}

impl<D: Device> TapStage<D> {
    /// Bytes currently held across all slot staging buffers.
    pub(crate) fn alloc_bytes(&self) -> u64 {
        self.slots.values().map(|s| s.buf.size() as u64).sum()
    }

    /// Bytes held by live slot staging buffers.
    pub(crate) fn live_bytes(&self) -> u64 {
        self.slots
            .values()
            .filter(|s| s.live)
            .map(|s| s.buf.size() as u64)
            .sum()
    }

    /// Drops idle slot staging buffers after finishing queued work.
    pub(crate) fn drop_idle(
        &mut self,
        ctx: &D,
        sum: Option<&mut (dyn Sum + 'static)>,
    ) -> Result<bool, Error> {
        if !self.slots.values().any(|s| !s.live) {
            return Ok(false);
        }
        if let Some(g) = sum {
            g.pause()?;
        }
        ctx.finish()?;
        self.slots.retain(|_, s| s.live);
        Ok(true)
    }
}

impl<D: Device + Launch<Kernel = <D as Device>::Kernel>> Runner<D> {
    /// Handles a per-slot device tap staging operation.
    pub(crate) fn run_tap_stage(&mut self, op: TapStageOp<'_>) -> Result<TapStageOut, Error> {
        match op {
            TapStageOp::Probe { slot, min_bytes } => {
                let hit = self
                    .tap_stage
                    .slots
                    .get(&slot)
                    .is_some_and(|s| s.buf.size() >= min_bytes);
                Ok(if hit {
                    TapStageOut::Done
                } else {
                    TapStageOut::Unsupported
                })
            }
            TapStageOp::Alloc { slot, bytes } => self.alloc_tap_stage(slot, bytes),
            TapStageOp::Copy {
                slot,
                epoch,
                dst_off,
                src_addr,
                bytes,
            } => self.copy_tap_stage(slot, epoch, dst_off, src_addr, bytes),
            TapStageOp::Write {
                slot,
                epoch,
                dst_off,
                src,
            } => self.write_tap_stage(slot, epoch, dst_off, src),
            TapStageOp::Read { slot, epoch, dst } => self.read_tap_stage(slot, epoch, dst),
            TapStageOp::Release { slot, epoch } => {
                if let Some(ent) = self.tap_stage.slots.get_mut(&slot)
                    && ent.epoch == epoch
                {
                    ent.live = false;
                }
                Ok(TapStageOut::Done)
            }
            TapStageOp::Drop { slot } => {
                if self.tap_stage.slots.contains_key(&slot) {
                    self.ctx.finish()?;
                    self.tap_stage.slots.remove(&slot);
                    self.sync_ledger();
                }
                Ok(TapStageOut::Done)
            }
        }
    }

    fn alloc_tap_stage(&mut self, slot: u32, bytes: usize) -> Result<TapStageOut, Error> {
        Run::check_ready(self)?;
        if bytes == 0 || self.pager.is_some() {
            return Ok(TapStageOut::Unsupported);
        }
        if let Some(cur) = self.tap_stage.slots.get_mut(&slot)
            && cur.buf.size() >= bytes
        {
            let epoch = self.tap_stage.next_epoch;
            self.tap_stage.next_epoch = epoch.wrapping_add(1).max(1);
            cur.epoch = epoch;
            cur.live = false;
            return Ok(TapStageOut::Addr {
                ptr: cur.buf.device_ptr(),
                epoch,
            });
        }
        let Some(cap) = bytes.checked_next_multiple_of(4096) else {
            return Ok(TapStageOut::Unsupported);
        };
        let old = self
            .tap_stage
            .slots
            .get(&slot)
            .map_or(0, |s| s.buf.size() as u64);
        let base = self.base();
        let plan_bytes: u64 = base.plan.buffers.iter().map(|&b| b as u64).sum();
        let used = plan_bytes.max(base.held.total())
            + base.beside
            + base.stage
            + self.mx4_kn.bytes()
            + self.stash.alloc_bytes()
            + self.tap_stage.alloc_bytes().saturating_sub(old);
        if self
            .base
            .try_reserve(used.saturating_add(cap as u64))
            .is_err()
        {
            return Ok(TapStageOut::Unsupported);
        }
        if old > 0 {
            if let Err(e) = self.ctx.finish() {
                self.sync_ledger();
                return Err(e.into());
            }
            self.tap_stage.slots.remove(&slot);
        }
        let buf = match DeviceBuffer::alloc(self.ctx, cap) {
            Ok(buf) => buf,
            Err(e) if is_alloc_oom(&e) => {
                self.sync_ledger();
                return Ok(TapStageOut::Unsupported);
            }
            Err(e) => {
                self.sync_ledger();
                return Err(e.into());
            }
        };
        let ptr = buf.device_ptr();
        let epoch = self.tap_stage.next_epoch;
        self.tap_stage.next_epoch = epoch.wrapping_add(1).max(1);
        self.tap_stage.slots.insert(
            slot,
            SlotStage {
                buf,
                epoch,
                live: false,
            },
        );
        self.sync_ledger();
        Ok(TapStageOut::Addr { ptr, epoch })
    }

    fn copy_tap_stage(
        &mut self,
        slot: u32,
        epoch: u64,
        dst_off: usize,
        src_addr: u64,
        bytes: usize,
    ) -> Result<TapStageOut, Error> {
        Run::check_ready(self)?;
        let ent = self.tap_stage.slots.get_mut(&slot).ok_or(Error::Sizing)?;
        if ent.epoch != epoch
            || !dst_off
                .checked_add(bytes)
                .is_some_and(|e| e <= ent.buf.size())
        {
            return Err(Error::Sizing);
        }
        if bytes > 0 {
            let at = ent.buf.device_ptr() + dst_off as u64;
            self.ctx.copy_d2d(at, src_addr, bytes)?;
            if at != src_addr {
                self.fence.mark(self.ctx, self.ctx.note_queued());
            }
        }
        ent.live = true;
        Ok(TapStageOut::Done)
    }

    fn write_tap_stage(
        &mut self,
        slot: u32,
        epoch: u64,
        dst_off: usize,
        src: &[u8],
    ) -> Result<TapStageOut, Error> {
        Run::check_ready(self)?;
        let ent = self.tap_stage.slots.get_mut(&slot).ok_or(Error::Sizing)?;
        if ent.epoch != epoch
            || !dst_off
                .checked_add(src.len())
                .is_some_and(|e| e <= ent.buf.size())
        {
            return Err(Error::Sizing);
        }
        if !src.is_empty() {
            let at = ent.buf.device_ptr() + dst_off as u64;
            self.ctx.upload(at, src)?;
        }
        ent.live = true;
        Ok(TapStageOut::Done)
    }

    fn read_tap_stage(&self, slot: u32, epoch: u64, dst: &mut [u8]) -> Result<TapStageOut, Error> {
        if self.poisoned {
            return Err(Error::Inconsistent);
        }
        self.fence.check_access(self.ctx)?;
        let ent = self.tap_stage.slots.get(&slot).ok_or(Error::Sizing)?;
        if ent.epoch != epoch || dst.len() > ent.buf.size() {
            return Err(Error::Sizing);
        }
        if !dst.is_empty() {
            self.ctx.finish()?;
            ent.buf.read_bytes(dst)?;
        }
        Ok(TapStageOut::Done)
    }
}
