//! Device-side tap staging operations for speculative skip cooldowns.

use crate::{Error, Run};
use tessera_lower::Slot;

/// Operation on a runner's per-slot device tap stage.
pub enum TapStageOp<'a> {
    /// Checks whether `slot` already holds at least `min_bytes`.
    Probe { slot: u32, min_bytes: usize },
    /// Ensures a staging buffer of `bytes` for `slot`.
    Alloc { slot: u32, bytes: usize },
    /// Copies `bytes` from `src_addr` into `slot` at `dst_off`.
    Copy {
        slot: u32,
        epoch: u64,
        dst_off: usize,
        src_addr: u64,
        bytes: usize,
    },
    /// Uploads host `src` bytes into `slot` at `dst_off`.
    Write {
        slot: u32,
        epoch: u64,
        dst_off: usize,
        src: &'a [u8],
    },
    /// Downloads staged bytes for `slot` into `dst`.
    Read {
        slot: u32,
        epoch: u64,
        dst: &'a mut [u8],
    },
    /// Marks `slot`'s staged rows idle while retaining capacity.
    Release { slot: u32, epoch: u64 },
    /// Releases `slot`'s device tap staging buffer.
    Drop { slot: u32 },
}

/// Outcome of a `Run::tap_stage` operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TapStageOut {
    Unsupported,
    Addr { ptr: u64, epoch: u64 },
    Done,
}

/// Tapped states on device or host, row-major f32.
pub enum TapsBuf {
    Device { slot: Slot, addr: u64, rows: usize },
    Host(Vec<f32>),
}

/// Borrowed tap rows on device or host.
#[derive(Clone, Copy)]
pub enum TapsIn<'a> {
    Device {
        addr: u64,
        rows: usize,
        stride: usize,
    },
    Host(&'a [f32]),
}

impl TapsBuf {
    pub fn as_in(&self) -> TapsIn<'_> {
        self.as_in_from(0, 0)
    }

    pub fn as_in_from(&self, skip: usize, width: usize) -> TapsIn<'_> {
        match self {
            TapsBuf::Device { addr, rows, .. } => {
                let (s, off) = (skip.min(*rows), (skip.min(*rows) * width * 4) as u64);
                TapsIn::Device {
                    addr: *addr + off,
                    rows: *rows - s,
                    stride: 0,
                }
            }
            TapsBuf::Host(v) => TapsIn::Host(&v[(skip * width).min(v.len())..]),
        }
    }

    pub fn keep_rows(&mut self, keep: usize, width: usize) {
        match self {
            TapsBuf::Device { rows, .. } => *rows = keep,
            TapsBuf::Host(v) => v.truncate(keep * width),
        }
    }

    /// Number of rows currently held in this buffer.
    pub fn rows(&self, width: usize) -> usize {
        match self {
            TapsBuf::Device { rows, .. } => *rows,
            TapsBuf::Host(v) => v.len().checked_div(width).unwrap_or(0),
        }
    }

    pub fn into_host(self, runner: &dyn Run, width: usize) -> Result<Vec<f32>, Error> {
        match self {
            TapsBuf::Host(v) => Ok(v),
            TapsBuf::Device { slot, rows, .. } => {
                let raw = runner.read(slot)?;
                let floats = raw.floats()?;
                Ok(floats[..rows * width].to_vec())
            }
        }
    }

    /// Selects `indices` rows, keeping device zero-copy when contiguous.
    pub fn select_rows(
        mut self,
        runner: &dyn Run,
        indices: &[usize],
        width: usize,
    ) -> Result<Self, Error> {
        if width == 0 && !indices.is_empty() {
            return Err(Error::Sizing);
        }
        let len = self.rows(width);
        if indices.iter().any(|&i| i >= len) {
            return Err(Error::Sizing);
        }
        if indices.iter().enumerate().all(|(pos, &idx)| idx == pos) {
            self.keep_rows(indices.len(), width);
            return Ok(self);
        }
        let host = self.into_host(runner, width)?;
        let cap = indices.len().checked_mul(width).ok_or(Error::Sizing)?;
        let mut out = Vec::with_capacity(cap);
        for &idx in indices {
            let lo = idx.checked_mul(width).ok_or(Error::Sizing)?;
            let hi = lo.checked_add(width).ok_or(Error::Sizing)?;
            if hi > host.len() {
                return Err(Error::Sizing);
            }
            out.extend_from_slice(&host[lo..hi]);
        }
        Ok(TapsBuf::Host(out))
    }
}

/// Default max rows staged on device per slot.
pub const DEFAULT_STAGE_ROWS: usize = 32;
