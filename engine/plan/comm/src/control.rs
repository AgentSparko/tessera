//! Low-latency RDMA control transport with symmetric fallback for large payloads.

use crate::fabric::HEADER;
use crate::{Error, Transport};

/// Slot capacity in bytes for the RDMA control channel.
pub const CONTROL_CAPACITY: usize = 1 << 20;
/// Max inline payload bytes on the RDMA control channel.
pub const CONTROL_MAX_INLINE: usize = CONTROL_CAPACITY - HEADER - 1;

/// Tag: payload carried inline in the fast transport.
const TAG_INLINE: u8 = 0;
/// Tag: at least one rank spilled to slow transport.
const TAG_SPILL: u8 = 1;

/// Routes small control exchanges over `fast`, spilling large rounds.
pub struct ControlTransport<F, S> {
    fast: F,
    slow: S,
    max_inline: usize,
    scratch: Vec<u8>,
}

impl<F: Transport, S: Transport> ControlTransport<F, S> {
    /// Wraps `fast` up to `max_inline` bytes and `slow` otherwise.
    pub fn new(fast: F, slow: S, max_inline: usize) -> Result<Self, Error> {
        if fast.rank() != slow.rank() || fast.ranks() != slow.ranks() {
            return Err(Error::Fit(format!(
                "control transport mismatch: fast ({}/{}) vs slow ({}/{})",
                fast.rank(),
                fast.ranks(),
                slow.rank(),
                slow.ranks()
            )));
        }
        let need = max_inline
            .checked_add(1)
            .ok_or_else(|| Error::Fit("control max_inline overflow".into()))?;
        if let Some(cap) = fast.max_exchange()
            && need > cap
        {
            return Err(Error::Fit(format!(
                "control inline {need} exceeds fast capacity {cap}"
            )));
        }
        Ok(Self {
            fast,
            slow,
            max_inline,
            scratch: Vec::with_capacity(need.min(CONTROL_CAPACITY)),
        })
    }
}

impl<F: Transport, S: Transport> Transport for ControlTransport<F, S> {
    fn rank(&self) -> u32 {
        self.fast.rank()
    }

    fn ranks(&self) -> u32 {
        self.fast.ranks()
    }

    fn max_exchange(&self) -> Option<usize> {
        self.slow.max_exchange()
    }

    fn exchange(&mut self, mine: &[u8]) -> Result<Vec<Vec<u8>>, Error> {
        let frames = if mine.len() <= self.max_inline {
            self.scratch.clear();
            self.scratch.push(TAG_INLINE);
            self.scratch.extend_from_slice(mine);
            self.fast.exchange(&self.scratch)?
        } else {
            self.fast.exchange(&[TAG_SPILL])?
        };
        let mut spill = false;
        for (r, frame) in frames.iter().enumerate() {
            match frame.first().copied() {
                Some(TAG_INLINE) => {}
                Some(TAG_SPILL) => spill = true,
                other => {
                    return Err(Error::Link(format!(
                        "rank {r} sent invalid control tag {other:?}"
                    )));
                }
            }
        }
        if spill {
            return self.slow.exchange(mine);
        }
        let mut out = Vec::with_capacity(frames.len());
        for mut frame in frames {
            frame.remove(0);
            out.push(frame);
        }
        Ok(out)
    }
}
