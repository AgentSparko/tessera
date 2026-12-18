//! Tap rows staged on device across skipped drafting rounds.

use tessera_run::{Error, Run, TapStageOp, TapStageOut, TapsBuf, TapsIn};

/// Copies rows `[row_off .. row_off + rows)` into host `dst`.
fn append_host_slice(
    dst: &mut Vec<f32>,
    raw: &TapsBuf,
    cached_host: &mut Option<Vec<f32>>,
    runner: &dyn Run,
    (row_off, rows, width): (usize, usize, usize),
) -> Result<(), Error> {
    if rows == 0 {
        return Ok(());
    }
    let lo = row_off.checked_mul(width).ok_or(Error::Sizing)?;
    let span = rows.checked_mul(width).ok_or(Error::Sizing)?;
    let hi = lo.checked_add(span).ok_or(Error::Sizing)?;
    match raw {
        TapsBuf::Host(v) => {
            if hi > v.len() {
                return Err(Error::Sizing);
            }
            dst.extend_from_slice(&v[lo..hi]);
        }
        TapsBuf::Device { slot, .. } => {
            if cached_host.is_none() {
                let data = runner.read(*slot)?;
                let floats = data.floats()?;
                *cached_host = Some(floats.to_vec());
            }
            let buf = cached_host.as_deref().expect("cached host taps");
            if hi > buf.len() {
                return Err(Error::Sizing);
            }
            dst.extend_from_slice(&buf[lo..hi]);
        }
    }
    Ok(())
}

/// Accumulates skipped target taps on device via D2D copy.
pub struct StagedTaps {
    slot: u32,
    max_rows: usize,
    cap_rows: usize,
    dev_addr: Option<u64>,
    dev_gen: u64,
    dev_rows: usize,
    host: Vec<f32>,
    d2d_copies: u64,
    host_fallbacks: u64,
}

impl StagedTaps {
    /// Creates an empty stage for `slot` bounded by `max_rows`.
    pub fn new(slot: u32, max_rows: usize) -> Self {
        Self {
            slot,
            max_rows,
            cap_rows: 0,
            dev_addr: None,
            dev_gen: 0,
            dev_rows: 0,
            host: Vec::new(),
            d2d_copies: 0,
            host_fallbacks: 0,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.dev_rows == 0 && self.host.is_empty()
    }

    pub fn is_device(&self) -> bool {
        self.dev_rows > 0
    }

    pub fn rows(&self, width: usize) -> usize {
        if self.dev_rows > 0 {
            self.dev_rows
        } else {
            self.host.len().checked_div(width).unwrap_or(0)
        }
    }

    /// Borrowed view of staged rows on device or host.
    pub fn as_in(&self) -> Result<TapsIn<'_>, Error> {
        if self.dev_rows > 0 {
            let addr = self.dev_addr.ok_or(Error::Sizing)?;
            Ok(TapsIn::Device {
                addr,
                rows: self.dev_rows,
                stride: 0,
            })
        } else {
            Ok(TapsIn::Host(&self.host))
        }
    }

    /// Clears staged rows while retaining reusable device capacity.
    pub fn clear(&mut self) {
        self.dev_rows = 0;
        self.host.clear();
    }

    /// Marks device rows idle and clears staged state.
    pub fn release(&mut self, stage: &mut dyn Run) {
        if self.dev_gen != 0 {
            let _ = stage.tap_stage(TapStageOp::Release {
                slot: self.slot,
                epoch: self.dev_gen,
            });
        }
        self.clear();
    }

    /// Drops the slot's device staging allocation after draining.
    pub fn drop_device(&mut self, stage: &mut dyn Run) -> Result<(), Error> {
        if self.dev_addr.is_some() {
            stage.tap_stage(TapStageOp::Drop { slot: self.slot })?;
            self.dev_addr = None;
            self.dev_gen = 0;
            self.cap_rows = 0;
        }
        Ok(())
    }

    /// Returns and resets `(d2d_copies, host_fallbacks)` counters.
    pub fn take_stats(&mut self) -> (u64, u64) {
        let out = (self.d2d_copies, self.host_fallbacks);
        self.d2d_copies = 0;
        self.host_fallbacks = 0;
        out
    }

    /// Moves any device-staged rows onto host memory.
    pub fn drain_host(&mut self, stage: &mut dyn Run, width: usize) -> Result<(), Error> {
        if self.dev_rows == 0 {
            return Ok(());
        }
        let n = self.dev_rows.checked_mul(width).ok_or(Error::Sizing)?;
        let bytes = n.checked_mul(4).ok_or(Error::Sizing)?;
        let mut raw = vec![0u8; bytes];
        stage.tap_stage(TapStageOp::Read {
            slot: self.slot,
            epoch: self.dev_gen,
            dst: &mut raw,
        })?;
        let _ = stage.tap_stage(TapStageOp::Release {
            slot: self.slot,
            epoch: self.dev_gen,
        });
        self.host.reserve(n);
        for &c in raw.as_chunks::<4>().0 {
            self.host.push(f32::from_le_bytes(c));
        }
        self.dev_rows = 0;
        self.host_fallbacks += 1;
        Ok(())
    }

    /// Appends rows `[row_off .. row_off + rows)` via D2D or host.
    #[allow(clippy::too_many_arguments)]
    pub fn push_slice(
        &mut self,
        stage: &mut dyn Run,
        target: &dyn Run,
        raw: &TapsBuf,
        cached_host: &mut Option<Vec<f32>>,
        (row_off, rows, width): (usize, usize, usize),
    ) -> Result<(), Error> {
        if rows == 0 {
            return Ok(());
        }
        if width == 0 {
            return Err(Error::Sizing);
        }
        if let TapsBuf::Device {
            addr,
            rows: raw_rows,
            ..
        } = *raw
        {
            if !row_off.checked_add(rows).is_some_and(|e| e <= raw_rows) {
                return Err(Error::Sizing);
            }
            if self.host.is_empty()
                && let Some(new_rows) = self.dev_rows.checked_add(rows)
                && new_rows <= self.max_rows
            {
                if self.dev_rows == 0 {
                    self.dev_addr = None;
                    self.dev_gen = 0;
                    self.cap_rows = 0;
                    if let Some(bytes) = self
                        .max_rows
                        .checked_mul(width)
                        .and_then(|n| n.checked_mul(4))
                        && let TapStageOut::Addr { ptr, epoch } =
                            stage.tap_stage(TapStageOp::Alloc {
                                slot: self.slot,
                                bytes,
                            })?
                    {
                        self.dev_addr = Some(ptr);
                        self.dev_gen = epoch;
                        self.cap_rows = self.max_rows;
                    }
                }
                if self.dev_addr.is_some() && new_rows <= self.cap_rows {
                    let row_bytes = width.checked_mul(4).ok_or(Error::Sizing)?;
                    let dst_off = self.dev_rows.checked_mul(row_bytes).ok_or(Error::Sizing)?;
                    let src_off = row_off.checked_mul(row_bytes).ok_or(Error::Sizing)?;
                    let src_addr = addr.checked_add(src_off as u64).ok_or(Error::Sizing)?;
                    let bytes = rows.checked_mul(row_bytes).ok_or(Error::Sizing)?;
                    stage.tap_stage(TapStageOp::Copy {
                        slot: self.slot,
                        epoch: self.dev_gen,
                        dst_off,
                        src_addr,
                        bytes,
                    })?;
                    self.dev_rows = new_rows;
                    self.d2d_copies += 1;
                    return Ok(());
                }
            }
            if self.dev_rows > 0 {
                self.drain_host(stage, width)?;
            } else {
                self.host_fallbacks += 1;
            }
            return append_host_slice(
                &mut self.host,
                raw,
                cached_host,
                target,
                (row_off, rows, width),
            );
        }
        if self.dev_rows > 0 {
            self.drain_host(stage, width)?;
        }
        append_host_slice(
            &mut self.host,
            raw,
            cached_host,
            target,
            (row_off, rows, width),
        )
    }
}

/// Preserves target hidden-state taps across skipped drafting rounds.
pub struct TapAccum {
    ctx_pos: usize,
    skip: usize,
    live: Option<TapsBuf>,
    staged: StagedTaps,
}

impl TapAccum {
    /// Starts tap tracking from final prefill chunk taps.
    pub fn new(ctx_pos: usize, skip: usize, live: TapsBuf, max_stage_rows: usize) -> Self {
        Self {
            ctx_pos,
            skip,
            live: Some(live),
            staged: StagedTaps::new(0, max_stage_rows),
        }
    }

    pub fn ctx_pos(&self) -> usize {
        self.ctx_pos
    }

    /// Whether no staged taps await a flush.
    pub fn is_live_only(&self) -> bool {
        self.staged.is_empty() && self.live.is_some()
    }

    /// Whether staged rows currently reside on device.
    pub fn is_device_staged(&self) -> bool {
        self.staged.is_device()
    }

    /// Copies transient live taps into the stage before skipping.
    pub fn materialize(
        &mut self,
        stage: &mut dyn Run,
        target: &dyn Run,
        width: usize,
    ) -> Result<(), Error> {
        let Some(taps) = self.live.take() else {
            return Ok(());
        };
        let skip = self.skip;
        self.skip = 0;
        let rows = taps.rows(width).saturating_sub(skip);
        let mut cache = None;
        self.staged
            .push_slice(stage, target, &taps, &mut cache, (skip, rows, width))
    }

    /// Prepares staged or live taps for flushing up to `d_start`.
    pub fn prepare_flush(
        &mut self,
        stage: &mut dyn Run,
        target: &dyn Run,
        width: usize,
        d_start: usize,
    ) -> Result<usize, Error> {
        let n_new = d_start.checked_sub(self.ctx_pos).ok_or(Error::Sizing)?;
        if !self.is_live_only() {
            self.materialize(stage, target, width)?;
            if self.staged.rows(width) != n_new {
                return Err(Error::Sizing);
            }
        }
        Ok(n_new)
    }

    /// Borrowed tap view ready for `Drafter::run_taps`.
    pub fn flush_in(&self, width: usize) -> Result<TapsIn<'_>, Error> {
        if self.is_live_only() {
            let live = self.live.as_ref().expect("live taps");
            Ok(live.as_in_from(self.skip, width))
        } else {
            self.staged.as_in()
        }
    }

    /// Spills device-staged rows to host and frees stage memory.
    pub fn spill_host(&mut self, stage: &mut dyn Run, width: usize) -> Result<(), Error> {
        self.staged.drain_host(stage, width)?;
        self.staged.drop_device(stage)
    }

    /// Clears staged taps and advances `ctx_pos`.
    pub fn finish_flush(&mut self, stage: &mut dyn Run, new_ctx_pos: usize) {
        self.staged.release(stage);
        self.live = None;
        self.skip = 0;
        self.ctx_pos = new_ctx_pos;
    }

    /// Drops buffered taps when no future drafts fit.
    pub fn clear(&mut self, stage: &mut dyn Run) {
        self.live = None;
        self.staged.release(stage);
        self.skip = 0;
    }

    /// Stores `commit` newly verified tap rows.
    pub fn push_commit(
        &mut self,
        stage: &mut dyn Run,
        target: &dyn Run,
        mut taps: TapsBuf,
        commit: usize,
        width: usize,
    ) -> Result<(), Error> {
        taps.keep_rows(commit, width);
        if self.staged.is_empty() && self.live.is_none() {
            self.live = Some(taps);
            self.skip = 0;
            return Ok(());
        }
        if self.live.is_some() {
            self.materialize(stage, target, width)?;
        }
        let mut cache = None;
        self.staged
            .push_slice(stage, target, &taps, &mut cache, (0, commit, width))
    }

    /// Returns and resets `(d2d_copies, host_fallbacks)` counters.
    pub fn take_stats(&mut self) -> (u64, u64) {
        self.staged.take_stats()
    }
}
