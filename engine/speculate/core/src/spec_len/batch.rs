//! Shared batch drafting helpers for `SpecLen`.

use super::{DraftAction, SkipEvent, SkipState, SpecLen, StagedTaps};
use tessera_engine_hooks::{Error, TapsBuf};
use tessera_run::Run;

/// Pads `v` to `filled` by repeating its last item.
pub fn pad_tail<T: Copy>(v: &mut Vec<T>, filled: usize) {
    if let Some(&last) = v.last() {
        v.resize(filled, last);
    }
}

/// Extracts `width` floats at `col_off` from each strided row.
pub fn take_cols(
    src: &[f32],
    rows: usize,
    stride: usize,
    col_off: usize,
    width: usize,
) -> Vec<f32> {
    let mut out = Vec::with_capacity(rows * width);
    for r in 0..rows {
        let lo = r * stride + col_off;
        out.extend_from_slice(&src[lo..lo + width]);
    }
    out
}

/// Top-1 softmax log-probability over `k` descending logits for `row`.
pub fn row_lp(vals: &[f32], row: usize, k: usize) -> f32 {
    let slice = &vals[row * k..(row + 1) * k];
    let best = slice[0];
    if !best.is_finite() {
        return f32::NAN;
    }
    let mut sum = 0.0f32;
    for &v in slice {
        sum += (v - best).exp();
    }
    if sum > 0.0 { -sum.ln() } else { f32::NAN }
}

/// Per-slot tap-staging and skip cooldown state for `BatchDFlash`.
pub struct BatchSkip {
    pub d_ctx_pos: usize,
    pub staged: StagedTaps,
    pub state: SkipState,
}

impl BatchSkip {
    /// Starts batch skip state for `slot` at `d_ctx_pos`.
    pub fn new(slot: u32, d_ctx_pos: usize, max_stage_rows: usize) -> Self {
        Self {
            d_ctx_pos,
            staged: StagedTaps::new(slot, max_stage_rows),
            state: SkipState::default(),
        }
    }

    /// Resets buffered taps after rebasing `d_base`.
    pub fn rebase(&mut self, stage: &mut dyn Run) {
        self.d_ctx_pos = 0;
        self.staged.release(stage);
    }

    /// Advances `d_ctx_pos` and clears buffered taps after launch.
    pub fn finish_flush(&mut self, stage: &mut dyn Run, d_new: usize) {
        self.d_ctx_pos = d_new;
        self.staged.release(stage);
    }

    /// Reads device `raw_taps` onto host when host jobs need it.
    pub fn host_taps(
        need_host: bool,
        raw_taps: &TapsBuf,
        cached_host: Option<Vec<f32>>,
        runner: &dyn Run,
    ) -> Result<Option<Vec<f32>>, Error> {
        if !need_host {
            return Ok(None);
        }
        let TapsBuf::Device { slot, .. } = raw_taps else {
            return Ok(None);
        };
        match cached_host {
            Some(buf) => Ok(Some(buf)),
            None => {
                let data = runner.read(*slot)?;
                Ok(Some(
                    data.floats().map_err(tessera_run::Error::from)?.to_vec(),
                ))
            }
        }
    }

    /// Stages verified target taps during a skipped draft.
    pub fn buffer_taps(
        &mut self,
        stage: &mut dyn Run,
        target: &dyn Run,
        raw_taps: &TapsBuf,
        cached_host: &mut Option<Vec<f32>>,
        span: (usize, usize, usize),
    ) -> Result<(), Error> {
        self.staged
            .push_slice(stage, target, raw_taps, cached_host, span)
            .map_err(Error::from)
    }

    /// Stages taps for next draft, returning `Some((d_old, use_pending))`.
    #[allow(clippy::too_many_arguments)]
    pub fn stage_next(
        &mut self,
        spec: &SpecLen,
        avail: usize,
        (old_d_pos, fits): (usize, bool),
        raw_taps: &TapsBuf,
        cached_host: &mut Option<Vec<f32>>,
        stage: &mut dyn Run,
        target: &dyn Run,
        span: (usize, usize, usize),
    ) -> Result<Option<(usize, bool)>, Error> {
        if !fits || avail == 0 {
            self.state.step(SkipEvent::Hold);
            self.staged.release(stage);
            return Ok(None);
        }
        if self.state.step(SkipEvent::Ready(spec, avail)) == DraftAction::Skip {
            self.buffer_taps(stage, target, raw_taps, cached_host, span)?;
            return Ok(None);
        }
        let use_pending = !self.staged.is_empty();
        if use_pending {
            self.buffer_taps(stage, target, raw_taps, cached_host, span)?;
        }
        let d_old = if use_pending {
            self.d_ctx_pos
        } else {
            old_d_pos
        };
        Ok(Some((d_old, use_pending)))
    }

    /// Returns and resets `(d2d_copies, host_fallbacks)` counters.
    pub fn take_stats(&mut self) -> (u64, u64) {
        self.staged.take_stats()
    }
}
