//! Per-request memory-budget checks and isolation for `Batch`.

use super::{Batch, Seq};
use crate::{Error, Event, Row};

impl Batch<'_> {
    /// Frees an errored sequence without caching partial prefix state.
    pub(super) fn retire_failed(&mut self, seq: Seq) -> Result<(), Error> {
        if seq.live.is_some() {
            self.live_back(seq);
            return Ok(());
        }
        self.release_slot(seq.slot, Vec::new(), Vec::new(), (0, None));
        self.maybe_shrink_kv_pool()
    }

    /// Rejects an over-budget prompt before prefill starts.
    pub(super) fn check_admit_budget(
        &mut self,
        prompt_len: usize,
        rem: usize,
    ) -> Result<Option<String>, Error> {
        if rem == 0 {
            return Ok(None);
        }
        let chunk = self.rows().0.max(1);
        let check = if rem <= chunk {
            self.engine.check_prompt_budget(prompt_len, rem, true)
        } else {
            let tail = ((rem - 1) % chunk) + 1;
            self.engine
                .check_prompt_budget(prompt_len - tail, chunk, false)
                .and_then(|()| self.engine.check_prompt_budget(prompt_len, tail, true))
        };
        match check {
            Ok(()) => Ok(None),
            Err(e) => match crate::over_budget_msg(&e) {
                Some(msg) => Ok(Some(msg)),
                None => Err(e),
            },
        }
    }

    /// Fails only the heaviest active sequence on `OverBudget`.
    pub(super) fn fail_over_budget(&mut self, rows: &[Row], err: Error) -> Result<bool, Error> {
        let Some(ev) = Event::over_budget(&err, true) else {
            return Err(err);
        };
        let victim = (0..self.active.len())
            .filter_map(|i| {
                let seq = &self.active[i];
                let count = rows.iter().filter(|r| r.slot == seq.slot).count();
                (count > 0).then_some((seq.fed + count, count, seq.slot, i))
            })
            .max()
            .map(|(_, _, _, i)| i);
        let Some(at) = victim else {
            return Err(err);
        };
        let mut seq = self.active.swap_remove(at);
        (seq.sink)(ev);
        self.retire_failed(seq)?;
        Ok(true)
    }
}
