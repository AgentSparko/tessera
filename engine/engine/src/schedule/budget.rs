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

use super::runtime::KvKnobs;
use crate::Engine;
use tessera_engine_hooks::{StateOp, snap_need};
use tessera_run::run::stage_bytes;
use tessera_run::sizer;

impl Engine {
    pub(crate) fn state_copy(&mut self, s: u32, id: u32, sv: bool, q: bool) -> Result<bool, Error> {
        if !sv {
            return self.state_load(s, s, id, q);
        }
        self.pending_state_ops.as_ref().ok_or(Error::Wire)?;
        if id == u32::MAX || s as usize >= self.slots {
            return Ok(false);
        }
        self.ensure_kept_plan()?;
        let need = snap_need(id, self.slots);
        let ranked = self.control.as_ref().is_some_and(|c| c.ranks() > 1);
        if !q && ranked {
            // Local saves agree across ranks on host snaps.
            if need > 0 {
                let fit = self.host_snap_fits(need);
                if !self
                    .exchange(&[u8::from(fit)])?
                    .iter()
                    .all(|m| m.first() == Some(&1))
                {
                    return Ok(false);
                }
            }
            let ok = self.runner.copy_state(s, id, true)?;
            if need > 0 {
                return Ok(self
                    .exchange(&[u8::from(ok)])?
                    .iter()
                    .all(|m| m.first() == Some(&1)));
            }
            return Ok(ok);
        }
        if need > 0 && !self.host_snap_fits(need) {
            return Ok(false);
        }
        let ok = self.runner.copy_state(s, id, true)?;
        self.queue_op(ok && q, StateOp::Save(s, id));
        Ok(ok)
    }

    /// Saves (`save`) or restores `slot`'s `snap` recurrent kept state.
    pub fn copy_state(&mut self, slot: u32, snap: u32, save: bool) -> Result<bool, Error> {
        self.state_copy(slot, snap, save, true)
    }

    pub(super) fn host_snap_fits(&self, n: usize) -> bool {
        let snap = stage_bytes(self.kept_source()) as u64;
        if snap == 0 {
            return true;
        }
        let per_snap = snap.saturating_mul(self.device.ranks().max(1) as u64);
        // Host-wide available memory, device buffers too on unified memory.
        let [total, free] = sizer::host();
        let quarter = || (8 << 30).min(total / 4) as usize >> 20;
        let floor = KvKnobs::at(&self.device.knobs, self.target(0)).snap_floor_mib(quarter);
        let need = (floor as u64).saturating_mul(1 << 20);
        total == 0 || free >= need.saturating_add((n as u64).saturating_mul(per_snap))
    }

    /// Whether `n` more host state snapshots fit above the floor.
    pub fn snap_room(&self, n: usize) -> bool {
        // Keep local release uniform across speculative ranks.
        if self.control.as_ref().is_some_and(|c| c.ranks() > 1) {
            return true;
        }
        self.host_snap_fits(n)
    }

    pub(crate) fn state_load(&mut self, d: u32, s: u32, id: u32, q: bool) -> Result<bool, Error> {
        self.pending_state_ops.as_ref().ok_or(Error::Wire)?;
        if id == u32::MAX || d as usize >= self.slots || s as usize >= self.slots {
            return Ok(false);
        }
        self.ensure_kept_plan()?;
        let ok = self.runner.restore_state(d, s, id)?;
        self.queue_op(ok && q, StateOp::Restore(d, s, id));
        Ok(ok)
    }

    /// Restores `src`'s `snap` recurrent kept state into `dst`.
    pub fn restore_state(&mut self, dst: u32, src: u32, snap: u32) -> Result<bool, Error> {
        self.state_load(dst, src, snap, true)
    }

}
