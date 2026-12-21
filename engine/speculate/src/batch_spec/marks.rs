//! Lockstep target and MTP drafter prefix marks.

use super::{BatchMtp, PrefillSeq};
use tessera_engine_hooks::{Error, ExactAdopt, Hooks, Marks, Request};
use tessera_speculate_draft::MtpDrafter;

/// Target and MTP kept bytes for `upto` rows.
fn pair_size(target: &mut dyn Hooks, drafter: &MtpDrafter, upto: usize) -> Option<(usize, usize)> {
    let t = target.mark_size(upto)?;
    let d = drafter.mark_size(upto)?;
    t.checked_add(d)?;
    Some((t, d))
}

/// Saves or restores both target and drafter state before `upto`.
fn copy_pair(
    target: &mut dyn Hooks,
    drafter: &mut MtpDrafter,
    (slot, upto, split): (u32, usize, usize),
    bytes: &mut [u8],
    save: bool,
) -> Result<bool, Error> {
    let (tb, db) = bytes.split_at_mut(split);
    if save {
        // Saving only downloads state without mutating live slots.
        if !target.copy_mark(slot, upto, tb, true)? {
            return Ok(false);
        }
        return drafter.copy_mark(slot, upto, db, true);
    }

    // Snapshot both sides before uploading so restores roll back.
    let mut target_backup = vec![0u8; tb.len()];
    let mut drafter_backup = vec![0u8; db.len()];
    if !target.copy_mark(slot, upto, &mut target_backup, true)? {
        return Ok(false);
    }
    if !drafter.copy_mark(slot, upto, &mut drafter_backup, true)? {
        return Ok(false);
    }

    let target_res = target.copy_mark(slot, upto, tb, false);
    let drafter_res = drafter.copy_mark(slot, upto, db, false);
    let target_touched = !matches!(&target_res, Ok(false));
    let drafter_touched = !matches!(&drafter_res, Ok(false));
    let result = match (target_res, drafter_res) {
        (Ok(true), Ok(true)) => Ok(true),
        (Err(e), _) | (_, Err(e)) => Err(e),
        _ => Ok(false),
    };
    if result.as_ref().is_ok_and(|&ok| ok) || (!target_touched && !drafter_touched) {
        return result;
    }

    let target_back = if target_touched {
        target.copy_mark(slot, upto, &mut target_backup, false)
    } else {
        Ok(true)
    };
    let drafter_back = if drafter_touched {
        drafter.copy_mark(slot, upto, &mut drafter_backup, false)
    } else {
        Ok(true)
    };
    match (target_back, drafter_back) {
        (Ok(true), Ok(true)) => result,
        (Err(e), _) | (_, Err(e)) => Err(e),
        _ => Err(Error::Stateful),
    }
}

impl BatchMtp<'_> {
    /// Saves shared prompt prefixes in at most `budget` host bytes.
    pub fn mark_prefixes(&mut self, budget: usize) -> bool {
        let fit = self.draft.dual.is_none()
            && self.exact()
            && self.core.target.marks_fit()
            && self.draft.drafter.marks_fit();
        if !fit {
            return false;
        }
        let grain = self.core.target.marks_grain();
        let slots = self.core.target.slots().min(self.draft.drafter.slots());
        let seen_cap = slots * self.core.max_ctx.div_ceil(grain);
        self.draft.marks = Some(Marks::new(grain, 0, budget, seen_cap));
        if let Some(kept) = &mut self.core.kept {
            kept.hold_evicted();
        }
        for seq in &mut self.prefilling {
            seq.d.marks.clear();
        }
        true
    }

    /// Host bytes the saved prefixes hold.
    pub fn marks_held(&self) -> usize {
        self.draft.marks.as_ref().map_or(0, Marks::held)
    }

    /// Loads the longest mark, then keeps any evicted tail.
    pub(super) fn load_mark(
        &mut self,
        slot: u32,
        tokens: &[u32],
        reuse: bool,
        evicted: Option<(u32, Vec<u32>)>,
        adopt: &mut ExactAdopt,
    ) -> Result<(), Error> {
        let Some(marks) = &mut self.draft.marks else {
            return Ok(());
        };
        let (target, drafter) = (&mut *self.core.target, &mut *self.draft.drafter);
        // Copy the tail out before a mark overwrites the slot.
        let mut tail = None;
        if let Some((from, held)) = evicted
            && held.len() >= 2
            && !marks.holds(&held)
            && let Some((t_sz, d_sz)) = pair_size(target, drafter, held.len() - 1)
            && marks.fits(held.len(), t_sz + d_sz)
        {
            let mut bytes = vec![0u8; t_sz + d_sz];
            if copy_pair(
                target,
                drafter,
                (from, held.len() - 1, t_sz),
                &mut bytes,
                true,
            )? {
                tail = Some((held, bytes));
            }
        }
        if reuse {
            let text = &tokens[..target.slot_visual_cut(slot, tokens.len())];
            if let Some(at) = marks.best(text, adopt.skip + 1, text.len()) {
                let upto = marks.entry_mut(at).0 - 1;
                if let Some((t_sz, d_sz)) = pair_size(target, drafter, upto) {
                    let (_, bytes) = marks.entry_mut(at);
                    if bytes.len() == t_sz + d_sz
                        && copy_pair(target, drafter, (slot, upto, t_sz), bytes, false)?
                    {
                        marks.hit(at);
                        adopt.skip = upto;
                        adopt.restored = None;
                        adopt.snaps.clear();
                    }
                }
            }
        }
        if let Some((held, bytes)) = tail {
            marks.keep(held, bytes, true);
        }
        Ok(())
    }

    /// Planned prefill stops, last first, for `tokens` past `skip`.
    pub(super) fn plan_marks(
        &mut self,
        slot: u32,
        tokens: &[u32],
        skip: usize,
        request: &Request,
    ) -> Vec<usize> {
        let Some(marks) = &mut self.draft.marks else {
            return Vec::new();
        };
        if self.core.draft_off || request.prompt_logprobs.is_some() || !request.reads.is_empty() {
            return Vec::new();
        }
        let (target, drafter) = (&mut *self.core.target, &*self.draft.drafter);
        let text = &tokens[..target.slot_visual_cut(slot, tokens.len())];
        let mut wanted = marks.wanted(text, skip + 1);
        let fit = wanted.partition_point(|&b| {
            pair_size(target, drafter, b - 1).is_some_and(|(t, d)| marks.fits(b, t + d))
        });
        wanted.truncate(fit);
        for b in &mut wanted {
            *b -= 1;
        }
        wanted.reverse();
        wanted
    }

    /// Saves the planned boundary `seq` just reached.
    pub(super) fn save_mark(&mut self, seq: &mut PrefillSeq) -> Result<(), Error> {
        let Some(marks) = &mut self.draft.marks else {
            return Ok(());
        };
        let Some(&upto) = seq.d.marks.last() else {
            return Ok(());
        };
        if seq.pos < upto {
            return Ok(());
        }
        seq.d.marks.pop();
        let key_len = upto + 1;
        if seq.pos > upto
            || self.core.draft_off
            || seq.d.mtp_valid != upto
            || key_len > seq.request.tokens.len()
            || marks.holds(&seq.request.tokens[..key_len])
        {
            return Ok(());
        }
        let (target, drafter) = (&mut *self.core.target, &mut *self.draft.drafter);
        let Some((t_sz, d_sz)) = pair_size(target, drafter, upto) else {
            return Ok(());
        };
        let mut bytes = vec![0u8; t_sz + d_sz];
        if copy_pair(target, drafter, (seq.slot, upto, t_sz), &mut bytes, true)? {
            marks.keep(seq.request.tokens[..key_len].to_vec(), bytes, false);
        }
        Ok(())
    }
}
