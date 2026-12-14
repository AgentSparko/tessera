//! The engine as a speculative decoder's target.

use crate::kept::Kept;
use crate::lanes::Lanes;
use crate::sample::{Sampler, Sampling};
use crate::{Allowed, Edit, Engine, Error, Head, Hooks, Row, launch_of};
use tessera_engine_comm::Transport;
pub(crate) use tessera_engine_hooks::unembed_meta;
use tessera_engine_hooks::{
    Pick, Rules, TapsBuf, TapsSlice, VerifyOut, VisualPrompt, copy_pad_rows, row_bucket, top1_lp,
};
use tessera_graph::{DimName, Role};
use tessera_interp::Tensor;
use tessera_lower::{COMMIT, Slot, Step, Wants};
use tessera_run::{Error as RunError, Held, Profile, Run};

/// State recorded from a stateful verify awaiting commit.
pub(crate) struct Verified {
    pub(crate) rows: usize,
    pub(crate) filled: usize,
    pub(crate) solo: bool,
    pub(crate) stale: bool,
    pub(crate) slots_port: Option<usize>,
    pub(crate) slots: Vec<u32>,
}

/// Plan availability and preference bits exchanged across ranks.
const CAN_OFF: u8 = 1;
const CAN_ON: u8 = 2;
const PREF_ON: u8 = 4;

/// Fast-path consensus votes when cached preference avoids double lowering.
const FAST_OFF: u8 = 1;
const FAST_ON: u8 = 2;
const NEED_BOTH: u8 = 3;

/// Coordinates `(headless, with_head)` plan selection across ranks before launch.
pub(crate) fn decide_plan(
    control: Option<&mut (dyn Transport + '_)>,
    off: Result<usize, Error>,
    on: Result<usize, Error>,
) -> Result<bool, Error> {
    let (vote, err) = match (off, on) {
        (Ok(h), Ok(w)) => (CAN_OFF | CAN_ON | if h > w { PREF_ON } else { 0 }, None),
        (Ok(_), Err(e @ Error::Lower(_))) => (CAN_OFF, Some(e)),
        (Err(e @ Error::Lower(_)), Ok(_)) => (CAN_ON, Some(e)),
        (Err(Error::Lower(_)), Err(e)) | (Err(e), _) | (_, Err(e)) => (0, Some(e)),
    };
    let votes = match control {
        Some(c) => c
            .exchange(&[vote])
            .map_err(RunError::from)?
            .iter()
            .map(|p| (p.len() == 1).then(|| p[0]))
            .collect::<Option<Vec<u8>>>()
            .unwrap_or_default(),
        None => vec![vote],
    };
    let all = |bit| !votes.is_empty() && votes.iter().all(|v| v & bit != 0);
    match (all(CAN_OFF), all(CAN_ON)) {
        (true, true) => Ok(votes.iter().any(|v| v & PREF_ON != 0)),
        (false, true) => Ok(true),
        (true, false) => Ok(false),
        (false, false) => Err(err.unwrap_or_else(|| RunError::OutputsDisagree.into())),
    }
}

/// True when every buffer touched by `steps` is queue-safe.
pub(crate) fn can_queue_commit(steps: &[Step], held: &Held) -> bool {
    !steps.iter().any(|s| {
        s.kernel.crosses()
            || s.reads
                .iter()
                .chain(std::iter::once(&s.write))
                .chain(s.also.iter())
                .chain(s.table.iter())
                .chain(s.index_table.iter())
                .any(|&slot| !held.get(slot).backing().queue_safe())
    })
}

impl Engine {
    fn submit_commit(&mut self, rows: usize, promote: bool) -> Result<(), Error> {
        let plan = self.runner.plan();
        let can_promote =
            promote && !plan.promote().is_empty() && plan.promote().len() == plan.commit().len();
        let steps = match can_promote {
            true => plan.promote(),
            false => plan.commit(),
        };
        if steps.is_empty() {
            return Ok(());
        }
        let can_queue = can_queue_commit(&plan.steps[steps.clone()], self.runner.held());
        self.runner.bind(COMMIT, rows as u32);
        match can_queue {
            true => self.runner.queue(steps)?,
            false => self.runner.submit(steps)?,
        }
        Ok(())
    }

    /// Masks rejected and padded slots, binding `COMMIT` to `v.filled`.
    fn commit_masked(&mut self, v: &Verified, keep: impl Fn(usize) -> bool) -> Result<(), Error> {
        if self.runner.plan().commit().is_empty() {
            return Ok(());
        }
        self.runner.check_ready()?;
        let buf = self.runner.plan().inputs[v.slots_port.ok_or(Error::RowPlace)?];
        let slot = |i| match i < v.rows && keep(i) {
            true => v.slots[i],
            false => u32::MAX,
        };
        let bytes: Vec<u8> = (0..v.filled).flat_map(|i| slot(i).to_le_bytes()).collect();
        self.runner.held_mut().upload_at(buf, 0, &bytes)?;
        self.submit_commit(v.filled, false)
    }

    /// Stores state after the last verify's first `rows` rows.
    pub fn commit(&mut self, rows: usize) -> Result<(), Error> {
        self.require_synced()?;
        let Some(v) = self.verified.take() else {
            return Ok(());
        };
        (!v.stale).then_some(()).ok_or(Error::Wire)?;
        match v.solo && rows == v.rows {
            true => self.submit_commit(rows, true),
            false => self.commit_masked(&v, |i| i < rows),
        }
    }

    /// Stores state for each verified row where `keep[i]` is true.
    pub fn commit_rows(&mut self, keep: &[bool]) -> Result<(), Error> {
        self.require_synced()?;
        let Some(v) = self.verified.take() else {
            return Ok(());
        };
        (!v.stale).then_some(()).ok_or(Error::Wire)?;
        if keep.len() != v.rows {
            return Err(Error::Rows);
        }
        if !keep.iter().any(|&k| k) {
            return Ok(());
        }
        match v.solo && keep.iter().all(|&k| k) {
            true => self.submit_commit(v.rows, true),
            false => self.commit_masked(&v, |i| keep[i]),
        }
    }

    pub(crate) fn fill_wants(&self) -> Wants {
        let g = &self.graph;
        self.taps
            .map_or(Wants::NONE, |_| Wants::role(g, self.full, Role::Taps))
    }

    pub(crate) fn head_pref_key(
        &self,
        rows: &[Row],
        picks: &[u32],
        headless: Wants,
        with_head: Wants,
    ) -> (usize, usize, Wants, Wants, u64) {
        let (ranks, cap) = self.row_bucket_ctx();
        (
            crate::ranks::row_bucket_capped(rows.len(), ranks, cap),
            crate::ranks::row_bucket_capped(picks.len(), ranks, cap),
            headless,
            with_head,
            self.device.generation(),
        )
    }

    /// Whether all ranks should run `with_head` instead of `headless`.
    pub(crate) fn prefer_head(
        &mut self,
        rows: &[Row],
        last: &[u32],
        headless: Wants,
        with_head: Wants,
        sync: bool,
    ) -> Result<bool, Error> {
        let key = self.head_pref_key(rows, last, headless, with_head);
        let (mut off, mut on, fast) = match self.head_pref.get(&key).copied() {
            Some(false) => {
                let r = self.steps(rows, &[], headless);
                let v = if r.is_ok() { FAST_OFF } else { NEED_BOTH };
                (Some(r), None, v)
            }
            Some(true) => {
                let r = self.steps(rows, last, with_head);
                let v = if r.is_ok() { FAST_ON } else { NEED_BOTH };
                (None, Some(r), v)
            }
            None => (None, None, NEED_BOTH),
        };
        let agreed = match self.control.as_mut().filter(|_| sync) {
            Some(c) => {
                let vs = c
                    .exchange(&[fast])
                    .map_err(RunError::from)?
                    .iter()
                    .map(|p| (p.len() == 1).then(|| p[0]))
                    .collect::<Option<Vec<u8>>>()
                    .unwrap_or_default();
                (!vs.is_empty() && vs.iter().all(|&v| v == FAST_OFF))
                    .then_some(false)
                    .or_else(|| {
                        (!vs.is_empty() && vs.iter().all(|&v| v == FAST_ON)).then_some(true)
                    })
            }
            None => (fast != NEED_BOTH).then_some(fast == FAST_ON),
        };
        if let Some(pref) = agreed {
            return Ok(pref);
        }
        // Probe both plans before voting across ranks.
        let off = off
            .take()
            .unwrap_or_else(|| self.steps(rows, &[], headless));
        let on = on
            .take()
            .unwrap_or_else(|| self.steps(rows, last, with_head));
        let ctl = self.control.as_mut().filter(|_| sync).map(|c| c.as_mut());
        let pref = decide_plan(ctl, off, on)?;
        self.head_pref.insert(key, pref);
        Ok(pref)
    }

    /// Local launch picking the last row with taps.
    fn step_taps_last(&mut self, rows: &[Row]) -> Result<(u32, TapsBuf), Error> {
        self.check_rows(rows)?;
        let last = [rows.len() as u32 - 1];
        let (ids, taps) = self.launch_local(rows, &last, Head::Full(None), true, false)?;
        Ok((ids[0], taps.expect("taps were asked for")))
    }

    /// Runs `rows` locally: the `first` outputs, and taps if asked.
    pub(crate) fn tapped(
        &mut self,
        rows: &[Row],
        picks: &[u32],
        (head, peek): (Head, bool),
        first: &[Role],
        taps: bool,
        on_taps: Option<tessera_engine_hooks::TapCb<'_>>,
    ) -> Result<(Vec<Slot>, Option<TapsBuf>), Error> {
        let width = taps
            .then(|| self.taps.ok_or(Error::Taps))
            .transpose()?
            .unwrap_or(0);
        let roles = [first, &[Role::Taps][..taps as usize]].concat();
        let wants = Wants::roles(&self.graph, self.full, &roles);
        // Outputs come in the entry's order.
        let order = &self.graph.entries[self.full].outputs;
        let wanted = order.iter().filter(|o| roles.contains(&o.role));
        let at = |role| wanted.clone().position(|o| o.role == role).unwrap_or(0);
        let places: Vec<usize> = roles.iter().map(|&r| at(r)).collect();
        let tap_cb = on_taps.filter(|_| taps).map(|cb| (places[first.len()], cb));
        let tessera_run::SliceOut::Done(outputs) =
            self.run_sliced(rows, picks, head, wants, peek, 1, tap_cb)?
        else {
            unreachable!("single slice never suspends")
        };
        let buf = taps
            .then(|| self.taps_buf(outputs[places[first.len()]], rows.len(), width))
            .transpose()?;
        Ok((
            places[..first.len()].iter().map(|&i| outputs[i]).collect(),
            buf,
        ))
    }

    /// Wraps a tap output slot on device or host.
    pub(crate) fn taps_buf(
        &mut self,
        slot: Slot,
        rows: usize,
        width: usize,
    ) -> Result<TapsBuf, Error> {
        if slot.form.name() == "f32"
            && let Some(addr) = self.runner.address(slot)
        {
            return Ok(TapsBuf::Device { slot, addr, rows });
        }
        Ok(TapsBuf::Host(self.read_floats(slot, rows * width)?))
    }

    fn plan_unembed(
        &mut self,
        rows: usize,
        vocab_limit: Option<usize>,
        want_lp: bool,
    ) -> Result<(usize, usize, Slot, Slot, Option<Slot>), Error> {
        self.require_synced()?;
        let entry = self.unembed.ok_or(Error::Taps)?;
        let width = self.graph.entries[entry]
            .inputs
            .first()
            .and_then(|p| p.ty.shape.0.last())
            .and_then(|d| d.value(&self.graph.dims, &|_| None))
            .map(|n| n as usize)
            .or(self.taps)
            .ok_or(Error::Taps)?;
        if rows == 0 {
            return Err(Error::Rows);
        }
        let filled = row_bucket(rows);
        let mut sizes = vec![(DimName::Rows, filled as u64)];
        if let Some(cap) = self.draft_vocab_cap {
            let v = vocab_limit.unwrap_or(cap).clamp(1, cap);
            sizes.push((DimName::named("DraftVocab"), v as u64));
        }
        let want_logits = want_lp
            && self.graph.entries[entry]
                .outputs
                .iter()
                .any(|o| o.role == Role::Logits);
        let roles = &[Role::Tokens, Role::Logits][..1 + usize::from(want_logits)];
        let wants = Wants::roles(&self.graph, entry, roles);
        let (plan, bound) =
            self.plans
                .wanting(&self.graph, entry, wants, &sizes, &[], &self.device)?;
        let (in_slot, out_slot) = (plan.inputs[0], plan.outputs[0].slot);
        let logits_slot = want_logits.then(|| plan.outputs[1].slot);
        let cur = self.runner.plan();
        let had_commit = !cur.commit().is_empty();
        let same = self.kept_plan.as_ref().is_some_and(|k| {
            cur.id != 0 && k.id == cur.id && k.buffers == cur.buffers && k.weights == cur.weights
        });
        if !cur.kept.is_empty() && !same {
            self.kept_plan = Some(cur.clone());
        }
        self.runner.replan(plan)?;
        if had_commit && let Some(v) = &mut self.verified {
            v.stale = true;
        }
        self.runner.bind_all(&bound);
        Ok((width, filled, in_slot, out_slot, logits_slot))
    }

    /// Restores the last kept-buffer plan when unembed is active.
    pub(crate) fn ensure_kept_plan(&mut self) -> Result<(), Error> {
        if self.runner.plan().kept.is_empty()
            && let Some(plan) = &self.kept_plan
        {
            self.runner.replan(plan)?;
        }
        Ok(())
    }

    fn finish_unembed(
        &mut self,
        rows: usize,
        filled: usize,
        out_slot: Slot,
        logits_slot: Option<Slot>,
    ) -> Result<(Vec<u32>, Option<Vec<f32>>), Error> {
        self.runner.submit(self.runner.plan().forward())?;
        let mut ids = self.runner.ids(out_slot)?;
        ids.truncate(rows);
        let lps = if let Some(slot) = logits_slot {
            let row_v = slot.len / filled;
            let mut out = Vec::with_capacity(rows);
            let backing = self.runner.held().get(slot).backing();
            if let Some(mapped) = backing.mapped() {
                let base = slot.start();
                for (r, &id) in ids.iter().enumerate() {
                    let lo = base + r * row_v * 4;
                    let (chunks, _) = mapped[lo..lo + row_v * 4].as_chunks::<4>();
                    let best = chunks.get(id as usize).map(|b| f32::from_le_bytes(*b));
                    out.push(top1_lp(best, chunks.iter().map(|b| f32::from_le_bytes(*b))));
                }
            } else {
                let raw = self.runner.read(slot)?;
                let floats = raw.floats().map_err(RunError::from)?;
                for (r, &id) in ids.iter().enumerate() {
                    let row = &floats[r * row_v..(r + 1) * row_v];
                    out.push(top1_lp(row.get(id as usize).copied(), row.iter().copied()));
                }
            }
            Some(out)
        } else {
            None
        };
        Ok((ids, lps))
    }

    /// Picks top-1 tokens and optional log-probs via shared unembed.
    pub(crate) fn pick_hidden_ext(
        &mut self,
        h_addr: Option<u64>,
        h_host: Option<&[f32]>,
        rows: usize,
        vocab_limit: Option<usize>,
        want_lp: bool,
    ) -> Result<(Vec<u32>, Option<Vec<f32>>), Error> {
        let (width, filled, in_slot, out_slot, logits_slot) =
            self.plan_unembed(rows, vocab_limit, want_lp)?;
        if let Some(addr) = h_addr {
            copy_pad_rows(&mut *self.runner, in_slot, addr, (0, rows, filled, width))?;
        } else if let Some(floats) = h_host {
            if floats.len() != rows * width {
                return Err(Error::Rows);
            }
            let mut buf = Vec::with_capacity(filled * width);
            buf.extend_from_slice(floats);
            let last = &floats[(rows - 1) * width..];
            for _ in rows..filled {
                buf.extend_from_slice(last);
            }
            let tensor = Tensor::f32(vec![filled, width], buf);
            self.runner.write(in_slot, tensor.view())?;
        } else {
            return Err(Error::Rows);
        }
        self.finish_unembed(rows, filled, out_slot, logits_slot)
    }

    /// Picks top-1 tokens for scattered device hidden rows.
    pub(crate) fn pick_hidden_rows(
        &mut self,
        addrs: &[u64],
        vocab_limit: Option<usize>,
        want_lp: bool,
    ) -> Result<(Vec<u32>, Option<Vec<f32>>), Error> {
        let rows = addrs.len();
        if rows == 0 {
            return Err(Error::Rows);
        }
        if rows == 1 {
            return self.pick_hidden_ext(Some(addrs[0]), None, 1, vocab_limit, want_lp);
        }
        let (width, filled, in_slot, out_slot, logits_slot) =
            self.plan_unembed(rows, vocab_limit, want_lp)?;
        for (i, &addr) in addrs.iter().enumerate() {
            let pad_to = if i + 1 == rows { filled } else { i + 1 };
            copy_pad_rows(&mut *self.runner, in_slot, addr, (i, 1, pad_to, width))?;
        }
        self.finish_unembed(rows, filled, out_slot, logits_slot)
    }

    /// Routed `(experts, top_k)` for MoE targets, if any.
    pub fn moe_shape(&self) -> Option<(usize, usize)> {
        let mut experts = None;
        let mut top_k = None;
        for d in &self.graph.dims {
            if d.name == DimName::Experts {
                experts = Some(d.size.max() as usize);
            } else if d.name == DimName::TopK {
                top_k = Some(d.size.max() as usize);
            }
        }
        Some((experts?, top_k?))
    }
    /// Runs `rows` on this rank without control broadcast.
    pub(crate) fn run_local(
        &mut self,
        rows: &[Row],
        picks: &[u32],
        head: Head,
        wants: Wants,
        peek: bool,
    ) -> Result<Vec<Slot>, Error> {
        match self.run_sliced(rows, picks, head, wants, peek, 1, None)? {
            tessera_run::SliceOut::Done(out) => Ok(out),
            tessera_run::SliceOut::Pending(_) => unreachable!("single slice never suspends"),
        }
    }

    fn can_slice_taps(&mut self, rows: &[Row], wants: Wants, slices: usize) -> bool {
        let (sizes, _) = launch_of(rows, &[], self.slots, self.context, self.row_bucket_ctx());
        let dyn_dims = [DimName::Context, DimName::Segments];
        self.plans
            .wanting(
                &self.graph,
                self.full,
                wants,
                &sizes,
                &dyn_dims,
                &self.device,
            )
            .is_ok_and(|(p, _)| tessera_run::slice::can_plan(p, slices))
    }
}

impl Hooks for Engine {
    fn context(&self) -> usize {
        self.context
    }

    fn slots(&self) -> usize {
        self.slots
    }

    fn words(&self) -> Option<usize> {
        self.words
    }

    fn edits_fit(&self, n: usize) -> bool {
        Engine::edits_fit(self, n)
    }

    fn stateful(&self) -> bool {
        self.stateful
    }

    fn exact_tail_reusable(&self) -> bool {
        Engine::exact_tail_reusable(self)
    }

    fn exact_tail_slack(&self) -> usize {
        self.ring_slack
    }

    fn copy_state(&mut self, slot: u32, snap: u32, save: bool) -> Result<bool, Error> {
        self.require_synced()?;
        self.state_copy(slot, snap, save, false)
    }

    fn restore_state(&mut self, dst_slot: u32, src_slot: u32, snap: u32) -> Result<bool, Error> {
        self.require_synced()?;
        self.state_load(dst_slot, src_slot, snap, false)
    }

    fn clear_state_snaps(&mut self, slot: u32, keep: &[u32]) {
        match self.require_synced() {
            Ok(()) => self.clear_state_at(slot, keep, false),
            Err(_) => self.pending_state_ops = None,
        }
    }

    fn snap_room(&self, n: usize) -> bool {
        Engine::snap_room(self, n)
    }

    fn seed_ple(&mut self, slot: u32, prefix: &[u32]) {
        match self.require_synced() {
            Ok(()) => self.seed_ple_at(slot, prefix, false),
            Err(_) => self.pending_state_ops = None,
        }
    }

    fn tap_width(&self) -> Option<usize> {
        self.taps
    }

    fn draft_taps(&self) -> Result<usize, Error> {
        if self.recurrent || (self.ring_chunk > 0 && self.ring_slack == 0) {
            return Err(Error::Stateful);
        }
        self.taps.ok_or(Error::Taps)
    }

    fn draft_vocab_cap(&self) -> Option<usize> {
        self.draft_vocab_cap
    }

    fn fill_ple_tokens(&mut self, tokens: &[u32], filled: usize) -> Result<Option<Tensor>, Error> {
        let Some(ple) = &mut self.ple else {
            return Ok(None);
        };
        Ok(Some(ple.fill_tokens(tokens, filled)?))
    }

    fn pick_hidden_ext(
        &mut self,
        h_addr: Option<u64>,
        h_host: Option<&[f32]>,
        rows: usize,
        vocab: Option<usize>,
        with_lp: bool,
    ) -> Result<(Vec<u32>, Option<Vec<f32>>), Error> {
        Engine::pick_hidden_ext(self, h_addr, h_host, rows, vocab, with_lp)
    }

    fn pick_hidden_rows(
        &mut self,
        addrs: &[u64],
        vocab: Option<usize>,
        with_lp: bool,
    ) -> Result<(Vec<u32>, Option<Vec<f32>>), Error> {
        Engine::pick_hidden_rows(self, addrs, vocab, with_lp)
    }

    fn moe_shape(&self) -> Option<(usize, usize)> {
        Engine::moe_shape(self)
    }

    fn knob(&self, kernel: &str, name: &str) -> Option<usize> {
        self.knob_reader()(kernel, name)
    }

    fn set_knobs(&mut self, knobs: &tessera_lower::Knobs) {
        Engine::set_knobs(self, knobs);
    }

    fn rank(&self) -> Option<u32> {
        self.control.as_ref().map(|c| c.rank())
    }

    fn lanes(&self) -> Option<&Lanes> {
        self.lanes.as_ref()
    }

    fn lanes_mut(&mut self) -> Option<&mut Lanes> {
        self.lanes.as_mut()
    }

    fn min_pool_pages(&self) -> usize {
        self.min_pool_pages()
    }

    fn max_pool_pages(&self) -> usize {
        self.max_pool_pages()
    }

    fn resize_kv_pool(&mut self, target_pages: usize) -> Result<usize, Error> {
        self.require_synced()?;
        Engine::resize_kv_pool(self, target_pages)
    }

    fn runner(&self) -> &dyn Run {
        self.runner.as_ref()
    }

    fn copy_from(&mut self, dst: Slot, offset: usize, src: u64, bytes: usize) -> Result<(), Error> {
        self.require_synced()?;
        Ok(self.runner.copy_from(dst, offset, src, bytes)?)
    }

    fn edited(&self, allowed: &[&Allowed], edits: &[&[Edit]]) -> Result<Head, Error> {
        Engine::edited(self, allowed, edits)
    }

    fn settle(&mut self) -> Result<(), Error> {
        Engine::settle(self)
    }

    fn told(&mut self, mine: &[u8]) -> Result<Option<Vec<u8>>, Error> {
        self.require_synced()?;
        Engine::told(self, mine)
    }

    fn set_slot_visual(&mut self, slot: u32, visual: Option<crate::VisualPrompt>) {
        Engine::set_slot_visual(self, slot, visual);
    }

    fn set_slot_visual_local(&mut self, slot: u32, visual: Option<crate::VisualPrompt>) {
        Engine::set_slot_visual_local(self, slot, visual);
    }

    fn take_slot_visual_local(&mut self, slot: u32) -> Option<crate::VisualPrompt> {
        Engine::take_slot_visual_local(self, slot)
    }

    fn clear_slot_visual_local(&mut self, slot: u32) {
        Engine::clear_slot_visual_local(self, slot);
    }

    fn has_slot_visual(&self, slot: u32) -> bool {
        Engine::has_slot_visual(self, slot)
    }

    fn slot_visual_cut(&self, slot: u32, len: usize) -> usize {
        Engine::slot_visual_cut(self, slot, len)
    }

    fn take_held(&mut self) -> Option<Profile> {
        self.held.take().map(|(_, p)| p)
    }

    fn sync(&mut self, stopped: bool, hash: u32) -> Result<bool, Error> {
        self.require_synced()?;
        let Some(control) = &mut self.control else {
            return Ok(stopped);
        };
        let lead = control.rank() == 0;
        let mut mine = Vec::with_capacity(5);
        mine.push(u8::from(lead && stopped));
        mine.extend_from_slice(&hash.to_le_bytes());
        if !lead && let Some((_, p)) = self.held.take() {
            mine.extend_from_slice(&p.to_bytes());
        }
        let parts = control.exchange(&mine).map_err(RunError::from)?;
        let first = parts
            .first()
            .filter(|p| p.len() >= 5)
            .ok_or(RunError::OutputsDisagree)?;
        let (stop, want) = (first[0] != 0, &first[1..5]);
        if parts[1..].iter().any(|p| p.get(1..5) != Some(want)) {
            return Err(RunError::OutputsDisagree.into());
        }
        if lead {
            self.gather(parts[1..].iter().map(|p| Profile::from_bytes(&p[5..])));
        }
        Ok(stop)
    }

    fn set_visual(&mut self, slot: usize, visual: Option<VisualPrompt>) {
        self.set_slot_visual(slot as u32, visual);
    }

    fn commit(&mut self, rows: usize) -> Result<(), Error> {
        Engine::commit(self, rows)
    }

    fn commit_rows(&mut self, keep: &[bool]) -> Result<(), Error> {
        Engine::commit_rows(self, keep)
    }

    fn grow_kept(&mut self, kept: &mut Kept, rows: &[Row]) -> Result<(), Error> {
        self.pending_state_ops.as_ref().ok_or(Error::Wire)?;
        if self.lanes.is_none() {
            return Ok(());
        }
        self.ensure_kept_plan()?;
        let lanes = self.lanes.as_mut().expect("lanes");
        let lead = self.control.as_ref().is_some_and(|c| c.rank() == 0);
        let runner = &mut self.runner;
        let copies = kept.grow_rows_tiered(rows, lanes, &mut |kind, pairs| {
            Ok(runner.move_kv_pages(kind, pairs)?)
        })?;
        for &(page, copy, sparse) in &copies {
            if !runner.copy_kept_pages(page, &[copy], sparse)? {
                return Err(Error::RowPlace);
            }
            if lead {
                self.pending_copies.push((page, copy, sparse));
            }
        }
        Ok(())
    }

    fn copy_kept_pages(
        &mut self,
        page: usize,
        copies: &[tessera_kv::PageCopy],
        sparse: Option<bool>,
    ) -> Result<(), Error> {
        self.require_synced()?;
        self.ensure_kept_plan()?;
        self.runner
            .copy_kept_pages(page, copies, sparse)?
            .then_some(())
            .ok_or(Error::RowPlace)
    }

    fn restore_kv(
        &mut self,
        kept: Option<&mut Kept>,
        slot: u32,
        tokens: &[u32],
        skip: usize,
        lead: bool,
    ) -> Result<usize, Error> {
        self.require_synced()?;
        Engine::restore_kv(self, kept, slot, tokens, skip, lead)
    }

    fn spill_kv(&mut self, kept: Option<&Kept>, slot: u32, history: &[u32], lead: bool) {
        Engine::spill_kv(self, kept, slot, history, lead)
    }

    fn has_ple(&self) -> bool {
        Engine::has_ple(self)
    }

    fn hint_next_ple(&mut self, rows: Vec<Row>) {
        Engine::hint_next_ple(self, rows)
    }

    fn warm_ple(&mut self, rows: Vec<Row>) {
        Engine::warm_ple(self, rows)
    }

    fn sync_min(&mut self, value: usize) -> Result<usize, Error> {
        self.require_synced()?;
        Engine::sync_min(self, value)
    }

    fn kv_prefix_local(&self, tokens: &[u32], skip: usize) -> Option<(usize, usize)> {
        Engine::kv_prefix_local(self, tokens, skip)
    }

    fn load_kv_pages(
        &mut self,
        pages: &[u32],
        tokens: &[u32],
        vram: usize,
        count: usize,
    ) -> Result<usize, Error> {
        self.require_synced()?;
        Engine::load_kv_pages(self, pages, tokens, vram, count)
    }

    fn fill_local(&mut self, rows: &[Row]) -> Result<(), Error> {
        self.require_synced()?;
        self.check_rows(rows)?;
        let (headless, with_head) = (self.fill_wants(), self.wants_full());
        let last = [rows.len() as u32 - 1];
        if self.prefer_head(rows, &last, headless, with_head, true)? {
            return self
                .launch_local(rows, &last, Head::Full(None), self.taps.is_some(), false)
                .map(|_| ());
        }
        self.run_local(rows, &[], Head::Full(None), headless, false)?;
        self.report();
        Ok(())
    }

    fn yoco_tail(&self) -> usize {
        self.yoco_tail
    }

    fn fill_early_local(&mut self, rows: &[Row]) -> Result<(), Error> {
        if self.yoco_tail == 0 || self.bounded.is_some() {
            return self.fill_local(rows);
        }
        self.fill_early_local_impl(rows)
    }

    fn step_taps_only(&mut self, rows: &[Row]) -> Result<TapsBuf, Error> {
        match self.start_slice(rows, 1)? {
            TapsSlice::Done(buf) => Ok(buf),
            TapsSlice::Pending(_) => unreachable!("single slice never suspends"),
        }
    }

    fn start_slice(&mut self, rows: &[Row], slices: usize) -> Result<TapsSlice, Error> {
        self.require_synced()?;
        self.check_rows(rows)?;
        let width = self.taps.ok_or(Error::Taps)?;
        let wants = Wants::role(&self.graph, self.full, Role::Taps);
        let both = Wants::roles(&self.graph, self.full, &[Role::Tokens, Role::Taps]);
        let last = [rows.len() as u32 - 1];
        let slices = if self.control.is_some() { 1 } else { slices };
        let use_slice = slices > 1 && self.can_slice_taps(rows, wants, slices);
        if !use_slice && self.prefer_head(rows, &last, wants, both, true)? {
            let (_, buf) = self.launch_local(rows, &last, Head::Full(None), true, false)?;
            return Ok(TapsSlice::Done(buf.expect("taps were asked for")));
        }
        let s = if use_slice { slices } else { 1 };
        match self.run_sliced(rows, &[], Head::Full(None), wants, false, s, None)? {
            tessera_run::SliceOut::Done(outputs) => {
                let buf = self.taps_buf(outputs[0], rows.len(), width)?;
                self.report();
                Ok(TapsSlice::Done(buf))
            }
            tessera_run::SliceOut::Pending(mut state) => {
                state.set_epoch(self.pool_gen);
                Ok(TapsSlice::Pending(state))
            }
        }
    }

    fn resume_slice(
        &mut self,
        state: &mut tessera_run::SlicedPlan,
        rows: usize,
        finish: bool,
    ) -> Result<Option<TapsBuf>, Error> {
        self.require_synced()?;
        if state.epoch() != self.pool_gen {
            return Err(Error::Run(tessera_run::Error::Sizing));
        }
        let width = self.taps.ok_or(Error::Taps)?;
        self.runner.replan(state.plan())?;
        self.upload_tables((state.plan().table, state.plan().index_table))?;
        let Some(outputs) = tessera_run::slice::next_slice(&mut *self.runner, state, finish)?
        else {
            return Ok(None);
        };
        let buf = self.taps_buf(outputs[0], rows, width)?;
        self.report();
        Ok(Some(buf))
    }

    fn clear_slice(&mut self) {
        self.runner.clear_stash();
    }

    fn step_verify_rows(
        &mut self,
        rows: &[Row],
        picks: &[Pick],
    ) -> Result<(VerifyOut, TapsBuf), Error> {
        self.verify_picks(rows, picks)
    }

    fn has_tree_verify(&self) -> bool {
        Engine::has_tree_verify(self)
    }

    fn step_tree_verify(
        &mut self,
        rows: &[Row],
        rope_pos: &[u32],
        tree_meta: &[u32],
        picks: &[Pick],
    ) -> Result<(VerifyOut, TapsBuf), Error> {
        let (out, taps) = Engine::step_tree_verify(self, rows, rope_pos, tree_meta, picks, true)?;
        Ok((out, taps.expect("taps were asked for")))
    }

    fn compact_kv(&mut self, slots: &[u32], src_pos: &[u32], dst_pos: &[u32]) -> Result<(), Error> {
        Engine::compact_kv(self, slots, src_pos, dst_pos)
    }

    fn prefill_pick(
        &mut self,
        rows: &[Row],
        sampler: &mut Sampler,
    ) -> Result<(u32, TapsBuf), Error> {
        if sampler.greedy() {
            return self.step_taps_last(rows);
        }
        let (param, vocab) = (sampler.device_row(), self.vocab.ok_or(Error::Scores)?);
        let (out, taps) = self.tapped(
            rows,
            &[0],
            (Head::Full(None), false),
            &[Role::Logits],
            true,
            None,
        )?;
        let anchor = match self.runner.sample_rows(out[0], vocab, &[param])? {
            Some(ids) => ids[0],
            None => {
                let mut logits = self.read_floats(out[0], vocab)?;
                sampler.weights(&mut logits, None, &[]).draw(param.unit)
            }
        };
        self.report();
        Ok((anchor, taps.expect("taps were asked for")))
    }

    fn logits_local(
        &mut self,
        rows: &[Row],
        picks: &[u32],
        taps: bool,
        peek: bool,
    ) -> Result<(Vec<f32>, usize, Option<TapsBuf>), Error> {
        self.logits_with(rows, picks, taps, peek, None)
    }

    fn logits_local_on_taps(
        &mut self,
        rows: &[Row],
        picks: &[u32],
        (taps, peek): (bool, bool),
        cb: Option<tessera_engine_hooks::TapCb<'_>>,
    ) -> Result<(Vec<f32>, usize, Option<TapsBuf>), Error> {
        self.logits_with(rows, picks, taps, peek, cb)
    }

    fn launch_local(
        &mut self,
        rows: &[Row],
        picks: &[u32],
        head: Head,
        taps: bool,
        peek: bool,
    ) -> Result<(Vec<u32>, Option<TapsBuf>), Error> {
        self.launch_with(rows, picks, head, taps, peek, None)
    }

    fn launch_local_on_taps(
        &mut self,
        rows: &[Row],
        picks: &[u32],
        head: Head,
        (taps, peek): (bool, bool),
        cb: Option<tessera_engine_hooks::TapCb<'_>>,
    ) -> Result<(Vec<u32>, Option<TapsBuf>), Error> {
        self.launch_with(rows, picks, head, taps, peek, cb)
    }

    fn pick_last(
        &mut self,
        rows: &[Row],
        rules: &Rules,
        taps: bool,
    ) -> Result<(u32, Option<TapsBuf>), Error> {
        let last = [rows.len() as u32 - 1];
        if self.on_device(rules) {
            let head = self.head_of(std::slice::from_ref(rules))?;
            let (ids, taps) = self.launch_local(rows, &last, head, taps, false)?;
            return Ok((ids[0], taps));
        }
        // Rules the device head cannot apply run on the host.
        let (mut row, _, taps) = self.logits_local(rows, &last, taps, false)?;
        let mut sampler = Sampler::new(Sampling::default());
        Ok((sampler.draw_row(&mut row, Some(&rules.0), &rules.1), taps))
    }
}
