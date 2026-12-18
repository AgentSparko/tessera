//! Dynamic paged KV pool sizing and live resizing.

use crate::kept::Kept;
use crate::{Engine, Error};
use std::ops::ControlFlow::{self, Break, Continue};
use tessera_engine_comm::{Reader, Writer};
use tessera_engine_hooks::Row;
use tessera_graph::DimName::{Context, Segments};
use tessera_graph::Role;
use tessera_kv::Move;
use tessera_lower::Wants;

pub(crate) fn capacity_err(e: &Error) -> bool {
    matches!(e, Error::Kept(tessera_kv::Error::NoRoom(_)))
        || matches!(e, Error::Run(r) if r.is_oom())
}

impl Engine {
    /// The plan holding kept buffers, past any headless unembed.
    pub(crate) fn kept_source(&self) -> &tessera_lower::Plan {
        let plan = self.runner.plan();
        self.kept_plan
            .as_ref()
            .filter(|_| plan.kept.is_empty())
            .unwrap_or(plan)
    }

    /// True if every host-tiered kept tensor is replicated across ranks.
    pub(crate) fn host_pool_replicated(&self, page: usize) -> bool {
        let plan = self.kept_source();
        let paged = |i: &tessera_lower::KeptInfo| i.context > 1 && i.page_rows as usize == page;
        let has_sparse = plan.kept_info.iter().any(|i| i.sparse && paged(i));
        let mut any = false;
        for (&(index, slot), info) in plan.kept.iter().zip(&plan.kept_info) {
            if !paged(info)
                || (has_sparse && !info.sparse)
                || slot.form.bytes(page * info.width as usize) == 0
            {
                continue;
            }
            any = true;
            let repl = self
                .graph
                .kept
                .get(index as usize)
                .is_some_and(|k| k.placement == tessera_graph::Placement::Replicated);
            if !info.replicated || !repl {
                return false;
            }
        }
        any
    }

    fn resizable_pool(&self) -> Option<(usize, usize)> {
        let l = self.lanes.as_ref()?;
        (!l.split() && !l.tiered()).then_some((l.pages(), l.page))
    }

    fn log_kv_resize(&self, from: usize, to: usize, page: usize) {
        if from != to && self.control.as_ref().is_none_or(|c| c.rank() == 0) {
            let (a, b) = (from * page, to * page);
            eprintln!("tessera: resized paged KV pool {a} -> {b} rows");
        }
    }

    fn try_replan_shared(
        &mut self,
        want: Wants,
        sizes: &[(tessera_graph::DimName, u64)],
    ) -> Result<(), (Error, bool)> {
        let dyn_d = &[Context, Segments];
        match self
            .plans
            .wanting_shared(&self.graph, self.full, want, sizes, dyn_d, &self.device)
        {
            Ok((p, _)) => self.runner.replan_shared(p).map_err(|e| {
                let comm = matches!(e, tessera_run::Error::Comm(_));
                (Error::from(e), comm)
            }),
            Err(e) => {
                let comm = matches!(self.runner.abort_replan(), Err(tessera_run::Error::Comm(_)));
                Err((Error::from(e), comm))
            }
        }
    }

    fn replan_kv(&mut self, new_pages: usize) -> Result<usize, Error> {
        let Some((cur, page)) = self.resizable_pool() else {
            return Ok(self.lanes.as_ref().map_or(0, |l| l.pages()));
        };
        let old = self.device.clone();
        self.device = old.clone().with_kept_alloc(Some(new_pages * page));
        self.plans.clear();
        self.kept_plan = None;
        let (sizes, _) = self.sized(&crate::FIRST, &[0]);
        let want = Wants::role(&self.graph, self.full, Role::Tokens);
        if let Err((e, comm)) = self.try_replan_shared(want, &sizes) {
            self.device = old;
            self.plans.clear();
            self.kept_plan = None;
            if !comm && self.try_replan_shared(want, &sizes).is_err() {
                return Err(Error::Run(tessera_run::Error::Inconsistent));
            }
            return Err(e);
        }
        if new_pages != cur {
            self.lanes.as_mut().unwrap().set_pool(new_pages);
            self.pool_gen = self.pool_gen.wrapping_add(1);
            self.runner.clear_stash();
        }
        crate::trim_heap();
        Ok(new_pages)
    }

    /// Pool sizes `[cur, page, new]`, else the pages to report.
    fn pool_target(
        &self,
        target: usize,
        allow_same: bool,
    ) -> Result<ControlFlow<usize, [usize; 3]>, Error> {
        self.pending_state_ops.as_ref().ok_or(Error::Wire)?;
        self.verified.is_none().then_some(()).ok_or(Error::Wire)?;
        let Some((cur, page)) = self.resizable_pool() else {
            return Ok(Break(self.lanes.as_ref().map_or(0, |l| l.pages())));
        };
        let new = target.clamp(self.min_pool_pages, self.max_pool_pages);
        Ok(if new == cur && !allow_same {
            Break(cur)
        } else {
            Continue([cur, page, new])
        })
    }

    /// Resizes physical paged KV pool locally, preserving live KV pages.
    pub(crate) fn resize_kv_pool(&mut self, target_pages: usize) -> Result<usize, Error> {
        let ranked = self.control.as_ref().is_some_and(|c| c.ranks() > 1);
        let [cur, page, new] = match self.pool_target(target_pages, ranked)? {
            Continue(at) => at,
            Break(pages) => return Ok(pages),
        };
        let got = self.replan_kv(new)?;
        if self.control.is_none() {
            self.log_kv_resize(cur, got, page);
        }
        Ok(got)
    }

    /// Commits a pool resize only when every rank succeeds.
    fn agree_kv_pool(&mut self, cur: usize, page: usize, target: usize) -> Result<usize, Error> {
        let res = self.resize_kv_pool(target);
        if self.control.as_ref().is_none_or(|c| c.ranks() <= 1) {
            return res;
        }
        let ok = res.as_ref().is_ok_and(|&got| got == target);
        let fatal = res.as_ref().is_err_and(|e| !capacity_err(e));
        let agreed = self.sync_min(usize::from(ok))? > 0;
        let no_fatal = self.sync_min(usize::from(!fatal))? > 0;
        if agreed {
            let got = res?;
            self.log_kv_resize(cur, got, page);
            return Ok(got);
        }
        let need_restore = self.lanes.as_ref().is_some_and(|l| l.pages() != cur);
        let any_restore = self.sync_min(usize::from(!need_restore))? == 0;
        let bad = matches!(&res, Err(Error::Run(tessera_run::Error::Inconsistent)));
        let restored = if any_restore {
            cur > 0
                && self.replan_kv(cur).is_ok_and(|g| g == cur)
                && self.lanes.as_ref().is_some_and(|l| l.pages() == cur)
                && !bad
        } else {
            !bad
        };
        if self.sync_min(usize::from(restored))? == 0 {
            return Err(Error::Run(tessera_run::Error::Inconsistent));
        }
        if !no_fatal {
            return Err(match res {
                Err(e) if !capacity_err(&e) => e,
                _ => Error::RowPlace,
            });
        }
        Ok(cur)
    }

    /// Broadcasts and commits a paged KV resize across ranks.
    pub(crate) fn sync_kv_pool(&mut self, target_pages: usize) -> Result<usize, Error> {
        let [cur, page, new] = match self.pool_target(target_pages, false)? {
            Continue(at) => at,
            Break(pages) => return Ok(pages),
        };
        if self
            .control
            .as_ref()
            .is_some_and(|c| c.rank() == 0 && c.ranks() > 1)
        {
            let mut msg = Writer(Vec::with_capacity(8));
            msg.u32(crate::ranks::RESIZE_KV).u32(new as u32);
            self.round(&msg.0)?;
            return self.agree_kv_pool(cur, page, new);
        }
        self.resize_kv_pool(new)
    }

    /// Applies rank 0's `RESIZE_KV` control message on a follower.
    pub(crate) fn apply_kv_resize(&mut self, bytes: &[u8]) -> Result<(), Error> {
        let raw = bytes.first_chunk::<4>().ok_or(Error::Wire)?;
        let (cur, page) = self.lanes.as_ref().map_or((0, 0), |l| (l.pages(), l.page));
        self.agree_kv_pool(cur, page, u32::from_le_bytes(*raw) as usize)?;
        Ok(())
    }

    pub(crate) fn grow_solo_pool(&mut self, rows: &[Row]) -> Result<(), Error> {
        let Some((cur, page)) = (self.slots == 1).then(|| self.resizable_pool()).flatten() else {
            return Ok(());
        };
        let mut max_pos = rows.iter().map(|r| r.position as usize).max().unwrap_or(0);
        if let Some(c_max) = self.bounded_c_max() {
            max_pos = max_pos.min(c_max.saturating_sub(1));
        }
        let need = (max_pos + 1).div_ceil(page);
        if need <= cur {
            return Ok(());
        }
        let cap = self.sync_min(self.max_pool_pages)?;
        if cap < need {
            return Err(Error::Kept(tessera_kv::Error::NoRoom(need - cur)));
        }
        let target = (cur * 2).max(need).min(cap);
        let got = self.agree_kv_pool(cur, page, target)?;
        if got < need {
            return Err(Error::Kept(tessera_kv::Error::NoRoom(need - got)));
        }
        Ok(())
    }

    /// Uploads pending page table updates for `tables`.
    pub(crate) fn upload_tables(
        &mut self,
        tables: (Option<tessera_lower::Slot>, Option<tessera_lower::Slot>),
    ) -> Result<(), Error> {
        let Some(lanes) = &mut self.lanes else {
            return Ok(());
        };
        if let Some(table) = tables.0 {
            for (offset, bytes) in lanes.take_dirty() {
                self.runner.held_mut().upload_at(table, offset, &bytes)?;
            }
        }
        if let Some(idx) = tables.1 {
            for (offset, bytes) in lanes.take_index_dirty() {
                self.runner.held_mut().upload_at(idx, offset, &bytes)?;
            }
        }
        Ok(())
    }

    /// Grows paged slots for `rows`, replaying host moves to followers.
    pub(crate) fn grow_kept(&mut self, kept: &mut Kept, rows: &[Row]) -> Result<(), Error> {
        self.grow_kept_at(kept, rows, true)
    }

    /// Grows paged slots for `rows`, syncing host moves when `queue`.
    pub(crate) fn grow_kept_at(
        &mut self,
        kept: &mut Kept,
        rows: &[Row],
        queue: bool,
    ) -> Result<(), Error> {
        self.pending_state_ops.as_ref().ok_or(Error::Wire)?;
        if self.lanes.is_none() {
            return Ok(());
        }
        self.ensure_kept_plan()?;
        let framed = self.bounded_frame_rows(rows);
        let Some(mut lanes) = self.lanes.take() else {
            return Ok(());
        };
        let res = self.grow_kept_with(kept, &framed, &mut lanes, queue);
        self.lanes = Some(lanes);
        res
    }

    fn grow_kept_with(
        &mut self,
        kept: &mut Kept,
        rows: &[Row],
        lanes: &mut crate::lanes::Lanes,
        queue: bool,
    ) -> Result<(), Error> {
        let copies = kept.grow_rows_tiered(rows, lanes, &mut |kind, pairs| {
            self.sync_kv_move(kind, pairs, queue)
        })?;
        let lead = queue && self.is_lead();
        for &(page, copy, sparse) in &copies {
            if !self.runner.copy_kept_pages(page, &[copy], sparse)? {
                return Err(Error::RowPlace);
            }
            if lead {
                self.pending_copies.push((page, copy, sparse));
            }
        }
        Ok(())
    }

    fn sync_kv_move(
        &mut self,
        kind: Move,
        pairs: &[(u32, u32)],
        queue: bool,
    ) -> Result<bool, Error> {
        if !self.runner.move_kv_pages(kind, pairs)? {
            return Ok(false);
        }
        let ranked = self.control.as_ref().is_some_and(|c| c.ranks() > 1);
        if !(queue && self.is_lead() && ranked) {
            return Ok(true);
        }
        let msg = encode_kv_moves(kind, pairs);
        self.round(&msg)?;
        if self.all_ok(true)? {
            Ok(true)
        } else {
            Err(Error::Kept(tessera_kv::Error::TierFull))
        }
    }

    /// Applies rank 0's `KV_MOVES` control message on a follower.
    pub(crate) fn apply_kv_moves(&mut self, bytes: &[u8]) -> Result<(), Error> {
        let (kind, pairs) = decode_kv_moves(bytes).ok_or(Error::Wire)?;
        let res = self
            .ensure_kept_plan()
            .and_then(|()| self.runner.move_kv_pages(kind, &pairs).map_err(Error::from));
        self.control.as_ref().ok_or(Error::Wire)?;
        let all = self.all_ok(matches!(res, Ok(true)))?;
        if !res? || !all {
            return Err(Error::Kept(tessera_kv::Error::TierFull));
        }
        Ok(())
    }
}

/// Wire order of `KV_MOVES` kinds.
const MOVES: [Move; 4] = [Move::Promote, Move::Demote, Move::Depart, Move::Settle];

/// Encodes a `KV_MOVES` control message.
pub fn encode_kv_moves(kind: Move, pairs: &[(u32, u32)]) -> Vec<u8> {
    let mut w = Writer(Vec::with_capacity(12 + pairs.len() * 8));
    w.u32(crate::ranks::KV_MOVES)
        .u32(MOVES.iter().position(|&m| m == kind).expect("a move kind") as u32)
        .u32(pairs.len() as u32);
    for &(vram, host) in pairs {
        w.u32(vram).u32(host);
    }
    w.0
}

/// Decodes a `KV_MOVES` payload past its tag.
pub fn decode_kv_moves(bytes: &[u8]) -> Option<(Move, Vec<(u32, u32)>)> {
    let mut r = Reader(bytes);
    let kind = *MOVES.get(r.u32()? as usize)?;
    let count = r.u32()? as usize;
    let mut pairs = Vec::new();
    for _ in 0..count {
        pairs.push((r.u32()?, r.u32()?));
    }
    (r.is_empty() && (kind == Move::Settle) == (count == 0)).then_some((kind, pairs))
}

/// Encodes a `SET_VISUAL` control message with BF16 embeddings.
pub(crate) fn encode_visual(slot: u32, visual: Option<&crate::VisualPrompt>) -> Vec<u8> {
    let Some(v) = visual else {
        let mut w = Writer(Vec::with_capacity(12));
        w.u32(crate::ranks::SET_VISUAL).u32(slot).u32(0);
        return w.0;
    };
    let cap = 20 + v.spans.len() * 24 + v.embeddings.len() * 2;
    let mut w = Writer(Vec::with_capacity(cap));
    w.u32(crate::ranks::SET_VISUAL)
        .u32(slot)
        .u32(1)
        .u32(v.hidden as u32)
        .u32(v.spans.len() as u32);
    for s in &v.spans {
        w.u32(s.pos)
            .u32(s.len)
            .u32(s.embed_off)
            .u32(s.grid_h)
            .u32(s.grid_w)
            .u32(s.row_stride);
    }
    w.u32(v.embeddings.len() as u32);
    for &x in &v.embeddings {
        w.raw(&tessera_graph::Bf16::from(x).0.to_le_bytes());
    }
    w.0
}

/// Decodes a `SET_VISUAL` payload past its tag.
pub(crate) fn decode_visual(bytes: &[u8]) -> Option<(u32, Option<crate::VisualPrompt>)> {
    let mut r = Reader(bytes);
    let slot = r.u32()?;
    if r.u32()? == 0 {
        return Some((slot, None));
    }
    let hidden = r.u32()? as usize;
    let n_spans = r.u32()? as usize;
    let mut spans = Vec::with_capacity(n_spans);
    for _ in 0..n_spans {
        spans.push(crate::VisualSpan {
            pos: r.u32()?,
            len: r.u32()?,
            embed_off: r.u32()?,
            grid_h: r.u32()?,
            grid_w: r.u32()?,
            row_stride: r.u32()?,
        });
    }
    let n_emb = r.u32()? as usize;
    let raw = r.take(n_emb.checked_mul(2)?)?;
    let mut embeddings = Vec::with_capacity(n_emb);
    for pair in raw.as_chunks::<2>().0 {
        embeddings.push(f32::from(tessera_graph::Bf16(u16::from_le_bytes(*pair))));
    }
    Some((
        slot,
        Some(crate::VisualPrompt {
            embeddings,
            hidden,
            spans,
        }),
    ))
}
