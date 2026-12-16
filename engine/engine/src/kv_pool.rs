//! Dynamic paged KV pool sizing and live resizing.

use crate::kept::Kept;
use crate::{Engine, Error, launch_of};
use tessera_engine_comm::{Reader, Writer};
use tessera_engine_hooks::Row;
use tessera_graph::DimName::{Context, Segments};
use tessera_graph::Role;
use tessera_kv::Move;
use tessera_lower::Wants;

impl Engine {
    pub(crate) fn min_pool_pages(&self) -> usize {
        self.min_pool_pages
    }

    pub(crate) fn max_pool_pages(&self) -> usize {
        self.max_pool_pages
    }

    /// True if every host-tiered kept tensor is replicated across ranks.
    pub(crate) fn host_pool_replicated(&self, page: usize) -> bool {
        let plan = self
            .kept_plan
            .as_ref()
            .filter(|_| self.runner.plan().kept.is_empty())
            .unwrap_or_else(|| self.runner.plan());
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

    fn replan_kv(&mut self, new_pages: usize) -> Result<usize, Error> {
        let Some((_, page)) = self.resizable_pool() else {
            return Ok(self.lanes.as_ref().map_or(0, |l| l.pages()));
        };
        let old = self.device.clone();
        self.device = old.clone().with_kept_alloc(Some(new_pages * page));
        self.plans.clear();
        self.kept_plan = None;
        let r = [Row {
            slot: 0,
            token: 0,
            position: 0,
        }];
        let (mut sizes, _) = launch_of(&r, &[0], self.slots, self.context, self.row_bucket_ctx());
        crate::bounded::add_frame_dim(&self.graph, &mut sizes);
        let want = Wants::role(&self.graph, self.full, Role::Tokens);
        let dyn_d = &[Context, Segments];
        let res = self
            .plans
            .wanting_shared(&self.graph, self.full, want, &sizes, dyn_d, &self.device)
            .map(|(p, _)| p)
            .map_err(Error::from)
            .and_then(|plan| self.runner.replan_shared(plan).map_err(Error::from));
        if let Err(e) = res {
            self.device = old;
            self.plans.clear();
            self.kept_plan = None;
            return Err(e);
        }
        self.lanes.as_mut().unwrap().set_pool(new_pages);
        self.pool_gen = self.pool_gen.wrapping_add(1);
        self.runner.clear_stash();
        crate::trim_heap();
        Ok(new_pages)
    }

    /// Resizes physical paged KV pool locally, preserving live KV pages.
    pub(crate) fn resize_kv_pool(&mut self, target_pages: usize) -> Result<usize, Error> {
        self.pending_state_ops.as_ref().ok_or(Error::Wire)?;
        self.verified.is_none().then_some(()).ok_or(Error::Wire)?;
        let Some((cur, page)) = self.resizable_pool() else {
            return Ok(self.lanes.as_ref().map_or(0, |l| l.pages()));
        };
        let new = target_pages.clamp(self.min_pool_pages, self.max_pool_pages);
        if new == cur {
            return Ok(cur);
        }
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
        let vote = match &res {
            Ok(got) if *got == target => Ok(()),
            Ok(got) => Err(format!("pool size {got} != {target}")),
            Err(e) => Err(e.to_string()),
        };
        if self.agree(vote)?.is_ok() {
            let got = res?;
            self.log_kv_resize(cur, got, page);
            return Ok(got);
        }
        if res.is_ok_and(|got| got != cur) && cur > 0 {
            self.replan_kv(cur)?;
        }
        Ok(cur)
    }

    /// Broadcasts and commits a paged KV resize across ranks.
    pub(crate) fn sync_kv_pool(&mut self, target_pages: usize) -> Result<usize, Error> {
        self.pending_state_ops.as_ref().ok_or(Error::Wire)?;
        self.verified.is_none().then_some(()).ok_or(Error::Wire)?;
        let Some((cur, page)) = self.resizable_pool() else {
            return Ok(self.lanes.as_ref().map_or(0, |l| l.pages()));
        };
        let new = target_pages.clamp(self.min_pool_pages, self.max_pool_pages);
        if new == cur {
            return Ok(cur);
        }
        if self
            .control
            .as_ref()
            .is_some_and(|c| c.rank() == 0 && c.ranks() > 1)
        {
            let mut msg = [0u8; 8];
            msg[..4].copy_from_slice(&crate::ranks::RESIZE_KV.to_le_bytes());
            msg[4..].copy_from_slice(&(new as u32).to_le_bytes());
            self.round(&msg)?;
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
        let Some(mut lanes) = self.lanes.take() else {
            return Ok(());
        };
        let res = self.grow_kept_with(kept, rows, &mut lanes, queue);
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
        let parts = self
            .control
            .as_mut()
            .expect("ranked")
            .exchange(&[1])
            .map_err(tessera_run::Error::from)?;
        if parts.iter().all(|p| p.first().copied() == Some(1)) {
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
        let ok = u8::from(matches!(res, Ok(true)));
        let parts = self
            .control
            .as_mut()
            .ok_or(Error::Wire)?
            .exchange(&[ok])
            .map_err(tessera_run::Error::from)?;
        let local_ok = res?;
        if !local_ok || parts.iter().any(|p| p.first().copied() != Some(1)) {
            return Err(Error::Kept(tessera_kv::Error::TierFull));
        }
        Ok(())
    }
}

fn move_tag(kind: Move) -> u32 {
    match kind {
        Move::Promote => 0,
        Move::Demote => 1,
        Move::Depart => 2,
        Move::Settle => 3,
    }
}

fn tag_move(tag: u32) -> Option<Move> {
    match tag {
        0 => Some(Move::Promote),
        1 => Some(Move::Demote),
        2 => Some(Move::Depart),
        3 => Some(Move::Settle),
        _ => None,
    }
}

/// Encodes a `KV_MOVES` control message.
pub(crate) fn encode_kv_moves(kind: Move, pairs: &[(u32, u32)]) -> Vec<u8> {
    let mut w = Writer(Vec::with_capacity(12 + pairs.len() * 8));
    w.u32(crate::ranks::KV_MOVES)
        .u32(move_tag(kind))
        .u32(pairs.len() as u32);
    for &(vram, host) in pairs {
        w.u32(vram).u32(host);
    }
    w.0
}

/// Decodes a `KV_MOVES` payload past its tag.
pub(crate) fn decode_kv_moves(bytes: &[u8]) -> Option<(Move, Vec<(u32, u32)>)> {
    let mut r = Reader(bytes);
    let kind = tag_move(r.u32()?)?;
    let count = r.u32()? as usize;
    let raw = r.take(count.checked_mul(8)?)?;
    if !r.is_empty() || (kind == Move::Settle) != (count == 0) {
        return None;
    }
    let (chunks, _) = raw.as_chunks::<8>();
    let pairs = chunks
        .iter()
        .map(|c| {
            let v = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            let h = u32::from_le_bytes([c[4], c[5], c[6], c[7]]);
            (v, h)
        })
        .collect();
    Some((kind, pairs))
}
