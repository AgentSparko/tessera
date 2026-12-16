//! Dynamic paged KV pool sizing and live resizing.

use crate::{Engine, Error, launch_of};
use tessera_engine_hooks::Row;
use tessera_graph::DimName::{Context, Segments};
use tessera_graph::Role;
use tessera_lower::Wants;

impl Engine {
    pub(crate) fn min_pool_pages(&self) -> usize {
        self.min_pool_pages
    }

    pub(crate) fn max_pool_pages(&self) -> usize {
        self.max_pool_pages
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
}
