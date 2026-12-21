//! Pinned host-RAM KV pools for device runners.

use crate::paged::bound;
use std::collections::HashMap;
use tessera_gpukit::device::{COPY_LANE, Device};
use tessera_kv::Move;
use tessera_lower::{Plan, Slot};
use tessera_run::Error;
use tessera_run::held::Held;
use tessera_run::run::Base;
use tessera_run::{Backed, HostPool, SavedKv, SharedPool};

/// Must match `tessera_steps::paging::aligned`.
const HOST_ALIGN: usize = 256;

/// Pinned device-mapped host KV pool for `TIER_HOST` reads.
pub(crate) struct HostKv<D: Device> {
    ctx: &'static D,
    host: u64,
    dev: u64,
    bytes: usize,
    pages: usize,
    page_rows: usize,
    by_index: HashMap<u32, (usize, usize)>,
    by_slot: HashMap<(u32, usize), u64>,
    bound_id: u64,
    /// Whether copies queued on the copy lane may still run.
    busy: bool,
    /// The pool the box's ranks share, if any.
    shared: Option<SharedPool>,
    /// Offer refused when this rank fell back to own RAM.
    rejected: Option<String>,
}

impl<D: Device> Drop for HostKv<D> {
    fn drop(&mut self) {
        let _ = self.settle();
        match &self.shared {
            Some(pool) => self.ctx.unregister(pool.mapping().0),
            None => self.ctx.unpin(self.host),
        }
    }
}

/// Per-kept-index byte offset and page byte stride in host RAM.
type HostSpans = HashMap<u32, (usize, usize)>;

/// Computes host offsets, total size, and whether entries are replicated.
pub(super) fn host_layout(plan: &Plan, pages: usize, page_rows: usize) -> Option<(HostSpans, usize, bool)> {
    if pages == 0 || page_rows == 0 {
        return None;
    }
    let paged = |i: &tessera_lower::KeptInfo| i.context > 1 && i.page_rows as usize == page_rows;
    let has_sparse = plan.kept_info.iter().any(|i| i.sparse && paged(i));
    let (mut by_index, mut total, mut shareable) = (HashMap::new(), 0usize, true);
    for (&(index, slot), info) in plan.kept.iter().zip(&plan.kept_info) {
        if !paged(info) || (has_sparse && !info.sparse) {
            continue;
        }
        let elems = page_rows.checked_mul(info.width as usize)?;
        let pbytes = slot.form.bytes(elems);
        if pbytes > 0 {
            let page_bytes = pages.checked_mul(pbytes)?;
            let rounded = page_bytes
                .checked_add(HOST_ALIGN - 1)
                .and_then(|n| n.checked_div(HOST_ALIGN))
                .and_then(|n| n.checked_mul(HOST_ALIGN))?;
            let next = total.checked_add(rounded)?;
            by_index.insert(index, (total, pbytes));
            total = next;
            shareable &= info.replicated;
        }
    }
    (!by_index.is_empty() && total > 0).then_some((by_index, total, shareable))
}

impl<D: Device> HostKv<D> {
    /// Whether this pinned allocation matches `ctx`, `total`, and `by`.
    fn matches(&self, ctx: &'static D, total: usize, by: Backed) -> bool {
        if !std::ptr::eq(self.ctx, ctx) || self.bytes != total {
            return false;
        }
        match (by, &self.shared) {
            (Backed::Own, None) => true,
            (Backed::Lead, Some(pool)) => pool.writes(),
            (Backed::Lead, None) => true,
            (Backed::Follow(offer), Some(pool)) => !pool.writes() && pool.offer() == offer,
            (Backed::Follow(offer), None) => self.rejected.as_deref() == Some(offer),
            _ => false,
        }
    }

    /// Opens or reuses a host-RAM pool for paged KV tensors.
    pub(crate) fn open(
        ctx: &'static D,
        plan: &Plan,
        pages: usize,
        page_rows: usize,
        by: Backed,
        saved: Option<Self>,
    ) -> Option<Self> {
        if ctx.unified() {
            return None;
        }
        let (by_index, total, shareable) = host_layout(plan, pages, page_rows)?;
        let by = if shareable { by } else { Backed::Own };
        if let Some(mut prev) = saved {
            if prev.matches(ctx, total, by) {
                let _ = prev.settle();
                if let Some(pool) = &mut prev.shared {
                    pool.reset();
                }
                prev.pages = pages;
                prev.page_rows = page_rows;
                prev.by_index = by_index;
                prev.bound_id = 0;
                prev.bind(plan);
                return Some(prev);
            }
            // Free the old pool before pinning a different size.
            drop(prev);
        }
        let shared = SharedPool::open(by, total, |base, len| ctx.register(base, len).ok());
        let (host, dev) = match &shared {
            Some(pool) => pool.at(),
            None => ctx.pin(total).ok()?,
        };
        let rejected = match (by, &shared) {
            (Backed::Follow(offer), None) => Some(offer.into()),
            _ => None,
        };
        let mut out = Self {
            ctx,
            host,
            dev,
            bytes: total,
            pages,
            page_rows,
            by_index,
            by_slot: HashMap::new(),
            bound_id: 0,
            busy: false,
            shared,
            rejected,
        };
        if out.shared.is_none() {
            for (&index, &(off, pbytes)) in &out.by_index {
                if index & tessera_lower::QSA_SCREEN_TAG != 0 {
                    // SAFETY: `out.host` spans `out.bytes` covering `off..off + pages * pbytes`.
                    unsafe {
                        let len = out.pages.checked_mul(pbytes)?;
                        std::ptr::write_bytes((out.host as *mut u8).add(off), 0, len)
                    };
                }
            }
        }
        out.bind(plan);
        Some(out)
    }

    /// Updates slot-to-device-pointer bindings for `plan`.
    pub(crate) fn bind(&mut self, plan: &Plan) {
        if plan.kept.is_empty() || (plan.id != 0 && self.bound_id == plan.id) {
            return;
        }
        self.by_slot.clear();
        let writable = self.shared.as_ref().is_none_or(|p| p.writes());
        for &(index, slot) in &plan.kept {
            if let Some(&(off, _)) = self.by_index.get(&index) {
                self.by_slot
                    .insert((slot.buffer, slot.offset), self.dev + off as u64);
            }
            if writable && index & tessera_lower::QSA_SCREEN_TAG == 0 {
                let scr = tessera_lower::qsa_screen_kept(index);
                if !plan.kept.iter().any(|&(id, _)| id == scr)
                    && let Some(&(off, pbytes)) = self.by_index.get(&scr)
                {
                    // SAFETY: `self.host` spans `self.bytes` covering `off..off + pages * pbytes`.
                    unsafe {
                        let len = self
                            .pages
                            .checked_mul(pbytes)
                            .expect("host layout checked");
                        std::ptr::write_bytes((self.host as *mut u8).add(off), 0, len)
                    };
                }
            }
        }
        self.bound_id = plan.id;
    }

    /// Pinned device-mapped pointer for `slot`, or zero.
    pub(crate) fn ptr(&self, slot: Slot) -> u64 {
        self.by_slot
            .get(&(slot.buffer, slot.offset))
            .copied()
            .unwrap_or(0)
    }

    fn spans(
        &self,
        held: &Held,
        plan: &Plan,
        pairs: &[(u32, u32)],
    ) -> Option<Vec<(u64, *mut u8, usize)>> {
        let runs = tessera_kv::pair_runs(pairs);
        let mut out = Vec::new();
        for (&(index, slot), info) in plan.kept.iter().zip(&plan.kept_info) {
            let Some(&(off, pbytes)) = self.by_index.get(&index) else {
                continue;
            };
            let elems = self.page_rows * info.width as usize;
            let linear = slot.form.offset(0) == 0 && slot.form.offset(elems) == pbytes;
            let dev = crate::device::device_buf::<D>(held.get(slot));
            let dev_base = dev.device_ptr() + slot.start() as u64;
            let span = held.span(slot);
            let items: Vec<(u32, u32, usize)> = if linear {
                runs.clone()
            } else {
                pairs.iter().map(|&(v, h)| (v, h, 1)).collect()
            };
            for (v0, h0, len) in items {
                let elem_idx = (v0 as usize).checked_mul(elems)?;
                let v_off = slot.form.offset(elem_idx);
                let bytes = len.checked_mul(pbytes)?;
                let v_end = v_off.checked_add(bytes)?;
                if v_end > span || h0 as usize + len > self.pages {
                    return None;
                }
                let host_at = off + h0 as usize * pbytes;
                bound("page host", host_at, bytes, self.bytes);
                let ptr = (self.host as usize + host_at) as *mut u8;
                out.push((dev_base + v_off as u64, ptr, bytes));
            }
        }
        Some(out)
    }

    /// Waits for every started copy.
    fn settle(&mut self) -> Result<(), Error> {
        if std::mem::take(&mut self.busy) {
            self.ctx.finish()?;
        }
        Ok(())
    }

    /// Copies `(vram_phys, host_phys)` KV pages as `kind` says.
    pub(crate) fn copy(
        &mut self,
        held: &Held,
        plan: &Plan,
        kind: Move,
        pairs: &[(u32, u32)],
    ) -> Result<bool, Error> {
        let Some(raw) = self.spans(held, plan, pairs) else {
            return Ok(false);
        };
        // SAFETY: each span is a distinct range of the pool.
        let page = |s: &(u64, *mut u8, usize)| unsafe { std::slice::from_raw_parts_mut(s.1, s.2) };
        // Queued steps may still write the pages that depart.
        self.busy |= kind == Move::Depart;
        self.settle()?;
        let writes = self.shared.as_ref().is_none_or(SharedPool::writes);
        match kind {
            Move::Settle => {}
            Move::Demote | Move::Depart if !writes => {}
            Move::Promote => {
                let spans: Vec<(u64, &[u8])> = raw.iter().map(|s| (s.0, &*page(s))).collect();
                self.ctx.upload_batch(&spans)?;
            }
            Move::Demote => {
                let mut spans: Vec<_> = raw.iter().map(|s| (s.0, page(s))).collect();
                self.ctx.download_batch(&mut spans)?;
            }
            Move::Depart => {
                self.busy = true;
                let lane = self.ctx.active_lane();
                self.ctx.set_lane(COPY_LANE);
                let queued = raw
                    .iter()
                    .try_for_each(|s| self.ctx.queue_download(s.0, page(s)));
                self.ctx.set_lane(lane);
                queued?;
            }
        }
        // Readers hold here until rank 0 wrote its batch.
        if matches!(kind, Move::Demote | Move::Settle)
            && let Some(pool) = &mut self.shared
        {
            pool.pass()?;
        }
        Ok(true)
    }
}

/// Pinned KV transfer state owned by one device runner.
pub(crate) struct KvMem<D: Device> {
    pub(crate) stage: Option<crate::kv::Pinned<D>>,
    pub(crate) host: Option<HostKv<D>>,
    /// Stashed host KV pool from a prior runner.
    pub(crate) saved: Option<HostKv<D>>,
}

impl<D: Device> Default for KvMem<D> {
    fn default() -> Self {
        Self {
            stage: None,
            host: None,
            saved: None,
        }
    }
}

impl<D: Device> KvMem<D> {
    pub(crate) fn download(
        &mut self,
        ctx: &'static D,
        base: &Base,
        p: &[u32],
        g: usize,
        dst: &mut [u8],
    ) -> Result<bool, Error> {
        crate::kv::download_pages(&base.held, ctx, &mut self.stage, &base.plan, p, g, dst)
    }

    pub(crate) fn upload(
        &mut self,
        ctx: &'static D,
        base: &mut Base,
        p: &[u32],
        g: usize,
        src: &[u8],
    ) -> Result<bool, Error> {
        crate::kv::upload_pages(&mut base.held, ctx, &mut self.stage, &base.plan, p, g, src)
    }

    pub(crate) fn open(
        &mut self,
        ctx: &'static D,
        plan: &Plan,
        pages: usize,
        page: usize,
        by: Backed,
    ) -> HostPool {
        let saved = self.saved.take().or_else(|| self.host.take());
        self.host = HostKv::open(ctx, plan, pages, page, by, saved);
        self.pool()
    }

    pub(crate) fn copy(
        &mut self,
        held: &Held,
        plan: &Plan,
        kind: Move,
        pairs: &[(u32, u32)],
    ) -> Result<bool, Error> {
        self.host
            .as_mut()
            .map_or(Ok(false), |h| h.copy(held, plan, kind, pairs))
    }

    pub(crate) fn take(&mut self) -> Option<SavedKv> {
        let mut pool = self.host.take().or_else(|| self.saved.take())?;
        let _ = pool.settle();
        Some(SavedKv::new(pool))
    }

    pub(crate) fn stash(&mut self, pool: Option<SavedKv>) {
        self.saved = pool.and_then(SavedKv::downcast::<HostKv<D>>);
    }

    pub(crate) fn bind(&mut self, plan: &Plan) {
        if let Some(h) = &mut self.host {
            h.bind(plan);
        }
    }

    pub(crate) fn host_ptr(&self, slot: Slot) -> u64 {
        self.host.as_ref().map_or(0, |h| h.ptr(slot))
    }

    pub(crate) fn pool(&self) -> HostPool {
        self.host
            .as_ref()
            .map_or(HostPool::None, |h| HostPool::of(h.shared.as_ref()))
    }
}

#[cfg(test)]
mod host_test;
