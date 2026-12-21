//! Page-table wire patches, paged pool sizing and `Lanes`.

use crate::{Error, Kept};
use tessera_engine_comm::{Reader, Writer};
pub use tessera_kv::{Lanes, LanesSnapshot};
use tessera_kv::{PageCopy, RunId};
use tessera_lower::{Device, Plan, Recipe};

/// Writes dirty table patches to `w`.
pub fn encode_patches(w: &mut Writer, patches: &[(u32, &[u32])]) {
    w.u32(patches.len() as u32);
    for &(offset, values) in patches {
        w.u32(offset).u32s(values);
    }
}

/// Reads dirty table patches from `r`.
pub fn decode_patches(r: &mut Reader) -> Option<Vec<(u32, Vec<u32>)>> {
    let count = r.u32()? as usize;
    let mut out = Vec::with_capacity(count.min(r.0.len() / 8));
    for _ in 0..count {
        out.push((r.u32()?, r.u32s()?));
    }
    Some(out)
}

/// Page lanes for `plan`'s table with `page` rows, if paged.
pub fn plan_lanes(plan: &Plan, page: Option<usize>, slots: usize) -> Option<Lanes> {
    let (table, page) = plan.table.zip(page)?;
    let (pool, idx_pool) = (plan.pool_pages, plan.index_pool_pages);
    let pages = if pool > 0 { pool } else { table.len };
    Some(if plan.index_table.is_some() && idx_pool > 0 {
        Lanes::new_split(page, table.len, slots, pages, idx_pool)
    } else {
        Lanes::new(page, table.len, slots, pages)
    })
}

/// Initial physical paged KV rows on Metal before growing.
const INITIAL_DYNAMIC_KV_ROWS: usize = 32_768;

/// Computes `(initial_alloc_rows, min_pool_pages, max_pool_pages)` for paged layouts.
pub fn dynamic_kv_bounds(
    recipe: &Recipe,
    slots: usize,
    context: usize,
    device: &Device,
) -> (Option<usize>, usize, usize) {
    let Some(page) = recipe.kept.page() else {
        return (None, 0, 0);
    };
    if recipe.index_rows.is_some() {
        return (None, 0, 0);
    }
    let max_rows = match recipe.kept_rows {
        Some(cap) => cap.max(context),
        None => slots * context,
    };
    let max_pages = max_rows.div_ceil(page);
    if tessera_run::sizer::counting() {
        return (None, max_pages, max_pages);
    }
    if let Some(explicit) = device.kept_alloc_rows {
        let min_pages = explicit.max(page).div_ceil(page).min(max_pages);
        return (Some(min_pages * page), min_pages, max_pages);
    }
    if device.platform.backend == "metal" && max_pages > INITIAL_DYNAMIC_KV_ROWS / page {
        let min_pages = INITIAL_DYNAMIC_KV_ROWS.div_ceil(page).min(max_pages);
        return (Some(min_pages * page), min_pages, max_pages);
    }
    (None, max_pages, max_pages)
}

type TierPrep = (Vec<(u32, usize)>, Vec<(RunId, PageCopy)>, Vec<u32>);

impl Kept {
    /// Prunes stale pending copies, grows `rows`, and partitions freed pages.
    pub(crate) fn prepare_tiered_copies(
        &mut self,
        rows: &[crate::Row],
        lanes: &mut Lanes,
    ) -> Result<TierPrep, Error> {
        // Drop pending COW forks whose runs ended before growing again.
        let mut copies = std::mem::take(&mut self.pending_copies);
        copies.retain(|&(run, c)| {
            self.runs.contains(&Some(run))
                && self
                    .pool
                    .pages(run)
                    .is_ok_and(|pages| pages.contains(&c.to))
        });
        let prev_def = std::mem::take(&mut self.pending_deferred);
        let (mut deferred, stale_def): (Vec<u32>, Vec<u32>) = prev_def
            .into_iter()
            .partition(|p| copies.iter().any(|(_, c)| c.from == *p));
        let stale_free: Vec<u32> = stale_def
            .into_iter()
            .filter(|&p| self.pool.live_holders(p) == 0)
            .collect();
        lanes.release_freed(&stale_free);

        let (grown_slots, new_copies) = match self.grow_peaks(rows) {
            Ok(res) => res,
            Err(err) => {
                self.pending_copies = copies;
                self.pending_deferred = deferred;
                return Err(err);
            }
        };
        copies.extend(new_copies);
        let freed = self.pool.take_freed();
        let (new_def, now_free): (Vec<u32>, Vec<u32>) = freed
            .into_iter()
            .partition(|p| copies.iter().any(|(_, c)| c.from == *p));
        deferred.extend(new_def);
        lanes.release_freed(&now_free);
        Ok((grown_slots, copies, deferred))
    }

    /// Restores `laned` and pending COW state after a failed `ensure_vram`.
    pub(crate) fn unwind_tiered(
        &mut self,
        grown_slots: &[(u32, usize)],
        copies: Vec<(RunId, PageCopy)>,
        deferred: Vec<u32>,
    ) {
        if let Some(laned) = &mut self.laned {
            grown_slots.iter().for_each(|&(s, p)| laned[s as usize] = p);
        }
        self.pending_copies = copies;
        self.pending_deferred = deferred;
    }
}
