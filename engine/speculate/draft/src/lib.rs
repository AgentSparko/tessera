//! Draft model runners for speculative decoders.

mod beam;
mod dfly_draft;
pub mod dual_state;
mod launch;
mod mtp_draft;
#[cfg(test)]
mod mtp_draft_test;
mod mtp_headless;
#[cfg(test)]
mod mtp_headless_test;
mod overlap;
#[cfg(test)]
mod overlap_test;
mod peak;
pub mod solo_pool;
#[cfg(test)]
mod solo_pool_test;
mod speculate;
#[cfg(test)]
mod speculate_test;
mod warm;
#[cfg(test)]
mod warm_test;

pub use dfly_draft::DflyDrafter;
pub use mtp_draft::{MtpDrafter, MtpJob, MtpSpan, draft_mtp, draft_mtp_batch};
pub use mtp_headless::{
    BatchDrafts, draft_batch_headless, flush_mtp, run_first_batch, split_tail_prefill,
    warm_batch_ple, warm_solo_ple,
};
pub use solo_pool::{SoloPool, map_solo_lanes};
pub use speculate::{Drafter, TapJob};
pub use tessera_engine_forward::probe::DraftProbe;
use tessera_speculate_core::spec_len;

pub fn initial_dflash_base(
    rem: usize,
    block: usize,
    draft_ctx: usize,
    chunk: usize,
    sliding_window: Option<usize>,
) -> usize {
    if let Some(w) = sliding_window {
        let keep = w.min(draft_ctx.saturating_sub(block));
        return rem.saturating_sub(keep);
    }
    if rem + block <= draft_ctx {
        return 0;
    }
    let keep = draft_ctx.saturating_sub(block + chunk).min(draft_ctx / 2);
    (rem.saturating_sub(keep) / chunk) * chunk
}

pub type DraftBatch = Vec<(Vec<u32>, Option<Vec<f32>>)>;

/// Tap rows of drafter chunk jobs, and hooks between chunks.
pub trait ChunkTaps<T> {
    fn tap_job<'b>(&'b self, job: &T) -> TapJob<'b>;
    /// Runs after each launch, before its read.
    fn launched(&mut self, _chunk: &[T]) -> Result<(), tessera_engine_hooks::Error> {
        Ok(())
    }
    /// Frees room after `OverBudget`. `true` retries.
    fn retry(
        &mut self,
        _drafter: &mut Drafter,
        _rest: &[T],
    ) -> Result<bool, tessera_engine_hooks::Error> {
        Ok(false)
    }
    /// Min-reduces `code` across ranks when ranked.
    fn sync_min(&mut self, code: usize) -> Result<usize, tessera_engine_hooks::Error> {
        Ok(code)
    }
    /// Agrees on a rank-local chunk result across ranks.
    fn sync<U>(
        &mut self,
        res: Result<U, tessera_engine_hooks::Error>,
    ) -> Result<U, tessera_engine_hooks::Error> {
        res
    }
}

/// Runs `jobs` in chunks that fit the drafter rows.
pub fn run_dflash_chunks<T>(
    drafter: &mut Drafter,
    (draft_ctx, block): (usize, usize),
    jobs: &[T],
    taps: &mut impl ChunkTaps<T>,
) -> Result<DraftBatch, tessera_engine_hooks::Error> {
    let max_rows = draft_ctx.max(drafter.slots() * block);
    let mut raw = Vec::with_capacity(jobs.len());
    let mut i = 0;
    while i < jobs.len() {
        let mut end = i;
        let mut rows = 0usize;
        while end < jobs.len() {
            let j = taps.tap_job(&jobs[end]);
            let n = j.start - j.ctx_pos;
            if end > i && rows + n > max_rows {
                break;
            }
            rows += n;
            end += 1;
        }
        let (outs, keys) = loop {
            let (packed, keys) = {
                let tap_jobs: Vec<TapJob<'_>> =
                    jobs[i..end].iter().map(|j| taps.tap_job(j)).collect();
                let keys: Vec<_> = tap_jobs.iter().map(|j| j.gumbel).collect();
                let wants = drafter.draft_wants_for(
                    keys.iter().any(Option::is_some),
                    keys.iter().any(Option::is_none),
                );
                (drafter.pack_taps_batch(&tap_jobs, wants), keys)
            };
            let packed = {
                let mut sync = |code| taps.sync_min(code);
                crate::launch::sync_prep_with(packed, Some(&mut sync))
            };
            let res = match packed {
                Ok(p) => {
                    let mut sync = |code| taps.sync_min(code);
                    drafter.exec_taps_batch(p, Some(&mut sync))
                }
                Err(e) => Err(e),
            };
            let code = match &res {
                Ok(_) => 2usize,
                Err(tessera_engine_hooks::Error::Run(r)) if r.is_oom() => 1,
                Err(_) => 0,
            };
            match taps.sync_min(code)? {
                2 => break (res.expect("synced ok"), keys),
                1 => {
                    let sp = taps.retry(drafter, &jobs[i..]);
                    let ok = taps.sync(sp)?;
                    if taps.sync_min(usize::from(!ok))? != 0 {
                        return Err(res.err().unwrap_or(tessera_engine_hooks::Error::RowPlace));
                    }
                }
                _ => return Err(res.err().unwrap_or(tessera_engine_hooks::Error::RowPlace)),
            }
        };
        let launched = taps.launched(&jobs[i..end]);
        taps.sync(launched)?;
        let chunk = drafter.read_draft_coupled(&outs, &keys);
        raw.extend(taps.sync(chunk)?);
        i = end;
    }
    Ok(raw)
}

/// Compact DFlash drafter shape signature for ranked preflight.
pub fn dflash_sig(d: &Drafter) -> [usize; 11] {
    let (has_markov, has_logits) = d.extra_outputs();
    let flags = usize::from(d.has_ple())
        | (usize::from(d.has_conf()) << 1)
        | (usize::from(d.has_lattice()) << 2)
        | (usize::from(d.ttt_enabled()) << 3)
        | (usize::from(d.causal()) << 4)
        | (usize::from(d.d2t_ready()) << 5)
        | (usize::from(d.sliding_window().is_some()) << 6)
        | (usize::from(d.d2t().is_some()) << 7)
        | (usize::from(has_markov) << 8)
        | (usize::from(has_logits) << 9)
        | (usize::from(d.has_ctx_pre()) << 10);
    [
        d.slots(),
        d.context(),
        d.block(),
        d.draft_k(),
        d.sliding_window().unwrap_or(0),
        d.stage_cap(),
        d.tap_width(),
        d.mask_token() as usize,
        d.d2t().map_or(0, <[u32]>::len),
        d.selector_k().unwrap_or(0),
        flags,
    ]
}

/// Rejects DFlash pool or D2T table mismatches across ranks.
pub fn check_dflash_d2t(
    target: &mut dyn tessera_engine_hooks::Hooks,
    drafter: &Drafter,
) -> Result<(), tessera_engine_hooks::Error> {
    use tessera_speculate_core::follow::{lanes_sig, sync_bytes_eq, sync_eq};
    if target.rank().is_none() {
        return Ok(());
    }
    let mut same = sync_eq(target, drafter.max_pool_pages())?;
    for v in lanes_sig(drafter.lanes()) {
        same &= sync_eq(target, v)?;
    }
    let mut w = tessera_engine_comm::Writer(Vec::new());
    if let Some(table) = drafter.d2t() {
        w.raw(&[1]).u32s(table);
    } else {
        w.raw(&[0]);
    }
    same &= sync_bytes_eq(target, &w.0)?;
    if same {
        Ok(())
    } else {
        Err(tessera_engine_hooks::Error::Rows)
    }
}

macro_rules! impl_kept_peer {
    ($ty:ty) => {
        impl tessera_speculate_core::pool::KeptPeer for $ty {
            fn peer_lanes(&self) -> Option<&tessera_engine_hooks::Lanes> {
                self.lanes()
            }
            fn peer_lanes_mut(&mut self) -> Option<&mut tessera_engine_hooks::Lanes> {
                self.lanes_mut()
            }
            fn peer_min_pages(&self) -> usize {
                self.min_pool_pages()
            }
            fn peer_max_pages(&self) -> usize {
                self.max_pool_pages()
            }
            fn peer_resize(&mut self, target: usize) -> Result<usize, tessera_engine_hooks::Error> {
                self.resize_kv_pool(target)
            }
            fn peer_copy_pages(
                &mut self,
                page: usize,
                copies: &[tessera_kv::PageCopy],
            ) -> Result<(), tessera_engine_hooks::Error> {
                self.copy_kept_pages(page, copies)
            }
        }
    };
}

impl_kept_peer!(MtpDrafter);
impl_kept_peer!(DflyDrafter);
