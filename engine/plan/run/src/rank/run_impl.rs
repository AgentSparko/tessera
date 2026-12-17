//! `Run` trait implementation forwarding through `Rank`.

use super::{Inner, Rank, carried};
use crate::{Backed, Base, Error, HostPool, Run, SavedKv, TapStageOp, TapStageOut};
use std::ops::Range;
use std::sync::Arc;
use std::time::Instant;
use tessera_codegen::Precision;
use tessera_engine_comm::Transport;
use tessera_gpukit::Platform;
use tessera_kv::Move;
use tessera_lower::{Launching, Plan};

macro_rules! fwd_run {
    (mut $f:ident($($a:ident: $t:ty),*) -> $r:ty) => {
        fn $f(&mut self, $($a: $t),*) -> $r { self.runner.run_mut().$f($($a),*) }
    };
    (ref $f:ident($($a:ident: $t:ty),*) -> $r:ty) => {
        fn $f(&self, $($a: $t),*) -> $r { self.runner.run().$f($($a),*) }
    };
    (pause $f:ident($($a:ident: $t:ty),*) -> $r:ty) => {
        fn $f(&mut self, $($a: $t),*) -> $r { self.pause_if(true)?; self.runner.run_mut().$f($($a),*) }
    };
}

impl<T: Transport> Run for Rank<T> {
    fn base(&self) -> &Base {
        self.runner.run().base()
    }

    fn base_mut(&mut self) -> &mut Base {
        self.runner.run_mut().base_mut()
    }

    fn replan(&mut self, plan: &Plan) -> Result<(), Error> {
        let res = carried(plan, self.grid.as_deref()).and_then(|()| match &mut self.runner {
            Inner::Device(dev) => dev.replan_with(plan, self.grid.as_deref_mut()),
            Inner::Plain(r) => r.replan(plan),
        });
        self.agree_replan(res)
    }

    fn replan_shared(&mut self, plan: Arc<Plan>) -> Result<(), Error> {
        let res = carried(&plan, self.grid.as_deref()).and_then(|()| match &mut self.runner {
            Inner::Device(dev) => dev.replan_shared_with(plan, self.grid.as_deref_mut()),
            Inner::Plain(r) => r.replan_shared(plan),
        });
        self.agree_replan(res)
    }

    fwd_run!(mut gather(plan: &Plan, jobs: &mut Vec<crate::kernels::Pending>) -> ());
    fwd_run!(pause build(jobs: Vec<crate::kernels::Pending>) -> Result<(), Error>);
    fwd_run!(pause stage_weights(plan: &Plan) -> Result<(), Error>);
    fwd_run!(pause drop_extra_weights(base: &Plan) -> Result<(), Error>);

    fn upload_weight(&mut self, w: u32, s: tessera_lower::Slot, b: &[u8]) -> Result<(), Error> {
        self.pause_if(crate::held::is_var_weight(s.form.name()))?;
        self.runner.run_mut().upload_weight(w, s, b)
    }

    fn upload_held_weight(
        &mut self,
        w: u32,
        p: Option<u8>,
        s: tessera_lower::Slot,
        n: usize,
        b: &[u8],
    ) -> Result<(), Error> {
        self.pause_if(p.is_none() && crate::held::is_var_weight(s.form.name()))?;
        self.runner.run_mut().upload_held_weight(w, p, s, n, b)
    }

    fwd_run!(mut download_kept_pages(p: &[u32], g: usize, dst: &mut [u8]) -> Result<bool, Error>);
    fwd_run!(mut upload_kept_pages(p: &[u32], g: usize, src: &[u8]) -> Result<bool, Error>);

    fn open_host_kv(&mut self, pages: usize, page: usize, by: Backed) -> Result<HostPool, Error> {
        let _ = self.pause_if(true);
        self.runner.run_mut().open_host_kv(pages, page, by)
    }

    fn take_host_kv(&mut self) -> Option<SavedKv> {
        let _ = self.pause_if(true);
        self.runner.run_mut().take_host_kv()
    }

    fwd_run!(mut stash_host_kv(pool: Option<SavedKv>) -> ());
    fwd_run!(mut move_kv_pages(kind: Move, pairs: &[(u32, u32)]) -> Result<bool, Error>);
    fwd_run!(mut copy_state(slot: u32, snap: u32, save: bool) -> Result<bool, Error>);
    fwd_run!(mut restore_state(dst_slot: u32, src_slot: u32, snap: u32) -> Result<bool, Error>);
    fwd_run!(ref has_state_snap(dst: u32, src: u32, snap: u32) -> bool);
    fwd_run!(mut clear_state_snaps(slot: u32, keep: &[u32]) -> ());

    fn trim_caches(&mut self) -> Result<(), Error> {
        match &mut self.runner {
            Inner::Device(dev) => dev.trim_caches_with(self.grid.as_deref_mut()),
            Inner::Plain(r) => r.trim_caches(),
        }
    }

    fn sync_cache_budget(&mut self) -> Result<Option<usize>, Error> {
        let local = match &self.runner {
            Inner::Device(dev) => dev.unified_excess().map(|v| v.min(u64::MAX - 1)),
            Inner::Plain(_) => None,
        };
        let agreed = if self.transport.ranks() <= 1 {
            local
        } else {
            let votes = self
                .transport
                .exchange(&local.unwrap_or(u64::MAX).to_le_bytes())?;
            let min = votes
                .iter()
                .filter_map(|v| Some(u64::from_le_bytes(v.get(..8)?.try_into().ok()?)))
                .min()
                .unwrap_or(u64::MAX);
            (min < u64::MAX).then_some(min)
        };
        Ok(match (agreed, &mut self.runner) {
            (Some(excess), Inner::Device(dev)) => dev.apply_unified_excess(excess),
            _ => None,
        })
    }

    fn check_memory_pressure(&mut self, has_plans: bool) -> Result<bool, Error> {
        if self.any_integrated == Some(false) {
            return Ok(false);
        }
        let integrated = self.runner.run().platform().integrated;
        let local = match &self.runner {
            Inner::Device(dev) => dev.has_cache_pressure(has_plans),
            Inner::Plain(_) => false,
        };
        let trim = if self.transport.ranks() <= 1 {
            self.any_integrated = Some(integrated);
            local
        } else {
            let vote = u8::from(integrated) | (u8::from(local) << 1);
            let votes = self.transport.exchange(&[vote])?;
            let any_int = votes.iter().any(|v| v.first().is_some_and(|b| b & 1 != 0));
            self.any_integrated = Some(any_int);
            votes.iter().any(|v| v.first().is_some_and(|b| b & 2 != 0))
        };
        if !trim {
            return Ok(false);
        }
        let res = self.trim_caches();
        if self.transport.ranks() <= 1 {
            res?;
            return Ok(true);
        }
        let err = u8::from(res.is_err());
        let votes = self.transport.exchange(&[err])?;
        if votes.iter().any(|v| v.first() == Some(&1)) {
            return match res {
                Err(e) => Err(e),
                Ok(()) => Err(Error::RankOrder),
            };
        }
        Ok(true)
    }

    /// Runs these steps. Sums wait for every rank.
    fn submit(&mut self, steps: Range<usize>) -> Result<(), Error> {
        self.run_steps(steps, true)
    }

    /// Queues steps without trailing sync when using a device grid.
    fn queue(&mut self, steps: Range<usize>) -> Result<(), Error> {
        self.run_steps(steps, false)
    }

    fn supports_overlap(&self) -> bool {
        self.runner.run().supports_overlap()
            && (self.transport.ranks() <= 1 || self.grid.as_ref().is_some_and(|g| g.capturable()))
    }

    fwd_run!(mut set_lane(lane: u8) -> ());
    fwd_run!(mut record_lane(lane: u8, slot: usize) -> Result<(), Error>);
    fwd_run!(mut wait_lane(lane: u8, slot: usize) -> Result<(), Error>);

    fwd_run!(ref check_ready() -> Result<(), Error>);
    fwd_run!(ref address(slot: tessera_lower::Slot) -> Option<u64>);
    fwd_run!(mut copy_from(dst: tessera_lower::Slot, off: usize, src: u64, n: usize) -> Result<(), Error>);

    fn tap_stage(&mut self, op: TapStageOp<'_>) -> Result<TapStageOut, Error> {
        match op {
            TapStageOp::Alloc { slot, bytes } => {
                let local = (|| {
                    let hit = self.runner.run_mut().tap_stage(TapStageOp::Probe {
                        slot,
                        min_bytes: bytes,
                    })?;
                    self.pause_if(hit != TapStageOut::Done)?;
                    self.runner.run_mut().tap_stage(op)
                })();
                if self.transport.ranks() <= 1 {
                    return local;
                }
                let tag = match &local {
                    Ok(TapStageOut::Addr { .. }) => 1u8,
                    Ok(_) | Err(Error::OverBudget { .. }) => 0,
                    Err(_) => 2,
                };
                let votes = self.transport.exchange(&[tag])?;
                if votes.iter().all(|v| v.first() == Some(&1)) {
                    self.ever_staged = true;
                    return local;
                }
                if tag == 1 {
                    if let Some(grid) = &mut self.grid {
                        let _ = grid.pause();
                    }
                    let _ = self.runner.run_mut().tap_stage(TapStageOp::Drop { slot });
                }
                if votes.iter().any(|v| v.first() == Some(&2)) {
                    return match local {
                        Err(e) if !matches!(e, Error::OverBudget { .. }) => Err(e),
                        _ => Err(Error::RankOrder),
                    };
                }
                return Ok(TapStageOut::Unsupported);
            }
            TapStageOp::Drop { slot } => {
                let has = self
                    .runner
                    .run_mut()
                    .tap_stage(TapStageOp::Probe { slot, min_bytes: 0 })?;
                if has != TapStageOut::Done {
                    return Ok(TapStageOut::Done);
                }
                self.pause_if(true)?;
            }
            _ => {}
        }
        self.runner.run_mut().tap_stage(op)
    }

    fn launching(&mut self, how: Launching) {
        self.pdl = how.pdl;
        if let Some(grid) = &mut self.grid {
            let _ = grid.pause();
            grid.set_pdl(how.pdl);
        }
        self.runner.run_mut().launching(how)
    }

    fwd_run!(mut knobs(knobs: &tessera_lower::Knobs, chip: &str) -> ());
    fwd_run!(mut persist(grid: Box<dyn crate::Grid>) -> Result<(), Error>);
    fwd_run!(mut profiling(on: bool) -> ());
    fwd_run!(mut take_profile() -> Option<crate::Profile>);
    fn repeat(&mut self, step: usize, times: usize) -> Result<f64, Error> {
        if self.runner.run().plan().steps[step].kernel.crosses() {
            let start = Instant::now();
            for _ in 0..times {
                self.submit(step..step + 1)?;
            }
            return Ok(start.elapsed().as_secs_f64() / times.max(1) as f64);
        }
        self.runner.run_mut().repeat(step, times)
    }
    fn clocked(&mut self, steps: Range<usize>) -> Result<Option<f64>, Error> {
        let has_cross = steps
            .clone()
            .any(|i| self.runner.run().plan().steps[i].kernel.crosses());
        if !has_cross {
            return self.runner.run_mut().clocked(steps);
        }
        self.submit(steps).map(|_| None)
    }
    fwd_run!(mut refresh() -> Result<Vec<crate::Reload>, Error>);
    fwd_run!(ref dump() -> Result<Vec<std::path::PathBuf>, Error>);
    fwd_run!(mut marks(step: usize) -> Result<Option<crate::Marks>, Error>);
    fwd_run!(ref step_attrs(step: usize) -> Option<tessera_gpukit::device::KernelAttrs>);
    fwd_run!(ref device() -> String);
    fwd_run!(ref compiled() -> (usize, usize));
    fwd_run!(ref platform() -> Platform);
    fwd_run!(ref precision() -> Precision);
}
