//! `Run` trait implementation forwarding through `Rank`.
use super::{Inner, Rank, carried, gathered, gathered_rows, grid_mut, summed, summed_slice, wire};
use crate::{Backed, Base, Error, HostPool, Run, SavedKv, TapStageOp, TapStageOut};
use std::{ops::Range, sync::Arc, time::Instant};
use tessera_engine_comm::Transport;
use tessera_gpukit::Platform;
use tessera_kv::Move;
use tessera_lower::Precision;
use tessera_lower::{
    Launching, Plan, Step,
    kernels::{AllGather, GatherRows, ReduceScatter},
};
use tessera_mem::{DType, Tensor};
const VOTE_HEAD: [u8; 6] = [0xFE, 0x54, 0x53, 0x56, 0x4F, 0x54];
pub(super) fn vote_frame(tag: u8) -> [u8; 7] {
    let [a, b, c, d, e, f] = VOTE_HEAD;
    [a, b, c, d, e, f, tag]
}
pub(super) fn is_vote(v: &[u8]) -> bool {
    v.len() == 7 && v[..6] == VOTE_HEAD && v[6] <= 2
}
impl<T: Transport> Rank<T> {
    fn sum_wait_barrier(&self, step: &Step) -> bool {
        self.base().profile.is_some()
            && !matches!(step.kernel.name(), AllGather::NAME | GatherRows::NAME)
    }
    fn abort_data(&mut self) {
        if self.transport.ranks() > 1 {
            let _ = self.transport.exchange(&[]);
        }
    }
    pub(super) fn exchange_data(&mut self, bytes: &[u8]) -> Result<Vec<Vec<u8>>, Error> {
        match self.transport.exchange(bytes) {
            Ok(parts) => Ok(parts),
            Err(e @ tessera_engine_comm::Error::Fit(_)) => {
                self.abort_data();
                Err(e.into())
            }
            Err(e) => Err(e.into()),
        }
    }
    fn abort_host_cross(&mut self, step: &Step) {
        if self.transport.ranks() > 1 {
            let _ = self.transport.exchange(if self.sum_wait_barrier(step) {
                &[2]
            } else {
                &[]
            });
        }
    }
    fn read_or_abort(&mut self, step: &Step) -> Result<Tensor, Error> {
        let res = self.read(step.reads[0]);
        res.inspect_err(|_| self.abort_host_cross(step))
    }
    /// Runs one crossing step over host transport.
    pub(super) fn host_cross(&mut self, step: &Step) -> Result<(), Error> {
        match step.kernel.name() {
            AllGather::NAME => self.exchange_gather(step, false),
            GatherRows::NAME => self.exchange_gather(step, true),
            ReduceScatter::NAME => {
                let start = step.kernel.sizes()[0];
                let Some(end) = start.checked_add(step.write.len) else {
                    self.abort_host_cross(step);
                    return Err(Error::RankOrder);
                };
                self.exchange_sum(step, "reduce_scatter", Some(start..end))
            }
            _ => self.exchange_sum(step, "all_reduce", None),
        }
    }
    fn exchange_sum(
        &mut self,
        step: &Step,
        tag: &str,
        slice: Option<Range<usize>>,
    ) -> Result<(), Error> {
        let start = Instant::now();
        let part = self.read_or_abort(step)?;
        let dtype = part.dtype();
        let mut at = self.lap(&format!("{tag}: read"), start);
        if self.base().profile.is_some() {
            if self.transport.exchange(&[])?.iter().any(|v| !v.is_empty()) {
                return Err(Error::RankOrder);
            }
            at = self.lap(&format!("{tag}: wait"), at);
        }
        let (elem, expected) = (dtype.bytes(), part.bytes().len());
        if !matches!(dtype, DType::F32 | DType::Bf16)
            || expected == 0
            || elem == 0
            || !expected.is_multiple_of(elem)
        {
            self.abort_data();
            return Err(Error::RankOrder);
        }
        let parts = self.exchange_data(part.bytes())?;
        at = self.lap(&format!("{tag}: transfer"), at);
        if parts.iter().any(|p| p.len() != expected || is_vote(p)) {
            return Err(Error::RankOrder);
        }
        let count = expected / elem;
        let parts: Vec<Vec<f32>> = parts
            .iter()
            .map(|p| {
                Tensor::from_bytes(vec![count], dtype, p)
                    .view()
                    .to_f32()
                    .expect("floats")
            })
            .collect();
        let (wire, iter) = (wire(step), parts.iter().map(Vec::as_slice));
        let sum = match slice {
            Some(range) if range.end <= count && range.len() == step.write.len => {
                summed_slice(iter, range, |x| wire.round(x))
            }
            None if count == step.write.len => summed(iter, |x| wire.round(x)),
            _ => return Err(Error::RankOrder),
        };
        let sum = match step.write.form.name() {
            "bf16" => {
                let raw: Vec<u8> = sum
                    .into_iter()
                    .flat_map(|x| tessera_graph::Bf16::from(x).0.to_le_bytes())
                    .collect();
                Tensor::from_bytes(vec![step.write.len], DType::Bf16, &raw)
            }
            _ => Tensor::f32(vec![step.write.len], sum),
        };
        self.write(step.write, sum.view())?;
        self.lap(&format!("{tag}: sum"), at);
        self.lap(tag, start);
        Ok(())
    }
    fn exchange_gather(&mut self, step: &Step, by_rows: bool) -> Result<(), Error> {
        let start = Instant::now();
        let part = self.read_or_abort(step)?;
        if part.bytes().is_empty() || is_vote(part.bytes()) {
            self.abort_data();
            return Err(Error::RankOrder);
        }
        let parts = self.exchange_data(part.bytes())?;
        if parts.iter().any(|p| p.is_empty() || is_vote(p)) {
            return Err(Error::RankOrder);
        }
        let elem = part.dtype().bytes();
        let unit = if by_rows {
            (elem > 0).then_some(elem)
        } else {
            step.kernel.sizes()[0].checked_mul(elem).filter(|&u| u > 0)
        };
        let Some((unit, want)) = unit.zip(step.write.len.checked_mul(elem)) else {
            return Err(Error::RankOrder);
        };
        if parts.iter().map(Vec::len).sum::<usize>() != want
            || !parts.iter().all(|p| p.len().is_multiple_of(unit))
        {
            return Err(Error::RankOrder);
        }
        let bytes = if by_rows {
            gathered_rows(&parts)
        } else {
            gathered(&parts, step.kernel.sizes()[0])
        };
        self.write(
            step.write,
            Tensor::from_bytes(vec![step.write.len], part.dtype(), &bytes).view(),
        )?;
        self.lap(if by_rows { "gather_rows" } else { "all_gather" }, start);
        Ok(())
    }
}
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
    fwd_run!(ref base() -> &Base);
    fwd_run!(mut base_mut() -> &mut Base);
    fwd_run!(ref attic_bytes() -> u64);
    fwd_run!(ref validate_plan(plan: &Plan) -> Result<(), Error>);
    fn replan(&mut self, plan: &Plan) -> Result<(), Error> {
        let res = carried(plan, grid_mut(&mut self.grid).as_deref()).and_then(|()| match &mut self
            .runner
        {
            Inner::Device(dev) => dev.replan_with(plan, grid_mut(&mut self.grid)),
            Inner::Plain(r) => r.replan(plan),
        });
        self.agree_replan(res)
    }
    fn replan_shared(&mut self, plan: Arc<Plan>) -> Result<(), Error> {
        let res =
            carried(&plan, grid_mut(&mut self.grid).as_deref()).and_then(|()| {
                match &mut self.runner {
                    Inner::Device(dev) => dev.replan_shared_with(plan, grid_mut(&mut self.grid)),
                    Inner::Plain(r) => r.replan_shared(plan),
                }
            });
        self.agree_replan(res)
    }
    fn abort_replan(&mut self) -> Result<(), Error> {
        self.agree_replan(Err(Error::RankOrder))
    }
    fn require_replan_vote(&mut self) {
        self.vote_replan = true;
    }
    fwd_run!(mut gather(plan: &Plan, jobs: &mut Vec<crate::kernels::Pending>) -> ());
    fwd_run!(pause build(jobs: Vec<crate::kernels::Pending>) -> Result<(), Error>);
    fwd_run!(pause stage_weights(plan: &Plan) -> Result<(), Error>);
    fwd_run!(pause drop_extra_weights(base: &Plan) -> Result<(), Error>);
    fn upload_weight(&mut self, w: u32, s: tessera_lower::Slot, b: &[u8]) -> Result<(), Error> {
        match &mut self.runner {
            Inner::Device(dev) => dev.upload_weight_with(w, s, b, grid_mut(&mut self.grid)),
            Inner::Plain(r) => {
                if crate::held::is_var_weight(s.form.name())
                    && let Some(g) = grid_mut(&mut self.grid)
                {
                    g.pause()?;
                }
                r.upload_weight(w, s, b)
            }
        }
    }
    fn upload_held_weight(
        &mut self,
        w: u32,
        p: Option<u8>,
        s: tessera_lower::Slot,
        n: usize,
        b: &[u8],
    ) -> Result<(), Error> {
        match &mut self.runner {
            Inner::Device(dev) => {
                dev.upload_held_weight_with(w, p, s, n, b, grid_mut(&mut self.grid))
            }
            Inner::Plain(r) => {
                if (p.is_none() && crate::held::is_var_weight(s.form.name()))
                    && let Some(g) = grid_mut(&mut self.grid)
                {
                    g.pause()?;
                }
                r.upload_held_weight(w, p, s, n, b)
            }
        }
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
    fwd_run!(ref can_sample_rows() -> bool);

    fn sample_rows(
        &mut self,
        slot: tessera_lower::Slot,
        vocab: usize,
        rows: &[crate::SampleRow],
    ) -> Result<Option<Vec<u32>>, Error> {
        let non_cap = grid_mut(&mut self.grid).is_some_and(|g| !g.capturable());
        self.pause_if(non_cap)?;
        let res = self.runner.run_mut().sample_rows(slot, vocab, rows);
        finish_sync(&mut self.queued_sums, grid_mut(&mut self.grid), res)
    }

    fn sample_rows_into(
        &mut self,
        slot: tessera_lower::Slot,
        vocab: usize,
        rows: &[crate::SampleRow],
        dst: u64,
        param_slot: (usize, usize),
    ) -> Result<bool, Error> {
        let non_cap = grid_mut(&mut self.grid).is_some_and(|g| !g.capturable());
        self.pause_if(non_cap)?;
        self.runner
            .run_mut()
            .sample_rows_into(slot, vocab, rows, dst, param_slot)
    }

    fn verify_rows(
        &mut self,
        slot: tessera_lower::Slot,
        vocab: usize,
        rows: &[crate::VerifyRow],
    ) -> Result<Option<Vec<crate::Drawn>>, Error> {
        let non_cap = grid_mut(&mut self.grid).is_some_and(|g| !g.capturable());
        self.pause_if(non_cap)?;
        let res = self.runner.run_mut().verify_rows(slot, vocab, rows);
        finish_sync(&mut self.queued_sums, grid_mut(&mut self.grid), res)
    }

    fwd_run!(mut copy_state(slot: u32, snap: u32, save: bool) -> Result<bool, Error>);
    fwd_run!(mut restore_state(dst_slot: u32, src_slot: u32, snap: u32) -> Result<bool, Error>);
    fwd_run!(ref has_state_snap(dst: u32, src: u32, snap: u32) -> bool);
    fwd_run!(mut clear_state_snaps(slot: u32, keep: &[u32]) -> ());
    fn write(&mut self, slot: tessera_lower::Slot, src: tessera_mem::View) -> Result<(), Error> {
        match &mut self.runner {
            Inner::Device(dev) => dev.write_with(slot, src, grid_mut(&mut self.grid)),
            Inner::Plain(r) => r.write(slot, src),
        }
    }
    fn read(&self, slot: tessera_lower::Slot) -> Result<Tensor, Error> {
        match &self.runner {
            Inner::Device(dev) => {
                let mut grid = self.grid_ref();
                dev.read_with(slot, grid.as_deref_mut())
            }
            Inner::Plain(r) => r.read(slot),
        }
    }
    fn read_many(&self, slots: &[tessera_lower::Slot]) -> Result<Vec<Tensor>, Error> {
        match &self.runner {
            Inner::Device(dev) => {
                let mut grid = self.grid_ref();
                dev.read_many_with(slots, grid.as_deref_mut())
            }
            Inner::Plain(r) => r.read_many(slots),
        }
    }
    fn kv_bulk(&mut self, op: crate::KvBulkOp<'_, '_>) -> Result<bool, Error> {
        match &mut self.runner {
            Inner::Device(dev) => dev.kv_bulk_with(op, grid_mut(&mut self.grid)),
            Inner::Plain(r) => r.kv_bulk(op),
        }
    }
    fn trim_caches(&mut self) -> Result<(), Error> {
        match &mut self.runner {
            Inner::Device(dev) => {
                dev.trim_caches_with(grid_mut(&mut self.grid), crate::CacheTrim::Full)
            }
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
            votes
                .iter()
                .filter_map(|v| Some(u64::from_le_bytes(v.get(..8)?.try_into().ok()?)))
                .min()
                .filter(|&m| m < u64::MAX)
        };
        Ok(match (agreed, &mut self.runner) {
            (Some(excess), Inner::Device(dev)) => dev.apply_unified_excess(excess),
            _ => None,
        })
    }
    fn check_memory_pressure(
        &mut self,
        plans: usize,
        steps: usize,
    ) -> Result<crate::CacheTrim, Error> {
        use crate::CacheTrim;
        if self.any_integrated == Some(false) {
            return Ok(CacheTrim::None);
        }
        let integrated = self.runner.run().platform().integrated;
        let local = match &self.runner {
            Inner::Device(dev) => dev.cache_pressure(plans, steps),
            Inner::Plain(_) => CacheTrim::None,
        };
        let trim = if self.transport.ranks() <= 1 {
            self.any_integrated = Some(integrated);
            local
        } else {
            let vote = u8::from(integrated) | ((local as u8) << 1);
            let votes = self.transport.exchange(&[vote])?;
            let any_int = votes.iter().any(|v| v.first().is_some_and(|b| b & 1 != 0));
            let mut max = CacheTrim::None;
            for v in &votes {
                let code = match v.first().copied() {
                    Some(b) if v.len() == 1 && (b >> 1) <= 2 => b >> 1,
                    _ => return Err(Error::OutputsDisagree),
                };
                max = max.max(CacheTrim::from_u8(code));
            }
            self.any_integrated = Some(any_int);
            max
        };
        if trim == CacheTrim::None {
            return Ok(CacheTrim::None);
        }
        let res = match &mut self.runner {
            Inner::Device(dev) => dev.trim_caches_with(grid_mut(&mut self.grid), trim),
            Inner::Plain(r) if trim == CacheTrim::Full => r.trim_caches(),
            Inner::Plain(_) => Ok(()),
        };
        if self.transport.ranks() <= 1 {
            return res.map(|()| trim);
        }
        let votes = self.transport.exchange(&[u8::from(res.is_err())])?;
        if votes.iter().any(|v| v.first() == Some(&1)) {
            return Err(res.err().unwrap_or(Error::RankOrder));
        }
        Ok(trim)
    }
    /// Runs these steps. Sums wait for every rank.
    fn submit(&mut self, steps: Range<usize>) -> Result<(), Error> {
        self.run_steps(steps, true)
    }
    fn agree_prep(&mut self, res: Result<(), Error>) -> Result<(), Error> {
        self.agree_outcome(res)
    }
    fn agree_range(&mut self, v: u64) -> Result<(u64, u64), Error> {
        self.agree_range(v)
    }
    fn agree_bytes(&mut self, bytes: &[u8]) -> Result<bool, Error> {
        self.agree_bytes(bytes)
    }
    /// Queues steps without trailing sync when using a device grid.
    fn queue(&mut self, steps: Range<usize>) -> Result<(), Error> {
        self.run_steps(steps, false)
    }
    fn supports_overlap(&self) -> bool {
        self.runner.run().supports_overlap()
            && (self.transport.ranks() <= 1 || self.grid_read().is_some_and(|g| g.capturable()))
    }
    fwd_run!(mut set_lane(lane: u8) -> ());
    fwd_run!(mut record_lane(lane: u8, slot: usize) -> Result<(), Error>);
    fwd_run!(mut wait_lane(lane: u8, slot: usize) -> Result<(), Error>);
    fwd_run!(ref check_ready() -> Result<(), Error>);
    fwd_run!(ref address(slot: tessera_lower::Slot) -> Option<u64>);
    fn copy_from(
        &mut self,
        dst: tessera_lower::Slot,
        off: usize,
        src: u64,
        n: usize,
    ) -> Result<(), Error> {
        match &mut self.runner {
            Inner::Device(dev) => dev.copy_from_with(dst, off, src, n, grid_mut(&mut self.grid)),
            Inner::Plain(r) => r.copy_from(dst, off, src, n),
        }
    }
    fn tap_stage(&mut self, op: TapStageOp<'_>) -> Result<TapStageOut, Error> {
        match op {
            TapStageOp::Alloc { slot, bytes } => {
                let local = (|| {
                    let probe = TapStageOp::Probe {
                        slot,
                        min_bytes: bytes,
                    };
                    let need = self.runner.run_mut().tap_stage(probe)? != TapStageOut::Done;
                    self.pause_if(need)?;
                    self.runner.run_mut().tap_stage(op)
                })();
                if self.transport.ranks() <= 1 {
                    return local;
                }
                let tag: u8 = match &local {
                    Ok(TapStageOut::Addr { .. }) => 1,
                    Ok(_) => 0,
                    Err(e) if e.is_oom() => 0,
                    Err(_) => 2,
                };
                let votes = self.transport.exchange(&[tag])?;
                if votes.iter().all(|v| v.as_slice() == [1]) {
                    self.ever_staged = true;
                    return local;
                }
                if tag == 1 {
                    let _ = grid_mut(&mut self.grid).map(|g| g.pause());
                    let _ = self.runner.run_mut().tap_stage(TapStageOp::Drop { slot });
                }
                if votes.iter().any(|v| !matches!(v.as_slice(), [0] | [1])) {
                    return match local {
                        Err(e) if !e.is_oom() => Err(e),
                        _ => Err(Error::RankOrder),
                    };
                }
                return Ok(TapStageOut::Unsupported);
            }
            TapStageOp::Drop { slot } => {
                let probe = TapStageOp::Probe { slot, min_bytes: 0 };
                if self.runner.run_mut().tap_stage(probe)? != TapStageOut::Done {
                    return Ok(TapStageOut::Done);
                }
                self.pause_if(true)?;
            }
            TapStageOp::Copy { .. } => {
                let res = self.runner.run_mut().tap_stage(op);
                let vote = match &res {
                    Ok(_) => Ok(()),
                    Err(Error::OverBudget { planned, budget }) => {
                        let (planned, budget) = (*planned, *budget);
                        Err(Error::OverBudget { planned, budget })
                    }
                    Err(e) if e.is_oom() => Err(Error::OverBudget {
                        planned: 0,
                        budget: 0,
                    }),
                    Err(_) => Err(Error::RankOrder),
                };
                return match self.agree_outcome(vote) {
                    Ok(()) => res,
                    Err(e @ Error::OverBudget { .. }) => res.and(Err(e)),
                    Err(e) => match res {
                        Err(local) if !local.is_oom() => Err(local),
                        _ => Err(e),
                    },
                };
            }
            _ => {}
        }
        self.runner.run_mut().tap_stage(op)
    }
    fn launching(&mut self, how: Launching) {
        self.pdl = how.pdl;
        if let Some(grid) = grid_mut(&mut self.grid) {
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
        self.pause_if(true)?;
        self.runner.run_mut().repeat(step, times)
    }
    fn clocked(&mut self, steps: Range<usize>) -> Result<Option<f64>, Error> {
        let has_cross = steps
            .clone()
            .any(|i| self.runner.run().plan().steps[i].kernel.crosses());
        if !has_cross {
            self.pause_if(true)?;
            return self.runner.run_mut().clocked(steps);
        }
        self.submit(steps).map(|_| None)
    }
    fwd_run!(mut refresh() -> Result<Vec<crate::Reload>, Error>);
    fwd_run!(ref dump() -> Result<Vec<std::path::PathBuf>, Error>);
    fwd_run!(pause marks(step: usize) -> Result<Option<crate::Marks>, Error>);
    fwd_run!(ref step_attrs(step: usize) -> Option<tessera_gpukit::device::KernelAttrs>);
    fwd_run!(ref device() -> String);
    fwd_run!(ref compiled() -> (usize, usize));
    fwd_run!(ref platform() -> Platform);
    fwd_run!(ref precision() -> Precision);
}

fn finish_sync<O>(
    queued: &mut bool,
    grid: Option<&mut (dyn crate::Sum + 'static)>,
    res: Result<Option<O>, Error>,
) -> Result<Option<O>, Error> {
    match res {
        Ok(Some(out)) => {
            if std::mem::take(queued)
                && let Some(g) = grid
            {
                g.check()?;
            }
            Ok(Some(out))
        }
        Ok(None) => Ok(None),
        Err(e) => {
            if std::mem::take(queued)
                && let Some(g) = grid
            {
                let _ = g.check();
            }
            Err(e)
        }
    }
}
