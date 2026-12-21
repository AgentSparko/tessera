//! On-demand GPU transpose cache for MXFP4 weights.

use crate::device::{Runner, device_buf};
use crate::{Grid, pause_grid};
use std::collections::{HashMap, HashSet};
use tessera_gpukit::Error as GpuError;
use tessera_gpukit::backend::Backend;
use tessera_gpukit::device::{Device, DeviceBuffer, cached_source};
use tessera_gpukit::launch::{KernelArgs, Launch, launch_grid};
use tessera_lower::{Plan, Slot};
use tessera_run::Error;
use tessera_steps::mx4_kn::{
    Mx4KnReq, REPACK_ENTRY, REPACK_SRC, REPACK_THREADS, plan_reqs, req_of, spans_overlap,
};

type Key = (u64, usize, u32, u32, u32);

/// Caches GPU repacks of MXFP4 weights.
pub(crate) struct Mx4KnCache<D: Device> {
    pub(crate) kernel: Option<D::Kernel>,
    pub(crate) entries: HashMap<Key, DeviceBuffer<D>>,
    reqs: Vec<Mx4KnReq>,
}

impl<D: Device> Default for Mx4KnCache<D> {
    fn default() -> Self {
        Self {
            kernel: None,
            entries: HashMap::new(),
            reqs: Vec::new(),
        }
    }
}

impl<D: Device> Mx4KnCache<D> {
    pub(crate) fn bind_plan(&mut self, plan: &Plan) {
        self.reqs = plan_reqs(plan);
    }
    pub(crate) fn ptr(&self, src_ptr: u64, slot: Slot) -> u64 {
        req_of(slot)
            .and_then(|r| self.entries.get(&(src_ptr, r.bytes, r.count, r.n, r.k)))
            .map_or(0, DeviceBuffer::device_ptr)
    }
    pub(crate) fn bytes(&self) -> u64 {
        self.entries.values().map(|b| b.size() as u64).sum()
    }
    fn keys(&self, ptr: impl Fn(Slot) -> u64) -> HashSet<Key> {
        self.reqs
            .iter()
            .map(|r| (ptr(r.slot), r.bytes, r.count, r.n, r.k))
            .collect()
    }
    pub(crate) fn take_overlapping(&mut self, base: u64, len: usize) -> Vec<DeviceBuffer<D>> {
        self.entries
            .extract_if(|&(s, b, ..), _| spans_overlap(s, b, base, len))
            .map(|(_, v)| v)
            .collect()
    }
}

impl<D: Device + Launch<Kernel = <D as Device>::Kernel>> Mx4KnCache<D> {
    pub(crate) fn ensure(
        &mut self,
        ctx: &D,
        ptr_of: impl Fn(Slot) -> u64,
        span_of: impl Fn(Slot) -> usize,
        mut on_repack: impl FnMut() -> Result<(), Error>,
    ) -> Result<bool, Error> {
        let mut ran = false;
        for &r in &self.reqs {
            if span_of(r.slot) < r.bytes {
                return Err(GpuError::Gpu("mxfp4_kn requires contiguous weight").into());
            }
            let src = ptr_of(r.slot);
            let key = (src, r.bytes, r.count, r.n, r.k);
            if self.entries.contains_key(&key) {
                continue;
            }
            if D::BACKEND != Backend::Cuda {
                return Err(GpuError::Gpu("mxfp4_kn requires CUDA").into());
            }
            if !ran {
                on_repack()?;
            }
            let dst = DeviceBuffer::<D>::alloc(ctx, r.bytes)?;
            let k = match &self.kernel {
                Some(k) => k,
                None => self
                    .kernel
                    .insert(cached_source::<D>(REPACK_SRC, REPACK_ENTRY)?),
            };
            let across = (r.n as usize / 8).div_ceil(4) * (r.k as usize / 32);
            let mut a = KernelArgs::new();
            a.device_ptr(src)
                .device_ptr(dst.device_ptr())
                .u32(r.n)
                .u32(r.k);
            launch_grid(ctx, k, across, r.count as usize, REPACK_THREADS, 0, &mut a)?;
            self.entries.insert(key, dst);
            ran = true;
        }
        if ran {
            ctx.finish()?;
        }
        Ok(ran)
    }
}

impl<D: Device + Launch<Kernel = <D as Device>::Kernel>> Runner<D> {
    pub(crate) fn mx4_kn_ptr(&self, slot: Slot) -> u64 {
        let src = device_buf::<D>(self.base.held.get(slot)).device_ptr() + slot.start() as u64;
        self.mx4_kn.ptr(src, slot)
    }
    pub(crate) fn ensure_mx4_kn(&mut self, mut sum: Grid<'_>) -> Result<(), Error> {
        if !self.mx4_kn.reqs.is_empty() {
            let keys = self.active_kn();
            let delta = keys
                .iter()
                .filter(|k| !self.mx4_kn.entries.contains_key(*k))
                .map(|k| k.1 as u64)
                .sum();
            if delta > 0 {
                if self.base.budget.is_some() {
                    // Pause before trim frees idle tap/stash under budget.
                    pause_grid(&mut sum)?;
                    sum = None;
                    self.trim_mx4_kn(&mut sum)?;
                }
                self.check_var_budget(delta)?;
            }
        }
        let h = &self.base.held;
        let res = self.mx4_kn.ensure(
            self.ctx,
            |s| device_buf::<D>(h.get(s)).device_ptr() + s.start() as u64,
            |s| h.get(s).bytes().saturating_sub(s.start()),
            || pause_grid(&mut sum),
        );
        self.sync_ledger();
        res?;
        Ok(())
    }
    fn active_kn(&self) -> HashSet<Key> {
        // Failed binds can leave fewer slots than the plan references.
        if self.dirty {
            return HashSet::new();
        }
        self.mx4_kn
            .keys(|s| device_buf::<D>(self.base.held.get(s)).device_ptr() + s.start() as u64)
    }
    pub(crate) fn has_idle_kn(&self) -> bool {
        if self.mx4_kn.entries.is_empty() {
            return false;
        }
        let active = self.active_kn();
        self.mx4_kn.entries.keys().any(|key| !active.contains(key))
    }
    pub(crate) fn trim_mx4_kn(&mut self, sum: &mut Grid<'_>) -> Result<(), Error> {
        if self.mx4_kn.entries.is_empty() {
            return Ok(());
        }
        let active = self.active_kn();
        self.remove_kn(|key| !active.contains(key), sum)
    }
    pub(crate) fn invalidate_mx4_kn(
        &mut self,
        span: Option<(u64, usize)>,
        sum: &mut Grid<'_>,
    ) -> Result<(), Error> {
        self.remove_kn(
            |&(s, b, ..)| span.is_none_or(|(base, len)| spans_overlap(s, b, base, len)),
            sum,
        )
    }
    fn remove_kn(
        &mut self,
        remove: impl Fn(&Key) -> bool,
        sum: &mut Grid<'_>,
    ) -> Result<(), Error> {
        if self.mx4_kn.entries.keys().any(&remove) {
            pause_grid(sum)?;
            self.clear_graphs()?;
            self.finish_ctx()?;
            self.mx4_kn.entries.retain(|k, _| !remove(k));
            self.sync_ledger();
        }
        Ok(())
    }
}
