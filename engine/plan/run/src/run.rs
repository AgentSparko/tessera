//! Work every backend's plan runner does.
use crate::held::Held;
use crate::kernels::Pending;
use crate::slice::filed;
use crate::weights::{fits_slot, fits_whole, load_extra_packed, parts};
use crate::{Backed, CacheTrim, Error, HostPool, SavedKv, TapStageOp, TapStageOut};
use std::collections::HashMap;
use std::sync::{Arc, OnceLock};
use std::{ops::Range, path::PathBuf};
use tessera_engine_settings::{Lease, Memory, Reads, Settings, progress::Progress};
use tessera_gpukit::Platform;
use tessera_graph::DimName;
use tessera_kv::{Move, PageCopy};
use tessera_lower::Precision;
use tessera_lower::{Arg, Extent, Knobs, Launch, Launching, Loaded, Plan, Shape, Slot, Weight};
use tessera_mem::{DType, Tensor, View, copy};
use tessera_profile::Profile;
pub use tessera_profile::overrides::{Outcome, Reload};
/// State every runner keeps: a plan, its buffers and sizes.
#[derive(Default)]
pub struct Base {
    pub plan: Arc<Plan>,
    pub held: Held,
    /// Runtime dimensions, as last bound.
    pub bound: HashMap<DimName, u32>,
    /// Each step's launches before binding, lazily allocated on first use.
    launches: OnceLock<Vec<OnceLock<Vec<Launch>>>>,
    /// The most bytes a plan may use. `None` checks nothing.
    pub budget: Option<u64>,
    /// Bytes the runner holds beside the plan's buffers.
    pub beside: u64,
    /// Bytes reserved for other co-resident runners during sizing.
    pub reserve: u64,
    /// Bytes of the device stage for state snapshots.
    pub stage: u64,
    /// Whether weights past the budget may page from the host.
    pub streams: bool,
    /// Cold experts copy to VRAM ahead of their reader.
    pub stages: bool,
    /// Set once a sum transport shares the host bus.
    pub shared_bus: bool,
    /// Seconds per step kernel, while profiling.
    pub profile: Option<Profile>,
    pub reads: Reads,
    /// Alternate-plan whole weight slots filled alongside the base plan.
    pub extra_weights: Vec<Loaded>,
    /// Where kernel compiles report while a plan builds.
    pub building: Progress,
    /// Per-slot host snapshots of recurrent kept state.
    pub state_snaps: Vec<[Vec<u8>; STATE_SNAPS]>,
    /// Sparse host-backed landmark snapshots keyed by `(slot, snap_id)`.
    pub host_snaps: HashMap<(u32, u32), Vec<u8>>,
    /// Count of cold lower, alloc, compile, and capture events.
    pub cold_events: u64,
    /// Shared live reservation slot, absent on passive sizers.
    lease: Option<Lease>,
}
/// Fixed per-slot recurrent state snapshot capacity (`0..STATE_SNAPS`).
pub const STATE_SNAPS: usize = 4;
/// Bytes of one slot's recurrent state, staged for host snapshots.
pub fn stage_bytes(plan: &Plan) -> usize {
    recurrent_slices(plan, 0).1
}
/// Byte slices of `slot`'s recurrent kept buffers and total bytes.
pub fn recurrent_slices(plan: &Plan, slot: u32) -> (Vec<(Slot, usize, usize)>, usize) {
    let (mut slices, mut total) = (Vec::new(), 0usize);
    for (&(_, s), info) in plan.kept.iter().zip(&plan.kept_info) {
        if info.context == 1 && slot < info.slots {
            let off = s.form.offset(slot as usize * info.width as usize);
            let len = s.form.bytes(info.width as usize);
            if len > 0 {
                slices.push((s, off, len));
                total += len;
            }
        }
    }
    (slices, total)
}
impl Base {
    /// Empty, with the plan budget `memory` gives on `platform`.
    pub fn new(memory: Memory, platform: &Platform) -> Self {
        // Discrete GPUs keep a tenth spare.
        let budget = match memory {
            Memory::Off => None,
            Memory::Bytes(bytes) => Some(bytes),
            Memory::Device if platform.memory == 0 => None,
            Memory::Device if platform.integrated => Some(platform.memory),
            Memory::Device => Some(platform.memory - platform.memory / 10),
        };
        Self {
            budget,
            ..Self::default()
        }
    }
    /// Empty, sharing `settings.ledger` on `platform`.
    pub fn for_settings(settings: &Settings, platform: &Platform) -> Self {
        let mut base = Self::new(settings.memory, platform);
        base.lease = Some(settings.ledger.claim(&platform.backend));
        base
    }
    /// Bytes reserved by other live runners on the same backend.
    pub fn other_bytes(&self) -> u64 {
        self.lease.as_ref().map_or(0, |l| l.others())
    }
    /// Bytes currently reserved by this runner in the ledger.
    pub fn reserved_bytes(&self) -> u64 {
        self.lease.as_ref().map_or(0, |l| l.get())
    }
    /// Remaining budget after other live runners on the same backend.
    pub fn avail_budget(&self) -> Option<u64> {
        self.budget.map(|l| l.saturating_sub(self.other_bytes()))
    }
    /// Over-budget error when `local` plus peers exceeds `self.budget`.
    pub fn over_budget(&self, local: u64) -> Option<Error> {
        let (budget, planned) = (self.budget?, local.saturating_add(self.other_bytes()));
        (planned > budget).then_some(Error::OverBudget { planned, budget })
    }
    /// Atomically checks `self.budget` and reserves `local` bytes.
    pub fn try_reserve(&self, local: u64) -> Result<(), Error> {
        match &self.lease {
            Some(l) => l
                .try_reserve(local, self.budget)
                .map(|_| ())
                .map_err(|(planned, budget)| Error::OverBudget { planned, budget }),
            None => self.over_budget(local).map_or(Ok(()), Err),
        }
    }
    /// Live bytes held or planned by this runner plus `extra`.
    pub fn live_bytes(&self, extra: u64) -> u64 {
        let held = self.held.total() + self.held.pending_var_bytes() + self.beside + self.stage;
        held.max(self.planned()).saturating_add(extra)
    }
    /// Updates this runner's reservation in the shared backend ledger.
    pub fn sync_ledger(&self, extra: u64) {
        if let Some(lease) = &self.lease {
            lease.set(self.live_bytes(extra));
        }
    }
    /// Extends a device-derived budget with external carveout bytes.
    pub fn extend_budget(&mut self, extra: u64) {
        if let Some(budget) = &mut self.budget {
            *budget = budget.saturating_add(extra);
        }
    }
    /// Memory budget in bytes, if bounded.
    pub fn budget(&self) -> Option<u64> {
        self.budget
    }
    /// Budget bytes in use: the plan and the expert cache.
    pub fn planned(&self) -> u64 {
        let buffers: u64 = self.plan.buffers.iter().map(|b| *b as u64).sum();
        buffers + self.beside + self.stage
    }
    /// Whether `weight` has a staged whole slot.
    pub fn has_extra_weight(&self, weight: u32) -> bool {
        self.extra_weights.iter().any(|l| l.weight == weight)
    }
    /// Records weight slots of `plan` absent from `self.plan`.
    pub fn record_extra_weights(&mut self, plan: &Plan) {
        for &l in &plan.weights {
            let same =
                |w: &Loaded| w.weight == l.weight && w.part == l.part && w.bytes() == l.bytes();
            if !(self.plan.weights.iter().chain(&self.extra_weights)).any(same) {
                self.extra_weights.push(l);
            }
        }
    }
    /// Takes `plan` as the one to run.
    pub fn adopt(&mut self, plan: &Plan) {
        self.adopt_shared(Arc::new(plan.clone()));
    }
    /// Takes a shared `plan` without cloning it.
    pub fn adopt_shared(&mut self, plan: Arc<Plan>) {
        self.plan = plan;
        self.launches = OnceLock::new();
    }
    /// Releases cached unbound launch tables.
    pub fn clear_launches(&mut self) {
        self.launches = OnceLock::new();
    }
    /// Swaps in a saved plan and drops launch tables.
    pub fn swap(&mut self, plan: &mut Arc<Plan>) {
        std::mem::swap(&mut self.plan, plan);
        self.launches = OnceLock::new();
    }
    /// Whether `plan` is new here. Plans over several zones fail.
    pub fn fresh(&self, plan: &Plan) -> Result<bool, Error> {
        self.fresh_with(plan, 0)
    }
    /// Validates staging `plan` against budget before mutating buffers.
    pub fn validate_stage(&self, plan: &Plan) -> Result<(), Error> {
        self.check_stage(plan, 0, false)
    }
    /// Atomically checks and reserves staging `plan` with `extra` bytes.
    pub fn reserve_stage(&self, plan: &Plan, extra: u64) -> Result<(), Error> {
        self.check_stage(plan, extra, true)
    }
    fn check_stage(&self, plan: &Plan, extra: u64, reserve: bool) -> Result<(), Error> {
        let (split, base) = (
            self.held.split_var_weights(plan, true),
            self.held.split_var_weights(&self.plan, true),
        );
        let beside = self.beside + self.stage + extra;
        let held = self.held.total() + self.held.pending_var_bytes() + self.held.stage_delta(plan);
        let planned = held.max(crate::sizer::reused_plan_bytes(&base, &split)) + beside;
        let peak = planned.max(split.buffers.iter().map(|b| *b as u64).sum::<u64>() + beside);
        match reserve {
            true if split.zoned() => Err(Error::Zones),
            true => self.try_reserve(peak),
            false => self.check_budget(&split, peak),
        }
    }
    /// Checks `plan`'s zone and `planned` bytes against `self.budget`.
    pub fn check_budget(&self, plan: &Plan, planned: u64) -> Result<(), Error> {
        if plan.zoned() {
            return Err(Error::Zones);
        }
        self.over_budget(planned).map_or(Ok(()), Err)
    }
    /// Checks `plan`'s zone and memory budget with `extra` bytes.
    pub fn validate(&self, plan: &Plan, extra: u64) -> Result<(), Error> {
        let split = self.held.split_var_weights(plan, false);
        let reused = self.held.reuse_weights(&split, |_, _| None);
        let planned = self.held.plan_bytes(&reused, |_, _| None) + extra;
        self.check_budget(&reused, planned)
    }
    /// Updates active plan buffer size for a resized variable weight.
    pub fn set_plan_buf(&mut self, buffer: u32, need: usize) {
        let b = buffer as usize;
        if self.plan.buffers.get(b).is_some_and(|&cur| cur != need) {
            Arc::make_mut(&mut self.plan).buffers[b] = need;
        }
    }
    /// Syncs active plan buffer sizes for matching variable weight slots.
    pub fn sync_var_plan(&mut self, weight: u32, slot_bytes: usize, need: usize) {
        let mut bufs = Vec::new();
        for l in &self.plan.weights {
            if l.weight == weight
                && l.part.is_none()
                && l.bytes() == slot_bytes
                && crate::held::is_var_weight(l.slot.form.name())
            {
                bufs.push(l.slot.buffer as usize);
            }
        }
        if bufs
            .iter()
            .any(|&b| self.plan.buffers.get(b).is_some_and(|&c| c != need))
        {
            let plan = Arc::make_mut(&mut self.plan);
            for b in bufs {
                if let Some(cur) = plan.buffers.get_mut(b) {
                    *cur = need;
                }
            }
        }
    }
    /// As `fresh`, counting `extra` bytes held beside `plan`'s buffers.
    pub fn fresh_with(&self, plan: &Plan, extra: u64) -> Result<bool, Error> {
        if plan.id != 0 && plan.id == self.plan.id {
            return Ok(false);
        }
        self.validate(plan, extra)?;
        Ok(true)
    }
    /// `slot`'s saved recurrent state `snap`, if any.
    fn snap(&self, slot: u32, snap: u32) -> Option<&Vec<u8>> {
        match (snap as usize) < STATE_SNAPS {
            true => self
                .state_snaps
                .get(slot as usize)
                .map(|v| &v[snap as usize]),
            false => self.host_snaps.get(&(slot, snap)),
        }
    }
    fn launch_table(&self) -> &[OnceLock<Vec<Launch>>] {
        self.launches.get_or_init(|| {
            (0..self.plan.steps.len())
                .map(|_| OnceLock::new())
                .collect()
        })
    }
    /// Each launch of a step, its runtime sizes filled in.
    pub fn launches(&self, step: usize) -> Result<Vec<Launch>, Error> {
        let size = |name| self.bound.get(&name).copied();
        let bound = |l: &Launch| {
            l.clone()
                .bound(&size)
                .ok_or(Error::from(tessera_lower::Error::Unbound))
        };
        let table = self.launch_table();
        let unbound = table[step].get_or_init(|| self.plan.steps[step].launches());
        unbound.iter().map(bound).collect()
    }
    /// Runtime dimensions referenced by `steps`, sorted and unique.
    pub fn step_dims(&self, steps: Range<usize>) -> Vec<DimName> {
        let mut dims = Vec::new();
        let table = self.launch_table();
        for step in steps {
            let unbound = table[step].get_or_init(|| self.plan.steps[step].launches());
            for launch in unbound {
                for arg in &launch.args {
                    if let Arg::Size(Extent::Dim { name, .. })
                    | Arg::Buffer(_, Extent::Dim { name, .. }) = *arg
                    {
                        dims.push(name);
                    }
                }
                if let Shape::Runtime(Extent::Dim { name, .. }) = launch.shape {
                    dims.push(name);
                }
            }
        }
        dims.sort_unstable();
        dims.dedup();
        dims
    }
}
/// The slots of `weight` among `weights`.
fn loaded_of(weights: &[Loaded], weight: u32) -> Vec<Loaded> {
    weights
        .iter()
        .filter(|l| l.weight == weight)
        .copied()
        .collect()
}
/// Whether `slot` holds `dtype` values as they are.
fn plain(slot: Slot, dtype: DType) -> bool {
    let form = slot.form;
    form.block() == 1 && dtype == form.dtype() && form.bytes(1) == dtype.bytes()
}
/// `data` packed into `l`'s slot, failing past its bytes.
fn pack_checked(weight: u32, l: &Loaded, data: &View) -> Result<Vec<u8>, Error> {
    let (axes, dims) = l.slot.axes();
    let packed = l.slot.form.pack_shape(&axes[..dims], &data.to_f32()?);
    match packed.len() > l.bytes() {
        true => Err(Error::WeightSize {
            weight,
            form: l.slot.form.name(),
        }),
        false => Ok(packed),
    }
}
/// Float data for a weight split into file parts.
fn split_floats(weight: u32) -> Error {
    let (form, why) = ("floats", "a split weight takes its file");
    Error::WeightParts { weight, form, why }
}
/// Groups and threads for a line of `count` threads.
pub fn line(count: usize) -> (usize, usize) {
    let threads = count.clamp(1, 256);
    (count.div_ceil(threads), threads)
}
/// A plan with its buffers allocated and kernels compiled.
pub trait Run {
    fn base(&self) -> &Base;
    fn base_mut(&mut self) -> &mut Base;
    /// Checks whether `plan` fits this runner's memory budget.
    fn validate_plan(&self, plan: &Plan) -> Result<(), Error> {
        let base = self.base();
        base.validate(plan, base.beside + base.stage)
    }
    fn plan(&self) -> &Plan {
        &self.base().plan
    }
    fn held(&self) -> &Held {
        &self.base().held
    }
    fn held_mut(&mut self) -> &mut Held {
        &mut self.base_mut().held
    }
    /// Paged kept-slot metadata for `page` on this runner's plan.
    fn kept_page_meta(&self, page: usize) -> Option<Vec<(u32, u32, usize, &'static str)>> {
        Held::kept_page_meta(self.plan(), page)
    }
    /// Downloads `p` physical KV pages packed into `dst`.
    fn download_kept_pages(&mut self, p: &[u32], g: usize, dst: &mut [u8]) -> Result<bool, Error> {
        self.check_ready()?;
        let Some(stride) = dst.len().checked_div(p.len()) else {
            return Ok(true);
        };
        if stride * p.len() != dst.len() {
            return Ok(false);
        }
        let plan = Arc::clone(&self.base().plan);
        for (&id, chunk) in p.iter().zip(dst.chunks_exact_mut(stride)) {
            if !self.held().download_page(&plan, id, g, chunk)? {
                return Ok(false);
            }
        }
        Ok(true)
    }
    /// Uploads `p` physical KV pages packed in `src`.
    fn upload_kept_pages(&mut self, p: &[u32], g: usize, src: &[u8]) -> Result<bool, Error> {
        self.check_ready()?;
        let Some(stride) = src.len().checked_div(p.len()) else {
            return Ok(true);
        };
        if stride * p.len() != src.len() {
            return Ok(false);
        }
        let plan = Arc::clone(&self.base().plan);
        for (&id, chunk) in p.iter().zip(src.chunks_exact(stride)) {
            if !self.held_mut().upload_page(&plan, id, g, chunk)? {
                return Ok(false);
            }
        }
        Ok(true)
    }
    /// Copies leading rows of shared KV pages.
    fn copy_kept_pages(
        &mut self,
        g: usize,
        cs: &[PageCopy],
        sp: Option<bool>,
    ) -> Result<bool, Error> {
        self.check_ready()?;
        let (plan, mut tmp) = (Arc::clone(&self.base().plan), Vec::new());
        let (mut needed, mut matched) = (false, false);
        for &c in cs {
            if c.rows == 0 || c.rows > g || c.from == c.to {
                continue;
            }
            needed = true;
            for (&(_, s), info) in plan.kept.iter().zip(&plan.kept_info) {
                if info.context <= 1
                    || info.page_rows as usize != g
                    || sp.is_some_and(|w| info.sparse != w)
                {
                    continue;
                }
                matched = true;
                let (pe, ce) = (g * info.width as usize, c.rows * info.width as usize);
                let (sb, db) = (c.from as usize * pe, c.to as usize * pe);
                let (so, do_, cl) = (s.form.offset(sb), s.form.offset(db), s.form.bytes(ce));
                let ok = cl > 0
                    && s.form.offset(sb + ce) == so + cl
                    && s.form.offset(db + ce) == do_ + cl;
                let len = if ok { cl } else { s.form.bytes(pe) };
                if so + len > self.held().span(s) || do_ + len > self.held().span(s) {
                    return Ok(false);
                }
                if let Some(base) = self.address(s) {
                    self.copy_from(s, do_, base + so as u64, len)?;
                } else if let Some(buf) = self.held_mut().mapped_slot(s) {
                    buf.copy_within(so..so + len, do_);
                } else {
                    tmp.resize(len, 0);
                    self.held().download(s, so, &mut tmp)?;
                    self.held_mut().upload_at(s, do_, &tmp)?;
                }
            }
        }
        Ok(!needed || matched)
    }
    /// Opens a device-mapped host KV pool of `pages`.
    fn open_host_kv(&mut self, _n: usize, _page: usize, _by: Backed) -> Result<HostPool, Error> {
        Ok(HostPool::None)
    }
    /// Extracts any active or stashed host KV pool.
    fn take_host_kv(&mut self) -> Option<SavedKv> {
        None
    }
    /// Stashes `pool` for reuse on the next `open_host_kv`.
    fn stash_host_kv(&mut self, _pool: Option<SavedKv>) {}
    /// Moves `(vram_phys, host_phys)` sparse KV page pairs as `kind` says.
    fn move_kv_pages(&mut self, _kind: Move, _pairs: &[(u32, u32)]) -> Result<bool, Error> {
        Ok(false)
    }
    /// Whether `sample_rows` can draw on the device.
    fn can_sample_rows(&self) -> bool {
        false
    }
    /// Whether CUDA screened sampling is open and reserved.
    fn can_screen_rows(&mut self, _rows: usize, _vocab: usize) -> bool {
        false
    }
    /// Draws one token per row from F32 logits on device.
    fn sample_rows(
        &mut self,
        _: Slot,
        _: usize,
        _rows: &[crate::SampleRow],
    ) -> Result<Option<Vec<u32>>, Error> {
        Ok(None)
    }
    /// Queues row sampling into device pointer `dst` without sync.
    fn sample_rows_into(
        &mut self,
        _slot: Slot,
        _vocab: usize,
        _rows: &[crate::SampleRow],
        _dst: u64,
        _param_slot: (usize, usize),
    ) -> Result<bool, Error> {
        Ok(false)
    }
    /// Each verify row's redraw without its draft, on device.
    fn verify_rows(
        &mut self,
        _: Slot,
        _: usize,
        _rows: &[crate::VerifyRow],
    ) -> Result<Option<Vec<crate::Drawn>>, Error> {
        Ok(None)
    }
    /// Saves (`save`) or restores `slot`'s `snap` recurrent kept state.
    fn copy_state(&mut self, slot: u32, snap: u32, save: bool) -> Result<bool, Error> {
        if !save {
            return self.restore_state(slot, slot, snap);
        }
        if snap == u32::MAX {
            return Ok(false);
        }
        self.check_ready()?;
        let (slices, total) = recurrent_slices(self.plan(), slot);
        if total == 0 {
            return Ok(true);
        }
        let (idx, s_idx) = (slot as usize, snap as usize);
        let (mut buf, mut at) = (vec![0u8; total], 0);
        for (s, off, len) in slices {
            self.held().download(s, off, &mut buf[at..at + len])?;
            at += len;
        }
        if s_idx < STATE_SNAPS {
            let snaps = &mut self.base_mut().state_snaps;
            snaps.resize_with(snaps.len().max(idx + 1), Default::default);
            snaps[idx][s_idx] = buf;
        } else {
            self.base_mut().host_snaps.insert((slot, snap), buf);
        }
        Ok(true)
    }
    /// Restores `src_slot`'s `snap` recurrent kept state into `dst_slot`.
    fn restore_state(&mut self, dst_slot: u32, src_slot: u32, snap: u32) -> Result<bool, Error> {
        if snap == u32::MAX {
            return Ok(false);
        }
        self.check_ready()?;
        let (slices, total) = recurrent_slices(self.plan(), dst_slot);
        if total == 0 {
            return Ok(true);
        }
        let buf = self.base().snap(src_slot, snap);
        let Some(buf) = buf.filter(|b| b.len() == total).cloned() else {
            return Ok(false);
        };
        let mut at = 0;
        for (s, off, len) in slices {
            self.held_mut().upload_at(s, off, &buf[at..at + len])?;
            at += len;
        }
        Ok(true)
    }
    /// Whether `src`'s `snap` snapshot matches `dst`'s active state.
    fn has_state_snap(&self, dst: u32, src: u32, snap: u32) -> bool {
        let (buf, total) = (
            self.base().snap(src, snap),
            recurrent_slices(self.plan(), dst).1,
        );
        snap != u32::MAX && (total == 0 || buf.is_some_and(|v| v.len() == total))
    }
    /// Drops `slot`'s host-backed landmark snapshots but `keep`.
    fn clear_state_snaps(&mut self, slot: u32, keep: &[u32]) {
        let snaps = &mut self.base_mut().host_snaps;
        snaps.retain(|&(s, id), _| s != slot || keep.contains(&id));
    }
    /// Copies transient `(buffer, offset, bytes)` spans into a stash.
    fn stash_spans(&mut self, _spans: &[(u32, usize, usize)]) -> Result<Option<u64>, Error> {
        Ok(None)
    }
    /// Restores spans stashed under `token` into active plan buffers.
    fn restore_spans(&mut self, _token: u64, _spans: &[(u32, usize, usize)]) -> Result<(), Error> {
        Err(Error::Sizing)
    }
    /// Invalidates any suspended slice frame held by this runner.
    fn clear_stash(&mut self) {}
    /// Drops cached plans and graphs, trimming host heap.
    fn trim_caches(&mut self) -> Result<(), Error> {
        Ok(())
    }
    fn sync_cache_budget(&mut self) -> Result<Option<usize>, Error> {
        Ok(None)
    }
    /// Trims caches across ranks when unified memory is tight.
    fn check_memory_pressure(&mut self, _p: usize, _s: usize) -> Result<CacheTrim, Error> {
        Ok(CacheTrim::None)
    }
    /// Takes up another plan. Weights and kept rows stay loaded.
    fn replan(&mut self, plan: &Plan) -> Result<(), Error>;
    /// Takes up a shared plan, avoiding deep clones when supported.
    fn replan_shared(&mut self, plan: Arc<Plan>) -> Result<(), Error> {
        self.replan(&plan)
    }
    /// Votes fatal replan failure after local lowering fails.
    fn abort_replan(&mut self) -> Result<(), Error> {
        Ok(())
    }
    /// Enables unconditional rank replan agreement on this runner.
    fn require_replan_vote(&mut self) {}
    /// Adds the uncached kernels of `plan` to `jobs`.
    fn gather(&mut self, _plan: &Plan, _jobs: &mut Vec<Pending>) {}
    /// Builds `jobs` at once, for later plans to take up.
    fn build(&mut self, _jobs: Vec<Pending>) -> Result<(), Error> {
        Ok(())
    }
    /// Stages extra weight arenas from `plan` before loading.
    fn stage_weights(&mut self, _plan: &Plan) -> Result<(), Error> {
        Ok(())
    }
    /// Releases staged extra weights no longer used by the engine.
    fn drop_extra_weights(&mut self, _base: &Plan) -> Result<(), Error> {
        Ok(())
    }
    /// Gives a runtime dimension its value for the next launches.
    fn bind(&mut self, name: DimName, value: u32) {
        self.base_mut().bound.insert(name, value);
    }
    /// Runs these steps in order and waits for them.
    fn submit(&mut self, steps: Range<usize>) -> Result<(), Error>;
    /// Runs stateless plans concurrently when supported.
    fn run_many(&mut self, _: &[(&Plan, &[&Tensor])]) -> Result<Option<Vec<Vec<Tensor>>>, Error> {
        Ok(None)
    }
    /// Queues these steps in order without waiting when supported.
    fn queue(&mut self, steps: Range<usize>) -> Result<(), Error> {
        self.submit(steps)
    }
    /// Whether this runner supports side-lane overlap events.
    fn supports_overlap(&self) -> bool {
        false
    }
    /// Selects the active GPU lane on this thread.
    fn set_lane(&mut self, _lane: u8) {}
    /// Records sync event `slot` on `lane`.
    fn record_lane(&mut self, _lane: u8, _slot: usize) -> Result<(), Error> {
        Ok(())
    }
    /// Makes `lane` wait on sync event `slot`.
    fn wait_lane(&mut self, _lane: u8, _slot: usize) -> Result<(), Error> {
        Ok(())
    }
    /// Rereads kernel files that changed. Returns what changed.
    fn refresh(&mut self) -> Result<Vec<Reload>, Error> {
        Ok(Vec::new())
    }
    /// Writes each planned kernel's text where no file holds it.
    fn dump(&self) -> Result<Vec<PathBuf>, Error> {
        Ok(Vec::new())
    }
    /// Times `step`'s `TS_MARK()` gaps. `None` on Metal and hosts.
    fn marks(&mut self, _step: usize) -> Result<Option<crate::Marks>, Error> {
        Ok(None)
    }
    /// Compiled resource counts and occupancy for `step`, if known.
    fn step_attrs(&self, _step: usize) -> Option<tessera_gpukit::device::KernelAttrs> {
        None
    }
    /// Runs these steps as `submit` does, timed by the device.
    fn clocked(&mut self, steps: Range<usize>) -> Result<Option<f64>, Error> {
        self.submit(steps).map(|_| None)
    }
    /// The slot's device address, where buffers have one.
    fn address(&self, _slot: Slot) -> Option<u64> {
        None
    }
    /// Copies `bytes` from device address `src_addr` into `dst`.
    fn copy_from(
        &mut self,
        _dst: Slot,
        _dst_byte_off: usize,
        _src_addr: u64,
        _bytes: usize,
    ) -> Result<(), Error> {
        Err(Error::Unaddressed(0))
    }
    /// Operates on per-slot device tap staging buffers.
    fn tap_stage(&mut self, _op: TapStageOp<'_>) -> Result<TapStageOut, Error> {
        Ok(TapStageOut::Unsupported)
    }
    /// Runs a batched KV compaction transfer or on-device shift.
    fn kv_bulk(&mut self, _op: crate::KvBulkOp<'_, '_>) -> Result<bool, Error> {
        Ok(false)
    }
    /// How to launch from now on, where the device can.
    fn launching(&mut self, _: Launching) {}
    /// Active recipe knobs and chip arch for runtime execution.
    fn knobs(&mut self, _: &Knobs, _: &str) {}
    /// Runs resident steps through `grid` from now on.
    fn persist(&mut self, _grid: Box<dyn crate::Grid>) -> Result<(), Error> {
        Err(Error::NoGrids)
    }
    /// Starts or stops timing each step.
    fn profiling(&mut self, on: bool) {
        self.base_mut().profile = on.then(Profile::default);
    }
    /// The seconds gathered since the last take.
    fn take_profile(&mut self) -> Option<Profile> {
        self.base_mut().profile.as_mut().map(std::mem::take)
    }
    /// Adds `seconds` to `name`, while profiling.
    fn note(&mut self, name: &str, seconds: f64) {
        if let Some(p) = self.base_mut().profile.as_mut() {
            p.add(name, seconds);
        }
    }
    /// Adds `seconds` to step `i`'s row, while profiling.
    fn note_step(&mut self, i: usize, seconds: f64) {
        let base = self.base_mut();
        if let Some(p) = base.profile.as_mut() {
            p.step(&base.plan.steps[i], seconds);
        }
    }
    /// Monotonic count of cold lower, alloc, compile, and capture events.
    fn cold_events(&self) -> u64 {
        self.base().cold_events
    }
    /// Records one cold lower, alloc, compile, or capture event.
    fn note_cold_event(&mut self) {
        let c = &mut self.base_mut().cold_events;
        *c = c.wrapping_add(1);
    }
    /// Runs one step `times` over. Returns seconds per run.
    fn repeat(&mut self, step: usize, times: usize) -> Result<f64, Error>;
    /// The backend and the hardware it drives.
    fn device(&self) -> String;
    /// Steps running compiled host code, out of steps with trees.
    fn compiled(&self) -> (usize, usize) {
        (0, 0)
    }
    /// The hardware as asked, with its table row.
    fn platform(&self) -> Platform;
    /// How the hardware's tiles round.
    fn precision(&self) -> Precision;
    /// This rank's part of weight `weight`, if it is split.
    fn share<'a>(&self, weight: u32, data: View<'a>) -> Result<View<'a>, Error> {
        let Some(l) = self.plan().weights.iter().find(|l| l.weight == weight) else {
            return Ok(data);
        };
        let Some(s) = l.share.filter(|_| data.len() != l.slot.len) else {
            return Ok(data);
        };
        let view = match s.outer_axis {
            Some([f, c, _]) => data.slice(0, f, c),
            None => data,
        };
        Ok(view.slice(s.axis as usize, s.first, s.count))
    }
    /// Uploads packed bytes for `weight` into `slot`.
    fn upload_weight(&mut self, _weight: u32, slot: Slot, bytes: &[u8]) -> Result<(), Error> {
        self.check_ready()?;
        self.held_mut().upload(slot, bytes)
    }
    /// Uploads packed bytes into held places of `(weight, part)`.
    fn upload_held_weight(
        &mut self,
        weight: u32,
        part: Option<u8>,
        _slot: Slot,
        slot_bytes: usize,
        bytes: &[u8],
    ) -> Result<(), Error> {
        self.held_mut().upload_held(weight, part, slot_bytes, bytes)
    }
    /// Uploads a weight as stored, widened where a slot differs.
    fn load_weight(&mut self, weight: u32, w: &Weight) -> Result<(), Error> {
        self.check_ready()?;
        let has_extra = self.base().has_extra_weight(weight);
        let (form, bytes) = match w {
            Weight::Floats(t) => return self.load(weight, t.view()),
            Weight::Packed(form, bytes) => (form, bytes),
            Weight::Filed(form, file) => {
                if !has_extra && filed(self, weight, *form, file.as_ref())? {
                    return Ok(());
                }
                let reads = self.base().reads;
                let read = w.held(reads).map_err(|e| Error::WeightRead(weight, e))?;
                return self.load_weight(weight, &read.expect("a filed weight"));
            }
        };
        let loaded = loaded_of(&self.plan().weights, weight);
        if loaded.iter().any(|l| l.part.is_some()) {
            parts(self, weight, *form, bytes, &loaded)?;
        } else {
            // A file stored whole loads into other forms decoded.
            let whole = form.split(bytes).is_some();
            // Bytes a reader already cut fill the slot.
            let has_share = loaded.first().is_some_and(|l| l.share.is_some());
            let cut = !has_share
                || loaded
                    .first()
                    .is_some_and(|l| fits_slot(*form, l.slot, bytes));
            let shared = loaded
                .first()
                .filter(|_| !cut)
                .and_then(|l| l.share.map(|s| (l.slot, s)));
            let part = match shared {
                None => None,
                Some((slot, share)) => {
                    if !whole && !fits_whole(*form, slot, share, bytes) {
                        let form = form.name();
                        return Err(Error::WeightSize { weight, form });
                    }
                    match share.slice(*form, bytes, slot.len) {
                        Some(part) => Some(part),
                        // Decoding into the same form would round it twice.
                        None if loaded.iter().any(|l| l.slot.form.name() == form.name()) => {
                            let (form, why) = (form.name(), "a share cuts its blocks");
                            return Err(Error::WeightParts { weight, form, why });
                        }
                        None => {
                            crate::weights::unpacked(self, weight, *form, bytes, share)?;
                            if has_extra {
                                load_extra_packed(self, weight, *form, bytes)?;
                            }
                            return Ok(());
                        }
                    }
                }
            };
            let slice_bytes = part.as_deref().unwrap_or(bytes);
            let cut_axes = part
                .as_ref()
                .and_then(|_| loaded.first().map(|l| l.slot.axes()));
            for l in &loaded {
                let slot = l.slot;
                let same = slot.form.name() == form.name();
                let planar = crate::weights::is_mxfp4p_upload(*form, slot);
                if !same && !planar && !crate::weights::can_pack_slot(slot) {
                    let (form, into) = (form.name(), slot.form.name());
                    return Err(Error::WeightInto { weight, form, into });
                }
                let need_fit = cut_axes != Some(slot.axes());
                if !whole
                    && ((need_fit && !fits_slot(*form, slot, slice_bytes))
                        || (same && slice_bytes.len() > l.bytes()))
                {
                    let form = form.name();
                    return Err(Error::WeightSize { weight, form });
                }
            }
            for l in loaded {
                let slot = l.slot;
                if slot.form.name() == form.name() {
                    self.upload_weight(weight, slot, slice_bytes)?;
                    continue;
                }
                if crate::weights::is_mxfp4p_upload(*form, slot) {
                    crate::weights::upload_mxfp4p(self, weight, slot, slice_bytes)?;
                    continue;
                }
                if crate::held::is_var_weight(slot.form.name()) {
                    let packed = crate::weights::pack_slot_from(*form, slice_bytes, slot);
                    self.upload_weight(weight, slot, &packed)?;
                } else {
                    let floats = form.unpack_all(slice_bytes);
                    self.write(slot, Tensor::f32(vec![slot.len], floats).view())?;
                }
            }
        }
        if has_extra {
            load_extra_packed(self, weight, *form, bytes)?;
        }
        Ok(())
    }
    /// Uploads one weight already in its form's bytes.
    fn load_packed(&mut self, weight: u32, bytes: &[u8]) -> Result<(), Error> {
        self.check_ready()?;
        let loaded = loaded_of(&self.plan().weights, weight);
        for l in &loaded {
            if !fits_slot(l.slot.form, l.slot, bytes) || bytes.len() > l.bytes() {
                return Err(Error::WeightSize {
                    weight,
                    form: l.slot.form.name(),
                });
            }
        }
        for l in loaded {
            self.upload_weight(weight, l.slot, bytes)?;
        }
        Ok(())
    }
    /// Fails when an incomplete replan left this runner inconsistent.
    fn check_ready(&self) -> Result<(), Error> {
        Ok(())
    }
    /// A plain slot copies. Any other packs through its form.
    fn write(&mut self, slot: Slot, src: View) -> Result<(), Error> {
        self.check_ready()?;
        if plain(slot, src.dtype()) {
            return Ok(copy(src, &mut self.held_mut().view_mut(slot))?);
        }
        let (axes, dims) = slot.axes();
        let packed = slot.form.pack_shape(&axes[..dims], &src.to_f32()?);
        if crate::held::is_var_weight(slot.form.name())
            && let Some(l) = self.plan().weights.iter().find(|l| l.slot == slot)
        {
            return self.upload_weight(l.weight, slot, &packed);
        }
        self.held_mut().upload(slot, &packed)
    }
    /// The slot's values on the host, as one row.
    fn read(&self, slot: Slot) -> Result<Tensor, Error> {
        self.check_ready()?;
        if !slot.form.narrow() {
            return Ok(self.held().view(slot).to_tensor()?);
        }
        let bytes = self.held().bytes(slot)?;
        Ok(Tensor::f32(vec![slot.len], slot.form.unpack_all(&bytes)))
    }
    /// Reads multiple output slots, batching device transfers when supported.
    fn read_many(&self, slots: &[Slot]) -> Result<Vec<Tensor>, Error> {
        slots.iter().map(|&s| self.read(s)).collect()
    }
    fn ids(&self, slot: Slot) -> Result<Vec<u32>, Error> {
        self.check_ready()?;
        Ok(self.held().view(slot).to_u32()?)
    }
    fn bind_all(&mut self, sizes: &[(DimName, u32)]) {
        for (name, value) in sizes {
            self.bind(*name, *value);
        }
    }
    /// Uploads one graph weight, or this rank's slice.
    fn load(&mut self, weight: u32, data: View) -> Result<(), Error> {
        self.check_ready()?;
        let split = |l: &Loaded| l.weight == weight && l.part.is_some();
        if self.plan().weights.iter().any(split) {
            return Err(split_floats(weight));
        }
        let cut = self.share(weight, data.clone())?;
        for l in loaded_of(&self.plan().weights, weight) {
            if l.slot.len != cut.len() {
                return Err(Error::WeightLen(weight));
            }
            if plain(l.slot, cut.dtype()) {
                self.write(l.slot, cut.clone())?;
                continue;
            }
            let packed = pack_checked(weight, &l, &cut)?;
            self.upload_weight(weight, l.slot, &packed)?;
        }
        for l in loaded_of(&self.base().extra_weights, weight) {
            if l.part.is_some() {
                return Err(split_floats(weight));
            }
            if l.slot.len != data.len() {
                return Err(Error::WeightLen(weight));
            }
            let packed = pack_checked(weight, &l, &data)?;
            self.upload_held_weight(weight, None, l.slot, l.bytes(), &packed)?;
        }
        Ok(())
    }
    fn feed(&mut self, inputs: &[View]) -> Result<(), Error> {
        self.feed_skip(inputs, &[])
    }
    /// Feeds entry inputs, skipping unchanged ports where `skip[i]` is true.
    fn feed_skip(&mut self, inputs: &[View], skip: &[bool]) -> Result<(), Error> {
        self.check_ready()?;
        let slots = self.plan().inputs.clone();
        let n_ok = inputs.len() == slots.len();
        n_ok.then_some(()).ok_or(Error::InputCount)?;
        for (at, (slot, input)) in slots.into_iter().zip(inputs).enumerate() {
            if skip.get(at).copied().unwrap_or(false) {
                continue;
            }
            let ok = input.len() == slot.len && input.dtype() == slot.form.dtype();
            ok.then_some(()).ok_or(Error::InputShape(at))?;
            self.write(slot, input.clone())?;
        }
        Ok(())
    }
    /// Agrees a preparation result across ranks on the sum transport.
    fn agree_prep(&mut self, res: Result<(), Error>) -> Result<(), Error> {
        res
    }
    /// Agrees `(min, max)` of `v` across ranks on sums.
    fn agree_range(&mut self, v: u64) -> Result<(u64, u64), Error> {
        Ok((v, v))
    }
    /// Whether every rank supplies identical `bytes` on sums.
    fn agree_bytes(&mut self, _bytes: &[u8]) -> Result<bool, Error> {
        Ok(true)
    }
    /// Runs every step as one submission. Outputs come back shaped.
    fn run(&mut self, inputs: &[View]) -> Result<Vec<Tensor>, Error> {
        self.feed(inputs)?;
        self.submit(0..self.plan().steps.len())?;
        let f = |o: &tessera_lower::Output| Ok(self.read(o.slot)?.reshaped(o.shape.clone()));
        self.plan().outputs.iter().map(f).collect()
    }
    /// Runs step by step. Returns each step's seconds.
    fn run_timed(&mut self, inputs: &[View]) -> Result<Vec<f64>, Error> {
        self.feed(inputs)?;
        let n = self.plan().steps.len();
        (0..n).map(|i| self.repeat(i, 1)).collect()
    }
}
