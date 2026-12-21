//! One process's rank of a plan, over a transport.
mod run_impl;
use crate::{DirectStage, Error, Run, SplitSum};
use std::cell::{Cell, Ref, RefCell, RefMut};
use std::ops::Range;
use std::rc::Rc;
use std::sync::Arc;
use std::time::Instant;
use tessera_engine_comm::{Transport, gathered, gathered_rows, summed, summed_slice};
use tessera_engine_settings::Settings;
use tessera_lower::kernels::{AllGather, AllReduce, GatherRows, ReduceScatter};
use tessera_lower::{Launching, Plan, Step};
use tessera_mem::DType;
/// Parameters for a fused all-reduce, residual add, and RMS norm.
#[derive(Clone, Copy, Debug)]
pub struct AddNorm {
    pub from: u64,
    pub resid: u64,
    pub weight: u64,
    pub out: u64,
    pub save: Option<u64>,
    pub rows: usize,
    pub width: usize,
    pub eps: f32,
    pub wire: DType,
    pub w_bf16: bool,
    pub io_bf16: bool,
    pub resid_bf16: bool,
    pub out_bf16: bool,
    pub save_bf16: bool,
    pub ar_round_bf16: bool,
    pub plus_one: bool,
}
/// Parameters for a fused all-reduce and hyper-connection post-mix.
#[derive(Clone, Copy, Debug)]
pub struct HcPostSum {
    pub from: u64,
    pub hyper: u64,
    pub inj: u64,
    pub out: u64,
    pub rows: usize,
    pub hc: usize,
    pub hidden: usize,
    /// Bits 0..3 mark `hyper`, `y`, `inj`, `out` as BF16.
    pub flags: u8,
    pub wire: DType,
    pub io_bf16: bool,
}
/// Parameters for a reduce-scatter or contiguous row gather.
#[derive(Clone, Copy, Debug)]
pub struct SliceOp {
    pub from: u64,
    pub to: u64,
    pub start: usize,
    pub len: usize,
    pub total: usize,
    pub wire: DType,
    pub bf16: bool,
}
/// Parameters for an uneven row-major all-gather.
#[derive(Clone, Copy, Debug)]
pub struct GatherOp<'a> {
    pub from: u64,
    pub to: u64,
    pub part: usize,
    pub total: usize,
    pub widths: &'a [usize],
    pub rows: usize,
    pub bf16: bool,
}
/// A sum or gather across ranks between two device addresses.
pub trait Sum {
    /// Queues `len` floats as `wire` parts. Zero starts the grid.
    fn sum(&mut self, from: u64, to: u64, len: usize, wire: DType) -> Result<(), Error>;
    /// Queues `len` BF16 values as `wire` parts.
    fn sum_bf16(&mut self, _from: u64, _to: u64, _len: usize, _wire: DType) -> Result<bool, Error> {
        Ok(false)
    }
    /// Queues a fused all-reduce, residual add, and RMS norm.
    fn sum_add_norm(&mut self, _args: AddNorm) -> Result<bool, Error> {
        Ok(false)
    }
    /// Queues a fused reduce-scatter, residual add, and RMS norm.
    fn reduce_scatter_add_norm(&mut self, _args: AddNorm) -> Result<bool, Error> {
        Ok(false)
    }
    /// Whether fused reduce-scatter add-norm handles `(rows, width, wire)`.
    fn supports_rs_add_norm(&self, _rows: usize, _width: usize, _wire: DType) -> bool {
        false
    }
    /// Reserves device scratch for aliased reduce-scatter norm output.
    fn prep_rs_scratch(&mut self, _bytes: usize) -> Result<(), Error> {
        Ok(())
    }
    /// Device pointer to reserved reduce-scatter scratch, if at least `bytes`.
    fn rs_scratch(&self, _bytes: usize) -> Option<u64> {
        None
    }
    /// Drops retired reduce-scatter scratch once all graphs are cleared.
    fn reclaim_scratch(&mut self) -> Result<(), Error> {
        Ok(())
    }
    /// Queues a fused all-reduce and hyper-connection post-mix.
    fn sum_hc_post(&mut self, _args: HcPostSum) -> Result<bool, Error> {
        Ok(false)
    }
    /// Whether split-phase send and wait handles this sum.
    fn supports_split_sum(&self, _len: usize, _wire: DType, _bf16: bool) -> bool {
        false
    }
    /// Queues one split send before one same-lane wait.
    fn sum_send(&mut self, _op: SplitSum) -> Result<bool, Error> {
        Ok(false)
    }
    /// Finishes the outstanding same-lane `sum_send` and advances sequence state.
    fn sum_wait(&mut self, _op: SplitSum) -> Result<bool, Error> {
        Ok(false)
    }
    /// Finishes the outstanding same-lane `sum_send` fused with norm.
    fn sum_wait_add_norm(&mut self, _args: AddNorm) -> Result<bool, Error> {
        Ok(false)
    }
    /// Direct-stage RDMA send slots when supported for `(bytes, wire, bf16)`.
    fn direct_stage(&self, _bytes: usize, _wire: DType, _bf16: bool) -> Option<DirectStage> {
        None
    }
    /// The wire dtype for sums the model leaves unpinned.
    fn wire(&self) -> DType {
        DType::F32
    }
    /// Whether `sum` takes parts as `wire`.
    fn carries(&self, wire: DType) -> bool {
        matches!(wire, DType::F32 | DType::Bf16)
    }
    /// Queues a gather of `part` floats over `rows` rows.
    fn gather(
        &mut self,
        _from: u64,
        _to: u64,
        _part: usize,
        _total: usize,
        _rows: usize,
    ) -> Result<bool, Error> {
        Ok(false)
    }
    /// Queues a gather of `part` BF16 values over `rows` rows.
    fn gather_bf16(
        &mut self,
        _from: u64,
        _to: u64,
        _part: usize,
        _total: usize,
        _rows: usize,
    ) -> Result<bool, Error> {
        Ok(false)
    }
    /// Queues an uneven gather described by `op`.
    fn gather_parts(&mut self, _op: GatherOp<'_>) -> Result<bool, Error> {
        Ok(false)
    }
    /// Queues a reduce-scatter writing `op.len` values at `op.start`.
    fn reduce_scatter(&mut self, _op: SliceOp) -> Result<bool, Error> {
        Ok(false)
    }
    /// Queues a contiguous row gather landing at `op.start`.
    fn gather_rows(&mut self, _op: SliceOp) -> Result<bool, Error> {
        Ok(false)
    }
    /// Whether launches capture into a device graph.
    fn capturable(&self) -> bool {
        false
    }
    /// Whether its traffic shares the host bus with host copies.
    fn shares_bus(&self) -> bool {
        false
    }
    /// Stops a running grid before context-syncing device calls.
    fn pause(&mut self) -> Result<(), Error> {
        Ok(())
    }
    /// Fails if a queued sum failed. May wait.
    fn check(&mut self) -> Result<(), Error> {
        Ok(())
    }
    /// Gives later sums a barrier round, and times them.
    fn timing(&mut self, _on: bool) {}
    /// Enables or disables PDL for collective launches.
    fn set_pdl(&mut self, _on: bool) {}
    /// Seconds waiting and moving since the last call, if timed.
    fn spent(&mut self) -> Result<Option<[f64; 2]>, Error> {
        Ok(None)
    }
}
/// Aborts a capture cleanly on error or host-fallback gather.
pub enum Capture {
    Err(Error),
    Split(usize),
}
impl Capture {
    pub fn into_error(self) -> Error {
        match self {
            Self::Err(e) => e,
            Self::Split(_) => unreachable!("plain launch never splits"),
        }
    }
}
impl From<tessera_gpukit::Error> for Capture {
    fn from(e: tessera_gpukit::Error) -> Self {
        Self::Err(e.into())
    }
}
impl From<Error> for Capture {
    fn from(e: Error) -> Self {
        Self::Err(e)
    }
}
/// A device runner that captures crossing steps in one graph.
pub trait RankRun: Run {
    fn can_graph(&self, steps: Range<usize>) -> bool;
    /// Whether the device runner holds a weight pager.
    fn has_pager(&self) -> bool {
        false
    }
    fn write_with(
        &mut self,
        slot: tessera_lower::Slot,
        src: tessera_mem::View,
        _sum: Option<&mut (dyn Sum + 'static)>,
    ) -> Result<(), Error> {
        self.write(slot, src)
    }
    fn read_with(
        &self,
        slot: tessera_lower::Slot,
        _sum: Option<&mut (dyn Sum + 'static)>,
    ) -> Result<tessera_mem::Tensor, Error> {
        self.read(slot)
    }
    fn read_many_with(
        &self,
        slots: &[tessera_lower::Slot],
        _sum: Option<&mut (dyn Sum + 'static)>,
    ) -> Result<Vec<tessera_mem::Tensor>, Error> {
        self.read_many(slots)
    }
    fn kv_bulk_with(
        &mut self,
        op: crate::KvBulkOp<'_, '_>,
        _sum: Option<&mut (dyn Sum + 'static)>,
    ) -> Result<bool, Error> {
        self.kv_bulk(op)
    }
    fn upload_weight_with(
        &mut self,
        weight: u32,
        slot: tessera_lower::Slot,
        bytes: &[u8],
        sum: Option<&mut (dyn Sum + 'static)>,
    ) -> Result<(), Error> {
        if (crate::held::is_var_weight(slot.form.name()) || self.has_pager())
            && let Some(g) = sum
        {
            g.pause()?;
        }
        Run::upload_weight(self, weight, slot, bytes)
    }
    fn upload_held_weight_with(
        &mut self,
        weight: u32,
        part: Option<u8>,
        slot: tessera_lower::Slot,
        slot_bytes: usize,
        bytes: &[u8],
        sum: Option<&mut (dyn Sum + 'static)>,
    ) -> Result<(), Error> {
        if ((part.is_none() && crate::held::is_var_weight(slot.form.name()))
            || self.has_pager())
            && let Some(g) = sum
        {
            g.pause()?;
        }
        Run::upload_held_weight(self, weight, part, slot, slot_bytes, bytes)
    }
    fn copy_from_with(
        &mut self,
        dst: tessera_lower::Slot,
        dst_byte_off: usize,
        src_addr: u64,
        bytes: usize,
        _sum: Option<&mut (dyn Sum + 'static)>,
    ) -> Result<(), Error> {
        Run::copy_from(self, dst, dst_byte_off, src_addr, bytes)
    }
    fn refresh_with(&mut self, sum: Option<&mut (dyn Sum + 'static)>) -> Result<(), Error>;
    fn replan_with(
        &mut self,
        plan: &Plan,
        sum: Option<&mut (dyn Sum + 'static)>,
    ) -> Result<(), Error>;
    fn replan_shared_with(
        &mut self,
        plan: Arc<Plan>,
        sum: Option<&mut (dyn Sum + 'static)>,
    ) -> Result<(), Error> {
        self.replan_with(&plan, sum)
    }
    fn run_with(
        &mut self,
        steps: Range<usize>,
        wait: bool,
        cross: bool,
        sum: &mut (dyn Sum + 'static),
    ) -> Result<Option<usize>, Error>;
    fn run_span_with(
        &mut self,
        steps: Range<usize>,
        (wait, _maintain): (bool, bool),
        cross: bool,
        sum: Option<&mut (dyn Sum + 'static)>,
    ) -> Result<Option<usize>, Error> {
        match sum {
            Some(grid) => self.run_with(steps, wait, cross, grid),
            None if wait => self.submit(steps).map(|()| None),
            None => self.queue(steps).map(|()| None),
        }
    }
    fn finish_device(&self) -> Result<(), Error>;
    fn cache_pressure(&self, _plans: usize, _steps: usize) -> crate::CacheTrim {
        crate::CacheTrim::None
    }
    fn trim_caches_with(
        &mut self,
        sum: Option<&mut (dyn Sum + 'static)>,
        trim: crate::CacheTrim,
    ) -> Result<(), Error> {
        let _ = (sum, trim);
        self.trim_caches()
    }
    fn unified_excess(&self) -> Option<u64> {
        None
    }
    fn apply_unified_excess(&mut self, _excess: u64) -> Option<usize> {
        None
    }
    fn retain(&mut self);
}
/// Unpinned sums' wire: `setting`, else `grid`'s, else F32 for host.
pub fn sum_wire(setting: Option<DType>, grid: Option<&dyn Sum>) -> DType {
    setting.unwrap_or_else(|| grid.map_or(DType::F32, |g| g.wire()))
}
/// The wire dtype of all-reduce `step`.
pub fn wire(step: &Step) -> DType {
    step.kernel
        .wire()
        .expect("an all-reduce step has a wire dtype")
}
/// Fails if `grid` cannot carry a wire of `plan`.
fn carried(plan: &Plan, grid: Option<&dyn Sum>) -> Result<(), Error> {
    let Some(grid) = grid else {
        return Ok(());
    };
    for step in &plan.steps {
        if let Some(wire) = step.kernel.wire()
            && !grid.carries(wire)
        {
            return Err(Error::Wire(wire));
        }
    }
    Ok(())
}
/// Queues one crossing step on `grid`. False means host fallback.
pub fn grid_cross(step: &Step, from: u64, to: u64, grid: &mut dyn Sum) -> Result<bool, Error> {
    let (src, dst) = (step.reads[0], step.write);
    match step.kernel.name() {
        AllReduce::NAME => match (src.form.name(), dst.form.name()) {
            ("f32", "f32") => grid.sum(from, to, dst.len, wire(step)).map(|()| true),
            ("bf16", "bf16") => grid.sum_bf16(from, to, dst.len, wire(step)),
            _ => Ok(false),
        },
        AllGather::NAME => {
            let sizes = step.kernel.sizes();
            let rows = sizes[0];
            let bf16 = match (src.form.name(), dst.form.name()) {
                ("f32", "f32") | ("i32", "i32") | ("u32", "u32") => false,
                ("bf16", "bf16") | ("f16", "f16") => true,
                _ => return Ok(false),
            };
            if sizes.len() > 1 {
                let widths = &sizes[1..];
                let cols = widths.iter().try_fold(0usize, |a, &v| a.checked_add(v));
                if rows == 0
                    || !src.len.is_multiple_of(rows)
                    || cols.and_then(|c| c.checked_mul(rows)) != Some(dst.len)
                {
                    return Ok(false);
                }
                let op = GatherOp {
                    from,
                    to,
                    part: src.len,
                    total: dst.len,
                    widths,
                    rows,
                    bf16,
                };
                return grid.gather_parts(op);
            }
            if bf16 {
                grid.gather_bf16(from, to, src.len, dst.len, rows)
            } else {
                grid.gather(from, to, src.len, dst.len, rows)
            }
        }
        ReduceScatter::NAME | GatherRows::NAME => {
            let is_rs = step.kernel.name() == ReduceScatter::NAME;
            let bf16 = match (src.form.name(), dst.form.name()) {
                ("f32", "f32") => false,
                ("u32", "u32") if !is_rs => false,
                ("bf16", "bf16") => true,
                _ => return Ok(false),
            };
            let sizes = step.kernel.sizes();
            let op = SliceOp {
                from,
                to,
                start: sizes[0],
                len: if is_rs { dst.len } else { src.len },
                total: if is_rs { sizes[1] } else { dst.len },
                wire: wire(step),
                bf16,
            };
            if is_rs {
                grid.reduce_scatter(op)
            } else {
                grid.gather_rows(op)
            }
        }
        _ => Ok(false),
    }
}
enum Inner {
    Plain(Box<dyn Run>),
    Device(Box<dyn RankRun>),
}
pub(super) fn grid_mut(
    grid: &mut Option<RefCell<Box<dyn Sum>>>,
) -> Option<&mut (dyn Sum + 'static)> {
    grid.as_mut().map(|g| g.get_mut().as_mut())
}

impl Inner {
    fn run(&self) -> &dyn Run {
        match self {
            Self::Plain(r) => r.as_ref(),
            Self::Device(r) => r.as_ref(),
        }
    }
    fn run_mut(&mut self) -> &mut dyn Run {
        match self {
            Self::Plain(r) => r.as_mut(),
            Self::Device(r) => r.as_mut(),
        }
    }
}
fn check_rank<T: Transport>(plan: &Plan, transport: &T) -> Result<(), Error> {
    let fits = plan.ranks.max(1) == transport.ranks() && plan.rank == transport.rank();
    if !fits {
        return Err(Error::RankMismatch {
            plan: plan.rank,
            plans: plan.ranks,
            rank: transport.rank(),
            ranks: transport.ranks(),
        });
    }
    Ok(())
}
/// One rank: its runner and its way to the others.
pub struct Rank<T: Transport> {
    runner: Inner,
    transport: T,
    /// A persistent grid that runs the sums, if given.
    grid: Option<RefCell<Box<dyn Sum>>>,
    /// Host-fallback gather steps cached for one `plan.id`.
    host_gathers: (u64, Vec<usize>),
    /// Whether an async `queue` launched grid sums not yet checked.
    queued_sums: bool,
    /// Whether any device tap stage allocation succeeded across ranks.
    ever_staged: bool,
    /// Whether every replan must vote across ranks.
    vote_replan: bool,
    /// Whether crossing sums may request programmatic dependent launch.
    pdl: bool,
    /// Cached cluster check for whether any rank is integrated.
    any_integrated: Option<bool>,
}
impl<T: Transport> Drop for Rank<T> {
    fn drop(&mut self) {
        // Stop any live persistent grid before dropping device buffers.
        if let Some(grid) = self.grid.as_mut().map(RefCell::get_mut) {
            let quiesced = grid.pause().is_ok()
                && match &self.runner {
                    Inner::Device(dev) => dev.finish_device().is_ok(),
                    Inner::Plain(_) => true,
                };
            if !quiesced {
                if let Inner::Device(dev) = &mut self.runner {
                    dev.retain();
                }
                std::mem::forget(self.grid.take());
            }
        }
    }
}
impl<T: Transport> Rank<T> {
    /// A runner for the transport's rank of `plan`.
    pub fn open(plan: Plan, settings: &Settings, transport: T) -> Result<Self, Error> {
        check_rank(&plan, &transport)?;
        crate::configure(settings);
        let mut plan = plan;
        let mut runner = None;
        for opener in crate::open::sorted() {
            crate::open::admit(opener, settings)?;
            if let Some(ranked) = opener.ranked {
                match ranked(plan, settings) {
                    Ok(run) => {
                        runner = Some(Inner::Device(run?));
                        break;
                    }
                    Err(back) => plan = *back,
                }
                continue;
            }
            match (opener.plain)(plan, settings) {
                Ok(run) => {
                    let mut run = run?;
                    if opener.reads {
                        run.base_mut().reads = settings.reads;
                    }
                    runner = Some(Inner::Plain(run));
                    break;
                }
                Err(back) => plan = *back,
            }
        }
        let runner = runner.expect("the host opener takes every plan");
        Ok(Self::new(runner, transport))
    }
    /// A ranked runner that sums on the device of `runner`.
    pub fn with_runner(runner: Box<dyn RankRun>, transport: T) -> Result<Self, Error> {
        check_rank(runner.plan(), &transport)?;
        Ok(Self::new(Inner::Device(runner), transport))
    }
    fn new(runner: Inner, transport: T) -> Self {
        Self {
            runner,
            transport,
            grid: None,
            host_gathers: (0, Vec::new()),
            queued_sums: false,
            ever_staged: false,
            vote_replan: false,
            pdl: Launching::default().pdl,
            any_integrated: None,
        }
    }
    fn grid_ref(&self) -> Option<RefMut<'_, dyn Sum + 'static>> {
        self.grid
            .as_ref()
            .map(|g| RefMut::map(g.borrow_mut(), |g| &mut **g))
    }
    fn grid_read(&self) -> Option<Ref<'_, dyn Sum + 'static>> {
        self.grid.as_ref().map(|g| Ref::map(g.borrow(), |g| &**g))
    }
    /// Runs the sums through `grid` from now on.
    pub fn with_grid(mut self, mut grid: Option<Box<dyn Sum>>) -> Result<Self, Error> {
        carried(self.runner.run().plan(), grid.as_deref())?;
        if let Some(g) = &mut grid {
            g.set_pdl(self.pdl);
        }
        self.grid = grid.map(RefCell::new);
        Ok(self)
    }
    /// Whether sums run on the device.
    pub fn on_device(&self) -> bool {
        self.grid.is_some()
    }
    /// One crossing step through the persistent grid.
    fn grid_step(&mut self, i: usize, step: &Step) -> Result<bool, Error> {
        let at = |slot| self.runner.run().address(slot).ok_or(Error::Unaddressed(i));
        let (from, to) = (at(step.reads[0])?, at(step.write)?);
        let grid = grid_mut(&mut self.grid).expect("a grid");
        grid_cross(step, from, to, grid)
    }
    /// Whether `span` reaches the end of the plan's forward steps.
    fn crosses_forward(&self, span: &Range<usize>) -> bool {
        let end = self.runner.run().plan().forward().end;
        !span.is_empty() && span.start < end && span.end >= end
    }
    /// Whether `span` launches on a device runner crossing forward end.
    fn device_crosses(&self, span: &Range<usize>) -> bool {
        matches!(self.runner, Inner::Device(_)) && self.crosses_forward(span)
    }
    /// Runs `steps` with crossing steps inside device graphs.
    fn submit_graphed(
        &mut self,
        steps: Range<usize>,
        wait: bool,
    ) -> Result<Option<(bool, bool)>, Error> {
        let Inner::Device(dev) = &mut self.runner else {
            return Ok(None);
        };
        dev.refresh_with(grid_mut(&mut self.grid))?;
        if !dev.can_graph(steps.clone()) {
            return Ok(None);
        }
        let plan_id = dev.plan().id;
        if self.host_gathers.0 != plan_id {
            self.host_gathers = (plan_id, Vec::new());
        }
        let mut from = steps.start;
        let mut used_grid = false;
        let (mut device_crossed, mut device_maintained) = (false, false);
        while from < steps.end {
            let next_host = self
                .host_gathers
                .1
                .iter()
                .copied()
                .find(|&at| at >= from && at < steps.end);
            let end = next_host.unwrap_or(steps.end);
            if from < end {
                let span = from..end;
                let has_cross = span
                    .clone()
                    .any(|i| self.runner.run().plan().steps[i].kernel.crosses());
                let crossed_now = self.crosses_forward(&span);
                let Inner::Device(dev) = &mut self.runner else {
                    unreachable!()
                };
                let grid = grid_mut(&mut self.grid).expect("a grid");
                let sync = wait || next_host.is_some();
                let maintain = wait && sync;
                let split = match dev.run_span_with(span, (sync, maintain), has_cross, Some(grid)) {
                    Ok(s) => s,
                    Err(e) => {
                        if used_grid || has_cross || std::mem::take(&mut self.queued_sums) {
                            let _ = grid.check();
                        }
                        return Err(e);
                    }
                };
                if let Some(at) = split {
                    self.host_gathers.1.push(at);
                    self.host_gathers.1.sort_unstable();
                    self.host_gathers.1.dedup();
                    continue;
                }
                device_crossed |= crossed_now;
                device_maintained |= crossed_now && maintain;
                used_grid |= has_cross;
            }
            if let Some(at) = next_host {
                let step = self.runner.run().plan().steps[at].clone();
                if let Err(e) = self.host_cross(&step) {
                    if used_grid || std::mem::take(&mut self.queued_sums) {
                        let _ = grid_mut(&mut self.grid).expect("a grid").check();
                    }
                    return Err(e);
                }
                from = at + 1;
            } else {
                from = end;
            }
        }
        if !wait {
            self.queued_sums |= used_grid;
        } else if used_grid || std::mem::take(&mut self.queued_sums) {
            grid_mut(&mut self.grid).expect("a grid").check()?;
        }
        Ok(Some((device_crossed, device_maintained)))
    }
    /// Runs a plain span, pausing the grid on cold capture.
    fn run_span(&mut self, span: Range<usize>, wait: bool, maintain: bool) -> Result<(), Error> {
        if let Inner::Device(dev) = &mut self.runner {
            return dev
                .run_span_with(span, (wait, maintain), false, grid_mut(&mut self.grid))
                .map(|_| ());
        }
        match wait {
            true => self.runner.run_mut().submit(span),
            false => self.runner.run_mut().queue(span),
        }
    }
    /// Notes the seconds since `from` as `name`. Returns now.
    pub(super) fn lap(&mut self, name: &str, from: Instant) -> Instant {
        let now = Instant::now();
        self.note(name, (now - from).as_secs_f64());
        now
    }
    /// Runs `steps`, omitting the trailing sync when `wait` is false.
    fn run_steps(&mut self, steps: Range<usize>, wait: bool) -> Result<(), Error> {
        let timed = self.base().profile.is_some();
        if let Some(grid) = grid_mut(&mut self.grid) {
            grid.timing(timed);
        }
        if grid_mut(&mut self.grid)
            .as_deref()
            .is_some_and(|g| g.capturable())
            && let Some((device_crossed, device_maintained)) =
                self.submit_graphed(steps.clone(), wait)?
        {
            if self.crosses_forward(&steps)
                && !device_maintained
                && (wait || !device_crossed)
                && let Inner::Device(dev) = &mut self.runner
            {
                dev.settle_forward(wait, !device_crossed, grid_mut(&mut self.grid))?;
            }
            if timed
                && wait
                && let Some(grid) = grid_mut(&mut self.grid)
                && let Some([waited, moved]) = grid.spent()?
            {
                self.note("all_reduce: wait", waited);
                self.note("all_reduce: transfer", moved);
            }
            return Ok(());
        }
        let mut from = steps.start;
        let mut sum_secs = 0.0f64;
        let (mut device_crossed, mut device_maintained) = (false, false);
        for i in steps.clone() {
            let step = &self.runner.run().plan().steps[i];
            if !step.kernel.crosses() {
                continue;
            }
            let step = step.clone();
            let host_only = self.grid.is_none() || !matches!(self.runner, Inner::Device(_));
            let span = from..i;
            let sync = !(self.grid.is_some() && !timed);
            let span_maintain = wait && sync;
            let crossed_now = self.device_crosses(&span);
            self.run_span(span, sync, span_maintain)?;
            device_crossed |= crossed_now;
            device_maintained |= crossed_now && span_maintain;
            from = i + 1;
            let ran = if !host_only {
                let start = timed.then(Instant::now);
                let ok = self.grid_step(i, &step)?;
                if ok
                    && let Some(t0) = start
                    && grid_mut(&mut self.grid)
                        .as_deref()
                        .is_some_and(|g| g.capturable())
                    && let Inner::Device(dev) = &self.runner
                {
                    dev.finish_device()?;
                    sum_secs += t0.elapsed().as_secs_f64();
                }
                ok
            } else {
                false
            };
            if !ran {
                self.host_cross(&step)?;
            }
        }
        let crossed = from > steps.start;
        let tail = from..steps.end;
        let tail_crossed = self.device_crosses(&tail);
        if !wait && !timed && (self.grid.is_some() || !crossed) {
            self.queued_sums |= crossed;
            self.run_span(tail, false, false)?;
            device_crossed |= tail_crossed;
            if self.crosses_forward(&steps)
                && !device_maintained
                && !device_crossed
                && let Inner::Device(dev) = &mut self.runner
            {
                dev.settle_forward(false, true, grid_mut(&mut self.grid))?;
            }
            return Ok(());
        }
        self.run_span(tail, true, wait)?;
        device_crossed |= tail_crossed;
        device_maintained |= tail_crossed && wait;
        if self.crosses_forward(&steps)
            && !device_maintained
            && (wait || !device_crossed)
            && let Inner::Device(dev) = &mut self.runner
        {
            dev.settle_forward(wait, !device_crossed, grid_mut(&mut self.grid))?;
        }
        let need_check = crossed || std::mem::take(&mut self.queued_sums);
        let Some(grid) = grid_mut(&mut self.grid).filter(|_| need_check) else {
            return Ok(());
        };
        grid.check()?;
        if let Some([wait, moved]) = grid.spent()? {
            self.note("all_reduce: wait", wait);
            self.note("all_reduce: transfer", moved);
            self.note("all_reduce", wait + moved);
        } else if timed && sum_secs > 0.0 {
            self.note("all_reduce", sum_secs);
        }
        Ok(())
    }
    pub(super) fn agree_replan(&mut self, res: Result<(), Error>) -> Result<(), Error> {
        if !(self.ever_staged || self.vote_replan) {
            return res;
        }
        self.agree_outcome(res)
    }
    pub(super) fn agree_outcome(&mut self, res: Result<(), Error>) -> Result<(), Error> {
        if self.transport.ranks() <= 1 {
            return res;
        }
        let tag = match &res {
            Ok(()) => 0u8,
            Err(e) if e.is_oom() => 1,
            Err(_) => 2,
        };
        let mut msg = run_impl::vote_frame(tag);
        let mut votes = self.transport.exchange(&msg)?;
        let mut drained = false;
        for _ in 0..4 {
            if votes.iter().all(|v| run_impl::is_vote(v)) {
                break;
            }
            drained = true;
            msg = run_impl::vote_frame(2);
            votes = self.transport.exchange(&msg)?;
        }
        if !votes.iter().all(|v| run_impl::is_vote(v)) {
            return Err(Error::RankOrder);
        }
        let last = msg.len() - 1;
        if !drained && votes.iter().all(|v| v[last] == 0) {
            return res;
        }
        if drained || votes.iter().any(|v| v[last] == 2) {
            return match res {
                Err(e) if !e.is_oom() => Err(e),
                _ => Err(Error::RankOrder),
            };
        }
        match res {
            Err(e @ Error::OverBudget { .. }) => Err(e),
            _ => Err(Error::OverBudget {
                planned: 0,
                budget: 0,
            }),
        }
    }
    pub(super) fn agree_range(&mut self, v: u64) -> Result<(u64, u64), Error> {
        if self.transport.ranks() <= 1 {
            return Ok((v, v));
        }
        let votes = self.transport.exchange(&v.to_le_bytes())?;
        let (mut lo, mut hi) = (u64::MAX, 0u64);
        for raw in votes {
            let arr: [u8; 8] = raw.try_into().map_err(|_| Error::RankOrder)?;
            let x = u64::from_le_bytes(arr);
            (lo, hi) = (lo.min(x), hi.max(x));
        }
        Ok((lo, hi))
    }
    pub(super) fn agree_bytes(&mut self, bytes: &[u8]) -> Result<bool, Error> {
        if self.transport.ranks() <= 1 {
            return Ok(true);
        }
        let mut buf = Vec::with_capacity(bytes.len() + 1);
        buf.push(1);
        buf.extend_from_slice(bytes);
        let vs = self.exchange_data(&buf)?;
        Ok(vs.iter().all(|v| v.as_slice() == buf.as_slice()))
    }
    fn pause_if(&mut self, when: bool) -> Result<(), Error> {
        if when && let Some(g) = grid_mut(&mut self.grid) {
            g.pause()?;
        }
        Ok(())
    }
}
macro_rules! fwd_sum {
    ($($in:tt).+; pdl $f:ident($($a:ident: $t:ty),*) -> $r:ty) => {
        fn $f(&mut self, $($a: $t),*) -> $r { let mut g = self.$($in).+.borrow_mut(); g.set_pdl(self.pdl); g.$f($($a),*) }
    };
    ($($in:tt).+; mut $f:ident($($a:ident: $t:ty),*) -> $r:ty) => {
        fn $f(&mut self, $($a: $t),*) -> $r { self.$($in).+.borrow_mut().$f($($a),*) }
    };
    ($($in:tt).+; ref $f:ident($($a:ident: $t:ty),*) -> $r:ty) => {
        fn $f(&self, $($a: $t),*) -> $r { self.$($in).+.borrow().$f($($a),*) }
    };
}
/// One transport shared by target and drafter in alternation.
pub struct SharedTransport(pub Rc<RefCell<Box<dyn Transport>>>);
impl Transport for SharedTransport {
    fwd_sum!(0; ref rank() -> u32);
    fwd_sum!(0; ref ranks() -> u32);
    fwd_sum!(0; mut exchange(mine: &[u8]) -> Result<Vec<Vec<u8>>, tessera_engine_comm::Error>);
}
/// One persistent sum grid shared by target and drafter.
pub struct SharedSum {
    inner: Rc<RefCell<Box<dyn Sum>>>,
    pdl: bool,
    dirty: Cell<bool>,
    dirty_count: Rc<Cell<usize>>,
}
impl SharedSum {
    /// Shares `grid` across `N` callers, tracking scratch reclamation.
    pub fn share<const N: usize>(grid: Box<dyn Sum>) -> [Box<dyn Sum>; N] {
        let inner = Rc::new(RefCell::new(grid));
        let dirty_count = Rc::new(Cell::new(0));
        std::array::from_fn(|_| {
            Box::new(Self {
                inner: inner.clone(),
                pdl: false,
                dirty: Cell::new(false),
                dirty_count: dirty_count.clone(),
            }) as Box<dyn Sum>
        })
    }
    /// Stops counting this share's scratch as in use.
    fn clean(&self) {
        if self.dirty.replace(false) {
            self.dirty_count
                .set(self.dirty_count.get().saturating_sub(1));
        }
    }
}
impl Drop for SharedSum {
    fn drop(&mut self) {
        self.clean();
    }
}
impl Sum for SharedSum {
    fn set_pdl(&mut self, on: bool) {
        self.pdl = on;
        self.inner.borrow_mut().set_pdl(on);
    }
    fn rs_scratch(&self, bytes: usize) -> Option<u64> {
        let ptr = self.inner.borrow().rs_scratch(bytes);
        if ptr.is_some() && !self.dirty.replace(true) {
            self.dirty_count.set(self.dirty_count.get() + 1);
        }
        ptr
    }
    fn reclaim_scratch(&mut self) -> Result<(), Error> {
        self.clean();
        if self.dirty_count.get() == 0 {
            self.inner.borrow_mut().reclaim_scratch()?;
        }
        Ok(())
    }
    fwd_sum!(inner; pdl sum(from: u64, to: u64, len: usize, wire: DType) -> Result<(), Error>);
    fwd_sum!(inner; pdl sum_bf16(from: u64, to: u64, len: usize, wire: DType) -> Result<bool, Error>);
    fwd_sum!(inner; pdl sum_add_norm(args: AddNorm) -> Result<bool, Error>);
    fwd_sum!(inner; pdl reduce_scatter_add_norm(args: AddNorm) -> Result<bool, Error>);
    fwd_sum!(inner; ref supports_rs_add_norm(rows: usize, width: usize, wire: DType) -> bool);
    fwd_sum!(inner; mut prep_rs_scratch(bytes: usize) -> Result<(), Error>);
    fwd_sum!(inner; ref supports_split_sum(len: usize, wire: DType, bf16: bool) -> bool);
    fwd_sum!(inner; pdl sum_send(op: SplitSum) -> Result<bool, Error>);
    fwd_sum!(inner; pdl sum_wait(op: SplitSum) -> Result<bool, Error>);
    fwd_sum!(inner; pdl sum_wait_add_norm(args: AddNorm) -> Result<bool, Error>);
    fwd_sum!(inner; ref direct_stage(b: usize, w: DType, bf16: bool) -> Option<DirectStage>);
    fwd_sum!(inner; ref wire() -> DType);
    fwd_sum!(inner; ref carries(wire: DType) -> bool);
    fwd_sum!(inner; ref shares_bus() -> bool);
    fwd_sum!(inner; pdl gather(f: u64, t: u64, p: usize, n: usize, r: usize) -> Result<bool, Error>);
    fwd_sum!(inner; pdl gather_bf16(f: u64, t: u64, p: usize, n: usize, r: usize) -> Result<bool, Error>);
    fwd_sum!(inner; pdl gather_parts(op: GatherOp<'_>) -> Result<bool, Error>);
    fwd_sum!(inner; pdl reduce_scatter(op: SliceOp) -> Result<bool, Error>);
    fwd_sum!(inner; pdl gather_rows(op: SliceOp) -> Result<bool, Error>);
    fwd_sum!(inner; ref capturable() -> bool);
    fwd_sum!(inner; mut pause() -> Result<(), Error>);
    fwd_sum!(inner; mut check() -> Result<(), Error>);
    fwd_sum!(inner; mut timing(on: bool) -> ());
    fwd_sum!(inner; mut spent() -> Result<Option<[f64; 2]>, Error>);
}
