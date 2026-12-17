//! Replays a plan on the host, each tree in lockstep.

use crate::Error;
use crate::held::Holds;
use crate::run::{Base, Run, line};
use std::collections::HashMap;
use std::ops::Range;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;
use tessera_codegen::Precision;
use tessera_codegen::ir::{Body, Param, Ty};
use tessera_engine_settings::Memory;
use tessera_gpukit::{Limits, Platform};
use tessera_host::exec::{self, ArgVal, Grid};
use tessera_host::lockstep::THREADS;
use tessera_jit::{Buf, Ctx, Entry};
use tessera_lower::{Arg, Extent, Launch, Plan, Shape, Source};
use tessera_mem::{Buffer, Host};

pub(crate) struct Runner {
    base: Base,
    /// Each step's tree. Hand-written kernels have none here.
    bodies: Vec<Option<Body>>,
    /// Each step's tree as host code, where it compiled.
    compiled: Vec<Option<Entry>>,
    /// Compiled trees by their kernel's print, across plans.
    known: HashMap<String, Option<Entry>>,
    lanes: usize,
    precision: Precision,
    /// Whether trees compile. If not, each runs in lockstep.
    compiles: bool,
    /// Stashed transient buffer bytes for suspended plan slices.
    stash: Vec<u8>,
    stash_token: Option<u64>,
}

impl Runner {
    pub fn new(
        plan: Plan,
        lanes: usize,
        precision: Precision,
        memory: Memory,
        compiles: bool,
    ) -> Result<Self, Error> {
        let mut runner = Self {
            base: Base::new(memory, &Platform::host(Limits::host(lanes))),
            bodies: Vec::new(),
            compiled: Vec::new(),
            known: HashMap::new(),
            lanes,
            precision,
            compiles,
            stash: Vec::new(),
            stash_token: None,
        };
        runner.replan(&plan)?;
        Ok(runner)
    }

    /// One launch of `step`'s tree over the host.
    fn launch(&mut self, step: usize, launch: &Launch) -> Result<(), Error> {
        let Some(body) = &self.bodies[step] else {
            return Err(Error::Handwritten(self.base.plan.steps[step].kernel.name()));
        };
        // Every distinct slot slice once, however many arguments use it.
        let mut slices: Vec<(u32, usize, usize)> = Vec::new();
        let mut args = Vec::with_capacity(launch.args.len());
        for (arg, param) in launch.args.iter().zip(&body.params) {
            let slot_arg = match arg {
                Arg::Buffer(slot, Extent::Fixed(skip)) => Some((slot, *skip)),
                Arg::KeptHost(slot) => Some((slot, 0)),
                _ => None,
            };
            args.push(match (slot_arg, arg, param) {
                (Some((slot, skip)), _, Param::Buffer { form, .. }) => {
                    let key = (slot.buffer, slot.start(), self.base.held.span(*slot));
                    let at = slices.iter().position(|s| *s == key).unwrap_or_else(|| {
                        slices.push(key);
                        slices.len() - 1
                    });
                    ArgVal::Buf {
                        at,
                        skip,
                        form: *form,
                    }
                }
                (None, Arg::Value(_), Param::Scalar { ty: Ty::F32, .. }) => {
                    ArgVal::F32(arg.f32().unwrap())
                }
                (None, Arg::Value(_), Param::Scalar { ty: Ty::U32, .. }) => {
                    ArgVal::U32(arg.u32().unwrap())
                }
                (_, other, param) => {
                    let (arg, param) = (Box::new(other.clone()), Box::new(param.clone()));
                    return Err(Error::HostArg { arg, param });
                }
            });
        }
        let grid = match launch.shape {
            Shape::Line(count) => {
                let (groups, threads) = line(count);
                Grid { groups, threads }
            }
            Shape::Grid {
                across,
                down,
                threads,
            } => Grid {
                groups: across * down,
                threads,
            },
            Shape::Runtime(_) => unreachable!("bound before running"),
        };
        let mut mapped = self.base.held.mapped_mut(&slices);
        // Run a narrower body at its own lane count.
        let lanes = match body.lanes {
            0 => self.lanes,
            own => own,
        };
        if let Some(entry) = self.compiled[step]
            && grid.threads <= THREADS
        {
            let step = &self.base.plan.steps[step];
            let work = step.kernel.work(step.write.len);
            return compiled(
                entry,
                &args,
                &mut mapped,
                grid,
                work,
                lanes,
                &self.precision,
            );
        }
        exec::run(body, &args, &mut mapped, grid, lanes, self.precision);
        Ok(())
    }

    /// Fails when held, stashed and `delta` bytes pass the budget.
    fn check_growth(&self, delta: u64) -> Result<(), Error> {
        let held = self
            .base
            .held
            .total()
            .saturating_add(self.stash.len() as u64);
        let planned = held.saturating_add(delta);
        match self.base.budget {
            Some(budget) if planned > budget => Err(Error::OverBudget { planned, budget }),
            _ => Ok(()),
        }
    }

    /// Checks spans against plan and held sizes. Returns their bytes.
    fn check_spans(&self, spans: &[(u32, usize, usize)]) -> Result<usize, Error> {
        let total = crate::slice::validate_spans(&self.base.plan.buffers, spans)?;
        let caps: Vec<usize> = self.base.held.bound().map(|b| b.bytes()).collect();
        crate::slice::validate_spans(&caps, spans)?;
        Ok(total)
    }
}

fn host_buf(zone: u32, bytes: usize, _: Holds) -> Result<Buffer, Error> {
    Ok(Buffer::new(zone, Host::new(bytes)))
}

/// Host buffers inside the budget left after `base`'s held bytes.
fn budgeted(base: &Base) -> impl FnMut(u32, usize, Holds) -> Result<Buffer, Error> + use<> {
    let budget = base.budget();
    let mut used = base
        .held
        .total()
        .saturating_add(base.beside)
        .saturating_add(base.stage);
    move |zone, bytes, h| {
        let next = crate::held::check_repack_alloc(used, bytes, budget, true)?;
        let buf = host_buf(zone, bytes, h)?;
        used = next;
        Ok(buf)
    }
}

impl Run for Runner {
    fn base(&self) -> &Base {
        &self.base
    }

    fn base_mut(&mut self) -> &mut Base {
        &mut self.base
    }

    fn replan(&mut self, plan: &Plan) -> Result<(), Error> {
        let split = self.base.held.split_var_weights(plan, false);
        let plan = self.base.held.reuse_weights(split.as_ref(), |_, _| None);
        let plan = plan.as_ref();
        let plan_bytes = self.base.held.plan_bytes(plan, |_, _| None);
        if self
            .base
            .budget
            .is_some_and(|l| plan_bytes + self.stash.len() as u64 > l)
        {
            self.clear_stash();
        }
        let drop_saves = self.base.held.scratch_reclaimable(plan);
        if drop_saves > 0
            && !plan.zoned()
            && (plan.id == 0 || plan.id != self.base.plan.id)
            && self
                .base
                .budget
                .is_some_and(|l| plan_bytes > l && plan_bytes - drop_saves <= l)
        {
            let mut retired = Vec::new();
            self.base.held.drop_scratch(&mut retired);
        }
        let fresh = if self.stash.is_empty() {
            self.base.fresh(plan)?
        } else {
            self.base.fresh_with(plan, self.stash.len() as u64)?
        };
        if !fresh {
            return Ok(());
        }
        self.base.held.bind(plan, host_buf)?;
        if !self.stash.is_empty()
            && self
                .base
                .budget()
                .is_some_and(|l| self.base.held.total() + self.stash.len() as u64 > l)
        {
            self.clear_stash();
        }
        self.bodies = plan
            .steps
            .iter()
            .map(|step| match step.kernel.source() {
                Source::Made(body) => Some(body),
                Source::Fixed { .. } => None,
            })
            .collect();
        // A tree that does not compile runs in lockstep instead.
        let mut compiled = Vec::with_capacity(plan.steps.len());
        for body in &self.bodies {
            let Some(body) = body.as_ref().filter(|_| self.compiles) else {
                compiled.push(None);
                continue;
            };
            // Bodies share an entry name when their text matches.
            let key = body.entry.clone();
            let entry = match self.known.get(&key) {
                Some(entry) => *entry,
                None => {
                    let entry = tessera_jit::compile(body).ok();
                    self.known.insert(key, entry);
                    entry
                }
            };
            compiled.push(entry);
        }
        self.compiled = compiled;
        self.base.adopt(plan);
        Ok(())
    }

    fn upload_weight(
        &mut self,
        weight: u32,
        slot: tessera_lower::Slot,
        bytes: &[u8],
    ) -> Result<(), Error> {
        self.check_ready()?;
        self.base.held.mark_weights_loaded();
        if crate::held::is_var_weight(slot.form.name()) && slot.start() == 0 {
            let need = bytes.len().max(4);
            if self.base.held.upload_var_in_place(weight, slot, bytes)? {
                self.base.set_plan_buf(slot.buffer, need);
                return Ok(());
            }
            let cur = self.base.held.get(slot).bytes();
            let delta = if cur <= 4 {
                need.saturating_sub(cur)
            } else {
                need
            } as u64;
            self.check_growth(delta)?;
            let zone = self.base.plan.zone(slot.buffer);
            let buf = Buffer::new(zone, Host::new(need));
            self.base
                .held
                .replace_var_weight(weight, slot, buf, bytes)?;
            self.base.set_plan_buf(slot.buffer, need);
            return Ok(());
        }
        self.base.held.upload(slot, bytes)
    }

    fn upload_held_weight(
        &mut self,
        weight: u32,
        part: Option<u8>,
        slot: tessera_lower::Slot,
        slot_bytes: usize,
        bytes: &[u8],
    ) -> Result<(), Error> {
        self.base.held.mark_weights_loaded();
        if part.is_none() && crate::held::is_var_weight(slot.form.name()) {
            let need = bytes.len().max(4);
            let delta = self.base.held.var_delta(weight, slot_bytes, need);
            self.check_growth(delta)?;
            self.base
                .held
                .replace_var_places(weight, slot_bytes, bytes, |zone, len| {
                    Ok(Buffer::new(zone, Host::new(len)))
                })?;
            self.base.sync_var_plan(weight, slot_bytes, need);
            return Ok(());
        }
        self.base.held.upload_held(weight, part, slot_bytes, bytes)
    }

    fn stage_weights(&mut self, plan: &Plan) -> Result<(), Error> {
        self.base.validate_stage(plan)?;
        if !self.base.held.weights_loaded() {
            let mut dropped = Vec::new();
            self.base.held.release_subset_weights(plan, &mut dropped);
            drop(dropped);
        }
        let alloc = budgeted(&self.base);
        let staged = self.base.held.stage_weights(plan, alloc);
        let mut base = (*self.base.plan).clone();
        base.id = Plan::fresh();
        if let Err(err) = staged {
            let mut dropped = Vec::new();
            self.base.held.compact(&mut dropped);
            drop(dropped);
            self.replan(&base)
                .map_err(|e| Error::fatal("stage weights", e))?;
            return Err(err);
        }
        self.replan(&base)
            .map_err(|e| Error::fatal("stage weights", e))?;
        self.base.record_extra_weights(plan);
        Ok(())
    }

    fn drop_extra_weights(&mut self, base: &Plan) -> Result<(), Error> {
        if self.base.extra_weights.is_empty() {
            return Ok(());
        }
        let extra = self.base.extra_weights.clone();
        let mut base = base.clone();
        base.id = Plan::fresh();
        let mut dropped = Vec::new();
        let alloc = budgeted(&self.base);
        (self.base.held).drop_extra_weights(&base, &extra, &mut dropped, alloc)?;
        drop(dropped);
        self.replan(&base)
            .map_err(|e| Error::fatal("drop extra weights", e))?;
        self.base.extra_weights.clear();
        Ok(())
    }

    fn submit(&mut self, steps: Range<usize>) -> Result<(), Error> {
        for i in steps {
            let start = Instant::now();
            for launch in self.base.launches(i)? {
                self.launch(i, &launch)?;
            }
            self.note_step(i, start.elapsed().as_secs_f64());
        }
        Ok(())
    }

    fn repeat(&mut self, step: usize, times: usize) -> Result<f64, Error> {
        let start = Instant::now();
        for _ in 0..times {
            self.submit(step..step + 1)?;
        }
        Ok(start.elapsed().as_secs_f64() / times as f64)
    }

    fn device(&self) -> String {
        let tiles = match self.precision {
            Precision::EXACT => "",
            Precision::METAL => ", metal tiles",
            Precision::CUDA => ", cuda tiles",
            _ => ", hip tiles",
        };
        let (compiled, made) = self.compiled();
        format!(
            "cpu {} lanes{tiles}, {compiled} of {made} compiled",
            self.lanes
        )
    }

    fn compiled(&self) -> (usize, usize) {
        let made = self.bodies.iter().flatten().count();
        (self.compiled.iter().flatten().count(), made)
    }

    fn platform(&self) -> Platform {
        Platform::host(Limits::host(self.lanes))
    }

    fn precision(&self) -> Precision {
        self.precision
    }

    fn stash_spans(&mut self, spans: &[(u32, usize, usize)]) -> Result<Option<u64>, Error> {
        let total = self.check_spans(spans)?;
        let plan_bytes: u64 = self.base.plan.buffers.iter().map(|&b| b as u64).sum();
        let used = plan_bytes.max(self.base.held.total());
        if self
            .base
            .budget
            .is_some_and(|l| used.saturating_add(total as u64) > l)
        {
            self.clear_stash();
            return Ok(None);
        }
        let mut next = Vec::with_capacity(total);
        for &(buf, off, len) in spans {
            if len == 0 {
                continue;
            }
            next.extend_from_slice(self.base.held.mapped_mut(&[(buf, off, len)])[0]);
        }
        let tok = crate::slice::next_stash_token();
        self.stash = next;
        self.stash_token = Some(tok);
        Ok(Some(tok))
    }

    fn restore_spans(&mut self, token: u64, spans: &[(u32, usize, usize)]) -> Result<(), Error> {
        let total = self.check_spans(spans)?;
        if self.stash_token != Some(token) || self.stash.len() != total {
            return Err(Error::Sizing);
        }
        let mut cursor = 0usize;
        for &(buf, off, len) in spans {
            if len == 0 {
                continue;
            }
            let end = cursor + len;
            self.base.held.mapped_mut(&[(buf, off, len)])[0]
                .copy_from_slice(&self.stash[cursor..end]);
            cursor = end;
        }
        self.clear_stash();
        Ok(())
    }

    fn clear_stash(&mut self) {
        self.stash_token = None;
        self.stash = Vec::new();
    }
}

/// Multiply-adds a launch is worth spreading over cores.
const SPREAD: f64 = 65536.0;

/// Inline stack slots before spilling launch arrays to heap.
const INLINE: usize = 32;

/// Workers with room for a body's lane arrays.
fn pool() -> &'static rayon::ThreadPool {
    static POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();
    POOL.get_or_init(|| {
        rayon::ThreadPoolBuilder::new()
            .stack_size(32 << 20)
            .build()
            .expect("a thread pool")
    })
}

/// Worker count and atomic claim grain for a launch.
fn dispatch_plan(groups: usize, work: f64, cores: usize) -> (usize, usize) {
    let workers = if work >= SPREAD && groups > 1 {
        cores.min(groups).max(1)
    } else {
        1
    };
    let grain = if workers <= 1 {
        groups
    } else {
        (groups / (workers * 4)).max(1)
    };
    (workers, grain)
}

/// A context the worker threads share. Groups write disjoint rows.
struct Shared(Ctx);

// SAFETY: every field points at memory that outlives the launch.
unsafe impl Sync for Shared {}

/// Runs `entry` over `0..groups` with dynamic atomic work-stealing.
fn run_groups(entry: Entry, shared: &Shared, groups: usize, work: f64) {
    if groups == 0 {
        return;
    }
    let pool = pool();
    if pool.current_thread_index().is_some() {
        // SAFETY: the entry was compiled for this body's parameters.
        unsafe { entry(&shared.0, 0, groups) };
        return;
    }
    let cores = pool.current_num_threads();
    let (workers, grain) = dispatch_plan(groups, work, cores);
    if workers <= 1 {
        // SAFETY: the entry was compiled for this body's parameters.
        unsafe { entry(&shared.0, 0, groups) };
        return;
    }
    let next = AtomicUsize::new(0);
    let steal = || loop {
        let lo = next.fetch_add(grain, Ordering::Relaxed);
        if lo >= groups {
            break;
        }
        let hi = (lo + grain).min(groups);
        // SAFETY: the entry was compiled for this body's parameters.
        unsafe { entry(&shared.0, lo, hi) };
    };
    if workers == cores {
        pool.broadcast(|_| steal());
    } else {
        pool.scope(|scope| {
            for _ in 0..workers {
                scope.spawn(|_| steal());
            }
        });
    }
}

/// Converts a host argument into its JIT ABI form.
fn jit_arg(arg: ArgVal) -> tessera_jit::Arg {
    match arg {
        ArgVal::Buf { at, skip, .. } => tessera_jit::Arg {
            buf: at,
            skip,
            bits: 0,
        },
        ArgVal::U32(v) => tessera_jit::Arg {
            bits: v,
            ..tessera_jit::Arg::default()
        },
        ArgVal::F32(v) => tessera_jit::Arg {
            bits: v.to_bits(),
            ..tessera_jit::Arg::default()
        },
    }
}

/// One launch of `entry` over `grid`, spread over the pool.
fn compiled(
    entry: Entry,
    args: &[ArgVal],
    mapped: &mut [&mut [u8]],
    grid: Grid,
    work: f64,
    lanes: usize,
    precision: &Precision,
) -> Result<(), Error> {
    let mut stack_bufs = [const {
        Buf {
            ptr: std::ptr::null_mut(),
            len: 0,
        }
    }; INLINE];
    let mut heap_bufs = Vec::new();
    let bufs_ptr = if mapped.len() <= INLINE {
        for (dst, b) in stack_bufs.iter_mut().zip(mapped.iter_mut()) {
            *dst = Buf {
                ptr: b.as_mut_ptr(),
                len: b.len(),
            };
        }
        stack_bufs.as_ptr()
    } else {
        heap_bufs.extend(mapped.iter_mut().map(|b| Buf {
            ptr: b.as_mut_ptr(),
            len: b.len(),
        }));
        heap_bufs.as_ptr()
    };
    let mut stack_args = [tessera_jit::Arg::default(); INLINE];
    let mut heap_args = Vec::new();
    let args_ptr = if args.len() <= INLINE {
        for (dst, &a) in stack_args.iter_mut().zip(args.iter()) {
            *dst = jit_arg(a);
        }
        stack_args.as_ptr()
    } else {
        heap_args.extend(args.iter().copied().map(jit_arg));
        heap_args.as_ptr()
    };
    let shared = Shared(Ctx {
        bufs: bufs_ptr,
        args: args_ptr,
        threads: grid.threads,
        lanes,
        precision,
    });
    run_groups(entry, &shared, grid.groups, work);
    match tessera_jit::failure() {
        Some(why) => Err(Error::Jit(why)),
        None => Ok(()),
    }
}
