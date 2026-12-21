//! A plan's sums through a persistent grid and its proxy.

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};
use tessera_device::proxy::Op;
use tessera_device::resident::{Error, LanePlan, Plan, PoolPlan, Resident, persistent};
use tessera_device::{Options, flatten};
use tessera_engine_comm::Link;
use tessera_gpukit::backend::{Backend as Gpu, OnGpu};
use tessera_gpukit::device::{Device, DeviceBuffer, cached_context};
use tessera_gpukit::launch::{KernelArgs, Launch};
use tessera_lower::Knobs;
use tessera_mem::DType;

pub use tessera_run::Sum;

pub(crate) const KERNEL: &str = include_str!("sum.cu");
const ENTRY: &str = "tessera_sums";
const HAND: &str = "tessera_hand";
/// Floats per round. A longer sum takes several.
pub(crate) const ROOM: u32 = 256 << 10;
const THREADS: u32 = 512;
/// The grid stays up, so it keeps few blocks.
const SHARE: u32 = 64;
/// Bytes of the job the hand kernel passes.
const JOB: usize = 80;
/// Where the job keeps its host-toggled timing flag.
const TIMED: usize = 36;
/// Where the job keeps its summed wait and move ticks.
const TICKS: usize = 56;
/// Constant `1u64` in job for main-stream fences.
const FENCE_ONE: usize = 72;
/// Ranks may still load when the first sum starts.
const TIMEOUT: Duration = Duration::from_secs(120);
/// Pinned host control page: `[ack, abort, done, _, lane_done[0..256]]`.
const HOST_CTL_BYTES: usize = 4096;
/// Whether `sums=grid` supports CUDA/HIP graph capture.
pub(crate) const CAPTURABLE: bool = false;
/// Bounded acceptance deadline for a persistent grid to stop.
pub(crate) const STOP_TIMEOUT: Duration = Duration::from_secs(10);

/// The most bytes in one relayed put.
pub const RELAY: usize = ROOM as usize * 4;

tessera_lower::knob_table! {
    kernel "grid_sum";
    threads = THREADS as usize, knob 32..=1024;
    share = SHARE as usize, knob 1..=256;
    min_blocks, knob 1..=16, unset;
}

/// One two-way pool of every rank, slots of `RELAY` bytes.
pub(crate) fn pool(ranks: u32) -> PoolPlan {
    PoolPlan {
        depth: 4,
        one_way: false,
        group: (0..ranks).collect(),
        send_bytes: RELAY as u32,
        recv_bytes: RELAY as u32,
    }
}

pub(crate) fn plan(ranks: u32) -> Plan {
    plan_with(ranks, THREADS, SHARE)
}

fn plan_with(ranks: u32, threads: u32, share: u32) -> Plan {
    let lane = |op, elem| LanePlan {
        op,
        elem,
        pool: 0,
        block: 0,
    };
    Plan {
        pools: vec![pool(ranks)],
        lanes: vec![
            lane(Op::Sum, tessera_device::layout::BF16),
            lane(Op::Gather, tessera_device::layout::F32),
            lane(Op::Sum, tessera_device::layout::F32),
        ],
        items: Vec::new(),
        forms: Vec::new(),
        kept: Vec::new(),
        pages: Vec::new(),
        arenas: Vec::new(),
        threads,
        shared: 0,
        share,
    }
}

/// The regions a link must hold for `ranks`.
pub fn regions(ranks: u32) -> Vec<usize> {
    plan(ranks).regions().to_vec()
}

/// Pinned host control page `[ack, abort, done, _, lane_done[0..256]]`.
struct PinnedCtl<D: Device> {
    ctx: D,
    host: u64,
    dev: u64,
}

// SAFETY: `PinnedCtl` owns a pinned page and `D: Send + Sync`.
unsafe impl<D: Device> Send for PinnedCtl<D> {}
unsafe impl<D: Device> Sync for PinnedCtl<D> {}

impl<D: Device> PinnedCtl<D> {
    fn word(&self, index: usize) -> &AtomicU64 {
        debug_assert!(index < HOST_CTL_BYTES / 8);
        let ptr = self.host as *const AtomicU64;
        // SAFETY: `index < 512` lies within the 4096-byte 8-byte-aligned pinned page.
        unsafe { &*ptr.add(index) }
    }

    /// Mutable 8-byte view of `lane`'s fence slot for `queue_download`.
    #[allow(clippy::mut_from_ref)]
    unsafe fn lane_done_slot(&self, lane: u8) -> &mut [u8] {
        let off = (4 + lane as usize) * 8;
        unsafe { std::slice::from_raw_parts_mut((self.host as *mut u8).add(off), 8) }
    }
}

impl<D: Device> Drop for PinnedCtl<D> {
    fn drop(&mut self) {
        self.ctx.unpin(self.host);
    }
}

/// Restores thread-local active lane on drop.
struct RestoreLane<'a, D: Device>(&'a D, u8);
impl<D: Device> Drop for RestoreLane<'_, D> {
    fn drop(&mut self) {
        self.0.set_lane(self.1);
    }
}

/// Lock-free host abort handle into the pinned control page.
struct AbortCtl<D: Device>(Arc<PinnedCtl<D>>);

impl<D: Device> AbortHandle for AbortCtl<D> {
    fn trigger(&self) {
        self.0.word(1).store(1, Ordering::Release);
    }
}

/// GPU and pinned resources used by both streams.
struct GridResources<D: Device, L> {
    resident: Resident<D, L>,
    job: DeviceBuffer<D>,
    hand: <D as Device>::Kernel,
    ctl: Arc<PinnedCtl<D>>,
}

// SAFETY: `D`, `Kernel`, `DeviceBuffer`, `Apart`, and `L` are `Send`.
unsafe impl<D: Device, L: Send> Send for GridResources<D, L> {}

/// Tracks lanes that queued hands since last clean stop.
#[derive(Default)]
pub(crate) struct LaneLog {
    used: Vec<u8>,
    last: Option<u8>,
}

impl LaneLog {
    pub(crate) fn record(&mut self, lane: u8) {
        if !self.used.contains(&lane) {
            self.used.push(lane);
        }
        self.last = Some(lane);
    }

    pub(crate) fn take_fault(&mut self) -> Vec<u8> {
        self.last = None;
        std::mem::take(&mut self.used)
    }

    pub(crate) fn take_stop(&mut self, active: u8) -> (u8, Vec<u8>, Vec<u8>) {
        let fault = std::mem::take(&mut self.used);
        let stop_lane = self.last.take().unwrap_or(active);
        let mut stop = fault.clone();
        if !stop.contains(&stop_lane) {
            stop.push(stop_lane);
        }
        (stop_lane, fault, stop)
    }
}

/// A grid that stays up, and its hand kernel.
struct Grid<D, L>
where
    D: Device + Launch<Kernel = <D as Device>::Kernel>,
    L: Link + 'static,
{
    res: Option<GridResources<D, L>>,
    ctx: D,
    move_fwd: <D as Device>::Kernel,
    /// Generation stamped into `tessera_sums` on each start.
    start_gen: u64,
    /// Monotonic counter of main-stream `tessera_hand` launches.
    hand_seq: u64,
    /// Lanes that have queued hands since the last clean stop.
    lanes: LaneLog,
    /// The grid stays running across unprofiled submits until stop/drop.
    running: bool,
    /// True after failed stop. Reuse is forbidden.
    quarantined: bool,
    /// Whether sums record wait and transfer ticks.
    timed: bool,
    /// Wait and move ticks at the last `spent`.
    last: [u64; 2],
}

/// Lock-free abort signal shared with the deadline-owning thread.
pub(crate) trait AbortHandle: Send + 'static {
    fn trigger(&self);
}

/// Result of submitting the stop hand and lane fences.
pub(crate) enum SubmitOutcome {
    Ok,
    LaunchErr(Error),
    FenceErr(Error),
}

/// Parameters for one bounded stop attempt.
pub(crate) struct StopCfg {
    pub(crate) target: u64,
    pub(crate) start_gen: u64,
    pub(crate) stop_lane: u8,
    pub(crate) fault_lanes: Vec<u8>,
    pub(crate) stop_lanes: Vec<u8>,
    pub(crate) deadline: Instant,
}

/// Host-side outcome of a bounded stop sequence.
pub(crate) struct StopResult {
    pub(crate) result: Result<(), Error>,
    pub(crate) quarantined: bool,
}

pub(crate) type Gate = Box<dyn FnOnce() + Send>;
pub(crate) type StopHooks = (Option<Gate>, Option<Gate>, Option<Gate>);

/// Returns an acceptance deadline `d` from now.
#[cfg(test)]
pub(crate) fn deadline_in(d: Duration) -> Instant {
    Instant::now() + d
}

/// Owns all stream resources during off-thread stop and retirement.
pub(crate) trait StopTarget: Send + 'static {
    type Abort: AbortHandle;
    fn abort_handle(&self) -> Self::Abort;
    fn poll_fault(&mut self) -> Result<bool, Error>;
    fn submit_stop(&mut self, t: u64, lane: u8, lanes: &[u8], lim: Duration) -> SubmitOutcome;
    fn fence_lanes(&mut self, lanes: &[u8]) -> bool;
    fn streams_done(&self, target: u64, start_gen: u64, lanes: &[u8]) -> bool;
    fn grid_and_lanes_done(&self, start_gen: u64, lanes: &[u8]) -> bool;
    fn signal_abort(&self);
    fn join(&mut self) -> Result<(), Error>;
    fn take_hooks(&mut self) -> StopHooks {
        (None, None, None)
    }
}

/// Waits off-thread for resident and fenced lanes, then retires.
fn reap_target<T: StopTarget>(
    mut target: T,
    start_gen: u64,
    lanes: &[u8],
    fenced_ok: bool,
    rel_rx: Option<&mpsc::Receiver<()>>,
) {
    target.signal_abort();
    if !fenced_ok {
        std::mem::forget(target);
        return;
    }
    let mut delay = Duration::from_millis(2);
    while !target.grid_and_lanes_done(start_gen, lanes) {
        std::thread::sleep(delay);
        delay = (delay * 2).min(Duration::from_millis(50));
    }
    if let Some(rx) = rel_rx {
        let _ = rx.recv();
    }
    let _ = target.join();
    drop(target);
}

/// Spawns off-thread fencing and retirement for a dropped running grid.
pub(crate) fn spawn_reap<T: StopTarget>(target: T, start_gen: u64, lanes: Vec<u8>) {
    target.signal_abort();
    let (tx, rx) = mpsc::channel::<T>();
    let spawned = std::thread::Builder::new()
        .name("grid-reap".into())
        .spawn(move || {
            let Ok(mut target) = rx.recv() else {
                return;
            };
            let fenced = target.fence_lanes(&lanes);
            reap_target(target, start_gen, &lanes, fenced, None);
        });
    if spawned.is_err() {
        std::mem::forget(target);
        return;
    }
    if let Err(err) = tx.send(target) {
        std::mem::forget(err.0);
    }
}

const PENDING: u8 = 0;
const READY: u8 = 1;
const TIMED_OUT: u8 = 2;
const TAKEN: u8 = 3;

/// Lock-free single-shot handoff between stop worker and caller.
struct Handoff<T> {
    state: AtomicU8,
    slot: UnsafeCell<Option<Result<T, Error>>>,
    caller: std::thread::Thread,
}

// SAFETY: written before `Release`, read once after `Acquire`.
unsafe impl<T: Send> Sync for Handoff<T> {}

impl<T> Handoff<T> {
    fn new() -> Self {
        Self {
            state: AtomicU8::new(PENDING),
            slot: UnsafeCell::new(None),
            caller: std::thread::current(),
        }
    }
    fn is_timed_out(&self) -> bool {
        self.state.load(Ordering::Acquire) == TIMED_OUT
    }
    fn cas(&self, from: u8, to: u8) -> bool {
        self.state
            .compare_exchange(from, to, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
    }
    /// Publishes `res` lock-free, or drops off-thread on timeout.
    fn publish(
        &self,
        res: Result<T, Error>,
        rel_rx: &mpsc::Receiver<()>,
        gates: (Option<Gate>, Option<Gate>),
    ) {
        // SAFETY: sole writer before `READY`, caller reads after `TAKEN`.
        unsafe { *self.slot.get() = Some(res) };
        if let Some(f) = gates.0 {
            f();
        }
        let ok = self.cas(PENDING, READY);
        if ok {
            self.caller.unpark();
        }
        if let Some(f) = gates.1 {
            f();
        }
        let _ = rel_rx.recv();
        if !ok || self.state.load(Ordering::Acquire) != TAKEN {
            // SAFETY: caller exited `wait_until` without taking `slot`.
            let _ = unsafe { (*self.slot.get()).take() };
        }
    }
    fn expire(&self) -> Option<Result<T, Error>> {
        self.state.swap(TIMED_OUT, Ordering::AcqRel);
        None
    }
    /// Accepts a published result only if observed before `deadline`.
    fn wait_until(&self, deadline: Instant, mut hook: Option<Gate>) -> Option<Result<T, Error>> {
        loop {
            let rem = deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                return self.expire();
            }
            if let Some(pause) = hook.take() {
                pause();
            }
            if self.state.load(Ordering::Acquire) == READY {
                if Instant::now() >= deadline {
                    return self.expire();
                }
                if self.cas(READY, TAKEN) {
                    // SAFETY: worker wrote `slot` before `READY` and waits on `rel_rx`.
                    return unsafe { (*self.slot.get()).take() };
                }
            }
            let wait = deadline.saturating_duration_since(Instant::now());
            if wait.is_zero() {
                return self.expire();
            }
            std::thread::park_timeout(wait);
        }
    }
}

fn check_fault<T: StopTarget>(target: &mut T, msg: &str) -> Result<(), Error> {
    target
        .poll_fault()?
        .then_some(())
        .ok_or_else(|| Error::Plan(msg.into()))
}

fn stop_worker<T: StopTarget>(
    mut target: T,
    cfg: StopCfg,
    handoff: Arc<Handoff<T>>,
    rel_rx: mpsc::Receiver<()>,
    pub_gates: (Option<Gate>, Option<Gate>),
) {
    let fail = |target: T, lanes: &[u8], fenced: bool, err: Error| {
        target.signal_abort();
        handoff.publish(Err(err), &rel_rx, (None, None));
        reap_target(target, cfg.start_gen, lanes, fenced, Some(&rel_rx));
    };
    let fail_pre = |mut target: T, err: Error| {
        target.signal_abort();
        handoff.publish(Err(err), &rel_rx, (None, None));
        let ok = target.fence_lanes(&cfg.fault_lanes);
        reap_target(target, cfg.start_gen, &cfg.fault_lanes, ok, Some(&rel_rx));
    };
    if let Err(err) = check_fault(&mut target, "sums=grid device fault before stop") {
        return fail_pre(target, err);
    }
    if handoff.is_timed_out() || Instant::now() >= cfg.deadline {
        let ok = target.fence_lanes(&cfg.fault_lanes);
        return reap_target(target, cfg.start_gen, &cfg.fault_lanes, ok, Some(&rel_rx));
    }
    let rem = cfg.deadline.saturating_duration_since(Instant::now());
    match target.submit_stop(cfg.target, cfg.stop_lane, &cfg.stop_lanes, rem) {
        SubmitOutcome::Ok => {}
        SubmitOutcome::LaunchErr(err) => return fail_pre(target, err),
        SubmitOutcome::FenceErr(err) => return fail(target, &cfg.stop_lanes, false, err),
    }
    let mut spins = 0u32;
    loop {
        if handoff.is_timed_out() || Instant::now() >= cfg.deadline {
            return reap_target(target, cfg.start_gen, &cfg.stop_lanes, true, Some(&rel_rx));
        }
        if let Err(err) = check_fault(&mut target, "sums=grid device fault during stop") {
            return fail(target, &cfg.stop_lanes, true, err);
        }
        if target.streams_done(cfg.target, cfg.start_gen, &cfg.stop_lanes) {
            if let Err(err) = check_fault(&mut target, "sums=grid device fault during stop") {
                return fail(target, &cfg.stop_lanes, true, err);
            }
            match target.join() {
                Ok(()) => return handoff.publish(Ok(target), &rel_rx, pub_gates),
                Err(err) => {
                    handoff.publish(Err(err), &rel_rx, (None, None));
                    drop(target);
                    return;
                }
            }
        }
        spins = spins.saturating_add(1);
        if spins < 64 {
            std::hint::spin_loop();
        } else {
            std::thread::sleep(Duration::from_millis(1));
        }
    }
}

fn stop_fail<T>(result: Error) -> (Option<T>, StopResult) {
    (
        None,
        StopResult {
            result: Err(result),
            quarantined: true,
        },
    )
}

/// Runs stop off-thread and accepts results only before `cfg.deadline`.
pub(crate) fn bounded_stop<T: StopTarget>(mut target: T, cfg: StopCfg) -> (Option<T>, StopResult) {
    let deadline = cfg.deadline;
    let abort = target.abort_handle();
    if Instant::now() >= deadline {
        abort.trigger();
        spawn_reap(target, cfg.start_gen, cfg.fault_lanes);
        return stop_fail(Error::Plan("sums=grid stop timed out".into()));
    }
    let (pre_pub, post_pub, after_sample) = target.take_hooks();
    let pub_gates = (pre_pub, post_pub);
    let handoff = Arc::new(Handoff::new());
    let handoff_w = Arc::clone(&handoff);
    let (in_tx, in_rx) = mpsc::channel::<T>();
    let (rel_tx, rel_rx) = mpsc::channel::<()>();
    let spawned = std::thread::Builder::new()
        .name("grid-stop".into())
        .spawn(move || {
            if let Ok(target) = in_rx.recv() {
                stop_worker(target, cfg, handoff_w, rel_rx, pub_gates);
            }
        });
    let leaked = match spawned {
        Err(_) => Some((target, "sums=grid failed to spawn stop worker")),
        Ok(_) => in_tx
            .send(target)
            .err()
            .map(|e| (e.0, "sums=grid stop worker exited")),
    };
    if let Some((target, msg)) = leaked {
        abort.trigger();
        drop((abort, rel_tx));
        std::mem::forget(target);
        return stop_fail(Error::Plan(msg.into()));
    }
    let out = match handoff.wait_until(deadline, after_sample) {
        Some(Ok(t)) => (
            Some(t),
            StopResult {
                result: Ok(()),
                quarantined: false,
            },
        ),
        Some(Err(err)) => stop_fail(err),
        None => {
            abort.trigger();
            stop_fail(Error::Plan("sums=grid stop timed out".into()))
        }
    };
    drop((abort, rel_tx));
    out
}

/// Queues async D2H fences on every lane with outstanding hands.
fn queue_lane_fences<D: Device, L>(ctx: &D, res: &GridResources<D, L>, lanes: &[u8]) -> bool {
    if lanes.is_empty() || ctx.capturing() {
        return lanes.is_empty();
    }
    let _restore = RestoreLane(ctx, ctx.active_lane());
    let src = res.job.device_ptr() + FENCE_ONE as u64;
    for &lane in lanes {
        res.ctl.word(4 + lane as usize).store(0, Ordering::Release);
        ctx.set_lane(lane);
        // SAFETY: slot `4 + lane` is idle until `queue_download` registers it.
        let dst = unsafe { res.ctl.lane_done_slot(lane) };
        if ctx.queue_download(src, dst).is_err() {
            return false;
        }
    }
    true
}

/// Launches `tessera_hand` on `lane`, restoring caller lane on exit.
#[allow(clippy::too_many_arguments)]
fn launch_hand<D, L>(
    res: &GridResources<D, L>,
    lane: u8,
    from: u64,
    to: u64,
    n: u32,
    (rows, total): (u32, u32),
    wide: bool,
    limit: Duration,
    ack_val: u64,
) -> Result<(), Error>
where
    D: Device + Launch<Kernel = <D as Device>::Kernel>,
    L: Link + 'static,
{
    let _restore = RestoreLane(&res.ctl.ctx, res.ctl.ctx.active_lane());
    res.ctl.ctx.set_lane(lane);
    let timeout = (limit.as_secs_f64() * res.ctl.ctx.ticks()) as u64;
    let mut args = KernelArgs::new();
    args.device_ptr(res.resident.table())
        .device_ptr(res.job.device_ptr())
        .u64(from)
        .u64(to)
        .u32(n)
        .u32(rows)
        .u32(total)
        .u32(wide as u32)
        .u64(timeout)
        .u64(res.ctl.dev)
        .u64(ack_val);
    res.ctl.ctx.programmatic(false);
    let one = (1, 1, 1);
    Ok(res.ctl.ctx.launch(&res.hand, one, one, 0, &mut args)?)
}

impl<D, L> StopTarget for GridResources<D, L>
where
    D: Device + Launch<Kernel = <D as Device>::Kernel>,
    L: Link + 'static,
{
    type Abort = AbortCtl<D>;

    fn abort_handle(&self) -> Self::Abort {
        AbortCtl(Arc::clone(&self.ctl))
    }
    fn poll_fault(&mut self) -> Result<bool, Error> {
        self.resident.poll()
    }
    fn submit_stop(&mut self, t: u64, lane: u8, lanes: &[u8], lim: Duration) -> SubmitOutcome {
        if let Err(err) = launch_hand(self, lane, 0, 0, 0, (0, 0), false, lim, t) {
            return SubmitOutcome::LaunchErr(err);
        }
        match queue_lane_fences(&self.ctl.ctx, self, lanes) {
            true => SubmitOutcome::Ok,
            false => {
                SubmitOutcome::FenceErr(Error::Plan("sums=grid failed to queue lane fences".into()))
            }
        }
    }
    fn fence_lanes(&mut self, lanes: &[u8]) -> bool {
        queue_lane_fences(&self.ctl.ctx, self, lanes)
    }
    fn streams_done(&self, target: u64, start_gen: u64, lanes: &[u8]) -> bool {
        self.ctl.word(0).load(Ordering::Acquire) >= target
            && self.grid_and_lanes_done(start_gen, lanes)
    }
    fn grid_and_lanes_done(&self, start_gen: u64, lanes: &[u8]) -> bool {
        self.ctl.word(2).load(Ordering::Acquire) >= start_gen
            && lanes
                .iter()
                .all(|&l| self.ctl.word(4 + l as usize).load(Ordering::Acquire) != 0)
    }
    fn signal_abort(&self) {
        self.ctl.word(1).store(1, Ordering::Release);
    }
    fn join(&mut self) -> Result<(), Error> {
        self.resident.join()
    }
}

impl<D, L> Grid<D, L>
where
    D: Device + Launch<Kernel = <D as Device>::Kernel>,
    L: Link + 'static,
{
    fn check_live(&self) -> Result<(), Error> {
        (!self.quarantined).then_some(()).ok_or_else(|| {
            Error::Plan("sums=grid quarantined after failed or timed-out stop".into())
        })
    }

    fn res_mut(&mut self) -> Result<&mut GridResources<D, L>, Error> {
        self.check_live()?;
        self.res
            .as_mut()
            .ok_or_else(|| Error::Plan("sums=grid resources unavailable".into()))
    }

    /// Queues a work hand kernel on the caller's active lane.
    fn hand(
        &mut self,
        from: u64,
        to: u64,
        n: u32,
        (rows, total): (u32, u32),
        wide: bool,
        limit: Duration,
    ) -> Result<(), Error> {
        check_capture(self.ctx.capturing())?;
        let lane = self.ctx.active_lane();
        self.lanes.record(lane);
        let seq = self.hand_seq + 1;
        let (eb, room) = if wide { (4u64, ROOM) } else { (2u64, ROOM << 1) };
        let opts = (THREADS, false, rows == 0 && n > room);
        let from = crate::stage_forward_overlap(&self.ctx, &self.move_fwd, opts, (from, to, u64::from(n) * eb))?;
        let res = self.res_mut()?;
        launch_hand(res, lane, from, to, n, (rows, total), wide, limit, seq)?;
        self.hand_seq = seq;
        Ok(())
    }

    /// Starts the grid unless it runs.
    fn start(&mut self) -> Result<(), Error> {
        self.check_live()?;
        if self.running {
            return match self.res_mut()?.resident.poll()? {
                true => Ok(()),
                false => self.stop(),
            };
        }
        self.start_gen += 1;
        let epoch = self.start_gen;
        let res = self.res_mut()?;
        res.ctl.word(1).store(0, Ordering::Release);
        let pair = |v: u64| [v as u32, (v >> 32) as u32];
        let ([jl, jh], [cl, ch], [el, eh]) =
            (pair(res.job.device_ptr()), pair(res.ctl.dev), pair(epoch));
        res.resident.start(&[ROOM, jl, jh, cl, ch, el, eh])?;
        self.running = true;
        Ok(())
    }

    /// Stops a running grid before an entry-anchored acceptance deadline.
    fn stop(&mut self) -> Result<(), Error> {
        let deadline = Instant::now() + STOP_TIMEOUT;
        self.check_live()?;
        if !std::mem::take(&mut self.running) {
            return self.res_mut()?.resident.status();
        }
        let res = self
            .res
            .take()
            .ok_or_else(|| Error::Plan("sums=grid resources unavailable".into()))?;
        let (stop_lane, fault_lanes, stop_lanes) = self.lanes.take_stop(self.ctx.active_lane());
        if self.ctx.capturing() {
            res.ctl.word(1).store(1, Ordering::Release);
            std::mem::forget(res);
            self.quarantined = true;
            return Err(Error::Plan("sums=grid stop called during capture".into()));
        }
        self.hand_seq += 1;
        let cfg = StopCfg {
            target: self.hand_seq,
            start_gen: self.start_gen,
            stop_lane,
            fault_lanes,
            stop_lanes,
            deadline,
        };
        let (back, out) = bounded_stop(res, cfg);
        self.res = back;
        self.quarantined |= out.quarantined;
        out.result
    }
}

impl<D, L> Drop for Grid<D, L>
where
    D: Device + Launch<Kernel = <D as Device>::Kernel>,
    L: Link + 'static,
{
    fn drop(&mut self) {
        if std::mem::take(&mut self.running) && !self.quarantined {
            if let Some(res) = self.res.take() {
                res.ctl.word(1).store(1, Ordering::Release);
                let lanes = self.lanes.take_fault();
                if self.ctx.capturing() {
                    std::mem::forget(res);
                } else {
                    spawn_reap(res, self.start_gen, lanes);
                }
            }
            self.quarantined = true;
        }
    }
}

/// Rejects graph capture on `sums=grid` so replays cannot escape fences.
pub(crate) fn check_capture(capturing: bool) -> Result<(), Error> {
    (!capturing).then_some(()).ok_or_else(|| {
        Error::Plan("sums=grid does not support graph capture; use --sums arx".into())
    })
}

/// Validates gather shape fits the `ROOM`-float relay slot.
pub(crate) fn gather_fits(part: usize, total: usize, rows: usize) -> bool {
    rows > 0
        && part > 0
        && total > 0
        && part <= total
        && part.is_multiple_of(rows)
        && total.is_multiple_of(rows)
        && total / rows <= ROOM as usize
}

/// Rejects unsupported BF16 collectives on `sums=grid`.
pub(crate) fn reject_bf16(op: &str) -> tessera_run::Error {
    tessera_run::Error::Sums(Box::new(Error::Plan(format!(
        "sums=grid does not support BF16 {op}; use --sums arx (or f32 activations)"
    ))))
}

/// Evaluates `sums=grid` support for strictly-BF16 collective ops.
pub(crate) fn check_bf16_slice(op: &str, bf16: bool) -> Result<bool, tessera_run::Error> {
    (!bf16).then_some(false).ok_or_else(|| reject_bf16(op))
}

impl<D, L> Sum for Grid<D, L>
where
    D: Device + Launch<Kernel = <D as Device>::Kernel>,
    L: Link + 'static,
{
    fn sum(
        &mut self,
        from: u64,
        to: u64,
        len: usize,
        wire: DType,
    ) -> Result<(), tessera_run::Error> {
        let wide = match wire {
            DType::F32 => true,
            DType::Bf16 => false,
            other => return Err(tessera_run::Error::Wire(other)),
        };
        let n = u32::try_from(len).map_err(|_| tessera_run::Error::SumTooLong(len))?;
        let queued = check_capture(self.ctx.capturing()).and_then(|_| match n {
            0 => self.start(),
            n => self
                .start()
                .and_then(|_| self.hand(from, to, n, (0, 0), wide, TIMEOUT)),
        });
        queued.map_err(|e| tessera_run::Error::Sums(Box::new(e)))
    }

    fn sum_bf16(&mut self, _: u64, _: u64, _: usize, _: DType) -> Result<bool, tessera_run::Error> {
        Err(reject_bf16("all-reduce"))
    }

    fn wire(&self) -> DType {
        DType::Bf16
    }

    fn gather(
        &mut self,
        from: u64,
        to: u64,
        part: usize,
        total: usize,
        rows: usize,
    ) -> Result<bool, tessera_run::Error> {
        if !gather_fits(part, total, rows) {
            return Ok(false);
        }
        let (Ok(n), Ok(rows), Ok(total)) = (
            u32::try_from(part),
            u32::try_from(rows),
            u32::try_from(total),
        ) else {
            return Ok(false);
        };
        let queued = check_capture(self.ctx.capturing())
            .and_then(|_| self.start())
            .and_then(|_| self.hand(from, to, n, (rows, total), false, TIMEOUT));
        queued.map_err(|e| tessera_run::Error::Sums(Box::new(e)))?;
        Ok(true)
    }

    fn gather_bf16(
        &mut self,
        _from: u64,
        _to: u64,
        _part: usize,
        _total: usize,
        _rows: usize,
    ) -> Result<bool, tessera_run::Error> {
        // Shared with F16 in rank::grid_cross: keep host fallback.
        Ok(false)
    }

    fn gather_parts(&mut self, _op: tessera_run::GatherOp<'_>) -> Result<bool, tessera_run::Error> {
        // Shared with F16 in rank::grid_cross: keep host fallback.
        Ok(false)
    }

    fn reduce_scatter(&mut self, op: tessera_run::SliceOp) -> Result<bool, tessera_run::Error> {
        check_bf16_slice("reduce-scatter", op.bf16)
    }

    fn gather_rows(&mut self, op: tessera_run::SliceOp) -> Result<bool, tessera_run::Error> {
        check_bf16_slice("gather-rows", op.bf16)
    }

    fn capturable(&self) -> bool {
        CAPTURABLE
    }

    fn pause(&mut self) -> Result<(), tessera_run::Error> {
        self.check_live()
            .and_then(|_| if self.running { self.stop() } else { Ok(()) })
            .map_err(|e| tessera_run::Error::Sums(Box::new(e)))
    }

    fn check(&mut self) -> Result<(), tessera_run::Error> {
        self.check_live()
            .and_then(|_| match self.running {
                false => self.res_mut().and_then(|r| r.resident.status()),
                true => match self.res_mut().and_then(|r| r.resident.poll()) {
                    Ok(true) => Ok(()),
                    Ok(false) => self.stop(),
                    Err(e) => {
                        let _ = self.stop();
                        Err(e)
                    }
                },
            })
            .map_err(|e| tessera_run::Error::Sums(Box::new(e)))
    }

    fn timing(&mut self, on: bool) {
        if self.timed != on
            && let Some(res) = &self.res
        {
            self.timed = on;
            let at = res.job.device_ptr() + TIMED as u64;
            let _ = self.ctx.upload(at, &u32::from(on).to_ne_bytes());
        }
    }

    fn spent(&mut self) -> Result<Option<[f64; 2]>, tessera_run::Error> {
        if !self.timed {
            return Ok(None);
        }
        let at = self
            .res_mut()
            .map_err(|e| tessera_run::Error::Sums(Box::new(e)))?
            .job
            .device_ptr()
            + TICKS as u64;
        crate::read_ticks(&self.ctx, at, &mut self.last)
            .map(Some)
            .map_err(|e| tessera_run::Error::Sums(Box::new(e)))
    }
}

/// Sums over `link` in a grid on `ctx`.
pub fn on<D, L>(ctx: &D, link: L, knobs: &Knobs) -> Result<Box<dyn Sum>, Error>
where
    D: Device + Launch<Kernel = <D as Device>::Kernel>,
    L: Link + 'static,
{
    let options = Options::plain(tessera_device::resident::backend::<D>()?);
    let scoped = crate::chip_knobs(knobs, &ctx.platform().arch);
    let tune = Tune::of(&scoped);
    let most = tune.threads() as u32;
    let limit = ctx.platform().limits.group_threads as u32;
    let threads = (limit.min(most) & !31).max(32);
    let share = tune.share() as u32;
    let min_blocks = tune.min_blocks();
    let mut text = flatten("sum.cu", KERNEL, &|_| None, &options)?.text;
    let mut defs = Vec::new();
    if threads != THREADS {
        defs.push(("SUM_THREADS", threads.to_string()));
    }
    if let Some(mb) = min_blocks {
        defs.push(("SUM_MIN_BLOCKS", mb.to_string()));
    }
    if !defs.is_empty() {
        let prefix = tessera_lower::define_prefix(defs.iter().map(|(k, v)| (*k, v.as_str())))
            .expect("valid cuda define");
        text = format!("{prefix}{text}");
    }
    let plan = plan_with(link.ranks(), threads, share);
    let hand = ctx.compile(&text, HAND)?;
    let move_fwd = ctx.compile(&text, "tessera_sums_move_fwd")?;
    let job = DeviceBuffer::alloc(ctx, JOB)?;
    ctx.zero(job.device_ptr(), JOB)?;
    ctx.upload(job.device_ptr() + FENCE_ONE as u64, &1u64.to_ne_bytes())?;
    let (host, dev) = ctx.pin(HOST_CTL_BYTES)?;
    unsafe {
        std::ptr::write_bytes(host as *mut u8, 0, HOST_CTL_BYTES);
    }
    let ctl = Arc::new(PinnedCtl {
        ctx: ctx.clone(),
        host,
        dev,
    });
    let resident = Resident::open(ctx, &text, ENTRY, link, &plan)?;
    Ok(Box::new(Grid {
        res: Some(GridResources {
            resident,
            job,
            hand,
            ctl,
        }),
        ctx: ctx.clone(),
        move_fwd,
        start_gen: 0,
        hand_seq: 0,
        lanes: LaneLog::default(),
        running: false,
        quarantined: false,
        timed: false,
        last: [0; 2],
    }))
}

struct Start<'a, L>(L, &'a Knobs);

impl<L: Link + 'static> OnGpu for Start<'_, L> {
    type Out = Result<Box<dyn Sum>, Error>;

    fn on<D: Device + Launch<Kernel = <D as Device>::Kernel>>(self) -> Self::Out {
        on(cached_context::<D>()?, self.0, self.1)
    }
}

/// Sums over `link` on the GPU `gpu` names.
pub fn open<L: Link + 'static>(
    gpu: Option<Gpu>,
    link: L,
    knobs: &Knobs,
) -> Result<Box<dyn Sum>, Error> {
    persistent(gpu, Start(link, knobs))
}
