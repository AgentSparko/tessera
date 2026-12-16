//! Multi-plan graph retention and scratch buffer stability on device runners.

mod common;

use common::{CountTransport, TinyDevice, TinyKernel, graphed, lock_ctx, settings, step_of};
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::{Arc, Mutex, MutexGuard};
use tessera_engine_settings::{Backend, Pick, Settings};
use tessera_gpukit::device::{Device, KernelAttrs};
use tessera_gpukit::launch::{KernelArgs, Launch};
use tessera_graph::DimName::{Context, Hidden, Rows, Segments};
use tessera_graph::{Act, DType as GraphDType, Dim, TensorType};
use tessera_lower::kernels::{AllGather, AllReduce, Map};
use tessera_lower::{
    Cache, Device as LowerDevice, Draft, KeptInfo, KernelRef, Knobs, Plan, Slot, Step, T, Tree,
    Wants,
};
use tessera_mem::{DType, Tensor};
use tessera_run::testing::host;
use tessera_run::{Error as RunError, Rank, Run, Sum, sizer};
use tessera_run_device::testing::device;
use tessera_trace::{EntryKind, Model, Port, Role};

fn counts(ctx: &TinyDevice) -> (usize, usize, usize, usize, usize) {
    ctx.stats_snapshot()
}

fn replayed(ctx: &TinyDevice) -> Vec<u64> {
    ctx.state().last_replayed.clone()
}

fn read_u64(ctx: &TinyDevice, ptr: u64) -> u64 {
    let mut buf = [0u8; 8];
    ctx.download(ptr, &mut buf).unwrap();
    u64::from_le_bytes(buf)
}

fn copy_step(buffer: u32, len: usize) -> Step {
    let slot = Slot::floats(buffer, len);
    step_of(KernelRef::new(Map::plain(Vec::new())), "map", slot, slot, 0)
}

fn scratch_plan(sizes: &[usize]) -> Plan {
    let steps: Vec<Step> = sizes
        .iter()
        .enumerate()
        .map(|(i, &bytes)| copy_step(i as u32, (bytes / 4).max(1)))
        .collect();
    Plan {
        id: Plan::fresh(),
        buffers: sizes.to_vec(),
        zones: vec![0; sizes.len()],
        steps,
        ..Plan::default()
    }
}

fn open_mock(
    plan: Plan,
) -> (
    MutexGuard<'static, ()>,
    Box<dyn tessera_run::Run>,
    &'static TinyDevice,
) {
    let (guard, ctx) = lock_ctx();
    ctx.state().fixed_stats = Some((40, 2048, 4));
    let mut runner = device::<TinyDevice>(plan, &settings(None)).unwrap();
    runner.launching(graphed(true));
    (guard, runner, ctx)
}

#[test]
fn growth_clears_graphs() {
    let small = scratch_plan(&[256]);
    let large = scratch_plan(&[65_536]);
    let (_guard, mut runner, ctx) = open_mock(small.clone());
    let old_ptr = runner.address(small.steps[0].write).unwrap();
    runner.submit(0..1).unwrap();
    assert_eq!(replayed(ctx), [old_ptr, old_ptr]);

    // Growing scratch frees the old buffer and clears graphs.
    runner.replan(&large).unwrap();
    let new_ptr = runner.address(large.steps[0].write).unwrap();
    assert_ne!(new_ptr, old_ptr);
    runner.submit(0..1).unwrap();
    assert_eq!(replayed(ctx), [new_ptr, new_ptr]);
    let (allocs, frees, _, captures, replays) = counts(ctx);
    assert_eq!((allocs, frees, captures, replays), (2, 1, 2, 2));

    // Returning to small reuses the larger buffer, capturing once.
    runner.replan(&small).unwrap();
    assert_eq!(runner.address(small.steps[0].write).unwrap(), new_ptr);
    runner.submit(0..1).unwrap();
    assert_eq!(replayed(ctx), [new_ptr, new_ptr]);
    assert_eq!(counts(ctx).0, 2);
    assert_eq!(counts(ctx).3, 3);
}

/// Capture out of memory frees cached graphs, then retries once.
#[test]
fn capture_oom_retries() {
    // CUDA text and L0 hex both trigger the retry.
    for msg in ["out of memory", "zeMemAllocDevice returned 0x70000003"] {
        let plan = scratch_plan(&[256, 256]);
        let (_guard, mut runner, ctx) = open_mock(plan.clone());
        // Empty cache frees nothing, so the failure reaches the caller.
        ctx.state().fail_capture = true;
        ctx.state().capture_msg = Some(msg.to_string());
        let err = runner.submit(0..2).unwrap_err().to_string();
        assert!(err.contains(msg), "{err}");
        assert_eq!((counts(ctx).3, counts(ctx).4), (0, 0));

        // Cached graphs make room, so one retry captures and replays.
        runner.submit(0..2).unwrap();
        assert_eq!((counts(ctx).3, counts(ctx).4), (1, 1));
        ctx.state().fail_capture = true;
        runner.submit(0..1).unwrap();
        let events = ctx.state().events.clone();
        // Each failing capture is one-shot: two attempts, then success.
        assert_eq!(events.iter().filter(|e| **e == "capture_err").count(), 2);
        assert!(
            events.iter().any(|e| e.starts_with("drop_graph:")),
            "cached graphs survived: {events:?}"
        );
        assert_eq!((counts(ctx).3, counts(ctx).4), (2, 2));
    }
}

#[derive(Default)]
struct SumLog {
    starts: usize,
    stops: usize,
    checks: usize,
    timed: bool,
}

struct MockSum {
    ctx: &'static TinyDevice,
    hand_kernel: TinyKernel,
    job: u64,
    capturable: bool,
    allow_gather: bool,
    running: bool,
    timed: bool,
    log: Arc<Mutex<SumLog>>,
}

impl MockSum {
    fn new(
        ctx: &'static TinyDevice,
        capturable: bool,
        allow_gather: bool,
    ) -> (Self, Arc<Mutex<SumLog>>, u64) {
        let hand_kernel = ctx.compile("", "hand").unwrap();
        let job = ctx.alloc(64).unwrap();
        ctx.state().hand_job = job;
        let log = Arc::new(Mutex::new(SumLog::default()));
        let sum = Self {
            ctx,
            hand_kernel,
            job,
            capturable,
            allow_gather,
            running: false,
            timed: false,
            log: log.clone(),
        };
        (sum, log, job)
    }

    fn start(&mut self) {
        if !self.running {
            self.running = true;
            self.ctx.state().grid_running = true;
            self.log.lock().unwrap().starts += 1;
        }
    }

    fn stop(&mut self) {
        if std::mem::take(&mut self.running) {
            let _ = self.hand(self.job, self.job, 0, false);
            self.ctx.state().grid_running = false;
            self.log.lock().unwrap().stops += 1;
        }
    }

    fn hand(&self, from: u64, to: u64, len: usize, gather: bool) -> Result<(), RunError> {
        let mut args = KernelArgs::new();
        args.device_ptr(self.job)
            .device_ptr(from)
            .device_ptr(to)
            .u32(len as u32)
            .u32(u32::from(gather));
        self.ctx
            .launch(&self.hand_kernel, (1, 1, 1), (1, 1, 1), 0, &mut args)?;
        Ok(())
    }
}

impl Drop for MockSum {
    fn drop(&mut self) {
        self.stop();
        self.ctx.free(self.job);
    }
}

impl Sum for MockSum {
    fn sum(&mut self, from: u64, to: u64, len: usize, _: DType) -> Result<(), RunError> {
        if len == 0 {
            self.start();
            return Ok(());
        }
        if !self.ctx.capturing() {
            self.start();
        }
        self.hand(from, to, len, false)
    }

    fn gather(
        &mut self,
        from: u64,
        to: u64,
        part: usize,
        _: usize,
        _: usize,
    ) -> Result<bool, RunError> {
        if !self.allow_gather {
            return Ok(false);
        }
        if !self.ctx.capturing() {
            self.start();
        }
        self.hand(from, to, part, true)?;
        Ok(true)
    }

    fn capturable(&self) -> bool {
        self.capturable
    }

    fn pause(&mut self) -> Result<(), RunError> {
        self.stop();
        Ok(())
    }

    fn check(&mut self) -> Result<(), RunError> {
        self.log.lock().unwrap().checks += 1;
        Ok(())
    }

    fn timing(&mut self, on: bool) {
        self.timed = on;
        self.log.lock().unwrap().timed = on;
    }

    fn spent(&mut self) -> Result<Option<[f64; 2]>, RunError> {
        Ok(self.timed.then_some([0.001, 0.002]))
    }
}

/// One [`MockSum`] grid driven by ranks sharing a device.
struct Share(Rc<RefCell<MockSum>>);

impl Sum for Share {
    fn sum(&mut self, f: u64, t: u64, n: usize, w: DType) -> Result<(), RunError> {
        self.0.borrow_mut().sum(f, t, n, w)
    }
    fn gather(&mut self, f: u64, t: u64, p: usize, k: usize, r: usize) -> Result<bool, RunError> {
        self.0.borrow_mut().gather(f, t, p, k, r)
    }
    fn capturable(&self) -> bool {
        self.0.borrow().capturable()
    }
    fn pause(&mut self) -> Result<(), RunError> {
        self.0.borrow_mut().pause()
    }
    fn check(&mut self) -> Result<(), RunError> {
        self.0.borrow_mut().check()
    }
}

fn ranked_plan(scratch_bytes: usize) -> Plan {
    let a = Slot::floats(0, 4);
    let b = Slot::floats(1, 4);
    let c = Slot::floats(2, 8);
    let step = |kernel: KernelRef, rule, reads, write| {
        let lane = u8::from(kernel.crosses());
        Step {
            kernel,
            rule,
            reads,
            write,
            lane,
            ..copy_step(0, 1)
        }
    };
    Plan {
        id: Plan::fresh(),
        rank: 0,
        ranks: 2,
        buffers: vec![scratch_bytes, scratch_bytes, scratch_bytes.max(32)],
        zones: vec![0, 0, 0],
        steps: vec![
            copy_step(0, 4),
            step(
                KernelRef::new(AllReduce {
                    len: 4,
                    wire: DType::F32,
                    bf16: false,
                }),
                "all_reduce",
                vec![a],
                b,
            ),
            copy_step(1, 4),
            step(
                KernelRef::new(AllReduce {
                    len: 4,
                    wire: DType::F32,
                    bf16: false,
                }),
                "all_reduce",
                vec![b],
                a,
            ),
            step(
                KernelRef::new(AllGather {
                    len: 8,
                    rows: 1,
                    bf16: false,
                    widths: Vec::new(),
                }),
                "all_gather",
                vec![a],
                c,
            ),
            copy_step(2, 8),
        ],
        ..Plan::default()
    }
}

type RankFixture = (
    MutexGuard<'static, ()>,
    Rank<CountTransport>,
    &'static TinyDevice,
    Arc<Mutex<usize>>,
    Option<(Arc<Mutex<SumLog>>, u64)>,
);

fn open_rank(plan: Plan, grid: Option<(bool, bool)>) -> RankFixture {
    let (guard, ctx) = lock_ctx();
    ctx.state().fixed_stats = Some((40, 2048, 4));
    let (sum, meta) = match grid {
        Some((capturable, allow_gather)) => {
            let (s, log, job) = MockSum::new(ctx, capturable, allow_gather);
            (Some(Box::new(s) as Box<dyn Sum>), Some((log, job)))
        }
        None => (None, None),
    };
    let exchanges = Arc::new(Mutex::new(0));
    let mut rank = tessera_run_device::testing::rank::<TinyDevice, _>(
        plan,
        &settings(None),
        CountTransport(exchanges.clone()),
    )
    .unwrap()
    .with_grid(sum)
    .unwrap();
    rank.launching(graphed(true));
    (guard, rank, ctx, exchanges, meta)
}

fn sum_counts(log: &Arc<Mutex<SumLog>>) -> (usize, usize, usize) {
    let l = log.lock().unwrap();
    (l.starts, l.stops, l.checks)
}

#[test]
fn sums_capture_once() {
    let plan = ranked_plan(256);
    let (_guard, mut rank, ctx, _, meta) = open_rank(plan.clone(), Some((true, true)));
    let (log, job) = meta.unwrap();

    let input = Tensor::f32(vec![4], vec![1.0, 2.0, 3.0, 4.0]);
    rank.write(plan.steps[0].write, input.view()).unwrap();
    rank.submit(0..plan.steps.len()).unwrap();
    // All 6 steps capture into 1 graph.
    assert_eq!((counts(ctx).3, counts(ctx).4), (1, 1));
    assert_eq!(read_u64(ctx, job), 3);
    assert_eq!(
        rank.read(plan.steps[5].write).unwrap().floats().unwrap(),
        [4.0, 8.0, 12.0, 16.0, 4.0, 8.0, 12.0, 16.0]
    );

    // Replays reuse the graph and keep the grid up.
    for pass in 2..=3 {
        rank.write(plan.steps[0].write, input.view()).unwrap();
        rank.submit(0..plan.steps.len()).unwrap();
        assert_eq!((counts(ctx).3, counts(ctx).4), (1, pass));
        assert_eq!(read_u64(ctx, job), pass as u64 * 3);
    }
    assert_eq!(sum_counts(&log), (1, 0, 3));

    // Scratch growth pauses first, invalidates, then re-captures cleanly.
    let large = ranked_plan(65_536);
    rank.replan(&large).unwrap();
    assert_eq!(sum_counts(&log), (1, 1, 3));
    rank.write(large.steps[0].write, input.view()).unwrap();
    rank.submit(0..large.steps.len()).unwrap();
    assert_eq!((counts(ctx).3, counts(ctx).4), (2, 4));
    assert_eq!(read_u64(ctx, job), 13);
    assert_eq!(sum_counts(&log), (2, 1, 4));

    // Warm replan reuses buffers and graphs without pausing.
    let small = ranked_plan(256);
    rank.replan(&small).unwrap();
    rank.submit(0..small.steps.len()).unwrap();
    assert_eq!(sum_counts(&log), (3, 2, 5));
    for _ in 0..3 {
        rank.replan(&large).unwrap();
        rank.submit(0..large.steps.len()).unwrap();
        rank.replan(&small).unwrap();
        rank.submit(0..small.steps.len()).unwrap();
    }
    // Zero extra pauses or restarts across warm A <-> B switches.
    assert_eq!(sum_counts(&log), (3, 2, 11));
    assert_eq!((counts(ctx).3, counts(ctx).4), (3, 11));

    // Dropping pauses the persistent grid before freeing buffers.
    drop(rank);
    assert_eq!(sum_counts(&log).1, 3);
}

#[test]
fn sums_split_fallbacks() {
    let plan = ranked_plan(256);
    let input = Tensor::f32(vec![4], vec![1.0, 2.0, 3.0, 4.0]);

    // Non-capturable Sum splits and pauses on cold capture.
    {
        let (_guard, mut rank, ctx, _, meta) = open_rank(plan.clone(), Some((false, true)));
        let (log, job) = meta.unwrap();
        rank.submit(0..plan.steps.len()).unwrap();
        assert_eq!((counts(ctx).3, counts(ctx).4), (3, 3));
        assert_eq!(read_u64(ctx, job), 5);
        assert_eq!(sum_counts(&log), (2, 2, 1));
        // Second pass hits all 3 graphs with zero pauses.
        rank.submit(0..plan.steps.len()).unwrap();
        assert_eq!((counts(ctx).3, counts(ctx).4), (3, 6));
        assert_eq!(read_u64(ctx, job), 8);
        assert_eq!(sum_counts(&log), (3, 2, 2));
    }

    // Profiling captures a stamped graph and keeps the grid warm.
    {
        let (_guard, mut rank, ctx, _, meta) = open_rank(plan.clone(), Some((true, true)));
        let (log, _) = meta.unwrap();
        let range = 0..plan.steps.len();
        rank.submit(range.clone()).unwrap();
        assert_eq!((counts(ctx).3, counts(ctx).4), (1, 1));
        assert_eq!(sum_counts(&log), (1, 0, 1));
        rank.profiling(true);
        for _ in 0..3 {
            rank.submit(range.clone()).unwrap();
        }
        assert_eq!((counts(ctx).3, counts(ctx).4), (2, 4));
        assert!(log.lock().unwrap().timed);
        assert_eq!(sum_counts(&log), (2, 1, 4));
        let prof = rank.take_profile().unwrap();
        assert_eq!(prof.spent["gpu: graph"].count, 3);
        assert!(prof.spent["gpu: graph"].seconds > 0.0);
        assert_eq!(prof.spent["all_reduce: wait"].count, 3);
        assert_eq!(prof.spent["all_reduce: transfer"].count, 3);
        let ar = tessera_run::Profile::key(&plan.steps[1]);
        assert!(ar.starts_with("all_reduce ["), "{ar}");
        assert_eq!(prof.spent[&ar].count, 6);
        assert_eq!(prof.spent["gpu: graph"].attrs, None);
        assert_eq!(
            prof.spent[&ar].attrs,
            Some(KernelAttrs {
                regs: 40,
                local_bytes: 0,
                shared_bytes: 2048,
                ctas_per_sm: 4
            })
        );
        rank.profiling(false);
        rank.submit(range).unwrap();
        assert_eq!((counts(ctx).3, counts(ctx).4), (2, 5));
        assert_eq!(sum_counts(&log), (2, 1, 5));
    }

    // Host-fallback AllGather splits while AllReduces capture together.
    {
        let (_guard, mut rank, ctx, exchanges, meta) = open_rank(plan.clone(), Some((true, false)));
        let (log, job) = meta.unwrap();
        rank.write(plan.steps[0].write, input.view()).unwrap();
        rank.submit(0..plan.steps.len()).unwrap();
        assert_eq!((counts(ctx).3, counts(ctx).4), (2, 2));
        assert_eq!(*exchanges.lock().unwrap(), 1);
        assert_eq!(read_u64(ctx, job), 3);
        assert_eq!(
            rank.read(plan.steps[5].write).unwrap().floats().unwrap(),
            [4.0, 8.0, 12.0, 16.0, 4.0, 8.0, 12.0, 16.0]
        );
        // Second pass reuses the cached split with zero pauses.
        rank.submit(0..plan.steps.len()).unwrap();
        assert_eq!((counts(ctx).3, counts(ctx).4), (2, 4));
        assert_eq!(sum_counts(&log), (2, 1, 2));
    }
}

/// OOM on one rank frees only that rank's cached graphs.
#[test]
fn rank_oom_evicts() {
    let (_guard, ctx) = lock_ctx();
    ctx.state().fixed_stats = Some((40, 2048, 4));
    let (mock_sum, log, job) = MockSum::new(ctx, true, true);
    let shared = Rc::new(RefCell::new(mock_sum));
    let make = |p: Plan| {
        let t = CountTransport(Arc::new(Mutex::new(0)));
        let mut r =
            tessera_run_device::testing::rank::<TinyDevice, _>(p, &settings(None), t).unwrap();
        r = r.with_grid(Some(Box::new(Share(shared.clone())))).unwrap();
        r.launching(graphed(true));
        r
    };
    let plan = ranked_plan(256);
    let steps = plan.steps.len();
    let (mut peer, mut tight) = (make(plan.clone()), make(plan.clone()));
    peer.submit(0..steps).unwrap();
    let peer_ptr = peer.address(plan.steps[0].write).unwrap();
    tight.submit(0..steps).unwrap();
    let tight_ptr = tight.address(plan.steps[0].write).unwrap();
    assert_ne!(peer_ptr, tight_ptr, "ranks share one pool");
    assert_eq!(counts(ctx).3, 2, "one graph per rank");

    // Pool runs dry while the second rank records a shape.
    let paused = sum_counts(&log).1;
    let hot = ctx.state().grid_running;
    ctx.state().fail_capture = true;
    ctx.state().capture_msg = Some("zeMemAllocDevice returned 0x70000003".into());
    tight.submit(0..steps - 1).unwrap();

    let events = ctx.state().events.clone();
    assert_eq!(
        events.iter().filter(|e| **e == "capture_err").count(),
        1,
        "expected one OOM attempt: {events:?}"
    );
    let dropped: Vec<String> = events
        .iter()
        .filter(|e| e.starts_with("drop_graph:"))
        .cloned()
        .collect();
    assert_eq!(
        dropped,
        [format!("drop_graph:{tight_ptr:#x}")],
        "peer graphs survived: {events:?}"
    );
    // The eviction had to quiesce the peer's running grid.
    assert!(hot, "peer left the shared grid cold");
    assert!(
        sum_counts(&log).1 > paused,
        "shared grid never paused for the eviction"
    );
    assert!(read_u64(ctx, job) > 0, "sums stopped after recovery");

    // Peer replays warm, the evicted rank recaptures its graph.
    let (captures, replays) = (counts(ctx).3, counts(ctx).4);
    peer.submit(0..steps).unwrap();
    assert_eq!((counts(ctx).3, counts(ctx).4), (captures, replays + 1));
    tight.submit(0..steps).unwrap();
    assert_eq!((counts(ctx).3, counts(ctx).4), (captures + 1, replays + 2));
    drop(peer);
    drop(tight);
}

fn nothing(_: &Tree, _: T) -> Option<Vec<Draft>> {
    None
}

tessera_lower::rule!("nothing", nothing);

#[test]
fn replay_chunks_live_runners() {
    let m = Model::new(vec![Dim::bounded(Rows, 8192), Dim::fixed(Hidden, 16)]);
    let port = Port {
        role: Role::Logits,
        ty: TensorType::new([Rows, Hidden], GraphDType::F32),
    };
    let [x] = m.entry(EntryKind::Forward, [port]);
    let out = x.act(Act::Silu);
    let g = m.finish([(Role::Logits, &out)]);

    let lower_dev = LowerDevice::guess(&host());
    let mut cache = Cache::default();
    let upto = [Context, Segments];
    let (p1, b1) = cache
        .wanting(&g, 0, Wants::ALL, &[(Rows, 1)], &upto, &lower_dev)
        .unwrap();
    let (plan_1, bound_1) = (p1.clone(), b1);
    let (p4k, b4k) = cache
        .wanting(&g, 0, Wants::ALL, &[(Rows, 4096)], &upto, &lower_dev)
        .unwrap();
    let (plan_4k, bound_4k) = (p4k.clone(), b4k);
    // Cached plan lookup preserves fixed plan row count.
    let (p1_hit, _) = cache
        .wanting(&g, 0, Wants::ALL, &[(Rows, 1)], &upto, &lower_dev)
        .unwrap();
    let plan_1_cached = p1_hit.clone();
    assert_eq!(
        (cache.hits, plan_1.batch_rows, plan_4k.batch_rows),
        (1, Some(1), Some(4096))
    );
    assert_eq!(plan_1_cached.batch_rows, Some(1));

    let (_guard, mut runner_a, ctx) = open_mock(plan_1.clone());
    let mut ka = Knobs::default();
    ka.parse("metal_replay:first_chunk=8,rows=1..2048").unwrap();
    ka.parse("metal_replay:first_chunk=128,rows=2049..8192")
        .unwrap();
    ka.parse("metal_replay:next_chunk=1024,chip=apple9")
        .unwrap();
    runner_a.knobs(&ka, "apple9");

    let mut runner_c = device::<TinyDevice>(plan_1.clone(), &settings(None)).unwrap();
    runner_c.launching(graphed(true));
    runner_c.knobs(&Knobs::default(), "cpu");

    // Engine::launch binds upto dims while Rows stays in Plan.
    runner_a.bind_all(&bound_1);
    runner_a.submit(0..plan_1.steps.len()).unwrap();
    assert_eq!(ctx.state().last_chunks, Some((8, 1024)));

    runner_a.replan(&plan_4k).unwrap();
    runner_a.bind_all(&bound_4k);
    runner_a.submit(0..plan_4k.steps.len()).unwrap();
    assert_eq!(ctx.state().last_chunks, Some((128, 1024)));

    // An untuned runner keeps the default chunks.
    runner_c.bind_all(&bound_1);
    runner_c.submit(0..plan_1.steps.len()).unwrap();
    assert_eq!(ctx.state().last_chunks, Some((64, 512)));

    // A runtime-Rows plan ignores stale bound Rows.
    let (p_dyn, bound_dyn) = cache
        .wanting(&g, 0, Wants::ALL, &[(Rows, 16)], &[Rows], &lower_dev)
        .unwrap();
    let plan_dyn = p_dyn.clone();
    assert_eq!(plan_dyn.batch_rows, None);
    runner_a.replan(&plan_dyn).unwrap();
    runner_a.bind_all(&bound_dyn);
    runner_a.submit(0..plan_dyn.steps.len()).unwrap();
    assert_eq!(ctx.state().last_chunks, Some((8, 1024)));
}

/// Two slots of `width`-float recurrent state in buffer 1.
fn stateful_plan(width: u32) -> Plan {
    Plan {
        id: Plan::fresh(),
        buffers: vec![256, 8 * width as usize],
        zones: vec![0, 0],
        kept: vec![(0, Slot::floats(1, 2 * width as usize))],
        kept_info: vec![KeptInfo {
            slots: 2,
            context: 1,
            width,
            page_rows: 0,
            interleaved: false,
            sparse: false,
            replicated: false,
        }],
        ..Plan::default()
    }
}

/// The state stage counts toward the budget, not paged memory.
#[test]
fn stage_budget_and_growth() {
    let (_g, _ctx) = lock_ctx();
    let mut runner = device::<TinyDevice>(stateful_plan(64), &settings(None)).unwrap();
    assert_eq!((runner.base().stage, runner.base().beside), (256, 0));
    runner.base_mut().budget = Some(256 + 1024 + 512 - 1);
    let over = runner.replan(&stateful_plan(128));
    assert!(matches!(over, Err(RunError::OverBudget { .. })), "{over:?}");
    runner.base_mut().budget = Some(256 + 1024 + 512);
    runner.replan(&stateful_plan(128)).unwrap();
    assert_eq!(runner.base().planned(), 256 + 1024 + 512);
}

/// Dry-run sizing counts the state stage on GPUs only.
#[test]
fn sizer_stage_gpu_only() {
    let kept = |settings: &Settings| {
        let guard = sizer::sizing();
        assert!(tessera_run::open(stateful_plan(64), settings).is_ok());
        guard.sized().kept
    };
    let gpu = Settings {
        backend: Pick::Gpu(Backend::Cuda),
        ..host()
    };
    assert_eq!(kept(&gpu), kept(&host()) + 256);
}

#[test]
fn unified_state_snaps() {
    let (_g, ctx) = lock_ctx();
    ctx.state().unified = true;
    let plan = stateful_plan(64);
    let slot = plan.kept[0].1;
    let mut runner = device::<TinyDevice>(plan, &settings(None)).unwrap();
    let base = vec![0x3Au8; 256];
    let alt = vec![0xC5u8; 256];
    let mut out = vec![0u8; 256];
    runner.held_mut().upload_at(slot, 0, &base).unwrap();
    let (a0, f0, dl0, d2d0) = {
        let s = ctx.state();
        (s.allocs, s.frees, s.downloads, s.d2d_copies)
    };
    // Unified host snaps stay on device without downloads.
    assert!(runner.copy_state(0, 0, true).unwrap());
    assert!(runner.copy_state(0, 4, true).unwrap());
    assert!(runner.copy_state(0, 5, true).unwrap());
    assert_eq!(ctx.state().downloads, dl0);
    assert_eq!(ctx.state().allocs, a0 + 3);
    assert!(ctx.state().d2d_copies >= d2d0 + 3);
    // Overwriting unified snap 4 reuses its allocation in place.
    runner.held_mut().upload_at(slot, 0, &alt).unwrap();
    let a1 = ctx.state().allocs;
    assert!(runner.copy_state(0, 4, true).unwrap());
    assert_eq!(ctx.state().allocs, a1);
    assert_eq!(ctx.state().downloads, dl0);
    // Restoring snap 5 recovers base via d2d copy.
    assert!(runner.restore_state(0, 0, 5).unwrap());
    assert_eq!(ctx.state().downloads, dl0);
    runner.held().download(slot, 0, &mut out).unwrap();
    assert_eq!(out, base);
    // Clearing frees unified host landmarks and keeps device snaps.
    runner.clear_state_snaps(0, &[5]);
    assert_eq!(ctx.state().frees, f0 + 1);
    assert!(runner.restore_state(0, 0, 0).unwrap());
    assert!(!runner.restore_state(0, 0, 4).unwrap());
    assert!(runner.restore_state(0, 0, 5).unwrap());
    // Clearing all snaps on slot 0 frees unified snap 5.
    runner.clear_state_snaps(0, &[]);
    assert_eq!(ctx.state().frees, f0 + 2);
    assert!(!runner.restore_state(0, 0, 5).unwrap());
}

#[test]
fn discrete_state_snaps() {
    let (_g, ctx) = lock_ctx();
    let plan = stateful_plan(64);
    let slot = plan.kept[0].1;
    let mut runner = device::<TinyDevice>(plan, &settings(None)).unwrap();
    let v1 = vec![0x2Bu8; 256];
    let v2 = vec![0x94u8; 256];
    let mut out = vec![0u8; 256];
    runner.held_mut().upload_at(slot, 0, &v1).unwrap();
    let f0 = ctx.state().frees;
    assert!(runner.copy_state(0, 0, true).unwrap());
    assert!(runner.copy_state(0, 4, true).unwrap());
    // Overwriting host snap 4 reuses its byte buffer.
    runner.held_mut().upload_at(slot, 0, &v2).unwrap();
    assert!(runner.copy_state(0, 4, true).unwrap());
    assert!(runner.restore_state(0, 0, 0).unwrap());
    runner.held().download(slot, 0, &mut out).unwrap();
    assert_eq!(out, v1);
    assert!(runner.restore_state(0, 0, 4).unwrap());
    runner.held().download(slot, 0, &mut out).unwrap();
    assert_eq!(out, v2);
    // Clearing drops host snap 4 and keeps device snap 0.
    runner.clear_state_snaps(0, &[]);
    assert_eq!(ctx.state().frees, f0);
    assert!(runner.restore_state(0, 0, 0).unwrap());
    assert!(!runner.restore_state(0, 0, 4).unwrap());
}

#[test]
fn ranked_dev_state_snaps() {
    for unified in [true, false] {
        let (_g, ctx) = lock_ctx();
        ctx.state().unified = unified;
        let mut plan = stateful_plan(64);
        plan.ranks = 2;
        let slot = plan.kept[0].1;
        let mut rank = tessera_run_device::testing::rank::<TinyDevice, _>(
            plan,
            &settings(None),
            CountTransport(Arc::new(Mutex::new(0))),
        )
        .unwrap();
        rank.held_mut().upload_at(slot, 0, &[0x5Au8; 256]).unwrap();
        assert!(!rank.has_state_snap(0, 0, 0));
        assert!(!rank.has_state_snap(0, 0, 4));
        assert!(rank.copy_state(0, 0, true).unwrap());
        assert!(rank.copy_state(0, 4, true).unwrap());
        assert!(rank.copy_state(0, 5, true).unwrap());
        assert!(rank.has_state_snap(0, 0, 0));
        assert!(rank.has_state_snap(0, 0, 4));
        assert!(rank.has_state_snap(0, 0, 5));
        assert!(!rank.has_state_snap(0, 0, 6));
        assert!(!rank.has_state_snap(0, 0, u32::MAX));
        rank.clear_state_snaps(0, &[5]);
        assert!(rank.has_state_snap(0, 0, 0));
        assert!(!rank.has_state_snap(0, 0, 4));
        assert!(rank.has_state_snap(0, 0, 5));
        assert!(rank.restore_state(0, 0, 5).unwrap());
        rank.clear_state_snaps(0, &[]);
        assert!(!rank.has_state_snap(0, 0, 5));
    }
}
