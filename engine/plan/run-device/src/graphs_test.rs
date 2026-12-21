//! Multi-plan graph retention and scratch buffer stability on device runners.

use crate::paged_test::{ag_step, ar_step, rd, step};
use crate::testing::device;
use crate::tiny_test::{
    CountTransport, MockSum, SumLog, TinyDevice, graphed, kept_info, lock_ctx, make_plan,
    open_runner, rank_on, settings,
};
use std::sync::{Arc, Mutex, MutexGuard};
use tessera_engine_settings::{Backend, Pick, Settings};
use tessera_gpukit::device::KernelAttrs;
use tessera_graph::DimName::{Context, Hidden, Rows, Segments};
use tessera_graph::{Act, DType as GraphDType, Dim, TensorType};
use tessera_lower::{Cache, Device as LowerDevice, Draft, Knobs, Plan, Slot, Step, T, Tree, Wants};
use tessera_mem::Tensor;
use tessera_run::{Error as RunError, Rank, Run, sizer, testing::host};
use tessera_trace::{EntryKind, Model, Port, Role};

fn replayed(ctx: &TinyDevice) -> Vec<u64> {
    ctx.state().last_replayed.clone()
}
fn scratch_plan(sizes: &[usize]) -> Plan {
    let st = |(i, &b): (usize, &usize)| {
        let s = Slot::floats(i as u32, (b / 4).max(1));
        step(vec![s], s)
    };
    make_plan(sizes.to_vec(), sizes.iter().enumerate().map(st).collect())
}
fn open_mock(plan: Plan) -> (MutexGuard<'static, ()>, Box<dyn Run>, &'static TinyDevice) {
    let (guard, ctx) = lock_ctx();
    ctx.state().fixed_stats = Some((40, 2048, 4));
    (guard, open_runner(plan, true), ctx)
}
#[test]
fn growth_clears_graphs() {
    let (small, large) = (scratch_plan(&[256]), scratch_plan(&[65_536]));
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
    let (a, f, _, c, r) = ctx.counts();
    assert_eq!((a, f, c, r), (2, 1, 2, 2));
    // Returning to small reuses the larger buffer, capturing once.
    runner.replan(&small).unwrap();
    assert_eq!(runner.address(small.steps[0].write).unwrap(), new_ptr);
    runner.submit(0..1).unwrap();
    assert!(replayed(ctx) == [new_ptr, new_ptr] && ctx.counts().0 == 2 && ctx.counts().3 == 3);
}
/// Capture out of memory frees cached graphs, then retries once.
#[test]
fn capture_oom_retries() {
    let plan = scratch_plan(&[256, 256]);
    let (_guard, mut runner, ctx) = open_mock(plan.clone());
    // Empty cache frees nothing, so the failure reaches the caller.
    ctx.state().fail_capture = true;
    let err = runner.submit(0..2).unwrap_err().to_string();
    assert!(err.contains("out of memory"), "{err}");
    assert_eq!((ctx.counts().3, ctx.counts().4), (0, 0));
    // Cached graphs make room, so one retry captures and replays.
    runner.submit(0..2).unwrap();
    assert_eq!((ctx.counts().3, ctx.counts().4), (1, 1));
    ctx.state().fail_capture = true;
    runner.submit(0..1).unwrap();
    let ev = ctx.state().events.clone();
    // Each failing capture is one-shot: two attempts, then success.
    assert_eq!(ev.iter().filter(|e| **e == "capture_err").count(), 2);
    assert!(ev.iter().any(|e| e.starts_with("drop_graph:")), "{ev:?}");
    assert_eq!((ctx.counts().3, ctx.counts().4), (2, 2));
}
fn ranked_plan(scratch_bytes: usize) -> Plan {
    let (a, b, c) = (Slot::floats(0, 4), Slot::floats(1, 4), Slot::floats(2, 8));
    let st = |mut s: Step, r: &'static str| {
        (s.rule, s.lane) = (r, 1);
        s
    };
    let steps = vec![
        step(vec![a], a),
        st(ar_step(a, b), "all_reduce"),
        step(vec![b], b),
        st(ar_step(b, a), "all_reduce"),
        st(ag_step(a, c), "all_gather"),
        step(vec![c], c),
    ];
    let mut p = make_plan(
        vec![scratch_bytes, scratch_bytes, scratch_bytes.max(32)],
        steps,
    );
    p.ranks = 2;
    p
}
type RankFixture = (
    MutexGuard<'static, ()>,
    Rank<CountTransport>,
    &'static TinyDevice,
    Arc<Mutex<usize>>,
    (Arc<Mutex<SumLog>>, u64),
);
fn open_rank(plan: Plan, cap: bool, gath: bool) -> RankFixture {
    let (guard, ctx) = lock_ctx();
    ctx.state().fixed_stats = Some((40, 2048, 4));
    let (s, log, job) = MockSum::new(ctx, cap, gath);
    let (rank, exchanges) = rank_on(plan, None, Some(Box::new(s)));
    (guard, rank, ctx, exchanges, (log, job))
}
fn sum_counts(log: &Arc<Mutex<SumLog>>) -> (usize, usize, usize) {
    let l = log.lock().unwrap();
    (l.starts, l.stops, l.checks)
}
#[test]
fn sums_capture_once() {
    let plan = ranked_plan(256);
    let (_guard, mut rank, ctx, _, (log, job)) = open_rank(plan.clone(), true, true);
    let cr = || (ctx.counts().3, ctx.counts().4);
    let input = Tensor::f32(vec![4], vec![1.0, 2.0, 3.0, 4.0]);
    let want = [4.0, 8.0, 12.0, 16.0, 4.0, 8.0, 12.0, 16.0];
    rank.write(plan.steps[0].write, input.view()).unwrap();
    rank.submit(0..plan.steps.len()).unwrap();
    // All 6 steps capture into 1 graph.
    assert!(cr() == (1, 1) && rd(ctx, job) == 3);
    assert!(rank.read(plan.steps[5].write).unwrap().floats().unwrap() == want);
    // Replays reuse the graph and keep the grid up.
    for pass in 2..=3 {
        rank.write(plan.steps[0].write, input.view()).unwrap();
        rank.submit(0..plan.steps.len()).unwrap();
        assert!(cr() == (1, pass) && rd(ctx, job) == pass as u64 * 3);
    }
    assert_eq!(sum_counts(&log), (1, 0, 3));
    // Scratch growth pauses first, invalidates, then re-captures cleanly.
    let large = ranked_plan(65_536);
    rank.replan(&large).unwrap();
    assert_eq!(sum_counts(&log), (1, 1, 3));
    rank.write(large.steps[0].write, input.view()).unwrap();
    rank.submit(0..large.steps.len()).unwrap();
    assert!(cr() == (2, 4) && rd(ctx, job) == 13 && sum_counts(&log) == (2, 1, 4));
    // Warm replan reuses buffers and graphs without pausing.
    let small = ranked_plan(256);
    rank.replan(&small).unwrap();
    rank.submit(0..small.steps.len()).unwrap();
    assert_eq!(sum_counts(&log), (3, 2, 5));
    for _ in 0..3 {
        for p in [&large, &small] {
            rank.replan(p).unwrap();
            rank.submit(0..p.steps.len()).unwrap();
        }
    }
    // Zero extra pauses or restarts across warm A <-> B switches.
    assert!(sum_counts(&log) == (3, 2, 11) && cr() == (3, 11));
    // Dropping pauses the persistent grid before freeing buffers.
    drop(rank);
    assert_eq!(sum_counts(&log).1, 3);
}
#[test]
fn sums_split_fallbacks() {
    let plan = ranked_plan(256);
    let n = plan.steps.len();
    let input = Tensor::f32(vec![4], vec![1.0, 2.0, 3.0, 4.0]);
    let cr = |c: &TinyDevice| (c.counts().3, c.counts().4);
    // Non-capturable Sum splits and pauses on cold capture.
    {
        let (_g, mut rank, ctx, _, (log, job)) = open_rank(plan.clone(), false, true);
        rank.submit(0..n).unwrap();
        assert!(cr(ctx) == (3, 3) && rd(ctx, job) == 5 && sum_counts(&log) == (2, 2, 1));
        // Second pass hits all 3 graphs with zero pauses.
        rank.submit(0..n).unwrap();
        assert!(cr(ctx) == (3, 6) && rd(ctx, job) == 8 && sum_counts(&log) == (3, 2, 2));
    }
    // Profiling captures a stamped graph and keeps the grid warm.
    {
        let (_g, mut rank, ctx, _, (log, _)) = open_rank(plan.clone(), true, true);
        rank.submit(0..n).unwrap();
        assert!(cr(ctx) == (1, 1) && sum_counts(&log) == (1, 0, 1));
        rank.profiling(true);
        for _ in 0..3 {
            rank.submit(0..n).unwrap();
        }
        assert!(cr(ctx) == (2, 4) && log.lock().unwrap().timed && sum_counts(&log) == (2, 1, 4));
        let prof = rank.take_profile().unwrap();
        let ar = tessera_run::Profile::key(&plan.steps[1]);
        assert!(prof.spent["gpu: graph"].count == 3 && prof.spent["gpu: graph"].seconds > 0.0);
        let (w, t) = (
            &prof.spent["all_reduce: wait"],
            &prof.spent["all_reduce: transfer"],
        );
        assert!(w.count == 3 && t.count == 3 && ar.starts_with("all_reduce ["));
        assert!(prof.spent[&ar].count == 6 && prof.spent["gpu: graph"].attrs.is_none());
        let want = KernelAttrs {
            regs: 40,
            local_bytes: 0,
            shared_bytes: 2048,
            ctas_per_sm: 4,
        };
        assert_eq!(prof.spent[&ar].attrs, Some(want));
        rank.profiling(false);
        rank.submit(0..n).unwrap();
        assert!(cr(ctx) == (2, 5) && sum_counts(&log) == (2, 1, 5));
    }
    // Host-fallback AllGather splits while AllReduces capture together.
    {
        let (_g, mut rank, ctx, ex, (log, job)) = open_rank(plan.clone(), true, false);
        rank.write(plan.steps[0].write, input.view()).unwrap();
        rank.submit(0..n).unwrap();
        assert!(cr(ctx) == (2, 2) && *ex.lock().unwrap() == 1 && rd(ctx, job) == 3);
        let want = [4.0, 8.0, 12.0, 16.0, 4.0, 8.0, 12.0, 16.0];
        assert!(rank.read(plan.steps[5].write).unwrap().floats().unwrap() == want);
        // Second pass reuses the cached split with zero pauses.
        rank.submit(0..n).unwrap();
        assert!(cr(ctx) == (2, 4) && sum_counts(&log) == (2, 1, 2));
    }
}
/// OOM on one rank frees only that rank's cached graphs.
#[test]
fn rank_oom_evicts() {
    let (_guard, ctx) = lock_ctx();
    ctx.state().fixed_stats = Some((40, 2048, 4));
    let (mock_sum, log, job) = MockSum::new(ctx, true, true);
    let mut grids = tessera_run::SharedSum::share::<2>(Box::new(mock_sum)).into_iter();
    let mut make = |p: Plan| rank_on(p, None, Some(grids.next().unwrap())).0;
    let plan = ranked_plan(256);
    let steps = plan.steps.len();
    let (mut peer, mut tight) = (make(plan.clone()), make(plan.clone()));
    peer.submit(0..steps).unwrap();
    let peer_ptr = peer.address(plan.steps[0].write).unwrap();
    tight.submit(0..steps).unwrap();
    let tight_ptr = tight.address(plan.steps[0].write).unwrap();
    assert!(peer_ptr != tight_ptr && ctx.counts().3 == 2);
    // Pool runs dry while the second rank records a shape.
    let (paused, hot) = (sum_counts(&log).1, ctx.state().grid_running);
    ctx.state().fail_capture = true;
    ctx.state().capture_msg = Some("zeMemAllocDevice returned 0x70000003".into());
    tight.submit(0..steps - 1).unwrap();
    let ev = ctx.state().events.clone();
    assert!(
        ev.iter().filter(|e| **e == "capture_err").count() == 1,
        "{ev:?}"
    );
    let dropped: Vec<_> = ev.iter().filter(|e| e.starts_with("drop_graph:")).collect();
    assert_eq!(dropped, [&format!("drop_graph:{tight_ptr:#x}")], "{ev:?}");
    // The eviction had to quiesce the peer's running grid.
    assert!(hot && sum_counts(&log).1 > paused && rd(ctx, job) > 0);
    // Peer replays warm, the evicted rank recaptures its graph.
    let (cap, rep) = (ctx.counts().3, ctx.counts().4);
    peer.submit(0..steps).unwrap();
    assert_eq!((ctx.counts().3, ctx.counts().4), (cap, rep + 1));
    tight.submit(0..steps).unwrap();
    assert_eq!((ctx.counts().3, ctx.counts().4), (cap + 1, rep + 2));
}
fn nothing(_: &Tree, _: T) -> Option<Vec<Draft>> {
    None
}
tessera_lower::rule!("nothing", nothing);
#[test]
fn replay_chunks_live_runners() {
    let m = Model::new(vec![Dim::bounded(Rows, 8192), Dim::fixed(Hidden, 16)]);
    let ty = TensorType::new([Rows, Hidden], GraphDType::F32);
    let [x] = m.entry(
        EntryKind::Forward,
        [Port {
            role: Role::Logits,
            ty,
        }],
    );
    let g = m.finish([(Role::Logits, &x.act(Act::Silu))]);
    let lower_dev = LowerDevice::guess(&host());
    let (mut cache, upto) = (Cache::default(), [Context, Segments]);
    let want = |c: &mut Cache, r, u: &[_]| {
        let (p, b) = c
            .wanting(&g, 0, Wants::ALL, &[(Rows, r)], u, &lower_dev)
            .unwrap();
        (p.clone(), b)
    };
    let ((p1, b1), (p4k, b4k)) = (want(&mut cache, 1, &upto), want(&mut cache, 4096, &upto));
    // Cached plan lookup preserves fixed plan row count.
    let (p1c, _) = want(&mut cache, 1, &upto);
    let br = (cache.hits, p1.batch_rows, p4k.batch_rows, p1c.batch_rows);
    assert_eq!(br, (1, Some(1), Some(4096), Some(1)));
    let (_guard, mut runner_a, ctx) = open_mock(p1.clone());
    let mut ka = Knobs::default();
    for s in [
        "metal_replay:first_chunk=8,rows=1..2048",
        "metal_replay:first_chunk=128,rows=2049..8192",
        "metal_replay:next_chunk=1024,chip=apple9",
    ] {
        ka.parse(s).unwrap();
    }
    runner_a.knobs(&ka, "apple9");
    let mut runner_c = device::<TinyDevice>(p1.clone(), &settings(None)).unwrap();
    runner_c.launching(graphed(true));
    runner_c.knobs(&Knobs::default(), "cpu");
    let run_c = |r: &mut dyn Run, p: &Plan, b: &_| {
        r.bind_all(b);
        r.submit(0..p.steps.len()).unwrap();
        ctx.state().last_chunks
    };
    // Engine::launch binds upto dims while Rows stays in Plan.
    assert_eq!(run_c(&mut *runner_a, &p1, &b1), Some((8, 1024)));
    runner_a.replan(&p4k).unwrap();
    assert_eq!(run_c(&mut *runner_a, &p4k, &b4k), Some((128, 1024)));
    // An untuned runner keeps the default chunks.
    assert_eq!(run_c(&mut *runner_c, &p1, &b1), Some((64, 512)));
    // A runtime-Rows plan ignores stale bound Rows.
    let (p_dyn, bound_dyn) = want(&mut cache, 16, &[Rows]);
    assert_eq!(p_dyn.batch_rows, None);
    runner_a.replan(&p_dyn).unwrap();
    assert_eq!(run_c(&mut *runner_a, &p_dyn, &bound_dyn), Some((8, 1024)));
}
/// Two slots of `width`-float recurrent state in buffer 1.
fn stateful_plan(width: u32) -> Plan {
    let mut p = make_plan(vec![256, 8 * width as usize], vec![]);
    p.kept = vec![(0, Slot::floats(1, 2 * width as usize))];
    p.kept_info = vec![kept_info(2, 1, width, 0)];
    p
}
/// The state stage counts toward the budget, not paged memory.
#[test]
fn stage_budget_and_growth() {
    let (_g, _ctx) = lock_ctx();
    let mut r = device::<TinyDevice>(stateful_plan(64), &settings(None)).unwrap();
    assert_eq!((r.base().stage, r.base().beside), (256, 0));
    r.base_mut().budget = Some(256 + 1024 + 512 - 1);
    assert!(matches!(
        r.replan(&stateful_plan(128)),
        Err(RunError::OverBudget { .. })
    ));
    r.base_mut().budget = Some(256 + 1024 + 512);
    r.replan(&stateful_plan(128)).unwrap();
    assert_eq!(r.base().planned(), 256 + 1024 + 512);
}
/// Dry-run sizing counts the state stage on GPUs only.
#[test]
fn sizer_stage_gpu_only() {
    let kept = |s: &Settings| {
        let g = sizer::sizing();
        assert!(tessera_run::open(stateful_plan(64), s).is_ok());
        g.sized().kept
    };
    let mut gpu = host();
    gpu.backend = Pick::Gpu(Backend::Cuda);
    assert_eq!(kept(&gpu), kept(&host()) + 256);
}
fn dl256(r: &dyn Run, slot: Slot) -> Vec<u8> {
    let mut out = vec![0u8; 256];
    r.held().download(slot, 0, &mut out).unwrap();
    out
}
#[test]
fn unified_state_snaps() {
    let (_g, ctx) = lock_ctx();
    ctx.state().unified = true;
    let plan = stateful_plan(64);
    let slot = plan.kept[0].1;
    let mut r = device::<TinyDevice>(plan, &settings(None)).unwrap();
    let (base, alt) = (vec![0x3Au8; 256], vec![0xC5u8; 256]);
    r.held_mut().upload_at(slot, 0, &base).unwrap();
    let (a0, f0, dl0, d2d0) = {
        let s = ctx.state();
        (s.allocs, s.frees, s.downloads, s.d2d_copies)
    };
    for s in [0, 4, 5] {
        assert!(r.copy_state(0, s, true).unwrap());
    }
    assert!(ctx.state().allocs == a0 + 3 && ctx.state().d2d_copies >= d2d0 + 3);
    r.held_mut().upload_at(slot, 0, &alt).unwrap();
    let a1 = ctx.state().allocs;
    assert!(r.copy_state(0, 4, true).unwrap() && ctx.state().allocs == a1);
    assert!(r.restore_state(0, 0, 5).unwrap() && ctx.state().downloads == dl0);
    assert_eq!(dl256(&*r, slot), base);
    r.clear_state_snaps(0, &[5]);
    assert!(ctx.state().frees == f0 + 1 && r.restore_state(0, 0, 0).unwrap());
    assert!(!r.restore_state(0, 0, 4).unwrap() && r.restore_state(0, 0, 5).unwrap());
    r.clear_state_snaps(0, &[]);
    assert!(ctx.state().frees == f0 + 2 && !r.restore_state(0, 0, 5).unwrap());
}
#[test]
fn discrete_state_snaps() {
    let (_g, ctx) = lock_ctx();
    let plan = stateful_plan(64);
    let slot = plan.kept[0].1;
    let mut r = device::<TinyDevice>(plan, &settings(None)).unwrap();
    let (v1, v2) = (vec![0x2Bu8; 256], vec![0x94u8; 256]);
    r.held_mut().upload_at(slot, 0, &v1).unwrap();
    let f0 = ctx.state().frees;
    assert!(r.copy_state(0, 0, true).unwrap() && r.copy_state(0, 4, true).unwrap());
    r.held_mut().upload_at(slot, 0, &v2).unwrap();
    assert!(r.copy_state(0, 4, true).unwrap() && r.restore_state(0, 0, 0).unwrap());
    assert!(dl256(&*r, slot) == v1 && r.restore_state(0, 0, 4).unwrap() && dl256(&*r, slot) == v2);
    r.clear_state_snaps(0, &[]);
    assert!(ctx.state().frees == f0 && r.restore_state(0, 0, 0).unwrap());
    assert!(!r.restore_state(0, 0, 4).unwrap());
}
#[test]
fn ranked_dev_state_snaps() {
    for unified in [true, false] {
        let (_g, ctx) = lock_ctx();
        ctx.state().unified = unified;
        let mut plan = stateful_plan(64);
        plan.ranks = 2;
        let slot = plan.kept[0].1;
        let (mut rank, _) = rank_on(plan, None, None);
        rank.held_mut().upload_at(slot, 0, &[0x5Au8; 256]).unwrap();
        let has = |r: &Rank<CountTransport>, ss: &[u32]| -> Vec<bool> {
            ss.iter().map(|&s| r.has_state_snap(0, 0, s)).collect()
        };
        assert_eq!(has(&rank, &[0, 4]), [false; 2]);
        for s in [0, 4, 5] {
            assert!(rank.copy_state(0, s, true).unwrap());
        }
        assert!(has(&rank, &[0, 4, 5, 6, u32::MAX]) == [true, true, true, false, false]);
        rank.clear_state_snaps(0, &[5]);
        assert!(has(&rank, &[0, 4, 5]) == [true, false, true]);
        assert!(rank.restore_state(0, 0, 5).unwrap());
        rank.clear_state_snaps(0, &[]);
        assert!(!rank.has_state_snap(0, 0, 5));
    }
}

#[test]
fn rank_io_kv_pause() {
    use crate::device::Runner;
    use crate::device::io_stage::MIN_STAGE_BYTES;
    use crate::device::replay_test::{kn_plan, lanes_ctx, weight0};
    use tessera_gpukit::device::Device;
    use tessera_lower::Loaded;
    use tessera_mem::DType;
    use tessera_run::{KvBulkOp, KvShiftOp, SharedSum, Sum};

    let (_guard, ctx) = lanes_ctx();
    let n = MIN_STAGE_BYTES / 4;
    let slots = [Slot::floats(0, n), Slot::floats(1, n)];
    let live = || ctx.state().grid_running;
    let boot = |g: &mut dyn Sum| g.sum(0, 0, 0, DType::F32).unwrap();
    let eq = |t: &Tensor, w: &Tensor| t.floats().unwrap() == w.floats().unwrap();
    let ranked_grid = |mut plan: Plan| {
        plan.ranks = 2;
        let dev = Runner::<TinyDevice>::new(plan, &Settings::default()).unwrap();
        let (sum, _, _) = MockSum::new(ctx, false, false);
        let fail = sum.fail_pause.clone();
        let [grid, mut restart] = SharedSum::share::<2>(Box::new(sum));
        let r = Rank::with_runner(Box::new(dev), CountTransport(Arc::default()));
        let rank = r.unwrap().with_grid(Some(grid)).unwrap();
        boot(&mut *restart);
        (rank, restart, fail)
    };
    // Phase 1: IoStage cold fail_pause + retry + steady write/read + read_many growth.
    let (mut rank, mut restart, fail) =
        ranked_grid(make_plan(vec![(n + 1) * 4, n * 4], Vec::new()));
    fail.lock().unwrap().push_back(true);
    assert!(rank.read(slots[0]).is_err());
    assert!(live() && ctx.state().pins == 0 && ctx.state().queued_uploads == 0);
    let zero = rank.read(slots[0]).unwrap();
    assert!(!live() && ctx.state().pins == 1 && zero.floats().unwrap().iter().all(|&v| v == 0.0));
    boot(&mut *restart);
    let a = Tensor::f32(vec![n], vec![3.0; n]);
    let b = Tensor::f32(vec![n], vec![5.0; n]);
    assert!(rank.write(Slot::floats(0, n + 1), a.view()).is_err());
    let pair = |got: &[Tensor], a: &Tensor, b: &Tensor| assert!(eq(&got[0], b) && eq(&got[1], a));
    rank.write(slots[0], b.view()).unwrap();
    assert!(live() && ctx.state().queued_uploads == 1);
    let got = rank.read(slots[0]).unwrap();
    assert!(live() && eq(&got, &b));
    rank.write(slots[1], a.view()).unwrap();
    assert!(live());
    ctx.state().fail_finish = 1;
    assert!(rank.read_many(&slots).is_err());
    boot(&mut *restart);
    let got = rank.read_many(&slots).unwrap();
    assert!(!live());
    pair(&got, &a, &b);
    boot(&mut *restart);
    let got = rank.read_many(&slots).unwrap();
    assert!(live());
    pair(&got, &a, &b);
    drop((rank, restart));
    // Phase 2: kv_bulk ProbeShift/Shift + cold Download + steady Upload/Download + Shift fail_pause.
    let slot = slots[0];
    let seed = vec![7u8; MIN_STAGE_BYTES];
    let (mut rank, mut restart, fail) = ranked_grid(make_plan(vec![n * 4], Vec::new()));
    rank.held_mut().upload(slot, &seed).unwrap();
    assert!(rank.kv_bulk(KvBulkOp::ProbeShift).unwrap());
    assert!(rank.kv_bulk(KvBulkOp::Shift(&[])).unwrap() && live());
    let mut out = vec![0u8; MIN_STAGE_BYTES];
    let dl = |rank: &mut Rank<CountTransport>, out: &mut [u8]| {
        rank.kv_bulk(KvBulkOp::Download(&mut [(slot, 0, out)]))
    };
    let downloads = ctx.state().downloads;
    assert!(dl(&mut rank, &mut out).unwrap() && !live() && out == seed);
    assert_eq!(ctx.state().downloads, downloads + 1);
    boot(&mut *restart);
    let (rep, q) = (vec![11u8; MIN_STAGE_BYTES], ctx.state().queued_uploads);
    assert!(rank.kv_bulk(KvBulkOp::Upload(&[(slot, 0, &rep)])).unwrap());
    assert!(live() && ctx.state().queued_uploads == q + 1);
    out.fill(0);
    assert!(dl(&mut rank, &mut out).unwrap() && live() && out == rep);
    fail.lock().unwrap().push_back(true);
    let ops: [KvShiftOp<'_>; 1] = [(slot, DType::F32, [1, 0, 0, 0, 0, 0, 0], &[], &[0], &[0])];
    assert!(rank.kv_bulk(KvBulkOp::Shift(&ops)).is_err() && live());
    assert!(rank.kv_bulk(KvBulkOp::ProbeShift).unwrap());
    assert!(rank.kv_bulk(KvBulkOp::Shift(&ops)).unwrap() && !live());
    for k in ["kv_shift_gather", "kv_shift_scatter"] {
        assert!(ctx.state().compiled.iter().any(|(n, ..)| n == k));
    }
    boot(&mut *restart);
    let launched = ctx.state().launched.len();
    assert!(rank.kv_bulk(KvBulkOp::Shift(&ops)).unwrap());
    assert!(live() && ctx.state().launched.len() >= launched + 2);
    fail.lock().unwrap().push_back(true);
    drop((rank, restart));
    ctx.state().grid_running = false;
    // Phase 3: budgeted MX4 repack pauses before free.
    let (mut plan, w) = kn_plan();
    plan.ranks = 2;
    plan.weights.push(weight0(w));
    let mut grow = plan.clone();
    grow.buffers[1] += 4096;
    grow.weights.push(Loaded {
        weight: 1,
        slot: Slot {
            offset: w.start() + w.bytes(),
            ..Slot::floats(1, 1)
        },
        share: None,
        part: None,
        bytes: None,
    });
    let mut dev = Runner::<TinyDevice>::new(plan, &Settings::default()).unwrap();
    let _ = dev
        .tap_stage(tessera_run::TapStageOp::Alloc { slot: 0, bytes: 8 })
        .unwrap();
    dev.base.budget = Some(dev.base.held.total() + dev.base.stage + w.bytes() as u64);
    let (sum, _, _) = MockSum::new(ctx, false, false);
    let fail = sum.fail_pause.clone();
    let [grid, mut restart] = SharedSum::share::<2>(Box::new(sum));
    let r = Rank::with_runner(Box::new(dev), CountTransport(Arc::default()));
    let mut rank = r.unwrap().with_grid(Some(grid)).unwrap();
    boot(&mut *restart);
    let frees = ctx.state().frees;
    rank.submit(0..1).unwrap();
    assert!(!live() && ctx.state().frees > frees);
    let raw = vec![7u8; w.bytes()];
    let before = (rank.held().weights_loaded(), rank.held().stage_delta(&grow));
    assert_eq!(before, (false, 4096));
    boot(&mut *restart);
    fail.lock().unwrap().push_back(true);
    assert!(rank.upload_weight(0, w, &raw).is_err());
    fail.lock().unwrap().push_back(true);
    assert!(rank.upload_held_weight(0, None, w, w.bytes(), &raw).is_err());
    assert_eq!(
        (rank.held().weights_loaded(), rank.held().stage_delta(&grow)),
        before
    );
    // Pause grid before allocating src.
    let _ = restart.pause();
    let src = ctx.alloc(64).unwrap();
    // Live-grid uploads invalidate warm MX4.
    for op in 0..3 {
        boot(&mut *restart);
        let frees = ctx.state().frees;
        match op {
            0 => rank.upload_weight(0, w, &raw).unwrap(),
            1 => rank
                .upload_held_weight(0, None, w, w.bytes(), &raw)
                .unwrap(),
            _ => rank.copy_from(w, 0, src, 64).unwrap(),
        }
        if op == 0 {
            assert!(rank.held().weights_loaded() && rank.held().stage_delta(&grow) > 4096);
        }
        assert!(!live() && ctx.state().frees > frees);
        rank.submit(0..1).unwrap();
    }
    // mx4_kn pause_ok < free: on Rank::write.
    let data = Tensor::zeros(vec![4, 768, 1024], DType::F32);
    let frees = ctx.state().frees;
    boot(&mut *restart);
    assert!(live());
    ctx.state().events.clear();
    rank.write(w, data.view()).unwrap();
    assert!(!live() && ctx.state().frees > frees);
    let events = ctx.state().events.clone();
    let at = |p: &str| events.iter().position(|e| e.starts_with(p)).unwrap();
    assert!(at("pause_ok") < at("free:"));
}
