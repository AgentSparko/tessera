use super::io_stage::{IoStage, MIN_STAGE_BYTES};
use super::l2::l2_persist_bytes_for;
use super::timing::unified_pressure_level;
use super::{Runner, replay_chunks_for};
use crate::tiny_test::{
    CountTransport, MockSum, TinyDevice, kept_info, lock_ctx, make_plan, step_of,
};
use std::sync::{Arc, MutexGuard};
use tessera_engine_settings::{Memory, Settings};
use tessera_gpukit::backend::Backend;
use tessera_gpukit::device::Device;
use tessera_lower::{
    Arg, ByBackend, Kernel, KernelRef, Knobs, Launch, Loaded, Plan, Shape, Slot, Source, Step,
};
use tessera_mem::{DType, Tensor};
use tessera_run::cache::{CRITICAL_FLOOR_MAX, PRESSURE_FLOOR_MAX};
use tessera_run::{
    AddNorm, Backed, CacheTrim, DirectStage, Error as RunError, HostPool, KvBulkOp, KvShiftOp,
    Rank, Run, SharedSum, SplitSum, Sum,
};
use tessera_steps::mx4_kn::req_of;

#[test]
fn replay_knobs_scoped() {
    let mut k = Knobs::default();
    k.parse("metal_replay:first_chunk=8,rows=1..2048").unwrap();
    k.parse("metal_replay:first_chunk=128,rows=2049..8192")
        .unwrap();
    k.parse("metal_replay:next_chunk=1024,chip=apple9").unwrap();

    assert_eq!(replay_chunks_for(&k, "apple9", 1), (8, 1024));
    assert_eq!(replay_chunks_for(&k, "apple9", 2048), (8, 1024));
    assert_eq!(replay_chunks_for(&k, "apple9", 4096), (128, 1024));
    assert_eq!(replay_chunks_for(&k, "apple9", 16384), (64, 1024));
    assert_eq!(replay_chunks_for(&k, "apple8", 1), (8, 512));
}

#[test]
fn pressure_levels() {
    // Moderate pressure trims, critical headroom wipes caches.
    for (tot, avail, want) in [
        (0, Some(0), CacheTrim::None),
        (128 << 30, None, CacheTrim::None),
        (128 << 30, Some(PRESSURE_FLOOR_MAX), CacheTrim::None),
        (128 << 30, Some(PRESSURE_FLOOR_MAX - 1), CacheTrim::Partial),
        (128 << 30, Some(CRITICAL_FLOOR_MAX), CacheTrim::Partial),
        (128 << 30, Some(CRITICAL_FLOOR_MAX - 1), CacheTrim::Full),
        (64 << 30, Some(512 << 20), CacheTrim::Partial),
        (64 << 30, Some((512 << 20) - 1), CacheTrim::Full),
    ] {
        assert_eq!(unified_pressure_level(tot, avail), want);
    }
}

/// The locked mock in queue mode.
fn lanes_ctx() -> (MutexGuard<'static, ()>, &'static TinyDevice) {
    let (guard, ctx) = lock_ctx();
    ctx.state().lanes = true;
    (guard, ctx)
}

/// Clears launches and logs, then arms launch and finish faults.
fn arm(ctx: &TinyDevice, fail_launch: usize, fail_finish: usize) {
    let mut s = ctx.state();
    (s.lane, s.fail_launch, s.fail_finish) = (0, fail_launch, fail_finish);
    s.launched.clear();
    s.events.clear();
    s.in_flight.clear();
    s.observed.clear();
    s.l2.clear();
}

fn finishes(ctx: &TinyDevice) -> usize {
    let s = ctx.state();
    s.events.iter().filter(|e| e.starts_with("finish_")).count()
}

fn launches(ctx: &TinyDevice) -> usize {
    ctx.state().launched.len()
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct OneLaunch(pub(super) &'static str);

impl Kernel for OneLaunch {
    fn name(&self) -> &'static str {
        self.0
    }
    fn source(&self) -> Source {
        Source::Fixed {
            entry: self.0,
            text: ByBackend::only(Backend::Cuda, "mock"),
        }
    }
    fn launches(&self, step: &Step) -> Vec<Launch> {
        let args = step
            .reads
            .iter()
            .chain(step.table.iter())
            .chain(std::iter::once(&step.write))
            .map(|&s| {
                if self.0 == "kn" && req_of(s).is_some() {
                    Arg::Mx4Kn(s)
                } else {
                    Arg::at(s, 0)
                }
            })
            .collect();
        vec![Launch {
            args,
            shape: Shape::Line(1),
        }]
    }
}

fn mk_step(lane: u8, reads: Vec<Slot>, write: Slot, table: Option<Slot>) -> Step {
    Step {
        table,
        ..step_of(lane, KernelRef::new(OneLaunch("step")), reads, write)
    }
}

fn lane_plan() -> Plan {
    let steps = (0u8..3).map(|l| mk_step(l, Vec::new(), Slot::floats(u32::from(l), 4), None));
    make_plan(vec![64; 3], steps.collect())
}

/// Weight 0, loaded whole into `slot`.
fn weight0(slot: Slot) -> Loaded {
    Loaded {
        weight: 0,
        slot,
        share: None,
        part: None,
        bytes: None,
    }
}

#[test]
fn multilane_failure_drains() {
    let (_guard, ctx) = lanes_ctx();
    let p = lane_plan();
    let mut r = Runner::<TinyDevice>::new(p.clone(), &Settings::default()).unwrap();
    // Late failure on lane 2 drains, then recovers.
    arm(ctx, 3, 0);
    assert!(r.queue(0..3).is_err() && ctx.active_lane() == 0);
    assert_eq!(finishes(ctx), 1);
    let ev = ctx.state().events.clone();
    assert!(ev.last() == Some(&"finish_ok".into()) && ev.contains(&"launch:1".into()));
    assert!(r.check_ready().is_ok());

    arm(ctx, 0, 0);
    r.queue(0..3).unwrap();
    assert_eq!(launches(ctx), 3);

    // Failed drain after late failure poisons runner and blocks uploads.
    arm(ctx, 3, usize::MAX);
    assert!(r.submit(0..3).is_err() && finishes(ctx) == 1);
    assert!(matches!(r.check_ready(), Err(RunError::Inconsistent)));
    assert!(matches!(r.queue(0..3), Err(RunError::Inconsistent)));
    let slot = p.steps[0].write;
    assert!(r.held_mut().upload_at(slot, 0, &[1; 4]).is_err());

    // Same-plan replan cannot clear poison while finish still fails.
    assert!(r.replan(&p).is_err());
    assert!(matches!(r.check_ready(), Err(RunError::Inconsistent)));
    assert!(matches!(r.queue(0..3), Err(RunError::Inconsistent)));

    // Once full-context finish succeeds, same-plan replan clears poison.
    arm(ctx, 0, 0);
    r.replan(&p).unwrap();
    assert_eq!(finishes(ctx), 1);
    assert!(r.check_ready().is_ok());
    r.queue(0..3).unwrap();
    assert_eq!(launches(ctx), 3);
}

#[test]
fn unified_queue_fence() {
    use tessera_gpukit::device::DeviceBuffer;
    use tessera_mem::Backing;
    let (_guard, ctx) = lanes_ctx();
    ctx.state().unified = true;
    let [ctl, tbl, wt, out] = [0, 1, 2, 3].map(|b| Slot::floats(b, 4));
    let plan = Plan {
        inputs: vec![ctl],
        table: Some(tbl),
        weights: vec![weight0(wt)],
        ..make_plan(vec![16; 4], vec![mk_step(0, vec![ctl, wt], out, Some(tbl))])
    };
    let mut t = Runner::<TinyDevice>::new(plan.clone(), &Settings::default()).unwrap();
    let mut d = Runner::<TinyDevice>::new(plan.clone(), &Settings::default()).unwrap();
    let src = ctx.alloc(4).unwrap();
    ctx.upload(src, &[8; 4]).unwrap();
    arm(ctx, 0, 0);
    assert!(!DeviceBuffer::pinned(ctx, 16).unwrap().queue_safe());
    for s in [ctl, tbl, wt] {
        let b = t.held().get(s).backing();
        assert!(b.mapped().is_some() && b.queue_safe());
    }
    let fin = || finishes(ctx);
    let take = || std::mem::take(&mut ctx.state().observed);

    // Host upload and mapped slice drain before mutating queued inputs.
    t.held_mut().upload_at(ctl, 0, &[1, 2, 3, 4]).unwrap();
    t.held_mut().upload_at(tbl, 0, &[10, 20, 30, 40]).unwrap();
    t.queue(0..1).unwrap();
    assert_eq!(fin(), 0);
    t.held_mut().upload_at(ctl, 0, &[9; 4]).unwrap();
    assert_eq!(
        (fin(), take()),
        (1, vec![vec![1, 2, 3, 4], vec![0; 4], vec![10, 20, 30, 40]])
    );
    t.queue(0..1).unwrap();
    t.held_mut().mapped_slot(tbl).unwrap()[..4].copy_from_slice(&[5, 6, 7, 8]);
    assert_eq!((fin(), take()[2].clone()), (2, vec![10, 20, 30, 40]));

    // Drafter writes do not stall target. Submit retires ticket.
    t.held_mut().upload_at(ctl, 0, &[7; 4]).unwrap();
    t.queue(0..1).unwrap();
    d.held_mut().upload_at(ctl, 0, &[42; 4]).unwrap();
    assert_eq!(fin(), 2);
    d.submit(0..1).unwrap();
    assert_eq!((fin(), take()[0].clone()), (3, vec![7; 4]));
    t.held_mut().upload_at(ctl, 0, &[8; 4]).unwrap();
    assert_eq!(fin(), 3);

    // copy_from arms fence so reads drain first.
    t.copy_from(ctl, 0, src, 4).unwrap();
    assert_eq!(fin(), 3);
    let _ = (t.held().bytes(ctl).unwrap(), take());
    assert_eq!(fin(), 4);

    // Failed drain rejects overwrite and preserves pre-mutation bytes.
    t.queue(0..1).unwrap();
    ctx.state().fail_finish = usize::MAX;
    assert!(t.held_mut().upload_at(ctl, 0, &[99; 4]).is_err());
    assert!(t.held_mut().mapped_slot(ctl).is_none());
    ctx.state().fail_finish = 0;
    t.held_mut().upload_at(ctl, 0, &[55; 4]).unwrap();
    assert_eq!(take()[0], vec![8; 4]);
    // Thread-local queue blocks foreign-thread runner and buffer access.
    ctx.state().local_queue = true;
    let (ready_tx, ready_rx) = std::sync::mpsc::channel();
    let (done_tx, done_rx) = std::sync::mpsc::channel();
    let (f, c) = (Arc::clone(&t.fence), ctx.clone());
    let owner = std::thread::spawn(move || {
        f.mark(&c, c.note_queued());
        ready_tx.send(()).unwrap();
        done_rx.recv().unwrap();
        f.sync(&c).unwrap();
    });
    ready_rx.recv().unwrap();
    assert!(t.check_ready().is_err());
    assert!(t.queue(0..1).is_err());
    assert!(t.submit(0..1).is_err());
    assert!(t.replan(&plan).is_err());
    assert!(t.finish_ctx().is_err());
    assert!(t.held().bytes(out).is_err());
    done_tx.send(()).unwrap();
    owner.join().unwrap();
    t.submit(0..1).unwrap();
}

#[test]
fn l2_persist_knobs() {
    let mib = 1024 * 1024;
    let empty = Knobs::default();
    assert_eq!(l2_persist_bytes_for(&empty, "sm_120", 1), 0);

    let mut on = Knobs::default();
    on.parse("cuda_l2_persist:mib=4").unwrap();
    assert_eq!(l2_persist_bytes_for(&on, "sm_121", 16), 4 * mib);
    assert_eq!(l2_persist_bytes_for(&on, "sm_121", 17), 0);

    let mut custom = Knobs::default();
    custom.parse("cuda_l2_persist:mib=8").unwrap();
    custom.parse("cuda_l2_persist:max_rows=4").unwrap();
    assert_eq!(l2_persist_bytes_for(&custom, "sm_120", 4), 8 * mib);
    assert_eq!(l2_persist_bytes_for(&custom, "sm_120", 5), 0);

    let (_guard, ctx) = lanes_ctx();
    let mut decode = lane_plan();
    decode.batch_rows = Some(1);
    let mut prefill = lane_plan();
    prefill.batch_rows = Some(32);

    let mut r = Runner::<TinyDevice>::new(decode, &Settings::default()).unwrap();
    r.knobs(&empty, "sm_121");
    arm(ctx, 0, 0);
    r.submit(0..1).unwrap();
    assert_eq!(ctx.state().l2, vec![(0, 0, 0)]);

    r.knobs(&on, "sm_121");
    arm(ctx, 0, 0);
    r.submit(0..1).unwrap();
    let [(ptr, window, persist)] = ctx.state().l2[..] else {
        panic!("one L2 window");
    };
    assert!(ctx.state().mem.contains_key(&ptr) && (window, persist) == (64, 4 * mib));

    r.replan(&prefill).unwrap();
    arm(ctx, 0, 0);
    r.submit(0..1).unwrap();
    assert_eq!(ctx.state().l2, vec![(0, 0, 0)]);
}

#[test]
fn host_kv_reused() {
    let (_guard, ctx) = lanes_ctx();
    let pins = || {
        let s = ctx.state();
        (s.pins, s.unpins)
    };
    let plan_with = |buf: u32| Plan {
        kept: vec![(0, Slot::floats(buf, 128))],
        kept_info: vec![kept_info(1, 32, 4, 16)],
        ..make_plan(vec![512; buf as usize + 1], Vec::new())
    };
    let p1 = plan_with(0);
    let s1 = p1.kept[0].1;
    let mut r1 = Runner::<TinyDevice>::new(p1, &Settings::default()).unwrap();
    assert_eq!(r1.open_host_kv(2, 16, Backed::Own).unwrap(), HostPool::Own);
    let ptr1 = r1.kv.host_ptr(s1);
    assert_ne!(ptr1, 0);
    assert_eq!(pins(), (1, 0));

    // Reload with unchanged KV geometry reuses the pinned pool.
    let saved = r1.take_host_kv().expect("host kv pool");
    drop(r1);
    assert_eq!(pins(), (1, 0));

    let p2 = plan_with(1);
    let s2 = p2.kept[0].1;
    let mut r2 = Runner::<TinyDevice>::new(p2, &Settings::default()).unwrap();
    r2.stash_host_kv(Some(saved));
    assert_eq!(r2.open_host_kv(2, 16, Backed::Own).unwrap(), HostPool::Own);
    assert_eq!(r2.kv.host_ptr(s2), ptr1);
    assert_eq!(pins(), (1, 0));

    // Changing pages unpins the old pool before pinning.
    let saved = r2.take_host_kv().expect("host kv pool");
    drop(r2);
    let mut r3 = Runner::<TinyDevice>::new(plan_with(0), &Settings::default()).unwrap();
    r3.stash_host_kv(Some(saved));
    assert_eq!(r3.open_host_kv(4, 16, Backed::Own).unwrap(), HostPool::Own);
    assert_eq!((pins(), ctx.state().peak_pins), ((2, 1), 1));
    drop(r3);
    assert_eq!(pins(), (2, 2));
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct NormLaunch(pub &'static str, pub u32, pub u32, pub u32);

impl Kernel for NormLaunch {
    fn name(&self) -> &'static str {
        self.0
    }
    fn source(&self) -> Source {
        OneLaunch(self.0).source()
    }
    fn launches(&self, step: &Step) -> Vec<Launch> {
        let mut l = OneLaunch(self.0).launches(step);
        for v in [self.1, self.2, self.3] {
            l[0].args.push(Arg::value(&v));
        }
        l
    }
}

struct SplitMockSum {
    ctx: &'static TinyDevice,
    allow_split: bool,
    allow_norm: bool,
    direct: Option<DirectStage>,
    events: Vec<(&'static str, u8, u64)>,
}
impl SplitMockSum {
    fn push(&mut self, k: &'static str, from: u64) {
        self.events.push((k, self.ctx.active_lane(), from));
    }
}

impl Sum for SplitMockSum {
    fn sum(&mut self, from: u64, _: u64, _: usize, _: DType) -> Result<(), RunError> {
        self.push("sum", from);
        Ok(())
    }
    fn sum_bf16(&mut self, from: u64, _: u64, _: usize, _: DType) -> Result<bool, RunError> {
        self.push("sum_bf16", from);
        Ok(true)
    }
    fn direct_stage(&self, bytes: usize, wire: DType, bf16: bool) -> Option<DirectStage> {
        let d = self.direct?;
        (bf16 && wire == DType::Bf16 && bytes <= d.max_bytes).then_some(d)
    }
    fn supports_split_sum(&self, _: usize, _: DType, _: bool) -> bool {
        self.allow_split
    }
    fn sum_send(&mut self, op: SplitSum) -> Result<bool, RunError> {
        self.push("sum_send", op.from);
        Ok(true)
    }
    fn sum_wait(&mut self, op: SplitSum) -> Result<bool, RunError> {
        self.push("sum_wait", op.from);
        Ok(true)
    }
    fn sum_wait_add_norm(&mut self, a: AddNorm) -> Result<bool, RunError> {
        if !self.allow_norm {
            return Ok(false);
        }
        let kind = ["sum_wait_norm", "sum_wait_norm1"][usize::from(a.plus_one)];
        self.push(kind, a.from);
        Ok(true)
    }
}

#[test]
fn split_phase_overlap() {
    use tessera_lower::form::BF16_FORM;
    use tessera_lower::kernels::AllReduce;
    use tessera_steps::hazard::COMM_LANE;

    let (_guard, ctx) = lanes_ctx();
    let bf = |buf, len| Slot {
        form: BF16_FORM,
        ..Slot::floats(buf, len)
    };
    let n = 4 * 3584;
    let q = [0, 1, 2, 3, 4, 5, 6, 7, 8].map(|i| bf(i, if i == 3 { 3584 } else { n }));
    let (len, wire, bf16) = (n, DType::Bf16, true);
    let ar_k = || KernelRef::new(AllReduce { len, wire, bf16 });
    let norm = |name| KernelRef::new(NormLaunch(name, 4, 3584, 1e-5f32.to_bits()));
    let ol = |s| KernelRef::new(OneLaunch(s));
    // MoE diamond: routed, AR, shared, norm, up+add, final AR.
    let steps = |name| {
        vec![
            step_of(0, ol("routed"), vec![q[0]], q[1]),
            step_of(COMM_LANE, ar_k(), vec![q[1]], q[2]),
            step_of(0, ol("sh_gate"), vec![q[0]], q[4]),
            step_of(0, ol("sh_down"), vec![q[4]], q[5]),
            step_of(0, norm(name), vec![q[2], q[3]], q[6]),
            step_of(0, ol("up_add"), vec![q[6], q[5]], q[7]),
            step_of(0, ar_k(), vec![q[7]], q[8]),
        ]
    };
    let ds = tessera_run::DirectStage {
        base: 0x9000_0000,
        stride: 256 << 10,
        slots: 3,
        max_bytes: 256 << 10,
    };
    let run_split = |name, allow_split, direct| {
        let plan = make_plan(vec![n * 2; 9], steps(name));
        let r = Runner::<TinyDevice>::new(plan, &Settings::default()).unwrap();
        let mut sum = SplitMockSum {
            ctx,
            allow_split,
            allow_norm: true,
            direct,
            events: Vec::new(),
        };
        arm(ctx, 0, 0);
        r.launch_all(0..7, Some(&mut sum), false)
            .map_err(tessera_run::rank::Capture::into_error)
            .unwrap();
        sum
    };
    // Split + fused routed_norm + direct_stage: zero lane-1 launches, norm skipped.
    let sum = run_split("block_norm", true, Some(ds));
    assert_eq!(
        sum.events,
        vec![
            ("sum_send", 0, ds.base),
            ("sum_wait_norm", 0, ds.base),
            ("sum_bf16", 0, ds.base + 2 * ds.stride),
        ]
    );
    let ev = ctx.state().events.clone();
    let mut ok = ev.iter().filter(|e| e.starts_with("la"));
    assert!(ok.all(|e| e.ends_with(":0")));
    assert_eq!(ev.iter().filter(|e| e.starts_with("launch:")).count(), 4);

    // Split disabled: falls back to monolithic COMM_LANE AR.
    let sum3 = run_split("block_norm", false, None);
    let kinds3: Vec<_> = sum3.events.iter().map(|&(k, l, _)| (k, l)).collect();
    assert_eq!(kinds3, vec![("sum_bf16", COMM_LANE), ("sum_bf16", 0)]);
    // Norm kernel name picks unit-offset semantics.
    let sum1 = run_split("block_norm1", true, Some(ds));
    assert_eq!(sum1.events.len(), 3);
    assert_eq!(sum1.events[1], ("sum_wait_norm1", 0, ds.base));

    // Cross-lane AR after a split window waits on join.
    let s = |b| bf(b, n);
    let ordered = [
        step_of(0, KernelRef::new(OneLaunch("p")), vec![s(0)], s(1)),
        step_of(COMM_LANE, ar_k(), vec![s(1)], s(2)),
        step_of(0, KernelRef::new(OneLaunch("sh")), vec![s(0)], s(3)),
        step_of(0, KernelRef::new(OneLaunch("j")), vec![s(2), s(3)], s(4)),
        step_of(COMM_LANE, ar_k(), vec![s(4)], s(5)),
    ];
    let refs: Vec<&Step> = ordered.iter().collect();
    let lanes = [0, 0, 0, 0, COMM_LANE];
    let wait_of = [None, None, None, Some(1), None];
    let sync = crate::lanes::LaneSync::plan_with(&refs, &lanes, &wait_of, false);
    assert!(sync.records[1].is_none());
    let join_ev = sync.records[3].expect("join records wait event");
    assert!(sync.waits[4].contains(&join_ev));
}

#[test]
fn stage_upload_download() {
    let ctx: &'static TinyDevice = Box::leak(Box::new(TinyDevice::open().unwrap()));
    ctx.state().lanes = true;
    let dst = ctx.alloc(MIN_STAGE_BYTES).unwrap();
    let mut stage = IoStage::new(ctx);
    let data = vec![42u8; MIN_STAGE_BYTES];
    assert!(!stage.upload(dst, &[1u8; 64]).unwrap());
    assert_eq!(ctx.state().pins, 0);

    assert!(stage.upload(dst, &data).unwrap());
    assert!(stage.has_pending());
    assert_eq!(ctx.state().pins, 1);
    stage.drain().unwrap();
    assert!(!stage.has_pending());
    assert_eq!(ctx.state().observed, std::slice::from_ref(&data));

    // Steady-state reuse does not re-pin. Drop drains before unpin.
    assert!(stage.upload(dst, &data).unwrap());
    assert_eq!(ctx.state().pins, 1);
    drop(stage);
    assert_eq!(ctx.state().unpins, 1);
    assert!(ctx.state().pinned.is_empty());

    // Unified device bypasses staging completely.
    ctx.state().unified = true;
    let mut uni = IoStage::new(ctx);
    assert!(!uni.upload(dst, &data).unwrap());
    assert_eq!(ctx.state().pins, 1);
}

fn kn_plan() -> (Plan, Slot) {
    let form = tessera_lower::form::named("mxfp4").unwrap();
    let (dims, shape) = tessera_steps::pack_shape(&[4, 768, 1024], 4 * 768 * 1024);
    let w = Slot {
        buffer: 1,
        offset: 512,
        len: 4 * 768 * 1024,
        form,
        dims,
        shape,
    };
    let k = KernelRef::new(OneLaunch("kn"));
    let s = step_of(0, k, vec![w, w], Slot::floats(2, 768));
    let plan = Plan {
        steps: vec![s],
        buffers: vec![64, w.start() + w.bytes(), 768 * 4],
        zones: vec![0; 3],
        ..Default::default()
    };
    (plan, w)
}

#[test]
fn mx4_kn_cache() {
    let (_guard, ctx) = lanes_ctx();
    let (plan, w) = kn_plan();
    let mut c = crate::mx4_kn::Mx4KnCache::<TinyDevice>::default();
    c.bind_plan(&plan);
    assert!(c.ensure(ctx, |_| 0x2000, |_| 64, || Ok(())).is_err());
    assert!(c.ensure(ctx, |_| 0x2000, |_| w.bytes(), || Ok(())).unwrap());
    assert!(!c.ensure(ctx, |_| 0x2000, |_| w.bytes(), || Ok(())).unwrap());
    assert_eq!(launches(ctx), 1);
    assert_ne!(c.ptr(0x2000, w), 0);
    assert_eq!(c.bytes(), w.bytes() as u64);
    assert!(c.ensure(ctx, |_| 0x2000, |_| 64, || Ok(())).is_err());
    assert_eq!(c.take_overlapping(0x2040, 64).len(), 1);
    assert_eq!(c.ptr(0x2000, w), 0);
    assert_eq!(c.bytes(), 0);
    let mut r = Runner::<TinyDevice>::new(plan, &Settings::default()).unwrap();
    arm(ctx, 0, 0);
    r.base.budget = Some(r.base.held.total());
    assert!(matches!(
        r.ensure_mx4_kn(None),
        Err(RunError::OverBudget { .. })
    ));
    assert_eq!(r.mx4_kn.bytes(), 0);
    r.base.budget = None;
    r.ensure_mx4_kn(None).unwrap();
    r.trim_mx4_kn(&mut None).unwrap();
    assert_eq!(r.mx4_kn.bytes(), w.bytes() as u64);
    r.mx4_kn.bind_plan(&Plan::default());
    r.trim_caches_with(None, CacheTrim::Partial).unwrap();
    assert_eq!(r.mx4_kn.bytes(), w.bytes() as u64);
    arm(ctx, 0, usize::MAX);
    assert!(r.trim_mx4_kn(&mut None).is_err());
    assert_eq!(r.mx4_kn.bytes(), w.bytes() as u64);
    arm(ctx, 0, 0);
    r.trim_caches_with(None, CacheTrim::Full).unwrap();
    assert_eq!(r.mx4_kn.bytes(), 0);
}

fn kn_runner() -> Runner<TinyDevice> {
    let mut r = Runner::<TinyDevice>::new(kn_plan().0, &Settings::default()).unwrap();
    arm(r.ctx, 0, 0);
    r.ensure_mx4_kn(None).unwrap();
    assert!(r.mx4_kn.bytes() > 0);
    r
}

#[test]
fn mx4_kn_bind_budget() {
    // Alloc retry, then a rounded weight, under a tight budget.
    for fail_alloc in [true, false] {
        let _guard = lanes_ctx();
        let mut r = kn_runner();
        tap_seed(&mut r);
        // A two-byte weight needs a four-byte minimum physical allocation.
        let mut slot = Slot::floats(0, 1);
        slot.form = tessera_lower::form::BF16_FORM;
        let mut next = Plan::default();
        (next.buffers, next.zones, next.weights) = (vec![2], vec![0], vec![weight0(slot)]);
        let estimated = r.base.held.plan_bytes(&next, |_, _| None);
        let mx4 = r.mx4_kn.bytes();
        let budget = estimated + r.base.stage + r.tap_stage.alloc_bytes() + mx4;
        r.base.budget = Some(budget);
        r.ctx.state().fail_alloc = fail_alloc;
        r.replan(&next).unwrap();
        assert!(!r.ctx.state().fail_alloc);
        assert_eq!(r.base.held.total(), estimated);
        // Retry reclaims MX4 after failed alloc.
        assert_eq!(r.mx4_kn.bytes(), if fail_alloc { 0 } else { mx4 });
        assert_eq!(r.tap_stage.alloc_bytes(), 4096);
    }
}

fn tap_seed(r: &mut Runner<TinyDevice>) {
    use tessera_run::{TapStageOp, TapStageOut};
    let alloc_op = TapStageOp::Alloc { slot: 0, bytes: 8 };
    let alloc = r.tap_stage(alloc_op).unwrap();
    let TapStageOut::Addr { epoch, .. } = alloc else {
        panic!("tap not allocated");
    };
    r.tap_stage(TapStageOp::Write {
        slot: 0,
        epoch,
        dst_off: 0,
        src: &[7],
    })
    .unwrap();
}
#[test]
fn mx4_kn_cache_dirty() {
    let _guard = lanes_ctx();
    let mut r = kn_runner();
    let mut next = Plan::default();
    (next.buffers, next.zones) = (vec![8192], vec![0]);
    let bytes = r.mx4_kn.bytes();
    arm(r.ctx, 0, usize::MAX);
    assert!(r.replan(&next).is_err());
    assert!(r.dirty);
    assert_eq!(r.base.held.bound_indices().len(), 1);
    assert!(r.has_idle_kn());
    assert!(r.trim_caches().is_err());
    assert_eq!(r.mx4_kn.bytes(), bytes);
    arm(r.ctx, 0, 0);
    r.trim_caches().unwrap();
    assert_eq!(r.mx4_kn.bytes(), 0);
}

/// Plan with one pageable weight and extra scratch.
fn page_plan(id: u64, stride: usize, extra: usize) -> Plan {
    expert_plan(id, 8, stride, extra)
}

/// Plan with `experts` pageable experts and extra scratch.
fn expert_plan(id: u64, experts: u32, stride: usize, extra: usize) -> Plan {
    let len = 2 * experts as usize * stride;
    let weight = Slot {
        buffer: 0,
        offset: 0,
        len,
        form: tessera_lower::form::named("trellis_k4").unwrap(),
        dims: 3,
        shape: [experts, 128, (stride / 64) as u32, 0],
    };
    let out = Slot::floats(if extra > 0 { 2 } else { 1 }, 16);
    let b = weight.bytes();
    let buffers = if extra > 0 {
        vec![b, extra, 64]
    } else {
        vec![b, 64]
    };
    let step = step_of(0, KernelRef::new(OneLaunch("step")), vec![weight], out);
    let mut plan = make_plan(buffers, vec![step]);
    plan.id = id;
    plan.weights.push(weight0(weight));
    plan
}
fn stream_settings(memory: u64, staging: bool) -> Settings {
    let mut s = Settings::default();
    (s.memory, s.weight_streaming, s.weight_staging) = (Memory::Bytes(memory), true, staging);
    s
}
#[test]
fn validate_plan_paged() {
    let (_guard, _ctx) = lock_ctx();
    let plan = page_plan(Plan::fresh(), 1024, 0);
    let r = Runner::<TinyDevice>::new(plan.clone(), &stream_settings(4096, false)).unwrap();
    assert!(r.pager.is_some());
    let (vram, held) = (r.pager.as_ref().unwrap().vram_bytes(), r.base.held.total());
    let mut raw = plan.clone();
    raw.id = Plan::fresh();
    r.validate_plan(&raw).unwrap();
    let scratch = page_plan(Plan::fresh(), 1024, 2000);
    r.validate_plan(&scratch).unwrap();
    let big = page_plan(Plan::fresh(), 8192, 8192);
    let raw_sum: u64 = big.buffers.iter().map(|&b| b as u64).sum();
    let err = r.validate_plan(&big).unwrap_err();
    let RunError::OverBudget { planned, budget } = err else {
        panic!("expected over budget, got {err:?}");
    };
    assert_eq!(budget, 4096);
    assert!(planned < raw_sum, "{planned} >= {raw_sum}");
    let p = r.pager.as_ref().unwrap();
    assert_eq!((p.vram_bytes(), r.base.held.total()), (vram, held));
    assert_eq!(p.cached_size(raw.id), None);
    assert_eq!(p.cached_size(scratch.id), None);
    assert_eq!(p.cached_size(big.id), None);
}
fn small_runner(memory: u64) -> Runner<TinyDevice> {
    let plan = make_plan(vec![64], Vec::new());
    Runner::<TinyDevice>::new(plan, &stream_settings(memory, false)).unwrap()
}
fn check_one(res: Result<(), RunError>, fits: bool) {
    match res {
        Ok(()) => assert!(fits),
        Err(RunError::OverBudget { .. }) => assert!(!fits),
        Err(e) => panic!("unexpected {e:?}"),
    }
}
fn check_parity(r: &mut Runner<TinyDevice>, plan: &Plan, fits: bool) {
    check_one(r.validate_plan(plan), fits);
    check_one(r.replan(plan), fits);
}
fn fixed_runner(budget: u64) -> Runner<TinyDevice> {
    let settings = stream_settings(16400, true);
    let mut r = Runner::new(expert_plan(Plan::fresh(), 16, 1024, 0), &settings).unwrap();
    let fixed = r.pager.as_ref().unwrap().fixed_vram_bytes();
    assert!(fixed > 64, "expected a non-empty staging ring");
    let p = r.pager.as_mut().unwrap();
    p.fit_need(r.ctx, 0, fixed + 512).unwrap();
    assert_eq!(p.vram_bytes(), fixed);
    r.base.budget = Some(budget);
    r
}
#[test]
fn validate_plan_parity() {
    let (_guard, _ctx) = lock_ctx();
    let mut r = small_runner(8192);
    assert!(r.stash_spans(&[(0, 0, 1)]).unwrap().is_some());
    let paged = page_plan(Plan::fresh(), 1024, 3584);
    check_parity(&mut r, &paged, false);
    r.clear_stash();
    check_parity(&mut r, &paged, true);
    drop(r);
    let mut slot = Slot::floats(1, 1);
    slot.buffer = 1;
    slot.form = tessera_lower::form::BF16_FORM;
    let mut tap = Plan::default();
    (tap.buffers, tap.zones, tap.weights) = (vec![64, 2], vec![0, 0], vec![weight0(slot)]);
    for (memory, fits) in [(4164, true), (4163, false)] {
        let mut r = small_runner(memory);
        tap_seed(&mut r);
        check_parity(&mut r, &tap, fits);
        if fits {
            assert_eq!(r.base.held.total() + r.tap_stage.alloc_bytes(), 4164);
        }
    }
    let next = expert_plan(Plan::fresh(), 16, 1024, 0);
    let probe = fixed_runner(0);
    let p = probe.pager.as_ref().unwrap();
    let rewritten = p.rewrite_layout(&next);
    let split = probe.base.held.split_var_weights(&rewritten, false);
    let sized = |w, part| p.slot_bytes(w, part);
    let reused = probe.base.held.reuse_weights(split.as_ref(), sized);
    let expanded = probe.base.held.plan_bytes(reused.as_ref(), sized);
    let pre = expanded - probe.base.held.scratch_reclaimable(reused.as_ref());
    let stage = (tessera_run::run::stage_bytes(reused.as_ref()) as u64).max(probe.base.stage);
    let fixed = pre + p.fixed_vram_bytes() + stage;
    drop(probe);
    for (budget, fits) in [(fixed, true), (fixed - 1, false)] {
        let mut r = fixed_runner(budget);
        let snap = |r: &Runner<TinyDevice>| {
            let p = r.pager.as_ref().unwrap();
            (r.base.held.total(), p.vram_bytes(), p.cached_size(next.id))
        };
        let before = snap(&r);
        check_one(r.validate_plan(&next), fits);
        assert_eq!(snap(&r), before);
        check_one(r.replan(&next), fits);
        if fits {
            assert_eq!(snap(&r).1, before.1);
            assert_eq!(r.base.held.total() + before.1, fixed);
        }
    }
}
#[test]
fn rank_io_kv_pause() {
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
