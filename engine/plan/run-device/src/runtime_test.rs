//! Occupancy attrs, scoped GraphKeys, targeted invalidation, overrides, caching and marks.

use crate::testing::{device, host};
use crate::tiny_test::{
    CountTransport, MockSum, SumLog, TinyDevice, graphed, kept_info, lock_ctx, make_plan,
    open_runner, open_runner_with, rank_on, settings, step_of,
};
use std::collections::VecDeque;
use std::marker::PhantomData;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use tessera_engine_settings::ByBackend;
use tessera_gpukit::device::KernelAttrs;
use tessera_graph::DimName::{self, Context};
use tessera_kv::Move;
use tessera_lower::ir::Body;
use tessera_lower::kernels::AllReduce;
use tessera_lower::{
    Arg, COMMIT, Extent, KeptInfo, Kernel, KernelRef, Launch as Call, Needs, Plan, Resident, Shape,
    Slot, Source, Step,
};
use tessera_mem::DType;
use tessera_run::{
    Backed, Error as RunError, Grid, HostPool, Item, KeptDesc, Layout, Outcome, Profile, Rank, Run,
    sizer,
};
#[derive(Debug, Default)]
struct FixedKernel {
    name: &'static str,
    entry: &'static str,
    source: &'static str,
    across: usize,
    threads: usize,
    dyn_shared: usize,
    resident: Option<Resident>,
    dim: Option<DimName>,
    made: bool,
}
impl Kernel for FixedKernel {
    fn name(&self) -> &'static str {
        self.name
    }
    fn source(&self) -> Source {
        if self.made {
            return Source::Made(Body {
                entry: self.entry.into(),
                params: vec![],
                stmts: vec![],
                ret: None,
                helpers: vec![],
                lanes: 0,
            });
        }
        Source::Fixed {
            text: ByBackend::from_fn(|_| self.source),
            entry: self.entry,
        }
    }
    fn launches(&self, step: &Step) -> Vec<Call> {
        let mut args = vec![step.read(0), step.out()];
        if let Some(name) = self.dim {
            let ext = Extent::Dim {
                name,
                mul: 1,
                add: 0,
                most: 64,
            };
            args.push(Arg::size(ext));
        }
        vec![Call {
            args,
            shape: Shape::grid((self.across, 1), self.threads),
        }]
    }
    fn needs(&self) -> Needs {
        Needs {
            dynamic_shared: self.dyn_shared,
            ..Needs::text()
        }
    }
    fn resident(&self) -> Option<Resident> {
        self.resident.clone()
    }
}
type ReplacedLog = Arc<Mutex<Vec<(String, Option<String>)>>>;
#[derive(Default)]
struct NoopGrid {
    launches: Arc<Mutex<usize>>,
    replaced: ReplacedLog,
}
impl Grid for NoopGrid {
    fn open(&mut self, _: &KernelRef, _: Layout) -> Result<(), RunError> {
        Ok(())
    }
    fn launch(
        &mut self,
        _: &KernelRef,
        _: &[Item],
        _: &[KeptDesc],
        _: &[u32],
    ) -> Result<(), RunError> {
        *self.launches.lock().unwrap() += 1;
        Ok(())
    }
    fn replace(&mut self, entry: &str, source: Option<String>) {
        self.replaced.lock().unwrap().push((entry.into(), source));
    }
}
fn take_events(ctx: &TinyDevice) -> Vec<String> {
    std::mem::take(&mut ctx.state().events)
}
fn make_step(kernel: FixedKernel, buf: u32, len: usize) -> Step {
    let s = Slot::floats(buf, len);
    step_of(0, KernelRef::new(kernel), vec![s], s)
}
fn plain_kernel(name: &'static str, entry: &'static str, dim: Option<DimName>) -> FixedKernel {
    let source = "__global__ void plain_k() {}";
    FixedKernel {
        name,
        entry,
        source,
        across: 1,
        threads: 128,
        dim,
        ..Default::default()
    }
}
fn made_plan(bytes: usize, name: &'static str, entry: &'static str) -> Plan {
    let k = FixedKernel {
        made: true,
        ..plain_kernel(name, entry, None)
    };
    make_plan(vec![bytes], vec![make_step(k, 0, 16)])
}
fn one_plan(bytes: usize, name: &'static str, entry: &'static str) -> Plan {
    let st = make_step(plain_kernel(name, entry, None), 0, 16);
    make_plan(vec![bytes], vec![st])
}
fn scratch_dir(tag: &str) -> PathBuf {
    let dir = tessera_testkit::scratch(&format!("{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}
type PauseFaults = Arc<Mutex<VecDeque<bool>>>;
fn open_rank(
    ctx: &'static TinyDevice,
    plan: Plan,
    kernels: Option<PathBuf>,
) -> (Rank<CountTransport>, Arc<Mutex<SumLog>>, PauseFaults) {
    let (sum, log, _) = MockSum::new(ctx, true, true);
    let fails = sum.fail_pause.clone();
    (rank_on(plan, kernels, Some(Box::new(sum))).0, log, fails)
}
fn ranked_kernel(buffers: Vec<usize>, k: FixedKernel) -> Plan {
    let ar = KernelRef::new(AllReduce {
        len: 16,
        wire: DType::F32,
        bf16: false,
    });
    let s1 = step_of(1, ar, vec![Slot::floats(0, 16)], Slot::floats(1, 16));
    let mut plan = make_plan(buffers, vec![make_step(k, 0, 16), s1]);
    (plan.rank, plan.ranks) = (0, 2);
    plan
}
fn ranked_plan(buffers: Vec<usize>, entry: &'static str) -> Plan {
    ranked_kernel(buffers, plain_kernel("ov", entry, None))
}
fn ranked_made(buffers: Vec<usize>, entry: &'static str) -> Plan {
    let k = FixedKernel {
        made: true,
        ..plain_kernel("rm", entry, None)
    };
    ranked_kernel(buffers, k)
}
#[test]
fn attrs_use_shared() {
    let (_g, ctx) = lock_ctx();
    let mut dyn_k = plain_kernel("dyn_smem", "dyn_smem_k", None);
    (dyn_k.threads, dyn_k.dyn_shared) = (256, 49_152);
    let mut res_k = plain_kernel("res_smem", "res_smem_k", None);
    res_k.threads = 64;
    let res = Resident {
        threads: 128,
        shared: 16_384,
        scratch: 0,
        lanes: vec![],
    };
    res_k.resident = Some(res);
    let steps = vec![make_step(dyn_k, 0, 16), make_step(res_k, 0, 16)];
    let mut runner = open_runner(make_plan(vec![64], steps), false);
    assert_eq!(ctx.state().attr_calls, [(256, 49_152), (128, 16_384)]);
    runner.persist(Box::new(NoopGrid::default())).unwrap();
    runner.profiling(true);
    runner.submit(0..2).unwrap();
    let prof = runner.take_profile().unwrap();
    for (k, shared_bytes, ctas_per_sm) in [
        ("dyn_smem [dyn_smem_k | test]", 1024 + 49_152, 1),
        ("res_smem [res_smem_k | test]", 1024 + 16_384, 5),
    ] {
        let want = KernelAttrs {
            regs: 32,
            local_bytes: 0,
            shared_bytes,
            ctas_per_sm,
        };
        assert_eq!(prof.spent[k].attrs, Some(want));
    }
}
#[test]
fn commit_keeps_graph() {
    let (_g, ctx) = lock_ctx();
    let fwd = make_step(plain_kernel("fwd", "fwd_k", Some(Context)), 0, 16);
    let cmt = make_step(plain_kernel("cmt", "cmt_k", Some(COMMIT)), 0, 16);
    let mut r = open_runner(make_plan(vec![64], vec![fwd, cmt]), true);
    r.bind(Context, 16);
    for c in 1..=8 {
        r.bind(COMMIT, c);
        r.submit(0..1).unwrap();
    }
    assert_eq!((ctx.counts().3, ctx.counts().4), (1, 8));
    for c in [32, 16] {
        r.bind(Context, c);
        r.submit(0..1).unwrap();
    }
    assert_eq!((ctx.counts().3, ctx.counts().4), (2, 10));
    for c in [1, 2, 1] {
        r.bind(COMMIT, c);
        r.submit(1..2).unwrap();
    }
    assert_eq!((ctx.counts().3, ctx.counts().4), (4, 13));
}
#[test]
fn cold_plan_timers() {
    let (_g, _ctx) = lock_ctx();
    let mut r = open_runner(one_plan(64, "a", "a_k"), true);
    r.profiling(true);
    r.replan(&one_plan(65_536, "b", "b_k")).unwrap();
    r.submit(0..1).unwrap();
    let cold = r.take_profile().unwrap();
    r.submit(0..1).unwrap();
    let warm = r.take_profile().unwrap();
    for key in ["plan: alloc", "plan: compile", "plan: capture"] {
        assert!(cold.spent[key].count == 1 && !warm.spent.contains_key(key));
    }
}
#[test]
fn prebuild_skips_compile() {
    let (_g, ctx) = lock_ctx();
    let mut r = open_runner(made_plan(64, "a", "pre_a"), true);
    let (pb, pc) = (made_plan(64, "b", "pre_b"), made_plan(64, "c", "pre_c"));
    let plans = [&pb, &pc, &pb];
    let mut jobs = vec![];
    for p in plans {
        r.gather(p, &mut jobs);
    }
    let before = ctx.counts().2;
    r.build(jobs).unwrap();
    // A kernel two plans share builds once.
    assert_eq!(ctx.counts().2, before + 2);
    for p in plans {
        r.replan(p).unwrap();
    }
    assert_eq!(ctx.counts().2, before + 2);
}
fn pos(events: &[String], needle: &str) -> usize {
    let f = |e: &String| e == needle || e.starts_with(needle);
    events
        .iter()
        .position(f)
        .unwrap_or_else(|| panic!("missing `{needle}` in {events:?}"))
}
fn assert_retained(ev: &[String]) {
    let ps = ["drop_graph:", "free:", "drop_module:"];
    assert!(!ev.iter().any(|e| ps.iter().any(|p| e.starts_with(p))));
}
fn assert_retired_order(ev: &[String], ptr: u64) {
    let (d, f) = (pos(ev, "drop_graph:"), pos(ev, &format!("free:{ptr:#x}")));
    assert!(pos(ev, "finish_ok") < d && d < f);
}
fn assert_dirty(r: &mut dyn Run, slot: Slot, data: &tessera_mem::Tensor) {
    assert!(r.address(slot).is_none() && matches!(r.read(slot), Err(RunError::Inconsistent)));
    assert!(matches!(
        r.write(slot, data.view()),
        Err(RunError::Inconsistent)
    ));
}
#[test]
fn retire_pause_error() {
    let (_g, ctx) = lock_ctx();
    let (p1, p2) = (
        ranked_plan(vec![64, 64], "rp_k"),
        ranked_plan(vec![65_536, 64], "rp_k"),
    );
    let (mut rank, _, fails) = open_rank(ctx, p1, None);
    rank.submit(0..2).unwrap();
    let old0 = rank.address(Slot::floats(0, 16)).unwrap();
    take_events(ctx);
    // First pause succeeds, then retire pause fails.
    fails.lock().unwrap().extend([false, true]);
    assert!(rank.replan(&p2).is_err());
    let ev = take_events(ctx);
    assert!(ev.iter().any(|e| e == "pause_err") && ctx.state().mem.contains_key(&old0));
    assert_retained(&ev);
    assert!(matches!(rank.submit(0..2), Err(RunError::Inconsistent)));
    let data = tessera_mem::Tensor::f32(vec![16], vec![2.5; 16]);
    let s0 = Slot::floats(0, 16);
    assert_dirty(&mut rank, s0, &data);
    // Retry replan once pause recovers.
    rank.replan(&p2).unwrap();
    let ev = take_events(ctx);
    assert!(pos(&ev, "pause_ok") < pos(&ev, "finish_ok") && !ctx.state().mem.contains_key(&old0));
    assert_retired_order(&ev, old0);
    rank.write(s0, data.view()).unwrap();
    assert_eq!(rank.read(s0).unwrap().floats().unwrap(), &[2.5; 16]);
    rank.submit(0..2).unwrap();
}
#[test]
fn override_pause_retry() {
    let (_g, ctx) = lock_ctx();
    let dir = scratch_dir("pause-retry");
    let (mut rank, log, fails) =
        open_rank(ctx, ranked_plan(vec![64, 64], "pr_k"), Some(dir.clone()));
    rank.submit(0..2).unwrap();
    let (_, _, c0, cap0, _) = ctx.counts();
    let cc = || (ctx.counts().2, ctx.counts().3);
    let runs = || {
        let l = log.lock().unwrap();
        (l.starts, l.stops)
    };
    // Edit file, fail pause once, retry without touching disk.
    let file = dir.join("pr_k.cu");
    std::fs::write(&file, "__global__ void pr_k() { /* edit */ }").unwrap();
    fails.lock().unwrap().push_back(true);
    assert!(rank.submit(0..2).is_err() && cc() == (c0, cap0));
    rank.submit(0..2).unwrap();
    assert_eq!((cc(), runs()), ((c0 + 1, cap0 + 1), (2, 1)));
    // Remove file, fail pause once, retry without touching disk.
    std::fs::remove_file(&file).unwrap();
    fails.lock().unwrap().push_back(true);
    assert!(rank.submit(0..2).is_err() && cc().1 == cap0 + 1);
    rank.submit(0..2).unwrap();
    assert_eq!((cc().1, runs()), (cap0 + 2, (3, 2)));
    drop(rank);
    let _ = std::fs::remove_dir_all(&dir);
}
#[test]
fn sizer_guard_order() {
    trait NotSend {
        const IS_SEND: bool = false;
    }
    struct Check<T: ?Sized>(PhantomData<T>);
    impl<T: ?Sized> NotSend for Check<T> {}
    impl<T: Send + ?Sized> Check<T> {
        const IS_SEND: bool = true;
    }
    const { assert!(!Check::<sizer::SizerGuard>::IS_SEND && Check::<sizer::Scope>::IS_SEND) };
    // Out-of-order drop: dropping outer never clobbers or resurrects.
    let (outer, inner) = (sizer::sizing(), sizer::sizing());
    assert!(tessera_run::open(one_plan(2048, "s", "s_k"), &host()).is_ok());
    assert!(inner.sized().scratch >= 2048 && outer.sized().scratch == 0);
    drop(outer);
    assert!(sizer::counting() && tessera_run::open(one_plan(4096, "s", "s_k"), &host()).is_ok());
    assert!(inner.sized().scratch >= 4096);
    drop(inner);
    assert!(!sizer::counting());
}
#[test]
fn drop_retains_unquiesced() {
    let (_g, ctx) = lock_ctx();
    let live_mod = |id| ctx.state().modules.contains(&id);
    // Failed finish retains active, cached-plan, and buffer owners.
    let mut r = open_runner(made_plan(64, "d0", "d0_k"), true);
    let m0 = ctx.state().next_mod;
    r.submit(0..1).unwrap();
    r.replan(&made_plan(64, "d1", "d1_k")).unwrap();
    let m1 = ctx.state().next_mod;
    r.submit(0..1).unwrap();
    let old0 = r.address(Slot::floats(0, 16)).unwrap();
    take_events(ctx);
    ctx.state().fail_finish = 2;
    assert!(r.replan(&made_plan(65_536, "d1", "d1_k")).is_err());
    drop(r);
    let ev = take_events(ctx);
    let n_err = ev.iter().filter(|e| *e == "finish_err").count();
    assert!(n_err == 2 && ctx.state().mem.contains_key(&old0));
    assert_retained(&ev);
    assert!(live_mod(m0) && live_mod(m1));
    // Failed rank pause retains planned and override modules.
    let dir = scratch_dir("drop-retain");
    let (mut rank, _, fails) = open_rank(ctx, ranked_made(vec![64, 64], "dp_k"), Some(dir.clone()));
    let rm0 = ctx.state().next_mod;
    std::fs::write(dir.join("dp_k.cu"), "__global__ void dp_k() { /* ov */ }").unwrap();
    rank.submit(0..2).unwrap();
    let ov_mod = ctx.state().next_mod;
    assert_ne!(rm0, ov_mod);
    let r_old = rank.address(Slot::floats(0, 16)).unwrap();
    take_events(ctx);
    fails.lock().unwrap().extend([false, true, true]);
    assert!(rank.replan(&ranked_made(vec![65_536, 64], "dp_k")).is_err());
    drop(rank);
    let ev = take_events(ctx);
    let n_err = ev.iter().filter(|e| *e == "pause_err").count();
    assert!(n_err == 2 && ctx.state().mem.contains_key(&r_old));
    assert_retained(&ev);
    assert!(live_mod(rm0) && live_mod(ov_mod));
    let _ = std::fs::remove_dir_all(&dir);
}
#[test]
fn launch_override_dispatch_resident() {
    let (_g, ctx) = lock_ctx();
    let dir = scratch_dir("overrides-dispatch");
    std::fs::create_dir_all(&dir).unwrap();
    let disp = FixedKernel {
        across: 2,
        threads: 32,
        ..plain_kernel("disp_k", "disp_k", None)
    };
    let p = make_plan(vec![64], vec![make_step(disp, 0, 16)]);
    let mut runner = open_runner_with(p, false, Some(dir.clone()));
    ctx.state().launched.clear();
    runner.submit(0..1).unwrap();
    assert_eq!(ctx.state().launched, [(2, 1, 32, 0)]);
    let cfg = "threads = 64\ndynamic_shared = 2048\nnvrtc_flags = [\"-DMY_OPT=1\"]\n";
    std::fs::write(dir.join("disp_k.launch.toml"), cfg).unwrap();
    ctx.state().compiled.clear();
    ctx.state().attr_calls.clear();
    ctx.state().launched.clear();
    let reloads = runner.refresh().unwrap();
    assert!(reloads.len() == 1 && reloads[0].outcome == Outcome::Loaded);
    let want = ("disp_k".into(), vec!["-DMY_OPT=1".into()], false);
    assert!(ctx.state().compiled.contains(&want));
    assert_eq!(ctx.state().attr_calls.last(), Some(&(64, 2048)));
    runner.submit(0..1).unwrap();
    assert_eq!(ctx.state().launched, [(2, 1, 64, 2048)]);
    // Resident step rejects launch.toml and reloads source via Grid.
    let rdir = dir.join("res");
    std::fs::create_dir_all(&rdir).unwrap();
    let res = FixedKernel {
        resident: Some(Resident {
            threads: 128,
            shared: 1024,
            scratch: 0,
            lanes: vec![],
        }),
        ..plain_kernel("res_k", "res_k", None)
    };
    let p = make_plan(vec![64], vec![make_step(res, 0, 16)]);
    let mut rr = open_runner_with(p, false, Some(rdir.clone()));
    let grid = NoopGrid::default();
    let (launches, replaced) = (grid.launches.clone(), grid.replaced.clone());
    rr.persist(Box::new(grid)).unwrap();
    std::fs::write(rdir.join("res_k.launch.toml"), "threads = 64\n").unwrap();
    let rr0 = rr.refresh().unwrap();
    let w = &rr0[0].outcome;
    assert!(rr0.len() == 1 && matches!(w, Outcome::Failed(s) if s.contains("resident")));
    rr.submit(0..1).unwrap();
    assert_eq!(*launches.lock().unwrap(), 1);
    std::fs::remove_file(rdir.join("res_k.launch.toml")).unwrap();
    let v2 = "__global__ void res_k() { /* v2 */ }";
    std::fs::write(rdir.join("res_k.cu"), v2).unwrap();
    assert_eq!(rr.refresh().unwrap()[0].outcome, Outcome::Loaded);
    let hit = |p: &(String, Option<String>)| {
        p.0 == "res_k" && p.1.as_deref().is_some_and(|t| t.contains("v2"))
    };
    assert!(replaced.lock().unwrap().iter().any(hit));
    let _ = std::fs::remove_dir_all(&dir);
}
#[test]
fn profile_collects_step_marks() {
    let (_g, ctx) = lock_ctx();
    ctx.state().use_stamps = true;
    let marked = FixedKernel {
        source: "__global__ void mid_k() { TS_MARK(); TS_MARK(); }",
        ..plain_kernel("mid", "mid_k", None)
    };
    let steps = vec![
        make_step(plain_kernel("pre", "pre_k", None), 0, 16),
        make_step(marked, 0, 16),
        make_step(plain_kernel("post", "post_k", None), 0, 16),
    ];
    let plan = make_plan(vec![64], steps);
    let mut runner = open_runner(plan.clone(), true);
    // Profiling off captures a graph without marked compiles.
    runner.submit(0..3).unwrap();
    assert!((ctx.counts().3, ctx.counts().4) == (1, 1) && ctx.state().marked_launches == 0);
    // Profiling on collects marks and drops zero/collect stamp gaps.
    runner.profiling(true);
    runner.submit(0..3).unwrap();
    runner.submit(0..3).unwrap();
    let prof = runner.take_profile().unwrap();
    let (m1, m2) = (
        prof.spent["mark mid_k: L10-L20"],
        prof.spent["mark mid_k: L20-L35"],
    );
    assert!((m1.count, m2.count) == (2, 2) && (m1.seconds - 6e-6).abs() < 1e-12);
    assert!((m2.seconds - 10e-6).abs() < 1e-12);
    for (i, want) in [(0, 20e-6), (1, 50e-6), (2, 20e-6)] {
        assert!((prof.spent[&Profile::key(&plan.steps[i])].seconds - want).abs() < 1e-12);
    }
    let mc = ctx.state().compiled.iter().filter(|(_, _, m)| *m).count();
    assert!(mc == 1 && ctx.state().marked_launches == 2);
    // Turning profiling off resumes cached graph replay.
    runner.profiling(false);
    runner.submit(0..3).unwrap();
    assert!((ctx.counts().3, ctx.counts().4) == (1, 2) && ctx.state().marked_launches == 2);
}
/// The K and V slots of `kv_runner`.
fn kv_slots() -> [Slot; 2] {
    [0, 1].map(|b| Slot::floats(b, 128))
}
/// A runner keeping K and V with `(sparse, replicated)` flags.
fn kv_runner(flags: [(bool, bool); 2]) -> Box<dyn Run> {
    let info = |(sparse, replicated)| KeptInfo {
        sparse,
        replicated,
        ..kept_info(1, 32, 4, 16)
    };
    let mut plan = make_plan(vec![512, 512], Vec::new());
    let [k, v] = kv_slots();
    (plan.kept, plan.kept_info) = (vec![(0, k), (1, v)], flags.map(info).to_vec());
    device::<TinyDevice>(plan, &settings(None)).unwrap()
}
/// Moves page 0 to host page 1 and back.
fn kv_round_trip(r: &mut dyn Run) {
    assert!(r.move_kv_pages(Move::Demote, &[(0, 1)]).unwrap());
    assert!(r.move_kv_pages(Move::Promote, &[(1, 1)]).unwrap());
}
fn kv_bytes(r: &dyn Run, slot: Slot) -> Vec<u8> {
    let mut got = vec![0u8; 256];
    r.held().download(slot, 256, &mut got).unwrap();
    got
}
#[test]
fn host_kv_opens() {
    let (_guard, _ctx) = lock_ctx();
    let [k, v] = kv_slots();
    let pat: Vec<u8> = (0..256).map(|i| (i % 251) as u8).collect();
    let zero = vec![0u8; 256];
    for (sparse, want_v) in [(false, &pat), (true, &zero)] {
        let mut r = kv_runner([(sparse, false), (false, false)]);
        let pool = r.open_host_kv(2, 16, Backed::Own).unwrap();
        assert_ne!(pool, HostPool::None);
        for s in [k, v] {
            r.held_mut().upload_at(s, 0, &pat).unwrap();
        }
        kv_round_trip(&mut *r);
        assert_eq!(kv_bytes(&*r, k), pat);
        assert_eq!(&kv_bytes(&*r, v), want_v);
    }
}
#[test]
fn host_kv_share_policy() {
    let (_guard, _ctx) = lock_ctx();
    let k = kv_slots()[0];
    let (pat0, pat1) = (vec![0x11u8; 256], vec![0x22u8; 256]);
    // Sharded and mixed plans keep per-rank host KV bytes.
    for flags in [[(false, false); 2], [(false, true), (false, false)]] {
        let (mut r0, mut r1) = (kv_runner(flags), kv_runner(flags));
        assert!(r0.open_host_kv(2, 16, Backed::Lead).unwrap() == HostPool::Own);
        assert!(r1.open_host_kv(2, 16, Backed::Follow("unused")).unwrap() == HostPool::Own);
        for (r, pat) in [(&mut r0, &pat0), (&mut r1, &pat1)] {
            r.held_mut().upload_at(k, 0, pat).unwrap();
            kv_round_trip(&mut **r);
        }
        assert_eq!([&kv_bytes(&*r0, k), &kv_bytes(&*r1, k)], [&pat0, &pat1]);
    }
    #[cfg(target_os = "linux")]
    {
        // Replicated host-pooled caches share one pool across ranks.
        for flags in [[(false, true); 2], [(true, true), (false, false)]] {
            let (mut r0, mut r1) = (kv_runner(flags), kv_runner(flags));
            let HostPool::Shared(offer) = r0.open_host_kv(2, 16, Backed::Lead).unwrap() else {
                panic!("expected shared lead pool");
            };
            let f = r1.open_host_kv(2, 16, Backed::Follow(&offer)).unwrap();
            assert_eq!(f, HostPool::Shared(offer));
            for (r, p) in [(&mut r0, &pat0), (&mut r1, &pat1)] {
                r.held_mut().upload_at(k, 0, p).unwrap();
            }
            for (mv, p) in [(Move::Demote, (0, 1)), (Move::Promote, (1, 1))] {
                assert!(r0.move_kv_pages(mv, &[p]).unwrap() && r1.move_kv_pages(mv, &[p]).unwrap());
            }
            assert_eq!([&kv_bytes(&*r0, k), &kv_bytes(&*r1, k)], [&pat0; 2]);
        }
        // Stashed shared pool is never reused for a sharded plan.
        let mut rep = kv_runner([(false, true); 2]);
        assert!(matches!(
            rep.open_host_kv(2, 16, Backed::Lead).unwrap(),
            HostPool::Shared(_)
        ));
        let mut sharded = kv_runner([(false, false); 2]);
        sharded.stash_host_kv(rep.take_host_kv());
        assert_eq!(
            sharded.open_host_kv(2, 16, Backed::Lead).unwrap(),
            HostPool::Own
        );
    }
}
#[test]
fn mapped_kept_evicts() {
    let (_g, ctx) = lock_ctx();
    ctx.state().mapped = true;
    let plan_of = |id, kept_bytes| {
        let mut plan = ranked_plan(vec![kept_bytes, 64], "mk_k");
        (plan.id, plan.kept) = (id, vec![(0, Slot::floats(0, kept_bytes / 4))]);
        plan
    };
    let (mut rank, _, fails) = open_rank(ctx, plan_of(1, 4096), None);
    let prefix: Vec<u8> = (0..1024).map(|i| (i % 251) as u8).collect();
    let (s1k, s256) = (Slot::floats(0, 1024), Slot::floats(0, 256));
    rank.held_mut().upload_at(s1k, 0, &prefix).unwrap();
    rank.submit(0..1).unwrap();
    let old_ptr = rank.address(s1k).unwrap();
    take_events(ctx);
    // Pause error must keep both graph and kept buffer intact.
    fails.lock().unwrap().push_back(true);
    let small = plan_of(2, 1024);
    assert!(rank.replan(&small).is_err());
    let ev = take_events(ctx);
    assert!(ev.iter().any(|e| e == "pause_err") && ctx.state().mem.contains_key(&old_ptr));
    assert_retained(&ev);
    let ok_ev = |ev: &[String], p| {
        assert!(pos(ev, "pause_ok") < pos(ev, "finish_ok") && !ctx.state().mem.contains_key(&p));
        assert_retired_order(ev, p);
    };
    // Shrink evicts the graph before dropping the old kept buffer.
    rank.replan(&small).unwrap();
    ok_ev(&take_events(ctx), old_ptr);
    let mut got = vec![0u8; prefix.len()];
    rank.held().download(s256, 0, &mut got).unwrap();
    assert_eq!(got, prefix);
    // Growth after a captured graph also evicts before dropping.
    rank.submit(0..1).unwrap();
    let mid_ptr = rank.address(s256).unwrap();
    take_events(ctx);
    rank.replan(&plan_of(3, 8192)).unwrap();
    ok_ev(&take_events(ctx), mid_ptr);
}
#[cfg(target_os = "macos")]
#[test]
fn metal_kept_shrink() {
    use tessera_gpukit::{device::Device, metal::Context};
    const BIG: usize = 32 << 20;
    const SMALL: usize = 4 << 10;
    let src = "kernel void noop(device float* a [[buffer(0)]], device float* b [[buffer(1)]]) {}";
    let kernel = || FixedKernel {
        source: src,
        threads: 1,
        ..plain_kernel("noop", "noop", None)
    };
    let plan_of = |id: u64, kept_bytes: usize| {
        let mut plan = make_plan(vec![kept_bytes, 64], vec![make_step(kernel(), 0, 16)]);
        (plan.id, plan.kept) = (id, vec![(0, Slot::floats(0, kept_bytes / 4))]);
        plan
    };
    let Ok(ctx) = tessera_gpukit::device::cached_context::<Context>() else {
        return;
    };
    let mut runner = device::<Context>(plan_of(101, BIG), &settings(None)).unwrap();
    runner.submit(0..1).unwrap();
    ctx.finish().unwrap();
    let free_big = ctx.free_memory().unwrap();
    runner.replan(&plan_of(102, SMALL)).unwrap();
    ctx.finish().unwrap();
    let free_small = ctx.free_memory().unwrap();
    assert!(
        free_small >= free_big + (BIG - SMALL - (2 << 20)) as u64,
        "expected ~32 MiB freed on Metal kept shrink: before={free_big} after={free_small}"
    );
}
#[test]
fn cold_events_track_phases() {
    let (_g, ctx) = lock_ctx();
    let p1 = ranked_plan(vec![256, 64], "cold_k1");
    let mut p2 = ranked_plan(vec![512, 64], "cold_k2");
    p2.id = 2;
    let (mut rank, _, _) = open_rank(ctx, p1.clone(), None);
    let c0 = rank.cold_events();
    assert!(c0 > 0 && rank.submit(0..1).is_ok());
    let c1 = rank.cold_events();
    assert!(c1 > c0 && rank.submit(0..1).is_ok() && rank.cold_events() == c1);
    assert!(rank.replan(&p2).is_ok());
    let c2 = rank.cold_events();
    assert!(c2 > c1 && rank.submit(0..1).is_ok());
    let c3 = rank.cold_events();
    assert!(c3 > c2 && rank.submit(0..1).is_ok() && rank.cold_events() == c3);
    // Buffer growth keeps cached plan but forces graph recapture.
    assert!(rank.replan(&p1).is_ok() && rank.cold_events() == c3 && rank.submit(0..1).is_ok());
    let c4 = rank.cold_events();
    assert!(c4 > c3);
    // Switching with stable pointers stays completely warm.
    for p in [&p2, &p1] {
        assert!(rank.replan(p).is_ok() && rank.submit(0..1).is_ok());
    }
    assert_eq!(rank.cold_events(), c4);
    rank.note_cold_event();
    assert_eq!(rank.cold_events(), c4 + 1);
}
#[test]
fn pager_runner_coherence() {
    use crate::{device::Runner, paged_test::*};
    use tessera_gpukit::device::Device;
    use tessera_steps::paging::{HEAD, TABLE};
    fn inc<T>(r: Result<T, RunError>) -> bool {
        matches!(r, Err(RunError::Inconsistent))
    }
    let (_g, ctx) = lock_ctx();
    let snap = || {
        let s = ctx.state();
        (s.captures, s.replays, s.queued_uploads, s.downloads)
    };
    let hit = |r: &Runner<TinyDevice>, v: &[u32]| hits(ctx, rd(ctx, rdesc(r, 0) + HEAD as u64), v);
    let staged = || runner(1, true, 800, 2300);
    for n in [1, 2] {
        ctx.reset();
        let mut r = runner(if n == 1 { 2 } else { 1 }, false, 64, 1000);
        r.load_packed(0, &pay(1)).unwrap();
        let d0 = rdesc(&r, 0);
        let p0 = d0.wrapping_add(dl(ctx, d0, 0));
        if n == 1 {
            r.load_packed(1, &pay(50)).unwrap();
            let d1 = rdesc(&r, 1);
            assert!(d0 != d1 && d1.wrapping_add(dl(ctx, d1, 0)) == p0 + 128);
        }
        fail(ctx, false, n);
        assert!(r.load_packed(0, &pay(60)).is_err() && eq(ctx, d0, 1, 1));
        if n == 1 {
            let pg = r.pager.as_ref().unwrap();
            assert!(pg.has_broken() && pg.stale(ctx));
            assert!(ctx.state().events.last().unwrap() == &format!("upload:{p0:#x}:128"));
        }
        assert!(inc(r.submit(0..2)) && inc(r.queue(0..2)) && inc(r.repeat(0, 1)));
        assert!(inc(r.marks(0)) && inc(r.clocked(0..2)) && ctx.state().launched.is_empty());
        r.load_packed(0, &pay(70)).unwrap();
        assert_eq!(r.base.beside, r.pager.as_ref().unwrap().vram_bytes());
        let h0 = hb(ctx, d0);
        assert!(eq(ctx, d0, 1, 70) && eq(ctx, h0, 128, 70));
        if n == 1 {
            let (d1, pg) = (rdesc(&r, 1), r.pager.as_ref().unwrap());
            let h1 = hb(ctx, d1);
            assert!(!pg.has_broken() && eq(ctx, h1, 128, 50));
            host_all(ctx, d0, h0);
            host_all(ctx, d1, h1);
        }
        r.submit(0..2).unwrap();
    }
    // Two-weight loan-end rollback after A reserves swap.
    for qf in [false, true] {
        ctx.reset();
        let mut r = runner(2, false, 64, 1000);
        r.load_packed(1, &pay(50)).unwrap();
        let (d0, d1) = (rdesc(&r, 0), rdesc(&r, 1));
        let (h0, h1, h) = (hb(ctx, d0), hb(ctx, d1), rd(ctx, d0 + HEAD as u64));
        if !qf {
            let (s, pg) = (ctx.alloc(4096).unwrap(), r.pager.as_mut().unwrap());
            pg.unlend(ctx, Some((s, 4096, 0))).unwrap();
            hits(ctx, h + 32, &[1000, 0, 100]);
            (0..3).for_each(|_| _ = pg.maintain(ctx, 0).unwrap());
            hits(ctx, h, &[0, 10000]);
            hits(ctx, h + 32, &[0, 0, 0, 10000]);
        } else {
            hits(ctx, h, &[0, 1000]);
            hits(ctx, h + 32, &[0, 1000]);
            ctx.state().lanes = true;
            ctx.set_lane(3);
        }
        ctx.state().events.clear();
        fail(ctx, qf, 2);
        assert!(r.pager.as_mut().unwrap().maintain(ctx, 0).is_err());
        let e = ctx.state().events.clone();
        let u_exp = format!("upload:{:#x}:8", d1 + (TABLE + 16) as u64);
        if !qf {
            assert!(pos(&e, "queue_upload:").is_empty() && e.last().unwrap() == &u_exp);
        } else {
            assert!(ctx.active_lane() == 3 && e.last().unwrap() == "lane:3");
            assert!(pos(&e, "queue_upload:").len() == 2);
            ctx.set_lane(0);
        }
        fail(ctx, qf, 0);
        r.pager.as_mut().unwrap().maintain(ctx, 0).unwrap();
        host_all(ctx, d0, h0);
        host_all(ctx, d1, h1);
    }
    // Failed drain in submit, repeat, and trim_caches.
    for kind in 0..3 {
        ctx.reset();
        let mut r = runner(1, false, 256, 1000);
        r.launching(graphed(kind == 2));
        r.load_packed(0, &pay(1)).unwrap();
        hit(&r, &[0, 0, 0, 0, 0, 0, 1000, 500]);
        r.submit(0..2).unwrap();
        ctx.state().fail_finish = 1;
        let err = match kind {
            0 => r.submit(0..2).is_err(),
            1 => r.repeat(0, 1).is_err(),
            _ => r.trim_caches().is_err(),
        };
        assert!(err && r.pager.as_ref().unwrap().stale(ctx));
        if kind == 2 {
            r.replan(&r.base.plan.as_ref().clone()).unwrap();
        }
        r.submit(0..2).unwrap();
        assert_eq!(r.base.beside, r.pager.as_ref().unwrap().vram_bytes());
        host_all(ctx, rdesc(&r, 0), hb(ctx, rdesc(&r, 0)));
    }
    // Deferred replay with real staging ring drains before upload.
    ctx.reset();
    let mut r = staged();
    assert!(r.pager.as_ref().unwrap().fixed_vram_bytes() > 64);
    r.load_packed(0, &pay(1)).unwrap();
    hit(&r, &[10; 8]);
    r.submit(0..2).unwrap();
    let q0 = ctx.state().queued_uploads;
    assert!(r.pager.as_ref().unwrap().stages(r.base.plan.id) && r.submit(0..1).is_ok());
    let exp_d = dl(ctx, rdesc(&r, 0), 3).to_le_bytes().to_vec();
    let (cap0, rep, q1, _) = snap();
    assert!(q1 > q0);
    ctx.state().defer_replays = true;
    assert!(r.queue(0..1).is_ok() && (snap().0, snap().1) == (cap0, rep));
    ctx.state().events.clear();
    ctx.state().observed.clear();
    r.load_packed(0, &pay(50)).unwrap();
    let (ev, obs) = ev_obs(ctx);
    assert!(pos(&ev, "finish_ok")[0] < pos(&ev, "upload:")[0] && ctx.state().replays > rep);
    assert!(obs.contains(&vec![4u8; 128]) && obs.contains(&exp_d));
    // LRU eviction and failed-stash eviction drain stale graphs.
    ctx.reset();
    let s1 = step(vec![Slot::floats(0, 16)], Slot::floats(1, 16));
    let [pa, pc] = [0; 2].map(|_| make_plan(vec![64, 64], vec![s1.clone(); 3]));
    let mut r = Runner::<TinyDevice>::new(pa.clone(), &settings(None)).unwrap();
    r.launching(graphed(true));
    assert!(r.submit(0..1).is_ok());
    r.plans.set_budget(usize::MAX, 6);
    let pb = make_plan(vec![64, 64], vec![s1; 6]);
    assert!(r.replan(&pc).is_ok() && r.submit(0..1).is_ok() && r.replan(&pb).is_ok());
    ctx.state().fail_finish = 1;
    assert!(r.replan(&pa).is_err());
    ctx.state().fail_finish = 0;
    assert!(r.replan(&pa).is_ok());
    let cap_a = ctx.state().captures;
    assert!(r.submit(0..1).is_ok() && ctx.state().captures == cap_a + 1);
    ctx.reset();
    let mut r = staged();
    hit(&r, &[10; 8]);
    assert!(r.submit(0..2).is_ok() && r.submit(0..1).is_ok());
    for (span, n) in [(2..3, 1), (0..0, 2)] {
        assert!(r.submit(span).is_ok());
        ctx.state().events.clear();
        assert!(r.submit(0..1).is_ok() && pos(&ctx.state().events, "finish_ok").len() == n);
    }
    let mut r = staged();
    assert!(r.submit(0..1).is_ok());
    hit(&r, &[10; 8]);
    ctx.state().events.clear();
    fail(ctx, true, 1);
    assert!(r.submit(1..2).is_err() && !pos(&ctx.state().events, "drop_graph:").is_empty());
    let c1 = ctx.state().captures;
    fail(ctx, true, 0);
    assert!(r.submit(0..1).is_ok() && r.submit(1..2).is_ok() && ctx.state().captures == c1 + 2);
    ctx.reset();
    let mut r = runner(1, false, 64, 1000);
    for (a, b, w) in [(0, 1, 0), (1, 2, 1), (2, 3, 1), (2, 2, 1), (0, 0, 1)] {
        assert!(r.submit(a..b).is_ok() && ctx.state().downloads == w);
    }
    assert!(r.queue(0..3).is_ok() && ctx.state().downloads == 1);
    assert!(r.submit(0..3).is_ok() && ctx.state().downloads == 2);
    // External final step restores ring descriptors across spans.
    ctx.reset();
    let (wp, s4, s8) = (wplan(1), Slot::floats(1, 4), Slot::floats(1, 8));
    let st = vec![
        step(vec![wp.weights[0].slot], s4),
        step(vec![s4], s4),
        ag_step(s4, s8),
    ];
    let dev = paged_dev(1, st, 1460, (true, 2, 0));
    assert!(dev.pager.as_ref().unwrap().fixed_vram_bytes() > 64);
    let (d0, h) = (rdesc(&dev, 0), rd(ctx, rdesc(&dev, 0) + HEAD as u64));
    let (h0, mut rk) = (hb(ctx, d0), mk_rk(dev, MockSum::new(ctx, true, false).0));
    let chk = || assert!(at_host(ctx, d0, h0, 3..8));
    hits(ctx, h, &[10; 8]);
    ctx.state().downloads = 0;
    rk.submit(0..3).unwrap();
    assert_eq!(ctx.state().downloads, 2);
    let q0 = ctx.state().queued_uploads;
    hits(ctx, h, &[10; 8]);
    rk.submit(0..3).unwrap();
    let (_, r1, q1, dl1) = snap();
    assert!(dl1 == 4 && q1 > q0);
    chk();
    let dl_pre = ctx.state().downloads;
    rk.queue(0..3).unwrap();
    let (_, r2, _, dl2) = snap();
    assert!(dl2 == dl_pre + 1 && r2 > r1 && !at_host(ctx, d0, h0, 3..8) && rk.repeat(1, 1).is_ok());
    chk();
    rk.queue(0..3).unwrap();
    assert!(!at_host(ctx, d0, h0, 3..8) && rk.submit(1..2).is_ok());
    chk();
    // Live grid pauses before clocked, repeat, and marks.
    let (s0, s1) = (Slot::floats(0, 4), Slot::floats(1, 4));
    let mut p3 = make_plan(vec![64, 64], vec![ar_step(s0, s1), step(vec![s1], s1)]);
    p3.ranks = 2;
    let (sum3, _, _) = MockSum::new(ctx, false, false);
    let fails3 = sum3.fail_pause.clone();
    let mut rk3 = mk_rk(
        Runner::<TinyDevice>::new(p3, &settings(None)).unwrap(),
        sum3,
    );
    rk3.queue(0..1).unwrap();
    assert!(ctx.state().grid_running);
    fails3.lock().unwrap().extend([true, true, true]);
    assert!(rk3.clocked(1..2).is_err() && rk3.repeat(1, 1).is_err() && rk3.marks(1).is_err());
    assert!(ctx.state().grid_running && rk3.clocked(1..2).is_ok() && !ctx.state().grid_running);
    assert!(rk3.queue(0..1).is_ok() && rk3.repeat(1, 1).is_ok() && !ctx.state().grid_running);
    // Peer fault between fit and unlend refreshes beside and ledger.
    ctx.reset();
    let (mut s, mut p1) = (settings(None), wplan(1));
    (s.memory, s.weight_streaming) = (tessera_engine_settings::Memory::Bytes(1500), true);
    (p1.id, p1.buffers) = (Plan::fresh(), vec![2048, 64]);
    let mut r = Runner::<TinyDevice>::new(p1.clone(), &s).unwrap();
    r.load_packed(0, &pay(1)).unwrap();
    let v0 = r.pager.as_ref().unwrap().vram_bytes();
    let mut peer = Runner::<TinyDevice>::new(make_plan(vec![64], vec![]), &s).unwrap();
    let (res0, av0) = (r.base.reserved_bytes(), peer.base.avail_budget().unwrap());
    struct MidFault(&'static TinyDevice, usize);
    impl tessera_run::Sum for MidFault {
        fn sum(&mut self, _: u64, _: u64, _: usize, _: tessera_mem::DType) -> Result<(), RunError> {
            Ok(())
        }
        fn pause(&mut self) -> Result<(), RunError> {
            self.1 += 1;
            let _ = (self.1 == 2).then(|| {
                self.0.state().fail_finish = 1;
                self.0.finish()
            });
            Ok(())
        }
    }
    p1.id = Plan::fresh();
    let mut mf = MidFault(ctx, 0);
    r.replan_with(&p1, Some(&mut mf)).unwrap();
    let v1 = r.pager.as_ref().unwrap().vram_bytes();
    let d = v0 - v1;
    assert!(mf.1 >= 2 && v1 < v0 && r.base.beside == v1 && res0 - r.base.reserved_bytes() == d);
    assert!(peer.base.avail_budget().unwrap() - av0 == d && peer.base.try_reserve(av0 + d).is_ok());
    assert!(
        peer.replan_with(&make_plan(vec![128], vec![]), None)
            .is_ok()
    );
    assert!(peer.base.reserved_bytes() >= 128);
}
