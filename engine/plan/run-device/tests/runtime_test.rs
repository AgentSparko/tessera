//! Occupancy attrs, scoped GraphKeys, targeted invalidation, overrides, caching and marks.

mod common;

use common::{CountTransport, TinyDevice, graphed, lock_ctx, settings, step_of};
use std::collections::VecDeque;
use std::marker::PhantomData;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use tessera_codegen::ir::Body;
use tessera_engine_comm::{Backed, HostPool};
use tessera_engine_settings::ByBackend;
use tessera_gpukit::device::{Device, KernelAttrs};
use tessera_graph::DimName::{self, Context};
use tessera_kv::Move;
use tessera_lower::kernels::AllReduce;
use tessera_lower::{
    Arg, COMMIT, Extent, KeptInfo, Kernel, KernelRef, Launch as Call, Needs, Plan, Resident, Shape,
    Slot, Source, Step,
};
use tessera_mem::DType;
use tessera_run::{
    Error as RunError, Grid, Item, KeptDesc, Layout, Outcome, Profile, Rank, Run, Sum, sizer,
};
use tessera_run_device::testing::{device, host};

#[derive(Debug)]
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
                params: Vec::new(),
                stmts: Vec::new(),
                ret: None,
                helpers: Vec::new(),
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
            args.push(Arg::size(Extent::Dim {
                name,
                mul: 1,
                add: 0,
                most: 64,
            }));
        }
        let shape = Shape::Grid {
            across: self.across,
            down: 1,
            threads: self.threads,
        };
        vec![Call { args, shape }]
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
        self.replaced
            .lock()
            .unwrap()
            .push((entry.to_string(), source));
    }
}

type PauseLog = Arc<Mutex<(usize, usize)>>;
type PauseFaults = Arc<Mutex<VecDeque<bool>>>;

struct TinySum {
    ctx: &'static TinyDevice,
    running: bool,
    log: PauseLog,
    fail_pause: PauseFaults,
}

impl TinySum {
    fn with_faults(ctx: &'static TinyDevice) -> (Self, PauseLog, PauseFaults) {
        let (log, fail_pause) = (
            Arc::new(Mutex::new((0, 0))),
            Arc::new(Mutex::new(VecDeque::new())),
        );
        let sum = Self {
            ctx,
            running: false,
            log: log.clone(),
            fail_pause: fail_pause.clone(),
        };
        (sum, log, fail_pause)
    }

    fn set_running(&mut self, on: bool) {
        if self.running != on {
            self.running = on;
            self.ctx.state().grid_running = on;
            let mut log = self.log.lock().unwrap();
            if on {
                log.0 += 1;
            } else {
                log.1 += 1;
            }
        }
    }
}

impl Drop for TinySum {
    fn drop(&mut self) {
        self.set_running(false);
    }
}

impl Sum for TinySum {
    fn sum(&mut self, _: u64, _: u64, len: usize, _: DType) -> Result<(), RunError> {
        if len == 0 || !self.ctx.capturing() {
            self.set_running(true);
        }
        Ok(())
    }

    fn capturable(&self) -> bool {
        true
    }

    fn pause(&mut self) -> Result<(), RunError> {
        if self.fail_pause.lock().unwrap().pop_front() == Some(true) {
            self.ctx.state().events.push("pause_err".into());
            return Err(RunError::Grid("pause failed".into()));
        }
        self.set_running(false);
        self.ctx.state().events.push("pause_ok".into());
        Ok(())
    }
}

fn take_events(ctx: &TinyDevice) -> Vec<String> {
    std::mem::take(&mut ctx.state().events)
}

fn make_step(kernel: FixedKernel, buf: u32, len: usize) -> Step {
    let slot = Slot::floats(buf, len);
    step_of(KernelRef::new(kernel), "test", slot, slot, 0)
}

fn make_plan(buffers: Vec<usize>, steps: Vec<Step>) -> Plan {
    let zones = vec![0; buffers.len()];
    Plan {
        id: Plan::fresh(),
        buffers,
        zones,
        steps,
        ..Plan::default()
    }
}

fn plain_kernel(name: &'static str, entry: &'static str, dim: Option<DimName>) -> FixedKernel {
    FixedKernel {
        name,
        entry,
        source: "__global__ void plain_k() {}",
        across: 1,
        threads: 128,
        dyn_shared: 0,
        resident: None,
        dim,
        made: false,
    }
}

fn made_kernel(name: &'static str, entry: &'static str) -> FixedKernel {
    FixedKernel {
        made: true,
        ..plain_kernel(name, entry, None)
    }
}

fn made_plan(bytes: usize, name: &'static str, entry: &'static str) -> Plan {
    make_plan(
        vec![bytes],
        vec![make_step(made_kernel(name, entry), 0, 16)],
    )
}

fn one_plan(bytes: usize, name: &'static str, entry: &'static str) -> Plan {
    make_plan(
        vec![bytes],
        vec![make_step(plain_kernel(name, entry, None), 0, 16)],
    )
}

fn open_runner_with(plan: Plan, graphs: bool, kernels: Option<PathBuf>) -> Box<dyn Run> {
    let mut runner = device::<TinyDevice>(plan, &settings(kernels)).unwrap();
    runner.launching(graphed(graphs));
    runner
}

fn open_runner(plan: Plan, graphs: bool) -> Box<dyn Run> {
    open_runner_with(plan, graphs, None)
}

fn scratch_dir(tag: &str) -> PathBuf {
    let dir = tessera_testkit::scratch(&format!("{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

fn open_rank(
    ctx: &'static TinyDevice,
    plan: Plan,
    kernels: Option<PathBuf>,
) -> (Rank<CountTransport>, PauseLog, PauseFaults) {
    let (sum, log, fails) = TinySum::with_faults(ctx);
    let transport = CountTransport(Arc::new(Mutex::new(0)));
    let mut rank =
        tessera_run_device::testing::rank::<TinyDevice, _>(plan, &settings(kernels), transport)
            .unwrap()
            .with_grid(Some(Box::new(sum)))
            .unwrap();
    rank.launching(graphed(true));
    (rank, log, fails)
}

fn ranked_kernel(buffers: Vec<usize>, k: FixedKernel) -> Plan {
    let s0 = make_step(k, 0, 16);
    let ar = KernelRef::new(AllReduce {
        len: 16,
        wire: DType::F32,
        bf16: false,
    });
    let s1 = step_of(
        ar,
        "all_reduce",
        Slot::floats(0, 16),
        Slot::floats(1, 16),
        1,
    );
    let mut plan = make_plan(buffers, vec![s0, s1]);
    (plan.rank, plan.ranks) = (0, 2);
    plan
}

fn ranked_plan(buffers: Vec<usize>, entry: &'static str) -> Plan {
    ranked_kernel(buffers, plain_kernel("ov", entry, None))
}

fn ranked_made(buffers: Vec<usize>, entry: &'static str) -> Plan {
    ranked_kernel(buffers, made_kernel("rm", entry))
}

#[test]
fn attrs_use_shared() {
    let (_g, ctx) = lock_ctx();
    let dyn_k = FixedKernel {
        threads: 256,
        dyn_shared: 49_152,
        ..plain_kernel("dyn_smem", "dyn_smem_k", None)
    };
    let res_k = FixedKernel {
        threads: 64,
        resident: Some(Resident {
            threads: 128,
            shared: 16_384,
            scratch: 0,
            lanes: Vec::new(),
        }),
        ..plain_kernel("res_smem", "res_smem_k", None)
    };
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
    let mut runner = open_runner(make_plan(vec![64], vec![fwd, cmt]), true);
    runner.bind(Context, 16);
    for c in 1..=8 {
        runner.bind(COMMIT, c);
        runner.submit(0..1).unwrap();
    }
    assert_eq!((ctx.stats_snapshot().3, ctx.stats_snapshot().4), (1, 8));
    for c in [32, 16] {
        runner.bind(Context, c);
        runner.submit(0..1).unwrap();
    }
    assert_eq!((ctx.stats_snapshot().3, ctx.stats_snapshot().4), (2, 10));
    for c in [1, 2, 1] {
        runner.bind(COMMIT, c);
        runner.submit(1..2).unwrap();
    }
    assert_eq!((ctx.stats_snapshot().3, ctx.stats_snapshot().4), (4, 13));
}

#[test]
fn cold_plan_timers() {
    let (_g, _ctx) = lock_ctx();
    let mut runner = open_runner(one_plan(64, "a", "a_k"), true);
    runner.profiling(true);
    runner.replan(&one_plan(65_536, "b", "b_k")).unwrap();
    runner.submit(0..1).unwrap();
    let cold = runner.take_profile().unwrap();
    runner.submit(0..1).unwrap();
    let warm = runner.take_profile().unwrap();
    for key in ["plan: alloc", "plan: compile", "plan: capture"] {
        assert_eq!(cold.spent[key].count, 1);
        assert!(!warm.spent.contains_key(key));
    }
}

#[test]
fn prebuild_skips_compile() {
    let (_g, ctx) = lock_ctx();
    let mut runner = open_runner(made_plan(64, "a", "pre_a"), true);
    let plans = [
        made_plan(64, "b", "pre_b"),
        made_plan(64, "c", "pre_c"),
        made_plan(64, "b", "pre_b"),
    ];
    let mut jobs = Vec::new();
    for plan in &plans {
        runner.gather(plan, &mut jobs);
    }
    let before = ctx.stats_snapshot().2;
    runner.build(jobs).unwrap();
    // A kernel two plans share builds once.
    assert_eq!(ctx.stats_snapshot().2, before + 2);
    for plan in &plans {
        runner.replan(plan).unwrap();
    }
    assert_eq!(ctx.stats_snapshot().2, before + 2);
}

fn pos(events: &[String], needle: &str) -> usize {
    events
        .iter()
        .position(|e| e == needle || e.starts_with(needle))
        .unwrap_or_else(|| panic!("missing `{needle}` in {events:?}"))
}

fn assert_retained(ev: &[String]) {
    assert!(!ev.iter().any(|e| {
        e.starts_with("drop_graph:") || e.starts_with("free:") || e.starts_with("drop_module:")
    }));
}

fn assert_retired_order(ev: &[String], ptr: u64) {
    let free = format!("free:{ptr:#x}");
    assert!(pos(ev, "finish_ok") < pos(ev, "drop_graph:"));
    assert!(pos(ev, "drop_graph:") < pos(ev, &free));
}

fn assert_dirty(r: &mut dyn Run, slot: Slot, data: &tessera_mem::Tensor) {
    assert_eq!(r.address(slot), None);
    assert!(matches!(r.read(slot), Err(RunError::Inconsistent)));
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
    assert!(ev.iter().any(|e| e == "pause_err"));
    assert_retained(&ev);
    assert!(ctx.state().mem.contains_key(&old0));
    assert!(matches!(rank.submit(0..2), Err(RunError::Inconsistent)));
    let data = tessera_mem::Tensor::f32(vec![16], vec![2.5; 16]);
    let s0 = Slot::floats(0, 16);
    assert_dirty(&mut rank, s0, &data);
    // Retry replan once pause recovers.
    rank.replan(&p2).unwrap();
    let ev = take_events(ctx);
    assert!(pos(&ev, "pause_ok") < pos(&ev, "finish_ok"));
    assert_retired_order(&ev, old0);
    assert!(!ctx.state().mem.contains_key(&old0));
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
    let (_, _, c0, cap0, _) = ctx.stats_snapshot();
    let cc = || {
        let s = ctx.stats_snapshot();
        (s.2, s.3)
    };
    // Edit file, fail pause once, retry without touching disk.
    let file = dir.join("pr_k.cu");
    std::fs::write(&file, "__global__ void pr_k() { /* edit */ }").unwrap();
    fails.lock().unwrap().push_back(true);
    assert!(rank.submit(0..2).is_err());
    assert_eq!(cc(), (c0, cap0));
    rank.submit(0..2).unwrap();
    assert_eq!((cc(), *log.lock().unwrap()), ((c0 + 1, cap0 + 1), (2, 1)));
    // Remove file, fail pause once, retry without touching disk.
    std::fs::remove_file(&file).unwrap();
    fails.lock().unwrap().push_back(true);
    assert!(rank.submit(0..2).is_err());
    assert_eq!(cc().1, cap0 + 1);
    rank.submit(0..2).unwrap();
    assert_eq!((cc().1, *log.lock().unwrap()), (cap0 + 2, (3, 2)));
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
    let mut runner = open_runner(made_plan(64, "d0", "d0_k"), true);
    let m0 = ctx.state().next_mod;
    runner.submit(0..1).unwrap();
    runner.replan(&made_plan(64, "d1", "d1_k")).unwrap();
    let m1 = ctx.state().next_mod;
    runner.submit(0..1).unwrap();
    let old0 = runner.address(Slot::floats(0, 16)).unwrap();
    take_events(ctx);
    ctx.state().fail_finish = 2;
    assert!(runner.replan(&made_plan(65_536, "d1", "d1_k")).is_err());
    drop(runner);
    let ev = take_events(ctx);
    assert_eq!(ev.iter().filter(|e| *e == "finish_err").count(), 2);
    assert_retained(&ev);
    assert!(ctx.state().mem.contains_key(&old0) && live_mod(m0) && live_mod(m1));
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
    assert_eq!(ev.iter().filter(|e| *e == "pause_err").count(), 2);
    assert_retained(&ev);
    assert!(ctx.state().mem.contains_key(&r_old) && live_mod(rm0) && live_mod(ov_mod));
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
    let mut runner = open_runner_with(
        make_plan(vec![64], vec![make_step(disp, 0, 16)]),
        false,
        Some(dir.clone()),
    );
    ctx.state().launched.clear();
    runner.submit(0..1).unwrap();
    assert_eq!(ctx.state().launched, vec![(2, 1, 32, 0)]);
    std::fs::write(
        dir.join("disp_k.launch.toml"),
        "threads = 64\ndynamic_shared = 2048\nnvrtc_flags = [\"-DMY_OPT=1\"]\n",
    )
    .unwrap();
    ctx.state().compiled.clear();
    ctx.state().attr_calls.clear();
    ctx.state().launched.clear();
    let reloads = runner.refresh().unwrap();
    assert_eq!(reloads.len(), 1);
    assert_eq!(reloads[0].outcome, Outcome::Loaded);
    assert!(
        ctx.state()
            .compiled
            .contains(&("disp_k".into(), vec!["-DMY_OPT=1".into()], false))
    );
    assert_eq!(ctx.state().attr_calls.last(), Some(&(64, 2048)));
    runner.submit(0..1).unwrap();
    assert_eq!(ctx.state().launched, vec![(2, 1, 64, 2048)]);

    // Resident step rejects launch.toml and reloads source via Grid.
    let rdir = dir.join("res");
    std::fs::create_dir_all(&rdir).unwrap();
    let res = FixedKernel {
        resident: Some(Resident {
            threads: 128,
            shared: 1024,
            scratch: 0,
            lanes: Vec::new(),
        }),
        ..plain_kernel("res_k", "res_k", None)
    };
    let mut rrunner = open_runner_with(
        make_plan(vec![64], vec![make_step(res, 0, 16)]),
        false,
        Some(rdir.clone()),
    );
    let grid = NoopGrid::default();
    let (launches, replaced) = (grid.launches.clone(), grid.replaced.clone());
    rrunner.persist(Box::new(grid)).unwrap();
    std::fs::write(rdir.join("res_k.launch.toml"), "threads = 64\n").unwrap();
    let rreloads = rrunner.refresh().unwrap();
    assert_eq!(rreloads.len(), 1);
    assert!(matches!(&rreloads[0].outcome, Outcome::Failed(w) if w.contains("resident")));
    rrunner.submit(0..1).unwrap();
    assert_eq!(*launches.lock().unwrap(), 1);
    std::fs::remove_file(rdir.join("res_k.launch.toml")).unwrap();
    std::fs::write(
        rdir.join("res_k.cu"),
        "__global__ void res_k() { /* v2 */ }",
    )
    .unwrap();
    assert_eq!(rrunner.refresh().unwrap()[0].outcome, Outcome::Loaded);
    assert!(
        replaced
            .lock()
            .unwrap()
            .iter()
            .any(|(e, s)| e == "res_k" && s.as_deref().is_some_and(|t| t.contains("v2")))
    );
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
    let plan = make_plan(
        vec![64],
        vec![
            make_step(plain_kernel("pre", "pre_k", None), 0, 16),
            make_step(marked, 0, 16),
            make_step(plain_kernel("post", "post_k", None), 0, 16),
        ],
    );
    let mut runner = open_runner(plan.clone(), true);

    // Profiling off captures a graph without marked compiles.
    runner.submit(0..3).unwrap();
    assert_eq!((ctx.stats_snapshot().3, ctx.stats_snapshot().4), (1, 1));
    assert_eq!(ctx.state().marked_launches, 0);

    // Profiling on collects marks and drops zero/collect stamp gaps.
    runner.profiling(true);
    runner.submit(0..3).unwrap();
    runner.submit(0..3).unwrap();
    let prof = runner.take_profile().unwrap();
    let (m1, m2) = (
        prof.spent["mark mid_k: L10-L20"],
        prof.spent["mark mid_k: L20-L35"],
    );
    assert_eq!((m1.count, m2.count), (2, 2));
    assert!((m1.seconds - 6e-6).abs() < 1e-12);
    assert!((m2.seconds - 10e-6).abs() < 1e-12);
    let pre = prof.spent[&Profile::key(&plan.steps[0])];
    let mid = prof.spent[&Profile::key(&plan.steps[1])];
    let post = prof.spent[&Profile::key(&plan.steps[2])];
    assert!((pre.seconds - 20e-6).abs() < 1e-12);
    assert!((mid.seconds - 50e-6).abs() < 1e-12);
    assert!((post.seconds - 20e-6).abs() < 1e-12);
    assert_eq!(
        ctx.state().compiled.iter().filter(|(_, _, m)| *m).count(),
        1
    );
    assert_eq!(ctx.state().marked_launches, 2);

    // Turning profiling off resumes cached graph replay.
    runner.profiling(false);
    runner.submit(0..3).unwrap();
    assert_eq!((ctx.stats_snapshot().3, ctx.stats_snapshot().4), (1, 2));
    assert_eq!(ctx.state().marked_launches, 2);
}

#[test]
fn host_kv_opens() {
    let (_guard, _ctx) = lock_ctx();
    let (k, v) = (Slot::floats(0, 128), Slot::floats(1, 128));
    let pat: Vec<u8> = (0..256).map(|i| (i % 251) as u8).collect();
    let zero = vec![0u8; 256];
    let info = |sparse| KeptInfo {
        slots: 1,
        context: 32,
        width: 4,
        page_rows: 16,
        interleaved: false,
        sparse,
        replicated: false,
    };
    for (flags, want_v) in [([false, false], &pat[..]), ([true, false], &zero[..])] {
        let mut plan = make_plan(vec![512, 512], Vec::new());
        (plan.kept, plan.kept_info) = (vec![(0, k), (1, v)], flags.map(info).to_vec());
        let mut r = device::<TinyDevice>(plan, &settings(None)).unwrap();
        let pool = r.open_host_kv(2, 16, Backed::Own).unwrap();
        assert_ne!(pool, HostPool::None);
        for s in [k, v] {
            r.held_mut().upload_at(s, 0, &pat).unwrap();
        }
        assert!(r.move_kv_pages(Move::Demote, &[(0, 1)]).unwrap());
        assert!(r.move_kv_pages(Move::Promote, &[(1, 1)]).unwrap());
        let (mut kg, mut vg) = (vec![0u8; 256], vec![0u8; 256]);
        r.held().download(k, 256, &mut kg).unwrap();
        r.held().download(v, 256, &mut vg).unwrap();
        assert_eq!((&kg[..], &vg[..]), (&pat[..], want_v));
    }
}

#[test]
fn host_kv_share_policy() {
    let (_guard, _ctx) = lock_ctx();
    let (k, v) = (Slot::floats(0, 128), Slot::floats(1, 128));
    let info = |sparse, replicated| KeptInfo {
        slots: 1,
        context: 32,
        width: 4,
        page_rows: 16,
        interleaved: false,
        sparse,
        replicated,
    };
    let mk = |flags: [(bool, bool); 2]| {
        let mut plan = make_plan(vec![512, 512], Vec::new());
        plan.kept = vec![(0, k), (1, v)];
        plan.kept_info = flags.map(|(sp, rep)| info(sp, rep)).to_vec();
        device::<TinyDevice>(plan, &settings(None)).unwrap()
    };
    let (pat0, pat1) = (vec![0x11u8; 256], vec![0x22u8; 256]);
    // Sharded and mixed plans keep per-rank host KV bytes.
    for flags in [
        [(false, false), (false, false)],
        [(false, true), (false, false)],
    ] {
        let (mut r0, mut r1) = (mk(flags), mk(flags));
        assert_eq!(r0.open_host_kv(2, 16, Backed::Lead).unwrap(), HostPool::Own);
        assert_eq!(
            r1.open_host_kv(2, 16, Backed::Follow("unused")).unwrap(),
            HostPool::Own
        );
        for (r, pat) in [(&mut r0, &pat0), (&mut r1, &pat1)] {
            r.held_mut().upload_at(k, 0, pat).unwrap();
            assert!(r.move_kv_pages(Move::Demote, &[(0, 1)]).unwrap());
            assert!(r.move_kv_pages(Move::Promote, &[(1, 1)]).unwrap());
        }
        let (mut g0, mut g1) = (vec![0u8; 256], vec![0u8; 256]);
        r0.held().download(k, 256, &mut g0).unwrap();
        r1.held().download(k, 256, &mut g1).unwrap();
        assert_eq!((&g0[..], &g1[..]), (&pat0[..], &pat1[..]));
    }
    #[cfg(target_os = "linux")]
    {
        // Replicated host-pooled caches share one pool across ranks.
        for flags in [
            [(false, true), (false, true)],
            [(true, true), (false, false)],
        ] {
            let (mut r0, mut r1) = (mk(flags), mk(flags));
            let HostPool::Shared(offer) = r0.open_host_kv(2, 16, Backed::Lead).unwrap() else {
                panic!("expected shared lead pool");
            };
            assert_eq!(
                r1.open_host_kv(2, 16, Backed::Follow(&offer)).unwrap(),
                HostPool::Shared(offer)
            );
            r0.held_mut().upload_at(k, 0, &pat0).unwrap();
            r1.held_mut().upload_at(k, 0, &pat1).unwrap();
            assert!(r0.move_kv_pages(Move::Demote, &[(0, 1)]).unwrap());
            assert!(r1.move_kv_pages(Move::Demote, &[(0, 1)]).unwrap());
            assert!(r0.move_kv_pages(Move::Promote, &[(1, 1)]).unwrap());
            assert!(r1.move_kv_pages(Move::Promote, &[(1, 1)]).unwrap());
            let (mut g0, mut g1) = (vec![0u8; 256], vec![0u8; 256]);
            r0.held().download(k, 256, &mut g0).unwrap();
            r1.held().download(k, 256, &mut g1).unwrap();
            assert_eq!((&g0[..], &g1[..]), (&pat0[..], &pat0[..]));
        }
        // Stashed shared pool is never reused for a sharded plan.
        let mut rep = mk([(false, true), (false, true)]);
        assert!(matches!(
            rep.open_host_kv(2, 16, Backed::Lead).unwrap(),
            HostPool::Shared(_)
        ));
        let mut sharded = mk([(false, false), (false, false)]);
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
    let plan_of = |id: u64, kept_bytes: usize| {
        let mut plan = ranked_plan(vec![kept_bytes, 64], "mk_k");
        plan.id = id;
        plan.kept = vec![(0, Slot::floats(0, kept_bytes / 4))];
        plan
    };
    let (big, small) = (plan_of(1, 4096), plan_of(2, 1024));
    let (mut rank, _, fails) = open_rank(ctx, big, None);
    let prefix: Vec<u8> = (0..1024).map(|i| (i % 251) as u8).collect();
    rank.held_mut()
        .upload_at(Slot::floats(0, 1024), 0, &prefix)
        .unwrap();
    rank.submit(0..1).unwrap();
    let old_ptr = rank.address(Slot::floats(0, 1024)).unwrap();
    take_events(ctx);

    // Pause error must keep both graph and kept buffer intact.
    fails.lock().unwrap().push_back(true);
    assert!(rank.replan(&small).is_err());
    let ev = take_events(ctx);
    assert!(ev.iter().any(|e| e == "pause_err"));
    assert_retained(&ev);
    assert!(ctx.state().mem.contains_key(&old_ptr));

    // Shrink evicts the graph before dropping the old kept buffer.
    rank.replan(&small).unwrap();
    let ev = take_events(ctx);
    assert!(pos(&ev, "pause_ok") < pos(&ev, "finish_ok"));
    assert_retired_order(&ev, old_ptr);
    assert!(!ctx.state().mem.contains_key(&old_ptr));
    let mut got = vec![0u8; prefix.len()];
    rank.held()
        .download(Slot::floats(0, 256), 0, &mut got)
        .unwrap();
    assert_eq!(got, prefix);

    // Growth after a captured graph also evicts before dropping.
    rank.submit(0..1).unwrap();
    let mid_ptr = rank.address(Slot::floats(0, 256)).unwrap();
    take_events(ctx);
    rank.replan(&plan_of(3, 8192)).unwrap();
    let ev = take_events(ctx);
    assert!(pos(&ev, "pause_ok") < pos(&ev, "finish_ok"));
    assert_retired_order(&ev, mid_ptr);
    assert!(!ctx.state().mem.contains_key(&mid_ptr));
}

#[cfg(target_os = "macos")]
#[test]
fn metal_kept_shrink() {
    use tessera_gpukit::metal::Context;

    const BIG: usize = 32 << 20;
    const SMALL: usize = 4 << 10;
    let src = "kernel void noop(device float* a [[buffer(0)]], device float* b [[buffer(1)]]) {}";
    let kernel = || FixedKernel {
        name: "noop",
        entry: "noop",
        source: src,
        across: 1,
        threads: 1,
        dyn_shared: 0,
        resident: None,
        dim: None,
        made: false,
    };
    let plan_of = |id: u64, kept_bytes: usize| {
        let mut plan = make_plan(vec![kept_bytes, 64], vec![make_step(kernel(), 0, 16)]);
        plan.id = id;
        plan.kept = vec![(0, Slot::floats(0, kept_bytes / 4))];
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
