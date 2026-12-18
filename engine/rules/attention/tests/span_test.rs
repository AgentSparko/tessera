//! The per-row causal filter against the interpreter.

#[allow(dead_code)]
mod common;

use tessera_attention as _;
use tessera_cuda_delta as _;
use tessera_kernels as _;

use common::{close, conv_graph, cuda_settings, dev, noise, run_of, run_step, run_step_w, sizes};
use tessera_graph::DimName::{Rows, Seqs};
use tessera_graph::Graph;
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::BF16_FORM;
use tessera_lower::{
    Arg, COMMIT, Device, Extent, Keeping, Kernel, KernelRef, Launch, PEEK, Pins, Shape, Slot,
    Source, Step, lower,
};
use tessera_run::{Run, open};
use tessera_run_device::testing::host;
use tessera_testkit::{Noise, max_abs_diff};

const RULE: &str = "conv_span";

const WIDTH: usize = 6;

/// Ragged conv graph: plain, skip, residual, or self.
fn graph(taps: u64, dilation: u32, dynamic: bool, post: u8) -> Graph {
    graph_with(WIDTH as u64, taps, dilation, dynamic, post, false)
}

fn graph_with(
    width: u64,
    taps: u64,
    dilation: u32,
    dynamic: bool,
    post: u8,
    weight_w: bool,
) -> Graph {
    conv_graph(width, 512, taps, dilation, dynamic, post, weight_w)
}

/// Feeds for rows of (slot, position).
fn feeds_with(
    at: &[(u32, u32)],
    width: usize,
    taps: usize,
    dynamic: bool,
    draws: &mut Noise,
) -> Vec<Tensor> {
    let n = at.len();
    let w_shape = match dynamic {
        true => vec![n, width, taps],
        false => vec![width, taps],
    };
    vec![
        noise(vec![n, width], draws),
        noise(w_shape, draws),
        Tensor::u32(vec![n], at.iter().map(|r| r.0).collect()),
        Tensor::u32(vec![n], at.iter().map(|r| r.1).collect()),
    ]
}

/// Launches with mixed slots, fillers and restarts.
fn launches() -> Vec<Vec<(u32, u32)>> {
    let mut mixed = run_of(1, 0, 3);
    for p in 40..75 {
        mixed.push((0, p));
        mixed.push((2, p - 40));
    }
    // Fillers repeat a position. Position 0 starts afresh.
    let mut filled = run_of(0, 75, 20);
    filled.extend([(0, 94), (0, 94), (1, 3), (1, 3)]);
    filled.extend(run_of(0, 95, 12));
    filled.extend(run_of(2, 0, 2));
    filled.extend(run_of(1, 4, 9));
    filled.extend([(2, 0), (2, 0), (2, 1), (3, 0)]);
    vec![
        run_of(0, 0, 40),
        mixed,
        filled,
        [run_of(3, 1, 33), run_of(1, 0, 1), run_of(1, 0, 40)].concat(),
    ]
}

/// Taps, dilation, and whether each row has its own.
const CASES: [(u64, u32, bool); 4] = [(3, 2, true), (4, 1, false), (2, 5, false), (5, 3, true)];

#[test]
fn span_matches_interp() {
    let mut draws = Noise(23);
    let settings = host();
    for (taps, dilation, dynamic) in CASES {
        let g = graph(taps, dilation, dynamic, 0);
        let (mut store, mut runner): (Store, Option<Box<dyn Run>>) = (Store::default(), None);
        for at in launches() {
            let inputs = feeds_with(&at, WIDTH, taps as usize, dynamic, &mut draws);
            let want = run_kept(&g, &[], &mut store, 0, &inputs).unwrap();
            let device = Device::guess(&settings).favoring(RULE);
            let plan = lower(&g, 0, &sizes(at.len()), &device).unwrap();
            assert_eq!(plan.steps[0].kernel.name(), RULE);
            let got = run_step(&mut runner, plan, &settings, &inputs);
            close(&got, &want[0], 1e-5, &format!("taps {taps} by {dilation}"));
        }
    }
}

#[test]
fn fused_sconv_matches() {
    let mut draws = Noise(41);
    let settings = host();
    let rocm_dev = dev("rocm", "gfx1151", 0, 0.0);
    for (dynamic, post, rule) in [
        (false, 1, "conv"),
        (true, 1, "conv"),
        (false, 2, "conv"),
        (false, 1, RULE),
        (true, 1, RULE),
        (false, 2, RULE),
    ] {
        let g = graph(4, 1, dynamic, post);
        let rows = if rule == RULE { 64 } else { 8 };
        let rocm_plan = lower(&g, 0, &sizes(rows), &rocm_dev).unwrap();
        assert_eq!(rocm_plan.steps.len(), 1, "single fused step on rocm");
        let want_k = if rule == RULE { RULE } else { "conv_rows" };
        assert_eq!(rocm_plan.steps[0].kernel.name(), want_k);
        let tessera_lower::Source::Made(body) = rocm_plan.steps[0].kernel.source() else {
            panic!("expected DSL source");
        };
        let hip = body.text().render(tessera_codegen::Dialect::Cuda);
        assert!(hip.contains("extern \"C\" __global__"));

        let (mut store, mut runner): (Store, Option<Box<dyn Run>>) = (Store::default(), None);
        for at in launches() {
            let mut inputs = feeds_with(&at, WIDTH, 4, dynamic, &mut draws);
            if post == 2 {
                inputs.push(noise(vec![at.len(), WIDTH], &mut draws));
            }
            let want = run_kept(&g, &[], &mut store, 0, &inputs).unwrap();
            let device = Device::guess(&settings).favoring(rule);
            let plan = lower(&g, 0, &sizes(at.len()), &device).unwrap();
            assert_eq!(plan.steps.len(), 1, "fused step for {rule} post={post}");
            let got = run_step(&mut runner, plan, &settings, &inputs);
            close(
                &got,
                &want[0],
                1e-5,
                &format!("{rule} dyn={dynamic} post={post}"),
            );
        }
    }
    // Self-residual must not run stateful conv twice.
    let g_self = graph(4, 1, false, 3);
    for rows in [8usize, 64] {
        let plan = lower(&g_self, 0, &sizes(rows), &rocm_dev).unwrap();
        let convs = plan
            .steps
            .iter()
            .filter(|s| matches!(s.kernel.name(), "conv_rows" | "conv_span"))
            .count();
        assert_eq!(convs, 1, "rows={rows}: self-residual ran conv {convs}x");
    }
}

#[test]
fn conv_commit_load_distinct() {
    let g = conv_graph(1024, 2048, 4, 1, true, 2, false);
    let plan = lower(
        &g,
        0,
        &[(Seqs, 4), (Rows, 2048), (PEEK, 1)],
        &Device::guess(&host()).favoring(RULE),
    )
    .unwrap();
    let peek = &plan
        .steps
        .iter()
        .find(|s| s.kernel.name() == RULE)
        .expect("peek")
        .kernel;
    let commit = peek.commit().expect("commit");
    assert_ne!(peek.load_key(), commit.load_key());
    let (pl, cl) = (peek.load(0).unwrap(), commit.load(0).unwrap());
    let (sb, mb) = ((4 * 4 * 3 * 1024) as f64, (8 * 2048) as f64);
    assert_eq!(
        (pl.threads, pl.reads.len(), cl.threads),
        (2048 * 1024, 3, 4 * 1024)
    );
    assert!(pl.written > sb && pl.trip.float > 0.0);
    assert_eq!(
        (cl.reads, cl.written, cl.trip.float),
        (vec![sb, mb], sb, 0.0)
    );
}

fn cuda_dev(arch: &str) -> Device {
    dev("cuda", arch, 170, 1792e9)
}

fn feeds_res(at: &[(u32, u32)], draws: &mut Noise) -> Vec<Tensor> {
    let mut ins = feeds_with(at, 64, 4, false, draws);
    ins.push(noise(vec![at.len(), 64], draws));
    ins
}

struct Ctx<'a> {
    g: &'a Graph,
    dev: &'a Device,
    settings: &'a tessera_lower::Settings,
    store: Store,
    runner: Option<Box<dyn Run>>,
}

impl<'a> Ctx<'a> {
    fn new(g: &'a Graph, dev: &'a Device, settings: &'a tessera_lower::Settings) -> Self {
        Self {
            g,
            dev,
            settings,
            store: Store::default(),
            runner: None,
        }
    }

    fn check(&mut self, ins: &[Tensor], rows: usize, tag: &str) {
        let want = run_kept(self.g, &[], &mut self.store, 0, ins).unwrap();
        let plan = lower(self.g, 0, &sizes(rows), self.dev).unwrap();
        let got = run_step(&mut self.runner, plan, self.settings, ins);
        close(&got, &want[0], 1e-4, tag);
    }

    fn peek(&mut self, ins: &[Tensor], rows: usize) -> &mut dyn Run {
        let plan = lower(
            self.g,
            0,
            &[(Seqs, 4), (Rows, rows as u64), (PEEK, 1)],
            self.dev,
        )
        .unwrap();
        let r = self.runner.as_mut().unwrap();
        r.replan(&plan).unwrap();
        let views: Vec<_> = ins.iter().map(Tensor::view).collect();
        r.feed(&views).unwrap();
        let fwd = r.plan().forward();
        r.submit(fwd).unwrap();
        r.as_mut()
    }
}

#[test]
fn cuda_conv_parity() {
    let Some(settings) = cuda_settings() else {
        return;
    };
    let width = 64usize;
    let cases = [
        (4u64, 1u32, false, 0u8, false),
        (4, 1, false, 2, true),
        (4, 1, true, 1, false),
        (3, 2, true, 1, false),
        (5, 3, false, 2, true),
    ];
    for (taps, dilation, dynamic, post, w_bf16) in cases {
        let g = graph_with(width as u64, taps, dilation, dynamic, post, w_bf16);
        let base_dev = Device::guess(&settings);
        let dev = if w_bf16 {
            base_dev.pinned(Pins::all(BF16_FORM))
        } else {
            base_dev
        };
        let mut draws = Noise(0xC001_0000 ^ (taps << 8) ^ u64::from(post));
        let (mut store, mut runner): (Store, Option<Box<dyn Run>>) = (Store::default(), None);
        let static_w = w_bf16.then(|| {
            let raw = noise(vec![width, taps as usize], &mut draws);
            Tensor::f32(
                vec![width, taps as usize],
                BF16_FORM.roundtrip(raw.floats().unwrap()),
            )
        });
        let mut batches = launches();
        batches.push([run_of(0, 0, 13), vec![(0, 12)], run_of(0, 13, 20)].concat());
        batches.push([run_of(0, 1, 12), vec![(1, 0), (0, 12)], run_of(0, 13, 20)].concat());
        batches.push(run_of(2, 0, 1));
        batches.push([run_of(0, 33, 8), run_of(1, 1, 8), run_of(3, 0, 8)].concat());
        for (bi, at) in batches.iter().enumerate() {
            let mut inputs = feeds_with(at, width, taps as usize, dynamic, &mut draws);
            if w_bf16 {
                inputs.remove(1);
            }
            if post == 2 {
                inputs.push(noise(vec![at.len(), width], &mut draws));
            }
            let weights = static_w.as_slice();
            let want = run_kept(&g, weights, &mut store, 0, &inputs).unwrap();
            let plan = lower(&g, 0, &sizes(at.len()), &dev).unwrap();
            let span_rows = if dev.platform.arch == "sm_121" {
                28
            } else {
                65
            };
            let want_name = match (at.len() >= span_rows, w_bf16) {
                (true, true) => "conv_span_cuda_bf16",
                (true, false) => "conv_span_cuda",
                (false, true) => "conv_rows_cuda_bf16",
                (false, false) => "conv_rows_cuda",
            };
            assert!(
                plan.steps.iter().any(|s| s.kernel.name() == want_name),
                "batch={bi} rows={}: expected {want_name}",
                at.len()
            );
            let got = run_step_w(&mut runner, plan, &settings, static_w.as_ref(), &inputs);
            let off = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
            let tol = if w_bf16 { 1e-2 } else { 1e-4 };
            assert!(
                off <= tol,
                "batch={bi} taps={taps} dil={dilation} dyn={dynamic} post={post} bf16={w_bf16}: off={off:e}"
            );
        }
    }
}

#[test]
fn cuda_conv_commit_sentinel() {
    let dev = cuda_dev("sm_120");
    let g = graph_with(64, 4, 1, false, 0, false);
    for (rows, want_name, peek_launches) in [
        (32u64, "conv_rows_cuda", 1usize),
        (128, "conv_span_cuda", 1),
    ] {
        let peek_sizes = [(Seqs, 4), (Rows, rows), (PEEK, 1)];
        let plan = lower(&g, 0, &peek_sizes, &dev).unwrap();
        assert_eq!(plan.promotes, 0);
        let peek_step = plan
            .steps
            .iter()
            .find(|s| s.kernel.name() == want_name)
            .expect("peek cuda conv");
        assert!(peek_step.kernel.no_spare());
        assert_eq!(peek_step.kernel.launches(peek_step).len(), peek_launches);
        let cmt_steps = &plan.steps[plan.commit()];
        let cmt_step = cmt_steps
            .iter()
            .find(|s| s.kernel.name() == want_name)
            .expect("commit cuda conv");
        assert_eq!(
            cmt_step.kernel.launches(cmt_step).len(),
            1,
            "commit step must only launch state update"
        );
    }

    let Some(settings) = cuda_settings() else {
        return;
    };
    let live_dev = Device::guess(&settings);
    let mut draws = Noise(0xBEEF_1259);
    let mut ctx = Ctx::new(&g, &live_dev, &settings);

    // Multi-chunk prefill exercises parallel ballot scan.
    let prefill = run_of(0, 0, 300);
    ctx.check(
        &feeds_with(&prefill, 64, 4, false, &mut draws),
        prefill.len(),
        "prefill",
    );

    // Peek across slots, then commit with sentinel rejected slots.
    let mut verify = run_of(0, 300, 16);
    verify.extend(run_of(1, 0, 16));
    let verify_in = feeds_with(&verify, 64, 4, false, &mut draws);
    let r = ctx.peek(&verify_in, 32);

    let keep: Vec<bool> = (0..32).map(|i| i < 5 || (16..22).contains(&i)).collect();
    let masked: Vec<u8> = verify
        .iter()
        .zip(&keep)
        .flat_map(|(&(s, _), &k)| if k { s } else { u32::MAX }.to_le_bytes())
        .collect();
    let slots_buf = r.plan().inputs[2];
    r.held_mut().upload_at(slots_buf, 0, &masked).unwrap();
    let cmt_range = r.plan().commit();
    r.bind(COMMIT, 32);
    r.submit(cmt_range).unwrap();

    // Advance reference interpreter by only the kept rows.
    let mut kept_x = Vec::new();
    let mut kept_s = Vec::new();
    let mut kept_p = Vec::new();
    let vx = verify_in[0].floats().unwrap();
    for (i, (&(s, p), &k)) in verify.iter().zip(&keep).enumerate() {
        if k {
            kept_x.extend_from_slice(&vx[i * 64..(i + 1) * 64]);
            kept_s.push(s);
            kept_p.push(p);
        }
    }
    let kn = kept_s.len();
    let kept_in = vec![
        Tensor::f32(vec![kn, 64], kept_x),
        verify_in[1].clone(),
        Tensor::u32(vec![kn], kept_s),
        Tensor::u32(vec![kn], kept_p),
    ];
    let _ = run_kept(&g, &[], &mut ctx.store, 0, &kept_in).unwrap();

    // Follow-up batch checks committed state for slots 0 and 1.
    let mut next = run_of(0, 305, 16);
    next.extend(run_of(1, 6, 16));
    let next_in = feeds_with(&next, 64, 4, false, &mut draws);
    ctx.check(&next_in, next.len(), "post-commit sentinel");
}

#[test]
fn cuda_conv_rows48_commit() {
    let g = graph_with(64, 4, 1, false, 2, false);
    let plan = lower(
        &g,
        0,
        &[(Seqs, 4), (Rows, 48), (PEEK, 1)],
        &cuda_dev("sm_120"),
    )
    .unwrap();
    let cmt_entry = plan.steps[plan.commit()]
        .iter()
        .find_map(|s| match s.kernel.source() {
            Source::Fixed { entry, .. } if s.kernel.name() == "conv_rows_cuda" => Some(entry),
            _ => None,
        })
        .expect("cc_commit32 step");
    assert_eq!(cmt_entry, "cc_commit32");

    let Some(settings) = cuda_settings() else {
        return;
    };
    let live_dev = Device::guess(&settings);
    let mut draws = Noise(0xC048_2026);
    let mut ctx = Ctx::new(&g, &live_dev, &settings);

    // 48-row post=2 forward parity across four slots.
    let batch: Vec<(u32, u32)> = (0..4).flat_map(|s| run_of(s, 0, 12)).collect();
    ctx.check(
        &feeds_res(&batch, &mut draws),
        batch.len(),
        "48-row post=2 forward",
    );

    // Peek and commit duplicate positions and mid-batch reset.
    let mut verify = vec![(0, 12), (0, 12), (0, 13), (1, 12), (1, 0), (1, 0), (1, 1)];
    verify.extend(run_of(2, 12, 8));
    verify.extend(run_of(3, 12, 25));
    let vin = feeds_res(&verify, &mut draws);
    let r = ctx.peek(&vin, verify.len());
    let cmt = r.plan().commit();
    r.bind(COMMIT, verify.len() as u32);
    r.submit(cmt).unwrap();
    let _ = run_kept(&g, &[], &mut ctx.store, 0, &vin).unwrap();

    // Follow-up verifies committed state for all four slots.
    let next: Vec<(u32, u32)> = [(0, 14), (1, 2), (2, 20), (3, 37)]
        .into_iter()
        .flat_map(|(s, p)| run_of(s, p, 4))
        .collect();
    ctx.check(
        &feeds_res(&next, &mut draws),
        next.len(),
        "48-row commit edge",
    );

    // Partial warp width=64 with duplicate and reset past lane 15.
    let mut late = run_of(0, 0, 16);
    late.extend([(0, 15), (0, 16), (0, 0), (0, 1)]);
    ctx.check(
        &feeds_res(&late, &mut draws),
        late.len(),
        "partial-warp forward",
    );
    let tail = run_of(0, 2, 4);
    ctx.check(
        &feeds_res(&tail, &mut draws),
        tail.len(),
        "partial-warp state",
    );

    // Single and duplicate u32::MAX positions match across Stores and Peek+Commit.
    for (tag, case) in [
        ("single-max", vec![(0, u32::MAX)]),
        ("dup-max", vec![(0, u32::MAX), (0, u32::MAX)]),
    ] {
        let follow = run_of(0, 10, 4);
        ctx.check(
            &feeds_res(&case, &mut draws),
            case.len(),
            &format!("{tag} stores fwd"),
        );
        ctx.check(
            &feeds_res(&follow, &mut draws),
            follow.len(),
            &format!("{tag} stores state"),
        );

        let pin = feeds_res(&case, &mut draws);
        let want_p = run_kept(&g, &[], &mut ctx.store, 0, &pin).unwrap();
        let r = ctx.peek(&pin, case.len());
        let got_p = r.read(r.plan().outputs[0].slot).unwrap();
        close(&got_p, &want_p[0], 1e-4, &format!("{tag} peek forward"));
        let cmt = r.plan().commit();
        r.bind(COMMIT, case.len() as u32);
        r.submit(cmt).unwrap();

        ctx.check(
            &feeds_res(&follow, &mut draws),
            follow.len(),
            &format!("{tag} peek+cmt"),
        );
    }
}

#[derive(Clone, Debug)]
struct LegacyRowsCommit {
    fwd: KernelRef,
    out_slot: Slot,
    seqs: usize,
    width: usize,
}

impl Kernel for LegacyRowsCommit {
    fn name(&self) -> &'static str {
        "conv_rows_cuda_legacy_commit"
    }

    fn source(&self) -> Source {
        self.fwd.source()
    }

    fn launches(&self, step: &Step) -> Vec<Launch> {
        let state = step.read(step.reads.len() - 1);
        vec![Launch {
            args: vec![
                step.read(0),
                step.read(1),
                step.read(2),
                step.read(3),
                step.read(0),
                state.clone(),
                Arg::Buffer(self.out_slot, Extent::Fixed(0)),
                state,
                Arg::value(&1.0f32),
                Arg::size(Keeping::Commits.rows(Extent::Fixed(16))),
                Arg::count(self.seqs),
                Arg::count(self.width),
                Arg::count(4),
                Arg::count(1),
                Arg::count(0),
                Arg::count(2),
            ],
            shape: Shape::Grid {
                across: self.seqs * self.width.div_ceil(128),
                down: 1,
                threads: 32,
            },
        }]
    }
}

#[test]
fn cuda_conv_legacy_commit() {
    let Some(settings) = cuda_settings() else {
        return;
    };
    let live_dev = Device::guess(&settings);
    let g = graph_with(64, 4, 1, false, 0, false);
    let mut draws = Noise(0xC022_2026);
    let mut store = Store::default();

    let batch = run_of(0, 0, 16);
    let bin = feeds_with(&batch, 64, 4, false, &mut draws);
    let want = run_kept(&g, &[], &mut store, 0, &bin).unwrap();
    let mut plan = lower(&g, 0, &[(Seqs, 4), (Rows, 16), (PEEK, 1)], &live_dev).unwrap();
    let out_slot = plan.outputs[0].slot;
    let fwd = plan.steps[plan.forward()]
        .iter()
        .find(|s| {
            matches!(
                s.kernel.source(),
                Source::Fixed {
                    entry: "cc_rows32_f32_s",
                    ..
                }
            )
        })
        .expect("cc_rows32_f32_s forward step")
        .kernel
        .clone();
    let cmt_idx = plan.commit().start
        + plan.steps[plan.commit()]
            .iter()
            .position(|s| s.kernel.name() == "conv_rows_cuda")
            .expect("commit step");
    plan.steps[cmt_idx].kernel = KernelRef::new(LegacyRowsCommit {
        fwd,
        out_slot,
        seqs: 4,
        width: 64,
    });
    let mut runner = open(plan, &settings).unwrap();
    let bv: Vec<_> = bin.iter().map(Tensor::view).collect();
    runner.feed(&bv).unwrap();
    let fwd = runner.plan().forward();
    runner.submit(fwd).unwrap();
    let before = runner.read(out_slot).unwrap();
    let cmt = runner.plan().commit();
    runner.bind(COMMIT, 16);
    runner.submit(cmt).unwrap();
    let after = runner.read(out_slot).unwrap();
    assert_eq!(
        before.floats().unwrap(),
        after.floats().unwrap(),
        "mode=2 must not write out"
    );
    assert!(max_abs_diff(before.floats().unwrap(), want[0].floats().unwrap()) < 1e-4);

    // Follow-up confirms mode=2 committed kept state.
    let next = run_of(0, 16, 4);
    let nin = feeds_with(&next, 64, 4, false, &mut draws);
    let mut ctx = Ctx {
        g: &g,
        dev: &live_dev,
        settings: &settings,
        store,
        runner: Some(runner),
    };
    ctx.check(&nin, next.len(), "legacy mode=2 state mismatch");
}

#[test]
fn cuda_conv_peek_promote() {
    let Some(settings) = cuda_settings() else {
        return;
    };
    let live_dev = Device::guess(&settings);
    let width = 64usize;
    for (taps, dilation) in [(4u64, 1u32), (3, 2)] {
        let g = graph_with(width as u64, taps, dilation, false, 0, false);
        let mut draws = Noise(0x50A7_0000 ^ (taps << 8) ^ u64::from(dilation));
        let mut ctx = Ctx::new(&g, &live_dev, &settings);

        // Prefill slot 0 so kept conv state is non-zero.
        let prefill = run_of(0, 0, 12);
        let prefill_in = feeds_with(&prefill, width, taps as usize, false, &mut draws);
        ctx.check(&prefill_in, prefill.len(), "prefill");

        // Verify under Peeks, then promote spare into state.
        let verify = run_of(0, 12, 8);
        let verify_in = feeds_with(&verify, width, taps as usize, false, &mut draws);
        let peek_plan = lower(&g, 0, &[(Seqs, 4), (Rows, 8), (PEEK, 1)], &live_dev).unwrap();
        let peek_idx = peek_plan
            .steps
            .iter()
            .position(|s| s.kernel.name() == "conv_rows_cuda")
            .expect("conv_rows_cuda peek step");
        let spare = peek_plan.steps[peek_idx].also[0];
        let promote = peek_plan.promote();
        assert!(!promote.is_empty(), "expected promote step for Peeks spare");

        let runner = ctx.runner.as_mut().unwrap();
        runner.replan(&peek_plan).unwrap();
        // Poison spare so unwritten Peeks state fails deterministically.
        let poison: Vec<u8> = vec![123.5f32; spare.len]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        runner.held_mut().upload_at(spare, 0, &poison).unwrap();

        let v_views: Vec<_> = verify_in.iter().map(Tensor::view).collect();
        runner.feed(&v_views).unwrap();
        let fwd = runner.plan().forward();
        runner.submit(fwd).unwrap();
        runner.bind(COMMIT, verify.len() as u32);
        runner.submit(promote).unwrap();

        // Advance reference interpreter by the accepted block.
        let _ = run_kept(&g, &[], &mut ctx.store, 0, &verify_in).unwrap();

        // Follow-up step reads promoted state for slot 0.
        let next = run_of(0, 20, 8);
        let next_in = feeds_with(&next, width, taps as usize, false, &mut draws);
        ctx.check(
            &next_in,
            next.len(),
            &format!("post-promote taps={taps} dil={dilation}"),
        );
    }
}

#[test]
fn cuda_conv_legacy_override() {
    let Some(mut settings) = cuda_settings() else {
        return;
    };
    let dir = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("tessera-conv-legacy-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    for kind in ["span", "rows"] {
        for form in ["f32", "bf16"] {
            for dyn_s in ["s", "d"] {
                let legacy = format!("cuda_conv_{kind}_{form}_{dyn_s}");
                std::fs::write(dir.join(format!("{legacy}.cu")), "INVALID LEGACY OVERRIDE;")
                    .unwrap();
                std::fs::write(
                    dir.join(format!("{legacy}.launch.toml")),
                    "block = [128, 1, 1]\n",
                )
                .unwrap();
            }
        }
    }
    settings.kernels = Some(dir.clone());
    let live_dev = Device::guess(&settings);
    let g = graph_with(256, 4, 1, false, 0, false);
    let mut draws = Noise(0x1E6A_C400);
    for at in [run_of(0, 0, 80), run_of(0, 0, 16)] {
        let mut ctx = Ctx::new(&g, &live_dev, &settings);
        let inputs = feeds_with(&at, 256, 4, false, &mut draws);
        ctx.check(
            &inputs,
            at.len(),
            &format!("legacy override rows={}", at.len()),
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}
