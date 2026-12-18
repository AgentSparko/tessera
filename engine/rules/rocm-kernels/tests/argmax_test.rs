//! Selection and ROCm GPU parity tests for top-k kernels.

use tessera_device::module_text;
use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::Platform;
use tessera_graph::DimName::{self, Experts, Hidden, Rows, TopK, Vocab};
use tessera_graph::{Act, DType, Dim, EntryKind, Graph, Op, PathSeg, Port, Role, TensorType};
use tessera_interp::{Tensor, run};
use tessera_kernels::batched::Batched;
use tessera_lower::form::{BF16_FORM, F32_FORM, Pins};
use tessera_lower::module::module;
use tessera_lower::{
    Device, Draft, Kernel, KernelRef, Launch, Limits, Rule, Settings, Source, Step, T, Term, Tree,
    lower,
};
use tessera_rocm_kernels as _;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::Scratch;
use tessera_trace::{Embed, Model, Weights};

const WIDTH: DimName = DimName::named("Width");
const UNPAD: DimName = DimName::named("Unpad");

fn rocm_device(name: &str) -> Device {
    Device::guess(&Settings::default()).on(Platform {
        backend: "rocm".into(),
        name: name.into(),
        memory: 96 << 30,
        integrated: true,
        limits: Limits {
            lanes: 32,
            ..Limits::default()
        },
        ..Platform::default()
    })
}

fn argmax_graph(rows: usize, width: usize, dtype: DType) -> Graph {
    let m = Model::new(vec![
        Dim::fixed(Rows, rows as u64),
        Dim::fixed(WIDTH, width as u64),
        Dim::fixed(TopK, 1),
    ]);
    let [x] = m.entry(
        EntryKind::Step,
        [Port {
            role: Role::Logits,
            ty: TensorType::new([Rows, WIDTH], dtype),
        }],
    );
    let out = x.top_k(TopK);
    m.finish([(Role::Tokens, &out)])
}

#[test]
fn rocm_argmax_lowers() {
    let src = module_text(module("kernels/argmax", tessera_lower::Backend::Rocm).unwrap());
    assert!(src.contains("rocm_argmax_row"));
    assert!(src.contains("rocm_argmax_part"));
    assert!(src.contains("rocm_argmax_fin"));

    let steps = |rows, width, dtype| -> Vec<&'static str> {
        let g = argmax_graph(rows, width, dtype);
        let plan = lower(&g, 0, &[], &rocm_device("gfx1151")).unwrap();
        plan.steps.iter().map(|s| s.kernel.name()).collect()
    };
    // Split-width path for few rows and large unaligned vocab.
    assert_eq!(
        steps(1, 200_058, DType::F32),
        vec!["rocm_argmax_part", "rocm_argmax_fin"]
    );
    assert_eq!(
        steps(8, 200_058, DType::Bf16),
        vec!["rocm_argmax_part", "rocm_argmax_fin"]
    );
    // Single-launch path for >=32 rows or small widths.
    assert_eq!(steps(64, 200_058, DType::F32), vec!["rocm_argmax_row"]);
    assert_eq!(steps(32, 200_058, DType::Bf16), vec!["rocm_argmax_row"]);
    assert_eq!(steps(4, 513, DType::F32), vec!["rocm_argmax_row"]);
}

#[test]
fn rocm_argmax_parity() {
    if picked() != Some(Backend::Rocm) {
        return;
    }
    let Some(settings) = runs()
        .into_iter()
        .find(|s| s.backend != tessera_lower::Pick::Host)
    else {
        return;
    };
    let device = Device::guess(&settings);
    for (rows, width) in [(1, 200_058), (8, 16_387), (32, 200_058), (64, 1_027)] {
        let g = argmax_graph(rows, width, DType::F32);
        let mut data: Vec<f32> = (0..rows * width)
            .map(|i| (((i as u32).wrapping_mul(2_654_435_761)) as i32 as f32) * 1e-8)
            .collect();
        // Inject tie-break and NaN edge cases on row 0.
        data[3] = 42.0;
        data[width - 2] = 42.0;
        data[0] = f32::NAN;
        let x = Tensor::f32(vec![rows, width], data);
        let want = run(&g, &[], 0, std::slice::from_ref(&x)).unwrap()[0]
            .view()
            .to_u32()
            .unwrap();
        let plan = lower(&g, 0, &[], &device).unwrap();
        let mut runner = open(plan, &settings).unwrap();
        let got = runner.run(&[x.view()]).unwrap()[0].view().to_u32().unwrap();
        assert_eq!(got, want, "mismatch on {rows}x{width}");
    }
}

fn lmhead_graph(rows: u64, k: u64, vocab: u64, unpadded: u64, cap: Option<f32>) -> Graph {
    let m = Model::new(vec![
        Dim::fixed(Rows, rows),
        Dim::fixed(Hidden, k),
        Dim::fixed(Vocab, vocab),
        Dim::fixed(UNPAD, unpadded),
        Dim::fixed(TopK, 1),
    ]);
    let head = Embed::declare(&m, &mut Vec::new(), &[Vocab.into(), Hidden.into()]);
    let [x] = m.entry(
        EntryKind::Step,
        [Port {
            role: Role::Logits,
            ty: TensorType::new([Rows, Hidden], DType::F32),
        }],
    );
    let mut logits = x.unembed(&head);
    if unpadded < vocab {
        logits = logits.slice(1, 0u64, UNPAD);
    }
    if let Some(c) = cap {
        logits = logits.scale(c.recip()).act(Act::Tanh).scale(c);
    }
    m.finish([(Role::Tokens, &logits.top_k(TopK))])
}

#[test]
fn rocm_lmhead_lowers() {
    let own = module_text(module("kernels/lmhead", tessera_lower::Backend::Rocm).unwrap());
    let argmax = module_text(module("kernels/argmax", tessera_lower::Backend::Rocm).unwrap());
    assert!(own.contains("rocm_lmhead_part") && own.contains("rocm_lmhead_fin"));
    // Both texts take the peak reductions from the header.
    assert!(own.contains("argmax_peaks") && argmax.contains("argmax_peaks"));
    assert!(!argmax.contains("rocm_lmhead"));

    let dev = rocm_device("gfx1151").pinned(Pins::all(BF16_FORM));
    for (rows, vocab, unpadded, cap) in [
        (1, 201_024, 200_058, Some(30.0)),
        (8, 201_024, 200_058, Some(30.0)),
        (4, 16_384, 16_384, None),
    ] {
        let plan = lower(
            &lmhead_graph(rows, 2304, vocab, unpadded, cap),
            0,
            &[],
            &dev,
        )
        .unwrap();
        let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        let fused = names.contains(&"rocm_lmhead_part") && names.contains(&"rocm_lmhead_fin");
        assert!(fused, "rows={rows} got {names:?}");
    }
}

#[test]
fn rocm_lmhead_parity() {
    if picked() != Some(Backend::Rocm) {
        return;
    }
    let Some(settings) = runs()
        .into_iter()
        .find(|s| s.backend != tessera_lower::Pick::Host)
    else {
        return;
    };
    let file = module("kernels/lmhead", tessera_lower::Backend::Rocm).unwrap();
    let (k, vocab, unpadded) = (256usize, 20_104usize, 20_058usize);
    for (tune, rows) in file.sweep().iter().flat_map(|t| [(t, 1), (t, 8)]) {
        // Under a smaller `rows` knob the rule declines the site.
        let most = tune.iter().find_map(|t| t.strip_prefix("lmhead:rows="));
        if most.is_some_and(|v| rows > v.parse().unwrap()) {
            continue;
        }
        let g = lmhead_graph(
            rows as u64,
            k as u64,
            vocab as u64,
            unpadded as u64,
            Some(30.0),
        );
        let x: Vec<f32> = (0..rows * k)
            .map(|i| (((i * 37) % 101) as f32 - 50.0) * 0.02)
            .collect();
        let mut w: Vec<f32> = (0..vocab * k)
            .map(|i| (((i * 19 + 7) % 89) as f32 - 44.0) * 0.015)
            .collect();
        // Row winners sit at chunk edges and the slice end.
        let wins = [20_057usize, 63, 64, 127, 10_001, 19_999, 20_056, 0];
        for (r, col) in wins.into_iter().take(rows).enumerate() {
            for j in 0..k {
                w[col * k + j] = if x[r * k + j] >= 0.0 { 0.5 } else { -0.5 };
            }
        }
        let xt = Tensor::f32(vec![rows, k], x);
        let wt = Tensor::f32(vec![vocab, k], BF16_FORM.roundtrip(&w));
        let want = run(&g, std::slice::from_ref(&wt), 0, std::slice::from_ref(&xt)).unwrap()[0]
            .view()
            .to_u32()
            .unwrap();
        let mut dev = Device::guess(&settings).pinned(Pins::all(BF16_FORM));
        for knob in tune {
            dev.knobs.parse(knob).unwrap();
        }
        let plan = lower(&g, 0, &[], &dev).unwrap();
        let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        assert!(names.contains(&"rocm_lmhead_part"), "{tune:?}: {names:?}");
        let mut runner = open(plan, &settings).unwrap();
        runner.load(0, wt.view()).unwrap();
        let got = runner.run(&[xt.view()]).unwrap()[0]
            .view()
            .to_u32()
            .unwrap();
        assert_eq!(got, want, "{tune:?} rows={rows}");
    }
}

/// A stale cost file's launch, timed with two sizes.
#[derive(Debug)]
struct Stale;

impl Kernel for Stale {
    fn name(&self) -> &'static str {
        "rocm_argmax_part"
    }
    fn source(&self) -> Source {
        Source::only(tessera_lower::Backend::Rocm, "", "rocm_argmax_part")
    }
    fn launches(&self, _: &Step) -> Vec<Launch> {
        Vec::new()
    }
    fn sizes(&self) -> Vec<usize> {
        vec![8, 200_058]
    }
}

#[test]
fn stale_cost_apart() {
    let dev = rocm_device("Radeon 8060S Graphics");
    let part = |dtype| {
        let plan = lower(&argmax_graph(8, 200_058, dtype), 0, &[], &dev).unwrap();
        let mut steps = plan.steps.into_iter();
        steps
            .find(|s| s.kernel.name() == "rocm_argmax_part")
            .unwrap()
    };
    let (a, b) = (part(DType::F32), part(DType::Bf16));
    let len = a.write.len;
    // Both launches share the timed key.
    assert_eq!(a.kernel.identity(), b.kernel.identity());
    assert_eq!((a.kernel.sizes(), len), (b.kernel.sizes(), b.write.len));
    assert_eq!(a.kernel.work(len).to_bits(), b.kernel.work(len).to_bits());
    // A cost file from a build with another size list.
    let (mut old, mut stale) = (dev.clone(), a.clone());
    stale.kernel = KernelRef::new(Stale);
    old.fit([(&stale, 1e-3)]);
    let dir = Scratch::new("rocm-stale-cost");
    let file = dir.join("cost.json");
    old.save(&file).unwrap();
    let load = || Device::load(&file).unwrap();
    let (fa, fb, warm) = (load(), load(), load());
    assert!(warm.known(&stale), "the stale sample survives loading");
    let price = |d: &Device, s: &Step| d.seconds(&*s.kernel, s.write.len);
    let want = price(&fb, &b);
    assert_ne!(price(&fa, &a), want, "f32 and bf16 logits price apart");
    price(&warm, &a);
    assert_eq!(price(&warm, &b), want, "a's price under b's key");
}

// Give the planner a standalone matmul for absorbed roots.
static MATMUL: Rule = Rule {
    name: "test_matmul",
    module: module_path!(),
    propose: &(router_matmul as tessera_lower::rule::ProposeFn),
};

fn router_matmul(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let n = tree.node(at);
    if n.term != Term::Op(Op::Matmul) {
        return None;
    }
    let len = tree.elements(at);
    let mm = Batched {
        len,
        n: len,
        k: tree.elements(n.args[0]),
        x_rows: 1,
        batches: 1,
    };
    Some(vec![Draft::new(mm, n.args.clone(), len)])
}

fn sigmoid_router(logit_bias: bool, dtype: DType) -> Graph {
    let m = Model::new(vec![
        Dim::fixed(Rows, 1),
        Dim::fixed(Experts, 512),
        Dim::fixed(Hidden, 3072),
        Dim::fixed(TopK, 10),
    ]);
    let weight = m.weight(
        &[PathSeg::Field("weight".into())],
        TensorType::new([Experts, Hidden], dtype),
    );
    let bias = m.weight(
        &[PathSeg::Field("bias".into())],
        TensorType::new([Experts], dtype),
    );
    let [x] = m.entry(
        EntryKind::Step,
        [Port {
            role: Role::Tokens,
            ty: TensorType::new([Rows, Hidden], dtype),
        }],
    );
    let logits = x.matmul_rows(&weight);
    let scores = logits.act(Act::Sigmoid);
    let keys = if logit_bias { &logits } else { &scores };
    let ids = keys.add(&bias).top_k(TopK);
    let gates = scores.take(&ids).unit_sum().scale(3.16);
    m.finish([(Role::Logits, &gates), (Role::Positions, &ids)])
}

#[test]
fn sigmoid_selection() {
    for (arch, fused) in [("gfx1151", true), ("gfx942", false)] {
        let device = Device::default().on(Platform::preset("rocm", arch).unwrap());
        for form in [BF16_FORM, F32_FORM] {
            let pins = Pins::all(form).activations(form).outputs(form);
            let dev = device.clone().adding(&MATMUL).pinned(pins);
            for logit in [false, true] {
                let plan = lower(&sigmoid_router(logit, form.dtype()), 0, &[], &dev).unwrap();
                let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
                assert_eq!(
                    names.contains(&"rocm_route_gemv"),
                    fused,
                    "{arch} {names:?}"
                );
                if fused {
                    assert_eq!(names.len(), 1);
                }
            }
        }
    }
}

#[test]
fn sigmoid_parity() {
    let Some(settings) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Rocm)) else {
        return;
    };
    let dev = Device::guess(&settings);
    if dev.platform.limits.lanes != 32 {
        return;
    }

    let mut w = vec![0.0; 512 * 3072];
    for (i, value) in [(510, 1.0), (511, -1.0)] {
        w[i * 3072 + 1024..(i + 1) * 3072].fill(value / 2048.0);
    }
    let weights = Tensor::f32(vec![512, 3072], w);
    let mut bias = vec![0.0; 512];
    bias[511] = 1.5;
    let bias = Tensor::f32(vec![512], bias);
    for (form, wf) in [
        (F32_FORM, BF16_FORM),
        (BF16_FORM, BF16_FORM),
        (F32_FORM, F32_FORM),
        (BF16_FORM, F32_FORM),
    ] {
        let x = Tensor::from_bytes(vec![1, 3072], form.dtype(), &form.pack(&[1.0; 3072]));
        let pins = Pins::all(wf).activations(form).outputs(form);
        let device = dev.clone().adding(&MATMUL).pinned(pins);
        for logit in [false, true] {
            let plan = lower(&sigmoid_router(logit, form.dtype()), 0, &[], &device).unwrap();
            assert_eq!(plan.steps[0].kernel.name(), "rocm_route_gemv");
            let mut runner = open(plan, &settings).unwrap();
            runner.load(0, weights.view()).unwrap();
            runner.load(1, bias.view()).unwrap();
            let got = runner.run(&[x.view()]).unwrap();
            let mut ids = [511, 510, 0, 1, 2, 3, 4, 5, 6, 7];
            let mut sc = [0.5; 10];
            sc[0] = 1.0 / (1.0 + 1.0f32.exp());
            sc[1] = 1.0 - sc[0];
            if logit {
                ids.swap(0, 1);
                sc.swap(0, 1);
            }
            assert_eq!(got[1].view().to_u32().unwrap(), ids);
            let sc = form.roundtrip(&sc);
            let sum: f32 = sc.iter().sum();
            let norm: Vec<_> = sc.iter().map(|s| s / sum).collect();
            let scaled: Vec<_> = form.roundtrip(&norm).iter().map(|g| g * 3.16).collect();
            let gates = got[0].view().to_f32().unwrap();
            let err = tessera_testkit::max_abs_diff(&gates, &form.roundtrip(&scaled));
            eprintln!(
                "x={} w={} logit={logit} max_abs={err}",
                form.name(),
                wf.name()
            );
            assert!(err < 1e-6, "{gates:?} max_abs={err}");
        }
    }
}
