//! Each rule's plans, and its launches against the CPU interpreter.

use tessera_attention as _;
use tessera_kernels as _;
use tessera_linear as _;
use tessera_tree_attn as _;

use std::slice::from_ref;
use tessera_graph::DimName::{Context, HeadDim, Heads, Hidden, Rows, Seqs};
use tessera_graph::Stage;
use tessera_graph::{DType, Dim, DimName, Graph, NodeId, TensorType, cut, verify};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM, Load};
use tessera_lower::{
    Cache, Device, Error, Limits, Pins, Plan, Platform, Settings, T, Term, Tree, Unsupported, View,
    Wants, lower, rules,
};
use tessera_rule_cases::testing::{self, cuda_gpu, names, reverse_pages, rule_step};
use tessera_run::open;
use tessera_run_device::testing::{host, lockstep, runs};
use tessera_testkit::graphs::{self, floats, ids};
use tessera_testkit::{Noise, fill, max_abs_diff};
use tessera_trace::{Act, EntryKind, Model, Norm, Pairs, Role, Vector, Weights, declare};

const SIZES: [(DimName, u64); 3] = [(Seqs, 2), (Rows, 3), (Context, 5)];

/// The bounds every shared graph here is built with.
fn dims() -> Vec<Dim> {
    vec![
        Dim::bounded(Seqs, 4),
        Dim::bounded(Rows, 8),
        Dim::bounded(Context, 16),
    ]
}

/// Entry 0 against the interpreter. Returns the largest difference.
fn gap(g: &Graph, inputs: &[Tensor], device: &Device, settings: &Settings) -> f32 {
    let want = run(g, &[], 0, inputs).unwrap();
    let plan = || lower(g, 0, &SIZES, device).unwrap();
    let mut runners = vec![open(plan(), settings).unwrap()];
    // The host also runs each tree in lockstep.
    if settings.gpu().is_none() {
        runners.push(lockstep(plan(), settings).unwrap());
    }
    let feeds: Vec<View> = inputs.iter().map(Tensor::view).collect();
    let mut worst = 0.0f32;
    for runner in &mut runners {
        let got = runner.run(&feeds).unwrap().remove(0);
        worst = worst.max(match want[0].dtype() {
            // Indices must match exactly.
            DType::U32 if got.indices().unwrap() == want[0].indices().unwrap() => 0.0,
            DType::U32 => f32::INFINITY,
            _ => max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap()),
        });
    }
    worst
}

/// A norm weight and bias.
#[derive(Weights)]
struct LnW {
    #[shape(Hidden)]
    w: Norm,
    #[shape(Hidden)]
    b: Vector,
}

fn port(role: Role, ty: TensorType) -> tessera_trace::Port {
    tessera_trace::Port { role, ty }
}

/// The rules this crate registers.
fn ours() -> Vec<&'static tessera_lower::Rule> {
    let ours = rules().into_iter();
    ours.filter(|r| r.module.starts_with("tessera_kernels::"))
        .collect()
}

/// Residual add, center, RMS norm and bias.
fn layer_norm_graph(d: &[Dim], width: u64) -> Graph {
    let mut dims = d.to_vec();
    dims.push(Dim::fixed(Hidden, width));
    let m = Model::new(dims);
    let lw: LnW = declare(&m);
    let [a, b] = m.entry(
        EntryKind::Forward,
        [floats([Seqs, Rows, Hidden]), floats([Seqs, Rows, Hidden])],
    );
    let sum = a.add(&b);
    let ln = sum.center().rms_norm(&lw.w, 1e-6).add_vector(&lw.b);
    m.finish([(Role::Logits, &ln.add(&sum))])
}

/// Every rule's launches under `settings`. Returns the rules used.
fn rules_match(settings: &Settings) -> Vec<&'static str> {
    let d = dims();
    // Rows of 600: more entries than threads for the argmax.
    let graphs = [
        graphs::rows(&d, 32),
        graphs::rows(&d, 600),
        graphs::attention(&d, [2, 2, 16]),
        graphs::rotation(&d),
        graphs::partial_rope(&d, 32),
        graphs::table(&d, 32, 16),
        graphs::neighbours(&d, [6, 9, 16]),
        graphs::picks(&d, 16),
        graphs::indexed(&d, [2, 16, 2]),
        graphs::indexed_rows(&d, [2, 16, 2]),
        graphs::residual_norm(&d, 32),
        graphs::residual_norm(&d, 600),
        graphs::pair_rms(&d, 32),
        graphs::pair_rms(&d, 600),
        clipped(),
        layer_norm_graph(&d, 32),
        layer_norm_graph(&d, 1024),
    ];
    let ours = ours();
    let mut used: Vec<&str> = Vec::new();
    for (g, rule) in graphs.iter().flat_map(|g| ours.iter().map(move |r| (g, r))) {
        let mut noise = Noise(7);
        let device = Device::guess(settings).favoring(rule.name);
        let plan = lower(g, 0, &SIZES, &device).unwrap();
        let mut seen: Vec<&[NodeId]> = Vec::new();
        for step in &plan.steps {
            used.extend((step.rule == rule.name).then_some(rule.name));
            if seen.contains(&&step.covers[..]) {
                continue;
            }
            seen.push(&step.covers);
            // The nodes one rule covered, as their own graph.
            let sub = cut(g, &step.covers);
            verify(&sub).unwrap();
            let ports = &sub.entries[0].inputs;
            let inputs: Vec<Tensor> = ports
                .iter()
                .map(|p| fill(&sub, &p.ty, &SIZES, &mut noise).unwrap())
                .collect();
            let off = gap(&sub, &inputs, &device, settings);
            assert!(off < 1e-4, "{:?} is off by {off:e}", step.kernel);
        }
    }
    used
}

#[test]
fn rules_match_cpu() {
    for settings in runs() {
        let used = rules_match(&settings);
        // A new rule needs a graph in `testkit::graphs`.
        for rule in ours() {
            let name = rule.name;
            assert!(used.contains(&name), "{name} is never exercised");
        }
    }
}

/// Rows clipped to length 1, then scaled by position.
fn clipped() -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Seqs, 4),
        Dim::bounded(Rows, 8),
        Dim::fixed(HeadDim, 16),
    ]);
    let ports = [floats([Seqs, Rows, HeadDim]), ids([Seqs, Rows])];
    let [x, at] = m.entry(EntryKind::Forward, ports);
    let out = x.l2_clip(1.0, 1e-3).log_scale(&at, 4.0, 0.5);
    m.finish([(Role::Logits, &out)])
}

#[test]
fn clip_scale_match() {
    // Row lengths 0 to 2.5. Positions straddle 4.
    let x: Vec<f32> = (0..96)
        .map(|i| (i / 16) as f32 * if i % 2 == 0 { 0.125 } else { -0.125 })
        .collect();
    let inputs = [
        Tensor::f32(vec![2, 3, 16], x),
        Tensor::u32(vec![2, 3], vec![0, 1, 3, 4, 9, 100]),
    ];
    let g = clipped();
    let want = run(&g, &[], 0, &inputs).unwrap();
    let tau = 1.0 + 0.5 * (101f32 / 4.0).ln();
    let last = want[0].floats().unwrap()[95];
    assert!((last + tau / (2.5 + 1e-3) * 0.625).abs() < 1e-6, "{last}");
    for settings in runs() {
        let off = gap(&g, &inputs, &Device::guess(&settings), &settings);
        assert!(off < 1e-6, "off by {off:e}");
    }
}

/// Two rotations by one set of positions, then a map.
fn rotations() -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Seqs, 4),
        Dim::bounded(Rows, 8),
        Dim::fixed(Heads, 2),
        Dim::fixed(HeadDim, 16),
    ]);
    let port = || floats([Seqs, Rows, Heads, HeadDim]);
    let [x, y, at] = m.entry(EntryKind::Forward, [port(), port(), ids([Seqs, Rows])]);
    let turn = |t: &tessera_trace::Tensor| t.rope(&at, 1e4, Pairs::Halves);
    m.finish([(Role::Logits, &turn(&x).add(&turn(&y)).act(Act::Silu))])
}

fn count(plan: &Plan, kernel: &str) -> usize {
    let named = |s: &&tessera_lower::Step| s.kernel.name() == kernel;
    plan.steps.iter().filter(named).count()
}

#[test]
fn rotations_share_angles() {
    let plan = lower(&rotations(), 0, &SIZES, &Device::guess(&host())).unwrap();
    assert_eq!((count(&plan, "angles"), count(&plan, "rope")), (1, 2));
}

#[test]
fn favoring_stays_local() {
    // Rope has no competing rule, so favoring it changes nothing.
    let g = rotations();
    let plain = lower(&g, 0, &SIZES, &Device::guess(&host())).unwrap();
    let favored = Device::guess(&host()).favoring("rope");
    assert!(
        plain == lower(&g, 0, &SIZES, &favored).unwrap(),
        "a favored rule skewed its readers' choice"
    );
}

#[test]
fn trips_are_counted() {
    // Walking a row opens a line every sixteen floats.
    let norm = tessera_kernels::RmsNorm {
        rows: 4,
        width: 64,
        eps: 1e-5,
        weighted: true,
        w_form: tessera_lower::form::F32_FORM,
    };
    let trip = tessera_lower::Kernel::load(&norm, 64).unwrap().trip;
    assert_eq!((trip.loads, trip.stores), (3.0, 1.0));
    assert!((trip.fresh - 1.0 / 16.0).abs() < 1e-9, "{trip:?}");
    assert_eq!(trip.special, 0.0, "the root lies outside the loops");
}

#[test]
fn limits_bar_kernels() {
    let g = graphs::rows(&dims(), 32);
    let guess = Device::guess(&host()).favoring("lane_norm");
    assert!(names(&lower(&g, 0, &SIZES, &guess).unwrap()).contains(&"lane_norm"));
    // A 64-lane device gets the kernel built for 64 lanes.
    let wide = Limits {
        lanes: 64,
        ..Limits::assumed()
    };
    let wide = guess.on(Platform::assumed(wide));
    let plan = lower(&g, 0, &SIZES, &wide).unwrap();
    let norm = plan.steps.iter().find(|s| s.kernel.name() == "lane_norm");
    assert_eq!(norm.unwrap().kernel.needs().lanes, 64);
    // An uncalibrated GPU picks lane_norm on wide rows.
    let wide_rows = graphs::rows(&dims(), 600);
    let plan = lower(&wide_rows, 0, &SIZES, &Device::default().on(cuda_gpu(""))).unwrap();
    assert!(names(&plan).contains(&"lane_norm"));
}

#[test]
fn cast_wide_narrow_match() {
    let forms: [(&'static dyn Load, f32); 3] =
        [(F32_FORM, 1e-5), (BF16_FORM, 2.0), (FP8_FORM, 4.0)];
    for width in [8u64, 5u64] {
        let m = Model::new(vec![Dim::bounded(Rows, 4), Dim::fixed(Hidden, width)]);
        let [x] = m.entry(EntryKind::Forward, [floats([Rows, Hidden])]);
        let g_u32 = m.finish([(Role::Tokens, &x.act(Act::Relu).cast(DType::U32))]);
        let vals: Vec<f32> = (0..3 * width as usize)
            .map(|i| match i % 4 {
                0 => 0.0,
                _ => (i as f32) * 1.5,
            })
            .collect();
        let inp_f = Tensor::f32(vec![3, width as usize], vals);
        let want_u = run(&g_u32, &[], 0, std::slice::from_ref(&inp_f)).unwrap();
        let m2 = Model::new(vec![Dim::bounded(Rows, 4), Dim::fixed(Hidden, width)]);
        let [u] = m2.entry(EntryKind::Forward, [ids([Rows, Hidden])]);
        let g_f32 = m2.finish([(Role::Logits, &u.cast(DType::F32))]);
        let inp_u = Tensor::u32(
            vec![3, width as usize],
            (0..3 * width as u32).map(|i| i * 3).collect(),
        );
        let want_f = run(&g_f32, &[], 0, std::slice::from_ref(&inp_u)).unwrap();
        for (form, tol) in forms {
            let pins = Pins::default().activations(form).outputs(form);
            for settings in runs() {
                let dev = Device::guess(&settings).pinned(pins.clone());
                let p_u = lower(&g_u32, 0, &[(Rows, 3)], &dev).unwrap();
                let mut r_u = open(p_u, &settings).unwrap();
                let got_u = r_u.run(&[inp_f.view()]).unwrap();
                if form.name() == "f32" {
                    assert_eq!(got_u[0].indices().unwrap(), want_u[0].indices().unwrap());
                }
                let p_f = lower(&g_f32, 0, &[(Rows, 3)], &dev).unwrap();
                assert_eq!(p_f.steps.len(), 1, "direct narrow cast_f32");
                let entry = p_f.steps[0].kernel.source().entry().to_string();
                assert_eq!(entry.contains("_x4"), width.is_multiple_of(4));
                let diff = testing::gap(p_f, &settings, &[], from_ref(&inp_u), &want_f);
                assert!(diff <= tol, "{entry} w={width}: {diff:e}");
            }
        }
    }
}

#[test]
fn tables_keep_forms() {
    let g = graphs::table(&dims(), 32, 16);
    let guess = Device::guess(&host());
    let narrow = guess.clone().pinned(Pins::all(BF16_FORM));
    assert!(names(&lower(&g, 0, &SIZES, &narrow).unwrap()).contains(&"gather_bf16"));
    // A table pinned f32 stays f32.
    let pins = Pins::all(BF16_FORM).pin("embed", F32_FORM);
    let plan = lower(&g, 0, &SIZES, &guess.pinned(pins)).unwrap();
    assert_eq!(names(&plan), ["gather"]);
}

#[test]
fn wide_kept_join_matches() {
    use tessera_graph::Size;
    use tessera_interp::{Store, run_kept};
    use tessera_lower::kept::{self, Layout};
    let right_dim = tessera_graph::DimName::named("Right");
    let build = |left: u64, right: u64, both: bool| {
        let m = Model::new(vec![
            Dim::bounded(Seqs, 2),
            Dim::bounded(Rows, 64),
            Dim::bounded(Context, 32),
            Dim::fixed(HeadDim, left),
            Dim {
                name: right_dim,
                size: Size::Fixed(right),
            },
        ]);
        let b_ty = if both {
            TensorType::new([Rows, right_dim], DType::F32)
        } else {
            TensorType::new([Seqs, Context, right_dim], DType::F32)
        };
        let [a_in, b_in, slots, pos] = m.entry(
            EntryKind::Step,
            [
                port(Role::Tokens, TensorType::new([Rows, HeadDim], DType::F32)),
                port(Role::Tokens, b_ty),
                port(Role::Slots, TensorType::new([Rows], DType::U32)),
                port(Role::Positions, TensorType::new([Rows], DType::U32)),
            ],
        );
        let ka = m.kept(TensorType::new([Seqs, Context, HeadDim], DType::F32));
        let a = a_in.append(&ka, [&slots, &pos]);
        let b = if both {
            let kb = m.kept(TensorType::new([Seqs, Context, right_dim], DType::F32));
            b_in.append(&kb, [&slots, &pos])
        } else {
            b_in
        };
        m.finish([(Role::Logits, &a.concat(&b))])
    };
    let mut noise = Noise(42);
    for (left, right, both, expect_x4) in [
        (16u64, 8u64, true, true),
        (12, 8, false, true),
        (7, 5, true, false),
    ] {
        let g = build(left, right, both);
        let a = noise.tensor(vec![64, left as usize]);
        let b_shape = if both {
            vec![64, right as usize]
        } else {
            vec![2, 32, right as usize]
        };
        let b = noise.tensor(b_shape);
        let slots: Vec<u32> = (0..2u32).flat_map(|s| vec![s; 32]).collect();
        let pos: Vec<u32> = (0..2).flat_map(|_| 0..32u32).collect();
        let inputs = [
            a,
            b,
            Tensor::u32(vec![64], slots),
            Tensor::u32(vec![64], pos),
        ];
        let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
        let want = run_kept(&g, &[], &mut Store::default(), 0, &inputs).unwrap();
        let sizes = [(Seqs, 2), (Rows, 64), (Context, 32)];
        let cases: [(&'static dyn Load, f32); 3] =
            [(F32_FORM, 1e-5), (BF16_FORM, 2e-2), (FP8_FORM, 2e-1)];
        for (form, tol) in cases {
            for layout in [&kept::Dense as &'static dyn Layout, &kept::PAGED16] {
                for settings in runs() {
                    let pins = Pins::default().kept(form).activations(form).outputs(form);
                    let mut dev = Device::guess(&settings).pinned(pins);
                    dev.kept = layout;
                    let plan = lower(&g, 0, &sizes, &dev).unwrap();
                    let kj = rule_step(&plan, "view", Some("kept_join")).kernel.source();
                    assert_eq!(kj.entry().contains("_x4_"), expect_x4, "{}", kj.entry());
                    assert!(plan.index_table.is_none());
                    let mut runner = open(plan, &settings).unwrap();
                    reverse_pages(&mut *runner).unwrap();
                    let got = runner.run(&views).unwrap();
                    let diff = max_abs_diff(got[0].floats().unwrap(), want[0].floats().unwrap());
                    assert!(diff < tol, "{left}+{right} {}: {diff:e}", kj.entry());
                }
            }
        }
    }
}

#[test]
fn stage_rules() {
    let rules = rules();
    for s in tessera_graph::STAGES {
        if let tessera_graph::Lower::Kernel(name) = s.facts().lower {
            assert!(rules.iter().any(|r| r.name == name), "no rule {name}");
        }
    }
}

#[test]
fn wide_strided_narrow_forms() {
    let m = Model::new(vec![Dim::bounded(Rows, 8), Dim::fixed(Hidden, 16)]);
    let [x] = m.entry(EntryKind::Forward, [floats([Rows, Hidden])]);
    let sliced = x.act(Act::Silu).slice(1, 4, 8);
    let g = m.finish([(Role::Logits, &sliced)]);
    let mut noise = Noise(7);
    let inp = fill(&g, &g.entries[0].inputs[0].ty, &[(Rows, 4)], &mut noise).unwrap();
    let want = run(&g, &[], 0, std::slice::from_ref(&inp)).unwrap();
    // Bf16 reads take the x4 copy for each output form.
    for (out, entry) in [
        (F32_FORM, "plan_strided_x4_bf16_f32"),
        (BF16_FORM, "plan_strided_x4_bf16_bf16"),
    ] {
        let pins = Pins::all(BF16_FORM).activations(BF16_FORM).outputs(out);
        let plan = lower(&g, 0, &[(Rows, 4)], &Device::default().pinned(pins)).unwrap();
        let src = rule_step(&plan, "view", None).kernel.source();
        assert_eq!(src.entry(), entry);
        if out.name() == "f32" {
            for settings in runs() {
                let diff = testing::gap(plan.clone(), &settings, &[], from_ref(&inp), &want);
                assert!(diff < 2e-2, "diff={diff:e}");
            }
        }
    }
}

#[test]
fn tiled_strided_unaligned() {
    let slice_entry = |full: u64, start: u64, width: u64, rows: u64| {
        let m = Model::new(vec![Dim::bounded(Rows, 16), Dim::fixed(Hidden, full)]);
        let [x] = m.entry(EntryKind::Forward, [floats([Rows, Hidden])]);
        let y = x.slice(1, start, width);
        let g = m.finish([(Role::Logits, &y)]);
        let plan = lower(&g, 0, &[(Rows, rows)], &Device::default()).unwrap();
        let step = plan.steps.iter().find(|s| s.rule == "view").unwrap();
        let tessera_lower::Source::Made(body) = step.kernel.source() else {
            panic!("expected Made source");
        };
        (g, plan, body)
    };
    assert_eq!(slice_entry(320, 0, 66, 4).2.entry, "plan_strided");
    assert_eq!(slice_entry(320, 4, 256, 4).2.entry, "plan_strided_x4");
    let mut noise = Noise(19);
    for (start, width, rows) in [(0u64, 258u64, 7u64), (3, 257, 5), (1, 128, 3)] {
        let (g, plan, body) = slice_entry(320, start, width, rows);
        assert_eq!(body.entry, "plan_strided_t4", "start={start} width={width}");
        let _ = body.text().render(tessera_codegen::Dialect::Cuda);
        let _ = body.text().render(tessera_codegen::Dialect::Metal);
        body.wgsl().expect("plan_strided_t4 wgsl renders");
        let inp = fill(&g, &g.entries[0].inputs[0].ty, &[(Rows, rows)], &mut noise).unwrap();
        let want = run(&g, &[], 0, std::slice::from_ref(&inp)).unwrap();
        for settings in runs() {
            let diff = testing::gap(plan.clone(), &settings, &[], from_ref(&inp), &want);
            assert_eq!(diff, 0.0, "start={start} width={width} diff={diff:e}");
        }
    }
}

#[test]
fn kernel_launch_knobs() {
    let mut knobs = tessera_lower::Knobs::default();
    knobs.parse("lane_norm:warps=4").unwrap();
    knobs.parse("lane_norm:block_rows=64").unwrap();
    knobs.parse("lane_norm:ahead=2").unwrap();
    knobs.parse("softmax:threads=64").unwrap();
    let gpu = cuda_gpu("sm_90");
    let wide = graphs::rows(&dims(), 600);
    let base = lower(&wide, 0, &SIZES, &Device::default().on(gpu.clone())).unwrap();
    let mut tuned_dev = Device::default().on(gpu.clone());
    tuned_dev.knobs = knobs.clone();
    let tuned = lower(&wide, 0, &SIZES, &tuned_dev).unwrap();
    let norm = |p: &Plan| {
        p.steps
            .iter()
            .find(|s| s.kernel.name().contains("norm"))
            .unwrap()
            .clone()
    };
    assert_ne!(
        norm(&base).kernel.identity(),
        norm(&tuned).kernel.identity()
    );
    let n = norm(&tuned).launches()[0].shape;
    assert!(matches!(n, tessera_lower::Shape::Grid { threads: 128, .. }));

    let mut sm_dev = Device::default().on(gpu).favoring("softmax");
    sm_dev.knobs = knobs;
    let sm_tuned = lower(&wide, 0, &SIZES, &sm_dev).unwrap();
    let step = rule_step(&sm_tuned, "softmax", Some("softmax"));
    assert!(matches!(
        step.launches()[0].shape,
        tessera_lower::Shape::Grid { threads: 64, .. }
    ));
}

/// Exact GELU and 2D/3D M-RoPE match the interpreter.
#[test]
fn gelu_and_mrope() {
    use tessera_graph::Shape;
    let mut noise = Noise(19);
    let cases = [
        (72u64, 2u64, 10_000.0f32, [18u32, 18, 0], false),
        (128u64, 3u64, 5_000_000.0f32, [24u32, 20, 20], true),
    ];
    for (width, axes, theta, sections, interleaved) in cases {
        #[derive(Weights)]
        struct QkW {
            #[shape(HeadDim)]
            w: Norm,
        }
        let m = Model::new(vec![
            Dim::bounded(Rows, 8),
            Dim::fixed(Heads, 2),
            Dim::fixed(HeadDim, width),
        ]);
        let qw: QkW = declare(&m);
        let xport = port(
            Role::Tokens,
            TensorType::new([Rows, Heads, HeadDim], DType::F32),
        );
        let cport_ty = TensorType::new(Shape(vec![Rows.into(), axes.into()]), DType::U32);
        let cport = port(Role::Positions, cport_ty);
        let [x, coords] = m.entry(EntryKind::Forward, [xport, cport]);
        let out =
            x.act(Act::Gelu)
                .rms_norm(&qw.w, 1e-6)
                .mrope(&coords, theta, sections, interleaved);
        let g = m.finish([(Role::Logits, &out)]);
        let rows = 5usize;
        let x_val = noise.tensor(vec![rows, 2, width as usize]);
        let c_val = Tensor::u32(
            vec![rows, axes as usize],
            (0..rows * axes as usize)
                .map(|i| (i * 3 % 17) as u32)
                .collect(),
        );
        let w_val = Tensor::f32(
            vec![width as usize],
            (0..width as usize).map(|_| 0.5 + noise.draw()).collect(),
        );
        let weights = [w_val];
        let inputs = [x_val, c_val];
        let want = run(&g, &weights, 0, &inputs).unwrap();
        let want_norm = if width == 128 {
            "norm_rope4"
        } else {
            "norm_rope"
        };
        for settings in runs() {
            let device = Device::guess(&settings);
            let plan = lower(&g, 0, &[(Rows, rows as u64)], &device).unwrap();
            let ns = names(&plan);
            assert!(ns.contains(&want_norm), "expected {want_norm} in {ns:?}");
            let off = testing::gap(plan, &settings, &weights, &inputs, &want);
            assert!(
                off < 1e-4,
                "w={width} interleaved={interleaved} {:?}: {off:e}",
                settings.backend
            );
        }
    }
}

/// A scaled RMS norm fuses into norm-rope. `fused_norm` stays scale-blind.
#[test]
fn scaled_norm_rope() {
    let m = Model::new(vec![
        Dim::bounded(Rows, 8),
        Dim::fixed(Heads, 2),
        Dim::fixed(HeadDim, 128),
    ]);
    let port = || floats([Rows, Heads, HeadDim]);
    let [x, at] = m.entry(EntryKind::Forward, [port(), ids([Rows])]);
    let out = x.rms(1e-6).scale(3.87).rope(&at, 1e4, Pairs::Halves);
    let g = m.finish([(Role::Logits, &out)]);
    // `fused_norm` ignores Scale nodes, so ROCm and Metal stay unchanged.
    let tree = Tree::new(
        &g,
        0,
        &[(Rows, 5)],
        &Pins::default(),
        &tessera_lower::kept::Dense,
    )
    .unwrap();
    let scaled = (0..tree.len() as u32)
        .map(T)
        .find(|&t| matches!(tree.node(t).term, Term::Stage(Stage::Scale(_))))
        .expect("a scale node");
    assert!(tessera_kernels::rope::fused_norm(&tree, scaled, 128).is_none());
    let mut noise = Noise(23);
    let rows = 5usize;
    let inputs = [
        noise.tensor(vec![rows, 2, 128]),
        Tensor::u32(vec![rows], (0..rows).map(|i| (i * 7 + 3) as u32).collect()),
    ];
    let want = run(&g, &[], 0, &inputs).unwrap();
    for settings in runs() {
        let device = Device::guess(&settings);
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &device).unwrap();
        let ns = names(&plan);
        assert!(
            ns.contains(&"rms_rope4") || ns.contains(&"rms_rope"),
            "expected rms_rope in {ns:?}"
        );
        assert!(plan.steps.iter().any(|s| s.kernel.entry().contains("_v2")));
        let off = testing::gap(plan, &settings, &[], &inputs, &want);
        assert!(off < 1e-4, "{:?}: {off:e}", settings.backend);
    }
    // Finite overflow: x=1e-4, eps=1e-6, scale=1e36 must stay finite.
    let m2 = Model::new(vec![
        Dim::bounded(Rows, 8),
        Dim::fixed(Heads, 2),
        Dim::fixed(HeadDim, 128),
    ]);
    let [x2, at2] = m2.entry(EntryKind::Forward, [port(), ids([Rows])]);
    let out2 = x2.rms(1e-6).scale(1e36).rope(&at2, 1e4, Pairs::Halves);
    let g2 = m2.finish([(Role::Logits, &out2)]);
    let inputs2 = [
        Tensor::f32(vec![rows, 2, 128], vec![1e-4; rows * 2 * 128]),
        Tensor::u32(vec![rows], (0..rows).map(|i| (i * 7 + 3) as u32).collect()),
    ];
    let want2 = run(&g2, &[], 0, &inputs2).unwrap();
    for settings in runs() {
        let device = Device::guess(&settings);
        let plan2 = lower(&g2, 0, &[(Rows, rows as u64)], &device).unwrap();
        let ns2 = names(&plan2);
        assert!(
            ns2.contains(&"rms_rope4") || ns2.contains(&"rms_rope"),
            "expected rms_rope in {ns2:?}"
        );
        assert!(plan2.steps.iter().any(|s| s.kernel.entry().contains("_v2")));
        let off2 = testing::gap(plan2, &settings, &[], &inputs2, &want2);
        let maxv = want2[0]
            .floats()
            .unwrap()
            .iter()
            .map(|v| v.abs())
            .fold(0.0f32, f32::max);
        assert!(
            off2 / maxv.max(1e-30) < 1e-4,
            "{:?}: {off2:e}",
            settings.backend
        );
    }
}

/// Fused layer norm and wide-row block norm match the interpreter.
#[test]
fn fused_layer_norm() {
    let m = Model::new(vec![Dim::bounded(Rows, 4096), Dim::fixed(Hidden, 1152)]);
    let lw: LnW = declare(&m);
    let [a, b] = m.entry(
        EntryKind::Forward,
        [floats([Rows, Hidden]), floats([Rows, Hidden])],
    );
    let sum = a.add(&b);
    let ln = sum.center().rms_norm(&lw.w, 1e-6).add_vector(&lw.b);
    let g = m.finish([(Role::Logits, &ln), (Role::Logits, &sum)]);
    let mut noise = Noise(29);
    let rows = 3usize;
    let width = 1152usize;
    let a_val = noise.tensor(vec![rows, width]);
    let b_val = noise.tensor(vec![rows, width]);
    let w_val = Tensor::f32(
        vec![width],
        (0..width).map(|_| 0.5 + noise.draw()).collect(),
    );
    let bias_val = noise.tensor(vec![width]);
    let weights = [w_val, bias_val];
    let inputs = [a_val, b_val];
    let want = run(&g, &weights, 0, &inputs).unwrap();
    for settings in runs() {
        let device = Device::guess(&settings);
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &device).unwrap();
        assert_eq!(names(&plan), ["block_add_ln_bsave"]);
        let off = testing::gap(plan, &settings, &weights, &inputs, &want);
        assert!(off < 1e-4, "{:?}: {off:e}", settings.backend);
    }
    // Wide rows above 2048 still stay in single-pass block mode.
    let big = lower(&g, 0, &[(Rows, 4096)], &Device::default().on(cuda_gpu(""))).unwrap();
    assert_eq!(names(&big), ["block_add_ln_bsave"]);
}

/// Fused slice-rope, sliced norm-rope and biased ln match.
#[test]
fn fused_slice_ln() {
    use tessera_trace::{DimExpr, Shape};
    #[derive(Weights)]
    struct W {
        #[shape(Hidden)]
        ib: Vector,
        #[shape(Hidden)]
        nw: Norm,
        #[shape(Hidden)]
        nb: Vector,
        #[shape(HeadDim)]
        kn: Norm,
    }
    let qkv_dim = DimName::named("Qkv");
    let m = Model::new(vec![
        Dim::bounded(Rows, 16),
        Dim::fixed(Hidden, 144),
        Dim::fixed(Heads, 2),
        Dim::fixed(HeadDim, 72),
        Dim::fixed(qkv_dim, 432),
    ]);
    let w: W = declare(&m);
    let [qkv, rot, res, raw] = m.entry(
        EntryKind::Forward,
        [
            port(Role::Tokens, TensorType::new([Rows, qkv_dim], DType::F32)),
            port(
                Role::Positions,
                TensorType::new(Shape(vec![Rows.into(), 2u64.into()]), DType::U32),
            ),
            floats([Rows, Hidden]),
            floats([Rows, Hidden]),
        ],
    );
    let q = qkv
        .slice(1, 144u64, DimExpr::Dim(Hidden))
        .reshape(vec![Rows.into(), Heads.into(), HeadDim.into()])
        .mrope(&rot, 10_000.0, [18, 18, 0], false)
        .reshape(vec![Rows.into(), Hidden.into()]);
    // Normed K slice at an odd column offset.
    let k = qkv
        .slice(1, 287u64, DimExpr::Dim(Hidden))
        .reshape(vec![Rows.into(), Heads.into(), HeadDim.into()])
        .rms_norm(&w.kn, 1e-6)
        .mrope(&rot, 10_000.0, [18, 18, 0], false);
    let sum = res.add(&raw.add_vector(&w.ib));
    let ln = sum.center().rms_norm(&w.nw, 1e-6).add_vector(&w.nb);
    let g = m.finish([
        (Role::Logits, &q),
        (Role::Logits, &k),
        (Role::Logits, &ln),
        (Role::Logits, &sum),
    ]);
    let mut noise = Noise(41);
    let rows = 5usize;
    let qkv_v = noise.tensor(vec![rows, 432]);
    let rot_v = Tensor::u32(
        vec![rows, 2],
        (0..rows * 2).map(|i| (i % 7) as u32).collect(),
    );
    let res_v = noise.tensor(vec![rows, 144]);
    let raw_v = noise.tensor(vec![rows, 144]);
    let ws = [
        noise.tensor(vec![144]),
        Tensor::f32(vec![144], (0..144).map(|_| 0.5 + noise.draw()).collect()),
        noise.tensor(vec![144]),
        Tensor::f32(vec![72], (0..72).map(|_| 0.5 + noise.draw()).collect()),
    ];
    let inputs = [qkv_v, rot_v, res_v, raw_v];
    let want = run(&g, &ws, 0, &inputs).unwrap();
    for settings in runs() {
        let device = Device::guess(&settings);
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &device).unwrap();
        let ns = names(&plan);
        assert!(
            ns.contains(&"slice_rope_x4"),
            "expected slice_rope_x4 in {ns:?}"
        );
        assert!(
            ns.contains(&"lane_add_ln_bsave"),
            "expected fused biased ln in {ns:?}"
        );
        assert!(ns.contains(&"norm_rope"), "expected norm_rope in {ns:?}");
        assert!(
            !ns.iter().any(|n| n.starts_with("strided")),
            "strided_x4 should be fused in {ns:?}"
        );
        let off = testing::gap(plan, &settings, &ws, &inputs, &want);
        assert!(off < 1e-4, "{:?}: {off:e}", settings.backend);
    }
}

/// Rows of `width` floats, clipped to length 1.
fn clip_rows(width: u64) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 1024), Dim::fixed(HeadDim, width)]);
    let [x] = m.entry(EntryKind::Forward, [floats([Rows, HeadDim])]);
    m.finish([(Role::Logits, &x.l2_clip(1.0, 1e-3))])
}

/// The host, on an apple9 chip called `name`.
fn apple9(name: &str) -> Device {
    let metal = Platform {
        backend: "metal".into(),
        arch: "apple9".into(),
        name: name.into(),
        ..Platform::assumed(Limits::assumed())
    };
    Device::guess(&host()).on(metal)
}

#[test]
fn lane_clip_is_picked() {
    // The chip table prices both kernels.
    let device = apple9("Apple M3 Pro");
    let shapes = [
        (8, 128),
        (24, 128),
        (24, 16),
        (4, 256),
        (256, 128),
        (768, 128),
    ];
    for (rows, width) in shapes {
        let plan = lower(&clip_rows(width), 0, &[(Rows, rows)], &device).unwrap();
        assert_eq!(plan.steps[0].rule, "lane_l2_clip", "{rows}x{width}");
    }
    // A row off the four-float grid stays scalar.
    let plan = lower(&clip_rows(18), 0, &[(Rows, 8)], &device).unwrap();
    assert_eq!(plan.steps[0].rule, "l2_clip");
}

#[test]
fn lane_clip_matches() {
    // Rows cycle: zero, shorter than 1, longer than 1.
    const SCALE: [f32; 3] = [0.0, 0.01, 1.0];
    for width in [16usize, 128, 144, 256] {
        let x: Vec<f32> = (0..5 * width)
            .map(|i| SCALE[i / width % 3] * ((i * 37 % 23) as f32 - 11.0) / 11.0)
            .collect();
        let inputs = [Tensor::f32(vec![5, width], x)];
        let g = clip_rows(width as u64);
        let want = run(&g, &[], 0, &inputs).unwrap();
        assert!(want[0].floats().unwrap()[..width].iter().all(|v| *v == 0.0));
        for settings in runs() {
            let device = Device::guess(&settings).favoring("lane_l2_clip");
            let plan = lower(&g, 0, &[(Rows, 5)], &device).unwrap();
            assert_eq!(plan.steps[0].rule, "lane_l2_clip");
            let off = testing::gap(plan, &settings, &[], &inputs, &want);
            assert!(off < 1e-6, "width {width} is off by {off:e}");
        }
    }
}

#[test]
fn join_bounds() {
    use tessera_lower::Shape;
    let dev = apple9("Apple M4 Pro");
    let build = |rows: u64, width: u64| {
        let m = Model::new(vec![Dim::bounded(Rows, rows), Dim::fixed(Hidden, width)]);
        let port = || floats([Rows, Hidden]);
        let [x, y] = m.entry(EntryKind::Forward, [port(), port()]);
        m.finish([(Role::Logits, &x.concat(&y))])
    };
    for (rows, width, want_threads) in [
        (2u64, 0u64, 0usize),
        (1u64, 2_147_483_648u64, 1_073_741_824usize),
        (32_769, 65_536, 1_073_774_592),
    ] {
        let g = build(rows, width);
        let plan = lower(&g, 0, &[(Rows, rows)], &dev).unwrap();
        let step = plan
            .steps
            .iter()
            .find(|s| s.kernel.name() == "join")
            .unwrap();
        let launch = &step.launches()[0];
        assert_eq!(launch.shape, Shape::Line(want_threads));
        assert_eq!(launch.args[3].u32(), Some(width as u32));
        assert_eq!(launch.args[4].u32(), Some(width as u32));
        let want_rows = if width == 0 { 0 } else { rows as u32 };
        assert_eq!(launch.args[5].u32(), Some(want_rows));
        assert_eq!(want_threads * 4, step.write.len);
        if width == 0 {
            let empty = Tensor::f32(vec![rows as usize, 0], vec![]);
            let host_plan = lower(&g, 0, &[(Rows, rows)], &Device::guess(&host())).unwrap();
            let mut runner = open(host_plan, &host()).unwrap();
            let got = runner.run(&[empty.view(), empty.view()]).unwrap();
            assert_eq!(got[0].shape, [rows as usize, 0]);
        }
    }
    for (rows, width) in [(1u64, 4_294_967_296u64), (32_769, 65_535)] {
        assert!(
            lower(&build(rows, width), 0, &[(Rows, rows)], &dev).is_err(),
            "expected join to reject {rows}x({width}+{width})"
        );
    }
}

/// 32 token outputs, then one with role `last`.
fn wide(last: Role) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 4), Dim::bounded(Context, 8)]);
    let [x] = m.entry(EntryKind::Forward, [floats([Rows, Context])]);
    let outs: Vec<_> = (0..33).map(|k| x.scale(k as f32 + 1.0)).collect();
    let role = |i| if i < 32 { Role::Tokens } else { last };
    let roles: Vec<_> = outs.iter().enumerate().map(|(i, t)| (role(i), t)).collect();
    m.finish_many(&roles)
}

#[test]
fn wide_entry_wants() {
    let (dev, sizes) = (Device::guess(&host()), [(Rows, 4), (Context, 8)]);
    let lower = |g: &Graph, w| {
        Cache::default()
            .wanting(g, 0, w, &sizes, &[], &dev)
            .map(|(plan, _)| plan.outputs.len())
    };
    let g = wide(Role::Tokens);
    assert_eq!(Wants::role(&g, 0, Role::Tokens), Wants::ALL);
    assert_eq!(Wants::role(&g, 0, Role::Logits), Wants::NONE);
    assert_eq!(lower(&g, Wants::ALL).unwrap(), 33);
    assert_eq!(lower(&g, Wants::NONE).unwrap(), 0);
    // Tokens only, from an entry with one logits output.
    let g = wide(Role::Logits);
    let some = Wants::role(&g, 0, Role::Tokens);
    assert!(some != Wants::ALL && some != Wants::NONE);
    let err = lower(&g, some).unwrap_err();
    assert!(
        matches!(err, Error::Unsupported(Unsupported::Wants(0))),
        "{err}"
    );
}
