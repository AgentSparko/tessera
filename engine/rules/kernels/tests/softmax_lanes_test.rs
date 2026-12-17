//! Parity and form tests for warp- and block-parallel softmax.

use tessera_kernels as _;

use tessera_graph::DimName::{Hidden, Rows};
use tessera_graph::{DType, Dim, Graph, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM, Load as Stored};
use tessera_lower::{Device, Pins, Plan, lower};
use tessera_rule_cases::testing::{gap, names};
use tessera_run_device::testing::{host, runs};
use tessera_testkit::graphs::floats;
use tessera_testkit::{Noise, fill};
use tessera_trace::{Act, EntryKind, Model, Port, Role};

fn softmax_graph(width: usize, silu: bool) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Rows, 64),
        Dim::fixed(Hidden, width as u64),
    ]);
    let [x] = m.entry(EntryKind::Forward, [floats([Rows, Hidden])]);
    let y = if silu {
        x.act(Act::Silu).softmax()
    } else {
        x.softmax()
    };
    m.finish([(Role::Logits, &y)])
}

/// `plan` matches the interpreter on each run.
fn parity(g: &Graph, plan: &Plan, inp: &Tensor, tol: f32, label: &str) {
    let inp = std::slice::from_ref(inp);
    let want = run(g, &[], 0, inp).unwrap();
    for settings in runs() {
        let diff = gap(plan.clone(), &settings, &[], inp, &want);
        assert!(diff < tol, "{label} diff={diff:e}");
    }
}

#[test]
fn lane_softmax_parity() {
    let cases = [
        (3usize, 2usize, "lane_softmax"),
        (3, 17, "lane_softmax"),
        (4, 32, "lane_softmax"),
        (4, 128, "lane_softmax"),
        (4, 600, "block_softmax"),
        (2, 1024, "block_softmax"),
        (1, 10000, "block_softmax"),
    ];
    for (rows, width, want_kernel) in cases {
        let g = softmax_graph(width, false);
        let sizes = [(Rows, rows as u64)];
        let mut noise = Noise(19);
        let inp = fill(&g, &g.entries[0].inputs[0].ty, &sizes, &mut noise).unwrap();
        let dev = Device::guess(&host()).favoring("lane_softmax");
        let plan = lower(&g, 0, &sizes, &dev).unwrap();
        let got = names(&plan);
        assert!(
            got.contains(&want_kernel),
            "rows={rows} width={width}: {got:?}"
        );
        parity(&g, &plan, &inp, 1e-5, &format!("rows={rows} width={width}"));
    }

    // Narrow forms run directly without widen or narrow steps.
    let narrow_cases: [(&'static dyn Stored, &'static dyn Stored, f32); 3] = [
        (BF16_FORM, BF16_FORM, 2e-2),
        (BF16_FORM, F32_FORM, 2e-2),
        (FP8_FORM, F32_FORM, 1e-1),
    ];
    for (act, out_form, tol) in narrow_cases {
        for width in [64usize, 600, 9216] {
            let g = softmax_graph(width, true);
            let sizes = [(Rows, 2u64)];
            let mut noise = Noise(23);
            let inp = fill(&g, &g.entries[0].inputs[0].ty, &sizes, &mut noise).unwrap();
            let dev = Device::guess(&host())
                .favoring("lane_softmax")
                .pinned(Pins::all(act).activations(act).outputs(out_form));
            let plan = lower(&g, 0, &sizes, &dev).unwrap();
            assert!(
                plan.steps.iter().any(|s| s.rule == "lane_softmax"),
                "expected lane_softmax for {}->{} width={width}",
                act.name(),
                out_form.name()
            );
            assert!(
                !plan.steps.iter().any(|s| s.kernel.name() == "widen"),
                "unexpected widen for {}->{} width={width}",
                act.name(),
                out_form.name()
            );
            let label = format!("form {}->{} width={width}", act.name(), out_form.name());
            parity(&g, &plan, &inp, tol, &label);
        }
    }
}

#[test]
fn lane_softmax_neg_inf() {
    for width in [8usize, 64, 600, 9216] {
        let g = softmax_graph(width, false);
        let sizes = [(Rows, 2u64)];
        let mut data = vec![f32::NEG_INFINITY; 2 * width];
        data[1] = 2.0;
        data[width - 1] = 3.0;
        data[width + 3] = -5.0;
        data[width + width / 2] = -2.0;
        let inp = Tensor::f32(vec![2, width], data);
        let dev = Device::guess(&host()).favoring("lane_softmax");
        let plan = lower(&g, 0, &sizes, &dev).unwrap();
        parity(&g, &plan, &inp, 1e-6, &format!("neg_inf width={width}"));
    }
}

#[test]
fn load_keys_distinct() {
    use tessera_graph::DimName::{HeadDim, Heads};
    use tessera_graph::Pairs;
    use tessera_lower::{Limits, Platform};

    let cuda = Device::default().on(Platform {
        name: "NVIDIA GB10".into(),
        backend: "cuda".into(),
        units: 48,
        bandwidth: 273e9,
        limits: Limits::assumed(),
        ..Platform::default()
    });
    let key_of = |g: &Graph, rows: u64, dev: &Device, want: &str| {
        let plan = lower(g, 0, &[(Rows, rows)], dev).unwrap();
        let step = plan.steps.iter().find(|s| s.kernel.name() == want);
        let step = step.unwrap_or_else(|| panic!("expected {want} in {:?}", names(&plan)));
        let key = step.kernel.load_key();
        key.unwrap_or_else(|| panic!("{want} missing load_key"))
    };
    let check_pair = |g: &Graph, dev: &Device, want: &str| {
        assert_ne!(key_of(g, 4, dev, want), key_of(g, 8, dev, want));
    };

    // LaneSoftmax
    check_pair(
        &softmax_graph(128, true),
        &cuda.clone().favoring("lane_softmax"),
        "lane_softmax",
    );

    let p = |role, ty| Port { role, ty };
    fn t_f32<const N: usize>(d: [tessera_graph::DimName; N]) -> TensorType {
        TensorType::new(d, DType::F32)
    }

    // L2Clip
    let clip_g = {
        let m = Model::new(vec![Dim::bounded(Rows, 64), Dim::fixed(Hidden, 8)]);
        let [x] = m.entry(EntryKind::Forward, [floats([Rows, Hidden])]);
        m.finish([(Role::Logits, &x.l2_clip(1.0, 1e-3))])
    };
    check_pair(&clip_g, &cuda.clone().favoring("l2_clip"), "l2_clip");

    // LayerNorm
    let ln_g = {
        let m = Model::new(vec![Dim::bounded(Rows, 64), Dim::fixed(Hidden, 128)]);
        let [x] = m.entry(EntryKind::Forward, [floats([Rows, Hidden])]);
        m.finish([(Role::Logits, &x.center().rms(1e-5))])
    };
    check_pair(
        &ln_g,
        &cuda.clone().favoring("layer_norm"),
        "lane_layer_norm",
    );

    // NormRope (width=64) and NormRope4 (width=128)
    let rope_norm_g = |w: u64| {
        use tessera_graph::Shape;
        let m = Model::new(vec![
            Dim::bounded(Rows, 64),
            Dim::fixed(Heads, 4),
            Dim::fixed(HeadDim, w),
        ]);
        let pos_ty = TensorType::new(Shape(vec![Rows.into(), 3.into()]), DType::U32);
        let [x, coords] = m.entry(
            EntryKind::Forward,
            [
                p(Role::Tokens, t_f32([Rows, Heads, HeadDim])),
                p(Role::Positions, pos_ty),
            ],
        );
        let s = (w / 2) as u32;
        let y = x.act(Act::Silu).rms(1e-6).mrope(
            &coords,
            10_000.0,
            [s / 2, s / 4, s - s / 2 - s / 4],
            false,
        );
        m.finish([(Role::Logits, &y)])
    };
    check_pair(&rope_norm_g(64), &cuda, "rms_rope");
    check_pair(&rope_norm_g(128), &cuda, "rms_rope4");

    // SliceRope
    let sr_g = {
        let m = Model::new(vec![Dim::bounded(Rows, 64), Dim::fixed(Hidden, 256)]);
        let pos_ty = TensorType::new([Rows], DType::U32);
        let [x, pos] = m.entry(
            EntryKind::Forward,
            [
                p(Role::Tokens, t_f32([Rows, Hidden])),
                p(Role::Positions, pos_ty),
            ],
        );
        let q = x
            .slice(1, 0, 128)
            .reshape(vec![Rows.into(), 2.into(), 64.into()]);
        m.finish([(Role::Logits, &q.rope(&pos, 10_000.0, Pairs::Halves))])
    };
    let no_slice = cuda.clone().without("strided_x4").without("strided");
    check_pair(&sr_g, &no_slice, "slice_rope_x4");
}
