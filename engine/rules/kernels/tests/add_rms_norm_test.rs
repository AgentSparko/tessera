//! Parity, narrow-form, and safety tests for `add_rms_norm`.

use tessera_kernels as _;

use tessera_graph::DimName::{Hidden, Rows, Seqs};
use tessera_graph::{DType, Dim, Graph, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM};
use tessera_lower::{Device, Pins, Site, lower};
use tessera_rule_cases::testing::{cuda_gpu, gap};
use tessera_run_device::testing::runs;
use tessera_testkit::graphs::floats;
use tessera_testkit::{Noise, fill};
use tessera_trace::{Act, EntryKind, Model, Norm, Port, Role, Weights, declare};

#[derive(Weights)]
struct NormWeight {
    #[shape(Hidden)]
    w: Norm,
}

/// GPU platform with a chip model for cost-based lowering.
fn gpu_device() -> Device {
    Device::default().on(cuda_gpu(""))
}

/// Residual add and RMS norm graph with optional live residual.
fn res_norm_graph(width: u64, weighted: bool, add3: bool, save_sum: bool) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 64), Dim::fixed(Hidden, width)]);
    let nw: NormWeight = declare(&m);
    let [x, a, b] = m.entry(
        EntryKind::Forward,
        [
            floats([Rows, Hidden]),
            floats([Rows, Hidden]),
            floats([Rows, Hidden]),
        ],
    );
    let h = if add3 { x.add(&a.add(&b)) } else { x.add(&a) };
    let normed = if weighted {
        h.rms_norm(&nw.w, 1e-5)
    } else {
        h.rms(1e-5)
    };
    if save_sum {
        m.finish([(Role::Logits, &normed), (Role::Logits, &h)])
    } else {
        m.finish([(Role::Logits, &normed)])
    }
}

/// Runs `g` against `tessera_interp` and checks output parity.
fn assert_parity(
    g: &Graph,
    rows: u64,
    device: &Device,
    tol: f32,
    check_plan: impl FnOnce(&tessera_lower::Plan),
) {
    let sizes = [(Rows, rows)];
    let mut noise = Noise(42);
    let weights: Vec<Tensor> = g
        .weights
        .iter()
        .map(|w| fill(g, &w.ty, &sizes, &mut noise).unwrap())
        .collect();
    let inputs: Vec<Tensor> = g.entries[0]
        .inputs
        .iter()
        .map(|p| fill(g, &p.ty, &sizes, &mut noise).unwrap())
        .collect();
    let want = run(g, &weights, 0, &inputs).unwrap();
    let plan = lower(g, 0, &sizes, device).unwrap();
    check_plan(&plan);
    for settings in runs() {
        let diff = gap(plan.clone(), &settings, &weights, &inputs, &want);
        assert!(diff < tol, "off by {diff:e} (tol {tol:e})");
    }
}

/// Parity of one `kernel` step with `also` extra outputs.
fn one_step(g: &Graph, rows: u64, kernel: &str, also: usize) {
    assert_parity(g, rows, &gpu_device(), 1e-4, |plan| {
        assert_eq!(plan.steps.len(), 1, "expected 1 launch: {:?}", plan.steps);
        assert_eq!(plan.steps[0].kernel.name(), kernel);
        assert_eq!(plan.steps[0].also.len(), also);
    });
}

#[test]
fn res_norm_parity() {
    // Width, rows, weighted, three addends, sum saved, kernel.
    for (width, rows, weighted, add3, save, want) in [
        (6144, 1, true, false, true, "block_add_norm_save"),
        (1024, 4, true, false, true, "block_add_norm_save"),
        (512, 20, true, false, true, "lane_add_norm_save"),
        (64, 1, false, false, true, "lane_add_rms_save"),
        (9216, 1, true, false, true, "block_add_norm_save"),
        // MoE residual, then the final norm.
        (1024, 2, true, true, true, "block_add3_norm_save"),
        (1024, 1, true, true, false, "block_add3_norm"),
        (64, 3, true, false, false, "lane_add_norm"),
    ] {
        let g = res_norm_graph(width, weighted, add3, save);
        one_step(&g, rows, want, save as usize);
    }
}

#[test]
fn narrow_form_parity() {
    let g = res_norm_graph(512, true, false, true);
    // Bf16 or fp8 activations with an f32 residual stream.
    for (act, tol) in [(BF16_FORM, 2e-2), (FP8_FORM, 2e-1)] {
        let pins = Pins::all(BF16_FORM)
            .activations(act)
            .site(Site::Residual, F32_FORM);
        assert_parity(&g, 2, &gpu_device().pinned(pins), tol, |plan| {
            assert!(plan.steps.iter().any(|s| s.rule == "add_rms_norm"));
        });
    }
    // All bf16 outputs so pass 2 recomputes in f32.
    let pins_bf16 = Pins::all(BF16_FORM)
        .activations(BF16_FORM)
        .outputs(BF16_FORM);
    assert_parity(&g, 2, &gpu_device().pinned(pins_bf16), 5e-2, |plan| {
        assert_eq!(plan.steps.len(), 1);
        assert_eq!(plan.steps[0].rule, "add_rms_norm");
        assert_eq!(plan.steps[0].also.len(), 1);
    });
}

#[test]
fn early_reader_parity() {
    // An earlier outside reader of `h` blocks fusion safely.
    let m = Model::new(vec![Dim::bounded(Rows, 8), Dim::fixed(Hidden, 64)]);
    let nw: NormWeight = declare(&m);
    let [x, a] = m.entry(
        EntryKind::Forward,
        [floats([Rows, Hidden]), floats([Rows, Hidden])],
    );
    let h = x.add(&a);
    let early = h.act(Act::Silu);
    let normed = h.rms_norm(&nw.w, 1e-5);
    let g = m.finish([(Role::Logits, &early.add(&normed))]);
    assert_parity(&g, 2, &gpu_device(), 1e-4, |plan| {
        assert!(plan.steps.iter().all(|s| s.rule != "add_rms_norm"));
    });
}

/// Standalone RMS norm graph for cached lane and block paths.
fn solo_norm_graph(max_rows: u64, width: u64, weighted: bool) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Rows, max_rows),
        Dim::fixed(Hidden, width),
    ]);
    let nw: NormWeight = declare(&m);
    let [x] = m.entry(EntryKind::Forward, [floats([Rows, Hidden])]);
    let normed = if weighted {
        x.rms_norm(&nw.w, 1e-5)
    } else {
        x.rms(1e-5)
    };
    m.finish([(Role::Logits, &normed)])
}

#[test]
fn cached_lane_norm_parity() {
    for (width, rows, weighted, want) in [
        (128, 32, true, "lane_norm"),
        (512, 32, false, "lane_rms"),
        (1536, 32, true, "block_norm"),
        (6144, 2, true, "block_norm"),
        (12288, 2, true, "block_norm"),
    ] {
        let g = solo_norm_graph(64, width, weighted);
        one_step(&g, rows, want, 0);
    }
    // Fused add_rms_norm still beats map + cached block_norm at 2048 rows.
    let m = Model::new(vec![Dim::bounded(Rows, 2048), Dim::fixed(Hidden, 6144)]);
    let nw: NormWeight = declare(&m);
    let [x, a] = m.entry(
        EntryKind::Forward,
        [floats([Rows, Hidden]), floats([Rows, Hidden])],
    );
    let h = x.add(&a);
    let g = m.finish([(Role::Logits, &h.rms_norm(&nw.w, 1e-5)), (Role::Logits, &h)]);
    let plan = lower(&g, 0, &[(Rows, 2048)], &gpu_device()).unwrap();
    assert_eq!(plan.steps.len(), 1);
    assert_eq!(plan.steps[0].kernel.name(), "block_add_norm_save");
}

#[test]
fn plus_one_rms_parity() {
    #[derive(Weights)]
    struct PlusOneWeight {
        #[shape(Hidden)]
        w: tessera_trace::Vector,
    }
    // Fused (1 + w) RMS norm.
    for (width, rows, want) in [(128, 8, "lane_norm1"), (1536, 4, "block_norm1")] {
        let m = Model::new(vec![Dim::bounded(Rows, 64), Dim::fixed(Hidden, width)]);
        let nw: PlusOneWeight = declare(&m);
        let [x] = m.entry(EntryKind::Forward, [floats([Rows, Hidden])]);
        let r = x.rms(1e-5);
        let g = m.finish([(Role::Logits, &r.add(&r.mul_vector(&nw.w)))]);
        one_step(&g, rows, want, 0);
    }
    // Fused residual add and (1 + w) RMS norm.
    let m = Model::new(vec![Dim::bounded(Rows, 64), Dim::fixed(Hidden, 1536)]);
    let nw: PlusOneWeight = declare(&m);
    let [x, a] = m.entry(
        EntryKind::Forward,
        [floats([Rows, Hidden]), floats([Rows, Hidden])],
    );
    let h = x.add(&a);
    let r = h.rms(1e-5);
    let g = m.finish([
        (Role::Logits, &r.add(&r.mul_vector(&nw.w))),
        (Role::Logits, &h),
    ]);
    one_step(&g, 4, "block_add_norm1_save", 1);
    // Grouped reshaped (1 + w) RMS norm, standalone and fused add.
    use tessera_graph::DimName::Heads;
    #[derive(Weights)]
    struct GroupedWeight {
        #[shape(Heads * Hidden)]
        w: tessera_trace::Vector,
    }
    let grp_port = || floats([Rows, Heads, Hidden]);
    let m = Model::new(vec![
        Dim::bounded(Rows, 64),
        Dim::fixed(Heads, 4),
        Dim::fixed(Hidden, 128),
    ]);
    let gw: GroupedWeight = declare(&m);
    let [x] = m.entry(EntryKind::Forward, [grp_port()]);
    let r = x.rms(1e-5).reshape(vec![Rows.into(), Heads * Hidden]);
    let g = m.finish([(Role::Logits, &r.add(&r.mul_vector(&gw.w)))]);
    one_step(&g, 4, "lane_norm1", 0);
    let m = Model::new(vec![
        Dim::bounded(Rows, 64),
        Dim::fixed(Heads, 4),
        Dim::fixed(Hidden, 1536),
    ]);
    let gw: GroupedWeight = declare(&m);
    let [x, a] = m.entry(EntryKind::Forward, [grp_port(), grp_port()]);
    let h = x.add(&a);
    let r = h.rms(1e-5).reshape(vec![Rows.into(), Heads * Hidden]);
    let g = m.finish([
        (Role::Logits, &r.add(&r.mul_vector(&gw.w))),
        (Role::Logits, &h),
    ]);
    one_step(&g, 2, "block_add_norm1_save", 1);
}

/// The plan is one `pair_rms_concat` step.
fn one_pair(plan: &tessera_lower::Plan) {
    assert_eq!(plan.steps.len(), 1);
    assert_eq!(plan.steps[0].rule, "pair_rms_concat");
}

#[test]
fn pair_rms_parity() {
    let device = gpu_device();
    for (rows, width) in [(1u64, 2304u64), (8, 2304), (4, 128)] {
        let m = Model::new(vec![Dim::bounded(Rows, 64), Dim::fixed(Hidden, width)]);
        let port = || Port {
            role: Role::Tokens,
            ty: TensorType::new([Rows, Hidden], DType::F32),
        };
        let [a, b] = m.entry(EntryKind::Forward, [port(), port()]);
        let g = m.finish([(Role::Logits, &a.rms(1e-6).concat(&b.rms(1e-5)))]);
        assert_parity(&g, rows, &device, 1e-5, one_pair);
    }
    let m = Model::new(vec![
        Dim::bounded(Rows, 64),
        Dim::fixed(Seqs, 24),
        Dim::fixed(Hidden, 2304),
    ]);
    let port = || Port {
        role: Role::Tokens,
        ty: TensorType::new([Rows, Seqs, Hidden], DType::F32),
    };
    let [a, b] = m.entry(EntryKind::Forward, [port(), port()]);
    let sa = a.slice(1, 3u64, 1u64).reshape([Rows, Hidden]);
    let sb = b.slice(1, 17u64, 1u64).reshape([Rows, Hidden]);
    let g = m.finish([(Role::Logits, &sa.rms(1e-6).concat(&sb.rms(1e-6)))]);
    for rows in [1u64, 16] {
        assert_parity(&g, rows, &device, 1e-5, one_pair);
    }
}
