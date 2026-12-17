//! Numeric parity for host-runnable kernels missing coverage, plus OpenCL renders.

use tessera_attention as _;
use tessera_codegen::Dialect;
use tessera_graph::DimName::{Rows, Vocab};
use tessera_graph::{DType, Dim, DimExpr, EntryKind, Graph, Role, TensorType};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM, Load as Stored, Pins};
use tessera_lower::{Device, lower};
use tessera_rule_cases::testing::{gap, names};
use tessera_run::open;
use tessera_run_device::testing::{host, runs};
use tessera_testkit::graphs::{Bias, Gate, Gates, Out, Rms, Route, floats, resid_gate, route};
use tessera_testkit::{Noise, fill, max_abs_diff, weights, weights_with};
use tessera_trace::{Model, PathSeg, Port};

tessera_rule_cases::cases_test!(kernels_cases_match, ["argmax"]);

fn rows_width_graph(width: u64, reduce: bool) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 16), Dim::fixed(Vocab, width)]);
    let [x] = m.entry(EntryKind::Step, [floats([Rows, Vocab])]);
    let out = if reduce { x.unit_sum() } else { x.softmax() };
    m.finish([(Role::Logits, &out)])
}

fn stress_rows(rows: usize, width: usize) -> Vec<f32> {
    let mut data = Vec::with_capacity(rows * width);
    for r in 0..rows {
        match r % 4 {
            0 => data.extend(vec![1e-30; width]),
            1 => data.extend(vec![1e30; width]),
            2 => data.extend((0..width).map(|c| if c % 2 == 0 { 4e6 } else { -3.9e6 })),
            _ => data.extend(vec![0.5; width]),
        }
    }
    data
}

#[test]
fn unit_sum_edges() {
    for width in [7u64, 64, 601] {
        let g = rows_width_graph(width, true);
        let rows = 4usize;
        let inp = Tensor::f32(
            vec![rows, width as usize],
            stress_rows(rows, width as usize),
        );
        let want = run(&g, &[], 0, std::slice::from_ref(&inp)).unwrap();
        let dev = Device::guess(&host()).favoring("unit_sum");
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
        assert_eq!(names(&plan), ["unit_sum"], "unit_sum must be picked");
        let diff = gap(plan, &host(), &[], std::slice::from_ref(&inp), &want);
        assert!(diff < 1e-5, "width {width} off by {diff:e}");
    }
}

#[test]
fn softmax_edges() {
    for width in [37u64, 512] {
        let g = rows_width_graph(width, false);
        let rows = 9usize;
        let mut data = stress_rows(rows - 1, width as usize);
        data.extend((0..width as usize).map(|c| if c == 0 { 88.0 } else { -88.0 }));
        let mut noise = Noise(11);
        let rand = noise.tensor(vec![rows, width as usize]);
        for inp in [Tensor::f32(vec![rows, width as usize], data.clone()), rand] {
            let want = run(&g, &[], 0, std::slice::from_ref(&inp)).unwrap();
            let plan = lower(&g, 0, &[(Rows, rows as u64)], &Device::guess(&host())).unwrap();
            let diff = gap(plan, &host(), &[], std::slice::from_ref(&inp), &want);
            assert!(diff < 1e-6, "softmax width {width} off by {diff:e}");
        }
    }
}

fn gate_spec(width: u64) -> Gate {
    Gate {
        branch: tessera_testkit::graphs::Branch::One,
        weights: true,
        scaled: false,
        width,
        max_rows: 8,
        eps: 1e-6,
        post_norm: Rms::Weighted,
        out_norm: Rms::Weighted,
        swap_add: false,
        outputs: vec![Out::Out, Out::X],
    }
}

#[test]
fn gate_chain_parity() {
    for width in [1000u64, 3072] {
        let g = resid_gate(&gate_spec(width));
        let mut noise = Noise(5);
        let wts = weights(&g, &mut noise);
        let sizes = [(Rows, 5u64)];
        let ins: Vec<Tensor> = g.entries[0]
            .inputs
            .iter()
            .map(|p| fill(&g, &p.ty, &sizes, &mut noise).unwrap())
            .collect();
        let want = run(&g, &wts, 0, &ins).unwrap();
        let pinned = Device::guess(&host()).pinned(Pins::all(BF16_FORM));
        let plan = lower(&g, 0, &sizes, &pinned).unwrap();
        assert!(
            names(&plan).contains(&"rms_norm_bf16"),
            "bf16 rms must be picked: {:?}",
            names(&plan)
        );
        let diff = gap(plan, &host(), &wts, &ins, &want);
        assert!(diff < 2e-2, "gate width {width} off by {diff:e}");
    }
}

#[test]
fn opencl_text_renders() {
    let spec = Route {
        width: 256,
        top_k: 8,
        max_rows: 16,
        bf16: false,
        bias: Bias::Weight,
        gates: Gates::Sum,
        scale: 1.0,
    };
    let graphs = [
        rows_width_graph(601, true),
        rows_width_graph(512, false),
        route(&spec),
        resid_gate(&gate_spec(1000)),
    ];
    let dev = Device::guess(&host()).pinned(Pins::all(BF16_FORM));
    for g in graphs {
        let plan = lower(&g, 0, &[(Rows, 4)], &dev).unwrap();
        for step in &plan.steps {
            let tessera_lower::Source::Made(body) = step.kernel.source() else {
                continue;
            };
            let text = body.text().bounded(Dialect::OpenCl, None);
            let name = step.kernel.name();
            assert!(text.contains("kernel void"), "{name} lost its kernel");
            assert!(text.contains(body.entry.as_str()), "{name} lost its entry");
            let (open, close) = (text.matches('{').count(), text.matches('}').count());
            assert_eq!(open, close, "{name} braces unbalanced");
        }
    }
}

fn verify_cast(cols: u64, rows: u64, form: &'static dyn Stored, tag: &str, tol: f32) {
    let m = Model::new(vec![Dim::bounded(Rows, 1024)]);
    let ty = TensorType::new(vec![1u64.into(), Rows.into(), cols.into()], DType::F32);
    let role = Role::Tokens;
    let [x] = m.entry(EntryKind::Forward, [Port { role, ty }]);
    let taps = m.weight(
        &[PathSeg::Field("taps".into())],
        TensorType::new(vec![DimExpr::Const(cols), 1u64.into()], DType::F32),
    );
    let y = x.conv_dynamic(&taps, 1).conv_dynamic(&taps, 1);
    let g = m.finish([(Role::Logits, &y)]);
    let mut noise = Noise(0x5749_4445 ^ cols ^ rows);
    let ws = weights_with(&g, &mut noise, |_| (0.0, 0.5));
    let inp = fill(&g, &g.entries[0].inputs[0].ty, &[(Rows, rows)], &mut noise).unwrap();
    let want = run(&g, &ws, 0, std::slice::from_ref(&inp)).unwrap();
    let pins = Pins::all(F32_FORM).activations(form).outputs(F32_FORM);
    let narrow = format!("plan_narrow{tag}_{}", form.name());
    let widen = format!("plan_widen{tag}_{}", form.name());
    for settings in runs() {
        let dev = Device::guess(&settings)
            .pinned(pins.clone())
            .without("cuda_conv")
            .without("conv_span_cuda");
        let plan = lower(&g, 0, &[(Rows, rows)], &dev).unwrap();
        let entries: Vec<String> = plan
            .steps
            .iter()
            .map(|s| s.kernel.source().entry().to_string())
            .collect();
        assert!(entries.contains(&narrow), "missing {narrow} in {entries:?}");
        assert!(entries.contains(&widen), "missing {widen} in {entries:?}");
        let mut r = open(plan, &settings).unwrap();
        for (i, w) in ws.iter().enumerate() {
            r.load(i as u32, w.view()).unwrap();
        }
        let got = r.run(&[inp.view()]).unwrap();
        let diff = max_abs_diff(got[0].floats().unwrap(), want[0].floats().unwrap());
        assert!(diff <= tol, "{narrow}/{widen} diff={diff} > {tol}");
    }
}

#[test]
fn cast_x4_parity() {
    for (form, tol) in [(BF16_FORM, 2e-2), (FP8_FORM, 2.5e-1)] {
        verify_cast(128, 4, form, "_x4", tol);
        verify_cast(17, 1, form, "", tol);
    }
}
