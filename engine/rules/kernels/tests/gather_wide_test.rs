//! Parity tests for vectorized gather and kept_gather across forms.

use tessera_kernels as _;

use std::slice::from_ref;
use tessera_graph::DimName::{Context, Hidden, Rows, Seqs, Vocab};
use tessera_graph::{DType, Dim, Graph, TensorType};
use tessera_interp::{Store, Tensor, run, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM, Load as Stored, named};
use tessera_lower::kept::{self, Layout};
use tessera_lower::{Device, Pins, lower};
use tessera_rule_cases::testing::{gap, reverse_pages, rule_step};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{EntryKind, Model, Port, Role};

fn port(role: Role, ty: TensorType) -> Port {
    Port { role, ty }
}

fn embed_graph(vocab: u64, width: u64, rows: Dim) -> Graph {
    let m = Model::new(vec![
        Dim::fixed(Vocab, vocab),
        Dim::fixed(Hidden, width),
        rows,
    ]);
    let [ids] = m.entry(EntryKind::Forward, [tessera_testkit::graphs::ids([Rows])]);
    let seg = [tessera_graph::PathSeg::Field("embed".into())];
    let table = m.weight(&seg, TensorType::new([Vocab, Hidden], DType::F32));
    m.finish([(Role::Logits, &table.gather(&ids))])
}

#[test]
fn gather_wide_matches_cpu() {
    let mut noise = Noise(101);
    let forms: [&'static dyn Stored; 5] = [
        F32_FORM,
        BF16_FORM,
        FP8_FORM,
        named("q8_0").unwrap(),
        named("q4_0").unwrap(),
    ];
    for &(vocab, width, rows) in &[(16usize, 64usize, 7usize), (12, 7, 5)] {
        let g = embed_graph(vocab as u64, width as u64, Dim::bounded(Rows, 32));
        let w_raw = noise.tensor(vec![vocab, width]);
        // Include an out-of-bounds id to verify zero-fill.
        let id_vals = (0..rows)
            .map(|r| if r + 1 == rows { vocab + 2 } else { (r * 3) % vocab } as u32)
            .collect();
        let ids_t = Tensor::u32(vec![rows], id_vals);

        for &form in &forms {
            if width == 7 && form.name().starts_with('q') {
                continue;
            }
            let w_ref = Tensor::f32(w_raw.shape.clone(), form.roundtrip(w_raw.floats().unwrap()));
            let want = run(&g, from_ref(&w_ref), 0, from_ref(&ids_t)).unwrap();
            for settings in runs() {
                let device = Device::guess(&settings).pinned(Pins::all(form));
                let plan = lower(&g, 0, &[(Rows, rows as u64)], &device).unwrap();
                let diff = gap(plan, &settings, from_ref(&w_ref), from_ref(&ids_t), &want);
                assert!(diff < 1e-4, "gather w={width} {}: {diff:e}", form.name());
            }
        }
    }
}

#[test]
fn kept_gather_wide_matches() {
    let mut noise = Noise(107);
    let layouts: [&'static dyn Layout; 2] = [kept::DENSE, &kept::PAGED16];
    let cases = [
        (F32_FORM, false),
        (BF16_FORM, false),
        (BF16_FORM, true),
        (FP8_FORM, false),
    ];
    for &feat in &[64usize, 7usize] {
        let model = Model::new(vec![
            Dim::bounded(Seqs, 4),
            Dim::bounded(Rows, 16),
            Dim::bounded(Context, 32),
            Dim::fixed(Hidden, feat as u64),
        ]);
        let u32_row = TensorType::new([Rows], DType::U32);
        let [vals, slots, positions] = model.entry(
            EntryKind::Step,
            [
                port(Role::Tokens, TensorType::new([Rows, Hidden], DType::F32)),
                port(Role::Slots, u32_row.clone()),
                port(Role::Positions, u32_row),
            ],
        );
        let cache = model.kept(TensorType::new([Seqs, Context, Hidden], DType::F32));
        let out = vals.append(&cache, [&slots, &positions]).gather(&slots);
        let g = model.finish([(Role::Logits, &out)]);
        for (form, bf_out) in cases {
            let tol = match form.name() {
                "f32" => 1e-4,
                "bf16" => 5e-2,
                _ => 0.3,
            };
            let mut pins = if form.name() == "f32" {
                Pins::default()
            } else {
                Pins::default().kept(form)
            };
            if bf_out {
                pins = pins.activations(BF16_FORM).outputs(BF16_FORM);
            }
            for &layout in &layouts {
                for settings in runs() {
                    let mut store = Store::default();
                    let inputs = [
                        noise.tensor(vec![6, feat]),
                        Tensor::u32(vec![6], vec![0, 0, 0, 1, 1, 2]),
                        Tensor::u32(vec![6], vec![0, 1, 2, 0, 1, 0]),
                    ];
                    let want = run_kept(&g, &[], &mut store, 0, &inputs).unwrap();
                    let mut device = Device::guess(&settings).pinned(pins.clone());
                    device.kept = layout;
                    let plan =
                        lower(&g, 0, &[(Seqs, 4), (Rows, 6), (Context, 3)], &device).unwrap();
                    let step = rule_step(&plan, "gather", Some("kept_gather"));
                    assert_eq!(step.write.form.name(), if bf_out { "bf16" } else { "f32" });
                    let suf = if feat.is_multiple_of(4) { "_x4" } else { "" };
                    let lnm = layout.name();
                    let want_entry = match (form.name(), bf_out) {
                        ("f32", false) => format!("plan_kept_gather{suf}_{lnm}"),
                        (f, false) => format!("plan_kept_gather{suf}_{lnm}_{f}"),
                        (f, true) => format!("plan_kept_gather{suf}_{lnm}_{f}_bf16"),
                    };
                    assert_eq!(step.kernel.source().entry(), want_entry);
                    assert!(plan.index_table.is_none());
                    let mut runner = open(plan, &settings).unwrap();
                    reverse_pages(&mut *runner).unwrap();
                    let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
                    let got = runner.run(&views).unwrap().remove(0);
                    let diff = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
                    assert!(
                        diff < tol,
                        "kept_gather feat={feat} {} {lnm}: {diff:e}",
                        form.name()
                    );
                }
            }
        }
    }
}

#[test]
fn gather_vector_width() {
    for (width, vector, suffix, span) in [
        (12, 1, "", 1),
        (12, 2, "_x2", 2),
        (12, 4, "_x4", 4),
        (7, 2, "", 1),
        (10, 2, "_x2", 2),
        (10, 4, "", 1),
    ] {
        let g = embed_graph(13, width, Dim::fixed(Rows, 3));
        let mut dev = Device::guess(&tessera_run_device::testing::host()).favoring("gather");
        dev.knobs.parse(&format!("gather:vector={vector}")).unwrap();
        let plan = lower(&g, 0, &[], &dev).unwrap();
        let step = rule_step(&plan, "gather", None);
        assert_eq!(step.kernel.source().entry(), format!("plan_gather{suffix}"));
        let expected = 3 * width as usize / span;
        assert!(
            matches!(step.kernel.launches(step)[0].shape, tessera_lower::Shape::Line(n) if n == expected)
        );
    }
}
