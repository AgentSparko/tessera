//! Verifies native Metal half-MMA whole-sequence FlashAttention-2.

use tessera_graph::DimName::{Context, HeadDim, Heads, KvHeads, Rows, Seqs};
use tessera_graph::{DType, Dim, EntryKind, Graph, Mask, Port, Role, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Backend, Compute, Device, Pins, Plan, Settings, lower};
use tessera_metal_kernels as _;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::Model;

fn metal() -> Option<Settings> {
    runs().into_iter().find(|s| s.gpu() == Some(Backend::Metal))
}

fn has_rule(plan: &Plan, rule: &str) -> bool {
    plan.steps.iter().any(|s| s.rule == rule)
}

fn whole_graph(
    mask: Mask,
    [heads, kv_heads, width]: [u64; 3],
    max_s: u64,
    max_q: u64,
    max_k: u64,
) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Seqs, max_s),
        Dim::bounded(Rows, max_q),
        Dim::bounded(Context, max_k),
        Dim::fixed(Heads, heads),
        Dim::fixed(KvHeads, kv_heads),
        Dim::fixed(HeadDim, width),
    ]);
    let q = Port {
        role: Role::Tokens,
        ty: TensorType::new([Seqs, Rows, Heads, HeadDim], DType::F32),
    };
    let kv = || Port {
        role: Role::Keys,
        ty: TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32),
    };
    let [q, k, v] = m.entry(EntryKind::Forward, [q, kv(), kv()]);
    let (q, k, v) = (q.scale(1.0), k.scale(1.0), v.scale(1.0));
    let scale = 1.0f32 / (width as f32).sqrt();
    let out = m.attend(mask, scale, [&q, &k, &v], None);
    m.finish([(Role::Logits, &out)])
}

#[test]
fn flash_metal_matches() {
    let Some(settings) = metal() else {
        return;
    };
    let mut draws = Noise(123);
    let cases = [
        (
            Mask::Bidirectional,
            [4u64, 4, 128],
            1usize,
            97usize,
            97usize,
        ),
        (Mask::Bidirectional, [4, 4, 128], 1, 73, 130),
        (Mask::Bidirectional, [8, 4, 64], 1, 35, 141),
        (Mask::Causal, [4, 2, 128], 2, 70, 70),
        (Mask::Within(32), [4, 2, 64], 1, 64, 96),
    ];
    for (mask, dims, seqs, qn, kn) in cases {
        let [h, kvh, w] = dims.map(|d| d as usize);
        let g = whole_graph(mask, dims, seqs as u64, qn as u64, kn as u64);
        let inputs = [
            draws.tensor(vec![seqs, qn, h, w]),
            draws.tensor(vec![seqs, kn, kvh, w]),
            draws.tensor(vec![seqs, kn, kvh, w]),
        ];
        let want = run(&g, &[], 0, &inputs).unwrap().remove(0);
        let sizes = [(Seqs, seqs as u64), (Rows, qn as u64), (Context, kn as u64)];
        // Exact f32 stays off half-MMA flash_metal.
        let exact = Device::guess(&settings);
        assert!(lower(&g, 0, &sizes, &exact).is_err());
        for (pins, tol) in [
            (Pins::default(), 5e-3f32),
            (
                Pins::default().activations(BF16_FORM).outputs(BF16_FORM),
                2e-2,
            ),
        ] {
            let dev = Device::guess(&settings)
                .with_compute(Compute::Bf16)
                .pinned(pins.clone());
            let plan = lower(&g, 0, &sizes, &dev).unwrap();
            assert!(has_rule(&plan, "flash_metal"), "q={qn} k={kn} {pins:?}");
            let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
            let got = open(plan, &settings)
                .unwrap()
                .run(&views)
                .unwrap()
                .remove(0);
            let diff = max_abs_diff(got.floats().unwrap(), want.floats().unwrap());
            assert!(diff < tol, "q={qn} k={kn} {pins:?}: diff={diff}");
        }
    }
}
