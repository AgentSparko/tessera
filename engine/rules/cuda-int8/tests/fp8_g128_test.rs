//! Lowering for `cuda_fp8_g128` decode matmuls.

use tessera_cuda_int8 as _;
use tessera_cuda_linear as _;

#[test]
fn fp8_g128_lowers() {
    use tessera_graph::DimName::*;
    use tessera_graph::{DType, Dim, Port};
    use tessera_lower::form::named;
    use tessera_lower::{Device, Limits, Pins, Platform, explain};
    use tessera_trace::{EntryKind, Linear, Model, Role, Weights, declare};
    #[derive(Weights)]
    struct W {
        #[shape(Hidden, Ffn)]
        w: Linear,
    }
    let form = named("fp8_g128").expect("fp8_g128 form");
    let m = Model::new(vec![
        Dim::bounded(Rows, 16),
        Dim::fixed(Hidden, 256),
        Dim::fixed(Ffn, 64),
    ]);
    let w: W = declare(&m);
    let p = Port {
        role: Role::Tokens,
        ty: tessera_graph::TensorType::new([Rows, Hidden], DType::F32),
    };
    let [x] = m.entry(EntryKind::Forward, [p]);
    let y = x.matmul(&w.w);
    let g = m.finish([(Role::Logits, &y)]);
    let plat = Platform {
        backend: "cuda".into(),
        arch: "sm_121".into(),
        ..Platform::assumed(Limits::assumed())
    };
    let dev = Device::default().on(plat).pinned(Pins::all(form));
    for (rows, want_threads) in [(1u64, 128usize), (2, 128), (3, 192), (12, 192), (16, 192)] {
        let r = explain(&g, 0, &[(Rows, rows)], &dev).unwrap();
        assert!(!r.has_fallbacks(), "cuda rows={rows}: {}", r.format(10));
        let plan = tessera_lower::lower(&g, 0, &[(Rows, rows)], &dev).unwrap();
        let step = plan
            .steps
            .iter()
            .find(|s| s.kernel.name() == "cuda_fp8_g128")
            .unwrap();
        let Some(tessera_lower::Shape::Grid { threads, .. }) = step.kernel.shape() else {
            panic!("expected grid shape for rows={rows}");
        };
        assert_eq!(threads, want_threads, "rows={rows}");
    }
}
