//! Fused GeGLU trellis prefill lowering and live CUDA parity tests.

use tessera_cuda_linear as _;
use tessera_cuda_rocm_trellis as _;
use tessera_device_linear as _;
use tessera_graph::DimName::{Ffn, Hidden, Rows};
use tessera_graph::{Act, DType, Dim, EntryKind, Graph, Port, Role, TensorType};
use tessera_kernels as _;
use tessera_lower::{Compute, form::Weight, form::named};
use tessera_mem::trellis::INPUT_SIDE;
use tessera_rule_cases::testing::trellis::{
    fill_f32, first_out, live_cuda, low, pack_form, pinned,
};
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};
use tessera_trace::{Linear, Model, Vector, Weights, declare};

#[derive(Weights)]
struct TurnedW {
    #[shape(Hidden)]
    suh: Vector,
    #[shape(Hidden, Ffn)]
    w: Linear,
    #[shape(Ffn)]
    svh: Vector,
}

/// Builds `svh * WHT(WHT(suh * (gelu_tanh(gate) * up)) @ w)`.
fn geglu_graph(m_max: u64, k: u64, n: u64) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Rows, m_max),
        Dim::fixed(Hidden, k),
        Dim::fixed(Ffn, n),
    ]);
    let w: TurnedW = declare(&m);
    let ty = TensorType::new(vec![Rows.into(), Hidden.into()], DType::F32);
    let [gate, up] = m.entry(
        EntryKind::Forward,
        [
            Port {
                role: Role::Logits,
                ty: ty.clone(),
            },
            Port {
                role: Role::Logits,
                ty,
            },
        ],
    );
    let h = gate.act(Act::GeluTanh).mul(&up);
    let y = h.mul_vector(&w.suh).hadamard(128).matmul(&w.w);
    m.finish([(Role::Logits, &y.hadamard(128).mul_vector(&w.svh))])
}

/// Verifies fused GeGLU prep matches unfused GPU across all formats.
#[test]
fn trellis_geglu_parity() {
    let Some((target, live)) = live_cuda() else {
        return;
    };
    let mut rng = Noise(0x6E61);
    let fname = "trellis_k4_pmul1x_f16";
    let cases: &[(&str, usize, usize, usize, &[&str])] = &[
        ("f16_k512", 73, 512, 512, &[]),
        ("mx8_k512", 130, 512, 512, &["trellis_turned:mx8_f16=1"]),
        ("a8_tok_k512", 73, 512, 512, &["trellis_turned:a8=1"]),
        ("a8_tok_k2048", 130, 2048, 512, &["trellis_turned:a8=1"]),
        ("a8_tok_2pass", 73, 3072, 512, &["trellis_turned:a8=1"]),
        (
            "a8_blk_k512",
            130,
            512,
            512,
            &["trellis_turned:a8=1", "trellis_turned:a8_scale=1"],
        ),
    ];
    for &(label, m, k, n, extra) in cases {
        let g = geglu_graph(m as u64, k as u64, n as u64);
        let bytes = pack_form([1, k, n], fname, None, INPUT_SIDE, &mut rng);
        let suh = fill_f32(vec![k], 1.0, &mut rng);
        let svh = fill_f32(vec![n], 1.0, &mut rng);
        let gate = fill_f32(vec![m, k], 1.0, &mut rng);
        let up = fill_f32(vec![m, k], 1.0, &mut rng);
        let load = named(fname).unwrap();

        let run_case = |enable: usize| {
            let mut dev = pinned(&live, Compute::Bf16, fname);
            dev.knobs
                .parse(&format!("trellis_geglu:enable={enable}"))
                .unwrap();
            dev.knobs.parse("trellis_geglu:min_base=1").unwrap();
            for kv in extra {
                dev.knobs.parse(kv).unwrap();
            }
            let plan = low(&g, m as u64, &dev);
            let has_geglu = plan
                .steps
                .iter()
                .any(|s| s.kernel.name().starts_with("trellis_prep_geglu"));
            assert_eq!(has_geglu, enable == 1, "{label}: fused={has_geglu}");
            let mut runner = tessera_run::open(plan, &target).unwrap();
            runner.load_weight(0, &Weight::Floats(suh.clone())).unwrap();
            runner
                .load_weight(1, &Weight::Packed(load, bytes.clone()))
                .unwrap();
            runner.load_weight(2, &Weight::Floats(svh.clone())).unwrap();
            first_out(&mut *runner, &[gate.clone(), up.clone()])
        };

        let want = run_case(0);
        let got = run_case(1);
        let top = want.iter().fold(0f32, |a, v| a.max(v.abs()));
        let (off, cos) = (max_abs_diff(&got, &want) / top, cosine_f32(&got, &want));
        assert!(off < 5e-3 && cos > 0.9999, "{label}: off={off} cos={cos}");
    }
}
