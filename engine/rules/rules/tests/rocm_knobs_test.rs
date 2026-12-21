//! Validates ROCm tuning knob bounds, scoping, and lowering effects.

use tessera_gpukit::backend::Backend;
use tessera_gpukit::platform::Platform;
use tessera_graph::DimName::Rows;
use tessera_graph::{Act, Dim, Graph, Op, Output, PathSeg, Role, Row, Stage};
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Device, Knobs, Pins, Shape, Source, lower};
use tessera_rules as _;
use tessera_testkit::graphs::{linear, push_node};

fn run_plan(g: &Graph, specs: &[&str]) -> (Shape, &'static str, &'static str) {
    let p = Platform::preset("rocm", "gfx1100").unwrap();
    let mut dev = Device::default().on(p).pinned(Pins::all(BF16_FORM));
    for s in specs {
        dev.knobs.parse(s).unwrap();
    }
    let k = &lower(g, 0, &[(Rows, 1)], &dev).unwrap().steps[0].kernel;
    let Source::Fixed { text, entry } = k.source() else {
        panic!("expected fixed source")
    };
    (k.shape().unwrap(), text[Backend::Rocm], entry)
}

#[test]
fn rocm_knobs_parse() {
    const WAVES: &str = "rocm_fast_qsa:waves_per_eu rocm_fast_qsa:keys_waves_per_eu \
        conv_silu_rms_rocm:waves_per_eu rocm_hc_post:waves_per_eu rocm_hc_post:norm_waves_per_eu \
        rocm_hc_post:norm_inj_waves_per_eu rocm_hc_up_mix:waves_per_eu norm_gate_rocm:waves_per_eu \
        rocm_bf16_multi:waves_per_eu rocm_gdn_ab:waves_per_eu rocm_gemv_bf16:waves_per_eu";
    const RANGED: &str = "rocm_fast_qsa:score_batch=128/0 conv_silu_rms_rocm:walk_rows=32/1 \
        rocm_hc_post:inject_min_rows=16/0 norm_gate_rocm:small_row_limit=128/4097 \
        rocm_bf16_multi:warps=4/0 rocm_bf16_multi:narrow_warps=8/17 \
        rocm_bf16_multi:narrow_max_n=256/1025 rocm_bf16_multi:narrow_min_k=512/128 \
        rocm_bf16_multi:coop_min_k=512/128 rocm_bf16_multi:coop_max_n=0/200000 \
        rocm_bf16_multi:max_groups=192/39 rocm_bf16_multi:swiglu_max_groups=80/39 rocm_gdn_ab:warps=8/17 \
        rocm_picked_trellis:group_min_rows=8/0 rocm_picked_glu:group_min_rows=8/0";
    let mut bad = Knobs::default();
    for s in WAVES.split_whitespace() {
        assert!(bad.parse(&format!("{s}=0")).is_err() && bad.parse(&format!("{s}=17")).is_err());
        Knobs::default()
            .parse(&format!("{s}=4,rows=1..8,chip=gfx1100"))
            .unwrap();
    }
    for item in RANGED.split_whitespace() {
        let (s, v) = item.split_once('=').unwrap();
        let (good, bad_v) = v.split_once('/').unwrap();
        assert!(bad.parse(&format!("{s}={bad_v}")).is_err(), "{item}");
        Knobs::default()
            .parse(&format!("{s}={good},rows=1..64,chip=gfx1100"))
            .unwrap();
    }
}

#[test]
fn rocm_knobs_lower() {
    let g_lin = linear(&[Dim::bounded(Rows, 64)], 2048, 4096);
    assert_eq!(run_plan(&g_lin, &[]).0, Shape::grid((192, 1), 256));
    assert!(
        run_plan(
            &g_lin,
            &["rocm_gemv_bf16:waves_per_eu=4,rows=1..1,chip=gfx1100"]
        )
        .1
        .starts_with("#define ROCM_GEMV_WAVES 4\n")
    );
    let mut g = linear(&[Dim::bounded(Rows, 64)], 2048, 2048);
    let mat = g.entries[0].outputs[0].node;
    let (x, w_ty, y_ty) = (
        g.nodes[mat.0 as usize].args[0],
        g.weights[0].ty.clone(),
        g.nodes[mat.0 as usize].ty.clone(),
    );
    let mut w1 = g.weights[0].clone();
    w1.path = vec![PathSeg::Field("w1".into())];
    g.weights.push(w1);
    let w1n = push_node(&mut g, Op::Weight(1), vec![], w_ty);
    let y1 = push_node(&mut g, Op::Matmul, vec![x, w1n], y_ty.clone());
    let sum = push_node(&mut g, Op::Row(Row(vec![Stage::Add])), vec![mat, y1], y_ty);
    g.entries[0].outputs = vec![Output {
        role: Role::Logits,
        node: sum,
    }];
    assert_eq!(run_plan(&g, &[]).0, Shape::grid((2048, 1), 256));
    let (sh, txt, _) = run_plan(
        &g,
        &[
            "rocm_bf16_multi:max_groups=192",
            "rocm_bf16_multi:waves_per_eu=4",
        ],
    );
    assert_eq!(sh, Shape::grid((192, 1), 256));
    assert!(txt.starts_with("#define BM_WAVES 4\n"));
    assert_eq!(
        run_plan(&g, &["rocm_bf16_multi:coop_max_n=0"]).2,
        "bm_wide_f32_v2"
    );
    let ty = g.nodes[y1.0 as usize].ty.clone();
    let sig = push_node(
        &mut g,
        Op::Row(Row(vec![Stage::Act(Act::Sigmoid)])),
        vec![y1],
        ty.clone(),
    );
    let sum2 = push_node(&mut g, Op::Row(Row(vec![Stage::Add])), vec![mat, sig], ty);
    g.entries[0].outputs = vec![Output {
        role: Role::Logits,
        node: sum2,
    }];
    assert_eq!(run_plan(&g, &[]).2, "bm_coop_f32_v2");
}
