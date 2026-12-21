//! TP=1 and TP=2 parity tests for resident grouped MXFP4.

use tessera_cuda_int8 as _;
use tessera_cuda_linear as _;
use tessera_kernels as _;
use tessera_linear as _;

use tessera_gpukit::backend::Backend;
use tessera_graph::DimName::Rows;
use tessera_graph::{Act, Graph, Op, Row, Stage};
use tessera_interp::Tensor;
use tessera_lower::form::{BF16_FORM, F32_FORM, Pins, named};
use tessera_lower::{Compute, Device, Weight, lower};
use tessera_rule_cases::testing::{
    cuda::{mx_dev, pack_wt},
    mx4::{attach_down_mix, has_entry},
    run_on,
};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::Noise;
use tessera_testkit::graphs::{picked_ffn, push_node, push_relu2};

fn relu2_moe_graph(max_rows: u64, dims: [u64; 4], clamp: f32) -> Graph {
    let mut g = picked_ffn(max_rows, dims, false, false);
    let up = g.entries[0].outputs[0].node;
    let ty = g.nodes[up.0 as usize].ty.clone();
    let mut act_in = up;
    if clamp > 0.0 {
        let s0 = push_node(
            &mut g,
            Op::Row(Row(vec![Stage::Scale(clamp.recip())])),
            vec![up],
            ty.clone(),
        );
        let th = push_node(
            &mut g,
            Op::Row(Row(vec![Stage::Act(Act::Tanh)])),
            vec![s0],
            ty.clone(),
        );
        act_in = push_node(
            &mut g,
            Op::Row(Row(vec![Stage::Scale(clamp)])),
            vec![th],
            ty.clone(),
        );
    }
    g.entries[0].outputs[0].node = push_relu2(&mut g, act_in, ty);
    attach_down_mix(g, dims)
}

#[test]
fn dm256_tp_parity() {
    let mx4 = named("mxfp4").unwrap();
    let mut gpu = runs().into_iter().find(|s| {
        s.gpu() == Some(Backend::Cuda)
            && tessera_run::sizer::platform(s).backend == Backend::Cuda.name()
    });
    let mut plat = mx_dev("sm_121", mx4, Compute::Bf16).platform;
    if let Some(s) = &gpu {
        let probe_g = relu2_moe_graph(2, [2, 2, 512, 2048], 0.0);
        let p = lower(&probe_g, 0, &[(Rows, 2)], &Device::guess(s)).unwrap();
        let live = open(p, s).unwrap().platform();
        if live.mxfp8_tile().is_none() {
            gpu = None;
        } else {
            plat = live.into();
        }
    }
    let mk_dev = |bn: u64| {
        let mut d = Device::default()
            .on(plat.clone())
            .with_compute(Compute::Bf16)
            .pinned(Pins::all(mx4).activations(BF16_FORM).outputs(F32_FORM));
        d.knobs.set("cuda_grouped_mx4:bm", 64).unwrap();
        d.knobs.set("cuda_grouped_mx4:dmix_bn256", bn).unwrap();
        d
    };
    let mut rng = Noise(0x5450_3132);
    // TP=2 and TP=1 parity plus K=768 up reference.
    for (hid, ffn, n_rows) in [
        (512u64, 2048u64, 24usize),
        (512, 2048, 80),
        (512, 4096, 24),
        (512, 4096, 80),
        (768, 2048, 24),
    ] {
        let mut g = relu2_moe_graph(n_rows as u64, [2, 2, hid, ffn], 16.0);
        let p0 = lower(&g, 0, &[(Rows, n_rows as u64)], &mk_dev(0)).unwrap();
        let p2 = lower(&g, 0, &[(Rows, n_rows as u64)], &mk_dev(2)).unwrap();
        assert!(has_entry(&p0, "ds41_mx4_r2q_bm64") && !has_entry(&p0, "ds41_mx4_dm256_sqm64_f32"));
        assert!(has_entry(&p2, "ds41_mx4_r2q_bm64") && has_entry(&p2, "ds41_mx4_dm256_sqm64_f32"));
        let Some(s) = &gpu else { continue };
        if plat.mxfp8_tile().is_none() {
            continue;
        }
        let ws = [
            [2, ffn as usize, hid as usize],
            [2, hid as usize, ffn as usize],
        ]
        .map(|sh| pack_wt(mx4, sh.to_vec(), &mut rng).1);
        let x: Vec<_> = (0..n_rows * hid as usize)
            .map(|_| rng.draw() * 0.25)
            .collect();
        let ins = [
            Tensor::f32(vec![n_rows, hid as usize], BF16_FORM.roundtrip(&x)),
            Tensor::u32(vec![n_rows, 2], [0, 1].repeat(n_rows)),
            Tensor::f32(vec![n_rows, 2], [0.75, 0.25].repeat(n_rows)),
        ];
        let (a, b) = (run_on(p0, s, &ws, &ins), run_on(p2, s, &ws, &ins));
        let (af, bf) = (a.floats().unwrap(), b.floats().unwrap());
        assert!(
            tessera_testkit::cosine_f32(af, bf) > 0.99999
                && tessera_testkit::max_abs_diff(af, bf) < 1e-2
        );
        if hid == 768 {
            let db = mk_dev(0).pinned(Pins::all(mx4).activations(BF16_FORM).outputs(BF16_FORM));
            let pf = lower(&g, 0, &[(Rows, n_rows as u64)], &db).unwrap();
            assert!(has_entry(&pf, "ds41_mx4_r2q_bm64"));
            let mut tap = g.entries[0].outputs[0].clone();
            tap.node = tessera_graph::NodeId(
                g.nodes.iter().position(|n| n.op == Op::Matmul).unwrap() as u32,
            );
            g.entries[0].outputs.push(tap);
            let p_ref = lower(&g, 0, &[(Rows, n_rows as u64)], &db).unwrap();
            assert!(
                !has_entry(&p_ref, "ds41_mx4_r2q_bm64")
                    && p_ref.steps.iter().any(|st| st
                        .kernel
                        .source()
                        .entry()
                        .starts_with("ds41_mx4_gemm"))
            );
            let rf = run_on(p_ref, s, &ws, &ins);
            let ff = run_on(pf, s, &ws, &ins);
            assert_eq!(
                tessera_testkit::max_abs_diff(rf.floats().unwrap(), ff.floats().unwrap()),
                0.0
            );
        }
    }
    // 64/65-row boundary cancellation at both K=2048 (TP=2) and K=4096 (TP=1).
    for ffn in [2048usize, 4096] {
        let kb = ffn / 32;
        let g = relu2_moe_graph(65, [2, 2, 512, ffn as u64], 0.0);
        let d2 = mk_dev(2);
        let (mut wu, mut wd) = (vec![0u8; 2 * ffn * 16 * 17], vec![0u8; 2 * 512 * kb * 17]);
        for r in 0..2 * ffn {
            (wu[r * 16 * 17], wu[r * 16 * 17 + 1]) = (127, 0x02);
        }
        for col in 0..512 {
            for &(b, c) in &[
                (0, 0x0A),
                (1, 0x0A),
                (32, 0x02),
                (33, 0x02),
                (34, 0x02),
                (35, 0x02),
            ] {
                let off = (col * kb + b) * 17;
                (wd[off], wd[off + 1]) = (253, c);
            }
        }
        let ws = [Weight::Packed(mx4, wu), Weight::Packed(mx4, wd)];
        for n_rows in [64usize, 65] {
            let p = lower(&g, 0, &[(Rows, n_rows as u64)], &d2).unwrap();
            assert!(has_entry(&p, "ds41_mx4_dm256_sqm64_f32"));
            let Some(s) = &gpu else { continue };
            if plat.mxfp8_tile().is_none() {
                continue;
            }
            let mut x = vec![0.0f32; n_rows * 512];
            for r in 0..n_rows {
                x[r * 512] = 1.0;
            }
            let ins = [
                Tensor::f32(vec![n_rows, 512], x),
                Tensor::u32(vec![n_rows, 2], [0, 1].repeat(n_rows)),
                Tensor::f32(vec![n_rows, 2], [0.5, 0.0].repeat(n_rows)),
            ];
            let out = run_on(p, s, &ws, &ins);
            let want = 2.0f32.powi(126);
            assert!(
                out.floats()
                    .unwrap()
                    .iter()
                    .all(|v| v.to_bits() == want.to_bits()),
                "ffn={ffn} n_rows={n_rows}"
            );
        }
    }
}
