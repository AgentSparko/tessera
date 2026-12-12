//! Tests for ReLU^2-fused MXFP8 decode GEMV rule.

mod common;

use tessera_rule_cases::testing::{
    cuda::cuda_settings, cuda::cuda_sized, cuda::opt_bf16_x, cuda::ref_out, cuda::step_entry,
    cuda::step_text,
};

use tessera_cuda_linear as _;
use tessera_device_linear as _;

use common::{act_in, gpu_out, push_relu2};
use tessera_graph::DimName::Rows;
use tessera_graph::{Dim, Graph, NodeId};
use tessera_interp::Tensor;
use tessera_lower::form::{BF16_FORM, F32_FORM, named};
use tessera_lower::{Device, Pins, Shape, lower};
use tessera_testkit::graphs::linear;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};

fn spark_dev(pins: Pins) -> Device {
    let gpu = cuda_sized("sm_121a", "NVIDIA GB10", 48, 273e9, Some(true));
    Device::default().on(gpu).pinned(pins)
}

fn add_relu2(g: &mut Graph) -> (NodeId, NodeId) {
    let mat = g.entries[0].outputs[0].node;
    let ty = g.nodes[mat.0 as usize].ty.clone();
    let sq = push_relu2(g, mat, ty);
    g.entries[0].outputs[0].node = sq;
    (NodeId(sq.0 - 1), sq)
}

fn relu2_graph(k: u64, n: u64, bf16: bool) -> (Graph, NodeId, NodeId) {
    let mut g = opt_bf16_x(linear(&[Dim::bounded(Rows, 64)], k, n), bf16);
    let (relu, sq) = add_relu2(&mut g);
    (g, relu, sq)
}

fn mxfp8_pins(out_bf16: bool, act_bf16: bool) -> Pins {
    let mut pins = Pins::default().pin("w", named("mxfp8").expect("mxfp8 form"));
    if out_bf16 {
        pins = pins.outputs(BF16_FORM);
    }
    if act_bf16 {
        pins = pins.activations(BF16_FORM);
    }
    pins
}

#[test]
fn decode_mxfp8_relu2() {
    for (bf16, act) in [(false, false), (true, false), (true, true)] {
        let (g, _, _) = relu2_graph(8192, 8192, bf16);
        let plan = lower(&g, 0, &[(Rows, 1)], &spark_dev(mxfp8_pins(bf16, act))).expect("lowers");
        let s = &plan.steps[0];
        assert_eq!(
            (plan.steps.len(), s.kernel.name()),
            (1, "fast_gemv_mxfp8_relu2")
        );
        assert_eq!(step_entry(s), "tessera_gemv_mxfp8_relu2");
        assert_eq!(s.kernel.shape(), Some(Shape::grid((8192 / 8, 1), 256)));
        assert_eq!(step_text(s).contains("#define MID_BF16 1"), act);
    }
}

#[test]
fn decode_relu2_scoped_knobs() {
    let pins = Pins::default().pin("w", named("mxfp8").expect("mxfp8"));
    let mut g = linear(&[Dim::bounded(Rows, 64)], 8192, 8192);
    add_relu2(&mut g);
    let run =
        |gr: &Graph, ds: &[(_, u64)], d: &Device| lower(gr, 0, ds, d).unwrap().steps.remove(0);
    let base_key = run(&g, &[(Rows, 1)], &spark_dev(pins.clone()))
        .kernel
        .load_key();
    let dev_with = |sfx: &str| {
        let mut d = spark_dev(pins.clone());
        for kv in ["min_blocks=3", "load_hint=1", "unroll=4"] {
            d.knobs
                .parse(&format!("fast_gemv_mxfp8_relu2:{kv},{sfx}"))
                .unwrap();
        }
        d
    };
    let hit = dev_with("rows=1..1,chip=sm_121a");
    let st_hit = run(&g, &[(Rows, 1)], &hit);
    assert_ne!(st_hit.kernel.load_key(), base_key);
    for d in ["RELU2_BLK 3", "RELU2_LOAD 1", "RELU2_UNROLL 4"] {
        assert!(step_text(&st_hit).contains(&format!("#define GEMV_MXFP8_{d}")));
    }
    for sfx in ["rows=2..8", "chip=sm_89"] {
        assert_eq!(
            run(&g, &[(Rows, 1)], &dev_with(sfx)).kernel.load_key(),
            base_key
        );
    }
    let mut g_st = linear(&[], 8192, 8192);
    add_relu2(&mut g_st);
    assert!(step_text(&run(&g_st, &[], &hit)).contains("#define GEMV_MXFP8_RELU2_BLK 3"));
    g_st.dims.push(Dim::bounded(Rows, 64));
    let div = dev_with("rows=9..9,chip=sm_121a");
    assert!(step_text(&run(&g_st, &[(Rows, 9)], &div)).contains("#define GEMV_MXFP8_RELU2_BLK 3"));
    assert_eq!(run(&g_st, &[(Rows, 9)], &hit).kernel.load_key(), base_key);
    let gb10 = Device::default()
        .on(cuda_sized("sm_121", "NVIDIA GB10", 48, 273e9, Some(true)))
        .pinned(pins);
    let st_gb10 = run(&g, &[(Rows, 1)], &gb10);
    for d in ["RELU2_LOAD 1", "RELU2_UNROLL 1"] {
        assert!(step_text(&st_gb10).contains(&format!("#define GEMV_MXFP8_{d}")));
    }
}

#[test]
fn decode_relu2_shared() {
    let (mut g, relu, sq) = relu2_graph(8192, 8192, false);
    let out0 = g.entries[0].outputs[0].clone();
    g.entries[0]
        .outputs
        .push(tessera_graph::Output { node: relu, ..out0 });
    assert_eq!(g.entries[0].outputs[0].node, sq);
    let plan = lower(&g, 0, &[(Rows, 1)], &spark_dev(mxfp8_pins(false, false))).unwrap();
    assert!(
        plan.steps
            .iter()
            .all(|s| s.kernel.name() != "fast_gemv_mxfp8_relu2")
    );
}

#[test]
fn decode_cuda_parity() {
    // 1 + 1/256 rounds to 1.0 in BF16.
    let probe = 1.0f32 + 1.0 / 256.0;
    assert_eq!(BF16_FORM.roundtrip(&[probe])[0], 1.0);
    let Some(settings) = cuda_settings() else {
        return;
    };
    let form = named("mxfp8").expect("mxfp8 form");
    for (k, n) in [
        (2048usize, 1024usize),
        (2304, 1024),
        (2048, 256),
        (2304, 256),
    ] {
        let (g, _, _) = relu2_graph(k as u64, n as u64, false);
        let mut x_raw = vec![0.0f32; k];
        (x_raw[0], x_raw[32]) = (1.0, 1.0 / 256.0);
        let mut w_raw = vec![0.0f32; n * k];
        (w_raw[0], w_raw[32], w_raw[k]) = (1.0, 1.0, -1.0);
        let mut rng = Noise(17 + n as u64);
        for v in &mut w_raw[2 * k..] {
            *v = rng.draw() * 0.25;
        }
        let w_t = Tensor::f32(vec![n, k], form.roundtrip(&w_raw));
        let x_f32 = Tensor::f32(vec![1, k], F32_FORM.roundtrip(&x_raw));

        // BF16 intermediate rounding preserves bf16(1 + 1/256)^2 == 1.0.
        let (g_bf, _, _) = relu2_graph(k as u64, n as u64, true);
        let dev_bf = Device::guess(&settings).pinned(mxfp8_pins(true, true));
        let plan_bf = lower(&g_bf, 0, &[(Rows, 1)], &dev_bf).expect("lower bf16");
        assert_eq!(plan_bf.steps[0].kernel.name(), "fast_gemv_mxfp8_relu2");
        let x_bf = act_in(vec![1, k], &x_raw, true);
        let bf = gpu_out(plan_bf, &settings, &[&w_t], &[x_bf]);
        assert_eq!((bf[0], bf[1]), (1.0, 0.0), "bf16 mid/relu failed");

        // F32 path matches interpreter directly.
        let want = ref_out(&g, std::slice::from_ref(&w_t), std::slice::from_ref(&x_f32));
        let dev_f = Device::guess(&settings).pinned(mxfp8_pins(false, false));
        let plan_f = lower(&g, 0, &[(Rows, 1)], &dev_f).expect("lower f32");
        assert_eq!(plan_f.steps[0].kernel.name(), "fast_gemv_mxfp8_relu2");
        let got_f = gpu_out(plan_f, &settings, &[&w_t], &[x_f32]);
        let diff = max_abs_diff(&want, &got_f);
        assert!(diff <= 1e-4, "f32 parity mismatch: {diff:e}");
    }
}

#[test]
fn relu2_scale_finite() {
    let form = named("mxfp8").expect("mxfp8 form");
    let (w_val, x_val, want) = (2.0f32.powi(-96), 2.0f32.powi(125), 2.0f32.powi(58));
    // Tiny weight times huge activation stays finite when pre-scaled.
    assert_eq!(form.roundtrip(&[w_val; 32])[0], w_val);
    let Some(settings) = cuda_settings() else {
        return;
    };
    let (k, n) = (2048usize, 1024usize);
    let (mut w_raw, mut x_raw) = (vec![0.0f32; n * k], vec![0.0f32; k]);
    (w_raw[0], x_raw[0]) = (w_val, x_val);
    let w_t = Tensor::f32(vec![n, k], form.roundtrip(&w_raw));
    for bf16 in [false, true] {
        let (g, _, _) = relu2_graph(k as u64, n as u64, bf16);
        let dev = Device::guess(&settings)
            .pinned(mxfp8_pins(bf16, bf16))
            .favoring("fast_gemv_mxfp8_relu2");
        let plan = lower(&g, 0, &[(Rows, 1)], &dev).expect("lower");
        assert_eq!(plan.steps[0].kernel.name(), "fast_gemv_mxfp8_relu2");
        let x_in = act_in(vec![1, k], &x_raw, bf16);
        let got = gpu_out(plan, &settings, &[&w_t], &[x_in]);
        assert_eq!(got[0], want, "bf16={bf16}: got={}", got[0]);
    }
}

/// CUDA parity of MXINT8 weight matmuls with the host.
#[test]
fn cuda_mxint8_parity() {
    let Some(settings) = cuda_settings() else {
        return;
    };
    let form = named("mxint8").expect("mxint8 form");
    let mut rng = Noise(0x1A78_0001);
    let dev = Device::guess(&settings).pinned(Pins::all(form));
    let mut tile_x = dev.clone();
    tile_x.knobs.parse("fast_mm_mxfp8:mxint8_bf16_x=0").unwrap();
    for (k, n) in [(2048u64, 4096u64), (8192, 256), (4096, 2048), (288, 144)] {
        let g = linear(&[Dim::bounded(Rows, 1024)], k, n);
        let raw: Vec<f32> = (0..n * k).map(|_| rng.draw() * 0.5).collect();
        let w = Tensor::f32(vec![n as usize, k as usize], form.roundtrip(&raw));
        for m in [1u64, 2, 4, 8, 24, 64, 1024] {
            let xs = (0..m * k).map(|_| rng.draw()).collect();
            let x = Tensor::f32(vec![m as usize, k as usize], xs);
            let want = ref_out(&g, std::slice::from_ref(&w), std::slice::from_ref(&x));
            let got = [&dev, &tile_x].map(|d| {
                let plan = lower(&g, 0, &[(Rows, m)], d).unwrap();
                gpu_out(plan, &settings, &[&w], std::slice::from_ref(&x))
            });
            let same = got[0]
                .iter()
                .zip(&got[1])
                .all(|(p, q)| p.to_bits() == q.to_bits());
            let cos = cosine_f32(&got[0], &want);
            assert!(cos >= 0.9999 && same, "mxint8 {m}x{n}x{k}: cos={cos}");
        }
    }
}
