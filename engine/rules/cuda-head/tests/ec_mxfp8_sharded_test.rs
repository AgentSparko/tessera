//! Sharded upload and raw-fallback CUDA parity tests for `cuda_ec_mxfp8`.

use tessera_cuda_head as _;
use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::{DType, Dim, DimName::Rows};
use tessera_interp::Tensor;
use tessera_lower::form::{BF16_FORM, Weight, named};
use tessera_lower::{Compute, Device, Pick, Pins, Platform, Settings, Share, lower};
use tessera_mem::{block::MXFP8, ec_mxfp8::*, form::Form};
use tessera_rules as _;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, graphs::linear, graphs::with_bf16_x};

fn cuda_set() -> Option<Settings> {
    tessera_gpukit::testing::require_gpu();
    (picked() == Some(Backend::Cuda))
        .then(|| runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)))
        .flatten()
}

#[test]
fn ec_sharded_raw() {
    let Some(s) = cuda_set() else {
        return;
    };
    let (m, whole_n, k) = (1usize, 128usize, 512usize);
    let mut noise = Noise(4242);
    let x: Vec<f32> = (0..m * k).map(|_| noise.draw() * 0.1).collect();
    let w: Vec<f32> = (0..whole_n * k).map(|_| noise.draw() * 0.1).collect();
    let whole_ec = pack_matrix(&w, whole_n, k);
    let all_w = EcMxfp8.unpack_all(&whole_ec);
    let w_ref = Tensor::f32(vec![64, k], all_w[64 * k..128 * k].to_vec());
    let xt = Tensor::f32(vec![m, k], x);
    let g = linear(&[Dim::bounded(Rows, 64)], k as u64, 64);
    let eval = |wt| {
        tessera_interp::run(&g, &[wt], 0, std::slice::from_ref(&xt)).unwrap()[0]
            .floats()
            .unwrap()
            .to_vec()
    };
    let want = eval(w_ref);
    let ec = named("ec_mxfp8").unwrap();
    let dev = Device::guess(&s).pinned(Pins::default().pin("w", ec));
    let mut plan = lower(&g, 0, &[(Rows, m as u64)], &dev).unwrap();
    plan.weights[0].share = Some(Share {
        axis: 0,
        first: 64,
        count: 64,
        whole: whole_n,
        inner: k,
        outer_axis: None,
    });
    let mut r1 = open(plan, &s).unwrap();
    r1.load_weight(0, &Weight::Packed(ec, whole_ec)).unwrap();
    let got = r1.run(&[xt.view()]).unwrap()[0].view().to_f32().unwrap();
    for (i, (&a, &b)) in want.iter().zip(&got).enumerate() {
        let ok = a.is_finite() && b.is_finite() && (a - b).abs() <= 1e-4;
        assert!(ok, "sharded @{i}");
    }

    let mut raw = vec![0u8; 64 * (k / 32) * 33];
    for (bi, blk) in raw.as_chunks_mut::<33>().0.iter_mut().enumerate() {
        blk[0] = 127;
        for (j, b) in blk[1..].iter_mut().enumerate() {
            let v = ((bi * 37 + j * 13) & 0xFF) as u8;
            *b = if (v & 0x7F) == 0x7F { v ^ 1 } else { v };
        }
    }
    let want_raw = eval(Tensor::f32(vec![64, k], MXFP8.unpack_all(&raw)));
    let mut r2 = open(lower(&g, 0, &[(Rows, m as u64)], &dev).unwrap(), &s).unwrap();
    r2.load_packed(0, &pack_mxfp8(&raw, 64, k)).unwrap();
    let got_raw = r2.run(&[xt.view()]).unwrap()[0].view().to_f32().unwrap();
    for (i, (&a, &b)) in want_raw.iter().zip(&got_raw).enumerate() {
        let rel = (a - b).abs() / a.abs().max(1.0);
        assert!(a.is_finite() && b.is_finite() && rel <= 1e-4, "raw @{i}");
    }
}

fn ec_pins() -> Pins {
    Pins::default()
        .pin("w", named("ec_mxfp8").unwrap())
        .activations(BF16_FORM)
        .outputs(BF16_FORM)
}

#[test]
fn ec_prefill_sizing() {
    let (ec, mxfp8) = (named("ec_mxfp8").unwrap(), named("mxfp8").unwrap());
    let bw = Device::default()
        .on(Platform::preset("cuda", "sm_121").unwrap())
        .pinned(ec_pins())
        .with_compute(Compute::Bf16);
    let bw120 = bw.clone().on(Platform::preset("cuda", "sm_120").unwrap());
    let mut bw_no_tc = bw.clone();
    bw_no_tc.knobs.parse("cuda_ec_mxfp8:tc=0").unwrap();
    #[rustfmt::skip]
    let checks = [(4u64, 32320u64, 5120u64, &bw, 'd'), (5, 32320, 5120, &bw, 't'),
        (9, 8192, 5120, &bw, 't'), (64, 8192, 7168, &bw, 't'), (80, 8192, 7168, &bw, 'u'),
        (128, 8192, 7168, &bw, 'u'), (64, 8192, 7168, &bw_no_tc, 'u'), (256, 12288, 7168, &bw, 'u'),
        (8, 32320, 5120, &bw120, 'd'), (9, 32320, 5120, &bw120, 't'), (16, 512, 5120, &bw120, 'd'),
        (31, 32320, 5120, &bw120, 't'), (32, 32320, 5120, &bw120, 'u'), (64, 8192, 5120, &bw120, 'u')];
    for (m, n, k, d, kind) in checks {
        let g = linear(&[Dim::bounded(Rows, 2048)], k, n);
        let plan = lower(&g, 0, &[(Rows, m)], d).unwrap();
        let has = |p: &str| plan.steps.iter().any(|s| s.kernel.name().starts_with(p));
        let ok = match kind {
            'd' => plan
                .steps
                .iter()
                .any(|s| s.kernel.name() == "cuda_ec_mxfp8"),
            't' => has("cuda_ec_mxfp8_tc"),
            _ => has("cuda_ec_mxfp8_unpack") && has("cuda_mm_mxfp8_"),
        };
        assert!(ok, "m={m} kind={kind}");
    }
    let g_lin = linear(&[Dim::bounded(Rows, 16)], 7168, 64);
    let cpu = Settings {
        backend: Pick::Cpu,
        ..Settings::default()
    };
    let measure = |form| {
        let d = Device::guess(&cpu).pinned(Pins::default().pin("w", form));
        let guard = tessera_run::sizer::sizing();
        let _r = open(lower(&g_lin, 0, &[(Rows, 1)], &d).unwrap(), &cpu).unwrap();
        guard.sized().weights
    };
    let (w_m8, w_ec) = (measure(mxfp8), measure(ec));
    assert!(w_ec * 100 < w_m8 * 90, "sizer {w_ec} vs mxfp8 {w_m8}");
    let d_ec = Device::guess(&cpu).pinned(Pins::default().pin("w", ec));
    let x = tessera_mem::Tensor::f32(vec![1, 7168], vec![0.5; 7168]);
    let p1 = lower(&g_lin, 0, &[(Rows, 1)], &d_ec).unwrap();
    let p2 = lower(&g_lin, 0, &[(Rows, 4)], &d_ec).unwrap();
    let mut r = open(p1.clone(), &cpu).unwrap();
    let data: Vec<f32> = (0..64 * 7168)
        .map(|i| ((i % 17) as f32 - 8.) * 0.01)
        .collect();
    let packed = pack_matrix(&data, 64, 7168);
    let packed_len = packed.len();
    r.load_weight(0, &Weight::Packed(ec, packed)).unwrap();
    assert_eq!(r.run(&[x.view()]).unwrap()[0].len(), 64);
    r.replan(&p2).unwrap();
    let gen1 = r.held().generation();
    r.replan(&p1).unwrap();
    let slot = r.plan().weights[0].slot;
    assert_eq!(r.held().generation(), gen1);
    assert_eq!(r.held().bytes(slot).unwrap().len(), packed_len);
    assert!((r.held().total() as usize) < mxfp8.bytes(64 * 7168) + 65_536);
}

#[test]
fn ec_tc_parity() {
    let Some(s) = cuda_set() else { return };
    let mut dev = Device::guess(&s)
        .pinned(ec_pins())
        .with_compute(Compute::Bf16)
        .favoring("cuda_ec_mxfp8_tc");
    if dev.platform.mxfp8_tile().is_none() {
        return;
    }
    dev.knobs.parse("cuda_ec_mxfp8:tc_max_rows=256").unwrap();
    let mut noise = Noise(0xEC7C_0001);
    #[rustfmt::skip]
    let cases = [(9usize, 4099usize, 1024usize), (16, 2048, 1024), (24, 2055, 512),
        (32, 2048, 512), (48, 2051, 512), (64, 2048, 512), (96, 2048, 512), (128, 2055, 512),
        (192, 2051, 512)];
    for (m, n, k) in cases {
        let x: Vec<f32> = (0..m * k).map(|_| noise.draw() * 0.1).collect();
        let w: Vec<f32> = (0..n * k).map(|_| noise.draw() * 0.1).collect();
        let packed = pack_matrix(&w, n, k);
        let w_ref = Tensor::f32(vec![n, k], EcMxfp8.unpack_all(&packed));
        let x_bf = BF16_FORM.roundtrip(&x);
        let g = linear(&[Dim::bounded(Rows, 512)], k as u64, n as u64);
        let xt_ref = Tensor::f32(vec![m, k], x_bf.clone());
        let want = tessera_interp::run(&g, &[w_ref], 0, &[xt_ref]).unwrap()[0]
            .floats()
            .unwrap()
            .to_vec();
        let plan = lower(&with_bf16_x(g), 0, &[(Rows, m as u64)], &dev).unwrap();
        let ok = plan
            .steps
            .iter()
            .any(|s| s.kernel.name() == "cuda_ec_mxfp8_tc");
        assert!(ok, "no tc {m}x{n}");
        let mut r = open(plan, &s).unwrap();
        r.load_packed(0, &packed).unwrap();
        let xt = Tensor::from_bytes(vec![m, k], DType::Bf16, &BF16_FORM.pack(&x_bf));
        let got = r.run(&[xt.view()]).unwrap()[0].view().to_f32().unwrap();
        let (mut d, mut a2, mut b2) = (0.0f64, 0.0f64, 0.0f64);
        for (&a, &b) in want.iter().zip(&got) {
            assert!(a.is_finite() && b.is_finite(), "nan {m}x{n}x{k}");
            d += f64::from(a) * f64::from(b);
            a2 += f64::from(a * a);
            b2 += f64::from(b * b);
        }
        assert!(d / (a2.sqrt() * b2.sqrt()).max(1e-12) >= 0.999, "cos {m}");
    }
}
