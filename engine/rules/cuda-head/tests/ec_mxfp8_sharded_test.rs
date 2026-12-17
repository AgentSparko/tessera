//! Sharded upload and raw-fallback CUDA parity tests for `cuda_ec_mxfp8`.

use tessera_cuda_head as _;
use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::{Dim, DimName::Rows};
use tessera_interp::Tensor;
use tessera_lower::form::{BF16_FORM, Weight, named};
use tessera_lower::{Compute, Device, Pick, Pins, Platform, Settings, Share, lower};
use tessera_mem::{
    block::MXFP8,
    ec_mxfp8::{EcMxfp8, pack_matrix, pack_mxfp8},
    form::Form,
};
use tessera_rules as _;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, graphs::linear};

#[test]
fn ec_sharded_raw() {
    tessera_gpukit::testing::require_gpu();
    let Some(s) = (picked() == Some(Backend::Cuda))
        .then(|| runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)))
        .flatten()
    else {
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
    let g = linear(&[Dim::bounded(Rows, 64)], 64, k as u64);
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

#[test]
fn ec_prefill_sizing() {
    let (ec, mxfp8) = (named("ec_mxfp8").unwrap(), named("mxfp8").unwrap());
    let plat = Platform::preset("cuda", "sm_121").unwrap();
    let pins = Pins::default()
        .pin("w", ec)
        .activations(BF16_FORM)
        .outputs(BF16_FORM);
    let bw = Device::default()
        .on(plat)
        .pinned(pins)
        .with_compute(Compute::Bf16);
    for (m, n, k) in [(64, 8192, 7168), (256, 8192, 7168), (512, 12288, 7168)] {
        let g = linear(&[Dim::bounded(Rows, 2048)], k, n);
        let plan = lower(&g, 0, &[(Rows, m)], &bw).unwrap();
        let ns: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        let ok = ns.contains(&"cuda_ec_mxfp8_unpack")
            && ns.iter().any(|s| s.starts_with("cuda_mm_mxfp8_"));
        assert!(ok);
    }
    let g_lin = linear(&[Dim::bounded(Rows, 16)], 7168, 64);
    let cpu = Settings {
        backend: Pick::Cpu,
        ..Settings::default()
    };
    let measure = |form| {
        let d = Device::guess(&cpu).pinned(Pins::default().pin("w", form));
        let plan = lower(&g_lin, 0, &[(Rows, 1)], &d).unwrap();
        let guard = tessera_run::sizer::sizing();
        let _r = open(plan, &cpu).unwrap();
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
