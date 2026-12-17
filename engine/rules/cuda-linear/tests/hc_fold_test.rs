//! The HyperConn norm writes its MXFP8 prep bit for bit.

use tessera_cuda_kernels as _;
use tessera_cuda_linear as _;
use tessera_device_linear as _;
use tessera_kernels as _;
use tessera_linear as _;

use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::DimName::Rows;
use tessera_graph::{DType, Dim, DimExpr, Graph, PathSeg, TensorType};
use tessera_interp::Tensor;
use tessera_lower::form::{BF16_FORM, named};
use tessera_lower::{Compute, Device, Pins, Settings, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::Noise;
use tessera_trace::{EntryKind, Linear, Model, Port, Role, Vector};

/// `hn = norm(hyper + y * inj) * (1 + gain)`, then `hn @ w`.
fn hc_graph(hc: u64, hidden: u64, n: u64) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 8192)]);
    let r = || DimExpr::from(Rows);
    let ty = |s: Vec<DimExpr>| TensorType::new(s, DType::Bf16);
    let field = |f: &str| [PathSeg::Field(f.into())];
    let gain = Vector::of(m.weight(&field("gain"), ty(vec![(hc * hidden).into()])));
    let w = Linear::of(m.weight(&field("w"), ty(vec![n.into(), (hc * hidden).into()])));
    let port = |s| Port {
        role: Role::Logits,
        ty: ty(s),
    };
    let ports = [
        port(vec![r(), hc.into(), hidden.into()]),
        port(vec![r(), hidden.into()]),
        port(vec![r(), hc.into()]),
    ];
    let [hyper, y, inj] = m.entry(EntryKind::Forward, ports);
    let y = y
        .reshape(vec![r(), 1u64.into(), hidden.into()])
        .expand(1, hc);
    let inj = inj
        .reshape(vec![r(), hc.into(), 1u64.into()])
        .expand(2, hidden);
    let post = hyper.add(&y.mul(&inj));
    let rms = post.rms(1e-6).reshape(vec![r(), (hc * hidden).into()]);
    let hn = rms.add(&rms.mul_vector(&gain));
    let out = hn.matmul(&w);
    m.finish([
        (Role::Logits, &out),
        (Role::Logits, &hn),
        (Role::Logits, &post),
    ])
}

#[test]
fn cuda_hc_fold_parity() {
    let cuda = |s: &Settings| s.gpu() == Some(Backend::Cuda);
    let Some(settings) = runs().into_iter().find(cuda).filter(|_| picked().is_some()) else {
        return;
    };
    let (hc, hidden, n, rows) = (4usize, 2048usize, 2048usize, 1024usize);
    let g = hc_graph(hc as u64, hidden as u64, n as u64);
    let mx8 = named("mxfp8").expect("mxfp8 form");
    let pins = Pins::all(BF16_FORM).pin("w", mx8);
    let dev = Device::guess(&settings)
        .pinned(pins)
        .with_compute(Compute::Bf16);
    if dev.platform.mxfp8_tile().is_none() {
        return;
    }
    let mut off = dev.clone();
    off.knobs.parse("cuda_mm_mxfp8_prefill:fold=0").unwrap();
    let plan = |d: &Device| lower(&g, 0, &[(Rows, rows as u64)], d).unwrap();
    let (fold, prep) = (plan(&dev), plan(&off));
    let preps = |p: &tessera_lower::Plan| {
        p.steps
            .iter()
            .filter(|s| s.kernel.name() == "cuda_mm_mxfp8_prep")
            .count()
    };
    assert_eq!((preps(&fold), preps(&prep)), (0, 1));
    let mut rng = Noise(0x4C_F01D);
    let mut fill = |len: usize, s: f32| (0..len).map(|_| rng.draw() * s).collect::<Vec<f32>>();
    let gain = Tensor::from_bytes(
        vec![hc * hidden],
        DType::Bf16,
        &BF16_FORM.pack(&fill(hc * hidden, 0.5)),
    );
    let w = Tensor::f32(
        vec![n, hc * hidden],
        mx8.roundtrip(&fill(n * hc * hidden, 0.1)),
    );
    let bf = |sh: Vec<usize>, v: &[f32]| Tensor::from_bytes(sh, DType::Bf16, &BF16_FORM.pack(v));
    let ins = [
        bf(vec![rows, hc, hidden], &fill(rows * hc * hidden, 1.0)),
        bf(vec![rows, hidden], &fill(rows * hidden, 1.0)),
        bf(vec![rows, hc], &fill(rows * hc, 1.0)),
    ];
    let outs = [fold, prep].map(|p| {
        let mut rt = open(p, &settings).unwrap();
        rt.load(0, gain.view()).unwrap();
        rt.load(1, w.view()).unwrap();
        rt.run(&ins.iter().map(Tensor::view).collect::<Vec<_>>())
            .unwrap()
    });
    for (a, b) in outs[0].iter().zip(&outs[1]) {
        assert_eq!(a.bytes(), b.bytes(), "fold changes an output");
    }
}
