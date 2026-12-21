//! Helpers the kernel tests share.
#![allow(dead_code)]
use std::borrow::Borrow;
use tessera_cuda_delta as _;
use tessera_fused as _;
use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::Platform;
use tessera_graph::{Act, DType, Graph};
use tessera_interp::Tensor;
use tessera_kernels as _;
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Limits, Pins, Plan, Settings, Source, Step};
pub use tessera_rule_cases::testing::*;
use tessera_run::open;
use tessera_testkit::graphs::{MlpPart, NormGate, SharedMlp, norm_gate, shared_mlp};
use tessera_testkit::x_pair_of;
/// `gpu_runs`, when `backend` is also the picked backend.
pub fn live_runs(backend: Backend) -> Option<Settings> {
    picked().filter(|&b| b == backend).and_then(gpu_runs)
}
/// `live_runs` for CUDA.
pub fn cuda() -> Option<Settings> {
    live_runs(Backend::Cuda)
}
/// The live CUDA device. Panics when `probe` cannot open.
pub fn live_platform(probe: impl FnOnce(&Settings) -> Plan) -> Option<(Settings, Platform)> {
    let s = cuda()?;
    Some((s.clone(), open(probe(&s), &s).unwrap().platform()))
}
/// Opens `plan`, loads `weights` in order and runs `inputs`.
pub fn exec<T: Borrow<Tensor>>(p: Plan, ws: &[Tensor], xs: &[T], s: &Settings) -> Vec<Tensor> {
    let mut r = open(p, s).unwrap();
    ws.iter()
        .enumerate()
        .for_each(|(i, w)| r.load(i as u32, w.view()).unwrap());
    r.run(&xs.iter().map(|t| t.borrow().view()).collect::<Vec<_>>())
        .unwrap()
}
/// A tensor of `vals`, rounded to BF16 when `dt` asks.
pub fn typed(shape: Vec<usize>, dt: DType, vals: Vec<f32>) -> Tensor {
    x_pair_of(shape, vals, dt == DType::Bf16).1
}
/// `p` with BF16 activations and outputs.
pub fn bf16_io(p: Pins) -> Pins {
    p.activations(BF16_FORM).outputs(BF16_FORM)
}
/// Relative-error check. NaN and inf must match.
pub fn assert_close(got: &[f32], want: &[f32], tol: f32, tag: &str) {
    assert_eq!(got.len(), want.len(), "{tag}");
    for (i, (&a, &b)) in got.iter().zip(want).enumerate() {
        if b.is_nan() {
            assert!(a.is_nan(), "{tag}[{i}]: {a}");
        } else if b.is_infinite() {
            assert_eq!(a, b, "{tag}[{i}]");
        } else {
            let err = (a - b).abs() / b.abs().max(1.0);
            assert!(a.is_finite() && err <= tol, "{tag}[{i}]: {a} vs {b}");
        }
    }
}
/// A mock GB10 on the host platform.
pub fn gb10_host() -> Platform {
    Platform {
        backend: "cuda".into(),
        arch: "sm_121".into(),
        name: "NVIDIA GB10".into(),
        units: 48,
        bandwidth: 273e9,
        integrated: true,
        ..Platform::host(Limits {
            lanes: 32,
            group_bytes: 48 * 1024,
            ..Limits::assumed()
        })
    }
}
/// A plain shared MLP `part` of 64 rows.
pub fn smlp(part: MlpPart, k: u64, n: u64, residual: bool) -> Graph {
    shared_mlp(&SharedMlp {
        part,
        k,
        n,
        swap_mul: false,
        residual,
        swap_add: false,
        expose: false,
        max_rows: 64,
    })
}
/// A sigmoid F32 norm gate.
pub fn sig_gate(heads: u64, width: u64, eps: f32, max_rows: u64) -> Graph {
    norm_gate(&NormGate {
        heads,
        width,
        act: Act::Sigmoid,
        eps,
        bf16: false,
        expose_norm: false,
        max_rows,
    })
}
/// Shifts input 0 by `shift` bytes into a new buffer.
pub fn shift_input(plan: &mut Plan, shift: usize) {
    let buf = plan.buffers.len() as u32;
    plan.buffers.push(plan.inputs[0].bytes() + shift);
    if !plan.zones.is_empty() {
        plan.zones.push(0);
    }
    for loc in [&mut plan.inputs[0], &mut plan.steps[0].reads[0]] {
        (loc.buffer, loc.offset) = (buf, shift);
    }
}
/// Fixed source of `step` for `backend`, or empty if made.
pub fn step_text_for(step: &Step, backend: Backend) -> &'static str {
    match step.kernel.source() {
        Source::Fixed { text, .. } => text[backend],
        Source::Made(_) => "",
    }
}
