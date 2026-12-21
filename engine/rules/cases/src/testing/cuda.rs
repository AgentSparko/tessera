//! CUDA test platforms, runners and plan step helpers.

use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::{Asked, Platform};
use tessera_graph::DimName::Rows;
use tessera_graph::{DType, Dim, Graph, NodeId, Op, PathSeg, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, Load, Pins};
use tessera_lower::{Compute, Device, Limits, Plan, Settings, Source, Step, Weight, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::Noise;
use tessera_testkit::graphs::{linear, push_node, with_bf16_x};

pub fn cuda_host(
    arch: &str,
    name: &str,
    dyn_smem: usize,
    bf16: bool,
    mx8: Option<bool>,
) -> Platform {
    let lim = Limits {
        lanes: 32,
        group_bytes: 48 * 1024,
        dynamic_group_bytes: dyn_smem,
        ..Limits::assumed()
    };
    let mut p = Platform::host(lim);
    (p.backend, p.arch, p.name) = ("cuda".into(), arch.into(), name.into());
    (p.units, p.bandwidth, p.integrated, p.memory) =
        (48, 273e9, arch.starts_with("sm_121"), 128 << 30);
    if let Some(row) = p.row.as_mut() {
        if bf16 {
            row.bf16_tile = Some([16, 8, 16]);
            row.fp16_tile = Some([16, 8, 16]);
        }
        if let Some(has_mx8) = mx8 {
            row.mxfp8_tile = has_mx8.then_some([16, 8, 32]);
        }
    }
    p
}

pub fn cuda_sized(arch: &str, name: &str, units: usize, bw: f64, mx8: Option<bool>) -> Platform {
    let mut p = cuda_host(arch, name, 99 * 1024, false, mx8);
    (p.units, p.bandwidth) = (units, bw);
    p
}

/// Builds a CUDA test platform with optional dynamic smem.
pub fn cuda_plat(arch: &str, units: usize, bw: f64, dyn_bytes: usize) -> Platform {
    let mut p = Platform {
        backend: "cuda".into(),
        arch: arch.into(),
        units,
        bandwidth: bw,
        ..Platform::host(Limits {
            group_bytes: 48 * 1024,
            dynamic_group_bytes: dyn_bytes,
            ..Limits::assumed()
        })
    };
    if arch.starts_with("sm_12") {
        p.row.as_mut().unwrap().mxfp8_tile = Some([16, 8, 32]);
    }
    p
}

pub fn cuda_asked(arch: &str, name: &str, group_bytes: usize, bw: f64, intg: bool) -> Platform {
    let limits = Limits {
        lanes: 32,
        group_bytes,
        ..Limits::assumed()
    };
    Platform::new(Asked {
        backend: "cuda",
        arch: arch.into(),
        name: name.into(),
        driver: String::new(),
        limits,
        units: 48,
        bandwidth: bw,
        integrated: intg,
        memory: 128 << 30,
    })
}

pub fn rule_steps<'a>(plan: &'a Plan, rule: &str) -> Vec<&'a Step> {
    plan.steps.iter().filter(|s| s.rule == rule).collect()
}

pub fn step_entry(step: &Step) -> &'static str {
    match step.kernel.source() {
        Source::Fixed { entry, .. } => entry,
        _ => panic!("expected fixed source for {}", step.kernel.name()),
    }
}

pub fn step_text(step: &Step) -> &'static str {
    match step.kernel.source() {
        Source::Fixed { text, .. } => text[Backend::Cuda],
        _ => panic!("expected fixed source for {}", step.kernel.name()),
    }
}

pub fn cuda_settings() -> Option<Settings> {
    tessera_gpukit::testing::require_gpu();
    (picked() == Some(Backend::Cuda))
        .then(|| runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)))
        .flatten()
}

pub fn cuda_runner() -> Option<(Settings, Platform)> {
    let set = cuda_settings()?;
    let g = linear(&[Dim::bounded(Rows, 256)], 64, 64);
    let plan = lower(&g, 0, &[(Rows, 1)], &Device::guess(&set)).unwrap();
    let platform = open(plan, &set).unwrap().platform();
    Some((set, platform))
}

pub fn cuda_dev(arch: &str, compute: Compute) -> Device {
    let mut lim = Limits::assumed();
    lim.group_bytes = 96 * 1024;
    Device::default()
        .on(Platform::new(Asked {
            backend: "cuda",
            arch: arch.into(),
            name: arch.into(),
            driver: String::new(),
            limits: lim,
            units: 48,
            bandwidth: 273e9,
            integrated: true,
            memory: 128 << 30,
        }))
        .with_compute(compute)
}

/// A GB10 device with `kept` caches and BF16 activations.
pub fn gb10_dev(kept: &'static dyn Load) -> Device {
    let p = Platform::new(Asked {
        backend: "cuda",
        arch: "sm_121".into(),
        name: "GB10".into(),
        driver: String::new(),
        limits: Limits {
            group_bytes: 48 * 1024,
            dynamic_group_bytes: 99 * 1024,
            ..Limits::assumed()
        },
        units: 48,
        bandwidth: 273e9,
        integrated: true,
        memory: 128 << 30,
    });
    let mut pins = Pins::default().kept(kept);
    pins.activations = BF16_FORM;
    Device::default().on(p).pinned(pins)
}

/// A GB10 device on `arch`, with `form` weights.
pub fn mx_dev(arch: &str, form: &'static dyn Load, comp: Compute) -> Device {
    let mut d = gb10_dev(BF16_FORM);
    d.platform.arch = arch.into();
    if arch == "sm_121" {
        d.platform.row.as_mut().unwrap().mxfp8_tile = Some([16, 8, 32]);
    }
    d.pinned(Pins::all(form).activations(BF16_FORM).outputs(BF16_FORM))
        .with_compute(comp)
}

/// Quarter-scale draws packed in `form`: reference and upload.
pub fn pack_wt(form: &'static dyn Load, shape: Vec<usize>, rng: &mut Noise) -> (Tensor, Weight) {
    let raw: Vec<f32> = (0..shape.iter().product())
        .map(|_| rng.draw() * 0.25)
        .collect();
    let bytes = form.pack(&raw);
    let t = Tensor::f32(shape, form.unpack_all(&bytes));
    (t, Weight::Packed(form, bytes))
}

/// The CUDA run settings of this machine.
pub fn cuda_runs() -> Vec<Settings> {
    let mut out = runs();
    out.retain(|s| s.gpu() == Some(Backend::Cuda));
    out
}

pub fn find_step<'a>(plan: &'a Plan, name: &str) -> &'a Step {
    plan.steps
        .iter()
        .find(|s| s.kernel.name() == name)
        .unwrap_or_else(|| panic!("missing step {name}"))
}

/// Lowers again without each kernel named `prefix*`.
pub fn without_prefix(g: &Graph, rows: u64, dev: &Device, prefix: &str) -> Plan {
    let mut dev = dev.clone();
    loop {
        let p = lower(g, 0, &[(Rows, rows)], &dev).unwrap();
        let mut hit = Vec::new();
        for s in &p.steps {
            if s.kernel.name().starts_with(prefix) {
                hit.push(s.kernel.name().to_string());
            }
        }
        if hit.is_empty() {
            return p;
        }
        for name in hit {
            dev = dev.without(&name);
        }
    }
}

pub fn opt_bf16_x(g: Graph, bf16: bool) -> Graph {
    if bf16 { with_bf16_x(g) } else { g }
}

pub fn push_f32_weight(g: &mut Graph, path: &[&str], dims: Vec<tessera_graph::DimExpr>) -> NodeId {
    push_weight(g, path, TensorType::new(dims, DType::F32))
}

pub fn push_weight(g: &mut Graph, path: &[&str], ty: TensorType) -> NodeId {
    let idx = g.weights.len() as u32;
    g.weights.push(tessera_graph::Weight {
        path: path.iter().map(|s| PathSeg::Field((*s).into())).collect(),
        ty: ty.clone(),
    });
    push_node(g, Op::Weight(idx), Vec::new(), ty)
}

/// First interpreter output of entry 0.
pub fn ref_out(g: &Graph, weights: &[Tensor], ins: &[Tensor]) -> Vec<f32> {
    run(g, weights, 0, ins)
        .expect("interp")
        .remove(0)
        .view()
        .to_f32()
        .expect("to_f32")
}
