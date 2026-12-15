//! Shared Metal test runs, platforms, rows and plan lookups.
#![allow(dead_code)]

use tessera_interp::Tensor;
use tessera_lower::{Backend, Device, Limits, Plan, Platform, Settings};
use tessera_rule_cases::testing::opened;
use tessera_run::Run;
use tessera_run_device::testing::runs;
use tessera_testkit::Noise;

/// The first Metal GPU run, if any.
pub fn metal() -> Option<Settings> {
    runs().into_iter().find(|s| s.gpu() == Some(Backend::Metal))
}

/// The first Metal GPU run with MSL bfloat, if any.
pub fn metal_bf16() -> Option<Settings> {
    let bf16 = |s: &Settings| Device::guess(s).platform.limits.msl_bfloat;
    metal().filter(bf16)
}

/// A Metal platform with the assumed limits.
pub fn apple(arch: &str, name: &str, units: usize, bandwidth: f64) -> Platform {
    Platform {
        backend: "metal".into(),
        arch: arch.into(),
        name: name.into(),
        units,
        bandwidth,
        ..Platform::assumed(Limits::assumed())
    }
}

/// An M4 Pro with MSL bfloat.
pub fn m4_pro() -> Platform {
    let mut plat = apple("apple9", "Apple M4 Pro", 20, 273e9);
    plat.limits.msl_bfloat = true;
    plat
}

/// The kernel names of `plan`.
pub fn kernels(plan: &Plan) -> Vec<&'static str> {
    plan.steps.iter().map(|s| s.kernel.name()).collect()
}

/// Whether `plan` launches the kernel `name`.
pub fn has(plan: &Plan, name: &str) -> bool {
    plan.steps.iter().any(|s| s.kernel.name() == name)
}

/// Slots and positions for runs of (slot, first position, count).
pub fn rows(segs: &[(u32, u32, u32)]) -> (Vec<u32>, Vec<u32>) {
    let (mut slots, mut positions) = (Vec::new(), Vec::new());
    for &(slot, start, count) in segs {
        slots.extend(std::iter::repeat_n(slot, count as usize));
        positions.extend(start..start + count);
    }
    (slots, positions)
}

/// Sink logits, the last one `-inf`: no sink there.
pub fn sink_logits(shape: Vec<usize>, draws: &mut Noise) -> Tensor {
    let mut data: Vec<f32> = (0..shape.iter().product()).map(|_| draws.draw()).collect();
    *data.last_mut().unwrap() = f32::NEG_INFINITY;
    Tensor::f32(shape, data)
}

/// Runs `plan`. New runners load `weight` and reversed tables.
pub fn advance(
    runner: &mut Option<Box<dyn Run>>,
    plan: Plan,
    settings: &Settings,
    weight: Option<&Tensor>,
    inputs: &[Tensor],
) -> Vec<Tensor> {
    let r = match runner.as_mut() {
        Some(r) => {
            r.replan(&plan).unwrap();
            r
        }
        None => {
            let weights: &[Tensor] = match weight {
                Some(w) => std::slice::from_ref(w),
                None => &[],
            };
            runner.insert(opened(plan, settings, weights))
        }
    };
    let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
    r.run(&views).unwrap()
}
