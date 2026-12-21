//! Qwen4-35B-A3B MoE with HC, GDN, QSA, and PLE.

mod composite_test;
mod extra_test;
mod step;
mod step_test;

use tessera_models::qwen4_exp::{Config, Moe as Experts, program, stepper};
use tessera_parity::{DRIFT, Spec, Stepper, suite};
use tessera_trace::Composite::{Attention, Layer, Model, Moe, Named};
use tessera_trace::Graph;

fn small() -> Graph {
    program::<Experts>(&Config::moe_tiny())
}

fn release() -> Graph {
    program::<Experts>(&Config::qwen4_35b_a3b(1, 1024))
}

const STEPPER: Stepper = Stepper {
    small: || stepper::<Experts>(&Config::moe_tiny()),
    release: || stepper::<Experts>(&Config::qwen4_35b_a3b(1, 1024)),
    drift: DRIFT,
};

const SPEC: Spec = Spec {
    name: "qwen4_moe",
    release,
    parameters: 35_037_607_040,
    regions: &[
        (Attention, 40),
        (Layer, 40),
        (Moe, 40),
        (Model, 1),
        (Named, 191),
    ],
    small: Some(small),
    stepper: Some(STEPPER),
    files: &[],
    golden: None,
};

suite!("qwen4_moe", SPEC);
