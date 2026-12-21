//! Mistral 5 (NemoChonk) parity suite.

mod cuda_plan_test;

use tessera_models::mistral5::{Config, Moe, program, stepper};
use tessera_parity::{MLA_DRIFT, Spec, Stepper, suite};
use tessera_trace::Composite::{Attention, Layer, Mlp, Model, Moe as MoeRegion};
use tessera_trace::Graph;

fn small() -> Graph {
    program::<Moe>(&Config::mistral5_small())
}

pub fn release() -> Graph {
    program::<Moe>(&Config::nano(1, 1024))
}

const STEPPER: Stepper = Stepper {
    small: || stepper::<Moe>(&Config::mistral5_small()),
    release: || stepper::<Moe>(&Config::nano(1, 1024)),
    drift: MLA_DRIFT,
};

const SPEC: Spec = Spec {
    name: "mistral5",
    release,
    parameters: 95_192_439_007,
    regions: &[
        (Attention, 40),
        (Mlp, 4),
        (MoeRegion, 28),
        (Layer, 40),
        (Model, 1),
    ],
    stepper: Some(STEPPER),
    small: Some(small),
    files: &[],
    golden: None,
};

suite!("mistral5", SPEC);
