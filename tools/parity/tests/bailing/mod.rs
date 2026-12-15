//! Ling (`bailing_hybrid`) parity suite.

mod gates_test;

use tessera_models::bailing::{Config, Moe, program, stepper};
use tessera_parity::{Spec, Stepper, suite};
use tessera_trace::Composite::{Attention, Layer, Mlp, Model, Moe as MoeRegion, Named};
use tessera_trace::Graph;

fn small() -> Graph {
    program::<Moe>(&Config::small())
}

pub fn release() -> Graph {
    program::<Moe>(&Config::ling32_flash(4, 262_144))
}

const STEPPER: Stepper = Stepper {
    small: || stepper::<Moe>(&Config::small()),
    release: || stepper::<Moe>(&Config::ling32_flash(1, 1024)),
    drift: tessera_parity::MLA_DRIFT,
};

const SPEC: Spec = Spec {
    name: "bailing",
    release,
    parameters: 563_946_483_520,
    regions: &[
        (Attention, 72),
        (Mlp, 4),
        (MoeRegion, 68),
        (Layer, 72),
        (Model, 1),
        (Named, 126),
    ],
    stepper: Some(STEPPER),
    small: Some(small),
    files: &[],
    golden: None,
};

suite!(SPEC);
