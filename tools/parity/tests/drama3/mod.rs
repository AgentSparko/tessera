//! Fish Audio Drama-3 (`fish_omni`) 40-layer hybrid GDN/GQA MoE backbone.

mod runner_test;

use tessera_models::drama3::{Config, program, stepper};
use tessera_models::shared::PlainExperts;
use tessera_parity::{DRIFT, Spec, Stepper, suite};
use tessera_trace::Composite::{Attention, Layer, Model, Moe, Named};
use tessera_trace::Graph;

fn small() -> Graph {
    program::<PlainExperts>(&Config::small())
}

pub fn release() -> Graph {
    program::<PlainExperts>(&Config::drama3(1, 1024))
}

const STEPPER: Stepper = Stepper {
    small: || stepper::<PlainExperts>(&Config::small()),
    release: || stepper::<PlainExperts>(&Config::drama3(1, 1024)),
    drift: DRIFT,
};

const SPEC: Spec = Spec {
    name: "drama3",
    release,
    parameters: 34_676_863_616,
    regions: &[
        (Attention, 10),
        (Moe, 40),
        (Layer, 40),
        (Model, 1),
        (Named, 30),
    ],
    stepper: Some(STEPPER),
    small: Some(small),
    files: &[],
    golden: None,
};

suite!("drama3", SPEC);
