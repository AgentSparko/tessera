//! Amazon Ergo 1.1T (55B active).

use tessera_models::ergo::{Config, program, stepper};
use tessera_parity::{DRIFT, Spec, Stepper, suite};
use tessera_trace::Composite::{Attention, Layer, Mlp, Model, Moe, Named};
use tessera_trace::Graph;

fn small() -> Graph {
    program(&Config::ergo_small())
}

pub fn release() -> Graph {
    program(&Config::ergo(1, 1024))
}

const STEPPER: Stepper = Stepper {
    small: || stepper(&Config::ergo_small()),
    release: || stepper(&Config::ergo(1, 1024)),
    drift: DRIFT,
};

const SPEC: Spec = Spec {
    name: "ergo",
    release,
    parameters: 1_105_550_933_760,
    regions: &[
        (Attention, 64),
        (Mlp, 1),
        (Moe, 63),
        (Named, 63),
        (Layer, 64),
        (Model, 1),
    ],
    stepper: Some(STEPPER),
    small: Some(small),
    files: &[],
    golden: None,
};

suite!("ergo", SPEC);

mod composite_test;
mod dspark_test;
