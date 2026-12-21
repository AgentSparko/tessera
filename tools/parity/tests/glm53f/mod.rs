//! GLM-5.3-Flash parity suite.

mod composite_test;

use tessera_models::glm53f::{Config, Plain, program, stepper};
use tessera_parity::{Spec, Stepper, suite};
use tessera_trace::Composite::{Attention, Layer, Mlp, Model, Moe, Named};
use tessera_trace::Graph;

fn small() -> Graph {
    program::<Plain>(&Config::glm53f_small())
}

pub fn release() -> Graph {
    program::<Plain>(&Config::glm53f(4, 262_144))
}

const STEPPER: Stepper = Stepper {
    small: || stepper::<Plain>(&Config::glm53f_small()),
    release: || stepper::<Plain>(&Config::glm53f(1, 1024)),
    drift: tessera_parity::MLA_DRIFT,
};

const SPEC: Spec = Spec {
    name: "glm53f",
    release,
    parameters: 313_326_811_966,
    regions: &[
        (Attention, 45),
        (Mlp, 3),
        (Moe, 42),
        (Layer, 45),
        (Model, 1),
        (Named, 102),
    ],
    stepper: Some(STEPPER),
    small: Some(small),
    files: &[],
    golden: None,
};

suite!("glm53f", SPEC);
