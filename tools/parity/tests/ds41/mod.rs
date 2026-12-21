//! DeepSeek-V4.1-Flash parity suite.

mod dspark_test;
mod guard_test;
mod vision_test;
mod yoco_test;

use tessera_models::ds41::{Config, Moe, program, stepper};
use tessera_parity::{Spec, Stepper, suite};
use tessera_trace::Composite::{Attention, Model, Moe as MoeRegion};
use tessera_trace::Graph;

fn small() -> Graph {
    program::<Moe>(&Config::ds41_small())
}

pub fn release() -> Graph {
    program::<Moe>(&Config::ds41_flash(1, 256))
}

const STEPPER: Stepper = Stepper {
    small: || stepper::<Moe>(&Config::ds41_small()),
    release: || stepper::<Moe>(&Config::ds41_flash(1, 256)),
    drift: tessera_parity::MLA_DRIFT,
};

const SPEC: Spec = Spec {
    name: "ds41",
    release,
    parameters: 551_880_868_976,
    regions: &[(Attention, 40), (MoeRegion, 40), (Model, 1)],
    stepper: Some(STEPPER),
    small: Some(small),
    files: &[],
    golden: None,
};

suite!("ds41", SPEC);
