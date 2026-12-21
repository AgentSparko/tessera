//! Nemotron-3.5-Transcribe 30B-A4B (Nemotron-H 52-layer hybrid backbone).

use tessera_models::nemotron_h::{Config, program, stepper};
use tessera_parity::{DRIFT, Spec, Stepper, suite};
use tessera_trace::Composite::{Attention, Layer, Model, Moe};
use tessera_trace::Graph;

fn small() -> Graph {
    program(&Config::small())
}

pub fn release() -> Graph {
    program(&Config::nemotron3_5_transcribe(1, 1024))
}

const STEPPER: Stepper = Stepper {
    small: || stepper(&Config::small()),
    release: || stepper(&Config::nemotron3_5_transcribe(1, 1024)),
    drift: DRIFT,
};

const SPEC: Spec = Spec {
    name: "nemotron_h",
    release,
    parameters: 31_577_940_288,
    regions: &[(Attention, 6), (Moe, 23), (Layer, 52), (Model, 1)],
    stepper: Some(STEPPER),
    small: Some(small),
    files: &[],
    golden: None,
};

suite!("nemotron_h", SPEC);
