//! Nemotron-3.5-Parse vision tower and NoPE mBART decoder.

use tessera_models::nemotron_parse::{Config, program, stepper, vision_program};
use tessera_parity::{DRIFT, Spec, Stepper, suite};
use tessera_trace::Composite::{Attention, Layer, Mlp, Model};
use tessera_trace::{Graph, Linear};

mod vision {
    use super::*;

    fn release() -> Graph {
        vision_program::<Linear>(&Config::nemotron_parse_vision(256))
    }

    const SPEC: Spec = Spec {
        name: "nemotron_parse_vision",
        release,
        parameters: 420_104_304,
        regions: &[(Attention, 27), (Mlp, 27)],
        stepper: None,
        small: None,
        files: &[],
        golden: None,
    };

    suite!("nemotron_parse_vision", SPEC);
}

mod text {
    use super::*;

    fn release() -> Graph {
        program(&Config::nemotron_parse(1, 2048))
    }

    const STEPPER: Stepper = Stepper {
        small: || stepper(&Config::small()),
        release: || stepper(&Config::nemotron_parse(1, 2048)),
        drift: DRIFT,
    };

    const SPEC: Spec = Spec {
        name: "nemotron_parse",
        release,
        parameters: 189_722_624,
        regions: &[(Model, 1), (Layer, 10), (Attention, 10), (Mlp, 10)],
        stepper: Some(STEPPER),
        small: Some(|| program(&Config::small())),
        files: &[],
        golden: None,
    };

    suite!("nemotron_parse", SPEC);
}
