//! Nemotron-3.5-ASR-Streaming subsampling, FastConformer, LSTM, and joint parity specs.

mod runner_test;

use tessera_models::nemotron_asr_stream::{
    Config, EncoderConfig, decoder_program, encoder_program, joint_program, subsampling_program,
};
use tessera_parity::{Spec, suite};
use tessera_trace::{Graph, Linear};

fn base() -> Graph {
    subsampling_program(&EncoderConfig::release(600))
}

const BASE: Spec = Spec {
    name: "nemotron_asr_stream_sub",
    release: base,
    parameters: 4_596_736,
    regions: &[],
    stepper: None,
    small: None,
    files: &[],
    golden: None,
};

suite!("nemotron_asr_stream_sub", BASE);

mod enc {
    use super::*;
    const SPEC: Spec = Spec {
        name: "nemotron_asr_stream_enc",
        release: || encoder_program::<Linear>(&Config::release(600)),
        parameters: 609_660_544,
        ..BASE
    };
    suite!("nemotron_asr_stream_enc", SPEC);
}

mod dec {
    use super::*;
    const SPEC: Spec = Spec {
        name: "nemotron_asr_stream_dec",
        release: || decoder_program(&Config::release(1)),
        parameters: 6_968_960,
        ..BASE
    };
    suite!("nemotron_asr_stream_dec", SPEC);
}

mod joint {
    use super::*;
    const SPEC: Spec = Spec {
        name: "nemotron_asr_stream_joint",
        release: || joint_program(&Config::release(1)),
        parameters: 8_389_408,
        ..BASE
    };
    suite!("nemotron_asr_stream_joint", SPEC);
}
