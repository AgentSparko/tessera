//! Standalone Nemotron-3-Diarization parity spec.

use tessera_models::nemotron_diar::{StandaloneConfig, program};
use tessera_parity::{Spec, suite};
use tessera_trace::Composite::{Attention, Mlp};
use tessera_trace::{Graph, Linear};

fn release() -> Graph {
    program::<Linear>(&StandaloneConfig::release(684))
}

const SPEC: Spec = Spec {
    name: "nemotron3_diarization",
    release,
    parameters: 98_701_704,
    regions: &[(Attention, 31), (Mlp, 31)],
    stepper: None,
    small: None,
    files: &[],
    golden: None,
};

suite!("nemotron3_diarization", SPEC);
