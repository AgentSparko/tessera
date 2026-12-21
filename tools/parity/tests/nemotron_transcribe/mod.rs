//! Nemotron-3.5-Transcribe ASR, Sortformer diarizer, projector, and CTC encoders.

use tessera_models::nemotron_transcribe::{
    AsrConfig, CtcConfig, DiarConfig, ProjConfig, asr_program, ctc_program, diar_program,
    proj_program,
};
use tessera_parity::{Spec, suite};
use tessera_trace::Composite::{Attention, Mlp};
use tessera_trace::{Graph, Linear};

fn base() -> Graph {
    proj_program::<Linear>(&ProjConfig::release(600))
}

const BASE: Spec = Spec {
    name: "nemotron_transcribe_proj",
    release: base,
    parameters: 3_445_904,
    regions: &[],
    stepper: None,
    small: None,
    files: &[],
    golden: None,
};

suite!("nemotron_transcribe_proj", BASE);

mod asr {
    use super::*;
    const SPEC: Spec = Spec {
        name: "nemotron_transcribe_asr",
        release: || asr_program::<Linear>(&AsrConfig::release(600)),
        parameters: 630_887_424,
        regions: &[(Attention, 32), (Mlp, 32)],
        ..BASE
    };
    suite!("nemotron_transcribe_asr", SPEC);
}

mod diar {
    use super::*;
    const SPEC: Spec = Spec {
        name: "nemotron_transcribe_diar",
        release: || diar_program::<Linear>(&DiarConfig::release(600)),
        parameters: 98_701_704,
        regions: &[(Attention, 31), (Mlp, 31)],
        ..BASE
    };
    suite!("nemotron_transcribe_diar", SPEC);
}

mod ctc {
    use super::*;
    const SPEC: Spec = Spec {
        name: "nemotron_transcribe_ctc",
        release: || ctc_program::<Linear>(&CtcConfig::release(600)),
        parameters: 50_252_983,
        regions: &[(Attention, 2), (Mlp, 2)],
        ..BASE
    };
    suite!("nemotron_transcribe_ctc", SPEC);
}
