//! Qwen3-ASR audio encoder and multimodal Qwen3 text decoder.

use tessera_models::qwen3_asr::{Config, audio_program, text_program};
use tessera_parity::{Spec, suite};
use tessera_trace::Composite::{Attention, Layer, Mlp, Model};
use tessera_trace::{Graph, Linear};

mod audio {
    use super::*;

    fn release() -> Graph {
        audio_program::<Linear>(&Config::qwen3_asr_1_7b(1, 512).audio)
    }

    const SPEC: Spec = Spec {
        name: "qwen3_asr_audio",
        release,
        parameters: 317_477_504,
        regions: &[(Attention, 24), (Mlp, 24)],
        stepper: None,
        small: None,
        files: &[],
        golden: None,
    };

    suite!("qwen3_asr_audio", SPEC);
}

mod text {
    use super::*;

    fn release() -> Graph {
        text_program(&Config::qwen3_asr_1_7b(1, 512).text)
    }

    const SPEC: Spec = Spec {
        name: "qwen3_asr_text",
        release,
        parameters: 1_720_574_976,
        regions: &[(Model, 1), (Layer, 28), (Attention, 28), (Mlp, 28)],
        stepper: None,
        small: None,
        files: &[],
        golden: None,
    };

    suite!("qwen3_asr_text", SPEC);
}
