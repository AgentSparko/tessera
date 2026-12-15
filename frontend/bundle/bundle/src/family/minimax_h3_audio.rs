//! A MiniMax-H3 audio decoder from a diffusers directory.

/// Five seconds of latent frames, unless `Rows` is set.
const FRAMES: u64 = 200;

minimax_decoder!(
    "minimax_h3_audio",
    "AutoencoderKLMiniMaxH3Audio",
    include_str!("../../names/minimax_h3_audio.json"),
    "audio_vae",
    audio,
    [2, FRAMES]
);
