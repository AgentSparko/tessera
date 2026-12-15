//! A MiniMax-H3 video decoder from a diffusers directory.

minimax_decoder!(
    "minimax_h3_vae",
    "AutoencoderKLMiniMaxH3",
    include_str!("../../names/minimax_h3_vae.json"),
    "vae",
    vae,
    [1, 2048]
);
