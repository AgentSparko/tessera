//! Dense decoders and the models built on them.

pub mod decoder;
pub mod dflash;
pub mod drama3;
mod drama3_tower;
pub mod eg2;
pub mod gemma4;
pub mod muse_glimmer;
pub mod nanogpt;
pub mod qwen35;
pub mod qwen3_asr;
pub mod qwen3_tts;
#[cfg(test)]
mod qwen3_tts_test;
pub mod qwen4_exp;
