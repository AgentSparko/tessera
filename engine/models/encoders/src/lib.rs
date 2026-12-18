//! Embedding, document and tagging models.

mod audio_codec;
pub mod clef_head;
pub mod glm53_vision;
pub mod inkling2_vision;
pub mod mobileclip2;
#[cfg(test)]
mod mobileclip2_test;
pub mod modded_dac;
pub mod nemotron_asr_stream;
pub mod nemotron_diar;
pub mod nemotron_parse;
pub mod nemotron_transcribe;
pub mod qwen3_tts_codec;
pub mod qwen3_vl;
pub mod silero_vad;
pub mod tagger;
pub mod yolo26;
mod yolo26_heads;
