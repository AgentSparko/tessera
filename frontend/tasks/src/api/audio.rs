//! Audio model calls: diarization, speech, streaming ASR.

use super::{Finish, Tokens};
use crate::Error;
use std::sync::Arc;
pub use tessera_engine::codec::audio::{
    Diarization, DiarizeRequest, SpeakerSegment, WordTimestamp,
};

/// Segments audio by speaker, with optional transcription.
pub trait Diarize: Send + Sync {
    fn diarize(&self, req: &DiarizeRequest) -> Result<Diarization, Error>;

    /// Diarizer identifier advertised on `/v1/models`, when attached.
    fn diarizer_model(&self) -> Option<&'static str> {
        None
    }
}

/// Static audio geometry for a speech synthesis model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpeechInfo {
    pub sample_rate: u32,
    pub codebooks: usize,
    pub frame_samples: usize,
    pub eos_token: u32,
    pub semantic_start: u32,
    pub max_prompt_rows: usize,
    pub model: &'static str,
}

/// Sampling and output controls for one speech chunk.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpeechParams {
    pub max_frames: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub repetition_penalty: f32,
    pub seed: Option<u64>,
    pub emit_pcm: bool,
    pub emit_codes: bool,
}

/// One streamed chunk of PCM bytes and optional codes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpeechChunk {
    pub frames: usize,
    pub pcm: Vec<u8>,
    pub codes: Vec<i32>,
}

/// One step emitted during speech synthesis.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SpeechStep {
    Chunk(SpeechChunk),
    Done { finish: Finish, frames: usize },
    Error { status: u16, message: String },
}

/// Takes each speech step. Returns false to cancel.
pub type SpeechSink = Box<dyn FnMut(SpeechStep) -> bool + Send>;

/// Text-level synthesis request for models building embeddings internally.
#[derive(Clone, Debug, PartialEq)]
pub struct TextSpeechReq {
    pub text: String,
    pub language: Option<String>,
    pub speaker_embed: Option<Vec<f32>>,
    pub ref_text: Option<String>,
    pub ref_codes: Option<Vec<u32>>,
    pub non_streaming_mode: bool,
    pub params: SpeechParams,
}

/// Voices text clauses in order in one slot.
pub trait SpeechClauses: Send {
    /// Queues `text` after earlier clauses.
    fn say(&mut self, text: &str, sink: SpeechSink) -> Result<(), Error>;

    /// Drops queued clauses and frees the slot.
    fn cancel(&mut self);
}

/// Text-to-speech synthesis and reference audio encoding.
pub trait Speech: Send + Sync {
    fn info(&self) -> SpeechInfo;

    /// Tokenizer for prompts built from text.
    fn tokens(&self) -> Option<Arc<dyn Tokens>> {
        None
    }

    /// Runs before each speech step, installed once at startup.
    fn before_step(&self, _wait: Box<dyn Fn() + Send + Sync>) -> Result<(), String> {
        Err("this speech model cannot yield to ASR".into())
    }

    /// Reserves a slot for clauses in a stored voice.
    fn open_clauses(
        &self,
        _voice: Option<&str>,
        _params: SpeechParams,
    ) -> Result<Box<dyn SpeechClauses>, Error> {
        Err("this speech model cannot stream clauses".into())
    }

    fn synthesize(
        &self,
        rows: Vec<i32>,
        num_rows: usize,
        params: SpeechParams,
        sink: SpeechSink,
    ) -> Result<(), Error>;

    fn synthesize_text(&self, _req: TextSpeechReq, _sink: SpeechSink) -> Result<(), Error> {
        Err("this speech model requires prebuilt rows".into())
    }

    fn encode_audio(&self, _pcm_44k: &[f32]) -> Result<Vec<i32>, Error> {
        Err("this speech model cannot encode reference audio".into())
    }

    fn extract_speaker(&self, _pcm: &[f32]) -> Result<Option<Vec<f32>>, Error> {
        Ok(None)
    }
}

/// Static streaming geometry for a real-time ASR model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamAsrInfo {
    pub model: &'static str,
    pub sample_rate: u32,
    pub frame_ms: u32,
    pub default_lookahead: usize,
    pub supported_lookaheads: Vec<usize>,
}

/// Session configuration for streaming or offline ASR.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StreamAsrConfig {
    pub language: Option<String>,
    pub prompt: Option<String>,
    pub lookahead: Option<usize>,
}

/// Incremental text emitted by an active ASR stream.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TranscriptDelta {
    pub text: String,
    pub is_final: bool,
}

/// One stateful per-session streaming transcription handle.
pub trait AsrStream: Send {
    fn push_pcm_16k(&mut self, pcm_16k: &[f32]) -> Result<Vec<TranscriptDelta>, Error>;
    fn flush(&mut self) -> Result<TranscriptDelta, Error>;
    fn reset(&mut self) -> Result<(), Error>;

    /// Per-word timestamps for the current turn, when available.
    fn turn_words(&self, _duration: f64) -> Vec<WordTimestamp> {
        Vec::new()
    }
}

/// One streaming diarization probability chunk.
#[derive(Clone, Debug, PartialEq)]
pub struct DiarFrameChunk {
    pub start_frame: usize,
    pub frames: usize,
    pub num_speakers: usize,
    pub frame_ms: u32,
    pub probs: Vec<f32>,
}

/// Stateful per-session streaming speaker diarizer.
pub trait DiarStream: Send {
    fn push_pcm_16k(&mut self, pcm_16k: &[f32]) -> Result<Vec<DiarFrameChunk>, Error>;
    fn flush(&mut self) -> Result<Vec<DiarFrameChunk>, Error>;
    /// Flushes the current turn while preserving speaker identities.
    fn flush_turn(&mut self) -> Result<Vec<DiarFrameChunk>, Error> {
        self.flush()
    }
    fn reset(&mut self) -> Result<(), Error>;
}

/// Stateful per-session voice activity detector producing speech probability.
pub trait VadDetector: Send {
    fn frame_samples(&self) -> usize;
    fn step(&mut self, pcm_16k: &[f32]) -> Result<f32, Error>;
    fn reset(&mut self);
}

/// Streaming and offline automatic speech recognition capability.
pub trait StreamAsr: Send + Sync {
    fn info(&self) -> StreamAsrInfo;
    fn open_stream(&self, config: &StreamAsrConfig) -> Result<Box<dyn AsrStream>, Error>;

    /// Opens an optional neural voice activity detector for one session.
    fn open_vad(&self) -> Option<Box<dyn VadDetector>> {
        None
    }

    /// Opens an optional streaming speaker diarizer for one session.
    fn open_diarizer(&self) -> Option<Box<dyn DiarStream>> {
        None
    }

    fn transcribe(&self, pcm_16k: &[f32], config: &StreamAsrConfig) -> Result<String, Error> {
        let mut stream = self.open_stream(config)?;
        let mut out = String::new();
        for delta in stream.push_pcm_16k(pcm_16k)? {
            out.push_str(&delta.text);
        }
        out.push_str(&stream.flush()?.text);
        Ok(out)
    }

    /// Transcribes offline audio, also returning per-word timestamps when supported.
    fn transcribe_words(
        &self,
        pcm_16k: &[f32],
        config: &StreamAsrConfig,
    ) -> Result<(String, Vec<WordTimestamp>), Error> {
        Ok((self.transcribe(pcm_16k, config)?, Vec::new()))
    }
}
