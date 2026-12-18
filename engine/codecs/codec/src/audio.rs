//! The audio codec trait, its registry and shared transcript code.

use crate::{Error, MakeInputs};
use std::path::Path;
use std::sync::mpsc;
use tessera_mem::Tensor;

/// Input to a speaker diarization model.
#[derive(Clone, Debug, PartialEq)]
pub struct DiarizeRequest {
    pub pcm_16k: Vec<f32>,
    pub duration: f64,
    pub language: Option<String>,
    pub prompt: Option<String>,
    pub min_speakers: Option<usize>,
    pub max_speakers: Option<usize>,
    pub response_format: String,
    pub temperature: f32,
    pub timestamps: bool,
}

/// One timestamped word with optional speaker label.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct WordTimestamp {
    pub word: String,
    pub start: f64,
    pub end: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub speaker: Option<String>,
}

/// One speaker turn with optional text and word times.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SpeakerSegment {
    pub speaker: String,
    pub start: f64,
    pub end: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub words: Option<Vec<WordTimestamp>>,
}

/// Result of diarizing an audio clip.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Diarization {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    pub duration: f64,
    pub speakers: Vec<String>,
    pub segments: Vec<SpeakerSegment>,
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

/// Adds a timed word to its speaker's open segment.
pub fn push_word(
    segments: &mut Vec<SpeakerSegment>,
    label: &str,
    word: String,
    [start, end]: [f64; 2],
    keep_words: bool,
) {
    let wt = WordTimestamp {
        word: word.clone(),
        start,
        end,
        speaker: Some(label.to_string()),
    };
    if let Some(last) = segments.last_mut().filter(|s| s.speaker == label) {
        last.end = last.end.max(end);
        if let Some(t) = &mut last.text {
            t.push(' ');
            t.push_str(&word);
        }
        if let Some(ws) = &mut last.words {
            ws.push(wt);
        }
    } else {
        segments.push(SpeakerSegment {
            speaker: label.to_string(),
            start,
            end,
            text: Some(word),
            words: keep_words.then(|| vec![wt]),
        });
    }
}

/// Advertised names and transcription limits of one codec.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Profile {
    /// Model identifier advertised on `/v1/models`.
    pub model: &'static str,
    /// Diarizer identifier advertised on `/v1/models`, when supported.
    pub diarizer: Option<&'static str>,
    /// Most samples in one chunk. `None` sends the whole clip.
    pub chunk_samples: Option<usize>,
    /// Most new tokens for one chunk. `None` fills the context.
    pub max_tokens: Option<usize>,
    /// Token id that replaces expanded audio placeholder ids.
    pub placeholder: Option<u32>,
}

/// Audio encoder values from the model bundle.
pub struct Source<'a> {
    /// The model's `config.json` text.
    pub json: &'a str,
    pub d_model: usize,
    pub n_window: usize,
    pub n_window_infer: usize,
    pub max_frames: usize,
}

/// The worker thread and encoder stages a codec asks for.
pub struct Plan {
    /// Worker thread name.
    pub thread: &'static str,
    /// Stage names, in loader order.
    pub stages: &'static [&'static str],
    /// True gives native stages `f32` operands.
    pub f32_operands: bool,
    /// A stage and its largest inputs, for sizing.
    pub largest: Option<(usize, MakeInputs)>,
}

/// Named host tensors from the audio loader.
pub type HostTensors = Vec<(String, Vec<f32>)>;

/// Token ids for one text.
pub type Encode = Box<dyn Fn(&str) -> Result<Vec<u32>, Error> + Send + Sync>;

/// Opening calls that the front end gives a codec.
pub trait Host {
    /// The tokenizer at `path` in the model folder, if present.
    fn tokenizer(&self, path: &Path) -> Result<Option<Encode>, Error>;
    /// Loads the stages on a new worker thread.
    fn start(&mut self, plan: Plan) -> Result<HostTensors, Error>;
}

/// The loaded encoder stages, on the worker thread.
pub trait Stages {
    /// Runs one stage and returns all output floats.
    fn run(&mut self, stage: usize, inputs: &[Tensor]) -> Result<Vec<f32>, Error>;
}

/// Work for the worker thread, one job at a time.
pub type Job = Box<dyn FnOnce(&mut dyn Stages) + Send>;

/// The running audio tower that sessions send jobs to.
pub trait Tower {
    fn submit(&self, job: Job) -> Result<(), Error>;
}

/// Runs `work` on the tower's worker and waits for it.
pub fn run_job<T: Send + 'static>(
    tower: &dyn Tower,
    work: impl FnOnce(&mut dyn Stages) -> Result<T, Error> + Send + 'static,
) -> Result<T, Error> {
    let (reply, rx) = mpsc::channel();
    tower.submit(Box::new(move |stages| {
        let _ = reply.send(work(stages));
    }))?;
    rx.recv().map_err(|_| "audio worker dropped reply")?
}

/// Audio embeddings for one placeholder token.
pub struct Frames {
    pub embeds: Vec<f32>,
    pub hidden: usize,
    pub frames: usize,
}

/// Runs the text decoder on a prompt and audio frames.
pub type Decode<'a> = &'a dyn Fn(&str, Frames) -> Result<String, Error>;

/// One loaded audio encoder.
pub trait Session: Send + Sync {
    /// Encodes 16 kHz mono PCM.
    fn encode(&self, tower: &dyn Tower, pcm_16k: &[f32]) -> Result<Frames, Error>;
    /// Runs speaker diarization with attributed transcription.
    fn diarize(
        &self,
        _tower: &dyn Tower,
        _req: &DiarizeRequest,
        _decode: Decode<'_>,
    ) -> Result<Diarization, Error> {
        Err("the model does not diarize audio".into())
    }
}

/// One speech-to-text model's encoder, prompt and transcript rules.
pub trait AudioCodec: Sync {
    /// The `DecoderAudio` kind that selects this codec.
    fn kind(&self) -> &'static str;
    fn profile(&self) -> Profile;
    /// The prompt name of language `raw`, if supported.
    fn language(&self, raw: &str) -> Option<&'static str>;
    /// The transcription prompt text.
    fn prompt(&self, prompt: Option<&str>, language: Option<&str>) -> String;
    /// Detected language and text from raw decoder output.
    fn parse(&self, raw: &str, forced: Option<&str>) -> (Option<String>, String);
    /// Starts the encoder through `host`.
    fn open(&self, source: &Source<'_>, host: &mut dyn Host) -> Result<Box<dyn Session>, Error>;
}

/// Names codec and session methods for dead code checks.
pub const fn callers<C: AudioCodec, S: Session>(_: &C) {
    let _ = (C::profile, C::language, C::prompt, C::parse, C::open);
    let _ = (S::encode, S::diarize);
}

tessera_registry::registry! {
    /// Every registered audio codec.
    pub static AUDIO_CODECS: ByName<&'static dyn AudioCodec>;
}

/// Registers an audio codec and names its session type.
#[macro_export]
macro_rules! audio_codec {
    ($($key:expr),+ => $codec:expr, $session:ty) => {
        $crate::register! {
            [$crate::audio::AUDIO_CODECS]: ByName<&'static dyn $crate::audio::AudioCodec>,
            $($key),+ => &$codec
        }
        const _: () = $crate::audio::callers::<_, $session>(&$codec);
    };
}

/// The registered codec for `kind`, if any.
pub fn find(kind: &str) -> Option<&'static dyn AudioCodec> {
    tessera_registry::find(&AUDIO_CODECS, kind).copied()
}

const LANGUAGES: &[(&str, &str)] = &[
    ("zh", "Chinese"),
    ("en", "English"),
    ("yue", "Cantonese"),
    ("ar", "Arabic"),
    ("de", "German"),
    ("fr", "French"),
    ("es", "Spanish"),
    ("pt", "Portuguese"),
    ("id", "Indonesian"),
    ("it", "Italian"),
    ("ko", "Korean"),
    ("ru", "Russian"),
    ("th", "Thai"),
    ("vi", "Vietnamese"),
    ("ja", "Japanese"),
    ("tr", "Turkish"),
    ("hi", "Hindi"),
    ("ms", "Malay"),
    ("nl", "Dutch"),
    ("sv", "Swedish"),
    ("da", "Danish"),
    ("fi", "Finnish"),
    ("pl", "Polish"),
    ("cs", "Czech"),
    ("tl", "Filipino"),
    ("fil", "Filipino"),
    ("fa", "Persian"),
    ("el", "Greek"),
    ("ro", "Romanian"),
    ("hu", "Hungarian"),
    ("mk", "Macedonian"),
];

/// The English name of a language code or name.
pub fn language_name(raw: &str) -> Option<&'static str> {
    let key = raw.trim().to_ascii_lowercase();
    for &(code, name) in LANGUAGES {
        if key == code || key == name.to_ascii_lowercase() {
            return Some(name);
        }
    }
    None
}

/// Splits `language <name><mark><text>` output into language and text.
pub fn split_language(raw: &str, forced: Option<&str>, mark: &str) -> (Option<String>, String) {
    if let Some(lang) = forced {
        let text = raw
            .split_once(mark)
            .map_or(raw, |(_, rest)| rest)
            .trim()
            .to_string();
        return (Some(lang.to_string()), text);
    }
    if let Some((meta, rest)) = raw.split_once(mark) {
        let lang = meta
            .trim()
            .strip_prefix("language ")
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("none"));
        return (lang, rest.trim().to_string());
    }
    (None, raw.trim().to_string())
}
