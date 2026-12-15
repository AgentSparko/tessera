//! Calls an HTTP front end makes on a loaded model.

use crate::Error;
use crate::scopes::{Sequence, Thinking};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use tessera_chat::{Message, MessagePart, RenderOptions, ResponseParser};
pub use tessera_engine::Read;
pub use tessera_engine::codec::audio::AudioCodec;
use tessera_engine::{Penalties, Sampling, VisualPrompt};

/// The served model's name and context size.
#[derive(Clone, Debug)]
pub struct Info {
    pub name: String,
    pub context: usize,
}

/// Text to ids and back, for generation.
pub trait Tokens: Send + Sync {
    fn encode(&self, text: &str) -> Result<Vec<u32>, Error>;
    fn decode(&self, ids: &[u32]) -> String;

    /// Ids of a prompt the chat template rendered.
    fn encode_chat(&self, prompt: &str) -> Result<Vec<u32>, Error> {
        self.encode(prompt)
    }

    /// Ids of `text` as message data, like an answer.
    fn encode_data(&self, text: &str) -> Result<Vec<u32>, Error> {
        self.encode(text)
    }
}

/// Messages to one prompt, in the model's chat layout.
pub trait Chat: Send + Sync {
    fn render(&self, messages: &[Message], think: bool) -> Result<String, Error>;

    fn render_with(
        &self,
        messages: &[Message],
        think: bool,
        _reasoning_effort: Option<&str>,
    ) -> Result<String, Error> {
        self.render(messages, think)
    }

    fn render_options(
        &self,
        messages: &[Message],
        options: &RenderOptions<'_>,
    ) -> Result<String, Error> {
        self.render_with(
            messages,
            options.think.unwrap_or(true),
            options.reasoning_effort,
        )
    }

    fn render_multimodal(
        &self,
        messages: &[Message],
        options: &RenderOptions<'_>,
    ) -> Result<(String, Vec<usize>), Error> {
        let prompt = self.render_options(messages, options)?;
        Ok((prompt, image_slots(messages)))
    }

    fn response(&self) -> Option<&ResponseParser> {
        None
    }

    /// `text` marked as message data for the prompt.
    fn data(&self, text: &str) -> Result<String, Error> {
        Ok(text.into())
    }

    /// Whether rendering marks message data.
    fn marks_data(&self) -> bool {
        false
    }
}

/// One slot per image part, in order.
pub(crate) fn image_slots(messages: &[Message]) -> Vec<usize> {
    let parts = messages.iter().filter_map(|m| m.parts.as_deref()).flatten();
    let count = parts
        .filter(|p| matches!(p, MessagePart::ImageUrl {}))
        .count();
    (0..count).collect()
}

/// Settings for one answer, beyond the prompt.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Params {
    pub max_tokens: usize,
    pub min_tokens: usize,
    /// Strings that end the answer, excluded from its text.
    pub stop: Vec<String>,
    /// The answer's required shape. `None` allows any text.
    pub format: Option<Format>,
    /// Keep special tokens in decoded output for response parsing.
    pub raw: bool,
    /// Sampling parameters. Default is greedy.
    pub sampling: Sampling,
    /// Logit penalties for seen tokens. Default is none.
    pub penalties: Penalties,
    /// Changes inside a think block. Default is none.
    pub thinking: Thinking,
    /// Penalties for copies of earlier runs. Default is none.
    pub sequence: Sequence,
    /// Loop guard. Off with logprobs, forced tools, or formats.
    pub loop_guard: crate::loopguard::Ask,
    /// Whether the prompt leaves a think block open.
    pub starts_thinking: bool,
    /// Whether the prompt leaves a framed content block open.
    pub starts_content: bool,
    /// Top alternative logprobs per generated token. `None` disables logprobs.
    pub logprobs: Option<usize>,
    /// Tool-calling requirement for this answer.
    pub tool_choice: ToolChoice,
    /// Most tokens inside think blocks, if limited.
    pub thinking_budget: Option<u32>,
}

/// Tool-calling policy for one chat answer.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum ToolChoice {
    #[default]
    Auto,
    Required,
    Function(String),
}

/// A required shape for an answer.
#[derive(Clone, Debug, PartialEq)]
pub enum Format {
    /// Any JSON object.
    Object,
    /// JSON that matches this schema.
    Schema(serde_json::Value),
}

/// A request the model cannot answer: why, and the field.
#[derive(Debug)]
pub struct Refused(pub String, pub &'static str);

impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Refused {}

/// Why an answer ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Finish {
    Stop,
    Length,
}

/// One alternative token log-probability entry.
#[derive(Clone, Debug, PartialEq)]
pub struct TopLogprob {
    pub token: String,
    pub bytes: Vec<u8>,
    pub logprob: f32,
}

/// Log-probabilities for one generated token.
#[derive(Clone, Debug, PartialEq)]
pub struct StepLogprob {
    pub token: String,
    pub bytes: Vec<u8>,
    pub logprob: f32,
    pub top_logprobs: Vec<TopLogprob>,
}

impl StepLogprob {
    /// The OpenAI chat `logprobs.content` entry.
    pub fn chat(&self) -> serde_json::Value {
        let top: Vec<serde_json::Value> = (self.top_logprobs.iter())
            .map(|t| serde_json::json!({"token": t.token, "logprob": t.logprob, "bytes": t.bytes}))
            .collect();
        serde_json::json!({
            "token": self.token,
            "logprob": self.logprob,
            "bytes": self.bytes,
            "top_logprobs": top,
        })
    }
}

/// OpenAI text-completion `logprobs` for `entries`.
pub fn text_logprobs(entries: &[StepLogprob]) -> serde_json::Value {
    let tokens: Vec<&str> = entries.iter().map(|e| e.token.as_str()).collect();
    let token_lps: Vec<f32> = entries.iter().map(|e| e.logprob).collect();
    let top: Vec<serde_json::Map<String, serde_json::Value>> = entries
        .iter()
        .map(|e| {
            (e.top_logprobs.iter())
                .map(|t| (t.token.clone(), serde_json::json!(t.logprob)))
                .collect()
        })
        .collect();
    serde_json::json!({"tokens": tokens, "token_logprobs": token_lps, "top_logprobs": top})
}

/// One step of an answer.
#[derive(Clone, Debug, PartialEq)]
pub enum Step {
    /// Log-probability entry for the next token step.
    Logprob(StepLogprob),
    /// Speculative decoding totals for this answer.
    Spec(tessera_engine::SpecStats),
    /// A token, and the text it lets out, maybe none.
    Token { id: u32, text: String },
    /// Buffered text released from an earlier generated token.
    Text { token: usize, text: String },
    /// The last text, the reason, and the token count.
    Done {
        text: String,
        finish: Finish,
        tokens: usize,
        /// Prompt tokens that kept rows covered.
        cached: usize,
    },
}

/// Takes each step. Returns false when it wants no more.
pub type Sink = Box<dyn FnMut(Step) -> bool + Send>;

/// Answers a prompt, a step at a time, into `sink`.
pub trait Generator: Send + Sync {
    fn generate(&self, prompt: Vec<u32>, params: Params, sink: Sink) -> Result<(), Error>;

    /// Encodes images and expands placeholder tokens before generation.
    fn prepare_visual(
        &self,
        _prompt: Vec<u32>,
        _images: &[Vec<u8>],
    ) -> Result<(Vec<u32>, VisualPrompt), Error> {
        Err("this model has no vision tower".into())
    }

    /// Generates with optional pre-encoded visual embeddings.
    fn generate_visual(
        &self,
        prompt: Vec<u32>,
        visual: Option<VisualPrompt>,
        params: Params,
        sink: Sink,
    ) -> Result<(), Error> {
        if visual.is_some() {
            return Err("this model has no vision tower".into());
        }
        self.generate(prompt, params, sink)
    }

    fn supports_guides(&self) -> bool {
        true
    }

    /// Opens a live sequence. `None`: the generator has none.
    fn open_live(&self) -> Result<Option<Box<dyn LiveSequence>>, Error> {
        Ok(None)
    }

    /// Hold text steps while speech catches up.
    fn speech_priority(&self) -> Option<Box<dyn Send>> {
        None
    }

    /// Speech lead for a live conversation, in milliseconds.
    fn speech_lead_ms(&self) -> u64 {
        300
    }

    /// Encodes 16 kHz mono PCM and expands placeholder tokens.
    fn prepare_audio(
        &self,
        _prompt: Vec<u32>,
        _pcm_16k: &[f32],
    ) -> Result<(Vec<u32>, VisualPrompt), Error> {
        Err("this model has no audio encoder".into())
    }

    /// Vision tower identifier advertised on `/v1/models`, when attached.
    fn vision_model(&self) -> Option<&'static str> {
        None
    }

    /// The audio codec, when an audio encoder is attached.
    fn audio_codec(&self) -> Option<&'static dyn AudioCodec> {
        None
    }

    /// Audio encoder identifier advertised on `/v1/models`, when attached.
    fn audio_model(&self) -> Option<&'static str> {
        self.audio_codec().map(|c| c.profile().model)
    }
}

/// Owns a pinned slot until drop.
pub trait LiveSequence: Send {
    /// Makes the rows `tokens`. Returns the rows kept.
    fn set(&mut self, tokens: Vec<u32>) -> Result<usize, Error>;

    /// The chance of each of `ids` as the next token.
    fn peek(&mut self, ids: Vec<u32>) -> Result<Vec<f32>, Error>;

    /// Replaces the saved rows for `rewind`.
    fn mark(&mut self) -> Result<(), Error>;

    /// Returns to the mark, first ending any answer.
    fn rewind(&mut self) -> Result<(), Error>;

    /// Answers from the rows. A sink must not call back.
    fn generate(&mut self, params: Params, sink: Sink) -> Result<(), Error>;

    /// Ends a running answer at once. The rows stay.
    fn cancel(&mut self) -> Result<(), Error>;
}

/// Logits after chosen prompt rows, with no decoding.
pub trait Score: Send + Sync {
    /// Each read's logits over its ids. Blocks.
    fn score(&self, prompt: Vec<u32>, reads: Vec<Read>) -> Result<Vec<Vec<f32>>, Error>;
}

/// The kind of answer a field wants.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FieldKind {
    Noul,
    Choice,
    Score,
}

/// One question of a record.
#[derive(Clone, Debug, PartialEq)]
pub struct Field {
    pub id: String,
    pub kind: FieldKind,
    pub instructions: Option<serde_json::Value>,
    /// Option descriptions: by name, or by level for a score.
    pub criteria: Option<serde_json::Value>,
}

/// A state and the fields to decide about it, together.
#[derive(Clone, Debug, PartialEq)]
pub struct Record {
    pub state: serde_json::Value,
    pub fields: Vec<Field>,
}

/// One field's options and their logits.
#[derive(Clone, Debug, PartialEq)]
pub struct Scored {
    pub names: Vec<String>,
    pub logits: Vec<f32>,
}

/// Every field's scores, and the tokens the prompt took.
#[derive(Clone, Debug, PartialEq)]
pub struct Decided {
    pub fields: Vec<Scored>,
    pub tokens: usize,
}

/// A record's fields decided jointly. Calls can block.
pub trait Decide: Send + Sync {
    fn decide(&self, record: &Record) -> Result<Decided, Error>;
}

/// Vectors for texts, and the tokens they took.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Embedded {
    pub vectors: Vec<Vec<f32>>,
    pub tokens: usize,
}

/// One multimodal piece inside an embedding message.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EmbedPart {
    Text(String),
    Image(Vec<u8>),
}

/// One message inside a multimodal embedding request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EmbedMessage {
    pub role: String,
    pub parts: Vec<EmbedPart>,
}

/// One item to embed: text, ids, or messages.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EmbedInput {
    Text(String),
    Tokens(Vec<u32>),
    Messages {
        messages: Vec<EmbedMessage>,
        add_generation_prompt: bool,
    },
}

/// Options for one embedding request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EmbedOptions {
    pub dimensions: Option<usize>,
    pub normalize: bool,
}

impl Default for EmbedOptions {
    fn default() -> Self {
        Self {
            dimensions: None,
            normalize: true,
        }
    }
}

/// Applies optional MRL truncation and FP32 L2 normalization.
pub fn finish_vec(
    mut v: Vec<f32>,
    dimensions: Option<usize>,
    normalize: bool,
) -> Result<Vec<f32>, Error> {
    if let Some(d) = dimensions {
        if d == 0 || d > v.len() {
            return Err(format!("dimensions {d} out of range 1..={}", v.len()).into());
        }
        v.truncate(d);
    }
    if normalize {
        let mut sum = 0.0f32;
        for &x in &v {
            sum += x * x;
        }
        let norm = sum.sqrt().max(1e-12);
        for x in &mut v {
            *x /= norm;
        }
    }
    Ok(v)
}

/// Texts or multimodal items to vectors. Calls can block.
pub trait Embed: Send + Sync {
    fn embed(&self, texts: &[String]) -> Result<Embedded, Error>;

    fn embed_inputs(
        &self,
        inputs: &[EmbedInput],
        options: EmbedOptions,
    ) -> Result<Embedded, Error> {
        let mut texts = Vec::with_capacity(inputs.len());
        for item in inputs {
            match item {
                EmbedInput::Text(s) => texts.push(s.clone()),
                EmbedInput::Tokens(_) => {
                    return Err("this embedder does not accept token ids".into());
                }
                EmbedInput::Messages { .. } => {
                    return Err("this embedder does not accept multimodal messages".into());
                }
            }
        }
        let mut got = self.embed(&texts)?;
        if options.dimensions.is_some() {
            let mut vectors = Vec::with_capacity(got.vectors.len());
            for v in got.vectors {
                vectors.push(finish_vec(v, options.dimensions, options.normalize)?);
            }
            got.vectors = vectors;
        }
        Ok(got)
    }
}

/// One picture as row-major RGBA bytes.
#[derive(Clone, Debug, PartialEq)]
pub struct Image {
    pub width: usize,
    pub height: usize,
    pub rgba: Vec<u8>,
}

impl Image {
    /// Each pixel as a `k` by `k` block.
    pub fn scaled(&self, k: usize) -> Image {
        let width = self.width * k;
        let mut rgba = Vec::with_capacity(self.rgba.len() * k * k);
        for y in 0..self.height * k {
            for x in 0..width {
                let at = ((y / k) * self.width + x / k) * 4;
                rgba.extend_from_slice(&self.rgba[at..at + 4]);
            }
        }
        Image {
            width,
            height: self.height * k,
            rgba,
        }
    }
}

/// The image sizes a painter makes, in pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sizes {
    /// Width and height are multiples of this.
    pub step: usize,
    /// Largest square side. Rectangles stay within `largest^2` pixels.
    pub largest: usize,
    pub default: usize,
    /// Whether non-square sizes are accepted.
    pub rectangular: bool,
}

impl Sizes {
    /// `side` if a painter with these sizes makes it.
    pub fn square(&self, side: usize) -> Result<usize, String> {
        self.check(side, side).map(|[w, _]| w)
    }

    /// `[width, height]` if a painter with these sizes makes it.
    pub fn check(&self, w: usize, h: usize) -> Result<[usize; 2], String> {
        let (step, big, rect) = (self.step, self.largest, self.rectangular);
        let max = big.saturating_mul(1 + usize::from(rect));
        let aligned = w > 0 && h > 0 && w.is_multiple_of(step) && h.is_multiple_of(step);
        let area = (w as u128) * (h as u128) <= (big as u128).pow(2);
        if aligned && w <= max && h <= max && (rect || w == h) && area {
            return Ok([w, h]);
        }
        Err(if rect {
            format!("`size` must be multiples of {step}, max {max}/side, {big}x{big} px")
        } else {
            format!("`size` must be square, a multiple of {step} up to {big}")
        })
    }
}

/// A seed from the clock, when the request gives none.
pub fn fresh() -> u32 {
    let since = SystemTime::now().duration_since(UNIX_EPOCH);
    since.map_or(0, |d| d.subsec_nanos())
}

/// Prompts to pictures. Calls can block.
pub trait GenerateImage: Send + Sync {
    fn sizes(&self) -> Sizes;
    /// `n` pictures of `[width, height]` pixels, from `seed`.
    fn generate(
        &self,
        prompt: &str,
        n: usize,
        seed: u32,
        size: [usize; 2],
    ) -> Result<Vec<Image>, Error>;
}

/// A clip request.
#[derive(Clone)]
pub struct VideoRequest {
    pub prompt: String,
    pub seed: u32,
    /// Seconds to make, else the model's own length.
    pub seconds: Option<f64>,
    /// Width and height of the picture's shape.
    pub aspect: Option<[f64; 2]>,
    /// Denoising steps, else the model's own.
    pub steps: Option<usize>,
}

/// A clip: frames at `fps`, samples at `rate`.
pub struct Video {
    pub frames: Vec<Image>,
    pub fps: u32,
    pub audio: Vec<Vec<f32>>,
    pub rate: u32,
}

/// Prompts to clips with sound. Calls can block.
pub trait GenerateVideo: Send + Sync {
    fn generate(&self, request: &VideoRequest) -> Result<Video, Error>;
}

mod audio;
pub use audio::{
    AsrStream, DiarFrameChunk, DiarStream, Diarization, Diarize, DiarizeRequest, SpeakerSegment,
    Speech, SpeechChunk, SpeechClauses, SpeechInfo, SpeechParams, SpeechSink, SpeechStep,
    StreamAsr, StreamAsrConfig, StreamAsrInfo, TextSpeechReq, TranscriptDelta, VadDetector,
    WordTimestamp,
};
mod detect;
pub use detect::{
    BoundingBox, Detect, DetectInfo, DetectRequest, DetectResult, DetectTiming, Detection,
};

/// Reads and changes a running model's recipe, as JSON.
pub trait Tune: Send + Sync {
    /// The choices a recipe can make here.
    fn schema(&self) -> serde_json::Value;
    /// The running recipe and the last reload's state.
    fn recipe(&self) -> serde_json::Value;
    /// The lowering of `ask`, without a change to the model.
    fn explain(&self, ask: &[u8]) -> Result<serde_json::Value, String>;
    /// Reloads the model under the recipe in `ask`.
    fn apply(&self, ask: &[u8]) -> Result<serde_json::Value, String>;
    /// Runs the answers `ask` sets through `generator`, profiling each kernel.
    fn measure(
        &self,
        ask: &[u8],
        tokens: &dyn Tokens,
        generator: &dyn Generator,
    ) -> Result<serde_json::Value, String>;
}

/// Source of default sampling parameters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SamplingSource {
    #[default]
    Auto,
    Model,
    Greedy,
}

impl SamplingSource {
    /// Load default sampling values for a checkpoint.
    pub fn read(
        self,
        model: &std::path::Path,
        config: &tessera_bundle::Overrides,
        warn: impl FnOnce(&str),
    ) -> Result<SamplingDefaults, String> {
        const FILE: &str = "generation_config.json";
        if self == Self::Greedy {
            return Ok(SamplingDefaults::default());
        }
        let path = if model.is_file() {
            model.with_file_name(FILE)
        } else {
            model.join(FILE)
        };
        let read = || {
            let Some(file) = config.object(FILE, &path).map_err(|e| e.to_string())? else {
                return match self {
                    Self::Model => Err(format!("missing: write it or set [config.\"{FILE}\"]")),
                    _ => Ok(SamplingDefaults::default()),
                };
            };
            let auto = self == Self::Auto;
            let sample = match (auto, file.get("do_sample")) {
                (true, Some(v)) if !v.is_null() => {
                    Some(v.as_bool().ok_or("do_sample must be a boolean")?)
                }
                _ => None,
            };
            let mut values: SamplingDefaults =
                serde_json::from_value(file).map_err(|e| e.to_string())?;
            values
                .resolve(None, None, None, None, None, None)
                .map_err(|(why, _)| why)?;
            if sample == Some(false) {
                values.temperature = Some(0.0);
                values.think_temperature = None;
            } else if !auto || sample == Some(true) || values != SamplingDefaults::default() {
                values.temperature.get_or_insert(1.0);
            }
            Ok(values)
        };
        match read() {
            Err(e) if self == Self::Auto => {
                warn(&format!(
                    "{}: {e}; using greedy sampling defaults",
                    path.display()
                ));
                Ok(SamplingDefaults::default())
            }
            result => result.map_err(|e| format!("{}: {e}", path.display())),
        }
    }
}

/// The model's own values for unset request knobs.
#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Deserialize)]
pub struct SamplingDefaults {
    pub temperature: Option<f32>,
    pub think_temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<i64>,
    pub min_p: Option<f32>,
}

impl SamplingDefaults {
    /// Resolves request sampling knobs against model defaults.
    pub fn resolve(
        &self,
        temperature: Option<f32>,
        think_temperature: Option<f32>,
        top_p: Option<f32>,
        top_k: Option<i64>,
        min_p: Option<f32>,
        seed: Option<i64>,
    ) -> Result<Sampling, (&'static str, &'static str)> {
        let think_temperature = think_temperature.or_else(|| {
            temperature
                .is_none()
                .then_some(self.think_temperature)
                .flatten()
        });
        let temperature = temperature.or(self.temperature).unwrap_or(0.0);
        if !temperature.is_finite() || temperature < 0.0 {
            return Err(("temperature must be non-negative", "temperature"));
        }
        if let Some(t) = think_temperature
            && (!t.is_finite() || t < 0.0)
        {
            return Err((
                "think_temperature must be non-negative",
                "think_temperature",
            ));
        }
        let top_p = top_p.or(self.top_p).unwrap_or(1.0);
        if !top_p.is_finite() || top_p <= 0.0 || top_p > 1.0 {
            return Err(("top_p must be in (0, 1]", "top_p"));
        }
        let top_k = match top_k.or(self.top_k) {
            None | Some(-1) | Some(0) => 0,
            Some(k) if k > 0 => k as usize,
            Some(_) => return Err(("top_k must be -1 or non-negative", "top_k")),
        };
        let min_p = min_p.or(self.min_p).unwrap_or(0.0);
        if !min_p.is_finite() || !(0.0..=1.0).contains(&min_p) {
            return Err(("min_p must be in [0, 1]", "min_p"));
        }
        Ok(Sampling {
            temperature,
            think_temperature,
            top_p,
            top_k,
            min_p,
            seed: seed.map(|s| s as u64),
        })
    }
}

/// Disk-backed episodic recall hook.
pub trait Recall: Send + Sync {
    fn augment_messages(&self, messages: &mut [tessera_chat::Message]);
    fn augment_prompt<'a>(&self, prompt: &'a str) -> std::borrow::Cow<'a, str>;
}

/// A loaded model: each trait it serves.
pub struct Model {
    pub info: Info,
    pub tokens: Arc<dyn Tokens>,
    pub chat: Option<Arc<dyn Chat>>,
    /// The served `--default-reasoning-effort`.
    pub default_effort: Option<String>,
    /// The served `--default-thinking-budget`.
    pub default_thinking_budget: Option<u32>,
    /// Model defaults for omitted request fields.
    pub default_sampling: SamplingDefaults,
    pub generator: Option<Arc<dyn Generator>>,
    pub embed: Option<Arc<dyn Embed>>,
    pub image: Option<Arc<dyn GenerateImage>>,
    pub video: Option<Arc<dyn GenerateVideo>>,
    pub score: Option<Arc<dyn Score>>,
    pub decide: Option<Arc<dyn Decide>>,
    pub diarize: Option<Arc<dyn Diarize>>,
    pub speech: Option<Arc<dyn Speech>>,
    pub stream_asr: Option<Arc<dyn StreamAsr>>,
    pub detect: Option<Arc<dyn Detect>>,
    /// Unknown request fields refuse the request. Else they warn.
    pub strict: bool,
    /// Counts requests that ask for a profile, when enabled.
    pub asks: Option<tessera_engine::Asks>,
    /// Recipe changes at run time, under `--tune`.
    pub tune: Option<Arc<dyn Tune>>,
    /// Disk-backed episodic recall, under `--recall-store`.
    pub recall: Option<Arc<dyn Recall>>,
}

impl Model {
    /// Starts a model with no task handlers.
    pub fn new(info: Info, tokens: Arc<dyn Tokens>) -> Self {
        Self {
            info,
            tokens,
            chat: None,
            default_effort: None,
            default_thinking_budget: None,
            default_sampling: SamplingDefaults::default(),
            generator: None,
            embed: None,
            image: None,
            video: None,
            score: None,
            decide: None,
            diarize: None,
            speech: None,
            stream_asr: None,
            detect: None,
            strict: false,
            asks: None,
            tune: None,
            recall: None,
        }
    }
}

pub mod watch {
    //! A feed of a server's work, for a live view.

    use super::{Finish, Step};
    use std::net::SocketAddr;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
    use std::sync::{Arc, OnceLock};
    use std::time::Instant;

    /// How an answer ended.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum End {
        Stop,
        Length,
        /// The client left, a stop, or a failed start.
        Early,
    }

    /// One answer a server makes.
    pub struct Run {
        /// The response id, such as `chatcmpl-..`.
        pub name: String,
        pub route: &'static str,
        pub model: String,
        pub prompt: usize,
        pub started: Instant,
        first: OnceLock<Instant>,
        tokens: AtomicUsize,
        cached: AtomicUsize,
        end: OnceLock<(Instant, End)>,
        stop: AtomicBool,
    }

    impl Run {
        pub fn new(name: &str, route: &'static str, model: &str, prompt: usize) -> Self {
            Self {
                name: name.into(),
                route,
                model: model.into(),
                prompt,
                started: Instant::now(),
                first: OnceLock::new(),
                tokens: AtomicUsize::new(0),
                cached: AtomicUsize::new(0),
                end: OnceLock::new(),
                stop: AtomicBool::new(false),
            }
        }

        /// When the first token or text came.
        pub fn first(&self) -> Option<Instant> {
            self.first.get().copied()
        }

        pub fn tokens(&self) -> usize {
            self.tokens.load(Relaxed)
        }

        /// Prompt tokens the cache covered.
        pub fn cached(&self) -> usize {
            self.cached.load(Relaxed)
        }

        pub fn end(&self) -> Option<(Instant, End)> {
            self.end.get().copied()
        }

        /// Asks the answer to end.
        pub fn stop(&self) {
            self.stop.store(true, Relaxed);
        }
    }

    /// Takes what a server does, from many threads.
    pub trait Watch: Send + Sync {
        fn bound(&self, addr: SocketAddr, connections: usize);
        fn ready(&self, model: &str, seconds: f64);
        fn began(&self, run: Arc<Run>);
        /// A run ended.
        fn ended(&self);
    }

    static WATCH: OnceLock<Arc<dyn Watch>> = OnceLock::new();

    /// Sets the process's watcher. The first call wins.
    pub fn set(watch: Arc<dyn Watch>) {
        let _ = WATCH.set(watch);
    }

    /// The server listens on `addr`.
    pub fn bound(addr: SocketAddr, connections: usize) {
        if let Some(watch) = WATCH.get() {
            watch.bound(addr, connections);
        }
    }

    /// The model `model` is ready.
    pub fn ready(model: &str, seconds: f64) {
        if let Some(watch) = WATCH.get() {
            watch.ready(model, seconds);
        }
    }

    /// Wraps an answer's step callback for the watcher.
    pub fn watched<F: FnMut(Step) -> bool>(
        name: &str,
        route: &'static str,
        model: &str,
        prompt: usize,
        mut each: F,
    ) -> impl FnMut(Step) -> bool + use<F> {
        let run = WATCH.get().map(|watch| {
            let run = Arc::new(Run::new(name, route, model, prompt));
            watch.began(run.clone());
            Running(run)
        });
        move |step| {
            let kept = run.as_ref().is_none_or(|r| r.step(&step));
            let sent = each(step);
            if !sent && let Some(run) = &run {
                run.left();
            }
            sent && kept
        }
    }

    /// One answer's hold on its run.
    pub(crate) struct Running(pub(crate) Arc<Run>);

    impl Running {
        /// Records `step`. `false` after `Run::stop`.
        pub(crate) fn step(&self, step: &Step) -> bool {
            let run = &self.0;
            match step {
                Step::Token { .. } => {
                    run.tokens.fetch_add(1, Relaxed);
                    let _ = run.first.set(Instant::now());
                }
                Step::Text { .. } => {
                    let _ = run.first.set(Instant::now());
                }
                Step::Done {
                    finish,
                    tokens,
                    cached,
                    ..
                } => {
                    run.tokens.store(*tokens, Relaxed);
                    run.cached.store(*cached, Relaxed);
                    let end = match finish {
                        _ if run.stop.load(Relaxed) => End::Early,
                        Finish::Stop => End::Stop,
                        Finish::Length => End::Length,
                    };
                    self.end(end);
                }
                _ => {}
            }
            !run.stop.load(Relaxed)
        }

        /// The client left.
        pub(crate) fn left(&self) {
            self.end(End::Early);
        }

        /// Sets the end once, then tells the watcher.
        fn end(&self, end: End) {
            if self.0.end.set((Instant::now(), end)).is_ok()
                && let Some(watch) = WATCH.get()
            {
                watch.ended();
            }
        }
    }

    impl Drop for Running {
        fn drop(&mut self) {
            self.left();
        }
    }
}
