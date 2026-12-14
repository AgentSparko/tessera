//! Binds `NemotronAsrStreamRunner`, `NemotronDiarRunner`, and `SileroVad` to task traits.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tessera_bundle::Overrides;
use tessera_bundle::family::nemotron_asr_stream::{
    AsrSessionConfig, AsrStreamError, NemotronAsrSession, NemotronAsrStreamRunner, TimedWord,
};
use tessera_bundle::family::nemotron_diar::{
    DiarError, DiarOutput, DiarStep, DiarStreamMode, NemotronDiarRunner, NemotronDiarSession,
};
use tessera_bundle::family::silero_vad::{SileroVad, SileroVadState};
use tessera_engine::codec::audio::push_word;
use tessera_engine::nemotron_transcribe::align::DiarSpan;
use tessera_engine::progress::Progress;
use tessera_engine::{Settings, note};
use tessera_recipe::{Files, fetch_hf};
use tessera_tasks::Error;
use tessera_tasks::api::{
    AsrStream, DiarFrameChunk, DiarStream, Diarization, Diarize, DiarizeRequest, Refused,
    SpeakerSegment, StreamAsr, StreamAsrConfig, StreamAsrInfo, Tokens, TranscriptDelta,
    VadDetector, WordTimestamp,
};
use tessera_tokenize::hf::Hf;

struct HfTokens(Hf);

impl Tokens for HfTokens {
    fn encode(&self, text: &str) -> Result<Vec<u32>, Error> {
        self.0.encode(text)
    }

    fn decode(&self, ids: &[u32]) -> String {
        self.0.decode(ids)
    }
}

struct EmptyTokens;

impl Tokens for EmptyTokens {
    fn encode(&self, _: &str) -> Result<Vec<u32>, Error> {
        Ok(Vec::new())
    }

    fn decode(&self, _: &[u32]) -> String {
        String::new()
    }
}

fn map_error(err: AsrStreamError) -> Error {
    match err {
        AsrStreamError::InvalidConfig { field, message } => Box::new(Refused(message, field)),
        AsrStreamError::Runtime(message) => message.into(),
    }
}

fn map_diar_error(err: DiarError) -> Error {
    match err {
        DiarError::InvalidConfig { field, message } => Box::new(Refused(message, field)),
        DiarError::Runtime(message) => message.into(),
    }
}

fn map_config(cfg: &StreamAsrConfig) -> AsrSessionConfig {
    AsrSessionConfig {
        language: cfg.language.clone(),
        lookahead: cfg.lookahead,
    }
}

fn map_words(words: Vec<TimedWord>) -> Vec<WordTimestamp> {
    words
        .into_iter()
        .map(|w| WordTimestamp {
            word: w.word,
            start: w.start,
            end: w.end,
            speaker: None,
        })
        .collect()
}

fn map_step(s: DiarStep) -> DiarFrameChunk {
    DiarFrameChunk {
        start_frame: s.start_frame,
        frames: s.frames,
        num_speakers: s.num_speakers,
        frame_ms: s.frame_ms,
        probs: s.probs,
    }
}

struct SileroVadDetector {
    vad: Arc<SileroVad>,
    state: SileroVadState,
}

impl VadDetector for SileroVadDetector {
    fn frame_samples(&self) -> usize {
        self.vad.frame_samples()
    }

    fn step(&mut self, pcm_16k: &[f32]) -> Result<f32, Error> {
        self.vad.step(&mut self.state, pcm_16k).map_err(Into::into)
    }

    fn reset(&mut self) {
        self.state.reset();
    }
}

struct NemotronDiarStream(NemotronDiarSession);

impl DiarStream for NemotronDiarStream {
    fn push_pcm_16k(&mut self, pcm_16k: &[f32]) -> Result<Vec<DiarFrameChunk>, Error> {
        let steps = self.0.push_pcm_16k(pcm_16k).map_err(map_diar_error)?;
        Ok(steps.into_iter().map(map_step).collect())
    }

    fn flush(&mut self) -> Result<Vec<DiarFrameChunk>, Error> {
        let steps = self.0.flush().map_err(map_diar_error)?;
        Ok(steps.into_iter().map(map_step).collect())
    }

    fn flush_turn(&mut self) -> Result<Vec<DiarFrameChunk>, Error> {
        let steps = self.0.flush().map_err(map_diar_error)?;
        self.0.reset_audio();
        Ok(steps.into_iter().map(map_step).collect())
    }

    fn reset(&mut self) -> Result<(), Error> {
        self.0.reset();
        Ok(())
    }
}

struct NemotronStreamSession(NemotronAsrSession);

impl AsrStream for NemotronStreamSession {
    fn push_pcm_16k(&mut self, pcm_16k: &[f32]) -> Result<Vec<TranscriptDelta>, Error> {
        let deltas = self.0.push_pcm_16k(pcm_16k).map_err(map_error)?;
        Ok(deltas
            .into_iter()
            .map(|d| TranscriptDelta {
                text: d.text,
                is_final: d.is_final,
            })
            .collect())
    }

    fn flush(&mut self) -> Result<TranscriptDelta, Error> {
        let tail = self.0.flush().map_err(map_error)?;
        Ok(TranscriptDelta {
            text: tail.text,
            is_final: tail.is_final,
        })
    }

    fn reset(&mut self) -> Result<(), Error> {
        self.0.reset().map_err(map_error)
    }

    fn turn_words(&self, duration: f64) -> Vec<WordTimestamp> {
        map_words(self.0.words(duration))
    }
}

struct NemotronStreamAsr {
    runner: Arc<NemotronAsrStreamRunner>,
    vad: Option<Arc<SileroVad>>,
    diar: Option<Arc<NemotronDiarRunner>>,
}

impl StreamAsr for NemotronStreamAsr {
    fn info(&self) -> StreamAsrInfo {
        let i = self.runner.info();
        StreamAsrInfo {
            model: i.model,
            sample_rate: i.sample_rate,
            frame_ms: i.frame_ms,
            default_lookahead: i.default_lookahead,
            supported_lookaheads: i.supported_lookaheads,
        }
    }

    fn open_stream(&self, cfg: &StreamAsrConfig) -> Result<Box<dyn AsrStream>, Error> {
        let session = self
            .runner
            .open_stream(&map_config(cfg))
            .map_err(map_error)?;
        Ok(Box::new(NemotronStreamSession(session)))
    }

    fn open_vad(&self) -> Option<Box<dyn VadDetector>> {
        let vad = self.vad.as_ref()?.clone();
        let state = vad.new_state();
        Some(Box::new(SileroVadDetector { vad, state }))
    }

    fn open_diarizer(&self) -> Option<Box<dyn DiarStream>> {
        let sess = self
            .diar
            .as_ref()?
            .open_stream(DiarStreamMode::UltraLowLatency)
            .ok()?;
        Some(Box::new(NemotronDiarStream(sess)))
    }

    fn transcribe(&self, pcm_16k: &[f32], cfg: &StreamAsrConfig) -> Result<String, Error> {
        self.runner
            .transcribe(pcm_16k, &map_config(cfg))
            .map_err(map_error)
    }

    fn transcribe_words(
        &self,
        pcm_16k: &[f32],
        cfg: &StreamAsrConfig,
    ) -> Result<(String, Vec<WordTimestamp>), Error> {
        let out = self
            .runner
            .encode_offline(pcm_16k, &map_config(cfg))
            .map_err(map_error)?;
        Ok((out.text, map_words(out.words)))
    }
}

pub(crate) fn allowed_speakers(
    probs: &[f32],
    frames: usize,
    ns: usize,
    cap: Option<usize>,
) -> Vec<bool> {
    let mut keep = vec![true; ns];
    let Some(max_spk) = cap.filter(|&m| m < ns) else {
        return keep;
    };
    let mut totals: Vec<(usize, f64)> = (0..ns)
        .map(|s| {
            let sum: f64 = (0..frames).map(|f| probs[f * ns + s] as f64).sum();
            (s, sum)
        })
        .collect();
    totals.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    keep.fill(false);
    for &(s, _) in totals.iter().take(max_spk) {
        keep[s] = true;
    }
    keep
}

pub(crate) fn spans_to_diarization(
    spans: &[DiarSpan],
    allowed: &[bool],
    duration: f64,
    language: Option<String>,
) -> Diarization {
    let mut speakers = BTreeSet::new();
    let mut segments = Vec::new();
    for s in spans {
        if !allowed.get(s.speaker).copied().unwrap_or(true) {
            continue;
        }
        let label = format!("SPEAKER_{:02}", s.speaker);
        speakers.insert(label.clone());
        segments.push(SpeakerSegment {
            speaker: label,
            start: s.start,
            end: s.end,
            text: None,
            words: None,
        });
    }
    Diarization {
        text: None,
        language,
        duration,
        speakers: speakers.into_iter().collect(),
        segments,
    }
}

fn pick_word_speaker(
    start: f64,
    end: f64,
    probs: &[f32],
    [frames, ns]: [usize; 2],
    frame_sec: f64,
    allowed: &[bool],
    spans: &[DiarSpan],
) -> usize {
    if frames > 0 && ns > 0 {
        let f0 = ((start / frame_sec).floor() as usize).min(frames - 1);
        let f1 = ((end / frame_sec).ceil() as usize).clamp(f0 + 1, frames);
        let mut best_s = None;
        let mut best_p = 0.0f64;
        for (s, &ok) in allowed.iter().enumerate().take(ns) {
            if !ok {
                continue;
            }
            let sum: f64 = (f0..f1).map(|f| probs[f * ns + s] as f64).sum();
            let mean = sum / (f1 - f0) as f64;
            if mean > best_p {
                best_p = mean;
                best_s = Some(s);
            }
        }
        if let Some(s) = best_s
            && best_p >= 0.15
        {
            return s;
        }
    }
    let mid = 0.5 * (start + end);
    let mut nearest = None;
    let mut best_dist = f64::INFINITY;
    for sp in spans {
        if !allowed.get(sp.speaker).copied().unwrap_or(true) {
            continue;
        }
        let dist = if mid < sp.start {
            sp.start - mid
        } else if mid > sp.end {
            mid - sp.end
        } else {
            0.0
        };
        if dist < best_dist {
            best_dist = dist;
            nearest = Some(sp.speaker);
        }
    }
    nearest.unwrap_or(0)
}

struct StandaloneDiarizer {
    diar: Arc<NemotronDiarRunner>,
}

impl Diarize for StandaloneDiarizer {
    fn diarize(&self, req: &DiarizeRequest) -> Result<Diarization, Error> {
        let out = self
            .diar
            .diarize_offline(&req.pcm_16k)
            .map_err(map_diar_error)?;
        let keep = allowed_speakers(&out.probs, out.frames, out.num_speakers, req.max_speakers);
        Ok(spans_to_diarization(
            &out.segments,
            &keep,
            req.duration,
            req.language.clone(),
        ))
    }

    fn diarizer_model(&self) -> Option<&'static str> {
        Some("nemotron3_diarization")
    }
}

pub(crate) fn assemble_diarization(
    diar: &DiarOutput,
    text: String,
    words: Vec<TimedWord>,
    req: &DiarizeRequest,
) -> Diarization {
    let keep = allowed_speakers(
        &diar.probs,
        diar.frames,
        diar.num_speakers,
        req.max_speakers,
    );
    if words.is_empty() {
        let mut out =
            spans_to_diarization(&diar.segments, &keep, req.duration, req.language.clone());
        out.text = (!text.is_empty()).then_some(text);
        return out;
    }
    let mut speakers = BTreeSet::new();
    let mut segments: Vec<SpeakerSegment> = Vec::new();
    for w in words {
        let spk = pick_word_speaker(
            w.start,
            w.end,
            &diar.probs,
            [diar.frames, diar.num_speakers],
            diar.frame_sec,
            &keep,
            &diar.segments,
        );
        let label = format!("SPEAKER_{spk:02}");
        push_word(&mut segments, &label, w.word, [w.start, w.end], true);
        speakers.insert(label);
    }
    Diarization {
        text: Some(text),
        language: req.language.clone(),
        duration: req.duration,
        speakers: speakers.into_iter().collect(),
        segments,
    }
}

struct TranscribedDiarizer {
    asr: Arc<NemotronAsrStreamRunner>,
    diar: Arc<NemotronDiarRunner>,
}

impl Diarize for TranscribedDiarizer {
    fn diarize(&self, req: &DiarizeRequest) -> Result<Diarization, Error> {
        let diar = self
            .diar
            .diarize_offline(&req.pcm_16k)
            .map_err(map_diar_error)?;
        let asr_cfg = AsrSessionConfig {
            language: req.language.clone(),
            lookahead: None,
        };
        let asr = self
            .asr
            .encode_offline(&req.pcm_16k, &asr_cfg)
            .map_err(map_error)?;
        Ok(assemble_diarization(&diar, asr.text, asr.words, req))
    }

    fn diarizer_model(&self) -> Option<&'static str> {
        Some("nemotron3_diarization")
    }
}

fn resolve_model_dir(
    flag: &str,
    spec: &str,
    manifest: Option<&str>,
    progress: &Progress,
) -> Result<PathBuf, String> {
    let path = Path::new(spec);
    if path.is_dir() {
        return Ok(path.to_path_buf());
    }
    if spec.contains('/') {
        let cfg = tessera_frontend_settings::read();
        let cache = cfg
            .recipes
            .as_deref()
            .ok_or_else(|| format!("cannot fetch {flag} without a cache directory"))?;
        return fetch_hf(
            spec,
            cache,
            cfg.hf_token.as_deref(),
            progress,
            (Files::Whole, manifest),
        )
        .map_err(|e| format!("fetch {flag} {spec}: {e}"));
    }
    Err(format!("{flag} model directory not found: {spec}"))
}

/// Optional sidecar models and manifests for `--task transcribe`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Extras<'a> {
    pub manifest: Option<&'a str>,
    pub max_batch: Option<u64>,
    pub vad: Option<&'a str>,
    pub diarizer: Option<&'a str>,
    pub diarizer_manifest: Option<&'a str>,
}

/// Loaded tokenizer, streaming ASR, and optional diarizer handles.
pub struct Opened {
    pub tokens: Arc<dyn Tokens>,
    pub asr: Arc<dyn StreamAsr>,
    pub diarize: Option<Arc<dyn Diarize>>,
}

/// Loaded placeholder tokenizer and standalone diarizer handle.
pub struct OpenedDiarize {
    pub tokens: Arc<dyn Tokens>,
    pub diarize: Arc<dyn Diarize>,
}

/// Loads a standalone `nvidia/Nemotron-3-Diarization` model for `--task diarize`.
pub fn open_diarize(
    dir: &Path,
    manifest: Option<&str>,
    overrides: &Overrides,
    settings: &Settings,
    progress: &Progress,
) -> Result<OpenedDiarize, String> {
    let diar = Arc::new(
        NemotronDiarRunner::open_with(dir, manifest, overrides, settings, 0)
            .map_err(|e| e.to_string())?,
    );
    note!(
        progress,
        "diarizer: nemotron3_diarization ({})",
        diar.device()
    );
    Ok(OpenedDiarize {
        tokens: Arc::new(EmptyTokens),
        diarize: Arc::new(StandaloneDiarizer { diar }),
    })
}

/// Loads streaming ASR with optional Silero VAD and diarizer.
pub fn open(
    dir: &Path,
    extras: Extras<'_>,
    overrides: &Overrides,
    settings: &Settings,
    progress: &Progress,
    max_frames: u64,
) -> Result<Opened, String> {
    let tokens = Hf::open_dir(dir).map_err(|e| e.to_string())?;
    let runner = Arc::new(
        NemotronAsrStreamRunner::open_batched(
            dir,
            extras.manifest,
            overrides,
            settings,
            max_frames,
            extras.max_batch.unwrap_or(1),
        )
        .map_err(|e| e.to_string())?,
    );
    let vad = match extras.vad {
        Some(spec) => {
            let vad_dir = resolve_model_dir("--vad", spec, None, progress)?;
            let loaded = SileroVad::open(&vad_dir, settings)?;
            note!(progress, "vad: silero_vad ({})", loaded.device());
            Some(Arc::new(loaded))
        }
        None => None,
    };
    let diar = match extras.diarizer {
        Some(spec) => {
            let diar_dir =
                resolve_model_dir("--diarizer", spec, extras.diarizer_manifest, progress)?;
            let loaded = NemotronDiarRunner::open_with(
                &diar_dir,
                extras.diarizer_manifest,
                &Overrides::default(),
                settings,
                0,
            )
            .map_err(|e| e.to_string())?;
            note!(
                progress,
                "diarizer: nemotron3_diarization ({})",
                loaded.device()
            );
            Some(Arc::new(loaded))
        }
        None => None,
    };
    let diarize: Option<Arc<dyn Diarize>> = diar.as_ref().map(|d| {
        Arc::new(TranscribedDiarizer {
            asr: runner.clone(),
            diar: d.clone(),
        }) as Arc<dyn Diarize>
    });
    Ok(Opened {
        tokens: Arc::new(HfTokens(tokens)),
        asr: Arc::new(NemotronStreamAsr { runner, vad, diar }),
        diarize,
    })
}
