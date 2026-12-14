//! Multi-session streaming and offline runner for `Nemotron3_5AsrForRNNT`.

use super::metrics::Clock;
use super::words::{AsrDelta, OfflineOutput, TimedWord, words_from_tokens};
use super::worker::{ChunkReply, ChunkReq, Job, OfflineReq, WorkerState, serve};
use std::fmt;
use std::path::Path;
use std::sync::{Arc, Mutex, mpsc};
use tessera_bundle_core::Overrides;
use tessera_engine::Settings;
use tessera_engine::nemotron_asr_stream::Config;
use tessera_engine::nemotron_asr_stream::decode::{PromptDict, pack_stream, stable_prefix_len};
use tessera_engine::nemotron_asr_stream::mel::{MelExtractor, SILENCE_LOG_MEL, StreamMel};
use tessera_tokenize::hf::Hf;

/// Typed error distinguishing bad caller config from runtime failures.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AsrStreamError {
    InvalidConfig {
        field: &'static str,
        message: String,
    },
    Runtime(String),
}

impl fmt::Display for AsrStreamError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig { message, .. } | Self::Runtime(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for AsrStreamError {}

/// Static capabilities advertised by a loaded streaming ASR runner.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AsrRunnerInfo {
    pub model: &'static str,
    pub sample_rate: u32,
    pub frame_ms: u32,
    pub default_lookahead: usize,
    pub supported_lookaheads: Vec<usize>,
    pub default_language: String,
    pub languages: Vec<String>,
}

/// Per-session language and lookahead configuration.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AsrSessionConfig {
    pub language: Option<String>,
    pub lookahead: Option<usize>,
}

/// Multi-session runner for `nvidia/nemotron-3.5-asr-streaming-0.6b`.
pub struct NemotronAsrStreamRunner {
    jobs: Arc<Mutex<mpsc::Sender<Job>>>,
    cfg: Config,
    prompts: PromptDict,
    tokenizer: Arc<Hf>,
    mel: Arc<MelExtractor>,
    devices: [String; 4],
}

impl NemotronAsrStreamRunner {
    /// Loads the model directory onto a dedicated GPU worker thread.
    pub fn open(dir: &Path, settings: &Settings) -> Result<Self, AsrStreamError> {
        Self::open_with(dir, None, &Overrides::default(), settings, 1024)
    }

    /// Loads with one stream per launch.
    pub fn open_with(
        dir: &Path,
        manifest: Option<&str>,
        overrides: &Overrides,
        settings: &Settings,
        max_frames: u64,
    ) -> Result<Self, AsrStreamError> {
        Self::open_batched(dir, manifest, overrides, settings, max_frames, 1)
    }

    /// Loads with up to `max_batch` streams per launch.
    pub fn open_batched(
        dir: &Path,
        manifest: Option<&str>,
        overrides: &Overrides,
        settings: &Settings,
        max_frames: u64,
        max_batch: u64,
    ) -> Result<Self, AsrStreamError> {
        let mut cfg: Config = overrides
            .config(dir, |k| Config::read(k, max_frames))
            .map_err(|e| AsrStreamError::Runtime(e.to_string()))?;
        cfg.max_batch = max_batch.max(1);
        let proc_path = dir.join("processor_config.json");
        let proc_text = proc_path
            .is_file()
            .then(|| std::fs::read_to_string(&proc_path))
            .transpose()
            .map_err(|e| AsrStreamError::Runtime(format!("read processor_config.json: {e}")))?;
        let prompts = PromptDict::from_json(proc_text.as_deref(), cfg.default_prompt_id)
            .map_err(AsrStreamError::Runtime)?;
        let tokenizer =
            Arc::new(Hf::open_dir(dir).map_err(|e| AsrStreamError::Runtime(e.to_string()))?);

        let (tx, rx) = mpsc::channel::<Job>();
        let (ready_tx, ready_rx) = mpsc::channel::<Result<[String; 4], String>>();
        let dir_owned = dir.to_path_buf();
        let manifest_owned = manifest.map(str::to_string);
        let cfg_clone = cfg.clone();
        let settings_clone = settings.clone();
        let scopes = tessera_engine::sizer::Scopes::current();
        std::thread::Builder::new()
            .name("tessera-asr-stream".into())
            .spawn(move || {
                let state = match scopes.run(|| {
                    WorkerState::open(
                        &dir_owned,
                        manifest_owned.as_deref(),
                        cfg_clone,
                        &settings_clone,
                    )
                }) {
                    Ok(s) => {
                        let _ = ready_tx.send(Ok(s.devices()));
                        s
                    }
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                        return;
                    }
                };
                serve(state, rx);
            })
            .map_err(|e| AsrStreamError::Runtime(format!("spawn asr worker: {e}")))?;

        let devices = ready_rx
            .recv()
            .map_err(|_| AsrStreamError::Runtime("asr worker exited before loading".into()))?
            .map_err(AsrStreamError::Runtime)?;

        Ok(Self {
            jobs: Arc::new(Mutex::new(tx)),
            cfg,
            prompts,
            tokenizer,
            mel: Arc::new(MelExtractor::new()),
            devices,
        })
    }

    /// Backend device labels for subsampler, encoder, decoder, and joint.
    pub fn devices(&self) -> &[String; 4] {
        &self.devices
    }

    /// Static capabilities advertised by this model.
    pub fn info(&self) -> AsrRunnerInfo {
        let e = &self.cfg.encoder;
        let frame_ms = (e.subsampling_factor * 160 * 1000 / 16_000) as u32;
        AsrRunnerInfo {
            model: "nemotron_asr_stream",
            sample_rate: self.mel.sample_rate() as u32,
            frame_ms,
            default_lookahead: e.default_lookahead,
            supported_lookaheads: e.supported_lookaheads.clone(),
            default_language: self.prompts.default_name().to_string(),
            languages: self.prompts.languages(),
        }
    }

    /// Parsed model configuration.
    pub fn config(&self) -> &Config {
        &self.cfg
    }

    fn resolve_session(&self, cfg: &AsrSessionConfig) -> Result<(usize, usize), AsrStreamError> {
        let prompt_id = self
            .prompts
            .resolve(cfg.language.as_deref())
            .map_err(|message| AsrStreamError::InvalidConfig {
                field: "language",
                message,
            })?;
        let la = cfg.lookahead.unwrap_or(self.cfg.encoder.default_lookahead);
        if !self.cfg.encoder.supported_lookaheads.contains(&la) {
            return Err(AsrStreamError::InvalidConfig {
                field: "lookahead",
                message: format!(
                    "unsupported lookahead {la}; supported: {:?}",
                    self.cfg.encoder.supported_lookaheads
                ),
            });
        }
        Ok((prompt_id, la))
    }

    /// Runs full-utterance offline inference returning mel, hidden, proj, and text.
    pub fn encode_offline(
        &self,
        pcm_16k: &[f32],
        cfg: &AsrSessionConfig,
    ) -> Result<OfflineOutput, AsrStreamError> {
        let (prompt_id, lookahead) = self.resolve_session(cfg)?;
        let (mel, valid_mel, total_mel) = self.mel.offline_mel(pcm_16k);
        let audio_dur = pcm_16k.len() as f64 / self.mel.sample_rate() as f64;
        let frame_sec = (self.cfg.encoder.subsampling_factor * 160) as f64 / 16_000.0;
        if valid_mel == 0 {
            return Ok(OfflineOutput {
                mel: Vec::new(),
                mel_frames: 0,
                enc_hidden: Vec::new(),
                enc_proj: Vec::new(),
                enc_frames: 0,
                token_ids: Vec::new(),
                token_frames: Vec::new(),
                words: Vec::new(),
                text: String::new(),
            });
        }
        let max_mels = (self.cfg.encoder.max_frames * self.cfg.encoder.subsampling_factor) as usize;
        if total_mel > max_mels {
            // Fall back to streaming chunked pass for long utterances.
            let mut session = self.open_stream(cfg)?;
            let mut text = String::new();
            for d in session.push_pcm_16k(pcm_16k)? {
                text.push_str(&d.text);
            }
            let tail = session.flush()?;
            text.push_str(&tail.text);
            let words = session.words(audio_dur);
            return Ok(OfflineOutput {
                mel,
                mel_frames: total_mel,
                enc_hidden: Vec::new(),
                enc_proj: Vec::new(),
                enc_frames: 0,
                token_ids: session.tokens().to_vec(),
                token_frames: session.token_frames().to_vec(),
                words,
                text,
            });
        }
        let (reply, rx) = mpsc::channel();
        self.jobs
            .lock()
            .map_err(|_| AsrStreamError::Runtime("asr worker poisoned".into()))?
            .send(Job::Offline(Box::new(OfflineReq {
                mel,
                valid_mel,
                total_mel,
                prompt_id,
                lookahead,
                reply,
            })))
            .map_err(|_| AsrStreamError::Runtime("asr worker stopped".into()))?;
        let mut out = rx
            .recv()
            .map_err(|_| AsrStreamError::Runtime("asr worker dropped reply".into()))?
            .map_err(AsrStreamError::Runtime)?;
        out.text = self.tokenizer.decode(&out.token_ids);
        out.words = words_from_tokens(
            &self.tokenizer,
            &out.token_ids,
            &out.token_frames,
            frame_sec,
            audio_dur,
        );
        Ok(out)
    }

    /// Transcribes a complete 16 kHz mono PCM clip offline.
    pub fn transcribe(
        &self,
        pcm_16k: &[f32],
        cfg: &AsrSessionConfig,
    ) -> Result<String, AsrStreamError> {
        Ok(self.encode_offline(pcm_16k, cfg)?.text)
    }

    /// Opens an independent stateful streaming session sharing the GPU worker.
    pub fn open_stream(
        &self,
        cfg: &AsrSessionConfig,
    ) -> Result<NemotronAsrSession, AsrStreamError> {
        let (prompt_id, lookahead) = self.resolve_session(cfg)?;
        Ok(NemotronAsrSession::new(
            self.jobs.clone(),
            self.cfg.clone(),
            self.mel.clone(),
            self.tokenizer.clone(),
            prompt_id,
            lookahead,
        ))
    }
}

/// A chunk awaiting its worker reply.
pub(super) struct Inflight {
    rx: mpsc::Receiver<Result<ChunkReply, String>>,
    next_mel_cache: Vec<f32>,
    q_len: usize,
}

/// Independent per-session cache-aware streaming ASR state.
pub struct NemotronAsrSession {
    jobs: Arc<Mutex<mpsc::Sender<Job>>>,
    cfg: Config,
    mel_ext: Arc<MelExtractor>,
    tokenizer: Arc<Hf>,
    prompt_id: usize,
    lookahead: usize,
    stream_mel: StreamMel,
    mel_queue: Vec<f32>,
    is_first: bool,
    mel_cache: Vec<f32>,
    sub_c1: Vec<f32>,
    sub_c2: Vec<f32>,
    k_cache: Vec<f32>,
    v_cache: Vec<f32>,
    conv_cache: Vec<f32>,
    valid_cache: usize,
    dec_ready: bool,
    dec_out: Vec<f32>,
    h_state: Vec<f32>,
    c_state: Vec<f32>,
    tokens: Vec<u32>,
    token_frames: Vec<usize>,
    total_enc_frames: usize,
    emitted_bytes: usize,
    last_enc_hidden: Vec<f32>,
    last_enc_proj: Vec<f32>,
}

impl NemotronAsrSession {
    fn new(
        jobs: Arc<Mutex<mpsc::Sender<Job>>>,
        cfg: Config,
        mel_ext: Arc<MelExtractor>,
        tokenizer: Arc<Hf>,
        prompt_id: usize,
        lookahead: usize,
    ) -> Self {
        let mut s = Self {
            jobs,
            cfg,
            mel_ext,
            tokenizer,
            prompt_id,
            lookahead,
            stream_mel: StreamMel::new(),
            mel_queue: Vec::new(),
            is_first: true,
            mel_cache: Vec::new(),
            sub_c1: Vec::new(),
            sub_c2: Vec::new(),
            k_cache: Vec::new(),
            v_cache: Vec::new(),
            conv_cache: Vec::new(),
            valid_cache: 0,
            dec_ready: false,
            dec_out: Vec::new(),
            h_state: Vec::new(),
            c_state: Vec::new(),
            tokens: Vec::new(),
            token_frames: Vec::new(),
            total_enc_frames: 0,
            emitted_bytes: 0,
            last_enc_hidden: Vec::new(),
            last_enc_proj: Vec::new(),
        };
        s.init_caches();
        s
    }

    fn init_caches(&mut self) {
        let e = &self.cfg.encoder;
        let [f1, f2, _] = e.sub_freq_dims().map(|v| v as usize);
        let ch = e.subsampling_channels as usize;
        let layers = e.layers as usize;
        let heads = e.heads as usize;
        let hd = e.head_dim() as usize;
        let h = e.hidden as usize;
        let cache_cap = e.cache_cap();
        let conv_pad = (e.conv_kernel - 1) as usize;
        let dl = self.cfg.decoder_layers as usize;
        let dh = self.cfg.decoder_hidden as usize;

        self.stream_mel.reset();
        self.mel_queue.clear();
        self.is_first = true;
        self.mel_cache.clear();
        self.sub_c1.clear();
        self.sub_c1.resize(f1 * ch, 0.0);
        self.sub_c2.clear();
        self.sub_c2.resize(f2 * ch, 0.0);
        self.k_cache.clear();
        self.k_cache.resize(layers * heads * hd * cache_cap, 0.0);
        self.v_cache.clear();
        self.v_cache.resize(layers * heads * hd * cache_cap, 0.0);
        self.conv_cache.clear();
        self.conv_cache.resize(layers * conv_pad * h, 0.0);
        self.valid_cache = 0;
        self.dec_ready = false;
        self.dec_out.clear();
        self.dec_out.resize(dh, 0.0);
        self.h_state.clear();
        self.h_state.resize(dl * dh, 0.0);
        self.c_state.clear();
        self.c_state.resize(dl * dh, 0.0);
        self.tokens.clear();
        self.token_frames.clear();
        self.total_enc_frames = 0;
        self.emitted_bytes = 0;
        self.last_enc_hidden.clear();
        self.last_enc_proj.clear();
    }

    /// Resets turn caches while keeping language, lookahead, and allocations.
    pub fn reset(&mut self) -> Result<(), AsrStreamError> {
        self.init_caches();
        Ok(())
    }

    /// All non-blank token ids emitted in the current turn.
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// Absolute encoder frame index for each emitted token.
    pub fn token_frames(&self) -> &[usize] {
        &self.token_frames
    }

    /// Assembled per-word timestamps for the current turn.
    pub fn words(&self, audio_dur: f64) -> Vec<TimedWord> {
        let frame_sec = (self.cfg.encoder.subsampling_factor * 160) as f64 / 16_000.0;
        words_from_tokens(
            &self.tokenizer,
            &self.tokens,
            &self.token_frames,
            frame_sec,
            audio_dur,
        )
    }

    /// Last chunk's encoder hidden output (for parity checks).
    pub fn last_enc_hidden(&self) -> &[f32] {
        &self.last_enc_hidden
    }

    /// Last chunk's encoder projector output (for parity checks).
    pub fn last_enc_proj(&self) -> &[f32] {
        &self.last_enc_proj
    }

    /// Current valid KV cache frames across layers.
    pub fn valid_cache(&self) -> usize {
        self.valid_cache
    }

    /// Layer-0 K cache slice `[heads, head_dim, cache_cap]` (right-aligned).
    pub fn k_cache_layer0(&self) -> &[f32] {
        let e = &self.cfg.encoder;
        let len = (e.heads * e.head_dim()) as usize * e.cache_cap();
        &self.k_cache[..len]
    }

    /// Layer-0 V cache slice `[heads, head_dim, cache_cap]` (right-aligned).
    pub fn v_cache_layer0(&self) -> &[f32] {
        let e = &self.cfg.encoder;
        let len = (e.heads * e.head_dim()) as usize * e.cache_cap();
        &self.v_cache[..len]
    }

    fn need_mels(&self) -> usize {
        if self.is_first {
            self.cfg.encoder.first_chunk_mels(self.lookahead)
        } else {
            self.cfg.encoder.step_chunk_mels(self.lookahead)
        }
    }

    /// Packs a mel chunk, taking this session's caches.
    pub(super) fn begin_chunk(&mut self, mels: &[f32], t_mel: usize) -> (ChunkReq, Inflight) {
        let e = &self.cfg.encoder;
        let sub = pack_stream(
            e,
            mels,
            t_mel,
            self.is_first,
            &self.mel_cache,
            &self.sub_c1,
            &self.sub_c2,
        );
        let q_len = sub.frames;
        let next_mel_cache = sub.next_mel_cache.clone();
        let (reply, rx) = mpsc::channel();
        let req = ChunkReq {
            sub,
            prompt_id: self.prompt_id,
            valid_cache: self.valid_cache,
            k_cache: std::mem::take(&mut self.k_cache),
            v_cache: std::mem::take(&mut self.v_cache),
            conv_cache: std::mem::take(&mut self.conv_cache),
            dec_ready: self.dec_ready,
            dec_out: std::mem::take(&mut self.dec_out),
            h_state: std::mem::take(&mut self.h_state),
            c_state: std::mem::take(&mut self.c_state),
            clock: Clock::new(e.step_chunk_mels(self.lookahead)),
            reply,
        };
        let inflight = Inflight {
            rx,
            next_mel_cache,
            q_len,
        };
        (req, inflight)
    }

    /// Applies the worker's reply to this session.
    pub(super) fn finish_chunk(
        &mut self,
        inflight: Inflight,
    ) -> Result<(Vec<u32>, Vec<usize>), AsrStreamError> {
        let Inflight {
            rx,
            next_mel_cache,
            q_len,
        } = inflight;
        let out = match rx.recv() {
            Ok(Ok(out)) => out,
            Ok(Err(e)) => {
                self.init_caches();
                return Err(AsrStreamError::Runtime(e));
            }
            Err(_) => {
                self.init_caches();
                return Err(AsrStreamError::Runtime("asr worker dropped reply".into()));
            }
        };
        let cache_cap = self.cfg.encoder.cache_cap();

        let frame_base = self.total_enc_frames;
        let abs_frames: Vec<usize> = out.token_frames.iter().map(|&f| frame_base + f).collect();
        self.total_enc_frames += out.valid_frames;
        self.is_first = false;
        self.mel_cache = next_mel_cache;
        self.sub_c1 = out.sub_c1;
        self.sub_c2 = out.sub_c2;
        self.k_cache = out.k_cache;
        self.v_cache = out.v_cache;
        self.conv_cache = out.conv_cache;
        self.valid_cache = (self.valid_cache + q_len).min(cache_cap);
        self.dec_ready = true;
        self.dec_out = out.dec_out;
        self.h_state = out.h_state;
        self.c_state = out.c_state;
        self.last_enc_hidden = out.enc_hidden;
        self.last_enc_proj = out.enc_proj;
        self.tokens.extend_from_slice(&out.tokens);
        self.token_frames.extend_from_slice(&abs_frames);
        Ok((out.tokens, abs_frames))
    }

    fn run_mel_chunk(
        &mut self,
        mels: &[f32],
        t_mel: usize,
    ) -> Result<(Vec<u32>, Vec<usize>), AsrStreamError> {
        let (req, inflight) = self.begin_chunk(mels, t_mel);
        let sent = self
            .jobs
            .lock()
            .map_err(|_| AsrStreamError::Runtime("asr worker poisoned".into()))
            .and_then(|jobs| {
                jobs.send(Job::Chunk(Box::new(req)))
                    .map_err(|_| AsrStreamError::Runtime("asr worker stopped".into()))
            });
        if let Err(err) = sent {
            self.init_caches();
            return Err(err);
        }
        self.finish_chunk(inflight)
    }

    fn take_text_delta(&mut self, flush_all: bool) -> String {
        if self.tokens.is_empty() {
            return String::new();
        }
        let full = self.tokenizer.decode(&self.tokens);
        let end = if flush_all {
            full.len()
        } else {
            stable_prefix_len(&full, self.emitted_bytes)
        };
        if end <= self.emitted_bytes {
            return String::new();
        }
        let delta = full[self.emitted_bytes..end].to_string();
        self.emitted_bytes = end;
        delta
    }

    pub(super) fn pop_mel_chunk(&mut self, pad_tail: bool) -> Option<(Vec<f32>, usize)> {
        if self.mel_queue.is_empty() {
            return None;
        }
        let n_mels = self.mel_ext.n_mels();
        let need = self.need_mels();
        let have = self.mel_queue.len() / n_mels;
        if have >= need {
            let chunk = self.mel_queue.drain(..need * n_mels).collect();
            return Some((chunk, need));
        }
        if !pad_tail {
            return None;
        }
        let mut chunk = std::mem::take(&mut self.mel_queue);
        chunk.resize(need * n_mels, SILENCE_LOG_MEL);
        Some((chunk, need))
    }

    /// Turns PCM into queued mel frames without running any chunk.
    pub(super) fn buffer_pcm(&mut self, pcm_16k: &[f32]) {
        let new_mels = self.stream_mel.push(&self.mel_ext, pcm_16k);
        self.mel_queue.extend_from_slice(&new_mels);
    }

    /// Feeds 16 kHz mono PCM and returns incremental deltas.
    pub fn push_pcm_16k(&mut self, pcm_16k: &[f32]) -> Result<Vec<AsrDelta>, AsrStreamError> {
        self.buffer_pcm(pcm_16k);
        let mut deltas = Vec::new();
        while let Some((chunk, t_mel)) = self.pop_mel_chunk(false) {
            let (token_ids, token_frames) = self.run_mel_chunk(&chunk, t_mel)?;
            let text = self.take_text_delta(false);
            if !text.is_empty() || !token_ids.is_empty() {
                deltas.push(AsrDelta {
                    text,
                    token_ids,
                    token_frames,
                    is_final: false,
                });
            }
        }
        Ok(deltas)
    }

    /// Flushes remaining buffered audio and returns only the unflushed tail.
    pub fn flush(&mut self) -> Result<AsrDelta, AsrStreamError> {
        let tail_mels = self.stream_mel.flush(&self.mel_ext);
        self.mel_queue.extend_from_slice(&tail_mels);
        let mut token_ids = Vec::new();
        let mut token_frames = Vec::new();
        while let Some((chunk, t_mel)) = self.pop_mel_chunk(true) {
            let (ids, frms) = self.run_mel_chunk(&chunk, t_mel)?;
            token_ids.extend(ids);
            token_frames.extend(frms);
        }
        let text = self.take_text_delta(true);
        Ok(AsrDelta {
            text,
            token_ids,
            token_frames,
            is_final: true,
        })
    }
}
