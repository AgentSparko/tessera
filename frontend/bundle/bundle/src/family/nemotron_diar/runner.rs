//! Multi-session offline and streaming runner for `nvidia/Nemotron-3-Diarization`.

use super::offer::{DiarOffer, diar_rules};
use std::fmt;
use std::path::Path;
use std::sync::{Arc, Mutex, mpsc};
use tessera_bundle_core::{Overrides, pull};
use tessera_engine::nemotron_asr_stream::mel::{MelExtractor, StreamMel};
use tessera_engine::nemotron_diar::{DiarStreamMode, StandaloneConfig, StreamingModes, program};
use tessera_engine::nemotron_transcribe::align::{DiarSpan, diarization_segments};
use tessera_engine::nemotron_transcribe::cache::SpeakerCache;
use tessera_engine::nemotron_transcribe::dsp::{pack_pre_encode, project_packed};
use tessera_engine::nemotron_transcribe::subpixel_inputs;
use tessera_engine::progress::Progress;
use tessera_engine::{Linear, Model, Recipe, Settings, Tensor};

const DEFAULT_THRESHOLD: f32 = 0.5;
const FRAME_SEC: f64 = 0.01;
const FRAME_MS: u32 = 10;

/// Error returned by the standalone diarization runner.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DiarError {
    InvalidConfig {
        field: &'static str,
        message: String,
    },
    Runtime(String),
}

impl fmt::Display for DiarError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig { message, .. } | Self::Runtime(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for DiarError {}

/// Complete offline diarization output.
#[derive(Clone, Debug)]
pub struct DiarOutput {
    pub probs: Vec<f32>,
    pub frames: usize,
    pub num_speakers: usize,
    pub frame_sec: f64,
    pub segments: Vec<DiarSpan>,
}

/// One incremental chunk emitted by a streaming diarization session.
#[derive(Clone, Debug, PartialEq)]
pub struct DiarStep {
    pub start_frame: usize,
    pub frames: usize,
    pub num_speakers: usize,
    pub frame_ms: u32,
    pub probs: Vec<f32>,
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn packed_bounds(step_len: usize, valid_step: usize) -> (Tensor, Tensor) {
    let pos: Vec<u32> = (0..step_len as u32).collect();
    let end = valid_step.max(1).min(step_len) as u32;
    let mut bounds = Vec::with_capacity(step_len * 2);
    for _ in 0..step_len {
        bounds.push(0);
        bounds.push(end);
    }
    (
        Tensor::u32(vec![step_len], pos),
        Tensor::u32(vec![step_len, 2], bounds),
    )
}

struct StepReq {
    embeds: Vec<f32>,
    step_len: usize,
    valid_step: usize,
    reply: mpsc::Sender<Result<Vec<f32>, String>>,
}

struct OfflineReq {
    mel: Vec<f32>,
    valid_mel: usize,
    total_mel: usize,
    audio_dur: f64,
    threshold: f32,
    reply: mpsc::Sender<Result<DiarOutput, String>>,
}

enum Job {
    Step(Box<StepReq>),
    Offline(Box<OfflineReq>),
}

struct WorkerState {
    model: Model,
    cfg: StandaloneConfig,
    pre_proj: Arc<Vec<f32>>,
    silence: Arc<Vec<f32>>,
}

impl WorkerState {
    fn open(
        dir: &Path,
        manifest: Option<&str>,
        cfg: StandaloneConfig,
        settings: &Settings,
    ) -> Result<Self, String> {
        let base = tessera_bundle_core::offer(dir, manifest).map_err(|e| e.to_string())?;
        let raw_pre = base
            .floats("model.audio_tower.embedder.projection.weight")
            .map_err(|e| format!("embedder.projection.weight: {e}"))?;
        let enc = &cfg.diar.encoder;
        let h = enc.hidden as usize;
        let sub_in = (enc.subsampling * enc.mel_bins) as usize;
        let pre_proj = Arc::new(pack_pre_encode(&raw_pre, h, sub_in));
        let silence = Arc::new(
            base.floats("silence_embeds")
                .unwrap_or_else(|_| vec![0.0; h]),
        );

        let offer = DiarOffer::wrap(base.as_ref());
        let graph = program::<Linear>(&cfg);
        let rules = diar_rules(enc.layers);
        let (weights, pins) =
            pull(&graph, &offer, enc.layers, &[&rules]).map_err(|e| e.to_string())?;
        let recipe = Recipe {
            pins: pins.default_native(),
            ..Recipe::default()
        };
        let mut model =
            Model::open_loaded(graph, &recipe, settings, &weights, &Progress::default())
                .map_err(|e| e.to_string())?;
        // Pre-plan max frame count so workspace stays fixed across buckets.
        let max_f = enc.max_frames as usize;
        if max_f > 0 {
            let (pos, bounds) = packed_bounds(max_f, max_f);
            let (cids, cmask) = subpixel_inputs(max_f);
            let _ = model.plan_for(&[
                Tensor::f32(vec![max_f, h], vec![0.0; max_f * h]),
                pos,
                bounds,
                Tensor::u32(vec![max_f, 3], cids),
                Tensor::f32(vec![max_f, 3, 1], cmask),
            ]);
        }
        Ok(Self {
            model,
            cfg,
            pre_proj,
            silence,
        })
    }

    fn run_step(
        &mut self,
        embeds: Vec<f32>,
        step_len: usize,
        valid_step: usize,
    ) -> Result<Vec<f32>, String> {
        let h = self.cfg.diar.encoder.hidden as usize;
        let (pos, bounds) = packed_bounds(step_len, valid_step);
        let (cids, cmask) = subpixel_inputs(step_len);
        let out = self
            .model
            .run(&[
                Tensor::f32(vec![step_len, h], embeds),
                pos,
                bounds,
                Tensor::u32(vec![step_len, 3], cids),
                Tensor::f32(vec![step_len, 3, 1], cmask),
            ])
            .map_err(|e| e.to_string())?;
        Ok(out[0].floats().map_err(|e| e.to_string())?.to_vec())
    }

    fn run_offline(&mut self, req: OfflineReq) -> Result<DiarOutput, String> {
        let enc = &self.cfg.diar.encoder;
        let (sub, n_mels, h) = (
            enc.subsampling as usize,
            enc.mel_bins as usize,
            enc.hidden as usize,
        );
        let ns = self.cfg.diar.num_speakers as usize;
        let padded_mel = req.total_mel.div_ceil(sub) * sub;
        let mut mel = req.mel;
        mel.resize(padded_mel * n_mels, 0.0);
        let num_embeds = padded_mel / sub;
        let all_embeds = project_packed(&mel, &self.pre_proj, num_embeds, h, sub * n_mels);

        let cache_cfg = &self.cfg.diar.cache;
        let (clen, left, right) = (
            cache_cfg.chunk_length as usize,
            cache_cfg.chunk_left as usize,
            cache_cfg.chunk_right as usize,
        );
        let mut cache = SpeakerCache::new(cache_cfg, h, ns, sub);
        let mut all_logits = Vec::with_capacity(padded_mel * ns);
        let mut start = 0usize;
        while start < num_embeds {
            let end = (start + clen).min(num_embeds);
            let n_chunk = end - start;
            let ctx_s = start.saturating_sub(left);
            let lookback = start - ctx_s;
            let ctx_e = (end + right).min(num_embeds);
            let cached_len = cache.cached_len();
            let step_len = cached_len + (ctx_e - ctx_s);
            let mut step_e = Vec::with_capacity(step_len * h);
            cache.append_embeds(&mut step_e);
            step_e.extend_from_slice(&all_embeds[ctx_s * h..ctx_e * h]);

            let mut mask = vec![true; step_len];
            let mut valid_step = cached_len;
            for j in 0..(ctx_e - ctx_s) {
                let ok = (ctx_s + j) * sub < req.valid_mel;
                mask[cached_len + j] = ok;
                if ok {
                    valid_step += 1;
                }
            }
            let logits = self.run_step(step_e, step_len, valid_step)?;
            cache.update_chunk(
                &all_embeds[start * h..end * h],
                &logits,
                &self.silence,
                n_chunk,
                &mask,
                lookback,
            );
            let l0 = (cached_len + lookback) * sub * ns;
            let l1 = l0 + n_chunk * sub * ns;
            all_logits.extend_from_slice(&logits[l0..l1]);
            start = end;
        }
        all_logits.truncate(req.valid_mel * ns);
        let probs: Vec<f32> = all_logits.iter().map(|&x| sigmoid(x)).collect();
        let segments = diarization_segments(
            &all_logits,
            req.valid_mel,
            ns,
            req.threshold,
            FRAME_SEC,
            req.audio_dur,
        );
        Ok(DiarOutput {
            probs,
            frames: req.valid_mel,
            num_speakers: ns,
            frame_sec: FRAME_SEC,
            segments,
        })
    }
}

struct WorkerHandle {
    tx: Mutex<Option<mpsc::Sender<Job>>>,
    join: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl WorkerHandle {
    fn send(&self, job: Job) -> Result<(), DiarError> {
        let guard = self
            .tx
            .lock()
            .map_err(|_| DiarError::Runtime("diar worker poisoned".into()))?;
        guard
            .as_ref()
            .ok_or_else(|| DiarError::Runtime("diar worker stopped".into()))?
            .send(job)
            .map_err(|_| DiarError::Runtime("diar worker stopped".into()))
    }
}

impl Drop for WorkerHandle {
    fn drop(&mut self) {
        if let Ok(mut tx) = self.tx.lock() {
            tx.take();
        }
        if let Ok(mut join) = self.join.lock()
            && let Some(h) = join.take()
        {
            let _ = h.join();
        }
    }
}

/// Multi-session offline and streaming runner for `nvidia/Nemotron-3-Diarization`.
pub struct NemotronDiarRunner {
    worker: Arc<WorkerHandle>,
    cfg: StandaloneConfig,
    modes: StreamingModes,
    mel: Arc<MelExtractor>,
    pre_proj: Arc<Vec<f32>>,
    silence: Arc<Vec<f32>>,
    device: String,
}

impl NemotronDiarRunner {
    /// Loads the model directory onto a dedicated GPU worker thread.
    pub fn open(dir: &Path, settings: &Settings) -> Result<Self, DiarError> {
        Self::open_with(dir, None, &Overrides::default(), settings, 0)
    }

    /// Loads with explicit manifest, config overrides, and frame bound.
    pub fn open_with(
        dir: &Path,
        manifest: Option<&str>,
        overrides: &Overrides,
        settings: &Settings,
        max_frames: u64,
    ) -> Result<Self, DiarError> {
        let proc_path = dir.join("processor_config.json");
        let proc_text = proc_path
            .is_file()
            .then(|| std::fs::read_to_string(&proc_path))
            .transpose()
            .map_err(|e| DiarError::Runtime(format!("read processor_config.json: {e}")))?;
        let modes = StreamingModes::from_json(proc_text.as_deref()).map_err(DiarError::Runtime)?;
        let mut cfg: StandaloneConfig = overrides
            .config(dir, |k| StandaloneConfig::read(k, max_frames.max(684)))
            .map_err(|e| DiarError::Runtime(e.to_string()))?;
        let need = cfg.required_frames(modes.max_chunk_frames());
        cfg.diar.encoder.max_frames = max_frames.max(need);

        let (tx, rx) = mpsc::channel::<Job>();
        let (ready_tx, ready_rx) =
            mpsc::channel::<Result<(String, Arc<Vec<f32>>, Arc<Vec<f32>>), String>>();
        let dir_owned = dir.to_path_buf();
        let manifest_owned = manifest.map(str::to_string);
        let cfg_clone = cfg.clone();
        let settings_clone = settings.clone();
        let scopes = tessera_engine::sizer::Scopes::current();
        let join = std::thread::Builder::new()
            .name("tessera-diar".into())
            .spawn(move || {
                let mut state = match scopes.run(|| {
                    WorkerState::open(
                        &dir_owned,
                        manifest_owned.as_deref(),
                        cfg_clone,
                        &settings_clone,
                    )
                }) {
                    Ok(s) => {
                        let _ = ready_tx.send(Ok((
                            s.model.device(),
                            s.pre_proj.clone(),
                            s.silence.clone(),
                        )));
                        s
                    }
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                        return;
                    }
                };
                while let Ok(job) = rx.recv() {
                    match job {
                        Job::Step(req) => {
                            let reply = req.reply.clone();
                            let res = state.run_step(req.embeds, req.step_len, req.valid_step);
                            let _ = reply.send(res);
                        }
                        Job::Offline(req) => {
                            let reply = req.reply.clone();
                            let res = state.run_offline(*req);
                            let _ = reply.send(res);
                        }
                    }
                }
            })
            .map_err(|e| DiarError::Runtime(format!("spawn diar worker: {e}")))?;

        let (device, pre_proj, silence) = ready_rx
            .recv()
            .map_err(|_| DiarError::Runtime("diar worker exited before loading".into()))?
            .map_err(DiarError::Runtime)?;

        Ok(Self {
            worker: Arc::new(WorkerHandle {
                tx: Mutex::new(Some(tx)),
                join: Mutex::new(Some(join)),
            }),
            cfg,
            modes,
            mel: Arc::new(MelExtractor::new()),
            pre_proj,
            silence,
            device,
        })
    }

    /// Backend device label for the loaded diarization model.
    pub fn device(&self) -> &str {
        &self.device
    }

    /// Parsed standalone diarizer configuration.
    pub fn config(&self) -> &StandaloneConfig {
        &self.cfg
    }

    /// Runs offline speaker diarization on 16 kHz mono PCM.
    pub fn diarize_offline(&self, pcm_16k: &[f32]) -> Result<DiarOutput, DiarError> {
        self.diarize_offline_at(pcm_16k, DEFAULT_THRESHOLD)
    }

    /// Runs offline speaker diarization with an explicit activity threshold.
    pub fn diarize_offline_at(
        &self,
        pcm_16k: &[f32],
        threshold: f32,
    ) -> Result<DiarOutput, DiarError> {
        let (mel, valid_mel, total_mel) = self.mel.offline_mel(pcm_16k);
        let ns = self.cfg.diar.num_speakers as usize;
        if valid_mel == 0 {
            return Ok(DiarOutput {
                probs: Vec::new(),
                frames: 0,
                num_speakers: ns,
                frame_sec: FRAME_SEC,
                segments: Vec::new(),
            });
        }
        let audio_dur = pcm_16k.len() as f64 / self.mel.sample_rate() as f64;
        let (reply, rx) = mpsc::channel();
        self.worker.send(Job::Offline(Box::new(OfflineReq {
            mel,
            valid_mel,
            total_mel,
            audio_dur,
            threshold,
            reply,
        })))?;
        rx.recv()
            .map_err(|_| DiarError::Runtime("diar worker dropped reply".into()))?
            .map_err(DiarError::Runtime)
    }

    /// Opens an independent stateful streaming diarization session.
    pub fn open_stream(&self, mode: DiarStreamMode) -> Result<NemotronDiarSession, DiarError> {
        let (chunk_len, right_ctx) = self.modes.sizes(mode);
        let max_step = self.cfg.stream_cache.cache_length as usize
            + self.cfg.stream_cache.fifo_length as usize
            + chunk_len
            + right_ctx;
        if max_step as u64 > self.cfg.diar.encoder.max_frames {
            return Err(DiarError::InvalidConfig {
                field: "mode",
                message: format!(
                    "streaming mode ({chunk_len}, {right_ctx}) needs {max_step} frames > {}",
                    self.cfg.diar.encoder.max_frames
                ),
            });
        }
        Ok(NemotronDiarSession::new(
            self.worker.clone(),
            self.cfg.clone(),
            self.mel.clone(),
            self.pre_proj.clone(),
            self.silence.clone(),
            chunk_len,
            right_ctx,
        ))
    }
}

/// Independent per-session streaming speaker diarization state.
pub struct NemotronDiarSession {
    worker: Arc<WorkerHandle>,
    cfg: StandaloneConfig,
    mel_ext: Arc<MelExtractor>,
    pre_proj: Arc<Vec<f32>>,
    silence: Arc<Vec<f32>>,
    stream_mel: StreamMel,
    mel_queue: Vec<f32>,
    mel_head: usize,
    embed_queue: Vec<f32>,
    embed_head: usize,
    cache: SpeakerCache,
    chunk_len: usize,
    right_ctx: usize,
    emitted_frames: usize,
}

impl NemotronDiarSession {
    fn new(
        worker: Arc<WorkerHandle>,
        cfg: StandaloneConfig,
        mel_ext: Arc<MelExtractor>,
        pre_proj: Arc<Vec<f32>>,
        silence: Arc<Vec<f32>>,
        chunk_len: usize,
        right_ctx: usize,
    ) -> Self {
        let enc = &cfg.diar.encoder;
        let cache = SpeakerCache::new(
            &cfg.stream_cache,
            enc.hidden as usize,
            cfg.diar.num_speakers as usize,
            enc.subsampling as usize,
        );
        Self {
            worker,
            cfg,
            mel_ext,
            pre_proj,
            silence,
            stream_mel: StreamMel::new(),
            mel_queue: Vec::new(),
            mel_head: 0,
            embed_queue: Vec::new(),
            embed_head: 0,
            cache,
            chunk_len,
            right_ctx,
            emitted_frames: 0,
        }
    }

    /// Resets audio buffers and speaker cache for a new session.
    pub fn reset(&mut self) {
        let enc = &self.cfg.diar.encoder;
        self.stream_mel.reset();
        self.mel_queue.clear();
        self.mel_head = 0;
        self.embed_queue.clear();
        self.embed_head = 0;
        self.cache = SpeakerCache::new(
            &self.cfg.stream_cache,
            enc.hidden as usize,
            self.cfg.diar.num_speakers as usize,
            enc.subsampling as usize,
        );
        self.emitted_frames = 0;
    }

    /// Resets audio buffers while keeping the speaker cache.
    pub fn reset_audio(&mut self) {
        self.stream_mel.reset();
        self.mel_queue.clear();
        self.mel_head = 0;
        self.embed_queue.clear();
        self.embed_head = 0;
    }

    fn compact_mel(&mut self, n_mels: usize) {
        if self.mel_head >= 4096 * n_mels || self.mel_head == self.mel_queue.len() {
            self.mel_queue.drain(..self.mel_head);
            self.mel_head = 0;
        }
    }

    fn compact_embeds(&mut self, h: usize) {
        if self.embed_head >= 512 * h || self.embed_head == self.embed_queue.len() {
            self.embed_queue.drain(..self.embed_head);
            self.embed_head = 0;
        }
    }

    fn project_ready(&mut self) {
        let enc = &self.cfg.diar.encoder;
        let (sub, n_mels, h) = (
            enc.subsampling as usize,
            enc.mel_bins as usize,
            enc.hidden as usize,
        );
        let avail = (self.mel_queue.len() - self.mel_head) / n_mels;
        let blocks = avail / sub;
        if blocks == 0 {
            return;
        }
        let span = blocks * sub * n_mels;
        let proj = project_packed(
            &self.mel_queue[self.mel_head..self.mel_head + span],
            &self.pre_proj,
            blocks,
            h,
            sub * n_mels,
        );
        self.embed_queue.extend_from_slice(&proj);
        self.mel_head += span;
        self.compact_mel(n_mels);
    }

    fn run_embed_slice(
        &mut self,
        num_embeds: usize,
        valid_mels: usize,
        lookahead: usize,
    ) -> Result<DiarStep, DiarError> {
        let enc = &self.cfg.diar.encoder;
        let (sub, h) = (enc.subsampling as usize, enc.hidden as usize);
        let ns = self.cfg.diar.num_speakers as usize;
        let n_chunk = num_embeds.saturating_sub(lookahead);
        let chunk_embeds = &self.embed_queue[self.embed_head..self.embed_head + num_embeds * h];

        let cached_len = self.cache.cached_len();
        let step_len = cached_len + num_embeds;
        let mut step_e = Vec::with_capacity(step_len * h);
        self.cache.append_embeds(&mut step_e);
        step_e.extend_from_slice(chunk_embeds);

        let mut mask = vec![true; step_len];
        let mut valid_step = cached_len;
        for j in 0..num_embeds {
            let ok = j * sub < valid_mels;
            mask[cached_len + j] = ok;
            if ok {
                valid_step += 1;
            }
        }
        let (reply, rx) = mpsc::channel();
        self.worker.send(Job::Step(Box::new(StepReq {
            embeds: step_e,
            step_len,
            valid_step,
            reply,
        })))?;
        let logits = rx
            .recv()
            .map_err(|_| DiarError::Runtime("diar worker dropped reply".into()))?
            .map_err(DiarError::Runtime)?;

        let chunk_e = &self.embed_queue[self.embed_head..self.embed_head + n_chunk * h];
        self.cache
            .update_chunk(chunk_e, &logits, &self.silence, n_chunk, &mask, 0);
        let out_mels = if lookahead > 0 {
            n_chunk * sub
        } else {
            valid_mels
        };
        let l0 = cached_len * sub * ns;
        let l1 = l0 + out_mels * ns;
        let probs: Vec<f32> = logits[l0..l1].iter().map(|&x| sigmoid(x)).collect();
        let start_frame = self.emitted_frames;
        self.emitted_frames += out_mels;
        Ok(DiarStep {
            start_frame,
            frames: out_mels,
            num_speakers: ns,
            frame_ms: FRAME_MS,
            probs,
        })
    }

    /// Feeds 16 kHz mono PCM and emits diarization chunks.
    pub fn push_pcm_16k(&mut self, pcm_16k: &[f32]) -> Result<Vec<DiarStep>, DiarError> {
        let new_mels = self.stream_mel.push(&self.mel_ext, pcm_16k);
        self.mel_queue.extend_from_slice(&new_mels);
        self.project_ready();
        let enc = &self.cfg.diar.encoder;
        let (sub, h) = (enc.subsampling as usize, enc.hidden as usize);
        let need = self.chunk_len + self.right_ctx;
        let mut steps = Vec::new();
        while (self.embed_queue.len() - self.embed_head) / h >= need {
            let step = self.run_embed_slice(need, need * sub, self.right_ctx)?;
            self.embed_head += self.chunk_len * h;
            steps.push(step);
        }
        self.compact_embeds(h);
        Ok(steps)
    }

    /// Flushes remaining buffered audio with zero look-ahead.
    pub fn flush(&mut self) -> Result<Vec<DiarStep>, DiarError> {
        let tail_mels = self.stream_mel.flush(&self.mel_ext);
        self.mel_queue.extend_from_slice(&tail_mels);
        self.project_ready();
        let enc = &self.cfg.diar.encoder;
        let (sub, n_mels, h) = (
            enc.subsampling as usize,
            self.mel_ext.n_mels(),
            enc.hidden as usize,
        );
        let need = self.chunk_len + self.right_ctx;
        let mel_per_chunk = need * sub;
        let mut steps = Vec::new();
        loop {
            let rem_embeds = (self.embed_queue.len() - self.embed_head) / h;
            let rem_tail = (self.mel_queue.len() - self.mel_head) / n_mels;
            if rem_embeds * sub + rem_tail <= mel_per_chunk {
                break;
            }
            let step = self.run_embed_slice(need, mel_per_chunk, self.right_ctx)?;
            self.embed_head += self.chunk_len * h;
            steps.push(step);
        }
        let rem_tail = (self.mel_queue.len() - self.mel_head) / n_mels;
        let rem_mels = ((self.embed_queue.len() - self.embed_head) / h) * sub + rem_tail;
        if rem_mels > 0 {
            if rem_tail > 0 {
                let mut pad = vec![0.0f32; sub * n_mels];
                pad[..rem_tail * n_mels].copy_from_slice(&self.mel_queue[self.mel_head..]);
                let last = project_packed(&pad, &self.pre_proj, 1, h, sub * n_mels);
                self.embed_queue.extend_from_slice(&last);
            }
            let rem_embeds = (self.embed_queue.len() - self.embed_head) / h;
            steps.push(self.run_embed_slice(rem_embeds, rem_mels, 0)?);
        }
        self.mel_queue.clear();
        self.mel_head = 0;
        self.embed_queue.clear();
        self.embed_head = 0;
        Ok(steps)
    }
}
