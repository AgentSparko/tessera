//! Server VAD turn management with pluggable neural or energy detectors.

use crate::audio::TARGET_RATE;
use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;
use tessera_tasks::Error;
use tessera_tasks::api::VadDetector;

const ENERGY_FRAME_SAMPLES: usize = (TARGET_RATE as usize * 20) / 1000;
/// Silence before a stop becomes tentative and can be scored.
const TENTATIVE_MS: u64 = 80;
/// Silence bounds for scored turns.
const SEMANTIC_MIN_MS: f32 = 150.0;
const SEMANTIC_MAX_MS: f32 = 600.0;
/// Window of the noise floor estimate.
const FLOOR_MS: u64 = 2000;
/// Speech continues above the scaled floor plus margin.
const HOLD_GAIN: f32 = 1.8;
const HOLD_MARGIN: f32 = 0.05;
/// Limit hysteresis below the start threshold.
const HOLD_DROP: f32 = 0.3;
const HOLD_MIN: f32 = 0.05;

/// High bits identify the pause. Zero milliseconds selects fallback.
fn pack(epoch: u32, ms: u32) -> u64 {
    (u64::from(epoch) << 32) | u64::from(ms)
}

fn unpack(word: u64) -> (u32, u32) {
    ((word >> 32) as u32, word as u32)
}

fn publish(shared: &AtomicU64, epoch: u32, ms: u32) {
    let set = |cur: u64| (unpack(cur).0 == epoch).then(|| pack(epoch, ms));
    let _ = shared.try_update(Ordering::AcqRel, Ordering::Acquire, set);
}

/// Higher confidence shortens the wait.
pub(crate) fn decide(shared: &AtomicU64, epoch: u32, probability: f32) {
    if !probability.is_finite() {
        return revert(shared, epoch);
    }
    let span = SEMANTIC_MAX_MS - SEMANTIC_MIN_MS;
    let ms = SEMANTIC_MAX_MS - probability.clamp(0.0, 1.0) * span;
    publish(shared, epoch, ms.round() as u32);
}

/// Invalidate a score after a changed transcript.
pub(crate) fn revert(shared: &AtomicU64, epoch: u32) {
    publish(shared, epoch, 0);
}

/// Minimum probability over a sliding window of frames.
#[derive(Default)]
struct Floor {
    frames: u64,
    window: VecDeque<(u64, f32)>,
}

impl Floor {
    fn push(&mut self, span: u64, prob: f32) -> f32 {
        while self.window.back().is_some_and(|&(_, p)| p >= prob) {
            self.window.pop_back();
        }
        self.window.push_back((self.frames, prob));
        while self
            .window
            .front()
            .is_some_and(|&(n, _)| n + span <= self.frames)
        {
            self.window.pop_front();
        }
        self.frames += 1;
        self.window[0].1
    }

    fn clear(&mut self) {
        self.window.clear();
    }
}

/// Probability that keeps a turn open once speech started.
fn hold_level(threshold: f32, floor: f32) -> f32 {
    let lowest = (threshold - HOLD_DROP).max(HOLD_MIN);
    (floor * HOLD_GAIN + HOLD_MARGIN).max(lowest).min(threshold)
}

/// Zero-weight RMS energy fallback detector for offline and test sessions.
pub(crate) struct EnergyVad;

impl VadDetector for EnergyVad {
    fn frame_samples(&self) -> usize {
        ENERGY_FRAME_SAMPLES
    }

    fn step(&mut self, pcm_16k: &[f32]) -> Result<f32, Error> {
        let rms = frame_rms(pcm_16k);
        Ok((rms / 0.08).sqrt().clamp(0.0, 1.0))
    }

    fn reset(&mut self) {}
}

/// OpenAI Realtime `server_vad` parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ServerVad {
    pub threshold: f32,
    pub prefix_padding_ms: u32,
    pub silence_duration_ms: u32,
}

impl Default for ServerVad {
    fn default() -> Self {
        Self {
            threshold: 0.5,
            prefix_padding_ms: 300,
            silence_duration_ms: 500,
        }
    }
}

impl ServerVad {
    pub fn validate(self) -> Result<Self, &'static str> {
        if !self.threshold.is_finite() || !(0.0..=1.0).contains(&self.threshold) {
            return Err("turn_detection.threshold must be in 0.0..=1.0");
        }
        if self.prefix_padding_ms > 5_000 {
            return Err("turn_detection.prefix_padding_ms must be <= 5000");
        }
        if self.silence_duration_ms == 0 || self.silence_duration_ms > 30_000 {
            return Err("turn_detection.silence_duration_ms must be in 1..=30000");
        }
        Ok(self)
    }
}

/// Server clock marks of one VAD turn.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct TurnMarks {
    /// Arrival of the append that held the last voiced frame.
    pub last_voiced: Instant,
    /// End of the last voiced frame on the audio timeline.
    pub last_voiced_ms: u64,
    /// When the stop was decided, after the silence window.
    pub endpoint: Instant,
}

/// Ordered turn events produced by [`TurnManager`] per appended chunk.
#[derive(Debug, PartialEq)]
pub(crate) enum VadAction {
    SpeechStarted {
        audio_start_ms: u64,
        prefix: Vec<f32>,
    },
    Audio(Vec<f32>),
    SpeechStopped {
        audio_end_ms: u64,
        marks: TurnMarks,
    },
    /// Score this pause with [`decide`].
    Tentative {
        epoch: u32,
    },
    /// Speech resumed before the stop.
    Reopened,
}

/// Tracks audio timeline and optional server VAD turn boundaries.
pub(crate) struct TurnManager {
    vad: Option<ServerVad>,
    detector: Box<dyn VadDetector>,
    pending: Vec<f32>,
    prefix: VecDeque<f32>,
    total_samples: u64,
    in_speech: bool,
    silence_ms: u64,
    last_voiced: Instant,
    last_voiced_ms: u64,
    semantic: bool,
    fixed_silence: bool,
    floor: Floor,
    tentative: bool,
    epoch: u32,
    shared: Arc<AtomicU64>,
}

impl TurnManager {
    pub fn new(vad: Option<ServerVad>, detector: Box<dyn VadDetector>) -> Self {
        Self {
            vad,
            detector,
            pending: Vec::new(),
            prefix: VecDeque::new(),
            total_samples: 0,
            in_speech: false,
            silence_ms: 0,
            last_voiced: Instant::now(),
            last_voiced_ms: 0,
            semantic: false,
            fixed_silence: false,
            floor: Floor::default(),
            tentative: false,
            epoch: 1,
            shared: Arc::new(AtomicU64::new(pack(1, 0))),
        }
    }

    /// Share pause decisions and track the noise floor.
    pub fn semantic(&mut self, enable: bool) -> Arc<AtomicU64> {
        self.close_tentative();
        self.floor.clear();
        self.semantic = enable;
        self.shared.clone()
    }

    /// Reject late scores.
    fn close_tentative(&mut self) {
        if self.tentative {
            self.tentative = false;
            self.epoch = self.epoch.wrapping_add(1);
            self.shared.store(pack(self.epoch, 0), Ordering::Release);
        }
    }

    fn stop_ms(&self, cfg: ServerVad) -> u64 {
        if self.tentative {
            let (epoch, ms) = unpack(self.shared.load(Ordering::Acquire));
            if epoch == self.epoch && ms > 0 {
                return u64::from(ms);
            }
        }
        u64::from(cfg.silence_duration_ms)
    }

    pub fn vad(&self) -> Option<ServerVad> {
        self.vad
    }

    pub fn in_speech(&self) -> bool {
        self.in_speech
    }

    pub fn set_vad(&mut self, vad: Option<ServerVad>) {
        self.vad = vad;
        if vad.is_none() {
            self.fixed_silence = false;
        }
        self.reset_state();
    }

    /// Use the requested silence window while tracking quiet speech.
    pub fn fix_silence(&mut self) {
        self.fixed_silence = true;
    }

    pub fn reset_state(&mut self) {
        self.pending.clear();
        self.prefix.clear();
        self.in_speech = false;
        self.silence_ms = 0;
        self.close_tentative();
        self.floor.clear();
        self.detector.reset();
    }

    pub fn reset_all(&mut self) {
        self.reset_state();
        self.total_samples = 0;
    }

    fn samples_to_ms(samples: u64) -> u64 {
        (samples * 1000) / u64::from(TARGET_RATE)
    }

    /// Consumes 16 kHz mono samples and emits ordered VAD actions.
    pub fn push(&mut self, pcm_16k: &[f32]) -> Result<Vec<VadAction>, Error> {
        let Some(cfg) = self.vad else {
            self.total_samples += pcm_16k.len() as u64;
            if pcm_16k.is_empty() {
                return Ok(Vec::new());
            }
            return Ok(vec![VadAction::Audio(pcm_16k.to_vec())]);
        };
        let arrived = Instant::now();
        self.pending.extend_from_slice(pcm_16k);
        let mut actions = Vec::new();
        let frame_samples = self.detector.frame_samples().max(1);
        let frame_ms = Self::samples_to_ms(frame_samples as u64).max(1);
        let max_prefix = (TARGET_RATE as usize * cfg.prefix_padding_ms as usize) / 1000;
        let semantic = self.semantic;
        let floor_span = (FLOOR_MS / frame_ms).max(1);
        let mut consumed = 0usize;
        while self.pending.len() - consumed >= frame_samples {
            let frame = &self.pending[consumed..consumed + frame_samples];
            consumed += frame_samples;
            let frame_start = self.total_samples;
            self.total_samples += frame_samples as u64;
            let prob = self.detector.step(frame)?;
            let mut bar = cfg.threshold;
            if semantic {
                let floor = self.floor.push(floor_span, prob);
                if self.in_speech {
                    bar = hold_level(cfg.threshold, floor);
                }
            }
            let voiced = prob > 0.0 && prob >= bar;
            if voiced {
                self.last_voiced = arrived;
                self.last_voiced_ms = Self::samples_to_ms(self.total_samples);
            }
            if !self.in_speech {
                if voiced {
                    self.in_speech = true;
                    self.silence_ms = 0;
                    let prefix_samples = self.prefix.len() as u64;
                    let start_samples = frame_start.saturating_sub(prefix_samples);
                    let mut prefix: Vec<f32> = self.prefix.drain(..).collect();
                    prefix.extend_from_slice(frame);
                    actions.push(VadAction::SpeechStarted {
                        audio_start_ms: Self::samples_to_ms(start_samples),
                        prefix,
                    });
                } else if max_prefix > 0 {
                    self.prefix.extend(frame.iter().copied());
                    while self.prefix.len() > max_prefix {
                        self.prefix.pop_front();
                    }
                }
                continue;
            }
            let audio = frame.to_vec();
            if voiced && self.tentative {
                self.close_tentative();
                actions.push(VadAction::Reopened);
            }
            actions.push(VadAction::Audio(audio));
            if voiced {
                self.silence_ms = 0;
            } else {
                self.silence_ms += frame_ms;
                if semantic
                    && !self.fixed_silence
                    && !self.tentative
                    && self.silence_ms >= TENTATIVE_MS
                {
                    self.tentative = true;
                    self.shared.store(pack(self.epoch, 0), Ordering::Release);
                    actions.push(VadAction::Tentative { epoch: self.epoch });
                }
                if self.silence_ms >= self.stop_ms(cfg) {
                    self.in_speech = false;
                    self.silence_ms = 0;
                    self.close_tentative();
                    self.floor.clear();
                    self.detector.reset();
                    actions.push(VadAction::SpeechStopped {
                        audio_end_ms: Self::samples_to_ms(self.total_samples),
                        marks: TurnMarks {
                            last_voiced: self.last_voiced,
                            last_voiced_ms: self.last_voiced_ms,
                            endpoint: Instant::now(),
                        },
                    });
                }
            }
        }
        if consumed > 0 {
            self.pending.drain(..consumed);
        }
        Ok(actions)
    }
}

fn frame_rms(frame: &[f32]) -> f32 {
    if frame.is_empty() {
        return 0.0;
    }
    let sum: f32 = frame.iter().map(|&x| x * x).sum();
    (sum / frame.len() as f32).sqrt()
}
