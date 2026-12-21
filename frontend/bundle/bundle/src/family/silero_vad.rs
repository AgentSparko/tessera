//! Silero VAD v5 (`silero_vad`) checkpoint adapter and multi-session runner.

use std::collections::HashMap;
use std::error::Error;
use std::path::Path;
use std::sync::{Arc, Mutex, mpsc};
use tessera_bundle_core::arch::{Arch, Spot, parse_keys};
use tessera_bundle_core::names::Rule;
use tessera_bundle_core::parts::{Cut, Part};
use tessera_bundle_core::{Overrides, pull};
use tessera_checkpoint::{Error as CpError, Offer, Slice, Stored};
use tessera_engine::Filed;
use tessera_engine::form::F32_FORM;
use tessera_engine::progress::Progress;
use tessera_engine::silero_vad::{Config, frame_pcm, program};
use tessera_engine::{Model, Recipe, Settings, Tensor};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

/// Adapts Silero VAD Conv1d kernels and LSTM names.
pub(crate) struct SileroVadOffer<'a> {
    inner: &'a dyn Offer,
    slices: Vec<Slice>,
    aliases: HashMap<String, String>,
    conv1d: HashMap<String, (usize, usize, usize)>,
}

fn is_enc_conv(name: &str) -> bool {
    name.starts_with("encoder.") && name.ends_with(".reparam_conv.weight")
}

impl<'a> SileroVadOffer<'a> {
    pub(crate) fn wrap(inner: &'a dyn Offer) -> Self {
        let mut slices = inner.slices();
        let mut aliases = HashMap::new();
        let mut conv1d = HashMap::new();
        let mut extra = Vec::new();
        for s in &mut slices {
            let name = s.name.as_str();
            if name == "stft.forward_basis_buffer"
                && let [oc, 1, ic] = *s.shape.as_slice()
            {
                let v = "stft.weight".to_string();
                aliases.insert(v.clone(), s.name.clone());
                extra.push(Slice {
                    name: v,
                    shape: vec![oc, ic],
                    stored: s.stored,
                });
            } else if is_enc_conv(name)
                && let [oc, ic, k] = *s.shape.as_slice()
            {
                s.shape = vec![oc, k * ic];
                s.stored = Stored::F32;
                conv1d.insert(s.name.clone(), (oc, ic, k));
            } else if name == "decoder.rnn.weight_ih" || name == "decoder.rnn.weight_hh" {
                let kind = &name["decoder.rnn.weight_".len()..];
                let v = format!("decoder.rnn.{kind}.weight");
                aliases.insert(v.clone(), s.name.clone());
                extra.push(Slice {
                    name: v,
                    shape: s.shape.clone(),
                    stored: s.stored,
                });
            } else if name == "decoder.decoder.2.weight"
                && let [oc, ic, 1] = *s.shape.as_slice()
            {
                s.shape = vec![oc, ic];
            }
        }
        slices.extend(extra);
        Self {
            inner,
            slices,
            aliases,
            conv1d,
        }
    }

    fn real_name<'b>(&'b self, name: &'b str) -> &'b str {
        self.aliases.get(name).map_or(name, String::as_str)
    }
}

impl Offer for SileroVadOffer<'_> {
    fn slices(&self) -> Vec<Slice> {
        self.slices.clone()
    }

    fn floats(&self, name: &str) -> std::result::Result<Vec<f32>, CpError> {
        if let Some(&(oc, ic, k)) = self.conv1d.get(name) {
            let raw = self.inner.floats(name)?;
            let mut out = vec![0.0f32; oc * k * ic];
            for o in 0..oc {
                for c in 0..ic {
                    for ki in 0..k {
                        out[(o * k + ki) * ic + c] = raw[(o * ic + c) * k + ki];
                    }
                }
            }
            return Ok(out);
        }
        self.inner.floats(self.real_name(name))
    }

    fn packed(&self, name: &str) -> std::result::Result<Vec<u8>, CpError> {
        if self.conv1d.contains_key(name) {
            let v = self.floats(name)?;
            let mut bytes = Vec::with_capacity(v.len() * 4);
            for f in v {
                bytes.extend_from_slice(&f.to_le_bytes());
            }
            return Ok(bytes);
        }
        self.inner.packed(self.real_name(name))
    }

    fn filed(&self, name: &str) -> Option<Arc<dyn Filed>> {
        if self.conv1d.contains_key(name) {
            return None;
        }
        self.inner.filed(self.real_name(name))
    }

    fn share_align(&self, name: &str) -> Option<[usize; 2]> {
        if self.conv1d.contains_key(name) {
            return None;
        }
        self.inner.share_align(self.real_name(name))
    }

    fn input_scale(&self, name: &str) -> Option<f32> {
        if self.conv1d.contains_key(name) {
            return None;
        }
        self.inner.input_scale(self.real_name(name))
    }
}

fn vad_rules() -> Vec<Rule> {
    let mut rules = Vec::new();
    let pairs = [
        ("stft", "stft"),
        ("enc0", "encoder.0.reparam_conv"),
        ("enc0_bias", "encoder.0.reparam_conv.bias"),
        ("enc1", "encoder.1.reparam_conv"),
        ("enc1_bias", "encoder.1.reparam_conv.bias"),
        ("enc2", "encoder.2.reparam_conv"),
        ("enc2_bias", "encoder.2.reparam_conv.bias"),
        ("enc3", "encoder.3.reparam_conv"),
        ("enc3_bias", "encoder.3.reparam_conv.bias"),
        ("rnn_ih", "decoder.rnn.ih"),
        ("rnn_hh", "decoder.rnn.hh"),
        ("rnn_bias_ih", "decoder.rnn.bias_ih"),
        ("rnn_bias_hh", "decoder.rnn.bias_hh"),
        ("head", "decoder.decoder.2"),
        ("head_bias", "decoder.decoder.2.bias"),
    ];
    for (lhs, rhs) in pairs {
        rules.push((lhs.into(), rhs.into()));
    }
    rules
}

fn part(_: &Arch, cut: &Cut) -> Result<Part> {
    let cfg = parse_keys(cut.json, Config::read)?;
    let dir = cut.dir.clone();
    let manifest = cut.manifest.map(str::to_string);
    let rules = vad_rules();
    Ok(Part::new(program(&cfg), move |g| {
        let base = tessera_bundle_core::offer(&dir, manifest.as_deref())?;
        let offer = SileroVadOffer::wrap(base.as_ref());
        pull(g, &offer, 0, &[&rules])
    }))
}

tessera_bundle_core::arch!(
    "silero_vad",
    [Spot::Class("SileroVad"), Spot::Type("silero_vad")],
    part: part,
);

/// Per-session rolling audio context and LSTM hidden state.
#[derive(Clone, Debug)]
pub struct SileroVadState {
    context: Vec<f32>,
    h: Vec<f32>,
    c: Vec<f32>,
}

impl SileroVadState {
    fn new(cfg: &Config) -> Self {
        Self {
            context: vec![0.0; cfg.context_samples as usize],
            h: vec![0.0; cfg.hidden as usize],
            c: vec![0.0; cfg.hidden as usize],
        }
    }

    /// Zeros rolling audio context and LSTM `(h, c)` state.
    pub fn reset(&mut self) {
        self.context.fill(0.0);
        self.h.fill(0.0);
        self.c.fill(0.0);
    }
}

type StepOut = (f32, Vec<f32>, Vec<f32>);

struct StepReq {
    frames: Vec<f32>,
    h: Vec<f32>,
    c: Vec<f32>,
    reply: mpsc::Sender<std::result::Result<StepOut, String>>,
}

/// Shared multi-session Silero VAD v5 worker runner.
pub struct SileroVad {
    jobs: Arc<Mutex<mpsc::Sender<StepReq>>>,
    cfg: Config,
    device: String,
}

impl SileroVad {
    /// Opens a `silero_vad` checkpoint directory on the selected backend.
    pub fn open(dir: &Path, settings: &Settings) -> std::result::Result<Self, String> {
        let cfg = Overrides::default()
            .config(dir, Config::read)
            .map_err(|e| e.to_string())?;
        let (tx, rx) = mpsc::channel::<StepReq>();
        let (ready_tx, ready_rx) = mpsc::channel::<std::result::Result<String, String>>();
        let dir_owned = dir.to_path_buf();
        let cfg_clone = cfg.clone();
        let settings_clone = settings.clone();
        std::thread::Builder::new()
            .name("tessera-silero-vad".into())
            .spawn(move || {
                let mut model = match open_model(&dir_owned, &cfg_clone, &settings_clone) {
                    Ok(m) => {
                        let _ = ready_tx.send(Ok(m.device()));
                        m
                    }
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                        return;
                    }
                };
                let nf = cfg_clone.stft_frames() as usize;
                let fl = cfg_clone.stft_filter as usize;
                let hid = cfg_clone.hidden as usize;
                while let Ok(req) = rx.recv() {
                    let res = model
                        .run(&[
                            Tensor::f32(vec![nf, fl], req.frames),
                            Tensor::f32(vec![1, hid], req.h),
                            Tensor::f32(vec![1, hid], req.c),
                        ])
                        .map_err(|e| e.to_string())
                        .and_then(|out| {
                            let p = out[0].floats().map_err(|e| e.to_string())?[0];
                            let h = out[1].floats().map_err(|e| e.to_string())?.to_vec();
                            let c = out[2].floats().map_err(|e| e.to_string())?.to_vec();
                            Ok((p, h, c))
                        });
                    let _ = req.reply.send(res);
                }
            })
            .map_err(|e| format!("spawn silero vad worker: {e}"))?;

        let device = ready_rx
            .recv()
            .map_err(|_| "silero vad worker exited before loading".to_string())??;
        Ok(Self {
            jobs: Arc::new(Mutex::new(tx)),
            cfg,
            device,
        })
    }

    /// Number of 16 kHz PCM samples required per `step` (`512`).
    pub fn frame_samples(&self) -> usize {
        self.cfg.window_samples as usize
    }

    /// Backend device label for the loaded VAD model.
    pub fn device(&self) -> &str {
        &self.device
    }

    /// Allocates a fresh zeroed per-session VAD state.
    pub fn new_state(&self) -> SileroVadState {
        SileroVadState::new(&self.cfg)
    }

    /// Runs one `512`-sample chunk and returns speech probability.
    pub fn step(
        &self,
        state: &mut SileroVadState,
        pcm_512: &[f32],
    ) -> std::result::Result<f32, String> {
        let win = self.cfg.window_samples as usize;
        if pcm_512.len() != win {
            return Err(format!(
                "silero_vad: expected {win} samples, got {}",
                pcm_512.len()
            ));
        }
        let frames = frame_pcm(&self.cfg, &state.context, pcm_512);
        let ctx = self.cfg.context_samples as usize;
        state.context.copy_from_slice(&pcm_512[win - ctx..]);
        let (reply, rx) = mpsc::channel();
        let req = StepReq {
            frames,
            h: std::mem::take(&mut state.h),
            c: std::mem::take(&mut state.c),
            reply,
        };
        self.jobs
            .lock()
            .map_err(|_| "silero vad worker poisoned".to_string())?
            .send(req)
            .map_err(|_| "silero vad worker stopped".to_string())?;
        let (prob, h, c) = rx
            .recv()
            .map_err(|_| "silero vad worker dropped reply".to_string())??;
        state.h = h;
        state.c = c;
        Ok(prob)
    }
}

fn open_model(dir: &Path, cfg: &Config, settings: &Settings) -> std::result::Result<Model, String> {
    let base = tessera_bundle_core::offer(dir, None).map_err(|e| e.to_string())?;
    let offer = SileroVadOffer::wrap(base.as_ref());
    let graph = program(cfg);
    let rules = vad_rules();
    let (weights, pins) = pull(&graph, &offer, 0, &[&rules]).map_err(|e| e.to_string())?;
    let recipe = Recipe {
        pins: pins.activations(F32_FORM).kept(F32_FORM),
        ..Recipe::default()
    };
    Model::open_loaded(graph, &recipe, settings, &weights, &Progress::default())
        .map_err(|e| e.to_string())
}
