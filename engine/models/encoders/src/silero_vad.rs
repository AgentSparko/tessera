//! Portable Silero VAD v5 (16 kHz) voice activity detection graph.

use tessera_models_core::keys::Keys;
use tessera_models_core::shared::{Dense, affine, port};
use tessera_trace::DimName::Hidden;
use tessera_trace::{
    Act, DType, Dim, DimExpr, DimName, EntryKind, Graph, Linear, Model, Role, Tensor, Vector,
    Weights, declare,
};

/// Sample rate in Hz for Silero VAD v5.
pub const SAMPLE_RATE: u32 = 16_000;
/// PCM samples per streaming VAD step (`32 ms`).
pub const WINDOW_SAMPLES: usize = 512;
/// Rolling history samples prepended before each chunk.
pub const CONTEXT_SAMPLES: usize = 64;
/// STFT frame width in samples.
pub const STFT_FILTER: usize = 256;
const STFT_HOP: usize = 128;
/// Overlapping STFT frames per `512`-sample step.
pub const STFT_FRAMES: usize = 4;
/// LSTM hidden width.
pub const HIDDEN_SIZE: usize = 128;

const STFT_LEN: DimName = DimName::named("StftLen");
const STFT_BASIS: DimName = DimName::named("StftBasis");
const STFT_BINS: DimName = DimName::named("StftBins");
const T_FRAMES: DimName = DimName::named("VadFrames");
const C0_IN: DimName = DimName::named("VadC0In");
const C0_OUT: DimName = DimName::named("VadC0Out");
const C1_IN: DimName = DimName::named("VadC1In");
const C1_OUT: DimName = DimName::named("VadC1Out");
const C2_IN: DimName = DimName::named("VadC2In");
const C2_OUT: DimName = DimName::named("VadC2Out");
const C3_IN: DimName = DimName::named("VadC3In");
const C3_OUT: DimName = DimName::named("VadC3Out");
const GATES: DimName = DimName::named("VadGates");

/// Model configuration for Silero VAD v5.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Config {
    pub sample_rate: u64,
    pub window_samples: u64,
    pub context_samples: u64,
    pub stft_filter: u64,
    pub stft_hop: u64,
    pub enc_channels: [u64; 4],
    pub enc_kernel: u64,
    pub hidden: u64,
}

impl Config {
    /// Standard 16 kHz Silero VAD v5.1.2 hyperparameters.
    pub fn release() -> Self {
        Self {
            sample_rate: u64::from(SAMPLE_RATE),
            window_samples: WINDOW_SAMPLES as u64,
            context_samples: CONTEXT_SAMPLES as u64,
            stft_filter: STFT_FILTER as u64,
            stft_hop: STFT_HOP as u64,
            enc_channels: [128, 64, 64, 128],
            enc_kernel: 3,
            hidden: HIDDEN_SIZE as u64,
        }
    }

    /// Reads hyperparameters from a `silero_vad` `config.json`.
    pub fn read(keys: &mut Keys) -> Self {
        let def = Self::release();
        let ch: Vec<u64> = keys.or(&["encoder_channels"], def.enc_channels.to_vec());
        if ch.len() != 4 {
            keys.misfit("encoder_channels", format!("expected 4, got {}", ch.len()));
        }
        let enc_channels = [
            ch.first().copied().unwrap_or(def.enc_channels[0]),
            ch.get(1).copied().unwrap_or(def.enc_channels[1]),
            ch.get(2).copied().unwrap_or(def.enc_channels[2]),
            ch.get(3).copied().unwrap_or(def.enc_channels[3]),
        ];
        let cfg = Self {
            sample_rate: keys.or(&["sample_rate"], def.sample_rate),
            window_samples: keys.or(&["window_size_samples"], def.window_samples),
            context_samples: keys.or(&["context_size_samples"], def.context_samples),
            stft_filter: keys.or(&["stft_filter_length"], def.stft_filter),
            stft_hop: keys.or(&["stft_hop_length"], def.stft_hop),
            enc_channels,
            enc_kernel: keys.or(&["encoder_kernel_size"], def.enc_kernel),
            hidden: keys.or(&["hidden_size"], def.hidden),
        };
        if cfg.stft_hop == 0 {
            keys.misfit("stft_hop_length", "must be nonzero");
        }
        if cfg.stft_filter == 0 || cfg.stft_frames() == 0 {
            keys.misfit("stft_filter_length", "must fit the padded input");
        }
        if cfg.context_samples > 0 && cfg.window_samples == 0 {
            keys.misfit("window_size_samples", "must be nonzero with context");
        }
        cfg
    }

    /// Frequency bins produced by the STFT basis (`filter / 2 + 1`).
    pub fn stft_bins(&self) -> u64 {
        self.stft_filter / 2 + 1
    }

    /// Number of overlapping STFT frames per chunk.
    pub fn stft_frames(&self) -> u64 {
        let total = self
            .context_samples
            .checked_add(self.window_samples)
            .and_then(|n| n.checked_add(self.context_samples));
        match (total, self.stft_filter, self.stft_hop) {
            (Some(total), filter, hop) if filter > 0 && hop > 0 && filter <= total => {
                (total - filter) / hop + 1
            }
            _ => 0,
        }
    }

    fn dims(&self) -> Vec<Dim> {
        let bins = self.stft_bins();
        let k = self.enc_kernel;
        let [c0, c1, c2, c3] = self.enc_channels;
        vec![
            Dim::fixed(STFT_LEN, self.stft_filter),
            Dim::fixed(STFT_BASIS, 2 * bins),
            Dim::fixed(STFT_BINS, bins),
            Dim::fixed(T_FRAMES, self.stft_frames()),
            Dim::fixed(C0_IN, k * bins),
            Dim::fixed(C0_OUT, c0),
            Dim::fixed(C1_IN, k * c0),
            Dim::fixed(C1_OUT, c1),
            Dim::fixed(C2_IN, k * c1),
            Dim::fixed(C2_OUT, c2),
            Dim::fixed(C3_IN, k * c2),
            Dim::fixed(C3_OUT, c3),
            Dim::fixed(Hidden, self.hidden),
            Dim::fixed(GATES, 4 * self.hidden),
        ]
    }
}

/// Frames `context` and `pcm` into `[4, 256]` STFT windows.
pub fn frame_pcm(c: &Config, context: &[f32], pcm: &[f32]) -> Vec<f32> {
    let (Ok(ctx), Ok(win), Ok(filt), Ok(hop)) = (
        usize::try_from(c.context_samples),
        usize::try_from(c.window_samples),
        usize::try_from(c.stft_filter),
        usize::try_from(c.stft_hop),
    ) else {
        return Vec::new();
    };
    let frames = c.stft_frames();
    if frames == 0 || filt == 0 || hop == 0 {
        return Vec::new();
    }
    if ctx > 0 && win == 0 {
        return Vec::new();
    }
    let Ok(frames) = usize::try_from(frames) else {
        return Vec::new();
    };
    let Some(n) = ctx.checked_add(win) else {
        return Vec::new();
    };
    let Some(cap) = n.checked_add(ctx) else {
        return Vec::new();
    };
    if context.len() < ctx || pcm.len() < win {
        return Vec::new();
    }
    let mut buf = Vec::new();
    if buf.try_reserve_exact(cap).is_err() {
        return Vec::new();
    }
    buf.extend_from_slice(&context[..ctx]);
    buf.extend_from_slice(&pcm[..win]);
    // Matches PyTorch ReflectionPad1d((0, ctx)): mirrors excluding endpoint.
    for i in 0..ctx {
        let Some(idx) = i.checked_add(2).and_then(|v| n.checked_sub(v)) else {
            return Vec::new();
        };
        let Some(&v) = buf.get(idx) else {
            return Vec::new();
        };
        buf.push(v);
    }
    let Some(out_cap) = frames.checked_mul(filt) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    if out.try_reserve_exact(out_cap).is_err() {
        return Vec::new();
    }
    for t in 0..frames {
        let Some(start) = t.checked_mul(hop) else {
            return Vec::new();
        };
        let Some(end) = start.checked_add(filt) else {
            return Vec::new();
        };
        let Some(slice) = buf.get(start..end) else {
            return Vec::new();
        };
        out.extend_from_slice(slice);
    }
    out
}

fn stack_rows(a: &Tensor, b: &Tensor, r1: u64, r2: u64, w: DimName) -> Tensor {
    let fa = a.reshape(vec![1u64.into(), DimExpr::from(r1) * DimExpr::from(w)]);
    let fb = b.reshape(vec![1u64.into(), DimExpr::from(r2) * DimExpr::from(w)]);
    fa.concat(&fb)
        .reshape(vec![DimExpr::from(r1 + r2), DimExpr::from(w)])
}

#[derive(Weights)]
struct SileroWeights {
    #[shape(STFT_LEN, STFT_BASIS)]
    stft: Linear,
    #[shape(C0_IN, C0_OUT)]
    enc0: Linear,
    #[shape(C0_OUT)]
    enc0_bias: Vector,
    #[shape(C1_IN, C1_OUT)]
    enc1: Linear,
    #[shape(C1_OUT)]
    enc1_bias: Vector,
    #[shape(C2_IN, C2_OUT)]
    enc2: Linear,
    #[shape(C2_OUT)]
    enc2_bias: Vector,
    #[shape(C3_IN, C3_OUT)]
    enc3: Linear,
    #[shape(C3_OUT)]
    enc3_bias: Vector,
    #[shape(C3_OUT, GATES)]
    rnn_ih: Linear,
    #[shape(Hidden, GATES)]
    rnn_hh: Linear,
    #[shape(GATES)]
    rnn_bias_ih: Vector,
    #[shape(GATES)]
    rnn_bias_hh: Vector,
    #[shape(Hidden, 1)]
    head: Linear,
    #[shape(1)]
    head_bias: Vector,
}

/// Forward graph over `[4, 256]` STFT frames and LSTM state.
pub fn program(c: &Config) -> Graph {
    let m = Model::new(c.dims());
    let w: SileroWeights = declare(&m);
    let [c1, c2]: [DimExpr; 2] = [1u64.into(), 2u64.into()];
    let [frames, h_in, c_in] = m.entry(
        EntryKind::Forward,
        [
            port(Role::Visual, [T_FRAMES, STFT_LEN], DType::F32),
            port(Role::Visual, vec![c1.clone(), Hidden.into()], DType::F32),
            port(Role::Visual, vec![c1.clone(), Hidden.into()], DType::F32),
        ],
    );

    // STFT magnitude via rms([r, i]) * [r, i] mean * sqrt(2).
    let ri = w
        .stft
        .apply(&frames)
        .reshape(vec![T_FRAMES.into(), c2, STFT_BINS.into()])
        .permute(&[0, 2, 1]);
    let mag = ri
        .rms(1e-20)
        .mul(&ri)
        .mean(2)
        .scale(std::f32::consts::SQRT_2);

    // Stage 0: Conv1d(129 -> 128, k=3, s=1, pad=1) + ReLU.
    let z0 = mag.slice(0, 0, 1).scale(0.0);
    let l0 = stack_rows(&z0, &mag.slice(0, 0, 3), 1, 3, STFT_BINS);
    let r0 = stack_rows(&mag.slice(0, 1, 3), &z0, 3, 1, STFT_BINS);
    let h0 = affine(&l0.concat(&mag).concat(&r0), &w.enc0, &w.enc0_bias).act(Act::Relu);

    // Stage 1: Conv1d(128 -> 64, k=3, s=2, pad=1) + ReLU.
    let z1 = h0.slice(0, 0, 1).scale(0.0);
    let l1 = stack_rows(&z1, &h0.slice(0, 1, 1), 1, 1, C0_OUT);
    let m1 = stack_rows(&h0.slice(0, 0, 1), &h0.slice(0, 2, 1), 1, 1, C0_OUT);
    let r1 = stack_rows(&h0.slice(0, 1, 1), &h0.slice(0, 3, 1), 1, 1, C0_OUT);
    let h1 = affine(&l1.concat(&m1).concat(&r1), &w.enc1, &w.enc1_bias).act(Act::Relu);

    // Stage 2: Conv1d(64 -> 64, k=3, s=2, pad=1) + ReLU.
    let z2 = h1.slice(0, 0, 1).scale(0.0);
    let w2 = z2.concat(&h1.slice(0, 0, 1)).concat(&h1.slice(0, 1, 1));
    let h2 = affine(&w2, &w.enc2, &w.enc2_bias).act(Act::Relu);

    // Stage 3: Conv1d(64 -> 128, k=3, s=1, pad=1) + ReLU.
    let z3 = h2.scale(0.0);
    let w3 = z3.concat(&h2).concat(&z3);
    let h3 = affine(&w3, &w.enc3, &w.enc3_bias).act(Act::Relu);

    // 1-layer LSTMCell (PyTorch i, f, g, o gate order).
    let gates = w
        .rnn_ih
        .apply(&h3)
        .add(&w.rnn_hh.apply(&h_in))
        .add_vector(&w.rnn_bias_ih)
        .add_vector(&w.rnn_bias_hh);
    let dh = c.hidden;
    let ig = gates.slice(1, 0, dh).act(Act::Sigmoid);
    let fg = gates.slice(1, dh, dh).act(Act::Sigmoid);
    let gg = gates.slice(1, 2 * dh, dh).act(Act::Tanh);
    let og = gates.slice(1, 3 * dh, dh).act(Act::Sigmoid);
    let c_out = fg.mul(&c_in).add(&ig.mul(&gg));
    let h_out = og.mul(&c_out.act(Act::Tanh));

    let prob = affine(&h_out.act(Act::Relu), &w.head, &w.head_bias).act(Act::Sigmoid);
    m.finish([
        (Role::Logits, &prob),
        (Role::Visual, &h_out),
        (Role::Visual, &c_out),
    ])
}

tessera_models_core::model_preset!(
    "silero_vad",
    small: || program(&Config::release()),
    forward: |_| program(&Config::release()),
);
