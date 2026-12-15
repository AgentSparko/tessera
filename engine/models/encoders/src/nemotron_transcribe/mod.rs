//! Nemotron-3.5-Transcribe ASR, Sortformer diarizer, projector, and CTC encoders.

pub mod align;
pub mod cache;
pub mod dsp;

use serde_json::json;
use tessera_models_core::keys::{At, Keys};
use tessera_models_core::shared::{
    Affine, Dense, Ln, NOPE, ROPE, affine, layer_norm, packed_block, port,
};
use tessera_trace::DimName::*;
use tessera_trace::hf::*;
use tessera_trace::{
    Act, DType, Dim, DimExpr, DimName, EntryKind, Graph, Linear, Model, Norm, Pairs, Role, Tensor,
    Vector, Weights, declare,
};

/// Encoder frames in one launch.
pub const FRAMES: DimName = DimName::named("Frames");

const SUB_IN: DimName = DimName::named("SubIn");
const QKV_DIM: DimName = DimName::named("QkvDim");
pub(crate) const HEAD_HID: DimName = DimName::named("HeadHid");
pub(crate) const SUBPIXEL_IN: DimName = DimName::named("SubpixelIn");
pub(crate) const SUBPIXEL_OUT: DimName = DimName::named("SubpixelOut");
pub(crate) const SPEAKERS: DimName = DimName::named("Speakers");
const OUT_DIM: DimName = DimName::named("OutDim");
const UP_DIM: DimName = DimName::named("UpDim");
const CTC_VOCAB: DimName = DimName::named("CtcVocab");

fn read_rope(k: &mut Keys, at: &At, default_frac: f32) -> (f32, f32) {
    let rp = at.under(ROPE_PARAMETERS);
    let theta = k.read_or(&rp, ROPE_THETA, 10_000.0);
    let frac = k.read_or(&rp, "partial_rotary_factor", default_frac);
    (theta, frac)
}

pub(crate) fn rotary_dims(head_dim: u64, frac: f32) -> Option<(u64, u64)> {
    let rot = ((head_dim as f32) * frac).round() as u64;
    assert!(rot > 0 && rot <= head_dim && rot.is_multiple_of(2));
    (rot < head_dim).then_some((rot, head_dim - rot))
}

/// Configuration for the 32-layer RoPE QK-norm ASR encoder.
#[derive(Clone, Debug, PartialEq)]
pub struct AsrConfig {
    pub hidden: u64,
    pub layers: u64,
    pub heads: u64,
    pub ffn: u64,
    pub mel_bins: u64,
    pub subsampling: u64,
    pub rope_theta: f32,
    pub rotary_fraction: f32,
    pub eps: f32,
    pub max_frames: u64,
}

impl AsrConfig {
    /// Parses `audio_config.asr_config` from `config.json`.
    pub fn read(k: &mut Keys, max_frames: u64) -> Self {
        let at = At::top().child("audio_config").child("asr_config");
        Self::read_at(k, &at, 0.5, max_frames)
    }

    pub(crate) fn read_at(k: &mut Keys, at: &At, default_frac: f32, max_frames: u64) -> Self {
        k.fix(at, HIDDEN_ACT.name, json!("gelu"));
        let (rope_theta, rotary_fraction) = read_rope(k, at, default_frac);
        Self {
            hidden: k.read(at, HIDDEN),
            layers: k.read(at, LAYERS),
            heads: k.read(at, HEADS),
            ffn: k.read(at, FFN),
            mel_bins: k.read_or(at, "num_mel_bins", 128),
            subsampling: k.read_or(at, "subsampling_factor", 8),
            rope_theta,
            rotary_fraction,
            eps: 1e-5,
            max_frames,
        }
    }

    pub fn release(max_frames: u64) -> Self {
        Self {
            hidden: 1280,
            layers: 32,
            heads: 10,
            ffn: 5120,
            mel_bins: 128,
            subsampling: 8,
            rope_theta: 10_000.0,
            rotary_fraction: 0.5,
            eps: 1e-5,
            max_frames,
        }
    }

    pub fn small() -> Self {
        let mut c = Self::release(16);
        (
            c.hidden,
            c.layers,
            c.heads,
            c.ffn,
            c.mel_bins,
            c.subsampling,
        ) = (32, 2, 4, 64, 8, 4);
        c
    }

    pub fn head_dim(&self) -> u64 {
        self.hidden / self.heads
    }

    fn dims_with(&self, extra: &[(DimName, u64)]) -> Vec<Dim> {
        encoder_dims(
            self.max_frames,
            [self.hidden, self.ffn, self.heads, self.layers],
            self.rotary_fraction,
            extra,
        )
    }

    pub fn dims(&self) -> Vec<Dim> {
        self.dims_with(&[(SUB_IN, self.subsampling * self.mel_bins)])
    }
}

fn encoder_dims(
    max_frames: u64,
    [hidden, ffn, heads, layers]: [u64; 4],
    rotary_fraction: f32,
    extra: &[(DimName, u64)],
) -> Vec<Dim> {
    let hd = hidden / heads;
    assert!(hidden.is_multiple_of(heads) && hd.is_multiple_of(4));
    let mut out = vec![
        Dim::bounded(FRAMES, max_frames),
        Dim::fixed(Hidden, hidden),
        Dim::fixed(Ffn, ffn),
        Dim::fixed(Heads, heads),
        Dim::fixed(HeadDim, hd),
        Dim::fixed(Layers, layers),
        Dim::fixed(QKV_DIM, 3 * hidden),
    ];
    for &(name, val) in extra {
        out.push(Dim::fixed(name, val));
    }
    if let Some((r, n)) = rotary_dims(hd, rotary_fraction) {
        out.push(Dim::fixed(ROPE, r));
        out.push(Dim::fixed(NOPE, n));
    }
    out
}

/// Streaming speaker cache settings for Sortformer diarization.
#[derive(Clone, Debug, PartialEq)]
pub struct CacheConfig {
    pub chunk_length: u64,
    pub chunk_left: u64,
    pub chunk_right: u64,
    pub fifo_length: u64,
    pub update_period: u64,
    pub cache_length: u64,
    pub silence_frames: u64,
    pub score_threshold: f32,
    pub latest_boost: f32,
    pub min_pos_rate: f32,
    pub strong_rate: f32,
    pub weak_rate: f32,
}

impl CacheConfig {
    /// Parses offline and streaming Sortformer chunking parameters.
    pub fn read(k: &mut Keys, diar: &At) -> Self {
        Self::read_with(k, diar, [500, 50, 50, 40, 300, 188])
    }

    pub(crate) fn read_with(k: &mut Keys, diar: &At, defs: [u64; 6]) -> Self {
        let st = diar.child("streaming_config");
        let [clen, left, right, fifo, period, cache_len] = defs;
        Self {
            chunk_length: k.read_or(diar, "chunk_length", clen),
            chunk_left: k.read_or(diar, "chunk_left_context", left),
            chunk_right: k.read_or(diar, "chunk_right_context", right),
            fifo_length: k.read_or(diar, "fifo_length", fifo),
            update_period: k.read_or(diar, "speaker_cache_update_period", period),
            cache_length: k.read_or(&st, "speaker_cache_length", cache_len),
            silence_frames: k.read_or(&st, "speaker_cache_silence_frames_per_speaker", 1),
            score_threshold: k.read_or(&st, "prediction_score_threshold", 0.25),
            latest_boost: k.read_or(&st, "latest_frames_score_boost", 0.05),
            min_pos_rate: k.read_or(&st, "min_positive_scores_rate", 0.5),
            strong_rate: k.read_or(&st, "strong_boost_rate", 0.75),
            weak_rate: k.read_or(&st, "weak_boost_rate", 1.5),
        }
    }

    pub fn release() -> Self {
        Self {
            chunk_length: 500,
            chunk_left: 50,
            chunk_right: 50,
            fifo_length: 40,
            update_period: 300,
            cache_length: 188,
            silence_frames: 1,
            score_threshold: 0.25,
            latest_boost: 0.05,
            min_pos_rate: 0.5,
            strong_rate: 0.75,
            weak_rate: 1.5,
        }
    }
}

/// Configuration for the 31-layer Sortformer diarization model.
#[derive(Clone, Debug, PartialEq)]
pub struct DiarConfig {
    pub encoder: AsrConfig,
    pub head_hidden: u64,
    pub num_speakers: u64,
    pub cache: CacheConfig,
}

impl DiarConfig {
    /// Parses `audio_config.diarization_config` from `config.json`.
    pub fn read(k: &mut Keys, max_frames: u64) -> Self {
        let diar = At::top().child("audio_config").child("diarization_config");
        let aud = diar.child("audio_config");
        let head = diar.child("head_config");
        Self {
            encoder: AsrConfig::read_at(k, &aud, 1.0, max_frames),
            head_hidden: k.read_or(&head, HIDDEN.name, 192),
            num_speakers: k.read_or(&head, "num_speakers", 8),
            cache: CacheConfig::read(k, &diar),
        }
    }

    pub fn release(max_frames: u64) -> Self {
        let mut encoder = AsrConfig::release(max_frames);
        (
            encoder.hidden,
            encoder.layers,
            encoder.heads,
            encoder.ffn,
            encoder.rotary_fraction,
        ) = (512, 31, 8, 2048, 1.0);
        Self {
            encoder,
            head_hidden: 192,
            num_speakers: 8,
            cache: CacheConfig::release(),
        }
    }

    pub fn small() -> Self {
        let mut encoder = AsrConfig::small();
        encoder.rotary_fraction = 1.0;
        Self {
            encoder,
            head_hidden: 16,
            num_speakers: 4,
            cache: CacheConfig::release(),
        }
    }

    pub fn dims(&self) -> Vec<Dim> {
        self.encoder.dims_with(&[
            (HEAD_HID, self.head_hidden),
            (SUBPIXEL_IN, 3 * self.head_hidden),
            (SUBPIXEL_OUT, self.encoder.subsampling * self.head_hidden),
            (SPEAKERS, self.num_speakers),
        ])
    }
}

/// Configuration for speaker-aware fusion and projection to LLM space.
#[derive(Clone, Debug, PartialEq)]
pub struct ProjConfig {
    pub hidden: u64,
    pub out_dim: u64,
    pub num_speakers: u64,
    pub threshold: f32,
    pub eps: f32,
    pub max_frames: u64,
}

impl ProjConfig {
    /// Parses projector and speaker-fusion sizes from `config.json`.
    pub fn read(k: &mut Keys, max_frames: u64) -> Self {
        let aud = At::top().child("audio_config");
        let asr = aud.child("asr_config");
        let head = aud.child("diarization_config").child("head_config");
        let txt = At::top().child("text_config");
        Self {
            hidden: k.read(&asr, HIDDEN),
            out_dim: k.read(&txt, HIDDEN),
            num_speakers: k.read_or(&head, "num_speakers", 8),
            threshold: k.read_or(&aud, "speaker_activity_threshold", 0.5),
            eps: 1e-5,
            max_frames,
        }
    }

    pub fn release(max_frames: u64) -> Self {
        Self {
            hidden: 1280,
            out_dim: 2688,
            num_speakers: 8,
            threshold: 0.5,
            eps: 1e-5,
            max_frames,
        }
    }

    pub fn small() -> Self {
        Self {
            hidden: 32,
            out_dim: 64,
            num_speakers: 4,
            threshold: 0.5,
            eps: 1e-5,
            max_frames: 16,
        }
    }

    pub fn dims(&self) -> Vec<Dim> {
        vec![
            Dim::bounded(FRAMES, self.max_frames),
            Dim::fixed(Hidden, self.hidden),
            Dim::fixed(SPEAKERS, self.num_speakers),
            Dim::fixed(OUT_DIM, self.out_dim),
        ]
    }
}

/// Configuration for the 2-layer CTC word timestamp head.
#[derive(Clone, Debug, PartialEq)]
pub struct CtcConfig {
    pub hidden: u64,
    pub layers: u64,
    pub heads: u64,
    pub ffn: u64,
    pub vocab: u64,
    pub blank_id: u64,
    pub upsample: u64,
    pub residual_scale: f32,
    pub rope_theta: f32,
    pub rotary_fraction: f32,
    pub eps: f32,
    pub max_frames: u64,
}

impl CtcConfig {
    /// Parses `ctc_timestamps.decoder_config` or `word_timestamp_config`.
    pub fn read(k: &mut Keys, max_frames: u64) -> Self {
        let wt = At::top().child("word_timestamp_config");
        let dec = At::top().child("ctc_timestamps").child("decoder_config");
        let has_wt: u64 = k.read_or(&wt, HIDDEN.name, 0);
        if has_wt > 0 {
            let (rope_theta, rotary_fraction) = read_rope(k, &wt, 0.5);
            let vocab: u64 = k.read_or(&wt, VOCAB.name, 23_863);
            return Self {
                hidden: has_wt,
                layers: k.read_or(&wt, LAYERS.name, 2),
                heads: k.read_or(&wt, HEADS.name, 16),
                ffn: k.read_or(&wt, FFN.name, 640),
                vocab,
                blank_id: k.read_or(&wt, "blank_token_id", vocab - 1),
                upsample: k.read_or(&wt, "upsampling_factor", 2),
                residual_scale: k.read_or(&wt, "residual_scale", 0.1),
                rope_theta,
                rotary_fraction,
                eps: 1e-5,
                max_frames,
            };
        }
        let hidden: u64 = k.read_or(&dec, "feat_in", 1280);
        let classes: u64 = k.read_or(&dec, "num_classes", 23_862);
        let expansion: f64 = k.read_or(&dec, "ff_expansion", 0.5);
        Self {
            hidden,
            layers: k.read_or(&dec, "n_layers", 2),
            heads: k.read_or(&dec, "n_heads", 16),
            ffn: ((hidden as f64) * expansion).round() as u64,
            vocab: classes + 1,
            blank_id: classes,
            upsample: k.read_or(&dec, "upsampling_factor", 2),
            residual_scale: k.read_or(&dec, "residual_scale", 0.1),
            rope_theta: k.read_or(&dec, "rope_base", 10_000.0),
            rotary_fraction: k.read_or(&dec, "rotary_fraction", 0.5),
            eps: 1e-5,
            max_frames,
        }
    }

    pub fn release(max_frames: u64) -> Self {
        Self {
            hidden: 1280,
            layers: 2,
            heads: 16,
            ffn: 640,
            vocab: 23_863,
            blank_id: 23_862,
            upsample: 2,
            residual_scale: 0.1,
            rope_theta: 10_000.0,
            rotary_fraction: 0.5,
            eps: 1e-5,
            max_frames,
        }
    }

    pub fn small() -> Self {
        let mut c = Self::release(8);
        (c.hidden, c.heads, c.ffn, c.vocab, c.blank_id) = (32, 4, 16, 64, 63);
        c
    }

    pub fn head_dim(&self) -> u64 {
        self.hidden / self.heads
    }

    pub fn dims(&self) -> Vec<Dim> {
        encoder_dims(
            self.max_frames,
            [self.hidden, self.ffn, self.heads, self.layers],
            self.rotary_fraction,
            &[
                (UP_DIM, self.upsample * self.hidden),
                (CTC_VOCAB, self.vocab),
            ],
        )
    }
}

/// Combined audio, diarizer, projector, and CTC configuration.
#[derive(Clone, Debug, PartialEq)]
pub struct AudioConfig {
    pub asr: AsrConfig,
    pub diar: DiarConfig,
    pub proj: ProjConfig,
    pub ctc: CtcConfig,
    pub audio_token_id: u32,
}

impl AudioConfig {
    /// Parses all audio encoder subsections from `config.json`.
    pub fn read(k: &mut Keys, max_frames: u64) -> Self {
        Self {
            asr: AsrConfig::read(k, max_frames),
            diar: DiarConfig::read(k, max_frames),
            proj: ProjConfig::read(k, max_frames),
            ctc: CtcConfig::read(k, max_frames),
            audio_token_id: k.read_or(&At::top(), "audio_token_id", 131_072),
        }
    }
}

/// Sinusoidal speaker slot table shaped `[num_speakers, hidden]`.
pub fn speaker_table(num_speakers: usize, hidden: usize) -> Vec<f32> {
    let half = hidden / 2;
    let scale = -(10_000.0f64.ln()) / hidden as f64;
    let inv: Vec<f64> = (0..half).map(|i| (scale * (2 * i) as f64).exp()).collect();
    let mut out = vec![0.0f32; num_speakers * hidden];
    for s in 0..num_speakers {
        let pos = s as f64;
        for i in 0..half {
            let (sin, cos) = (pos * inv[i]).sin_cos();
            out[s * hidden + 2 * i] = sin as f32;
            out[s * hidden + 2 * i + 1] = cos as f32;
        }
    }
    out
}

/// Gather indices and edge mask for 1D `kernel=3, pad=1` convolution.
pub fn subpixel_inputs(frames: usize) -> (Vec<u32>, Vec<f32>) {
    let mut ids = Vec::with_capacity(frames * 3);
    let mut mask = Vec::with_capacity(frames * 3);
    let last = frames.saturating_sub(1);
    for t in 0..frames {
        let prev = t.saturating_sub(1) as u32;
        let next = (t + 1).min(last) as u32;
        ids.extend_from_slice(&[prev, t as u32, next]);
        mask.push(if t == 0 { 0.0 } else { 1.0 });
        mask.push(1.0);
        mask.push(if t == last { 0.0 } else { 1.0 });
    }
    (ids, mask)
}

/// Second norm and MLP that close each encoder block.
#[derive(Weights)]
pub(crate) struct BlockTail<D: Dense = Linear> {
    #[shape(Hidden)]
    norm2: Norm,
    #[shape(Hidden)]
    norm2_bias: Vector,
    #[shape(Hidden, Ffn)]
    fc1: D,
    #[shape(Ffn)]
    fc1_bias: Vector,
    #[shape(Ffn, Hidden)]
    fc2: D,
    #[shape(Hidden)]
    fc2_bias: Vector,
}

impl<D: Dense> BlockTail<D> {
    /// Norms and affines for `packed_block`.
    pub(crate) fn parts<'a>(
        &'a self,
        norm1: Ln<'a>,
        out: Affine<'a, D>,
    ) -> ([Ln<'a>; 2], [Affine<'a, D>; 3]) {
        let lns = [norm1, (&self.norm2, &self.norm2_bias)];
        let ws = [
            out,
            (&self.fc1, &self.fc1_bias),
            (&self.fc2, &self.fc2_bias),
        ];
        (lns, ws)
    }
}

#[derive(Weights)]
struct PlainBlock<D: Dense = Linear> {
    #[shape(Hidden)]
    norm1: Norm,
    #[shape(Hidden)]
    norm1_bias: Vector,
    #[shape(Hidden, QKV_DIM)]
    qkv: D,
    #[shape(Hidden, Hidden)]
    out_proj: D,
    #[shape(Hidden)]
    out_bias: Vector,
    #[flatten]
    tail: BlockTail<D>,
}

#[derive(Weights)]
struct QkNormBlock<D: Dense = Linear> {
    #[flatten]
    base: PlainBlock<D>,
    #[shape(HeadDim)]
    q_norm: Norm,
    #[shape(HeadDim)]
    q_norm_bias: Vector,
    #[shape(HeadDim)]
    k_norm: Norm,
    #[shape(HeadDim)]
    k_norm_bias: Vector,
}

struct BlockCtx<'a> {
    m: &'a Model,
    pos: &'a Tensor,
    bounds: &'a Tensor,
    frames: DimExpr,
    scale: f32,
    eps: f32,
    theta: f32,
    partial: bool,
}

pub(crate) fn rotate(t: Tensor, pos: &Tensor, theta: f32, partial: bool) -> Tensor {
    if !partial {
        return t.rope(pos, theta, Pairs::Halves);
    }
    let axis = t.ty().rank() as u32 - 1;
    let front = t.slice(axis, 0u64, ROPE).rope(pos, theta, Pairs::Halves);
    front.concat(&t.slice(axis, ROPE, NOPE))
}

fn run_block<D: Dense>(
    ctx: &BlockCtx<'_>,
    x: &Tensor,
    b: &PlainBlock<D>,
    qk: Option<[Ln<'_>; 2]>,
) -> Tensor {
    let flat = [ctx.frames.clone(), Hidden.into()];
    let hs = vec![ctx.frames.clone(), Heads.into(), HeadDim.into()];
    let h2 = DimExpr::Const(2) * DimExpr::Dim(Hidden);
    let qkv = |h: &Tensor| {
        let t = b.qkv.apply(h);
        let [mut q, mut k, v] = [0u64.into(), Hidden.into(), h2.clone()]
            .map(|s| t.slice(1, s, Hidden).reshape(hs.clone()));
        if let Some([qn, kn]) = qk {
            q = layer_norm(&q, qn.0, qn.1, ctx.eps);
            k = layer_norm(&k, kn.0, kn.1, ctx.eps);
        }
        [
            rotate(q, ctx.pos, ctx.theta, ctx.partial),
            rotate(k, ctx.pos, ctx.theta, ctx.partial),
            v,
        ]
    };
    let (lns, ws) = b
        .tail
        .parts((&b.norm1, &b.norm1_bias), (&b.out_proj, &b.out_bias));
    packed_block(
        (ctx.m, ctx.bounds, &flat, ctx.scale, ctx.eps),
        x,
        qkv,
        lns,
        ws,
    )
}

#[derive(Weights)]
struct AsrEncoder<D: Dense = Linear> {
    #[shape(SUB_IN, Hidden)]
    pre_proj: Linear,
    #[shape(Hidden)]
    embed_norm: Norm,
    #[shape(Hidden)]
    embed_norm_bias: Vector,
    #[shape(Layers)]
    layers: Vec<QkNormBlock<D>>,
    #[shape(Hidden)]
    final_norm: Norm,
    #[shape(Hidden)]
    final_norm_bias: Vector,
}

/// Forward graph for the Nemotron-3.5-Transcribe ASR encoder.
pub fn asr_program<D: Dense>(c: &AsrConfig) -> Graph {
    let m = Model::new(c.dims());
    let w: AsrEncoder<D> = declare(&m);
    let [stacked, pos, bounds] = m.entry(
        EntryKind::Forward,
        [
            port(Role::Tokens, [FRAMES, SUB_IN], DType::F32),
            port(Role::Positions, [FRAMES], DType::U32),
            port(Role::Keys, vec![FRAMES.into(), 2u64.into()], DType::U32),
        ],
    );
    let mut x = layer_norm(
        &stacked.matmul(&w.pre_proj),
        &w.embed_norm,
        &w.embed_norm_bias,
        c.eps,
    );
    let ctx = BlockCtx {
        m: &m,
        pos: &pos,
        bounds: &bounds,
        frames: FRAMES.into(),
        scale: (c.head_dim() as f32).sqrt().recip(),
        eps: c.eps,
        theta: c.rope_theta,
        partial: rotary_dims(c.head_dim(), c.rotary_fraction).is_some(),
    };
    for b in &w.layers {
        let qk = [(&b.q_norm, &b.q_norm_bias), (&b.k_norm, &b.k_norm_bias)];
        x = run_block(&ctx, &x, &b.base, Some(qk));
    }
    let out = layer_norm(&x, &w.final_norm, &w.final_norm_bias, c.eps);
    m.finish([(Role::Logits, &out)])
}

#[derive(Weights)]
pub(crate) struct DiarModel<B: Weights, D: Dense = Linear> {
    #[shape(Hidden)]
    pub embed_norm: Norm,
    #[shape(Hidden)]
    pub embed_norm_bias: Vector,
    #[shape(Layers)]
    pub layers: Vec<B>,
    #[shape(Hidden)]
    pub final_norm: Norm,
    #[shape(Hidden)]
    pub final_norm_bias: Vector,
    #[shape(Hidden, HEAD_HID)]
    pub encoder_proj: D,
    #[shape(HEAD_HID)]
    pub encoder_proj_bias: Vector,
    #[shape(SUBPIXEL_IN, SUBPIXEL_OUT)]
    pub subpixel: D,
    #[shape(SUBPIXEL_OUT)]
    pub subpixel_bias: Vector,
    #[shape(HEAD_HID, HEAD_HID)]
    pub head_fc1: D,
    #[shape(HEAD_HID)]
    pub head_fc1_bias: Vector,
    #[shape(HEAD_HID, SPEAKERS)]
    pub head_out: D,
    #[shape(SPEAKERS)]
    pub head_out_bias: Vector,
}

impl<B: Weights, D: Dense> DiarModel<B, D> {
    pub(crate) fn head(&self) -> DiarHead<'_, D> {
        DiarHead {
            final_norm: &self.final_norm,
            final_norm_bias: &self.final_norm_bias,
            encoder_proj: &self.encoder_proj,
            encoder_proj_bias: &self.encoder_proj_bias,
            subpixel: &self.subpixel,
            subpixel_bias: &self.subpixel_bias,
            head_fc1: &self.head_fc1,
            head_fc1_bias: &self.head_fc1_bias,
            head_out: &self.head_out,
            head_out_bias: &self.head_out_bias,
        }
    }
}

pub(crate) struct DiarHead<'a, D: Dense> {
    pub final_norm: &'a Norm,
    pub final_norm_bias: &'a Vector,
    pub encoder_proj: &'a D,
    pub encoder_proj_bias: &'a Vector,
    pub subpixel: &'a D,
    pub subpixel_bias: &'a Vector,
    pub head_fc1: &'a D,
    pub head_fc1_bias: &'a Vector,
    pub head_out: &'a D,
    pub head_out_bias: &'a Vector,
}

pub(crate) fn diar_head<D: Dense>(
    x: &Tensor,
    conv_ids: &Tensor,
    conv_mask: &Tensor,
    eps: f32,
    subsampling: u64,
    w: DiarHead<'_, D>,
) -> Tensor {
    let out = layer_norm(x, w.final_norm, w.final_norm_bias, eps);
    let h = affine(&out, w.encoder_proj, w.encoder_proj_bias);
    let g = h
        .gather(conv_ids)
        .mul(&conv_mask.expand(2, HEAD_HID))
        .permute(&[0, 2, 1])
        .reshape([FRAMES, SUBPIXEL_IN]);
    let up_frames: DimExpr = DimExpr::from(FRAMES) * subsampling;
    let up = affine(&g, w.subpixel, w.subpixel_bias).reshape(vec![up_frames, HEAD_HID.into()]);
    let c1 = affine(&up.act(Act::Relu), w.head_fc1, w.head_fc1_bias).act(Act::Relu);
    affine(&c1, w.head_out, w.head_out_bias)
}

/// Forward graph for the Sortformer diarization encoder and head.
pub fn diar_program<D: Dense>(c: &DiarConfig) -> Graph {
    let m = Model::new(c.dims());
    let w: DiarModel<PlainBlock<D>, D> = declare(&m);
    let [fr, c1, c2, c3]: [DimExpr; 4] = [FRAMES.into(), 1u64.into(), 2u64.into(), 3u64.into()];
    let [embeds, pos, bounds, conv_ids, conv_mask] = m.entry(
        EntryKind::Forward,
        [
            port(Role::Tokens, [FRAMES, Hidden], DType::F32),
            port(Role::Positions, [FRAMES], DType::U32),
            port(Role::Keys, vec![fr.clone(), c2], DType::U32),
            port(Role::Positions, vec![fr.clone(), c3.clone()], DType::U32),
            port(Role::Allowed, vec![fr, c3, c1], DType::F32),
        ],
    );
    let enc = &c.encoder;
    let mut x = layer_norm(&embeds, &w.embed_norm, &w.embed_norm_bias, enc.eps);
    let ctx = BlockCtx {
        m: &m,
        pos: &pos,
        bounds: &bounds,
        frames: FRAMES.into(),
        scale: (enc.head_dim() as f32).sqrt().recip(),
        eps: enc.eps,
        theta: enc.rope_theta,
        partial: rotary_dims(enc.head_dim(), enc.rotary_fraction).is_some(),
    };
    for b in &w.layers {
        x = run_block(&ctx, &x, b, None);
    }
    let logits = diar_head(
        &x,
        &conv_ids,
        &conv_mask,
        enc.eps,
        enc.subsampling,
        w.head(),
    );
    m.finish([(Role::Logits, &logits)])
}

#[derive(Weights)]
struct AudioProj<D: Dense = Linear> {
    #[shape(Hidden)]
    asr_norm: Norm,
    #[shape(Hidden)]
    asr_norm_bias: Vector,
    #[shape(SPEAKERS)]
    diar_norm: Norm,
    #[shape(SPEAKERS)]
    diar_norm_bias: Vector,
    #[shape(Hidden, OUT_DIM)]
    proj: D,
    #[shape(OUT_DIM)]
    proj_bias: Vector,
}

/// Forward graph fusing ASR and speaker features into LLM space.
pub fn proj_program<D: Dense>(c: &ProjConfig) -> Graph {
    let m = Model::new(c.dims());
    let w: AudioProj<D> = declare(&m);
    let [asr, activity, table] = m.entry(
        EntryKind::Forward,
        [
            port(Role::Tokens, [FRAMES, Hidden], DType::F32),
            port(Role::Visual, [FRAMES, SPEAKERS], DType::F32),
            port(Role::Visual, [SPEAKERS, Hidden], DType::F32),
        ],
    );
    let spk = layer_norm(&activity, &w.diar_norm, &w.diar_norm_bias, c.eps);
    let spk_emb = table
        .reshape(vec![1u64.into(), SPEAKERS.into(), Hidden.into()])
        .expand(0, FRAMES)
        .mix(1, &spk);
    let fused = layer_norm(&asr, &w.asr_norm, &w.asr_norm_bias, c.eps).add(&spk_emb);
    let out = affine(&fused, &w.proj, &w.proj_bias);
    m.finish([(Role::Logits, &out)])
}

#[derive(Weights)]
struct CtcHead<D: Dense = Linear> {
    #[shape(Hidden, UP_DIM)]
    upsample: Linear,
    #[shape(Hidden)]
    upsample_bias: Vector,
    #[shape(Hidden)]
    embed_norm: Norm,
    #[shape(Hidden)]
    embed_norm_bias: Vector,
    #[shape(Layers)]
    layers: Vec<QkNormBlock<D>>,
    #[shape(Hidden)]
    final_norm: Norm,
    #[shape(Hidden)]
    final_norm_bias: Vector,
    #[shape(Hidden, CTC_VOCAB)]
    head: D,
    #[shape(CTC_VOCAB)]
    head_bias: Vector,
}

/// Forward graph for the CTC word timestamp encoder and head.
pub fn ctc_program<D: Dense>(c: &CtcConfig) -> Graph {
    let m = Model::new(c.dims());
    let w: CtcHead<D> = declare(&m);
    let up_frames: DimExpr = DimExpr::from(FRAMES) * c.upsample;
    let [asr, pos, bounds] = m.entry(
        EntryKind::Forward,
        [
            port(Role::Tokens, [FRAMES, Hidden], DType::F32),
            port(Role::Positions, vec![up_frames.clone()], DType::U32),
            port(Role::Keys, vec![up_frames.clone(), 2u64.into()], DType::U32),
        ],
    );
    let up = asr
        .matmul(&w.upsample)
        .reshape(vec![up_frames.clone(), Hidden.into()])
        .add_vector(&w.upsample_bias);
    let mut x = layer_norm(&up, &w.embed_norm, &w.embed_norm_bias, c.eps);
    let ctx = BlockCtx {
        m: &m,
        pos: &pos,
        bounds: &bounds,
        frames: up_frames,
        scale: (c.head_dim() as f32).sqrt().recip(),
        eps: c.eps,
        theta: c.rope_theta,
        partial: rotary_dims(c.head_dim(), c.rotary_fraction).is_some(),
    };
    for b in &w.layers {
        let qk = [(&b.q_norm, &b.q_norm_bias), (&b.k_norm, &b.k_norm_bias)];
        x = run_block(&ctx, &x, &b.base, Some(qk));
    }
    let out =
        up.add(&layer_norm(&x, &w.final_norm, &w.final_norm_bias, c.eps).scale(c.residual_scale));
    let logits = affine(&out, &w.head, &w.head_bias);
    m.finish([(Role::Logits, &logits)])
}

tessera_models_core::model_preset!(
    "nemotron_transcribe_asr",
    small: || asr_program::<Linear>(&AsrConfig::small()),
    forward: |n| asr_program::<Linear>(&AsrConfig::release(n)),
);

tessera_models_core::model_preset!(
    "nemotron_transcribe_diar",
    small: || diar_program::<Linear>(&DiarConfig::small()),
    forward: |n| diar_program::<Linear>(&DiarConfig::release(n)),
);

tessera_models_core::model_preset!(
    "nemotron_transcribe_proj",
    small: || proj_program::<Linear>(&ProjConfig::small()),
    forward: |n| proj_program::<Linear>(&ProjConfig::release(n)),
);

tessera_models_core::model_preset!(
    "nemotron_transcribe_ctc",
    small: || ctc_program::<Linear>(&CtcConfig::small()),
    forward: |n| ctc_program::<Linear>(&CtcConfig::release(n)),
);
