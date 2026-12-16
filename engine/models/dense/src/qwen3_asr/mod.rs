//! Qwen3-ASR: chunked Conv2d + windowed audio encoder and Qwen3 decoder.

use crate::decoder::{self, Scales};
use serde_json::json;
use tessera_models_core::keys::{At, Keys};
use tessera_models_core::shared::Swiglu;
use tessera_models_core::shared::{
    Dense, EncoderLayer, Stack, affine, layer_norm, packed_block, port,
};
use tessera_trace::DimName::*;
use tessera_trace::hf::*;
use tessera_trace::{
    Act, DType, Dim, DimExpr, DimName, EntryKind, Graph, Linear, Model, Norm, Role, Tensor, Vector,
    Weights,
};

const IN_PIX: DimName = DimName::named("InPix");
const P1: DimName = DimName::named("P1");
const P2: DimName = DimName::named("P2");
const FRAMES: DimName = DimName::named("Frames");
const F3: DimName = DimName::named("F3");
const CONV_DIM: DimName = DimName::named("ConvDim");
const CONV_K: DimName = DimName::named("ConvK");
const CONV_OUT: DimName = DimName::named("ConvOut");
const OUT_DIM: DimName = DimName::named("OutDim");

/// Audio encoder configuration for Qwen3-ASR.
#[derive(Clone, Debug, PartialEq)]
pub struct AudioConfig {
    pub d_model: u64,
    pub layers: u64,
    pub heads: u64,
    pub ffn: u64,
    pub conv_dim: u64,
    pub num_mel_bins: u64,
    pub output_dim: u64,
    pub n_window: u64,
    pub n_window_infer: u64,
    pub max_frames: u64,
    pub eps: f32,
}

impl AudioConfig {
    fn sized(s: [u64; 10]) -> Self {
        Self {
            d_model: s[0],
            layers: s[1],
            heads: s[2],
            ffn: s[3],
            conv_dim: s[4],
            num_mel_bins: s[5],
            output_dim: s[6],
            n_window: s[7],
            n_window_infer: s[8],
            max_frames: s[9],
            eps: 1e-5,
        }
    }

    /// Parses `thinker_config.audio_config` from `config.json`.
    pub fn read(k: &mut Keys, max_frames: u64) -> Self {
        let at = At::top().child("thinker_config").child("audio_config");
        k.fix(&at, "activation_function", json!("gelu"));
        let d_model: u64 = k.read(&at, "d_model");
        Self::sized([
            d_model,
            k.read(&at, "encoder_layers"),
            k.read(&at, "encoder_attention_heads"),
            k.read(&at, "encoder_ffn_dim"),
            k.read_or(&at, "downsample_hidden_size", 480),
            k.read_or(&at, "num_mel_bins", 128),
            k.read_or(&at, "output_dim", d_model),
            k.read_or(&at, "n_window", 50),
            k.read_or(&at, "n_window_infer", 800),
            max_frames,
        ])
    }

    pub fn head_dim(&self) -> u64 {
        self.d_model / self.heads
    }

    /// Dimensions declared by the audio encoder graph.
    pub fn dims(&self) -> Vec<Dim> {
        let h = |x: u64| x.saturating_sub(1) / 2 + 1;
        let s3 = |n| (h(n), h(h(n)), h(h(h(n))));
        let (f1, f2, f3) = s3(self.num_mel_bins);
        let chunk_t = 2 * self.n_window;
        let (t1, t2, t3) = s3(chunk_t);
        let max_chunks = self.max_frames.div_ceil(t3).max(1);
        let head_dim = self.head_dim();
        assert!(self.d_model.is_multiple_of(self.heads) && head_dim.is_multiple_of(4));
        vec![
            Dim::bounded(IN_PIX, 1 + max_chunks * self.num_mel_bins * chunk_t),
            Dim::bounded(P1, max_chunks * f1 * t1),
            Dim::bounded(P2, max_chunks * f2 * t2),
            Dim::bounded(FRAMES, self.max_frames),
            Dim::fixed(F3, f3),
            Dim::fixed(CONV_DIM, self.conv_dim),
            Dim::fixed(CONV_K, self.conv_dim * 9),
            Dim::fixed(CONV_OUT, self.conv_dim * f3),
            Dim::fixed(Hidden, self.d_model),
            Dim::fixed(Ffn, self.ffn),
            Dim::fixed(Heads, self.heads),
            Dim::fixed(HeadDim, head_dim),
            Dim::fixed(Layers, self.layers),
            Dim::fixed(OUT_DIM, self.output_dim),
        ]
    }
}

/// Combined audio encoder and text decoder configuration.
pub struct Config {
    pub audio: AudioConfig,
    pub text: decoder::Config,
    pub audio_token_id: u32,
}

impl Config {
    /// Parses `thinker_config` from Qwen3-ASR `config.json`.
    pub fn read(k: &mut Keys, max_seqs: u64, max_context: u64) -> Self {
        let thinker = At::top().child("thinker_config");
        let txt = thinker.child("text_config");
        k.fix(&txt, HIDDEN_ACT.name, json!("silu"));
        k.fix(&txt, ATTENTION_BIAS.name, json!(false));
        let (hidden, heads): (u64, u64) = (k.read(&txt, HIDDEN), k.read(&txt, HEADS));
        let sizes = [
            k.read(&txt, VOCAB),
            hidden,
            k.read(&txt, LAYERS),
            heads,
            k.read_or(&txt, HEAD_DIM, hidden / heads),
            k.read(&txt, FFN),
        ];
        let mut c = Self::qwen3_asr_1_7b(max_seqs, max_context);
        c.audio = AudioConfig::read(k, max_context);
        c.text.stack = Stack::sized(sizes, max_seqs, max_context);
        c.text.kv_heads = k.read_or(&txt, KV_HEADS, heads);
        c.text.rope_theta = k.read(&txt, ROPE_THETA);
        c.text.eps = k.read_or(&txt, EPS, 1e-6);
        c.text.tied = k.read_or(&txt, TIED, true);
        c.audio_token_id = k.read_or(&thinker, "audio_token_id", 151_676);
        c
    }

    pub fn qwen3_asr_1_7b(max_seqs: u64, max_context: u64) -> Self {
        Self {
            audio: AudioConfig::sized([1024, 24, 16, 4096, 480, 128, 2048, 50, 800, max_context]),
            text: decoder::Config {
                stack: Stack::sized([151_936, 2048, 28, 16, 128, 6144], max_seqs, max_context),
                kv_heads: 8,
                rope_theta: 1_000_000.0,
                rope_scale: None,
                eps: 1e-6,
                experts: 0,
                top_k: 0,
                scales: Scales::default(),
                tied: true,
            },
            audio_token_id: 151_676,
        }
    }

    pub fn small() -> Self {
        let mut c = Self::qwen3_asr_1_7b(1, 32);
        c.audio = AudioConfig::sized([64, 2, 4, 128, 16, 16, 64, 8, 32, 16]);
        c.text.stack = Stack::sized([256, 64, 2, 4, 16, 128], 1, 32);
        c.text.kv_heads = 2;
        c.audio_token_id = 100;
        c
    }
}

#[derive(Weights)]
struct AudioTower<D: Dense = Linear> {
    #[shape(9, CONV_DIM)]
    conv1: Linear,
    #[shape(CONV_DIM)]
    conv1_bias: Vector,
    #[shape(CONV_K, CONV_DIM)]
    conv2: Linear,
    #[shape(CONV_DIM)]
    conv2_bias: Vector,
    #[shape(CONV_K, CONV_DIM)]
    conv3: Linear,
    #[shape(CONV_DIM)]
    conv3_bias: Vector,
    #[shape(CONV_OUT, Hidden)]
    conv_out: D,
    #[shape(Layers)]
    layers: Vec<EncoderLayer<D>>,
    #[shape(Hidden)]
    ln_post: Norm,
    #[shape(Hidden)]
    ln_post_bias: Vector,
    #[shape(Hidden, Hidden)]
    proj1: D,
    #[shape(Hidden)]
    proj1_bias: Vector,
    #[shape(Hidden, OUT_DIM)]
    proj2: D,
    #[shape(OUT_DIM)]
    proj2_bias: Vector,
}

/// Forward graph for the Qwen3-ASR audio encoder.
pub fn audio_program<D: Dense>(c: &AudioConfig) -> Graph {
    let m = Model::new(c.dims());
    let w = AudioTower::<D>::declare(&m, &mut Vec::new(), &[]);
    let [f3, c1, c9, d2]: [DimExpr; 4] = [F3.into(), 1u64.into(), 9u64.into(), 2u64.into()];
    let [fr, p1, p2]: [DimExpr; 3] = [FRAMES.into(), P1.into(), P2.into()];
    let [mel, c1_ids, c2_ids, c2_mask, c3_ids, c3_mask, pos, bounds] = m.entry(
        EntryKind::Forward,
        [
            port(Role::Tokens, vec![IN_PIX.into(), c1.clone()], DType::F32),
            port(Role::Positions, vec![p1.clone(), c9.clone()], DType::U32),
            port(Role::Positions, vec![p2.clone(), c9.clone()], DType::U32),
            port(Role::Allowed, vec![p2, c9.clone(), c1.clone()], DType::F32),
            port(
                Role::Positions,
                vec![fr.clone(), f3.clone(), c9.clone()],
                DType::U32,
            ),
            port(Role::Allowed, vec![fr.clone(), f3, c9, c1], DType::F32),
            port(Role::Visual, vec![fr.clone(), Hidden.into()], DType::F32),
            port(Role::Keys, vec![fr, d2], DType::U32),
        ],
    );

    let g1 = mel.gather(&c1_ids).reshape(vec![p1, 9u64.into()]);
    let h1 = affine(&g1, &w.conv1, &w.conv1_bias).act(Act::Gelu);
    let g2 = h1
        .gather(&c2_ids)
        .mul(&c2_mask.expand(2, CONV_DIM))
        .permute(&[0, 2, 1])
        .reshape([P2, CONV_K]);
    let h2 = affine(&g2, &w.conv2, &w.conv2_bias).act(Act::Gelu);
    let g3 = h2
        .gather(&c3_ids)
        .mul(&c3_mask.expand(3, CONV_DIM))
        .permute(&[0, 1, 3, 2])
        .reshape(vec![DimExpr::from(FRAMES) * F3, CONV_K.into()]);
    let h3 = affine(&g3, &w.conv3, &w.conv3_bias)
        .act(Act::Gelu)
        .reshape([FRAMES, F3, CONV_DIM]);
    let mut x = w
        .conv_out
        .apply(&h3.permute(&[0, 2, 1]).reshape([FRAMES, CONV_OUT]))
        .add(&pos);

    let scale = 1.0 / (c.head_dim() as f32).sqrt();
    let flat = vec![FRAMES.into(), Hidden.into()];
    let ctx = (&m, &bounds, flat.as_slice(), scale, c.eps);
    for b in &w.layers {
        let qkv = |h: &Tensor| {
            [(&b.q, &b.q_bias), (&b.k, &b.k_bias), (&b.v, &b.v_bias)]
                .map(|(w, v)| affine(h, w, v).reshape([FRAMES, Heads, HeadDim]))
        };
        let lns = [(&b.ln1, &b.ln1_bias), (&b.ln2, &b.ln2_bias)];
        let ws = [
            (&b.o, &b.o_bias),
            (&b.fc1, &b.fc1_bias),
            (&b.fc2, &b.fc2_bias),
        ];
        x = packed_block(ctx, &x, qkv, lns, ws);
    }

    let post = layer_norm(&x, &w.ln_post, &w.ln_post_bias, c.eps);
    let p1 = affine(&post, &w.proj1, &w.proj1_bias).act(Act::Gelu);
    m.finish([(Role::Logits, &affine(&p1, &w.proj2, &w.proj2_bias))])
}

/// Forward graph for the Qwen3-ASR text decoder.
pub fn text_program(c: &decoder::Config) -> Graph {
    decoder::program::<Norm, Swiglu>(c)
}

/// Multimodal step graph for the Qwen3-ASR text decoder.
pub fn text_stepper(c: &decoder::Config) -> Graph {
    decoder::stepper_multimodal::<Norm, Swiglu, ()>(c)
}

tessera_models_core::model_preset!(
    "qwen3_asr_audio",
    small: || audio_program::<Linear>(&Config::small().audio),
    forward: |n| audio_program::<Linear>(&Config::qwen3_asr_1_7b(1, n).audio),
);

tessera_models_core::model_preset!(
    "qwen3_asr_text",
    small: || text_stepper(&Config::small().text),
    step: |n| text_stepper(&Config::qwen3_asr_1_7b(1, n).text),
    forward: |n| text_program(&Config::qwen3_asr_1_7b(1, n).text),
);
