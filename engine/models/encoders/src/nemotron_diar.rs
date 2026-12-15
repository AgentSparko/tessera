//! Standalone Nemotron-3-Diarization Sortformer encoder and classifier graph.

use crate::nemotron_transcribe::{
    AsrConfig, BlockTail, CacheConfig, DiarConfig, DiarModel, FRAMES, diar_head, rotary_dims,
    rotate,
};
use std::collections::BTreeMap;
use tessera_models_core::keys::{At, Keys};
use tessera_models_core::shared::{Dense, layer_norm, packed_block, port};
use tessera_trace::DimName::*;
use tessera_trace::hf::HIDDEN;
use tessera_trace::{
    DType, DimExpr, EntryKind, Graph, Linear, Model, Norm, Role, Tensor, Vector, Weights, declare,
};

/// Named streaming latency presets for Nemotron-3-Diarization.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DiarStreamMode {
    #[default]
    LowLatency,
    VeryLowLatency,
    UltraLowLatency,
}

impl DiarStreamMode {
    /// Default `(chunk_length, chunk_right_context)` in encoder frames.
    pub fn default_sizes(self) -> (usize, usize) {
        match self {
            Self::LowLatency => (9, 4),
            Self::VeryLowLatency => (6, 2),
            Self::UltraLowLatency => (3, 1),
        }
    }

    /// Key name in `processor_config.json`'s `streaming_modes`.
    pub fn key(self) -> &'static str {
        match self {
            Self::LowLatency => "low_latency",
            Self::VeryLowLatency => "very_low_latency",
            Self::UltraLowLatency => "ultra_low_latency",
        }
    }
}

/// Streaming chunk presets parsed from `processor_config.json`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamingModes {
    pub default_mode: String,
    pub modes: BTreeMap<String, (usize, usize)>,
}

impl Default for StreamingModes {
    fn default() -> Self {
        let mut modes = BTreeMap::new();
        modes.insert("low_latency".into(), (9, 4));
        modes.insert("very_low_latency".into(), (6, 2));
        modes.insert("ultra_low_latency".into(), (3, 1));
        Self {
            default_mode: "low_latency".into(),
            modes,
        }
    }
}

impl StreamingModes {
    /// Parses `streaming_modes` from optional `processor_config.json` text.
    pub fn from_json(text: Option<&str>) -> Result<Self, String> {
        let mut out = Self::default();
        let Some(raw) = text else {
            return Ok(out);
        };
        let v: serde_json::Value =
            serde_json::from_str(raw).map_err(|e| format!("parse processor_config.json: {e}"))?;
        if let Some(m) = v.get("streaming_mode").and_then(|x| x.as_str()) {
            out.default_mode = m.to_string();
        }
        if let Some(obj) = v.get("streaming_modes").and_then(|x| x.as_object()) {
            let mut parsed = BTreeMap::new();
            for (k, arr) in obj {
                if let Some(pair) = arr.as_array()
                    && pair.len() == 2
                    && let (Some(c), Some(r)) = (pair[0].as_u64(), pair[1].as_u64())
                {
                    parsed.insert(k.clone(), (c as usize, r as usize));
                }
            }
            if !parsed.is_empty() {
                out.modes = parsed;
            }
        }
        Ok(out)
    }

    /// Resolves `(chunk_length, chunk_right_context)` for `mode`.
    pub fn sizes(&self, mode: DiarStreamMode) -> (usize, usize) {
        self.modes
            .get(mode.key())
            .copied()
            .unwrap_or_else(|| mode.default_sizes())
    }

    /// Maximum `(chunk_length + chunk_right_context)` across all modes.
    pub fn max_chunk_frames(&self) -> usize {
        self.modes.values().map(|&(c, r)| c + r).max().unwrap_or(13)
    }
}

/// Configuration for standalone `nvidia/Nemotron-3-Diarization`.
#[derive(Clone, Debug, PartialEq)]
pub struct StandaloneConfig {
    pub diar: DiarConfig,
    pub stream_cache: CacheConfig,
}

impl StandaloneConfig {
    /// Parses standalone `Nemotron3DiarizationForAudioFrameClassification` config.
    pub fn read(k: &mut Keys, max_frames: u64) -> Self {
        let top = At::top();
        let aud = top.child("audio_config");
        let head = top.child("head_config");
        let st = top.child("streaming_config");
        let encoder = AsrConfig::read_at(k, &aud, 1.0, max_frames);
        let offline = CacheConfig::read_with(k, &top, [340, 0, 40, 40, 300, 264]);
        let mut stream_cache = offline.clone();
        stream_cache.chunk_length = 9;
        stream_cache.chunk_left = 0;
        stream_cache.chunk_right = 4;
        stream_cache.fifo_length = k.read_or(&st, "fifo_length", 264);
        stream_cache.update_period = k.read_or(&st, "speaker_cache_update_period", 222);
        let diar = DiarConfig {
            encoder,
            head_hidden: k.read_or(&head, HIDDEN.name, 192),
            num_speakers: k.read_or(&head, "num_speakers", 8),
            cache: offline,
        };
        Self { diar, stream_cache }
    }

    /// Released `nvidia/Nemotron-3-Diarization` configuration.
    pub fn release(max_frames: u64) -> Self {
        let mut diar = DiarConfig::release(max_frames);
        diar.cache.chunk_length = 340;
        diar.cache.chunk_left = 0;
        diar.cache.chunk_right = 40;
        diar.cache.fifo_length = 40;
        diar.cache.update_period = 300;
        diar.cache.cache_length = 264;
        let mut stream_cache = diar.cache.clone();
        stream_cache.chunk_length = 9;
        stream_cache.chunk_left = 0;
        stream_cache.chunk_right = 4;
        stream_cache.fifo_length = 264;
        stream_cache.update_period = 222;
        Self { diar, stream_cache }
    }

    /// Tiny configuration for unit tests and parity checks.
    pub fn small() -> Self {
        let diar = DiarConfig::small();
        let stream_cache = diar.cache.clone();
        Self { diar, stream_cache }
    }

    /// Required encoder frame bound across offline and streaming steps.
    pub fn required_frames(&self, max_stream_chunk: usize) -> u64 {
        let off = &self.diar.cache;
        let off_max = off.cache_length
            + off.fifo_length
            + off.chunk_left
            + off.chunk_length
            + off.chunk_right;
        let st = &self.stream_cache;
        let st_max = st.cache_length + st.fifo_length + max_stream_chunk as u64;
        off_max.max(st_max)
    }
}

#[derive(Weights)]
struct SepQkvBlock<D: Dense = Linear> {
    #[shape(Hidden)]
    norm1: Norm,
    #[shape(Hidden)]
    norm1_bias: Vector,
    #[shape(Hidden, Hidden)]
    q_proj: D,
    #[shape(Hidden, Hidden)]
    k_proj: D,
    #[shape(Hidden, Hidden)]
    v_proj: D,
    #[shape(Hidden, Hidden)]
    o_proj: D,
    #[shape(Hidden)]
    o_bias: Vector,
    #[flatten]
    tail: BlockTail<D>,
}

/// Forward graph for standalone `Nemotron3DiarizationForAudioFrameClassification`.
pub fn program<D: Dense>(c: &StandaloneConfig) -> Graph {
    let d = &c.diar;
    let enc = &d.encoder;
    let m = Model::new(d.dims());
    let w: DiarModel<SepQkvBlock<D>, Linear> = declare(&m);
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
    let mut x = layer_norm(&embeds, &w.embed_norm, &w.embed_norm_bias, enc.eps);
    let flat = [FRAMES.into(), Hidden.into()];
    let hs = vec![FRAMES.into(), Heads.into(), HeadDim.into()];
    let scale = (enc.head_dim() as f32).sqrt().recip();
    let partial = rotary_dims(enc.head_dim(), enc.rotary_fraction).is_some();
    for b in &w.layers {
        let qkv = |h: &Tensor| {
            let q = b.q_proj.apply(h).reshape(hs.clone());
            let k = b.k_proj.apply(h).reshape(hs.clone());
            let v = b.v_proj.apply(h).reshape(hs.clone());
            [
                rotate(q, &pos, enc.rope_theta, partial),
                rotate(k, &pos, enc.rope_theta, partial),
                v,
            ]
        };
        let (lns, ws) = b
            .tail
            .parts((&b.norm1, &b.norm1_bias), (&b.o_proj, &b.o_bias));
        x = packed_block((&m, &bounds, &flat, scale, enc.eps), &x, qkv, lns, ws);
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

tessera_models_core::model_preset!(
    "nemotron3_diarization",
    small: || program::<Linear>(&StandaloneConfig::small()),
    forward: |n| program::<Linear>(&StandaloneConfig::release(n)),
);
