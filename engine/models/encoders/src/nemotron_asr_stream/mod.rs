//! Nemotron-3.5-ASR-Streaming-0.6B Cache-Aware FastConformer and RNN-T model.

pub mod decode;
pub mod graphs;
pub mod mel;

pub use graphs::{
    BATCH, CACHE_LEN, FRAMES, N1, N2, P0_IN, PAD1, PAD2, POS_LEN, decoder_program, encoder_program,
    joint_program, subsampling_program,
};

use graphs::{
    CONV_K, CONV_PAD, CONV_PW1, DEC_GATES, DEC_HID, DEC_LAYERS, DW2D_W, F1, F2, F3, PROMPT_IN,
    PROMPT_MID, PROMPTS, RNNT_VOCAB, SUB_CH, SUB_OUT,
};
use serde_json::json;
use tessera_models_core::keys::{At, Keys};
use tessera_trace::DimName::*;
use tessera_trace::hf::*;
use tessera_trace::{Dim, Linear};

/// Configuration for the 24-layer cache-aware FastConformer encoder.
#[derive(Clone, Debug, PartialEq)]
pub struct EncoderConfig {
    pub hidden: u64,
    pub layers: u64,
    pub heads: u64,
    pub kv_heads: u64,
    pub ffn: u64,
    pub mel_bins: u64,
    pub subsampling_factor: u64,
    pub subsampling_channels: u64,
    pub subsampling_kernel: u64,
    pub subsampling_stride: u64,
    pub conv_kernel: u64,
    pub sliding_window: u64,
    pub max_positions: u64,
    pub scale_input: bool,
    pub default_lookahead: usize,
    pub supported_lookaheads: Vec<usize>,
    pub eps: f32,
    pub max_frames: u64,
}

impl EncoderConfig {
    /// Parses `encoder_config` from `config.json`.
    pub fn read(k: &mut Keys, max_frames: u64) -> Self {
        let at = At::top().child("encoder_config");
        k.fix(&at, HIDDEN_ACT.name, json!("silu"));
        let heads: u64 = k.read(&at, HEADS);
        let supported: Vec<u64> =
            k.read_or(&at, "supported_num_lookahead_tokens", vec![3, 0, 6, 13]);
        Self {
            hidden: k.read(&at, HIDDEN),
            layers: k.read(&at, LAYERS),
            heads,
            kv_heads: k.read_or(&at, KV_HEADS, heads),
            ffn: k.read(&at, FFN),
            mel_bins: k.read_or(&at, "num_mel_bins", 128),
            subsampling_factor: k.read_or(&at, "subsampling_factor", 8),
            subsampling_channels: k.read_or(&at, "subsampling_conv_channels", 256),
            subsampling_kernel: k.read_or(&at, "subsampling_conv_kernel_size", 3),
            subsampling_stride: k.read_or(&at, "subsampling_conv_stride", 2),
            conv_kernel: k.read_or(&at, "conv_kernel_size", 9),
            sliding_window: k.read_or(&at, "sliding_window", 57),
            max_positions: k.read_or(&at, "max_position_embeddings", 5000),
            scale_input: k.read_or(&at, "scale_input", false),
            default_lookahead: k.read_or(&at, "default_num_lookahead_tokens", 3u64) as usize,
            supported_lookaheads: supported.into_iter().map(|v| v as usize).collect(),
            eps: 1e-5,
            max_frames,
        }
    }

    /// Release configuration for `nvidia/nemotron-3.5-asr-streaming-0.6b`.
    pub fn release(max_frames: u64) -> Self {
        Self {
            hidden: 1024,
            layers: 24,
            heads: 8,
            kv_heads: 8,
            ffn: 4096,
            mel_bins: 128,
            subsampling_factor: 8,
            subsampling_channels: 256,
            subsampling_kernel: 3,
            subsampling_stride: 2,
            conv_kernel: 9,
            sliding_window: 57,
            max_positions: 5000,
            scale_input: false,
            default_lookahead: 3,
            supported_lookaheads: vec![3, 0, 6, 13],
            eps: 1e-5,
            max_frames,
        }
    }

    pub fn head_dim(&self) -> u64 {
        self.hidden / self.heads
    }

    /// Frequency bins after each stride-2 causal Conv2d stage.
    pub fn sub_freq_dims(&self) -> [u64; 3] {
        let step = |f: u64| {
            let pad = (self.subsampling_kernel - 1) + (self.subsampling_stride - 1);
            (f + pad - self.subsampling_kernel) / self.subsampling_stride + 1
        };
        let f1 = step(self.mel_bins);
        let f2 = step(f1);
        let f3 = step(f2);
        [f1, f2, f3]
    }

    /// Linear input width after 8x subsampling (`channels * f3`).
    pub fn sub_out_dim(&self) -> u64 {
        let [_, _, f3] = self.sub_freq_dims();
        self.subsampling_channels * f3
    }

    /// Encoder frames per streaming chunk for `lookahead`.
    pub fn chunk_enc_frames(&self, lookahead: usize) -> usize {
        lookahead + 1
    }

    /// Mel frames required for the first streaming chunk.
    pub fn first_chunk_mels(&self, lookahead: usize) -> usize {
        1 + self.subsampling_factor as usize * lookahead
    }

    /// Mel frames required for each subsequent streaming chunk.
    pub fn step_chunk_mels(&self, lookahead: usize) -> usize {
        self.subsampling_factor as usize * (lookahead + 1)
    }

    /// Cache capacity in frames (`sliding_window - 1`).
    pub fn cache_cap(&self) -> usize {
        (self.sliding_window as usize).saturating_sub(1)
    }

    /// Dimensions declared by `subsampling_program`.
    pub fn sub_dims(&self) -> Vec<Dim> {
        let [f1, f2, f3] = self.sub_freq_dims();
        let max_t0 = self.max_frames * self.subsampling_factor + self.subsampling_kernel;
        let max_t1 = max_t0 / self.subsampling_stride + 2;
        let max_t2 = max_t1 / self.subsampling_stride + 2;
        let t_cache = self.subsampling_kernel - self.subsampling_stride;
        vec![
            Dim::bounded(P0_IN, 1 + (max_t0 + t_cache) * self.mel_bins),
            Dim::bounded(N1, max_t1 * f1),
            Dim::bounded(N2, max_t2 * f2),
            Dim::bounded(FRAMES, self.max_frames),
            Dim::bounded(PAD1, 1 + t_cache * f1),
            Dim::bounded(PAD2, 1 + t_cache * f2),
            Dim::fixed(F1, f1),
            Dim::fixed(F2, f2),
            Dim::fixed(F3, f3),
            Dim::fixed(SUB_CH, self.subsampling_channels),
            Dim::fixed(DW2D_W, 9 * self.subsampling_channels),
            Dim::fixed(SUB_OUT, self.sub_out_dim()),
            Dim::fixed(Hidden, self.hidden),
        ]
    }
}

/// Full configuration for `Nemotron3_5AsrForRNNT`.
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub encoder: EncoderConfig,
    pub vocab_size: u64,
    pub blank_token_id: u32,
    pub decoder_hidden: u64,
    pub decoder_layers: u64,
    pub num_prompts: u64,
    pub default_prompt_id: usize,
    pub prompt_intermediate: u64,
    pub max_symbols_per_step: usize,
    /// Stream limit per encoder, decoder, or joint launch.
    pub max_batch: u64,
}

impl Config {
    /// Parses `Nemotron3_5AsrForRNNT` `config.json`.
    pub fn read(k: &mut Keys, max_frames: u64) -> Self {
        let top = At::top();
        k.fix(&top, HIDDEN_ACT.name, json!("relu"));
        let vocab: u64 = k.read(&top, VOCAB);
        Self {
            encoder: EncoderConfig::read(k, max_frames),
            vocab_size: vocab,
            blank_token_id: k.read_or(&top, "blank_token_id", vocab - 1) as u32,
            decoder_hidden: k.read_or(&top, "decoder_hidden_size", 640),
            decoder_layers: k.read_or(&top, "num_decoder_layers", 2),
            num_prompts: k.read_or(&top, "num_prompts", 128),
            default_prompt_id: k.read_or(&top, "default_prompt_id", 101u64) as usize,
            prompt_intermediate: k.read_or(&top, "prompt_intermediate_size", 2048),
            max_symbols_per_step: k.read_or(&top, "max_symbols_per_step", 10u64) as usize,
            max_batch: 1,
        }
    }

    /// Release configuration for `nvidia/nemotron-3.5-asr-streaming-0.6b`.
    pub fn release(max_frames: u64) -> Self {
        Self {
            encoder: EncoderConfig::release(max_frames),
            vocab_size: 13_088,
            blank_token_id: 13_087,
            decoder_hidden: 640,
            decoder_layers: 2,
            num_prompts: 128,
            default_prompt_id: 101,
            prompt_intermediate: 2048,
            max_symbols_per_step: 10,
            max_batch: 1,
        }
    }

    /// Small synthetic configuration for fast unit and lowering tests.
    pub fn small() -> Self {
        let mut enc = EncoderConfig::release(16);
        enc.hidden = 32;
        enc.layers = 2;
        enc.heads = 4;
        enc.kv_heads = 4;
        enc.ffn = 64;
        enc.mel_bins = 16;
        enc.subsampling_channels = 16;
        enc.conv_kernel = 5;
        enc.sliding_window = 9;
        enc.default_lookahead = 1;
        enc.supported_lookaheads = vec![1, 0];
        Self {
            encoder: enc,
            vocab_size: 32,
            blank_token_id: 31,
            decoder_hidden: 16,
            decoder_layers: 2,
            num_prompts: 8,
            default_prompt_id: 0,
            prompt_intermediate: 24,
            max_symbols_per_step: 5,
            max_batch: 1,
        }
    }

    /// Dimensions declared by `encoder_program`.
    pub fn encoder_dims(&self) -> Vec<Dim> {
        let e = &self.encoder;
        let hd = e.head_dim();
        assert!(e.hidden.is_multiple_of(e.heads) && hd.is_multiple_of(4));
        let max_cache = e.sliding_window.saturating_sub(1).max(1);
        let max_pos = 2 * (e.max_frames + max_cache);
        vec![
            Dim::bounded(BATCH, self.max_batch),
            Dim::bounded(FRAMES, e.max_frames),
            Dim::bounded(CACHE_LEN, max_cache),
            Dim::bounded(POS_LEN, max_pos),
            Dim::fixed(Hidden, e.hidden),
            Dim::fixed(Ffn, e.ffn),
            Dim::fixed(Heads, e.heads),
            Dim::fixed(HeadDim, hd),
            Dim::fixed(Layers, e.layers),
            Dim::fixed(CONV_PW1, 2 * e.hidden),
            Dim::fixed(CONV_K, e.conv_kernel),
            Dim::fixed(CONV_PAD, e.conv_kernel - 1),
            Dim::fixed(PROMPTS, self.num_prompts),
            Dim::fixed(PROMPT_IN, e.hidden + self.num_prompts),
            Dim::fixed(PROMPT_MID, self.prompt_intermediate),
            Dim::fixed(DEC_HID, self.decoder_hidden),
        ]
    }

    /// Dimensions declared by `decoder_program`.
    pub fn decoder_dims(&self) -> Vec<Dim> {
        vec![
            Dim::bounded(BATCH, self.max_batch),
            Dim::fixed(DEC_HID, self.decoder_hidden),
            Dim::fixed(DEC_GATES, 4 * self.decoder_hidden),
            Dim::fixed(DEC_LAYERS, self.decoder_layers),
        ]
    }

    /// Dimensions declared by `joint_program`.
    pub fn joint_dims(&self) -> Vec<Dim> {
        vec![
            Dim::bounded(BATCH, self.max_batch),
            Dim::fixed(DEC_HID, self.decoder_hidden),
            Dim::fixed(RNNT_VOCAB, self.vocab_size),
        ]
    }
}

tessera_models_core::model_preset!(
    "nemotron_asr_stream_sub",
    small: || subsampling_program(&Config::small().encoder),
    forward: |n| subsampling_program(&EncoderConfig::release(n)),
);

tessera_models_core::model_preset!(
    "nemotron_asr_stream_enc",
    small: || encoder_program::<Linear>(&Config::small()),
    forward: |n| encoder_program::<Linear>(&Config::release(n)),
);

tessera_models_core::model_preset!(
    "nemotron_asr_stream_dec",
    small: || decoder_program(&Config::small()),
    forward: |_| decoder_program(&Config::release(1)),
);

tessera_models_core::model_preset!(
    "nemotron_asr_stream_joint",
    small: || joint_program(&Config::small()),
    forward: |_| joint_program(&Config::release(1)),
);
