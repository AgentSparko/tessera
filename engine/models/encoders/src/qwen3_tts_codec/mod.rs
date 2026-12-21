//! Qwen3-TTS 12Hz speech tokenizer and ECAPA-TDNN speaker encoder graphs.

tessera_automod::dir!("src/qwen3_tts_codec", private);

pub use crate::audio_codec::{
    BATCH, FRAMES, STRIDE, causal_conv_ids as causal_ids, f32_to_s16, slot_axes,
};
pub use decode::decode_program;
pub use dsp::{MEL_BINS, mel_24k};
pub use encode::encode_program;
pub use rvq::{
    CodebookTable, SplitRvq, down_ids, offset_codes, reflect_ids, rvq_encode, tail_conv_ids,
};
pub use speaker::speaker_program;

use crate::audio_codec::{bigvgan_state_floats, checked_hop, decoder_tail_specs, tail_ids_len};

/// Native PCM sample rate in Hz.
pub const SAMPLE_RATE: u32 = 24_000;

/// Architecture parameters for `Qwen3TTSTokenizerV2Model`.
#[derive(Clone, Debug, PartialEq)]
pub struct CodecConfig {
    pub codebook_dim: u64,
    pub vq_dim: u64,
    pub latent: u64,
    pub pre_hidden: u64,
    pub pre_ffn: u64,
    pub pre_heads: u64,
    pub pre_head_dim: u64,
    pub pre_layers: usize,
    pub pre_window: u64,
    pub up_ratios: [u64; 2],
    pub decoder_dim: u64,
    pub dec_rates: [u64; 4],
    pub dilations: [u64; 3],
    pub codebooks: u64,
    pub codebook_size: u64,
    pub rope_theta: f32,
    pub rms_eps: f32,
    pub ln_eps: f32,
    pub context_bound: u64,
    pub enc_filters: u64,
    pub enc_strides: [u64; 4],
    pub enc_hidden: u64,
    pub enc_ffn: u64,
    pub enc_heads: u64,
    pub enc_head_dim: u64,
    pub enc_layers: usize,
    pub enc_compress: u64,
    pub enc_ln_eps: f32,
    pub enc_rope_theta: f32,
}

impl CodecConfig {
    /// Production 12Hz 24 kHz tokenizer configuration.
    pub fn release() -> Self {
        Self {
            codebook_dim: 512,
            vq_dim: 256,
            latent: 1024,
            pre_hidden: 512,
            pre_ffn: 1024,
            pre_heads: 16,
            pre_head_dim: 64,
            pre_layers: 8,
            pre_window: 72,
            up_ratios: [2, 2],
            decoder_dim: 1536,
            dec_rates: [8, 5, 4, 3],
            dilations: [1, 3, 9],
            codebooks: 16,
            codebook_size: 2048,
            rope_theta: 10_000.0,
            rms_eps: 1e-5,
            ln_eps: 1e-6,
            context_bound: 65_536,
            enc_filters: 64,
            enc_strides: [4, 5, 6, 8],
            enc_hidden: 512,
            enc_ffn: 2048,
            enc_heads: 8,
            enc_head_dim: 64,
            enc_layers: 8,
            enc_compress: 2,
            enc_ln_eps: 1e-5,
            enc_rope_theta: 10_000.0,
        }
    }

    /// Tiny geometry for fast synthetic parity tests.
    pub fn small() -> Self {
        Self {
            codebook_dim: 16,
            vq_dim: 8,
            latent: 32,
            pre_hidden: 16,
            pre_ffn: 32,
            pre_heads: 2,
            pre_head_dim: 8,
            pre_layers: 1,
            pre_window: 4,
            decoder_dim: 32,
            dec_rates: [2, 2, 2, 2],
            dilations: [1, 2, 3],
            codebooks: 4,
            codebook_size: 16,
            context_bound: 256,
            enc_filters: 8,
            enc_strides: [2, 2, 2, 4],
            enc_hidden: 16,
            enc_ffn: 32,
            enc_heads: 2,
            enc_head_dim: 8,
            enc_layers: 1,
            ..Self::release()
        }
    }

    /// Decoder channel progression across the four upsample blocks.
    pub fn dec_channels(&self) -> [u64; 5] {
        [
            self.decoder_dim,
            self.decoder_dim / 2,
            self.decoder_dim / 4,
            self.decoder_dim / 8,
            self.decoder_dim / 16,
        ]
    }

    /// Encoder channel progression across the four SEANet stages.
    pub fn enc_channels(&self) -> [u64; 5] {
        [
            self.enc_filters,
            self.enc_filters * 2,
            self.enc_filters * 4,
            self.enc_filters * 8,
            self.enc_filters * 16,
        ]
    }

    /// PCM samples per codec frame.
    pub fn frame_samples(&self) -> usize {
        checked_hop(
            self.up_ratios.iter().product(),
            &self.dec_rates,
            2,
            &self.enc_strides,
        )
    }

    /// Combined rows in `decoder.quantizer.projected_codes`.
    pub fn total_codes(&self) -> u64 {
        self.codebooks * self.codebook_size
    }

    /// `(mult, pad)` pairs slicing decoder conv tails directly from `x`.
    pub(crate) fn tail_specs(&self) -> Vec<(u64, u64)> {
        let start = self.up_ratios[0] * self.up_ratios[1];
        decoder_tail_specs(start, &self.dec_rates, &self.dilations)
    }

    /// Total per-batch entries in the packed decoder tail-gather table.
    pub fn tail_ids_per_batch(&self) -> usize {
        tail_ids_len(&self.tail_specs())
    }

    /// Packed streaming conv and carry floats per decoder slot.
    pub fn state_floats(&self) -> usize {
        2 * self.codebook_dim as usize
            + bigvgan_state_floats(self.latent, &self.dec_channels(), &self.dilations)
    }
}

/// Architecture parameters for `Qwen3TTSSpeakerEncoder` (ECAPA-TDNN).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpeakerConfig {
    pub mel_dim: u64,
    pub enc_dim: u64,
    pub channels: [u64; 5],
    pub kernels: [u64; 5],
    pub dilations: [u64; 5],
    pub attention_channels: u64,
    pub res2net_scale: u64,
    pub se_channels: u64,
}

impl SpeakerConfig {
    /// Production 24 kHz ECAPA-TDNN speaker encoder configuration.
    pub fn release() -> Self {
        Self {
            mel_dim: 128,
            enc_dim: 2048,
            channels: [512, 512, 512, 512, 1536],
            kernels: [5, 3, 3, 3, 1],
            dilations: [1, 2, 3, 4, 1],
            attention_channels: 128,
            res2net_scale: 8,
            se_channels: 128,
        }
    }

    /// Tiny ECAPA-TDNN geometry for fast synthetic parity tests.
    pub fn small() -> Self {
        Self {
            mel_dim: 16,
            enc_dim: 32,
            channels: [16, 16, 16, 16, 48],
            kernels: [5, 3, 3, 3, 1],
            dilations: [1, 2, 3, 4, 1],
            attention_channels: 8,
            res2net_scale: 4,
            se_channels: 8,
        }
    }
}
