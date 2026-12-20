//! Weight offer adapter and mapping rules for `Nemotron3DiarizationForAudioFrameClassification`.

use std::sync::Arc;
use tessera_bundle_core::arch::push_rules;
use tessera_bundle_core::names::Rule;
use tessera_checkpoint::{Error as CpError, Offer, Slice};
use tessera_engine::Filed;

const UPSAMPLE_CONV: &str = "model.upsampler.conv.weight";

const LAYER_RULES: &str = "norm1=layer_norm1 norm1_bias=layer_norm1.bias \
    q_proj=self_attn.q_proj k_proj=self_attn.k_proj v_proj=self_attn.v_proj \
    o_proj=self_attn.o_proj o_bias=self_attn.o_proj.bias \
    norm2=layer_norm2 norm2_bias=layer_norm2.bias \
    fc1=mlp.fc1 fc1_bias=mlp.fc1.bias \
    fc2=mlp.fc2 fc2_bias=mlp.fc2.bias";

/// Flattens 1D upsampler conv to 2D while preserving EXLR8 trellis.
pub(crate) struct DiarOffer<'a> {
    inner: &'a dyn Offer,
    slices: Vec<Slice>,
}

impl<'a> DiarOffer<'a> {
    /// Wraps `inner`, flattening `model.upsampler.conv.weight` to 2D.
    pub(crate) fn wrap(inner: &'a dyn Offer) -> Self {
        let mut slices = inner.slices();
        for s in &mut slices {
            if s.name == UPSAMPLE_CONV
                && let [oc, ic, k] = *s.shape.as_slice()
            {
                s.shape = vec![oc, ic * k];
            }
        }
        Self { inner, slices }
    }
}

impl Offer for DiarOffer<'_> {
    fn slices(&self) -> Vec<Slice> {
        self.slices.clone()
    }

    fn floats(&self, name: &str) -> Result<Vec<f32>, CpError> {
        self.inner.floats(name)
    }

    fn packed(&self, name: &str) -> Result<Vec<u8>, CpError> {
        self.inner.packed(name)
    }

    fn filed(&self, name: &str) -> Option<Arc<dyn Filed>> {
        self.inner.filed(name)
    }

    tessera_checkpoint::forward_offer!(
        self.inner, name => name;
        packed_rows, packed_share, packed_axis, packed_axes, mixed_widths, share_align,
        is_decoded_float, input_scale,
    );
}

/// Weight mapping rules for `nemotron_diar::program`.
pub(crate) fn diar_rules(layers: u64) -> Vec<Rule> {
    let mut rules = Vec::new();
    push_rules(
        &mut rules,
        "",
        "model.audio_tower",
        "embed_norm=input_layer_norm embed_norm_bias=input_layer_norm.bias \
         final_norm=layer_norm final_norm_bias=layer_norm.bias",
    );
    for l in 0..layers as usize {
        push_rules(
            &mut rules,
            &format!("layers.{l}"),
            &format!("model.audio_tower.layers.{l}"),
            LAYER_RULES,
        );
    }
    push_rules(
        &mut rules,
        "",
        "model",
        "encoder_proj=proj encoder_proj_bias=proj.bias \
         subpixel=upsampler.conv subpixel_bias=upsampler.conv.bias",
    );
    push_rules(
        &mut rules,
        "",
        "classifier",
        "head_fc1=dense head_fc1_bias=dense.bias \
         head_out=out_proj head_out_bias=out_proj.bias",
    );
    rules
}
