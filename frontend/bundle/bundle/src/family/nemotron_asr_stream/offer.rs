//! Weight offer adapter and mapping rules for `Nemotron3_5AsrForRNNT`.

use std::collections::HashMap;
use std::sync::Arc;
use tessera_bundle_core::arch::push_rules;
use tessera_bundle_core::names::Rule;
use tessera_checkpoint::{Error as CpError, Offer, Slice, Stored};
use tessera_engine::Filed;

const CONV_IN: &str = "encoder.subsampling.conv_in.weight";
const DW1: &str = "encoder.subsampling.layers.0.depthwise_conv.weight";
const PW1: &str = "encoder.subsampling.layers.0.pointwise_conv.weight";
const DW2: &str = "encoder.subsampling.layers.1.depthwise_conv.weight";
const PW2: &str = "encoder.subsampling.layers.1.pointwise_conv.weight";

const LAYER_RULES: &str = "norm_ff1=norm_feed_forward1 norm_ff1_bias=norm_feed_forward1.bias \
    ff1_l1=feed_forward1.linear1 ff1_l2=feed_forward1.linear2 \
    norm_attn=norm_self_att norm_attn_bias=norm_self_att.bias \
    q_proj=self_attn.q_proj k_proj=self_attn.k_proj v_proj=self_attn.v_proj \
    o_proj=self_attn.o_proj rel_k_proj=self_attn.relative_k_proj \
    bias_u=self_attn.bias_u bias_v=self_attn.bias_v \
    norm_conv=norm_conv norm_conv_bias=norm_conv.bias \
    pw1=conv.pointwise_conv1 dw_conv=conv.depthwise_conv \
    conv_norm=conv.norm conv_norm_bias=conv.norm.bias \
    pw2=conv.pointwise_conv2 \
    norm_ff2=norm_feed_forward2 norm_ff2_bias=norm_feed_forward2.bias \
    ff2_l1=feed_forward2.linear1 ff2_l2=feed_forward2.linear2 \
    norm_out=norm_out norm_out_bias=norm_out.bias";

/// Adapts HF conv shapes and LSTM weights, preserving EXLR8 trellis.
pub(crate) struct AsrStreamOffer<'a> {
    inner: &'a dyn Offer,
    slices: Vec<Slice>,
    aliases: HashMap<String, String>,
    dw_dims: HashMap<String, usize>,
    lstm_biases: HashMap<String, [String; 2]>,
}

fn is_pw_conv(name: &str) -> bool {
    name.ends_with(".conv.pointwise_conv1.weight") || name.ends_with(".conv.pointwise_conv2.weight")
}

fn is_dw_conv(name: &str) -> bool {
    name.ends_with(".conv.depthwise_conv.weight")
}

fn is_rel_bias(name: &str) -> bool {
    name.ends_with(".self_attn.bias_u") || name.ends_with(".self_attn.bias_v")
}

impl<'a> AsrStreamOffer<'a> {
    /// Wraps `inner`, normalizing conv shapes and LSTM weight layouts.
    pub(crate) fn wrap(inner: &'a dyn Offer) -> Self {
        let mut slices = inner.slices();
        let mut aliases = HashMap::new();
        let mut dw_dims = HashMap::new();
        let mut extra = Vec::new();
        let mut ih_biases: Vec<(usize, usize)> = Vec::new();
        for s in &mut slices {
            let name = s.name.as_str();
            if name == CONV_IN
                && let [oc, 1, 3, 3] = *s.shape.as_slice()
            {
                s.shape = vec![oc, 9];
            } else if (name == DW1 || name == DW2)
                && let [c, 1, 3, 3] = *s.shape.as_slice()
            {
                s.shape = vec![9 * c];
                s.stored = Stored::F32;
                dw_dims.insert(s.name.clone(), c);
            } else if (name == PW1 || name == PW2)
                && let [oc, ic, 1, 1] = *s.shape.as_slice()
            {
                s.shape = vec![oc, ic];
            } else if is_pw_conv(name)
                && let [oc, ic, 1] = *s.shape.as_slice()
            {
                // Squeeze HF 3D pointwise conv while keeping EXLR8 2D.
                s.shape = vec![oc, ic];
            } else if is_dw_conv(name)
                && let [c, 1, k] = *s.shape.as_slice()
            {
                s.shape = vec![c, k];
            } else if is_rel_bias(name)
                && let [h, d] = *s.shape.as_slice()
            {
                s.shape = vec![h * d];
            } else if let Some(rest) = name.strip_prefix("decoder.lstm.weight_ih_l")
                && let Ok(l) = rest.parse::<usize>()
            {
                let vname = format!("decoder.lstm.ih_l{l}.weight");
                aliases.insert(vname.clone(), s.name.clone());
                extra.push(Slice {
                    name: vname,
                    shape: s.shape.clone(),
                    stored: s.stored,
                });
            } else if let Some(rest) = name.strip_prefix("decoder.lstm.weight_hh_l")
                && let Ok(l) = rest.parse::<usize>()
            {
                let vname = format!("decoder.lstm.hh_l{l}.weight");
                aliases.insert(vname.clone(), s.name.clone());
                extra.push(Slice {
                    name: vname,
                    shape: s.shape.clone(),
                    stored: s.stored,
                });
            } else if let Some(rest) = name.strip_prefix("decoder.lstm.bias_ih_l")
                && let Ok(l) = rest.parse::<usize>()
                && let [w] = *s.shape.as_slice()
            {
                ih_biases.push((l, w));
            }
        }
        slices.extend(extra);
        let mut lstm_biases = HashMap::new();
        for (l, w) in ih_biases {
            let vname = format!("decoder.lstm.bias_l{l}");
            lstm_biases.insert(
                vname.clone(),
                [
                    format!("decoder.lstm.bias_ih_l{l}"),
                    format!("decoder.lstm.bias_hh_l{l}"),
                ],
            );
            slices.push(Slice {
                name: vname,
                shape: vec![w],
                stored: Stored::F32,
            });
        }
        Self {
            inner,
            slices,
            aliases,
            dw_dims,
            lstm_biases,
        }
    }

    fn real_name<'b>(&'b self, name: &'b str) -> &'b str {
        self.aliases.get(name).map_or(name, String::as_str)
    }
}

impl Offer for AsrStreamOffer<'_> {
    fn slices(&self) -> Vec<Slice> {
        self.slices.clone()
    }

    fn floats(&self, name: &str) -> Result<Vec<f32>, CpError> {
        if let Some(&c) = self.dw_dims.get(name) {
            let raw = self.inner.floats(name)?;
            let mut out = vec![0.0f32; 9 * c];
            for ch in 0..c {
                for k in 0..9 {
                    out[k * c + ch] = raw[ch * 9 + k];
                }
            }
            return Ok(out);
        }
        if let Some([ih, hh]) = self.lstm_biases.get(name) {
            let a = self.inner.floats(ih)?;
            let b = self.inner.floats(hh)?;
            let mut out = Vec::with_capacity(a.len());
            for (&x, &y) in a.iter().zip(&b) {
                out.push(x + y);
            }
            return Ok(out);
        }
        self.inner.floats(self.real_name(name))
    }

    fn packed(&self, name: &str) -> Result<Vec<u8>, CpError> {
        if self.dw_dims.contains_key(name) || self.lstm_biases.contains_key(name) {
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
        if self.dw_dims.contains_key(name) || self.lstm_biases.contains_key(name) {
            return None;
        }
        self.inner.filed(self.real_name(name))
    }

    fn input_scale(&self, name: &str) -> Option<f32> {
        if self.dw_dims.contains_key(name) || self.lstm_biases.contains_key(name) {
            return None;
        }
        self.inner.input_scale(self.real_name(name))
    }

    tessera_checkpoint::forward_offer!(
        self.inner, name => self.real_name(name);
        packed_rows, packed_share, packed_axis, packed_axes, mixed_widths, share_align,
        is_decoded_float,
    );
}

/// Weight mapping rules for `subsampling_program`.
pub(crate) fn sub_rules() -> Vec<Rule> {
    let mut rules = Vec::new();
    push_rules(
        &mut rules,
        "",
        "encoder.subsampling",
        "conv_in conv_in_bias=conv_in.bias \
         dw1=layers.0.depthwise_conv dw1_bias=layers.0.depthwise_conv.bias \
         pw1=layers.0.pointwise_conv pw1_bias=layers.0.pointwise_conv.bias \
         dw2=layers.1.depthwise_conv dw2_bias=layers.1.depthwise_conv.bias \
         pw2=layers.1.pointwise_conv pw2_bias=layers.1.pointwise_conv.bias \
         linear linear_bias=linear.bias",
    );
    rules
}

/// Weight mapping rules for `encoder_program`.
pub(crate) fn enc_rules(layers: u64) -> Vec<Rule> {
    let mut rules = Vec::new();
    for l in 0..layers as usize {
        push_rules(
            &mut rules,
            &format!("layers.{l}"),
            &format!("encoder.layers.{l}"),
            LAYER_RULES,
        );
    }
    push_rules(
        &mut rules,
        "",
        "prompt_projector",
        "prompt_l1=linear_1 prompt_l1_bias=linear_1.bias \
         prompt_l2=linear_2 prompt_l2_bias=linear_2.bias",
    );
    rules.push(("enc_proj".into(), "encoder_projector".into()));
    rules.push(("enc_proj_bias".into(), "encoder_projector.bias".into()));
    rules
}

/// Weight mapping rules for `decoder_program`.
pub(crate) fn dec_rules(dec_layers: u64) -> Vec<Rule> {
    let mut rules = Vec::new();
    for l in 0..dec_layers as usize {
        rules.push((format!("layers.{l}.ih"), format!("decoder.lstm.ih_l{l}")));
        rules.push((format!("layers.{l}.hh"), format!("decoder.lstm.hh_l{l}")));
        rules.push((
            format!("layers.{l}.bias"),
            format!("decoder.lstm.bias_l{l}"),
        ));
    }
    push_rules(
        &mut rules,
        "",
        "decoder",
        "proj=decoder_projector proj_bias=decoder_projector.bias",
    );
    rules
}

/// Weight mapping rules for `joint_program`.
pub(crate) fn joint_rules() -> Vec<Rule> {
    let mut rules = Vec::new();
    push_rules(&mut rules, "", "joint", "head head_bias=head.bias");
    rules
}
