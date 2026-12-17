//! DeepSeek-V4.1-Flash MoE: sqrt-softplus router and clamped SwiGLU.

use super::{Config, SHARED_FFN};
use tessera_models_core::shared::{CodedExperts, ExpertSet, PlainExperts, Swiglu, part};
use tessera_models_moe::glm53f::clamped_swiglu;
use tessera_trace::DimName::*;
use tessera_trace::{Act, Linear, Model, PathSeg, Tensor, Vector};

/// DeepSeek-V4.1 MoE with sqrt-softplus noaux_tc router and shared expert.
pub struct DsMoeOf<E: ExpertSet> {
    pub router: Linear,
    pub router_bias: Vector,
    pub router_bias_vl: Option<Vector>,
    pub experts: E,
    pub shared: Swiglu,
}

pub type Moe = DsMoeOf<PlainExperts>;
pub type RotatedMoe = DsMoeOf<CodedExperts>;

/// Routed MoE block interface.
pub trait Routed: Sized {
    fn declare(m: &Model, p: &mut Vec<PathSeg>, c: &Config) -> Self;
    fn apply(&self, m: &Model, c: &Config, h: &Tensor, vis_mask: Option<&Tensor>) -> Tensor;
}

impl<E: ExpertSet> Routed for DsMoeOf<E> {
    fn declare(m: &Model, p: &mut Vec<PathSeg>, c: &Config) -> Self {
        Self {
            router: part(m, p, "router", &[Hidden.into(), Experts.into()]),
            router_bias: part(m, p, "router_bias", &[Experts.into()]),
            router_bias_vl: c
                .multimodal
                .then(|| part(m, p, "router_bias_vl", &[Experts.into()])),
            experts: E::declare(m, p, &[Hidden.into()]),
            shared: part(m, p, "shared", &[Hidden.into(), SHARED_FFN.into()]),
        }
    }

    fn apply(&self, m: &Model, c: &Config, h: &Tensor, vis_mask: Option<&Tensor>) -> Tensor {
        let mut raw = h.matmul(&self.router);
        if (c.gate_temp - 1.0).abs() > f32::EPSILON {
            raw = raw.scale(1.0 / c.gate_temp);
        }
        // Exact 2^100 / 2^-50 rescaling avoids SignedSqrt's 1e-6 floor.
        const SQRT_UP: f32 = f32::from_bits(227u32 << 23);
        const SQRT_DN: f32 = f32::from_bits(77u32 << 23);
        let scores = raw
            .act(Act::Softplus)
            .scale(SQRT_UP)
            .act(Act::SignedSqrt)
            .scale(SQRT_DN);
        let biased = match (&self.router_bias_vl, vis_mask) {
            (Some(vl), Some(mask)) => {
                let axis = scores.ty().rank() as u32 - 1;
                let text_m = mask.expand(axis, Experts);
                let vl_m = mask.scale(-1.0).shift(1.0).expand(axis, Experts);
                scores
                    .add_vector(&self.router_bias)
                    .mul(&text_m)
                    .add(&scores.add_vector(vl).mul(&vl_m))
            }
            _ => scores.add_vector(&self.router_bias),
        };
        let ids = biased.top_k(TopK);
        let picked = scores.take(&ids);
        let gates = if c.norm_topk_prob && c.top_k > 1 {
            picked.unit_sum().scale(c.route_scale)
        } else {
            picked.scale(c.route_scale)
        };
        let lim = (c.swiglu_limit > 0.0).then_some(c.swiglu_limit);
        let join = |g: Tensor, u: Tensor| clamped_swiglu(g, u, lim);
        let (routed, _) = self.experts.apply_with(m, h, [&ids, &gates], &join);
        let sh = clamped_swiglu(h.matmul(&self.shared.gate), h.matmul(&self.shared.up), lim)
            .matmul(&self.shared.down);
        routed.add(&sh)
    }
}
