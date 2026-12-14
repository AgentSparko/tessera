//! DeepSeek-V4.1-Flash MoE: sqrt-softplus router and clamped SwiGLU.

use super::{Config, SHARED_FFN};
use crate::glm53f::clamped_swiglu;
use tessera_models_core::shared::{CodedExperts, ExpertSet, PlainExperts, Swiglu};
use tessera_trace::DimName::*;
use tessera_trace::{Act, Linear, Model, Tensor, Vector, Weights};

/// DeepSeek-V4.1 MoE with sqrt-softplus noaux_tc router and shared expert.
#[derive(Weights)]
pub struct DsMoeOf<E: ExpertSet> {
    #[shape(Hidden, Experts)]
    pub router: Linear,
    #[shape(Experts)]
    pub router_bias: Vector,
    #[flatten]
    #[shape(Hidden)]
    pub experts: E,
    #[shape(Hidden, SHARED_FFN)]
    pub shared: Swiglu,
}

pub type Moe = DsMoeOf<PlainExperts>;
pub type RotatedMoe = DsMoeOf<CodedExperts>;

/// Routed MoE block interface.
pub trait Routed: Weights {
    fn apply(&self, m: &Model, c: &Config, h: &Tensor) -> Tensor;
}

impl<E: ExpertSet> Routed for DsMoeOf<E> {
    fn apply(&self, m: &Model, c: &Config, h: &Tensor) -> Tensor {
        let mut raw = h.matmul(&self.router);
        if (c.gate_temp - 1.0).abs() > f32::EPSILON {
            raw = raw.scale(1.0 / c.gate_temp);
        }
        let scores = raw.act(Act::Softplus).act(Act::SignedSqrt);
        let ids = scores.add_vector(&self.router_bias).top_k(TopK);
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
