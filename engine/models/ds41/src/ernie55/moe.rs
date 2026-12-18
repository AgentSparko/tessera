//! SiTU MLP and Latent MoE blocks for ERNIE 5.5 Flash.

use super::{Config, ROUTED_HIDDEN, SHARED_FFN};
use tessera_models_core::shared::{CodedExperts, ExpertSet, PlainExperts, Swiglu, cat};
use tessera_models_moe::kimi_k31::{eval_situ, situ_join};
use tessera_trace::DimName::*;
use tessera_trace::{Act, Embed, Linear, Model, Norm, Tensor, Vector, Weights};

/// Split-feature sigmoid router with bias and per-expert scale.
#[derive(Weights)]
pub struct SplitRouter {
    #[shape(Hidden, Experts)]
    pub router: Linear,
    #[shape(Hidden, Experts)]
    pub router_1: Linear,
    #[shape(Experts)]
    pub router_bias: Vector,
    #[shape(Experts, 1)]
    pub route_scale: Embed,
}

/// Latent MoE with split-feature router and per-expert scale.
#[derive(Weights)]
pub struct MoeOf<E: ExpertSet> {
    #[flatten]
    pub route: SplitRouter,
    #[shape(Hidden, ROUTED_HIDDEN)]
    pub down_proj: Linear,
    #[flatten]
    #[shape(ROUTED_HIDDEN)]
    pub experts: E,
    #[shape(ROUTED_HIDDEN)]
    pub routed_norm: Norm,
    #[shape(ROUTED_HIDDEN, Hidden)]
    pub up_proj: Linear,
    #[shape(Hidden, SHARED_FFN)]
    pub shared: Swiglu,
}

pub type Moe = MoeOf<PlainExperts>;
pub type RotatedMoe = MoeOf<CodedExperts>;

/// Layer feed-forward block.
pub enum FfnBlock<R: Routed> {
    Dense(Box<Swiglu>),
    Moe(Box<R>),
}

impl<R: Routed> FfnBlock<R> {
    pub(super) fn apply(&self, m: &Model, c: &Config, h: &Tensor) -> Tensor {
        match self {
            Self::Dense(mlp) => eval_situ(m, mlp, h, c.situ_beta, c.situ_linear_beta),
            Self::Moe(moe) => moe.apply(m, c, h),
        }
    }
}

/// Routed MoE block interface.
pub trait Routed: Weights {
    fn apply(&self, m: &Model, c: &Config, h: &Tensor) -> Tensor;
}

impl<E: ExpertSet> Routed for MoeOf<E> {
    fn apply(&self, m: &Model, c: &Config, h: &Tensor) -> Tensor {
        let lead_len = h.ty().rank() - 1;
        let lead = &h.ty().shape.0[..lead_len];
        let scores = h
            .matmul(&self.route.router)
            .act(Act::Sigmoid)
            .add(&h.matmul(&self.route.router_1).act(Act::Sigmoid));
        let ids = scores.add_vector(&self.route.router_bias).top_k(TopK);
        let per_exp = m
            .embed(&ids, &self.route.route_scale)
            .reshape(cat(lead, [TopK.into()]));
        let gates = scores.take(&ids).unit_sum().mul(&per_exp);
        let latent = h.matmul(&self.down_proj);
        let join = |g, u| situ_join(g, u, c.situ_beta, c.situ_linear_beta);
        let routed = self
            .experts
            .apply_with(m, &latent, [&ids, &gates], &join)
            .0
            .rms_norm(&self.routed_norm, c.eps)
            .matmul(&self.up_proj);
        routed.add(&eval_situ(
            m,
            &self.shared,
            h,
            c.situ_beta,
            c.situ_linear_beta,
        ))
    }
}
