//! DeepSeek-V4.1-Flash MoE: sqrt-softplus router and clamped SwiGLU.

use super::{Config, SHARED_FFN};
use tessera_models_core::shared::{CodedExperts, ExpertSet, PlainExperts, Swiglu, cat, part};
use tessera_models_moe::glm53f::clamped_swiglu;
use tessera_trace::DimName::*;
use tessera_trace::{Act, DType, DimExpr, Linear, Model, PathSeg, Tensor, Vector};

/// DeepSeek-V4.1-Flash-1214 BOS-spine experts (22 experts, 19 layers).
pub(super) const DS41_1214_GUARD: &[(usize, &[usize])] = &[
    (15, &[355]),
    (16, &[3]),
    (18, &[147]),
    (20, &[180]),
    (21, &[320]),
    (22, &[121]),
    (23, &[268]),
    (24, &[339]),
    (25, &[244]),
    (26, &[170]),
    (27, &[223]),
    (28, &[7]),
    (29, &[18, 243]),
    (30, &[50]),
    (31, &[370]),
    (33, &[332]),
    (34, &[344]),
    (35, &[282, 316, 364]),
    (37, &[290]),
];

/// Penalty added on non-BOS rows for guarded experts.
pub(super) const GUARD_PENALTY: f32 = -1.0e9;

/// Per-layer non-BOS router guard for BOS-sink experts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NonBosGuard {
    pub bos_token: u32,
    pub layers: Vec<(usize, Vec<usize>)>,
}

impl NonBosGuard {
    /// Guard table for `DeepSeek-V4.1-Flash-1214`.
    pub fn ds41_1214(bos_token: u32) -> Self {
        let mut layers = Vec::with_capacity(DS41_1214_GUARD.len());
        for &(layer, experts) in DS41_1214_GUARD {
            layers.push((layer, experts.to_vec()));
        }
        Self { bos_token, layers }
    }

    /// Guarded expert indices for `layer`.
    pub fn experts_at(&self, layer: usize) -> &[usize] {
        for (l, ex) in &self.layers {
            if *l == layer {
                return ex;
            }
        }
        &[]
    }

    /// Penalty vector for `layer`, or `None` if unguarded.
    pub fn table(&self, layer: usize, experts: usize) -> Option<Vec<f32>> {
        let masked = self.experts_at(layer);
        if masked.is_empty() {
            return None;
        }
        let mut out = vec![0.0f32; experts];
        for &e in masked {
            assert!(e < experts, "guarded expert {e} out of range 0..{experts}");
            out[e] = GUARD_PENALTY;
        }
        Some(out)
    }

    /// Canonical 64-bit digest of BOS token, penalty, and expert table.
    pub fn digest(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut mix = |bytes: &[u8]| {
            for &b in bytes {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
        };
        mix(&[1]);
        mix(&self.bos_token.to_le_bytes());
        mix(&GUARD_PENALTY.to_bits().to_le_bytes());
        let mut sorted: Vec<(usize, Vec<usize>)> = self
            .layers
            .iter()
            .map(|(l, ex)| {
                let mut e = ex.clone();
                e.sort_unstable();
                e.dedup();
                (*l, e)
            })
            .collect();
        sorted.sort_unstable_by_key(|(l, _)| *l);
        for (l, ex) in sorted {
            mix(&(l as u64).to_le_bytes());
            mix(&(ex.len() as u64).to_le_bytes());
            for e in ex {
                mix(&(e as u64).to_le_bytes());
            }
        }
        h.max(1)
    }
}

/// Indicator tensor: `0` on `bos` rows, `1` elsewhere.
pub(super) fn non_bos_mask(tokens: &Tensor, bos: u32, lead: &[DimExpr]) -> Tensor {
    let tf = tokens.cast(DType::F32);
    let d = if bos == 0 {
        tf
    } else {
        let s = tf.shift(-(bos as f32));
        s.mul(&s)
    };
    d.min(1.0).reshape(cat(lead, [1u64.into()]))
}

/// DeepSeek-V4.1 MoE with sqrt-softplus noaux_tc router and shared expert.
pub struct DsMoeOf<E: ExpertSet> {
    pub router: Linear,
    pub router_bias: Vector,
    pub router_bias_vl: Option<Vector>,
    pub router_guard: Option<Vector>,
    pub experts: E,
    pub shared: Swiglu,
}

pub type Moe = DsMoeOf<PlainExperts>;
pub type RotatedMoe = DsMoeOf<CodedExperts>;

/// Routed MoE block interface.
pub trait Routed: Sized {
    fn declare(m: &Model, p: &mut Vec<PathSeg>, c: &Config, layer: usize) -> Self;
    fn apply(
        &self,
        m: &Model,
        c: &Config,
        h: &Tensor,
        vis_mask: Option<&Tensor>,
        tokens: Option<&Tensor>,
    ) -> Tensor;
}

impl<E: ExpertSet> Routed for DsMoeOf<E> {
    fn declare(m: &Model, p: &mut Vec<PathSeg>, c: &Config, layer: usize) -> Self {
        Self {
            router: part(m, p, "router", &[Hidden.into(), Experts.into()]),
            router_bias: part(m, p, "router_bias", &[Experts.into()]),
            router_bias_vl: c
                .multimodal
                .then(|| part(m, p, "router_bias_vl", &[Experts.into()])),
            router_guard: c
                .non_bos_guard
                .as_ref()
                .is_some_and(|g| !g.experts_at(layer).is_empty())
                .then(|| part(m, p, "router_guard", &[Experts.into()])),
            experts: E::declare(m, p, &[Hidden.into()]),
            shared: part(m, p, "shared", &[Hidden.into(), SHARED_FFN.into()]),
        }
    }

    fn apply(
        &self,
        m: &Model,
        c: &Config,
        h: &Tensor,
        vis_mask: Option<&Tensor>,
        tokens: Option<&Tensor>,
    ) -> Tensor {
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
        let biased = match (&self.router_guard, &c.non_bos_guard, tokens) {
            (Some(guard), Some(cfg_g), Some(toks)) => {
                let rank = scores.ty().rank();
                let lead = &scores.ty().shape.0[..rank - 1];
                let nb = non_bos_mask(toks, cfg_g.bos_token, lead);
                let nb_e = nb.expand((rank - 1) as u32, Experts);
                biased.add(&nb_e.mul_vector(guard))
            }
            _ => biased,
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
