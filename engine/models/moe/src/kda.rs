//! Kimi Delta Attention parts that several models share.

use tessera_models_core::keys::Keys;
use tessera_models_core::shared::{Dense, NormGate, cat, norm_gate};
use tessera_trace::{Act, DimExpr, DimName, Kept, Linear, Model, Taps, Tensor, Vector};

/// The `f_b` projection with the vector-decay gate.
pub(crate) const KDA_DECAY: &str = "kda_decay";
const L2_EPS: f32 = 1e-6;

/// Short-conv caches, delta state, and row slots and positions.
pub(crate) type Step<'a> = Option<([&'a Kept; 3], &'a Kept, [&'a Tensor; 2])>;

/// Head count and head width names.
pub(crate) type HeadDims = [DimName; 2];

/// Checks KDA gate ranks are in `1..=min(hidden, heads * head_dim)`.
pub(crate) fn check_gate_ranks(
    k: &mut Keys,
    ranks: Option<[u64; 2]>,
    hidden: u64,
    heads: u64,
    head_dim: u64,
) {
    let Some([r_f, r_g]) = ranks else {
        return;
    };
    let max_rank = heads
        .checked_mul(head_dim)
        .map_or(0, |width| hidden.min(width));
    for (gate, rank) in [("f", r_f), ("g", r_g)] {
        if rank == 0 || rank > max_rank {
            k.misfit(
                &format!("kda_gate_ranks.{gate}"),
                format!("rank {rank} must be in 1..={max_rank}"),
            );
        }
    }
}

/// Queries, keys and values: short conv, SiLU, then L2 norm.
pub(crate) fn qkv<D: Dense>(
    h: &Tensor,
    proj: [&D; 3],
    taps: [&Taps; 3],
    (lead, [heads, dim]): (&[DimExpr], HeadDims),
    width: f32,
    step: Step,
) -> [Tensor; 3] {
    let raw = proj.map(|p| p.apply(h));
    let mut idx = 0;
    let [q, k, v] = raw.map(|raw| {
        let filtered = match step {
            Some((conv, _, ids)) => raw.conv_rows(taps[idx], 1, conv[idx], ids),
            None => raw.conv(taps[idx]),
        };
        idx += 1;
        filtered
            .act(Act::Silu)
            .reshape(cat(lead, [heads.into(), dim.into()]))
    });
    let q = q.rms(L2_EPS / width);
    let k = k.rms(L2_EPS / width).scale(width.sqrt().recip());
    [q, k, v]
}

/// The decay projection and bias, with stored `f_b`, `dt_bias`, `a_log`.
pub(crate) type DecayParts<'a> = (&'a Linear, &'a Vector, [&'a Tensor; 3]);

/// The vector decay `lower * sigmoid(exp(a_log) * (x f_b + dt_bias))`.
pub(crate) fn decay(
    m: &Model,
    x: &Tensor,
    (f_b, dt_bias, [f_b_at, dt_at, a_log]): DecayParts,
    lower: f32,
    [heads, dim]: HeadDims,
) -> Tensor {
    let ports = [
        ("x", x),
        ("f_b", f_b_at),
        ("dt_bias", dt_at),
        ("a_log", a_log),
    ];
    let [scaled] = m.tapped(KDA_DECAY, &ports, ["decay"], || {
        let fb = x.matmul(f_b).add_vector(dt_bias);
        let exp = a_log.act(Act::Exp);
        let a_exp = exp
            .reshape(vec![heads.into(), 1u64.into()])
            .expand(1, dim)
            .reshape(vec![heads * dim]);
        let scaled = fb.mul(&a_exp).act(Act::Sigmoid).scale(lower);
        (
            [scaled.clone()],
            vec![("scale", scaled)],
            vec![("exp", exp)],
        )
    });
    scaled
}

/// Vector decay directly from precomputed projection logits `x W_f`.
pub(crate) fn decay_from_logits(
    logits: Tensor,
    dt_bias: &Vector,
    a_log: &Vector,
    lower: f32,
    [heads, dim]: HeadDims,
) -> Tensor {
    let fb = logits.add_vector(dt_bias);
    let a_exp = a_log
        .stored()
        .act(Act::Exp)
        .reshape(vec![heads.into(), 1u64.into()])
        .expand(1, dim)
        .reshape(vec![heads * dim]);
    fb.mul(&a_exp).act(Act::Sigmoid).scale(lower)
}

/// Delta rule, sigmoid-gated head norm, then output projection.
#[allow(clippy::too_many_arguments)]
pub(crate) fn mix<D: Dense>(
    m: &Model,
    qkv: [&Tensor; 3],
    gates: [&Tensor; 2],
    (lead, [heads, dim]): (&[DimExpr], HeadDims),
    (by, z): (&NormGate, &Tensor),
    o: &D,
    width: f32,
    step: Step,
) -> Tensor {
    let out = match step {
        Some((_, state, ids)) => m.delta_rows(width.recip(), state, qkv, gates, ids),
        None => m.delta(width.recip(), qkv, gates),
    };
    let flat = norm_gate(m, by, &out, z, cat(lead, [heads.into(), dim.into()]))
        .reshape(cat(lead, [heads * dim]));
    o.apply(&flat)
}
