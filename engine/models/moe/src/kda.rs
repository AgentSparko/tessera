//! Kimi Delta Attention parts that several models share.

use tessera_models_core::shared::{NormGate, cat, norm_gate};
use tessera_trace::{Act, DimExpr, DimName, Kept, Linear, Model, Taps, Tensor, Vector};

/// The `f_a` projection with both KDA gates.
pub(crate) const KDA_AB: &str = "kda_ab";
/// The `f_b` projection with the vector-decay gate.
pub(crate) const KDA_DECAY: &str = "kda_decay";
const L2_EPS: f32 = 1e-6;

/// Short-conv caches, delta state, row ids, and optional tree parents.
pub(crate) type Step<'a> = Option<([&'a Kept; 3], &'a Kept, [&'a Tensor; 2], Option<&'a Tensor>)>;

/// Head count and head width names.
pub(crate) type HeadDims = [DimName; 2];

/// Queries, keys and values: short conv, SiLU, then L2 norm.
pub(crate) fn qkv(
    h: &Tensor,
    proj: [&Linear; 3],
    taps: [&Taps; 3],
    (lead, [heads, dim]): (&[DimExpr], HeadDims),
    width: f32,
    step: Step,
) -> [Tensor; 3] {
    let raw = proj.map(|p| h.matmul(p));
    let mut idx = 0;
    let [q, k, v] = raw.map(|raw| {
        let filtered = match step {
            Some((conv, _, [sl, pos], Some(pa))) => {
                raw.conv_tree_rows(taps[idx], 1, conv[idx], [sl, pos, pa])
            }
            Some((conv, _, ids, None)) => raw.conv_rows(taps[idx], 1, conv[idx], ids),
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

/// The decay and rate gates of one KDA layer.
pub(crate) fn gates(
    m: &Model,
    x: &Tensor,
    (f_a, f_b, dt_bias, a_log, b): (&Linear, &Linear, &Vector, &Vector, &Linear),
    lead: &[DimExpr],
    lower: f32,
    [heads, dim]: HeadDims,
) -> [Tensor; 2] {
    let (f_b_at, dt_at, a_log_at) = (f_b.stored(), dt_bias.stored(), a_log.stored());
    let ports = [
        ("x", x),
        ("f_a", f_a.stored()),
        ("f_b", f_b_at),
        ("dt_bias", dt_at),
        ("a_log", a_log_at),
        ("b", b.stored()),
    ];
    m.named(KDA_AB, &ports, ["decay", "rate"], || {
        let low = x.matmul(f_a);
        let parts = (f_b, dt_bias, [f_b_at, dt_at, a_log_at]);
        let scaled = decay(m, &low, parts, lower, [heads, dim]);
        let decay = scaled.reshape(cat(lead, [heads.into(), dim.into()]));
        let rate = x.matmul(b).act(Act::Sigmoid);
        ([decay, rate], vec![])
    })
}

/// Delta rule, sigmoid-gated head norm, then output projection.
#[allow(clippy::too_many_arguments)]
pub(crate) fn mix(
    m: &Model,
    qkv: [&Tensor; 3],
    gates: [&Tensor; 2],
    (lead, [heads, dim]): (&[DimExpr], HeadDims),
    (by, z): (&NormGate, &Tensor),
    o: &Linear,
    width: f32,
    step: Step,
) -> Tensor {
    let out = match step {
        Some((_, state, [sl, pos], Some(pa))) => {
            m.delta_tree_rows(width.recip(), state, qkv, gates, [sl, pos, pa])
        }
        Some((_, state, ids, None)) => m.delta_rows(width.recip(), state, qkv, gates, ids),
        None => m.delta(width.recip(), qkv, gates),
    };
    norm_gate(m, by, &out, z, cat(lead, [heads.into(), dim.into()]))
        .reshape(cat(lead, [heads * dim]))
        .matmul(o)
}
