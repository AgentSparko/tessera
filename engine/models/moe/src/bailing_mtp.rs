//! Ling MTP drafter: one gated MLA and group-routed MoE layer.

use crate::bailing::{Config, Mixing, apply_moe};
use crate::mla::{Attention, MoeOf, gated_attention};
use tessera_models_core::shared::{ExpertSet, Steps, base_step_ports, port};
use tessera_trace::DimName::*;
use tessera_trace::{
    Composite, DType, Dim, Embed, EntryKind, Graph, Linear, Model, Norm, Role, Size, Weights,
};

/// One-layer MTP config. Clamp lists stop before this layer.
pub fn config(target: &Config) -> Config {
    let at = target.base.stack.layers as usize;
    let mut c = target.clone();
    c.base.stack.layers = 1;
    c.base.stack.steps = Steps::Plain;
    c.base.stack.taps.clear();
    c.base.dense_layers = 0;
    c.layers = vec![Mixing::Mla];
    c.limits = vec![target.limits.get(at).copied().flatten()];
    c.shared_limits = vec![target.shared_limits.get(at).copied().flatten()];
    c
}

/// 1-based tap index capturing the post-final-norm hidden state.
pub fn tap_layer(target: &Config) -> u64 {
    target.base.stack.layers + 1
}

/// Ling MTP layer weights. The target head unembeds.
#[derive(Weights)]
struct Mtp<E: ExpertSet> {
    #[shape(Vocab, Hidden)]
    embed: Embed,
    #[shape(Hidden)]
    enorm: Norm,
    #[shape(Hidden)]
    hnorm: Norm,
    #[shape(Hidden * 2, Hidden)]
    eh_proj: Linear,
    /// Gated MLA, with `norm` as its input norm.
    attn: Attention,
    /// One sigmoid gate per head.
    #[shape(Hidden, Heads)]
    gate: Linear,
    #[shape(Hidden)]
    mlp_norm: Norm,
    moe: MoeOf<E>,
    #[shape(Hidden)]
    norm: Norm,
}

/// Headless MTP step entry: tokens and target taps in.
pub fn headless_stepper<E: ExpertSet>(c: &Config) -> Graph {
    assert_eq!(
        c.layers,
        [Mixing::Mla],
        "ling mtp graph expects one MLA layer"
    );
    let mut dims = c.dims();
    dims.push(Dim {
        name: Rows,
        size: Size::Bounded(c.base.stack.max_context),
    });
    let m = Model::new(dims);
    let w: Mtp<E> = tessera_trace::declare(&m);
    let mut ports = base_step_ports();
    ports.push(port(Role::Taps, [Rows, Hidden], DType::F32));
    ports.push(port(Role::Taps, vec![Rows.into(), 1u64.into()], DType::F32));
    let ins = m.entry_many(EntryKind::Step, &ports);
    let [tokens, positions, slots, hidden, scale] = [0, 1, 2, 3, 4].map(|i| &ins[i]);
    let eps = c.base.eps;
    let [out] = m.composite(Composite::Model, || {
        let emb = m
            .embed(tokens, &w.embed)
            .rms_norm(&w.enorm, eps)
            .mul(&scale.expand(1, Hidden));
        let hid = hidden.rms_norm(&w.hnorm, eps);
        let x = emb.concat(&hid).matmul(&w.eh_proj);
        let [x] = m.composite(Composite::Layer, || {
            let h = x.rms_norm(&w.attn.norm, eps);
            let [a] = m.composite(Composite::Attention, || {
                let at = (&w.attn, &w.gate);
                [gated_attention(&m, &c.base, at, &h, positions, Some(slots))]
            });
            let x = x.add(&a);
            let h = x.rms_norm(&w.mlp_norm, eps);
            let [ffn] = m.composite(Composite::Moe, || {
                [apply_moe(&w.moe, &m, c, 0, &h, &[Rows.into()])]
            });
            [x.add(&ffn)]
        });
        [x.rms_norm(&w.norm, eps)]
    });
    m.finish([(Role::Taps, &out)])
}
