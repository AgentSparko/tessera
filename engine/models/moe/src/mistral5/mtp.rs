//! Native Mistral 5 headless MTP drafter step graphs.

use super::parts::{LatentMoe, MistralExperts, MistralIndexer, MqaStep, SparseMqa};
use super::{BlockSpec, Config, FfnKind, INDEX_DIM, MixerKind, Routed};
use tessera_models_core::shared::{Steps, base_step_ports, part, port, rows};
use tessera_trace::DimName::*;
use tessera_trace::{
    Composite, DType, Dim, Embed, EntryKind, Graph, Linear, Model, Norm, Role, Size, TensorType,
    Weights,
};

/// Single-layer MTP config derived from a target config.
pub fn mtp_config(target: &Config) -> Config {
    let mut c = target.clone();
    c.stack.layers = 1;
    c.stack.steps = Steps::Plain;
    c.stack.taps.clear();
    c.blocks = vec![BlockSpec {
        mixer: MixerKind::SparseMqa,
        ffn: FfnKind::Moe,
        has_indexer: true,
        mixer_sub: 0,
        ffn_sub: Some(0),
        routed_ffn: None,
    }];
    c
}

/// 1-based tap index capturing the post-final-norm hidden state.
pub fn mtp_tap_layer(target: &Config) -> u64 {
    target.stack.layers + 1
}

#[derive(Weights)]
struct MtpEmbed {
    #[shape(Vocab, Hidden)]
    embed: Embed,
}

struct MtpBody<E: MistralExperts> {
    enorm: Norm,
    hnorm: Norm,
    eh_proj: Linear,
    attn_norm: Norm,
    shortcut_norm: Option<Norm>,
    mqa: SparseMqa,
    indexer: Option<MistralIndexer>,
    ffn_norm: Norm,
    moe: LatentMoe<E>,
    norm: Norm,
}

impl<E: MistralExperts> MtpBody<E> {
    fn declare(m: &Model, c: &Config) -> Self {
        let mut root = Vec::new();
        let enorm = part(m, &mut root, "enorm", &[Hidden.into()]);
        let hnorm = part(m, &mut root, "hnorm", &[Hidden.into()]);
        let eh_proj = part(m, &mut root, "eh_proj", &[Hidden * 2, Hidden.into()]);
        let attn_norm = part(m, &mut root, "attn_norm", &[Hidden.into()]);
        let shortcut_norm = c
            .shortcut_moe
            .then(|| part(m, &mut root, "shortcut_norm", &[Hidden.into()]));
        let mqa = part(m, &mut root, "mqa", &[]);
        let has_indexer = c.blocks.first().is_none_or(|b| b.has_indexer);
        let indexer = has_indexer.then(|| part(m, &mut root, "indexer", &[]));
        let ffn_norm = part(m, &mut root, "ffn_norm", &[Hidden.into()]);
        let moe = part(m, &mut root, "moe", &[Ffn.into()]);
        let norm = part(m, &mut root, "norm", &[Hidden.into()]);
        Self {
            enorm,
            hnorm,
            eh_proj,
            attn_norm,
            shortcut_norm,
            mqa,
            indexer,
            ffn_norm,
            moe,
            norm,
        }
    }
}

/// Native Mistral 5 headless MTP drafter step graph.
pub fn mtp_stepper<R: Routed>(c: &Config) -> Graph {
    mtp_stepper_of::<R>(c, false)
}

/// Native Mistral 5 headless MTP drafter with host `Role::Ple`.
pub fn mtp_stepper_host_embed<R: Routed>(c: &Config) -> Graph {
    mtp_stepper_of::<R>(c, true)
}

fn mtp_stepper_of<R: Routed>(c: &Config, host_embed: bool) -> Graph {
    assert_eq!(c.stack.layers, 1, "mistral5 mtp graph expects one layer");
    let mut dims = c.dims();
    dims.push(Dim {
        name: Rows,
        size: Size::Bounded(c.stack.max_context),
    });
    let m = Model::new(dims);
    let embed_w = (!host_embed).then(|| tessera_trace::declare::<MtpEmbed>(&m).embed);
    let w = MtpBody::<R::Experts>::declare(&m, c);
    let mut ports = base_step_ports();
    ports.push(port(Role::Taps, [Rows, Hidden], DType::F32));
    ports.push(port(Role::Taps, vec![Rows.into(), 1u64.into()], DType::F32));
    if host_embed {
        ports.push(port(Role::Ple, [Rows, Hidden], DType::F32));
    }
    let mut ins = m.entry_many(EntryKind::Step, &ports).into_iter();
    let mut next = || ins.next().expect("mtp step port");
    let ([tokens, positions, slots, hidden, _scale], ple_in) =
        ([next(), next(), next(), next(), next()], ins.next());
    let kv_ty = TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32);
    let kv = [m.kept(kv_ty.clone()), m.kept(kv_ty)];
    let idx_kept = w
        .indexer
        .as_ref()
        .map(|_| m.kept(TensorType::new(rows([INDEX_DIM.into()]), DType::F32)));
    let lead = [Rows.into()];
    let [out] = m.composite(Composite::Model, || {
        let emb_raw = ple_in.unwrap_or_else(|| m.embed(&tokens, embed_w.as_ref().expect("embed")));
        let emb = emb_raw.rms_norm(&w.enorm, c.eps);
        let hid = hidden.rms_norm(&w.hnorm, c.eps);
        let x = emb.concat(&hid).matmul(&w.eh_proj);
        let [x] = m.composite(Composite::Layer, || {
            let x_attn = x.rms_norm(&w.attn_norm, c.eps);
            let x_short = w.shortcut_norm.as_ref().map(|n| x.rms_norm(n, c.eps));
            let [y_attn] = m.composite(Composite::Attention, || {
                let st = MqaStep {
                    slots: &slots,
                    kv: &kv,
                    index: idx_kept.as_ref(),
                    tree_meta: None,
                };
                [w.mqa.apply(
                    &m,
                    c,
                    w.indexer.as_ref(),
                    [&x_attn, &positions],
                    &lead,
                    Some(st),
                )]
            });
            let res = x.add(&y_attn);
            let x_ffn = res.rms_norm(&w.ffn_norm, c.eps);
            let route_in = x_short.as_ref().unwrap_or(&x_ffn);
            let [y_ffn] = m.composite(Composite::Moe, || [w.moe.apply(&m, c, &x_ffn, route_in)]);
            [res.add(&y_ffn)]
        });
        [x.rms_norm(&w.norm, c.eps)]
    });
    m.finish([(Role::Taps, &out)])
}
