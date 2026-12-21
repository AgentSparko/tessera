//! Multi-Token Prediction (MTP) one-layer MLA drafter.

use crate::mla::{self, Attention, Config, INDEX_LAYERS, Index, Routed};
use tessera_graph::{Graph, NodeId, Op, Parts, PathSeg, Placement, Row, Stage, VerifyError, verify};
use tessera_graph_passes::{MoeShard, Sharded, Shares, shard_mode};
use tessera_models_core::dflash_shard::{adopt_split, insert_stage, shard_topk, split_weight};
use tessera_models_core::shared::Indexer;
use tessera_models_core::shared::{Steps, base_step_ports, port};
use tessera_trace::DimName::*;
use tessera_trace::{
    Composite, DType, Dim, Embed, EntryKind, Linear, Model, Norm, Role, Size, Weights,
};

/// Single-layer MTP config derived from a target MLA config.
pub fn config(target: &Config, indexed: bool) -> Config {
    let mut c = target.clone();
    c.stack.layers = 1;
    c.stack.steps = Steps::Plain;
    c.stack.taps.clear();
    c.dense_layers = 0;
    c.index = target
        .index
        .filter(|_| indexed)
        .map(|i| Index { every: 1, ..i });
    c
}

/// 1-based tap index capturing the post-final-norm hidden state.
pub fn tap_layer(target: &Config) -> u64 {
    target.stack.layers + 1
}

/// Weights for one MLA MTP draft layer.
#[derive(Weights)]
pub struct Mtp<R: Routed> {
    #[shape(Vocab, Hidden)]
    pub embed: Embed,
    #[shape(Hidden)]
    pub enorm: Norm,
    #[shape(Hidden)]
    pub hnorm: Norm,
    #[shape(Hidden * 2, Hidden)]
    pub eh_proj: Linear,
    pub attn: Attention,
    #[shape(INDEX_LAYERS)]
    pub indexers: Vec<Indexer>,
    #[shape(Hidden)]
    pub mlp_norm: Norm,
    pub moe: R,
    #[shape(Hidden)]
    pub norm: Norm,
    #[shape(Hidden, Vocab)]
    pub head: Linear,
}

#[derive(Weights)]
struct MtpEmbed {
    #[shape(Vocab, Hidden)]
    embed: Embed,
}

#[derive(Weights)]
struct MtpBody<R: Routed> {
    #[shape(Hidden)]
    enorm: Norm,
    #[shape(Hidden)]
    hnorm: Norm,
    #[shape(Hidden * 2, Hidden)]
    eh_proj: Linear,
    attn: Attention,
    #[shape(INDEX_LAYERS)]
    indexers: Vec<Indexer>,
    #[shape(Hidden)]
    mlp_norm: Norm,
    moe: R,
    #[shape(Hidden)]
    norm: Norm,
}

/// Headless MTP step entry sharing the target output head.
pub fn headless_stepper<R: Routed>(c: &Config) -> Graph {
    headless_of::<R>(c, false)
}

/// Headless MTP step entry with host `Role::Ple` embeddings.
pub fn headless_host_embed<R: Routed>(c: &Config) -> Graph {
    headless_of::<R>(c, true)
}

fn headless_of<R: Routed>(c: &Config, host_embed: bool) -> Graph {
    assert_eq!(c.stack.layers, 1, "mtp graph expects one layer");
    let mut dims = c.dims();
    dims.push(Dim {
        name: Rows,
        size: Size::Bounded(c.stack.max_context),
    });
    let m = Model::new(dims);
    let embed_w = (!host_embed).then(|| tessera_trace::declare::<MtpEmbed>(&m).embed);
    let w: MtpBody<R> = tessera_trace::declare(&m);
    let mut ports = base_step_ports();
    ports.push(port(Role::Taps, [Rows, Hidden], DType::F32));
    ports.push(port(Role::Taps, vec![Rows.into(), 1u64.into()], DType::F32));
    if host_embed {
        ports.push(port(Role::Ple, [Rows, Hidden], DType::F32));
    }
    let ins = m.entry_many(EntryKind::Step, &ports);
    let ple_in = host_embed.then(|| &ins[5]);
    let [out_hidden] = m.composite(Composite::Model, || {
        let emb_raw = match ple_in {
            Some(p) => p.clone(),
            None => m.embed(&ins[0], embed_w.as_ref().expect("embed")),
        };
        let emb = emb_raw
            .rms_norm(&w.enorm, c.eps)
            .mul(&ins[4].expand(1, Hidden));
        let hid = ins[3].rms_norm(&w.hnorm, c.eps);
        let x = emb.concat(&hid).matmul(&w.eh_proj);
        let x = mla::step_layer(
            &m,
            c,
            &w.attn,
            w.indexers.first(),
            &w.mlp_norm,
            &w.moe,
            &x,
            &ins[1],
            &ins[2],
        );
        [x.rms_norm(&w.norm, c.eps)]
    });
    m.finish([(Role::Taps, &out_hidden)])
}

/// MTP step entry: tokens and hidden states in, drafts out.
pub fn stepper<R: Routed>(c: &Config) -> Graph {
    assert_eq!(c.stack.layers, 1, "mtp graph expects one layer");
    let mut dims = c.dims();
    dims.push(Dim {
        name: Rows,
        size: Size::Bounded(c.stack.max_context),
    });
    let m = Model::new(dims);
    let w: Mtp<R> = tessera_trace::declare(&m);
    let [tokens, positions, slots, hidden, scale] = m.entry(
        EntryKind::Step,
        [
            port(Role::Tokens, [Rows], DType::U32),
            port(Role::Positions, [Rows], DType::U32),
            port(Role::Slots, [Rows], DType::U32),
            port(Role::Taps, [Rows, Hidden], DType::F32),
            port(Role::Taps, vec![Rows.into(), 1u64.into()], DType::F32),
        ],
    );
    let [logits, out_hidden] = m.composite(Composite::Model, || {
        let emb = m
            .embed(&tokens, &w.embed)
            .rms_norm(&w.enorm, c.eps)
            .mul(&scale.expand(1, Hidden));
        let hid = hidden.rms_norm(&w.hnorm, c.eps);
        let x = emb.concat(&hid).matmul(&w.eh_proj);
        let x = mla::step_layer(
            &m,
            c,
            &w.attn,
            w.indexers.first(),
            &w.mlp_norm,
            &w.moe,
            &x,
            &positions,
            &slots,
        );
        let h = x.rms_norm(&w.norm, c.eps);
        [h.matmul(&w.head), h]
    });
    let ids = logits.top_k(1u64).reshape([Rows]);
    let top_k = 16u64.min(c.stack.vocab);
    let top = logits.top_k(top_k);
    let top_vals = logits.take(&top);
    m.finish([
        (Role::Tokens, &ids),
        (Role::Logits, &logits),
        (Role::Taps, &out_hidden),
        (Role::Candidates, &top),
        (Role::Picks, &top_vals),
    ])
}

/// Shards an MTP graph, splitting `eh_proj`, `fc`, and local argmax.
pub fn shard(
    g: &Graph,
    parts: &Parts,
    shares: &Shares,
    moe: impl Into<MoeShard>,
) -> Result<Sharded, VerifyError> {
    let mut sharded = shard_mode(g, parts, shares, moe)?;
    split_eh_proj(&mut sharded.graph, parts, shares);
    split_fc_pair(&mut sharded.graph, parts, shares);
    shard_topk(&mut sharded.graph, parts, shares);
    sharded
        .whole
        .retain(|w| sharded.graph.weights[w.weight as usize].ty.placement == Placement::Replicated);
    verify(&sharded.graph)?;
    Ok(sharded)
}

fn find_mm(g: &Graph, field: &str) -> Option<(NodeId, NodeId)> {
    for (i, n) in g.nodes.iter().enumerate() {
        if n.op != Op::Matmul {
            continue;
        }
        let Op::Weight(w) = g.node(n.args[1]).op else {
            continue;
        };
        let wt = &g.weights[w as usize];
        if matches!(wt.path.as_slice(), [PathSeg::Field(f)] if f == field)
            && wt.ty.placement == Placement::Replicated
        {
            return Some((NodeId(i as u32), n.args[1]));
        }
    }
    None
}

fn split_eh_proj(g: &mut Graph, parts: &Parts, shares: &Shares) {
    let Some((at, w_node)) = find_mm(g, "eh_proj").or_else(|| find_mm(g, "fc")) else {
        return;
    };
    let mut tried = g.clone();
    if split_weight(&mut tried, w_node, 0) {
        insert_stage(&mut tried, at, Stage::AllGather);
        adopt_split(g, tried, parts, shares);
    }
}

fn split_fc_pair(g: &mut Graph, parts: &Parts, shares: &Shares) {
    let (Some((e_mm, e_w)), Some((h_mm, h_w))) =
        (find_mm(g, "fc_embedding"), find_mm(g, "fc_hidden"))
    else {
        return;
    };
    let add_op = Op::Row(Row(vec![Stage::Add]));
    let mut hyper = None;
    for (i, n) in g.nodes.iter().enumerate() {
        if n.op != add_op || n.args.len() != 2 {
            continue;
        }
        let other = if n.args[0] == h_mm {
            n.args[1]
        } else if n.args[1] == h_mm {
            n.args[0]
        } else {
            continue;
        };
        let mut cur = other;
        while let Op::View(_) = g.node(cur).op {
            cur = g.node(cur).args[0];
        }
        if cur == e_mm {
            hyper = Some(NodeId(i as u32));
            break;
        }
    }
    let Some(hyper) = hyper else {
        return;
    };
    let mut tried = g.clone();
    if split_weight(&mut tried, e_w, 0) && split_weight(&mut tried, h_w, 0) {
        insert_stage(&mut tried, hyper, Stage::AllGather);
        adopt_split(g, tried, parts, shares);
    }
}
