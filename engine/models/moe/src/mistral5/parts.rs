//! Mistral 5 blocks: wide residuals, GDP, DSA, and MoE.

use super::{
    BiasSpace, CONV_HIST, Config, DENSE_FFN, GDP_DK, GDP_DV, GDP_HEADS, HOUSEHOLDER, IDX_RAW,
    INDEX_DIM, INDEX_HEADS, ROUTED_HIDDEN, SHARED_FFN, STREAMS, WINDOW,
};
use tessera_models_core::shared::{Attend, ROTATION, cat, layer_norm, part};
use tessera_trace::DimName::*;
use tessera_trace::{
    Act, DimExpr, Embed, Kept, Linear, Linears, Mask, Model, Norm, PathSeg, Taps, Tensor, Vector,
    Weights,
};

const L2_EPS: f32 = 1e-6;

/// Expands a 1D or tail-shaped tensor across `lead` axes.
fn expand_lead(v: Tensor, lead: &[DimExpr], tail: &[DimExpr]) -> Tensor {
    let mut shape: Vec<DimExpr> = vec![1u64.into(); lead.len()];
    shape.extend(tail.iter().cloned());
    let mut t = v.reshape(shape);
    for (axis, dim) in lead.iter().enumerate() {
        t = t.expand(axis as u32, dim.clone());
    }
    t
}

/// Repeats embeddings into `STREAMS` wide-residual streams.
pub(super) fn wide_init(x: &Tensor, lead: &[DimExpr]) -> Tensor {
    let axis = lead.len() as u32;
    x.reshape(cat(lead, [1u64.into(), Hidden.into()]))
        .expand(axis, STREAMS)
}

/// Weighted readout across the wide-residual streams.
#[derive(Weights)]
pub struct WideReadout {
    #[shape(STREAMS)]
    pub read_logit: Vector,
}

impl WideReadout {
    pub(super) fn read(&self, streams: &Tensor, lead: &[DimExpr]) -> Tensor {
        let f = self.read_logit.stored().act(Act::Sigmoid);
        let weights = expand_lead(f, lead, &[STREAMS.into()]);
        streams.mix(lead.len() as u32, &weights)
    }
}

/// Wide-residual stream reader and gated writer.
#[derive(Weights)]
pub struct WideConn {
    #[shape(STREAMS)]
    pub read_logit: Vector,
    #[shape(STREAMS)]
    pub write_logit: Vector,
    #[shape(STREAMS)]
    pub retention_logit: Vector,
}

impl WideConn {
    pub(super) fn read(&self, streams: &Tensor, lead: &[DimExpr]) -> Tensor {
        let f = self.read_logit.stored().act(Act::Sigmoid);
        let weights = expand_lead(f, lead, &[STREAMS.into()]);
        streams.mix(lead.len() as u32, &weights)
    }

    pub(super) fn write(
        &self,
        streams: &Tensor,
        update: &Tensor,
        lead: &[DimExpr],
        max_forget: f32,
    ) -> Tensor {
        let w = self.write_logit.stored().act(Act::Sigmoid).scale(2.0);
        let ret = self
            .retention_logit
            .stored()
            .scale(-1.0)
            .act(Act::Sigmoid)
            .scale(-max_forget)
            .shift(1.0);
        let tail = [STREAMS.into(), 1u64.into()];
        let h_axis = lead.len() as u32 + 1;
        let w = expand_lead(w, lead, &tail).expand(h_axis, Hidden);
        let ret = expand_lead(ret, lead, &tail).expand(h_axis, Hidden);
        let u = update
            .reshape(cat(lead, [1u64.into(), Hidden.into()]))
            .expand(lead.len() as u32, STREAMS);
        streams.mul(&ret).add(&u.mul(&w))
    }
}

/// Tanh-clamped squared ReLU activation.
pub(super) fn clamped_relu2(x: Tensor, clamp_scale: f32) -> Tensor {
    let clamped = x
        .scale(clamp_scale.recip())
        .act(Act::Tanh)
        .scale(clamp_scale);
    let r = clamped.act(Act::Relu);
    r.mul(&r)
}

/// Non-gated 2-matrix clamped squared-ReLU feed-forward block.
#[derive(Weights)]
pub struct ClampedMlp {
    #[shape(Hidden, DENSE_FFN)]
    pub w1: Linear,
    #[shape(DENSE_FFN, Hidden)]
    pub w2: Linear,
}

impl ClampedMlp {
    pub(super) fn apply(&self, h: &Tensor, clamp_scale: f32) -> Tensor {
        clamped_relu2(h.matmul(&self.w1), clamp_scale).matmul(&self.w2)
    }
}

/// Shared expert 2-matrix clamped squared-ReLU feed-forward block.
#[derive(Weights)]
pub struct SharedMlp {
    #[shape(Hidden, SHARED_FFN)]
    pub w1: Linear,
    #[shape(SHARED_FFN, Hidden)]
    pub w2: Linear,
}

impl SharedMlp {
    fn apply(&self, h: &Tensor, clamp_scale: f32) -> Tensor {
        clamped_relu2(h.matmul(&self.w1), clamp_scale).matmul(&self.w2)
    }
}

/// Routed 2-projection clamped squared-ReLU expert set.
pub trait MistralExperts: Weights {
    fn apply(&self, m: &Model, h: &Tensor, route: [&Tensor; 2], clamp_scale: f32) -> Tensor;
}

/// Unrotated 2-projection routed experts in latent space.
#[derive(Weights)]
pub struct PlainExperts {
    #[shape(Experts, ROUTED_HIDDEN, S0)]
    pub up: Linears,
    #[shape(Experts, S0, ROUTED_HIDDEN)]
    pub down: Linears,
}

impl MistralExperts for PlainExperts {
    fn apply(&self, m: &Model, h: &Tensor, [ids, gates]: [&Tensor; 2], clamp_scale: f32) -> Tensor {
        let on = |set: &Linears, x: &Tensor| x.matmul_rows(&m.pick(set, ids));
        let inner = clamped_relu2(on(&self.up, h), clamp_scale);
        let out = on(&self.down, &inner);
        out.mix(h.ty().rank() as u32 - 1, gates)
    }
}

/// Coded 2-projection experts between 128-channel Hadamard rotations.
#[derive(Weights)]
pub struct CodedExperts {
    #[shape(ROUTED_HIDDEN)]
    pub signs_in: Vector,
    #[shape(ROUTED_HIDDEN)]
    pub signs_out: Vector,
    #[shape(Experts, ROUTED_HIDDEN, S0)]
    pub up: Linears,
    #[shape(Experts, ROUTED_HIDDEN)]
    pub up_su: Embed,
    #[shape(Experts, S0)]
    pub up_sv: Embed,
    #[shape(Experts, S0, ROUTED_HIDDEN)]
    pub down: Linears,
    #[shape(Experts, S0)]
    pub down_su: Embed,
    #[shape(Experts, ROUTED_HIDDEN)]
    pub down_sv: Embed,
}

impl MistralExperts for CodedExperts {
    fn apply(&self, m: &Model, h: &Tensor, [ids, gates]: [&Tensor; 2], clamp_scale: f32) -> Tensor {
        let picks = h.ty().rank() as u32 - 1;
        let lead = &h.ty().shape.0[..picks as usize];
        let slots = h
            .mul_vector(&self.signs_in)
            .reshape(cat(lead, [1u64.into(), ROUTED_HIDDEN.into()]))
            .expand(picks, TopK);
        let turn = |x: &Tensor, codes: &Linears, su: &Embed, sv: &Embed| {
            x.mul(&m.embed(ids, su))
                .hadamard(ROTATION)
                .matmul_rows(&m.pick(codes, ids))
                .hadamard(ROTATION)
                .mul(&m.embed(ids, sv))
        };
        let inner = clamped_relu2(
            turn(&slots, &self.up, &self.up_su, &self.up_sv),
            clamp_scale,
        );
        let out = turn(&inner, &self.down, &self.down_su, &self.down_sv);
        out.mul_vector(&self.signs_out).mix(picks, gates)
    }
}

/// Latent-space routed MoE paired with a shared expert.
pub type LatentMoe<E> = crate::kimi_k31::MoeOf<E, SharedMlp>;

impl<E: MistralExperts> LatentMoe<E> {
    pub(super) fn apply(&self, m: &Model, c: &Config, x_ffn: &Tensor, route_in: &Tensor) -> Tensor {
        let logits = route_in.matmul(&self.router);
        let scores = logits.act(Act::Sigmoid);
        let keys = match c.bias_space {
            BiasSpace::Score => scores.add_vector(&self.router_bias),
            BiasSpace::Logit => logits.add_vector(&self.router_bias),
        };
        let ids = keys.top_k(TopK);
        let gates = scores.take(&ids).unit_sum().scale(c.route_scale);
        let latent = route_in.matmul(&self.down_proj);
        let routed = self
            .experts
            .apply(m, &latent, [&ids, &gates], c.clamp_scale)
            .rms_norm(&self.routed_norm, c.eps)
            .matmul(&self.up_proj);
        routed.add(&self.shared.apply(x_ffn, c.clamp_scale))
    }
}

/// Shortcut latent MoE with routed and shared branches.
#[derive(Weights)]
pub struct MoeOf<E: MistralExperts> {
    pub shortcut_read: WideReadout,
    #[shape(Hidden)]
    pub shortcut_norm: Norm,
    #[flatten]
    #[shape(S0)]
    pub core: LatentMoe<E>,
}

pub type Moe = MoeOf<PlainExperts>;
pub type RotatedMoe = MoeOf<CodedExperts>;

/// Routed MoE interface over plain or coded experts.
pub trait Routed: Weights {
    type Experts: MistralExperts;
    fn read_shortcut(&self, streams: &Tensor, lead: &[DimExpr], eps: f32) -> Tensor;
    fn apply(&self, m: &Model, c: &Config, x_ffn: &Tensor, x_short: &Tensor) -> Tensor;
}

impl<E: MistralExperts> Routed for MoeOf<E> {
    type Experts = E;

    fn read_shortcut(&self, streams: &Tensor, lead: &[DimExpr], eps: f32) -> Tensor {
        self.shortcut_read
            .read(streams, lead)
            .rms_norm(&self.shortcut_norm, eps)
    }

    fn apply(&self, m: &Model, c: &Config, x_ffn: &Tensor, x_short: &Tensor) -> Tensor {
        let route_in = if c.shortcut_moe { x_short } else { x_ffn };
        self.core.apply(m, c, x_ffn, route_in)
    }
}

/// Multi-Householder Gated DeltaProduct linear attention weights.
#[derive(Weights)]
pub struct Gdp {
    #[shape(Hidden, GDP_HEADS * GDP_DK)]
    pub wq: Linear,
    #[shape(Hidden, GDP_HEADS * HOUSEHOLDER * GDP_DK)]
    pub wk: Linear,
    #[shape(Hidden, GDP_HEADS * HOUSEHOLDER * GDP_DV)]
    pub wv: Linear,
    #[shape(Hidden, GDP_HEADS * GDP_DV)]
    pub wo_gate: Linear,
    #[shape(Hidden, GDP_HEADS)]
    pub w_decay: Linear,
    #[shape(Hidden, GDP_HEADS * HOUSEHOLDER)]
    pub w_beta: Linear,
    #[shape(GDP_HEADS * GDP_DK, WINDOW)]
    pub q_conv1d: Taps,
    #[shape(GDP_HEADS * HOUSEHOLDER * GDP_DK, WINDOW)]
    pub k_conv1d: Taps,
    #[shape(GDP_HEADS * HOUSEHOLDER * GDP_DV, WINDOW)]
    pub v_conv1d: Taps,
    #[shape(GDP_HEADS)]
    pub a_log: Vector,
    #[shape(GDP_HEADS)]
    pub dt_bias: Vector,
    #[shape(GDP_HEADS * GDP_DV)]
    pub o_norm: Vector,
    #[shape(GDP_HEADS * GDP_DV, Hidden)]
    pub wo: Linear,
}

/// Ragged or tree-verify step inputs for one GDP block.
pub(super) struct GdpStep<'a> {
    pub conv: &'a [Kept; 3],
    pub state: &'a Kept,
    pub ids: [&'a Tensor; 2],
    pub parents: Option<&'a Tensor>,
}

/// Ragged or tree-verify step inputs for one sparse MQA block.
pub(super) struct MqaStep<'a> {
    pub slots: &'a Tensor,
    pub kv: &'a [Kept; 2],
    pub index: Option<&'a Kept>,
    pub tree_meta: Option<&'a Tensor>,
}

impl Gdp {
    pub(super) fn apply(
        &self,
        m: &Model,
        c: &Config,
        h: &Tensor,
        lead: &[DimExpr],
        step: Option<GdpStep<'_>>,
    ) -> Tensor {
        let conv = |raw: Tensor, taps: &Taps, idx: usize| {
            match &step {
                Some(GdpStep {
                    conv: cs,
                    ids: [sl, pos],
                    parents: Some(pa),
                    ..
                }) => raw.conv_tree_rows(taps, 1, &cs[idx], [sl, pos, pa]),
                Some(GdpStep { conv: cs, ids, .. }) => raw.conv_rows(taps, 1, &cs[idx], *ids),
                None => raw.conv(taps),
            }
            .act(Act::Silu)
        };
        let q = conv(h.matmul(&self.wq), &self.q_conv1d, 0)
            .reshape(cat(lead, [GDP_HEADS.into(), GDP_DK.into()]));
        let (k_raw, v_raw) = (
            conv(h.matmul(&self.wk), &self.k_conv1d, 1),
            conv(h.matmul(&self.wv), &self.v_conv1d, 2),
        );
        let r = c.gdp.householder;
        let (k, v, rate) = if r > 1 {
            let k = k_raw.reshape(cat(
                lead,
                [GDP_HEADS.into(), HOUSEHOLDER.into(), GDP_DK.into()],
            ));
            let v = v_raw.reshape(cat(
                lead,
                [GDP_HEADS.into(), HOUSEHOLDER.into(), GDP_DV.into()],
            ));
            let b = h
                .matmul(&self.w_beta)
                .act(Act::Sigmoid)
                .reshape(cat(lead, [GDP_HEADS.into(), HOUSEHOLDER.into()]));
            (k, v, b)
        } else {
            let k = k_raw.reshape(cat(lead, [GDP_HEADS.into(), GDP_DK.into()]));
            let v = v_raw.reshape(cat(lead, [GDP_HEADS.into(), GDP_DV.into()]));
            let b = h.matmul(&self.w_beta).act(Act::Sigmoid);
            (k, v, b)
        };
        let dk = c.gdp.qk_dim as f32;
        let q = q.rms(L2_EPS / dk);
        let k = k.rms(L2_EPS / dk).scale(dk.sqrt().recip());
        let a_neg = Vector::of(self.a_log.stored().act(Act::Exp).scale(-1.0));
        let soft = h
            .matmul(&self.w_decay)
            .add_vector(&self.dt_bias)
            .act(Act::Softplus);
        let decay = soft.mul_vector(&a_neg);
        let decay = match c.gdp.decay_lower {
            Some(lb) => decay.shift(-lb).act(Act::Relu).shift(lb),
            None => decay,
        };
        let out = match step {
            Some(GdpStep {
                state,
                ids: [sl, pos],
                parents: Some(pa),
                ..
            }) => m.delta_tree_hh(
                dk.recip(),
                r,
                state,
                [&q, &k, &v],
                [&decay, &rate],
                [sl, pos, pa],
            ),
            Some(GdpStep { state, ids, .. }) => {
                m.delta_householder_rows(dk.recip(), r, state, [&q, &k, &v], [&decay, &rate], ids)
            }
            None => m.delta_householder(dk.recip(), r, [&q, &k, &v], [&decay, &rate]),
        };
        let gate = h
            .matmul(&self.wo_gate)
            .reshape(cat(lead, [GDP_HEADS.into(), GDP_DV.into()]))
            .act(Act::Silu);
        out.mul(&gate)
            .rms(c.eps)
            .reshape(cat(lead, [GDP_HEADS * GDP_DV]))
            .mul_vector(&self.o_norm)
            .matmul(&self.wo)
    }
}

/// DSA NoPE lightning indexer with input LayerNorm and head padding.
#[derive(Weights)]
pub struct MistralIndexer {
    #[shape(Hidden)]
    pub q_input_norm: Norm,
    #[shape(Hidden)]
    pub q_input_bias: Vector,
    #[shape(Hidden, IDX_RAW * INDEX_DIM)]
    pub wq: Linear,
    #[shape(Hidden, INDEX_DIM)]
    pub wk: Linear,
    #[shape(INDEX_DIM)]
    pub k_norm: Norm,
    #[shape(INDEX_DIM)]
    pub k_bias: Vector,
    #[shape(Hidden, IDX_RAW)]
    pub weights: Linear,
}

impl MistralIndexer {
    pub(super) fn pick(
        &self,
        c: &Config,
        h: &Tensor,
        lead: &[DimExpr],
        positions: &Tensor,
        step: Option<(&Tensor, &Kept)>,
        tree_meta: Option<&Tensor>,
    ) -> Tensor {
        let q_in = layer_norm(h, &self.q_input_norm, &self.q_input_bias, c.index.eps);
        let mut q_flat = q_in.matmul(&self.wq);
        let scale = ((c.index.dim * c.index.raw_heads) as f32).sqrt().recip();
        let mut w_raw = h.matmul(&self.weights).scale(scale);
        let feat = lead.len() as u32;
        if c.index.heads > c.index.raw_heads {
            let pad = c.index.heads - c.index.raw_heads;
            let q_pad = q_flat
                .slice(feat, 0u64, INDEX_DIM)
                .scale(0.0)
                .reshape(cat(lead, [1u64.into(), INDEX_DIM.into()]))
                .expand(feat, pad)
                .reshape(cat(lead, [DimExpr::Const(pad) * INDEX_DIM]));
            q_flat = q_flat.concat(&q_pad);
            let w_pad = w_raw.slice(feat, 0u64, 1u64).scale(0.0).expand(feat, pad);
            w_raw = w_raw.concat(&w_pad);
        }
        let q = q_flat.reshape(cat(lead, [INDEX_HEADS.into(), INDEX_DIM.into()]));
        let mut k = layer_norm(&h.matmul(&self.wk), &self.k_norm, &self.k_bias, c.index.eps);
        if let Some((slots, kept)) = step {
            k = k.append(kept, [slots, positions]).gather(slots);
        }
        let by_head = w_raw.reshape(cat(lead, [1u64.into(), INDEX_HEADS.into()]));
        crate::kimi_k31::score_index_keys_tree(
            &q,
            &k,
            &by_head,
            lead,
            positions,
            step.is_some(),
            tree_meta,
        )
    }
}

/// NoPE sparse multi-query attention weights.
#[derive(Weights)]
pub struct SparseMqa {
    #[shape(Hidden, Heads * HeadDim)]
    pub wq: Linear,
    #[shape(Hidden, KvHeads * HeadDim)]
    pub wk: Linear,
    #[shape(Hidden, KvHeads * HeadDim)]
    pub wv: Linear,
    #[shape(Heads * HeadDim, Hidden)]
    pub wo: Linear,
}

impl SparseMqa {
    pub(super) fn apply(
        &self,
        m: &Model,
        c: &Config,
        ix: Option<&MistralIndexer>,
        [h, positions]: [&Tensor; 2],
        lead: &[DimExpr],
        step: Option<MqaStep<'_>>,
    ) -> Tensor {
        let picks = ix.map(|idx| {
            let (ix_step, meta) = match &step {
                Some(s) => (
                    Some((s.slots, s.index.expect("indexer cache"))),
                    s.tree_meta,
                ),
                None => (None, None),
            };
            idx.pick(c, h, lead, positions, ix_step, meta)
        });
        let shape = [Heads.into(), KvHeads.into(), HeadDim.into()];
        let heads = Attend::new(&self.wo, lead.to_vec(), shape);
        let [q, k, v] = heads.heads([&self.wq, &self.wk, &self.wv], h, |t, _| t);
        let scale = (c.stack.head_dim as f32).sqrt().recip();
        let out = match step {
            Some(MqaStep {
                slots,
                kv: [keys, vals],
                tree_meta: Some(meta),
                ..
            }) => {
                let by = [slots, positions];
                m.attend_tree_rows(
                    Mask::Causal,
                    scale,
                    [&q, &k.append(keys, by), &v.append(vals, by)],
                    by,
                    [picks.as_ref(), None],
                    meta,
                )
            }
            Some(MqaStep {
                slots,
                kv: [keys, vals],
                ..
            }) => {
                let by = [slots, positions];
                m.attend_rows(
                    Mask::Causal,
                    scale,
                    [&q, &k.append(keys, by), &v.append(vals, by)],
                    by,
                    picks.as_ref(),
                )
            }
            None => m.attend(Mask::Causal, scale, [&q, &k, &v], picks.as_ref()),
        };
        heads.merge(out)
    }
}

/// Token mixer per decoder block.
pub enum Mixer {
    Gdp(Box<Gdp>),
    Mqa {
        attn: Box<SparseMqa>,
        indexer: Option<Box<MistralIndexer>>,
    },
}

/// Optional feed-forward branch per decoder block.
pub enum FfnBlock<R: Routed> {
    None,
    Dense {
        conn: WideConn,
        norm: Norm,
        mlp: Box<ClampedMlp>,
    },
    Moe {
        conn: WideConn,
        norm: Norm,
        moe: Box<R>,
    },
}

/// One fused wide-residual decoder block.
pub struct Block<R: Routed> {
    pub attn_conn: WideConn,
    pub attn_norm: Norm,
    pub mixer: Mixer,
    pub ffn: FfnBlock<R>,
}

/// Declares one GDP conv history and recurrent state cache.
pub(super) fn gdp_cache(m: &Model) -> ([Kept; 3], Kept) {
    let q_ty = tessera_trace::TensorType::new(
        vec![Seqs.into(), CONV_HIST.into(), GDP_HEADS * GDP_DK],
        tessera_trace::DType::F32,
    );
    let k_ty = tessera_trace::TensorType::new(
        vec![
            Seqs.into(),
            CONV_HIST.into(),
            GDP_HEADS * HOUSEHOLDER * GDP_DK,
        ],
        tessera_trace::DType::F32,
    );
    let v_ty = tessera_trace::TensorType::new(
        vec![
            Seqs.into(),
            CONV_HIST.into(),
            GDP_HEADS * HOUSEHOLDER * GDP_DV,
        ],
        tessera_trace::DType::F32,
    );
    let st_ty = tessera_trace::TensorType::new(
        [Seqs, GDP_HEADS, GDP_DK, GDP_DV],
        tessera_trace::DType::F32,
    );
    ([m.kept(q_ty), m.kept(k_ty), m.kept(v_ty)], m.kept(st_ty))
}

/// Declares one block's weights under `path`.
pub(super) fn declare_block<R: Routed>(
    m: &Model,
    spec: super::BlockSpec,
    path: &mut Vec<PathSeg>,
) -> Block<R> {
    let attn_conn = part(m, path, "attn_conn", &[]);
    let attn_norm = part(m, path, "attn_norm", &[Hidden.into()]);
    let mixer = match spec.mixer {
        super::MixerKind::Gdp => Mixer::Gdp(Box::new(part(m, path, "gdp", &[]))),
        super::MixerKind::SparseMqa => Mixer::Mqa {
            attn: Box::new(part(m, path, "mqa", &[])),
            indexer: spec
                .has_indexer
                .then(|| Box::new(part(m, path, "indexer", &[]))),
        },
    };
    let ffn = match spec.ffn {
        super::FfnKind::None => FfnBlock::None,
        super::FfnKind::Dense => FfnBlock::Dense {
            conn: part(m, path, "ffn_conn", &[]),
            norm: part(m, path, "ffn_norm", &[Hidden.into()]),
            mlp: Box::new(part(m, path, "dense", &[])),
        },
        super::FfnKind::Moe => FfnBlock::Moe {
            conn: part(m, path, "ffn_conn", &[]),
            norm: part(m, path, "ffn_norm", &[Hidden.into()]),
            moe: Box::new(part(
                m,
                path,
                "moe",
                &[spec.routed_ffn.map_or_else(|| Ffn.into(), DimExpr::from)],
            )),
        },
    };
    Block {
        attn_conn,
        attn_norm,
        mixer,
        ffn,
    }
}
