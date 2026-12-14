//! Qwen4 (`qwen4` / `qwen4_exp`): HC, PLE, GDN, QSA, dense or MoE.

mod config;
mod kfly;
mod mtp;

pub use config::{Config, Index, Ple, mtp_config, mtp_tap_layer};
pub use kfly::{KflyMeldConfig, KflyMeldMode};
pub use mtp::{mtp_stepper, mtp_stepper_host_embed};

use crate::qwen35::{
    DeltaNet, Full, KEY_DIM, KEY_HEADS, L2_EPS, Mixing, VALUE_DIM, VALUE_HEADS, norm, rotate_head,
};
use config::{
    GDN_HIST, HC, HC_RANK, INDEX_BLOCK_DIM, INDEX_DIM, INDEX_HEADS, INDEX_NOPE, PLE_DIM, PLE_HIST,
    PLE_LAYERS, PLE_WINDOW, SHARED_FFN,
};
use tessera_models_core::shared::{
    Attend, CalibTaps, CodedExperts, ExpertSet, NOPE, PlainExperts, Steps, Swiglu, TapSink, cat,
    hc_post, part, port, push_visual, routed_calib, rows, step_ports_vis,
};
use tessera_models_core::shared::{NormGate, norm_gate};
use tessera_trace::DimName::*;
use tessera_trace::{
    Act, CalibTap, Composite, DType, Dim, DimExpr, Embed, EntryKind, Graph, Kept, Linear, Mask,
    Model, PathSeg, Qsa, QsaMrope, Role, Taps, Tensor, TensorType, Vector, Weights, pick,
};

/// Grouped zero-centered RMSNorm over `[..lead, HC, Hidden]`, flattened.
fn grouped_norm(x: &Tensor, gain: &Vector, lead: &[DimExpr], eps: f32) -> Tensor {
    let r = x.rms(eps).reshape(cat(lead, [HC * Hidden]));
    r.add(&r.mul_vector(gain))
}

/// Final hyper-connection mixer collapsing streams to one residual.
#[derive(Weights)]
struct FinalMixer {
    #[shape(HC * Hidden)]
    norm: Vector,
    #[shape(HC * Hidden, HC_RANK)]
    down: Linear,
    #[shape(HC_RANK, HC * Hidden)]
    up: Linear,
}

/// The composite `FinalMixer::up_mix` marks: the gated mean of streams.
const HC_UP_MIX: &str = "hc_up_mix";

impl FinalMixer {
    fn up_mix(&self, m: &Model, hn: &Tensor, down: &Tensor, lead: &[DimExpr]) -> Tensor {
        let inputs = [("down", down), ("up", self.up.stored()), ("x", hn)];
        let body = || {
            let gate = down.matmul(&self.up);
            let mix_w = gate.act(Act::Sigmoid);
            let gated = hn.mul(&mix_w);
            let streams = gated.reshape(cat(lead, [HC.into(), Hidden.into()]));
            let mix = streams.mean(lead.len() as u32);
            let taps = vec![
                ("gate", gate),
                ("mix_w", mix_w),
                ("gated", gated),
                ("streams", streams),
            ];
            ([mix], Vec::new(), taps)
        };
        let [mix] = m.tapped(HC_UP_MIX, &inputs, ["mix"], body);
        mix
    }

    fn mix(&self, m: &Model, hn: &Tensor, lead: &[DimExpr], inv_hc: f32) -> Tensor {
        let down = hn.matmul(&self.down).scale(inv_hc).act(Act::Silu);
        self.up_mix(m, hn, &down, lead)
    }

    fn apply(&self, m: &Model, hyper: &Tensor, lead: &[DimExpr], c: &Config) -> Tensor {
        let hn = grouped_norm(hyper, &self.norm, lead, c.eps);
        self.mix(m, &hn, lead, (c.hc_count as f32).recip())
    }
}

/// Low-rank multi-stream hyper-connection with residual injection.
#[derive(Weights)]
struct HyperConn {
    #[flatten]
    mix: FinalMixer,
    #[shape(HC * Hidden, HC)]
    inject: Linear,
}

/// The composite `HyperConn::pre` marks: down rows and inject gates.
pub const HC_DOWN_INJECT: &str = "hc_down_inject";

impl HyperConn {
    fn pre(&self, m: &Model, hyper: &Tensor, lead: &[DimExpr], c: &Config) -> [Tensor; 2] {
        let inv_hc = (c.hc_count as f32).recip();
        let hn = grouped_norm(hyper, &self.mix.norm, lead, c.eps);
        let inputs = [
            ("x", &hn),
            ("down", self.mix.down.stored()),
            ("inject", self.inject.stored()),
        ];
        let body = || {
            let inj_in = hn.matmul(&self.inject).scale(inv_hc);
            let inj = inj_in.act(Act::Sigmoid).scale(2.0);
            let down_in = hn.matmul(&self.mix.down).scale(inv_hc);
            let values = vec![
                ("down_scale", down_in.clone()),
                ("inject_scale", inj_in),
                ("inject_gain", inj.clone()),
            ];
            ([down_in.act(Act::Silu), inj], values)
        };
        let [down, inj] = m.named(HC_DOWN_INJECT, &inputs, ["down", "inject"], body);
        [self.mix.up_mix(m, &hn, &down, lead), inj]
    }
}

/// Per-layer n-gram embedding block injected before layer attention.
#[derive(Weights)]
struct PleBlock {
    #[shape(PLE_DIM, HC * Hidden)]
    key_proj: Linear,
    #[shape(PLE_DIM, Hidden)]
    value_proj: Linear,
    #[shape(HC * Hidden, PLE_WINDOW)]
    conv: Taps,
    #[shape(HC * Hidden)]
    norm_key: Vector,
    #[shape(HC * Hidden)]
    norm_query: Vector,
    #[shape(HC * Hidden)]
    norm_conv: Vector,
}

impl PleBlock {
    fn apply(
        &self,
        c: &Config,
        hyper: &Tensor,
        ple: &Tensor,
        lead: &[DimExpr],
        step: Option<(&Kept, [&Tensor; 2])>,
    ) -> Tensor {
        let axis = lead.len() as u32;
        let p = c.ple.as_ref().expect("ple configured");
        let hc_shape = cat(lead, [HC.into(), Hidden.into()]);
        let key_raw = ple.matmul(&self.key_proj).reshape(hc_shape.clone());
        let key_n = grouped_norm(&key_raw, &self.norm_key, lead, c.eps).reshape(hc_shape.clone());
        let q_n = grouped_norm(hyper, &self.norm_query, lead, c.eps).reshape(hc_shape.clone());
        let val = ple.matmul(&self.value_proj);
        let dot = key_n
            .mul(&q_n)
            .mean(axis + 1)
            .scale((c.stack.hidden as f32).sqrt());
        let gate = dot.act(Act::SignedSqrt).act(Act::Sigmoid);
        let val_exp = val
            .reshape(cat(lead, [1u64.into(), Hidden.into()]))
            .expand(axis, HC);
        let gate_exp = gate
            .reshape(cat(lead, [HC.into(), 1u64.into()]))
            .expand(axis + 1, Hidden);
        let gv = val_exp.mul(&gate_exp);
        let gv_n = grouped_norm(&gv, &self.norm_conv, lead, c.eps);
        let conv = match step {
            Some((state, ids)) => gv_n.conv_rows(&self.conv, p.dilation, state, ids),
            None => gv_n.conv_dilated(&self.conv, p.dilation),
        };
        let conv = conv.act(Act::Silu).reshape(hc_shape);
        hyper.add(&gv).add(&conv)
    }
}

/// QSA indexer weights for one full-attention layer.
#[derive(Weights)]
struct QsaIndexer {
    #[shape(Hidden, (INDEX_HEADS + 1) * INDEX_DIM)]
    qk: Linear,
    #[shape(INDEX_DIM)]
    q_norm: Vector,
    #[shape(INDEX_DIM)]
    k_norm: Vector,
}

/// Gated GQA attention with optional QSA block indexer.
struct FullAttn {
    full: Full,
    indexer: Option<QsaIndexer>,
}

struct Pass<'a> {
    m: &'a Model,
    c: &'a Config,
    pos: &'a Tensor,
    mrope: Option<(&'a Tensor, Option<&'a Tensor>)>,
    lead: &'a [DimExpr],
}

impl Pass<'_> {
    fn rot(&self, t: Tensor, nope: Option<tessera_trace::DimName>) -> Tensor {
        let mr = self
            .mrope
            .map(|(r, _)| (r, self.c.mrope_section, self.c.mrope_interleaved));
        rotate_head(t, self.pos, mr, self.c.rope_theta, nope)
    }
    fn pick_qsa(
        &self,
        ix: &QsaIndexer,
        qk: Tensor,
        step: Option<(&Kept, Option<&Kept>, &Tensor)>,
    ) -> Tensor {
        let (c, cfg) = (self.c, self.c.qsa.expect("qsa configured"));
        let axis = self.lead.len() as u32;
        let q_width = INDEX_HEADS * INDEX_DIM;
        let q_raw = qk
            .slice(axis, 0u64, q_width.clone())
            .reshape(cat(self.lead, [INDEX_HEADS.into(), INDEX_DIM.into()]));
        let qn = norm(&q_raw, &ix.q_norm, c.eps);
        let q_idx = match c.rotary {
            0 => qn,
            _ => self.rot(qn, (c.rotary < cfg.head_dim).then_some(INDEX_NOPE)),
        };
        let k_raw = qk.slice(axis, q_width, INDEX_DIM);
        let mr_keys = self.mrope.and_then(|(_, k)| k).filter(|_| c.rotary > 0);
        let op = Qsa {
            compress: cfg.compress as u32,
            budget: cfg.budget as u32,
            rotary: c.rotary as u32,
            theta: c.rope_theta,
            eps: c.eps,
            ragged: false,
            mrope: mr_keys.map(|_| QsaMrope {
                sections: c.mrope_section,
                interleaved: c.mrope_interleaved,
            }),
            block_cache: None,
        };
        let kn = ix.k_norm.stored();
        let Some((idx_kept, blk_kept, slots)) = step else {
            return self.m.qsa_mrope(op, [&q_idx, &k_raw, kn], mr_keys);
        };
        let by = [slots, self.pos];
        let k_app = k_raw.append(idx_kept, by);
        match blk_kept {
            Some(bk) => self
                .m
                .qsa_rows_mrope_cached(op, [&q_idx, &k_app, kn], by, mr_keys, bk),
            None => self.m.qsa_rows_mrope(op, [&q_idx, &k_app, kn], by, mr_keys),
        }
    }

    #[allow(clippy::type_complexity)]
    fn full(
        &self,
        a: &FullAttn,
        h: &Tensor,
        step: Option<(&Kept, &Kept, Option<&Kept>, Option<&Kept>, &Tensor)>,
    ) -> Tensor {
        let (f, c) = (&a.full, self.c);
        let qk_idx = a.indexer.as_ref().map(|ix| h.matmul(&ix.qk));
        let (q_raw, k_raw, v_raw) = (h.matmul(&f.q), h.matmul(&f.k), h.matmul(&f.v));
        let picked = a.indexer.as_ref().zip(qk_idx).map(|(ix, qk)| {
            self.pick_qsa(
                ix,
                qk,
                step.map(|(_, _, ik, bk, sl)| (ik.expect("qsa index"), bk, sl)),
            )
        });
        let heads = Attend::new(
            &f.o,
            self.lead.to_vec(),
            [Heads.into(), KvHeads.into(), HeadDim.into()],
        );
        let both = heads.split(q_raw, Heads, HeadDim * 2u64);
        let last = both.ty().rank() as u32 - 1;
        let q = norm(&both.slice(last, 0u64, HeadDim), &f.q_norm, c.eps);
        let gate = both.slice(last, HeadDim, HeadDim).act(Act::Sigmoid);
        let k = norm(&heads.split(k_raw, KvHeads, HeadDim), &f.k_norm, c.eps);
        let v = heads.split(v_raw, KvHeads, HeadDim);
        let nope = c.partial().then_some(NOPE);
        let (q, k) = (self.rot(q, nope), self.rot(k, nope));
        let scale = 1.0 / (c.stack.head_dim as f32).sqrt();
        let out = match step {
            Some((k_kept, v_kept, _, _, slots)) => {
                let by = [slots, self.pos];
                let (k, v) = (k.append(k_kept, by), v.append(v_kept, by));
                self.m
                    .attend_rows(Mask::Causal, scale, [&q, &k, &v], by, picked.as_ref())
            }
            None => self
                .m
                .attend(Mask::Causal, scale, [&q, &k, &v], picked.as_ref()),
        };
        heads.merge(out.mul(&gate))
    }

    fn gdn(&self, d: &DeltaNet, h: &Tensor, step: Option<(&[Kept; 4], &Tensor)>) -> Tensor {
        let (c, lead) = (self.c, self.lead);
        let (q_raw, k_raw, v_raw, z_raw, a_raw, b_raw) = (
            h.matmul(&d.q),
            h.matmul(&d.k),
            h.matmul(&d.v),
            h.matmul(&d.z),
            h.matmul(&d.a),
            h.matmul(&d.b),
        );
        let (q_m, k_m, v_m) = match step {
            Some(([cq, ck, cv, _], sl)) => {
                let ids = [sl, self.pos];
                (
                    q_raw.conv_rows(&d.conv_q, 1, cq, ids).act(Act::Silu),
                    k_raw.conv_rows(&d.conv_k, 1, ck, ids).act(Act::Silu),
                    v_raw.conv_rows(&d.conv_v, 1, cv, ids).act(Act::Silu),
                )
            }
            None => (
                q_raw.conv(&d.conv_q).act(Act::Silu),
                k_raw.conv(&d.conv_k).act(Act::Silu),
                v_raw.conv(&d.conv_v).act(Act::Silu),
            ),
        };
        let key = [KEY_HEADS.into(), KEY_DIM.into()];
        let val = [VALUE_HEADS.into(), VALUE_DIM.into()];
        let width = c.linear.key_dim as f32;
        let q = q_m.reshape(cat(lead, key.clone())).rms(L2_EPS / width);
        let k = k_m
            .reshape(cat(lead, key))
            .rms(L2_EPS / width)
            .scale(width.sqrt().recip());
        let v = v_m.reshape(cat(lead, val.clone()));
        let decay = a_raw
            .add_vector(&d.dt_bias)
            .act(Act::Softplus)
            .mul(&d.a_log.stored().act(Act::Exp))
            .scale(-1.0);
        let rate = b_raw.act(Act::Sigmoid);
        let out = match step {
            Some(([_, _, _, st], sl)) => self.m.delta_rows(
                width.recip(),
                st,
                [&q, &k, &v],
                [&decay, &rate],
                [sl, self.pos],
            ),
            None => self.m.delta(width.recip(), [&q, &k, &v], [&decay, &rate]),
        };
        let by = NormGate {
            norm: &d.norm,
            eps: c.eps,
            act: c.gate_act,
            gate_first: false,
        };
        norm_gate(self.m, &by, &out, &z_raw, cat(lead, val))
            .reshape(cat(lead, [VALUE_HEADS * VALUE_DIM]))
            .matmul(&d.out)
    }
}

/// Shared expert MLP with scalar sigmoid output gate.
#[derive(Weights)]
struct SharedMlp {
    #[shape(Hidden, SHARED_FFN)]
    gate: Linear,
    #[shape(Hidden, SHARED_FFN)]
    up: Linear,
    #[shape(SHARED_FFN, Hidden)]
    down: Linear,
    #[shape(Hidden, 1)]
    scale: Linear,
}

impl SharedMlp {
    fn inner(&self, h: &Tensor) -> Tensor {
        h.matmul(&self.gate).act(Act::Silu).mul(&h.matmul(&self.up))
    }

    fn down(&self, h: &Tensor, inner: Tensor, gate: &Tensor) -> [Tensor; 2] {
        let last = h.ty().rank() as u32 - 1;
        let g = gate.expand(last, Hidden);
        [inner.matmul(&self.down).mul(&g), inner]
    }
}

/// Softmax top-k router paired with shared gate and SwiGLU.
fn route_gated(
    router: &Linear,
    shared: &SharedMlp,
    h: &Tensor,
    norm_topk_prob: bool,
) -> ([Tensor; 2], Tensor, Tensor) {
    let scores = h.matmul(router);
    let scale_raw = h.matmul(&shared.scale);
    let sh_in = shared.inner(h);
    let probs = scores.softmax();
    let ids = probs.top_k(TopK);
    let mut gates = probs.take(&ids);
    if norm_topk_prob {
        gates = gates.unit_sum();
    }
    let gate = scale_raw.act(Act::Sigmoid);
    ([ids, gates], gate, sh_in)
}

/// A layer's feed-forward block (dense MLP or routed MoE).
pub trait Routed: Weights {
    /// Weight path segment under each layer.
    const FIELD: &'static str;
    /// Composite region kind for this block.
    const KIND: Composite;

    /// The block's output, recording calibration taps in `taps`.
    fn apply_calib(&self, m: &Model, c: &Config, h: &Tensor, taps: &CalibTaps) -> Tensor;

    /// Output plus top-1 routed expert id, when routed.
    fn apply_calib_top1(
        &self,
        m: &Model,
        c: &Config,
        h: &Tensor,
        taps: &CalibTaps,
    ) -> (Tensor, Option<Tensor>) {
        (self.apply_calib(m, c, h, taps), None)
    }

    /// Rotates a tap into this layer's input gauge, when present.
    fn tap_gauge(&self, h: &Tensor) -> Tensor {
        h.clone()
    }
}

/// Dense SwiGLU feed-forward block.
#[derive(Weights)]
pub struct DenseMlp {
    #[flatten]
    pub mlp: Swiglu,
}

impl Routed for DenseMlp {
    const FIELD: &'static str = "mlp";
    const KIND: Composite = Composite::Mlp;

    fn apply_calib(&self, _: &Model, _: &Config, h: &Tensor, taps: &CalibTaps) -> Tensor {
        let [out, inner] = self.mlp.eval_tapped(h);
        taps.note(CalibTap::DenseDownIn, &inner);
        out
    }
}

/// Routed experts stored as `E`, plus gated shared expert.
#[derive(Weights)]
pub struct MoeOf<E: ExpertSet> {
    #[shape(Hidden, Experts)]
    router: Linear,
    #[flatten]
    experts: E,
    shared: SharedMlp,
}

pub type Moe = MoeOf<PlainExperts>;
pub type RotatedMoe = MoeOf<CodedExperts>;

impl<E: ExpertSet> MoeOf<E> {
    /// Applies routed and gated shared experts without calibration taps.
    pub(crate) fn apply(&self, m: &Model, h: &Tensor, norm_topk_prob: bool) -> Tensor {
        let (picks, gate, sh_in) = route_gated(&self.router, &self.shared, h, norm_topk_prob);
        let shared = || self.shared.down(h, sh_in, &gate);
        routed_calib(m, &self.experts, h, picks, shared, &CalibTaps::default())
    }
}

impl<E: ExpertSet> Routed for MoeOf<E> {
    const FIELD: &'static str = "moe";
    const KIND: Composite = Composite::Moe;

    fn apply_calib(&self, m: &Model, c: &Config, h: &Tensor, taps: &CalibTaps) -> Tensor {
        let (picks, gate, sh_in) = route_gated(&self.router, &self.shared, h, c.norm_topk_prob);
        let shared = || self.shared.down(h, sh_in, &gate);
        routed_calib(m, &self.experts, h, picks, shared, taps)
    }

    fn apply_calib_top1(
        &self,
        m: &Model,
        c: &Config,
        h: &Tensor,
        taps: &CalibTaps,
    ) -> (Tensor, Option<Tensor>) {
        let (picks, gate, sh_in) = route_gated(&self.router, &self.shared, h, c.norm_topk_prob);
        let top_ids = picks[0].clone();
        let shared = || self.shared.down(h, sh_in, &gate);
        (
            routed_calib(m, &self.experts, h, picks, shared, taps),
            Some(top_ids),
        )
    }

    fn tap_gauge(&self, h: &Tensor) -> Tensor {
        self.experts.tap_gauge(h)
    }
}

enum Mixer {
    Linear(Box<DeltaNet>),
    Full(Box<FullAttn>),
}

struct Layer<R: Routed> {
    ple: Option<PleBlock>,
    attn_hc: HyperConn,
    mixer: Mixer,
    mlp_hc: HyperConn,
    ffn: R,
}

struct Qwen4Exp<R: Routed> {
    embed: Option<Embed>,
    layers: Vec<Layer<R>>,
    final_hc: FinalMixer,
    head: Option<Embed>,
    kfly: Option<kfly::KflyMeldWeights>,
}

impl<R: Routed> Qwen4Exp<R> {
    fn declare(m: &Model, c: &Config, flags: [bool; 3]) -> Self {
        let [with_kfly_taps, host_embed, headless] = flags;
        assert!(!host_embed || !c.tied, "host embed requires untied head");
        let shape = [Vocab.into(), Hidden.into()];
        let embed = (!host_embed).then(|| part(m, &mut Vec::new(), "embed", &shape));
        let mut layers = Vec::with_capacity(c.layers.len());
        for (i, kind) in c.layers.iter().enumerate() {
            let mut path = vec![PathSeg::Field("layers".into()), PathSeg::Index(i as u32)];
            let ple = c.ple_slot(i).map(|_| part(m, &mut path, "ple", &[]));
            let attn_hc = part(m, &mut path, "attn_hc", &[]);
            let mixer = match kind {
                Mixing::Linear => Mixer::Linear(Box::new(part(m, &mut path, "linear", &[]))),
                Mixing::Full => {
                    path.push(PathSeg::Field("attn".into()));
                    let full = Full::declare(m, &mut path, &[]);
                    let indexer = c.qsa.map(|_| part(m, &mut path, "indexer", &[]));
                    path.pop();
                    Mixer::Full(Box::new(FullAttn { full, indexer }))
                }
            };
            let mlp_hc = part(m, &mut path, "mlp_hc", &[]);
            let ffn = part(m, &mut path, R::FIELD, &[]);
            layers.push(Layer {
                ple,
                attn_hc,
                mixer,
                mlp_hc,
                ffn,
            });
        }
        let final_hc = part(m, &mut Vec::new(), "final_hc", &[]);
        let head = (!c.tied && !headless).then(|| part(m, &mut Vec::new(), "head", &shape));
        let kfly = c.kfly_meld.as_ref().map(|kc| {
            let mut kp = vec![PathSeg::Field("kfly".into())];
            kfly::KflyMeldWeights::declare(m, &mut kp, kc, with_kfly_taps)
        });
        Self {
            embed,
            layers,
            final_hc,
            head,
            kfly,
        }
    }
}

enum LayerCache {
    Linear([Kept; 4]),
    Full {
        k: Kept,
        v: Kept,
        index: Option<Kept>,
        blocks: Option<Kept>,
    },
}

struct StepState<'a> {
    slots: &'a Tensor,
    /// Layers whose mean hidden row the step also returns.
    taps: &'a [u64],
    ple: Vec<Kept>,
    mrope: Option<Kept>,
    layers: Vec<LayerCache>,
}

/// Runs all layers, giving logits or `headless` hidden rows.
#[allow(clippy::too_many_arguments)]
fn run<R: Routed>(
    m: &Model,
    c: &Config,
    w: &Qwen4Exp<R>,
    [tokens, positions]: [&Tensor; 2],
    ple_in: Option<&Tensor>,
    vis: Option<&[Tensor; 3]>,
    step: Option<&StepState>,
    calib: &CalibTaps,
    headless: bool,
) -> (Tensor, Option<Tensor>) {
    let taps = step.map_or(&[][..], |s| s.taps);
    let lead: Vec<DimExpr> = match step {
        Some(_) => vec![Rows.into()],
        None => vec![Seqs.into(), Context.into()],
    };
    let axis = lead.len() as u32;
    // A lone tap exports its node, so copy live activations.
    let lone_copy = |x: &Tensor| match taps.len() {
        1 => x.scale(1.0),
        _ => x.clone(),
    };
    let body = || {
        let mut sink = TapSink::new(taps);
        let base_x = match (&w.embed, &c.ple) {
            (Some(embed), _) => m.embed(tokens, embed),
            (None, Some(p)) => {
                ple_in
                    .expect("ple")
                    .slice(axis, p.layers.len() as u64 * p.dim, Hidden)
            }
            (None, None) => ple_in.expect("ple").clone(),
        };
        let base_x = match vis {
            Some([_, embeds, mask]) => base_x.mul(&mask.expand(axis, Hidden)).add(embeds),
            None => base_x,
        };
        let mut hyper = base_x
            .reshape(cat(&lead, [1u64.into(), Hidden.into()]))
            .expand(axis, HC);
        let mrope_keys = match (vis.map(|v| &v[0]), step) {
            (Some(mr), Some(s)) => s.mrope.as_ref().map(|k| mr.append(k, [s.slots, positions])),
            (Some(mr), None) if c.qsa.is_some() && c.rotary > 0 => Some(mr.clone()),
            _ => None,
        };
        let pass = Pass {
            m,
            c,
            pos: positions,
            mrope: vis.map(|v| (&v[0], mrope_keys.as_ref())),
            lead: &lead,
        };
        let final_mix_id = 3000 + w.layers.len() as u64;
        let final_kfly_ti = if step.is_some() && taps.contains(&final_mix_id) {
            c.kfly_meld
                .as_ref()
                .and_then(|kc| kc.final_mix_tap_index(w.layers.len()))
        } else {
            None
        };
        let mut last_top1: Option<Tensor> = None;
        for (i, l) in w.layers.iter().enumerate() {
            let plain_id = i as u64 + 1;
            let gauge_id = 1000 + plain_id;
            let router_id = 2000 + plain_id;
            // SGLang's DFlash tap: this attention input, mixing layer i-1.
            let mix_id = 3000 + i as u64;
            let kfly_ti = if step.is_some() && taps.contains(&plain_id) {
                c.kfly_meld.as_ref().and_then(|kc| kc.tap_index(i))
            } else {
                None
            };
            let want_mix = step.is_some() && taps.contains(&mix_id);
            let kfly_mix_ti = if want_mix {
                c.kfly_meld.as_ref().and_then(|kc| kc.mix_tap_index(i))
            } else {
                None
            };
            let need_final_top1 = i + 1 == w.layers.len() && final_kfly_ti.is_some();
            let want_router = step.is_some() && taps.contains(&router_id);
            let need_top1 =
                kfly_ti.is_some() || kfly_mix_ti.is_some() || need_final_top1 || want_router;
            let run_attn = |h_in: &Tensor| {
                let [mixed, inj] = l.attn_hc.pre(m, h_in, &lead, c);
                let [attn_out] = m.composite(Composite::Attention, || {
                    let out = match (&l.mixer, step.map(|s| (&s.layers[i], s.slots))) {
                        (Mixer::Linear(net), Some((LayerCache::Linear(st), sl))) => {
                            pass.gdn(net, &mixed, Some((st, sl)))
                        }
                        (Mixer::Linear(net), None) => pass.gdn(net, &mixed, None),
                        (
                            Mixer::Full(attn),
                            Some((
                                LayerCache::Full {
                                    k,
                                    v,
                                    index,
                                    blocks,
                                },
                                sl,
                            )),
                        ) => pass.full(
                            attn,
                            &mixed,
                            Some((k, v, index.as_ref(), blocks.as_ref(), sl)),
                        ),
                        (Mixer::Full(attn), None) => pass.full(attn, &mixed, None),
                        _ => unreachable!("layer cache matches mixer"),
                    };
                    [out]
                });
                (hc_post(h_in, &attn_out, &inj, &lead, HC), mixed)
            };
            let prep_layer = || {
                let mut h_in = hyper.clone();
                if let (Some(ple), Some(slot)) = (&l.ple, c.ple_slot(i)) {
                    let p = c.ple.as_ref().expect("ple configured");
                    let off = slot as u64 * p.dim;
                    let ple_emb = ple_in.expect("ple port present").slice(axis, off, PLE_DIM);
                    let ple_step = step.map(|s| (&s.ple[slot], [s.slots, positions]));
                    h_in = ple.apply(c, &h_in, &ple_emb, &lead, ple_step);
                }
                let (mid, mixed) = run_attn(&h_in);
                let [mlp_in, mlp_inj] = l.mlp_hc.pre(m, &mid, &lead, c);
                calib.note(CalibTap::MlpIn, &mlp_in);
                let (mlp_out, top1) = if need_top1 {
                    let [mo, t1] = m.composite(R::KIND, || {
                        let (mo, t1) = l.ffn.apply_calib_top1(m, c, &mlp_in, calib);
                        [mo, t1.expect("top1 requires routed MoE layer")]
                    });
                    (mo, Some(t1))
                } else {
                    let [mo] = m.composite(R::KIND, || [l.ffn.apply_calib(m, c, &mlp_in, calib)]);
                    (mo, None)
                };
                (hc_post(&mid, &mlp_out, &mlp_inj, &lead, HC), top1, mixed)
            };
            let (next, top1_opt, mix_in) = match (need_top1, want_mix) {
                (false, false) => {
                    let [n] = m.composite(Composite::Layer, || [prep_layer().0]);
                    (n, None, None)
                }
                (true, false) => {
                    let [n, t] = m.composite(Composite::Layer, || {
                        let (n, t, _) = prep_layer();
                        [n, t.expect("top1 captured")]
                    });
                    (n, Some(t), None)
                }
                (false, true) => {
                    let [n, x] = m.composite(Composite::Layer, || {
                        let (n, _, x) = prep_layer();
                        [n, x]
                    });
                    (n, None, Some(x))
                }
                (true, true) => {
                    let [n, t, x] = m.composite(Composite::Layer, || {
                        let (n, t, x) = prep_layer();
                        [n, t.expect("top1 captured"), x]
                    });
                    (n, Some(t), Some(x))
                }
            };
            hyper = next;
            if need_final_top1 {
                last_top1 = top1_opt.clone();
            }
            if let Some(x) = &mix_in {
                let tapped = match (kfly_mix_ti, &top1_opt, &w.kfly) {
                    (Some(ti), Some(r1), Some(kw)) => kw.apply_tap(m, c, x, r1, ti),
                    _ => lone_copy(x),
                };
                sink.record(mix_id, &tapped);
            }
            if !taps.is_empty() {
                if taps.contains(&plain_id) {
                    let mean_h = hyper.mean(axis);
                    let tapped = match (kfly_ti, &top1_opt, &w.kfly) {
                        (Some(ti), Some(r1), Some(kw)) => kw.apply_tap(m, c, &mean_h, r1, ti),
                        _ => mean_h,
                    };
                    sink.record(plain_id, &tapped);
                }
                if taps.contains(&gauge_id) {
                    sink.record(gauge_id, &l.ffn.tap_gauge(&hyper.mean(axis)));
                }
                if want_router {
                    let r1 = top1_opt
                        .as_ref()
                        .expect("top1 captured")
                        .cast(DType::F32)
                        .slice(1, 0u64, 1u64);
                    sink.record(router_id, &r1);
                }
            }
        }
        if !taps.is_empty() {
            let mtp_id = w.layers.len() as u64 + 1;
            if taps.contains(&mtp_id) {
                sink.record(mtp_id, &hyper.reshape(cat(&lead, [HC * Hidden])));
            }
        }
        let h = w.final_hc.apply(m, &hyper, &lead, c);
        if !taps.is_empty() {
            let final_h_id = w.layers.len() as u64 + 2;
            if taps.contains(&final_h_id) {
                sink.record(final_h_id, &h);
            }
            if taps.contains(&final_mix_id) {
                let tapped = match (final_kfly_ti, &last_top1, &w.kfly) {
                    (Some(ti), Some(r1), Some(kw)) => kw.apply_tap(m, c, &h, r1, ti),
                    _ => lone_copy(&h),
                };
                sink.record(final_mix_id, &tapped);
            }
        }
        if headless {
            return (h, sink.join());
        }
        let h_head = match &w.kfly {
            Some(kw) => kw.apply_head_lock(h),
            None => h,
        };
        let logits = h_head.unembed(w.head.as_ref().or(w.embed.as_ref()).expect("head"));
        (logits, sink.join())
    };
    if taps.is_empty() {
        let [logits] = m.composite(Composite::Model, || [body().0]);
        return (logits, None);
    }
    let [logits, tapped] = m.composite(Composite::Model, || {
        let (l, t) = body();
        [l, t.expect("taps requested")]
    });
    (logits, Some(tapped))
}

fn traced<R: Routed>(c: &Config, calib: CalibTaps, headless: bool) -> Graph {
    let m = Model::new(c.dims());
    let w = Qwen4Exp::<R>::declare(&m, c, [false, false, headless]);
    let mut ports = vec![
        port(Role::Tokens, [Seqs, Context], DType::U32),
        port(Role::Positions, [Seqs, Context], DType::U32),
    ];
    if c.ple.is_some() {
        let shape = vec![Seqs.into(), Context.into(), PLE_LAYERS * PLE_DIM];
        ports.push(port(Role::Ple, shape, DType::F32));
    }
    if c.multimodal {
        push_visual(&mut ports, &rows([]), true);
    }
    let mut ins = m.entry_many(EntryKind::Forward, &ports).into_iter();
    let mut next = || ins.next().unwrap();
    let [tokens, positions] = [next(), next()];
    let ple = c.ple.as_ref().map(|_| next());
    let vis = c.multimodal.then(|| [next(), next(), next()]);
    let inputs = [&tokens, &positions];
    let (logits, _) = run(
        &m,
        c,
        &w,
        inputs,
        ple.as_ref(),
        vis.as_ref(),
        None,
        &calib,
        headless,
    );
    calib.finish(&m, &logits)
}

/// Whole-sequence forward graph.
pub fn program<R: Routed>(c: &Config) -> Graph {
    traced::<R>(c, CalibTaps::default(), false)
}

/// Whole-sequence graph giving each row's last hidden state.
pub fn hidden_program<R: Routed>(c: &Config) -> Graph {
    traced::<R>(c, CalibTaps::default(), true)
}

/// Whole-sequence forward graph with per-layer calibration taps.
pub fn calib_program<R: Routed>(c: &Config) -> Graph {
    traced::<R>(c, CalibTaps::on(), false)
}

/// Ragged step graph with kept KV and recurrent states.
pub fn stepper<R: Routed>(c: &Config) -> Graph {
    stepper_of::<R>(c, false, false)
}

/// Ragged step graph taking token embeddings from host `Role::Ple`.
pub fn stepper_host_embed<R: Routed>(c: &Config) -> Graph {
    stepper_of::<R>(c, true, false)
}

/// Ragged step graph giving each row's last hidden state.
pub fn hidden_stepper<R: Routed>(c: &Config) -> Graph {
    stepper_of::<R>(c, false, true)
}

/// Ragged hidden-state step graph with host token embeddings.
pub fn hidden_stepper_host<R: Routed>(c: &Config) -> Graph {
    stepper_of::<R>(c, true, true)
}

fn stepper_of<R: Routed>(c: &Config, host_embed: bool, headless: bool) -> Graph {
    let mut dims = c.dims();
    dims.push(Dim::bounded(Rows, c.stack.max_context));
    let m = Model::new(dims);
    let taps = !headless && !c.stack.taps.is_empty();
    let w = Qwen4Exp::<R>::declare(&m, c, [taps, host_embed, headless]);
    let ple_w: Option<DimExpr> = match (c.ple.is_some(), host_embed) {
        (true, false) => Some(PLE_LAYERS * PLE_DIM),
        (true, true) => Some(PLE_LAYERS * PLE_DIM + Hidden),
        (false, true) => Some(Hidden.into()),
        (false, false) => None,
    };
    let ple = ple_w.map(|d| port(Role::Ple, vec![Rows.into(), d], DType::F32));
    let masked = c.stack.steps == Steps::Masked;
    let ([tokens, positions, slots], ple_in, vis, allowed) =
        step_ports_vis(&m, masked, ple, c.multimodal, true);
    let vis = vis.map(|(mr, e, mk)| [mr.expect("mrope"), e, mk]);
    let kept = |shape: Vec<DimExpr>| m.kept(TensorType::new(shape, DType::F32));
    let ple_n = c.ple.as_ref().map_or(0, |p| p.layers.len());
    let ple_state = (0..ple_n)
        .map(|_| kept(vec![Seqs.into(), PLE_HIST.into(), HC * Hidden]))
        .collect();
    let has_qsa = c.qsa.is_some() && c.rotary > 0 && c.layers.contains(&Mixing::Full);
    let mrope_state =
        (c.multimodal && has_qsa).then(|| m.kept(TensorType::new(rows([3u64.into()]), DType::U32)));
    let (kw, vw, kv) = (
        KEY_HEADS * KEY_DIM,
        VALUE_HEADS * VALUE_DIM,
        rows([KvHeads.into(), HeadDim.into()]),
    );
    let qsa = c.qsa;
    let blks = qsa.filter(|q| q.head_dim.is_multiple_of(q.compress));
    let layers = c
        .layers
        .iter()
        .map(|kind| match kind {
            Mixing::Linear => LayerCache::Linear([
                kept(vec![Seqs.into(), GDN_HIST.into(), kw.clone()]),
                kept(vec![Seqs.into(), GDN_HIST.into(), kw.clone()]),
                kept(vec![Seqs.into(), GDN_HIST.into(), vw.clone()]),
                kept(vec![
                    Seqs.into(),
                    VALUE_HEADS.into(),
                    KEY_DIM.into(),
                    VALUE_DIM.into(),
                ]),
            ]),
            Mixing::Full => LayerCache::Full {
                k: kept(kv.clone()),
                v: kept(kv.clone()),
                index: qsa.map(|_| kept(rows([INDEX_DIM.into()]))),
                blocks: blks.map(|_| kept(rows([INDEX_BLOCK_DIM.into()]))),
            },
        })
        .collect();
    let state = StepState {
        slots: &slots,
        taps: &c.stack.taps,
        ple: ple_state,
        mrope: mrope_state,
        layers,
    };
    let ins = [&tokens, &positions];
    let (logits, taps) = run(
        &m,
        c,
        &w,
        ins,
        ple_in.as_ref(),
        vis.as_ref(),
        Some(&state),
        &CalibTaps::default(),
        headless,
    );
    if headless {
        return m.finish([(Role::Taps, &logits)]);
    }
    if c.stack.taps.is_empty() {
        return pick(&m, &logits, allowed.as_ref(), taps.as_ref());
    }
    let _ = pick(&m, &logits, allowed.as_ref(), taps.as_ref());
    // Shared unembed entry for headless MTP drafting.
    let [h_in] = m.entry(
        EntryKind::Forward,
        [port(Role::Taps, [Rows, Hidden], DType::F32)],
    );
    let head_logits = h_in.unembed(w.head.as_ref().or(w.embed.as_ref()).expect("head"));
    let head_ids = head_logits.top_k(1u64).reshape([Rows]);
    m.finish([(Role::Tokens, &head_ids), (Role::Logits, &head_logits)])
}

tessera_models_core::traced!(
    "qwen4_dense",
    Config::dense_tiny,
    Config::qwen4_27b,
    [DenseMlp]
);
tessera_models_core::traced!("qwen4_moe", Config::moe_tiny, Config::qwen4_35b_a3b, [Moe]);
