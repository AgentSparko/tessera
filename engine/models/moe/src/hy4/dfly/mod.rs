//! Hy4-flash built-in 0.85B DFly2 speculative drafter (`model.dfly_layers.*`).

use crate::hy4::Config as TargetConfig;
use tessera_graph::{Graph, Parts, Placement, VerifyError, verify};
use tessera_graph_passes::{MoeShard, Sharded, Shares, shard_mode};
use tessera_models_core::dflash_shard::shard_topk;
use tessera_models_core::keys::{At, Keys};
use tessera_models_core::shared::{NOPE, ROPE, Swiglu, join_rows, part};
use tessera_trace::DimName::*;
use tessera_trace::{
    Act, Composite, DType, Dim, DimExpr, DimName, Embed, EntryKind, Kept, Linear, Mask, Model,
    Norm, Pairs, PathSeg, Port, Role, Shape, Tensor, TensorType, Vector, Weights, each,
};

const Q_LORA: DimName = DimName::named("QLora");
const LATENT: DimName = DimName::named("Latent");
const HC_FFN: DimName = DimName::named("HcFfn");
const BLOCK: DimName = DimName::named("Block");
const CTX_KV: DimName = DimName::named("CtxKv");
const KFLY_HID_FFN: DimName = DimName::named("KflyHidFfn");
const KFLY_KV_FFN: DimName = DimName::named("KflyKvFfn");

/// Built-in Hy4-flash DFly2 drafter geometry.
#[derive(Clone, Debug, PartialEq)]
pub struct DflyConfig {
    pub layers: u64,
    pub vocab: u64,
    pub hidden: u64,
    pub heads: u64,
    pub q_lora: u64,
    pub kv_lora: u64,
    pub nope: u64,
    pub rope: u64,
    pub v_head: u64,
    pub intermediate: u64,
    pub hc_intermediate: u64,
    pub rope_theta: f32,
    pub eps: f32,
    pub mask_token: u32,
    pub target_kv_layers: Vec<u64>,
    pub draft_k: u64,
    pub slots: u64,
    pub max_context: u64,
    /// DFly2 KV ring window (`0` = causal).
    pub window: u64,
    /// Whether DFly attention layers include `post_proj_norm`.
    pub post_proj_norm: bool,
    /// Optional KFly nonlinear hidden adapter width (`0` = disabled).
    pub kfly_hid_ffn: u64,
    /// Optional KFly nonlinear KV adapter width (`0` = disabled).
    pub kfly_kv_ffn: u64,
}

impl DflyConfig {
    /// Parses DFly2 fields from a Hy4 `config.json`.
    pub fn read(k: &mut Keys, target: &TargetConfig, draft_k: u64) -> Option<Self> {
        let top = At::top();
        let (layers, target_kv_layers) = Self::layers(k)?;
        let mask_token: u32 = k.read_or(&top, "dfly_mask_token_id", 120_009u64) as u32;
        let local: Option<u64> = k.read_or(&top, "dfly_context_local_window", None);
        let window = local
            .filter(|&w| w > 0)
            .unwrap_or_else(|| k.read_or(&top, "dfly_target_index_topk", 2048));
        Some(Self {
            layers,
            vocab: target.stack.vocab,
            hidden: target.stack.hidden,
            heads: target.stack.heads,
            q_lora: target.q_latent,
            kv_lora: target.latent,
            nope: target.nope,
            rope: target.rope,
            v_head: target.stack.head_dim,
            intermediate: k.read_or(&top, "dfly_intermediate_size", 3 * target.stack.hidden),
            hc_intermediate: k.read_or(&top, "dfly_hc_intermediate_size", target.stack.hidden),
            rope_theta: target.rope_theta_dsa,
            eps: target.eps,
            mask_token,
            target_kv_layers,
            draft_k: draft_k.max(1),
            slots: target.stack.max_seqs,
            max_context: target.stack.max_context,
            window,
            post_proj_norm: target.post_proj_norm,
            kfly_hid_ffn: 0,
            kfly_kv_ffn: 0,
        })
    }

    /// The drafter layer count and target KV layers, if any.
    pub fn layers(k: &mut Keys) -> Option<(u64, Vec<u64>)> {
        let top = At::top();
        let layers: u64 = k.read_or(&top, "dfly_num_hidden_layers", 0);
        let target_kv_layers: Vec<u64> =
            k.read_or(&top, "dfly_target_kv_layers", vec![25u64, 29, 33, 37, 41]);
        (layers > 0 && target_kv_layers.len() == layers as usize)
            .then_some((layers, target_kv_layers))
    }

    /// Small test configuration for interpreter and TP sharding parity.
    pub fn small() -> Self {
        Self {
            layers: 2,
            vocab: 64,
            hidden: 32,
            heads: 4,
            q_lora: 16,
            kv_lora: 16,
            nope: 8,
            rope: 8,
            v_head: 8,
            intermediate: 48,
            hc_intermediate: 32,
            rope_theta: 1e7,
            eps: 1e-5,
            mask_token: 63,
            target_kv_layers: vec![0, 1],
            draft_k: 3,
            slots: 2,
            max_context: 32,
            window: 2048,
            post_proj_norm: true,
            kfly_hid_ffn: 0,
            kfly_kv_ffn: 0,
        }
    }

    /// Width of one layer's compressed MLA KV entry (`kv_lora + rope`).
    pub fn kv_dim(&self) -> u64 {
        self.kv_lora + self.rope
    }

    /// Target tap indices: KV layers then final hidden.
    pub fn target_taps(&self, t: u64) -> Vec<u64> {
        self.target_kv_layers
            .iter()
            .map(|&l| t + 2 + l)
            .chain([t + 1])
            .collect()
    }

    fn dims(&self) -> Vec<Dim> {
        let mut dims: Vec<Dim> = [
            (Vocab, self.vocab),
            (Hidden, self.hidden),
            (Heads, self.heads),
            (HeadDim, self.v_head),
            (Q_LORA, self.q_lora),
            (LATENT, self.kv_lora),
            (NOPE, self.nope),
            (ROPE, self.rope),
            (Ffn, self.intermediate),
            (HC_FFN, self.hc_intermediate),
            (Layers, self.layers),
            (BLOCK, self.draft_k + 1),
            (CTX_KV, self.layers * self.kv_dim()),
            (Seqs, self.slots),
        ]
        .map(|(n, v)| Dim::fixed(n, v))
        .into();
        dims.extend([
            Dim::bounded(Context, self.max_context),
            Dim::bounded(Rows, self.max_context),
            Dim::bounded(Picks, self.slots.max(1)),
        ]);
        if self.kfly_hid_ffn > 0 {
            dims.push(Dim::fixed(KFLY_HID_FFN, self.kfly_hid_ffn));
        }
        if self.kfly_kv_ffn > 0 {
            dims.push(Dim::fixed(KFLY_KV_FFN, self.kfly_kv_ffn));
        }
        dims
    }
}

struct DflyLayer {
    attn: super::GatedMla<super::Dsa>,
    post_attn_norm: Norm,
    mlp: Swiglu,
}

impl DflyLayer {
    fn declare_mode(m: &Model, p: &mut Vec<PathSeg>, post_norm: bool) -> Self {
        let hid: DimExpr = Hidden.into();
        Self {
            attn: super::GatedMla::declare_with(m, p, Q_LORA.into(), post_norm),
            post_attn_norm: part(m, p, "post_attn_norm", std::slice::from_ref(&hid)),
            mlp: part(m, p, "mlp", &[]),
        }
    }
}

struct KflyKvAdapter {
    norm: Norm,
    gate: Linear,
    up: Linear,
    down: Linear,
}

impl Weights for KflyKvAdapter {
    fn declare(m: &Model, p: &mut Vec<PathSeg>, _: &[DimExpr]) -> Self {
        let lat: DimExpr = LATENT.into();
        let ffn: DimExpr = KFLY_KV_FFN.into();
        Self {
            norm: part(m, p, "norm", std::slice::from_ref(&lat)),
            gate: part(m, p, "gate", &[lat.clone(), ffn.clone()]),
            up: part(m, p, "up", &[lat.clone(), ffn.clone()]),
            down: part(m, p, "down", &[ffn, lat]),
        }
    }
}

struct KflyAdapter {
    hid_norm: Norm,
    hid_gate: Linear,
    hid_up: Linear,
    hid_down: Linear,
    kv: Vec<KflyKvAdapter>,
}

impl KflyAdapter {
    fn declare(m: &Model) -> Self {
        let mut p = vec![PathSeg::Field("kfly_ad".into())];
        let hid: DimExpr = Hidden.into();
        let hffn: DimExpr = KFLY_HID_FFN.into();
        let hid_norm = part(m, &mut p, "hid_norm", std::slice::from_ref(&hid));
        let hid_gate = part(m, &mut p, "hid_gate", &[hid.clone(), hffn.clone()]);
        let hid_up = part(m, &mut p, "hid_up", &[hid.clone(), hffn.clone()]);
        let hid_down = part(m, &mut p, "hid_down", &[hffn, hid]);
        let kv = each(m, "kfly_ad_kv", Layers, |_| Vec::new());
        Self {
            hid_norm,
            hid_gate,
            hid_up,
            hid_down,
            kv,
        }
    }
}

struct DflyWeights {
    embed: Embed,
    mtp_enorm: Norm,
    mtp_hnorm: Norm,
    mtp_eh_proj: Linear,
    mtp_gate: Vector,
    layers: Vec<DflyLayer>,
    final_norm: Norm,
    hc_hidden_norm: Norm,
    hc_embed_norm: Norm,
    hc_gate: Linear,
    hc_up: Linear,
    hc_down: Linear,
    head: Linear,
    kfly_ad: Option<KflyAdapter>,
}

impl DflyWeights {
    fn declare(m: &Model, c: &DflyConfig, has_kfly_ad: bool) -> Self {
        let mut p = Vec::new();
        let [hid, hid2, hc] = [Hidden.into(), Hidden * 2u64, HC_FFN.into()];
        let norm = |p: &mut Vec<PathSeg>, n| part(m, p, n, std::slice::from_ref(&hid));
        let layers =
            tessera_models_core::shared::each_part(&mut p, "layers", c.layers as usize, |p| {
                DflyLayer::declare_mode(m, p, c.post_proj_norm)
            });
        Self {
            embed: part(m, &mut p, "embed", &[Vocab.into(), hid.clone()]),
            mtp_enorm: norm(&mut p, "mtp_enorm"),
            mtp_hnorm: norm(&mut p, "mtp_hnorm"),
            mtp_eh_proj: part(m, &mut p, "mtp_eh_proj", &[hid2.clone(), hid.clone()]),
            mtp_gate: part(m, &mut p, "mtp_gate", std::slice::from_ref(&hid)),
            layers,
            final_norm: norm(&mut p, "final_norm"),
            hc_hidden_norm: norm(&mut p, "hc_hidden_norm"),
            hc_embed_norm: norm(&mut p, "hc_embed_norm"),
            hc_gate: part(m, &mut p, "hc_gate", &[hid2.clone(), hc.clone()]),
            hc_up: part(m, &mut p, "hc_up", &[hid2, hc.clone()]),
            hc_down: part(m, &mut p, "hc_down", &[hc, hid.clone()]),
            head: part(m, &mut p, "head", &[hid, Vocab.into()]),
            kfly_ad: has_kfly_ad.then(|| KflyAdapter::declare(m)),
        }
    }
}

/// Builds the DFly2 commit-and-draft step graph producing `draft_k` tokens.
pub fn stepper(c: &DflyConfig) -> Graph {
    let m = Model::new(c.dims());
    let has_kfly_ad = c.kfly_hid_ffn > 0 && c.kfly_kv_ffn > 0;
    let w = DflyWeights::declare(&m, c, has_kfly_ad);
    let queries: DimExpr = DimExpr::Dim(Picks) * DimExpr::Dim(BLOCK);
    let kv_rows: DimExpr = DimExpr::Dim(Rows) + queries.clone();
    let p = |role, s: Vec<DimExpr>, dt| Port {
        role,
        ty: TensorType::new(Shape(s), dt),
    };
    let qv = || vec![queries.clone()];
    let [
        block_tokens,
        block_pos,
        rope_pos,
        block_slots,
        ctx_kv,
        target_hid,
        kv_pos,
        kv_slots,
        slot0_mask,
    ] = m.entry(
        EntryKind::Step,
        [
            p(Role::Tokens, qv(), DType::U32),
            p(Role::Positions, qv(), DType::U32),
            p(Role::Positions, qv(), DType::U32),
            p(Role::Slots, qv(), DType::U32),
            p(Role::Taps, vec![Rows.into(), CTX_KV.into()], DType::F32),
            p(Role::Taps, vec![Picks.into(), Hidden.into()], DType::F32),
            p(Role::Positions, vec![kv_rows.clone()], DType::U32),
            p(Role::Slots, vec![kv_rows], DType::U32),
            p(Role::Taps, vec![queries.clone(), 1u64.into()], DType::F32),
        ],
    );
    let kv_sh = vec![Seqs.into(), Context.into(), 1u64.into(), LATENT + ROPE];
    let kv_ty = TensorType::new(kv_sh, DType::F32);
    let kv_caches: Vec<Kept> = (0..c.layers).map(|_| m.kept(kv_ty.clone())).collect();
    let (scale, kv_dim) = (1.0 / ((c.nope + c.rope) as f32).sqrt(), c.kv_dim());
    let mask = if c.window > 0 && c.window < c.max_context {
        Mask::Back(c.window - 1)
    } else {
        Mask::Causal
    };
    let ph = || vec![Picks.into(), Hidden.into()];
    let pbh = || vec![Picks.into(), BLOCK.into(), Hidden.into()];

    let [h_draft, e0_emb] = m.composite(Composite::Model, || {
        let emb = m.embed(&block_tokens, &w.embed);
        let e0_raw = emb.reshape(pbh()).slice(1, 0u64, 1u64).reshape(ph());
        let target_hid = if let Some(ad) = &w.kfly_ad {
            let xn = target_hid.clone().rms_norm(&ad.hid_norm, c.eps);
            let g = xn
                .matmul(&ad.hid_gate)
                .act(Act::Silu)
                .mul(&target_hid.matmul(&ad.hid_up));
            target_hid.add(&g.matmul(&ad.hid_down))
        } else {
            target_hid
        };
        let fused0 = e0_raw
            .clone()
            .rms_norm(&w.mtp_enorm, c.eps)
            .concat(&target_hid.rms_norm(&w.mtp_hnorm, c.eps))
            .matmul(&w.mtp_eh_proj)
            .mul_vector(&w.mtp_gate)
            .reshape(vec![Picks.into(), 1u64.into(), Hidden.into()])
            .expand(1, BLOCK)
            .reshape(vec![queries.clone(), Hidden.into()]);
        let mut h = emb.add(&fused0.mul(&slot0_mask.expand(1, Hidden)));

        for (l, layer) in w.layers.iter().enumerate() {
            let [a_out] = m.composite(Composite::Attention, || {
                let x = h.rms_norm(&layer.attn.input_norm, c.eps);
                let q = x
                    .matmul(&layer.attn.q_a)
                    .rms_norm(&layer.attn.q_norm, c.eps)
                    .matmul(&layer.attn.q_b)
                    .reshape(vec![queries.clone(), Heads.into(), NOPE + ROPE]);
                let q_rope = q
                    .slice(2, NOPE, ROPE)
                    .rope(&rope_pos, c.rope_theta, Pairs::Adjacent);
                let kv = x.matmul(&layer.attn.kv_a);
                let (la, pe) = (kv.slice(1, 0u64, LATENT), kv.slice(1, LATENT, ROPE));
                let latent = la.rms_norm(&layer.attn.kv_norm, c.eps);
                let k_pe = pe.rope(&rope_pos, c.rope_theta, Pairs::Adjacent);
                let kv_hist = if let Some(ad) = &w.kfly_ad {
                    let ka = &ad.kv[l];
                    let off = l as u64 * kv_dim;
                    let lat = ctx_kv.slice(1, off, LATENT);
                    let pe = ctx_kv.slice(1, off + c.kv_lora, ROPE);
                    let ln = lat.clone().rms_norm(&ka.norm, c.eps);
                    let g = ln.matmul(&ka.gate).act(Act::Silu).mul(&lat.matmul(&ka.up));
                    lat.add(&g.matmul(&ka.down)).concat(&pe)
                } else {
                    ctx_kv.slice(1, l as u64 * kv_dim, kv_dim)
                };
                let kv_both = join_rows(&kv_hist, &latent.concat(&k_pe)).reshape(vec![
                    DimExpr::Dim(Rows) + queries.clone(),
                    1u64.into(),
                    LATENT + ROPE,
                ]);
                let k_all = kv_both.append(&kv_caches[l], [&kv_slots, &kv_pos]);
                let set = || {
                    let sh = vec![Heads.into(), NOPE + HeadDim, LATENT.into()];
                    layer.attn.kv_b.stored().reshape(sh)
                };
                let swap = [1, 0, 2];
                let to_lat = set().slice(1, 0u64, NOPE).permute(&[0, 2, 1]);
                let q_abs = q
                    .slice(2, 0u64, NOPE)
                    .permute(&swap)
                    .matmul_rows(&to_lat)
                    .permute(&swap)
                    .concat(&q_rope);
                let raw = m.attend_rows_sinks(
                    mask,
                    scale,
                    [&q_abs, &k_all, &k_all],
                    [&block_slots, &block_pos],
                    None,
                    layer.attn.sinks.stored(),
                );
                let attn = raw
                    .slice(2, 0u64, LATENT)
                    .permute(&swap)
                    .matmul_rows(&set().slice(1, NOPE, HeadDim))
                    .permute(&swap);
                let gate = x.matmul(&layer.attn.linear_gate).act(Act::Sigmoid);
                let proj = attn
                    .reshape(vec![queries.clone(), Heads * HeadDim])
                    .mul(&gate)
                    .matmul(&layer.attn.o);
                [match &layer.attn.post_proj_norm {
                    Some(norm) => proj.rms_norm(norm, c.eps),
                    None => proj,
                }]
            });
            h = h.add(&a_out);
            let [m_out] = m.composite(Composite::Mlp, || {
                [layer.mlp.eval(&h.rms_norm(&layer.post_attn_norm, c.eps))]
            });
            h = h.add(&m_out);
        }
        [h.rms_norm(&w.final_norm, c.eps), e0_raw]
    });
    let h_draft_3d = h_draft.reshape(pbh());
    let mut prev_emb = e0_emb;
    let mut drafted: Vec<Tensor> = Vec::with_capacity(c.draft_k as usize);
    for s in 0..c.draft_k {
        let h_s = h_draft_3d.slice(1, s + 1, 1u64).reshape(ph());
        let comb = h_s
            .rms_norm(&w.hc_hidden_norm, c.eps)
            .concat(&prev_emb.rms_norm(&w.hc_embed_norm, c.eps));
        let gated = comb
            .matmul(&w.hc_gate)
            .act(Act::Silu)
            .mul(&comb.matmul(&w.hc_up));
        let tok = h_s
            .add(&gated.matmul(&w.hc_down))
            .matmul(&w.head)
            .top_k(1u64)
            .reshape(vec![Picks.into()]);
        if s + 1 < c.draft_k {
            prev_emb = m.embed(&tok, &w.embed);
        }
        drafted.push(tok);
    }
    let out: Vec<(Role, &Tensor)> = drafted.iter().map(|t| (Role::Tokens, t)).collect();
    m.finish_many(&out)
}

/// Shards a DFly2 stepper graph across ranks.
pub fn shard(
    g: &Graph,
    parts: &Parts,
    shares: &Shares,
    moe: impl Into<MoeShard>,
) -> Result<Sharded, VerifyError> {
    let mut s = shard_mode(g, parts, shares, moe)?;
    shard_topk(&mut s.graph, parts, shares);
    s.whole
        .retain(|w| s.graph.weights[w.weight as usize].ty.placement == Placement::Replicated);
    verify(&s.graph)?;
    Ok(s)
}
