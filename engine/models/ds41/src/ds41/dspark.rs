//! DeepSeek-V4.1 built-in 3-layer DSpark MTP drafter.

use super::{
    HC, HC_MAP, HC_SCALE, NOPE, O_GROUP_IN, O_GROUPS, O_RANK, Q_LATENT, ROPE, ROPE_HALF, ROPE_POS,
    Routed, SHARED_FFN, build_rope, hc_apply_at, hc_collapse_at, hc_mixes_at, rope_heads,
};
use tessera_models_core::shared::{HyperWeights, Stack, join, join_rows, part, port, rows};
use tessera_trace::DimName::*;
use tessera_trace::{
    Act, Composite, DType, Dim, DimExpr, Embed, EntryKind, Graph, Kept, Linear, Mask, Model, Norm,
    PathSeg, Role, Tensor, TensorType, Vector,
};

/// Default top-k shortlist width (0 = exact full-vocab Markov).
pub const DEFAULT_SHORTLIST: u64 = 0;

/// Configuration for the DeepSeek-V4.1 built-in DSpark MTP drafter.
#[derive(Clone, Debug)]
pub struct Config {
    pub stack: Stack,
    pub target_hidden: u64,
    pub target_layers: Vec<u64>,
    pub block_size: u64,
    pub noise_token: u32,
    pub markov_rank: u64,
    pub markov_shortlist: u64,
    pub shared_ffn: u64,
    pub experts: u64,
    pub top_k: u64,
    pub gate_temp: f32,
    pub norm_topk_prob: bool,
    pub route_scale: f32,
    pub swiglu_limit: f32,
    pub rope: u64,
    pub q_latent: u64,
    pub o_groups: u64,
    pub o_rank: u64,
    pub sliding_window: u64,
    pub rope_theta: f32,
    pub hc_mult: u64,
    pub hc_eps: f32,
    pub hc_sinkhorn_iters: u64,
    pub eps: f32,
}

impl Config {
    /// DeepSeek-V4.1-Flash released 3-layer DSpark MTP sizes.
    pub fn ds41_flash(max_seqs: u64, max_context: u64) -> Self {
        Self {
            stack: Stack::sized([129_280, 5120, 3, 64, 512, 2304], max_seqs, max_context),
            target_hidden: 5120,
            target_layers: vec![37, 38, 39],
            block_size: 5,
            noise_token: 128_799,
            markov_rank: 256,
            markov_shortlist: DEFAULT_SHORTLIST,
            shared_ffn: 2304,
            experts: 128,
            top_k: 3,
            gate_temp: 1.0,
            norm_topk_prob: true,
            route_scale: 1.5,
            swiglu_limit: 10.0,
            rope: 64,
            q_latent: 1280,
            o_groups: 8,
            o_rank: 1024,
            sliding_window: 128,
            rope_theta: 10_000.0,
            hc_mult: 4,
            hc_eps: 1e-6,
            hc_sinkhorn_iters: 20,
            eps: 1e-20,
        }
    }

    /// Compact 1-layer test config paired with `ds41_small`.
    pub fn small(t: &super::Config) -> Self {
        let s = &t.stack;
        let sz = [s.vocab, s.hidden, 1, s.heads, s.head_dim, s.ffn];
        Self {
            stack: Stack::sized(sz, s.max_seqs, s.max_context),
            target_hidden: s.hidden,
            target_layers: vec![s.layers - 2, s.layers - 1],
            block_size: 3,
            noise_token: (s.vocab - 1) as u32,
            markov_rank: 16,
            markov_shortlist: 16,
            shared_ffn: t.shared_ffn,
            experts: t.experts,
            top_k: t.top_k,
            rope: t.rope,
            q_latent: t.q_latent,
            o_groups: t.o_groups,
            o_rank: t.o_rank,
            sliding_window: t.sliding_window,
            hc_sinkhorn_iters: t.hc_sinkhorn_iters,
            ..Self::ds41_flash(s.max_seqs, s.max_context)
        }
    }

    /// Concatenated target tap width fed to `fc`.
    pub fn tap_width(&self) -> u64 {
        self.target_hidden * self.target_layers.len() as u64
    }

    /// Active shortlist width when smaller than vocabulary.
    pub fn active_shortlist(&self) -> Option<u64> {
        let (k, v) = (self.markov_shortlist, self.stack.vocab);
        (k >= 2 && k < v && v <= (1u64 << 24)).then_some(k)
    }

    /// Precomputed plain RoPE tables (`theta = rope_theta`, no YaRN).
    pub fn plain_rope(&self) -> [Vec<f32>; 2] {
        let (ctx, rd) = (self.stack.max_context as usize, self.rope as usize);
        build_rope(ctx, rd, self.rope_theta, None, 1)
    }

    pub fn dims(&self) -> Vec<Dim> {
        let s = &self.stack;
        let max_rows = s.max_context.max(s.max_seqs * self.block_size);
        let o_in = (s.heads / self.o_groups) * s.head_dim;
        let mut dims = s.dims(&[
            (Embedding, self.tap_width()),
            (HC, self.hc_mult),
            (HC_MAP, (2 + self.hc_mult) * self.hc_mult),
            (HC_SCALE, 3),
            (NOPE, s.head_dim.saturating_sub(self.rope)),
            (ROPE, self.rope),
            (ROPE_POS, s.max_context),
            (ROPE_HALF, self.rope / 2),
            (Q_LATENT, self.q_latent),
            (O_GROUPS, self.o_groups),
            (O_RANK, self.o_rank),
            (O_GROUP_IN, o_in),
            (SHARED_FFN, self.shared_ffn),
            (Experts, self.experts),
            (TopK, self.top_k),
        ]);
        dims.extend([
            Dim::bounded(Rows, max_rows),
            Dim::bounded(Picks, s.max_seqs),
        ]);
        dims
    }

    fn moe_cfg(&self) -> super::Config {
        super::Config {
            gate_temp: self.gate_temp,
            norm_topk_prob: self.norm_topk_prob,
            top_k: self.top_k,
            route_scale: self.route_scale,
            swiglu_limit: self.swiglu_limit,
            ..super::Config::ds41_small()
        }
    }
}

struct DsparkAttn {
    wq_a: Linear,
    q_norm: Norm,
    wq_b: Linear,
    wkv: Linear,
    kv_norm: Norm,
    wo_a: Linear,
    wo_b: Linear,
    attn_sink: Vector,
}

impl DsparkAttn {
    fn declare(m: &Model, p: &mut Vec<PathSeg>) -> Self {
        let (hid, hd): (DimExpr, DimExpr) = (Hidden.into(), HeadDim.into());
        Self {
            wq_a: part(m, p, "wq_a", &[hid.clone(), Q_LATENT.into()]),
            q_norm: part(m, p, "q_norm", &[Q_LATENT.into()]),
            wq_b: part(m, p, "wq_b", &[Q_LATENT.into(), Heads * HeadDim]),
            wkv: part(m, p, "wkv", &[hid.clone(), hd.clone()]),
            kv_norm: part(m, p, "kv_norm", &[hd]),
            wo_a: part(m, p, "wo_a", &[O_GROUP_IN.into(), O_GROUPS * O_RANK]),
            wo_b: part(m, p, "wo_b", &[O_GROUPS * O_RANK, hid]),
            attn_sink: part(m, p, "attn_sink", &[Heads.into()]),
        }
    }
}

struct DsparkLayer<R: Routed> {
    hc_attn: HyperWeights,
    attn_norm: Norm,
    attn: DsparkAttn,
    hc_ffn: HyperWeights,
    ffn_norm: Norm,
    ffn: R,
}

struct MarkovHead {
    w1: Tensor,
    w2: Tensor,
    conf_proj: Linear,
    conf_bias: Vector,
}

fn pair_wt(m: &Model, group: &str, leaf: &str, dims: impl Into<Vec<DimExpr>>) -> Tensor {
    let p = [PathSeg::Field(group.into()), PathSeg::Field(leaf.into())];
    m.weight(&p, TensorType::new(dims.into(), DType::F32))
}

fn cat_ids(toks: Vec<Tensor>, n: u64) -> Tensor {
    toks.into_iter()
        .reduce(|a, b| a.concat(&b))
        .expect("block_size >= 1")
        .reshape(vec![Picks * n])
        .cast(DType::U32)
}

fn join_steps(xs: Vec<Tensor>, n: u64, d: DimExpr) -> Tensor {
    xs.into_iter()
        .reduce(|a, b| join(&a, &b))
        .expect("block_size >= 1")
        .reshape(vec![Picks * n, d])
}

impl MarkovHead {
    fn declare(m: &Model, c: &Config) -> Self {
        let (r, in_d) = (c.markov_rank, c.stack.hidden + c.markov_rank);
        let proj = pair_wt(m, "confidence_head", "proj", [1u64.into(), in_d.into()]);
        Self {
            w1: pair_wt(m, "markov_head", "markov_w1", [Vocab.into(), r.into()]),
            w2: pair_wt(m, "markov_head", "markov_w2", [Vocab.into(), r.into()]),
            conf_proj: Linear::of(proj),
            conf_bias: Vector::of(pair_wt(m, "confidence_head", "bias", [1u64.into()])),
        }
    }

    fn conf(&self, x_pre: &Tensor, stacked: &Tensor, n: u64) -> Tensor {
        x_pre
            .concat(stacked)
            .matmul(&self.conf_proj)
            .add_vector(&self.conf_bias)
            .act(Act::Sigmoid)
            .reshape(vec![Picks * n])
    }

    fn step_emb(&self, prev: Option<&Tensor>, anchor: &Tensor, r: u64) -> Tensor {
        match prev {
            None => anchor.clone(),
            Some(tok) => self.w1.gather(tok).reshape(vec![Picks.into(), r.into()]),
        }
    }

    fn walk(&self, c: &Config, x: &Tensor, logits: &Tensor, blk: &Tensor) -> [Tensor; 3] {
        let (n, r) = (c.block_size, c.markov_rank);
        let anchor = self
            .w1
            .gather(blk)
            .reshape(vec![Picks.into(), n.into(), r.into()])
            .slice(1, 0u64, 1u64)
            .reshape(vec![Picks.into(), r.into()]);
        match c.active_shortlist() {
            Some(k) => self.walk_shortlist(c, k, x, logits, blk, &anchor),
            None => self.walk_exact(c, x, logits, &anchor),
        }
    }

    fn walk_shortlist(
        &self,
        c: &Config,
        k: u64,
        x_pre: &Tensor,
        logits: &Tensor,
        blk: &Tensor,
        anchor: &Tensor,
    ) -> [Tensor; 3] {
        let (n, r, v) = (c.block_size, c.markov_rank, c.stack.vocab);
        let cands = logits.top_k(k);
        let (base_vals, cands_f) = (logits.take(&cands), cands.cast(DType::F32));
        let pad_mask = cands_f
            .shift(-((v - 1) as f32))
            .max(0.0)
            .min(1.0)
            .scale(-1e30)
            .scale(1e10);
        let cflat = cands.reshape(vec![Picks * (n * k)]);
        let w2_sub =
            self.w2
                .gather(&cflat)
                .reshape(vec![Picks.into(), n.into(), k.into(), r.into()]);
        let r3 = |t: &Tensor| t.reshape(vec![Picks.into(), n.into(), k.into()]);
        let (b3, c3, p3) = (r3(&base_vals), r3(&cands_f), r3(&pad_mask));
        let (mut prev, mut toks) = (None, Vec::with_capacity(n as usize));
        for step in 0..n {
            let sl = |t: &Tensor| t.slice(1, step, 1u64).reshape(vec![Picks.into(), k.into()]);
            let w2_s = w2_sub
                .slice(1, step, 1u64)
                .reshape(vec![Picks.into(), k.into(), r.into()]);
            let emb = self.step_emb(prev.as_ref(), anchor, r);
            let bias_s = emb
                .reshape(vec![Picks.into(), 1u64.into(), r.into()])
                .matmul_rows(&w2_s)
                .reshape(vec![Picks.into(), k.into()]);
            let pick = sl(&b3).add(&bias_s).add(&sl(&p3)).top_k(1u64);
            let tok_f = sl(&c3).take(&pick);
            prev = Some(tok_f.cast(DType::U32));
            toks.push(tok_f);
        }
        let ids = cat_ids(toks, n);
        let anc_f = blk
            .cast(DType::F32)
            .reshape(vec![Picks.into(), n.into()])
            .slice(1, 0u64, 1u64);
        let prev_toks = if n == 1 {
            anc_f.reshape(vec![Picks * n]).cast(DType::U32)
        } else {
            let i2d = ids.cast(DType::F32).reshape(vec![Picks.into(), n.into()]);
            anc_f
                .concat(&i2d.slice(1, 0u64, n - 1))
                .reshape(vec![Picks * n])
                .cast(DType::U32)
        };
        let stacked = self.w1.gather(&prev_toks);
        let conf = self.conf(x_pre, &stacked, n);
        let corrected = logits.add(&stacked.matmul(&Linear::of(self.w2.clone())));
        [ids, conf, corrected]
    }

    fn walk_exact(&self, c: &Config, x: &Tensor, logits: &Tensor, anc: &Tensor) -> [Tensor; 3] {
        let (n, r) = (c.block_size, c.markov_rank);
        let w2_lin = Linear::of(self.w2.clone());
        let base3 = logits.reshape(vec![Picks.into(), n.into(), Vocab.into()]);
        let (mut prev, mut toks, mut embs, mut outs) = (None, Vec::new(), Vec::new(), Vec::new());
        for step in 0..n {
            let base = base3
                .slice(1, step, 1u64)
                .reshape(vec![Picks.into(), Vocab.into()]);
            let emb = self.step_emb(prev.as_ref(), anc, r);
            let cur = base.add(&emb.matmul(&w2_lin));
            let tok = cur.top_k(1u64);
            toks.push(tok.cast(DType::F32));
            prev = Some(tok);
            embs.push(emb.reshape(vec![Picks.into(), 1u64.into(), r.into()]));
            outs.push(cur.reshape(vec![Picks.into(), 1u64.into(), Vocab.into()]));
        }
        let ids = cat_ids(toks, n);
        let stacked = join_steps(embs, n, r.into());
        let corrected = join_steps(outs, n, Vocab.into());
        [ids, self.conf(x, &stacked, n), corrected]
    }
}

struct DsparkWeights<R: Routed> {
    embed: Option<Embed>,
    plain_cos: Embed,
    plain_sin: Embed,
    fc: Linear,
    hidden_norm: Norm,
    layers: Vec<DsparkLayer<R>>,
    norm: Norm,
    head: Linear,
    markov: MarkovHead,
}

impl<R: Routed> DsparkWeights<R> {
    fn declare(m: &Model, c: &Config, host_embed: bool) -> Self {
        let mut r = Vec::new();
        let moe_c = c.moe_cfg();
        let rs = [ROPE_POS.into(), ROPE_HALF.into()];
        let embed = (!host_embed).then(|| part(m, &mut r, "embed", &[Vocab.into(), Hidden.into()]));
        let layers = (0..c.stack.layers as usize)
            .map(|l| {
                let mut p = vec![PathSeg::Field("layers".into()), PathSeg::Index(l as u32)];
                p.push(PathSeg::Field("attn".into()));
                let attn = DsparkAttn::declare(m, &mut p);
                p.pop();
                p.push(PathSeg::Field("ffn".into()));
                let ffn = R::declare(m, &mut p, &moe_c, l);
                p.pop();
                let hc = [HC * Hidden, HC_MAP.into(), HC_SCALE.into()];
                DsparkLayer {
                    hc_attn: part(m, &mut p, "hc_attn", &hc),
                    attn_norm: part(m, &mut p, "attn_norm", &[Hidden.into()]),
                    attn,
                    hc_ffn: part(m, &mut p, "hc_ffn", &hc),
                    ffn_norm: part(m, &mut p, "ffn_norm", &[Hidden.into()]),
                    ffn,
                }
            })
            .collect();
        Self {
            embed,
            plain_cos: part(m, &mut r, "plain_cos", &rs),
            plain_sin: part(m, &mut r, "plain_sin", &rs),
            fc: part(m, &mut r, "fc", &[Embedding.into(), Hidden.into()]),
            hidden_norm: part(m, &mut r, "hidden_norm", &[Hidden.into()]),
            layers,
            norm: part(m, &mut r, "norm", &[Hidden.into()]),
            head: part(m, &mut r, "head", &[Hidden.into(), Vocab.into()]),
            markov: MarkovHead::declare(m, c),
        }
    }
}

struct Ports {
    block_tokens: Tensor,
    block_pos: Tensor,
    block_slots: Tensor,
    attend_pos: Tensor,
    ctx_taps: Option<Tensor>,
    kv_pos: Tensor,
    kv_slots: Tensor,
    ple: Option<Tensor>,
}

fn entry_ports(m: &Model, block: u64, host_embed: bool, with_ctx: bool) -> Ports {
    let blk: DimExpr = Picks * block;
    let kv: DimExpr = match with_ctx {
        true => Rows + Picks * block,
        false => blk.clone(),
    };
    let spec: &[(bool, Role, Vec<DimExpr>, DType)] = &[
        (true, Role::Tokens, vec![blk.clone()], DType::U32),
        (true, Role::Positions, vec![blk.clone()], DType::U32),
        (true, Role::Slots, vec![blk.clone()], DType::U32),
        (true, Role::Positions, vec![blk.clone()], DType::U32),
        (
            with_ctx,
            Role::Taps,
            vec![Rows.into(), Embedding.into()],
            DType::F32,
        ),
        (true, Role::Positions, vec![kv.clone()], DType::U32),
        (true, Role::Slots, vec![kv], DType::U32),
        (host_embed, Role::Ple, vec![blk, Hidden.into()], DType::F32),
    ];
    let mut ports = Vec::with_capacity(spec.len());
    for (enabled, role, dims, dt) in spec {
        if *enabled {
            ports.push(port(*role, dims.clone(), *dt));
        }
    }
    let mut ins = m.entry_many(EntryKind::Step, &ports).into_iter();
    let mut take = || ins.next().expect("dspark entry port");
    Ports {
        block_tokens: take(),
        block_pos: take(),
        block_slots: take(),
        attend_pos: take(),
        ctx_taps: with_ctx.then(&mut take),
        kv_pos: take(),
        kv_slots: take(),
        ple: host_embed.then(&mut take),
    }
}

fn group_out_rows(o: &Tensor, w: &Linear, n_rows: DimExpr) -> Tensor {
    let og = o.reshape(vec![n_rows.clone(), O_GROUPS.into(), O_GROUP_IN.into()]);
    let wo = w
        .stored()
        .reshape(vec![O_GROUPS.into(), O_RANK.into(), O_GROUP_IN.into()]);
    og.permute(&[1, 0, 2])
        .matmul_rows(&wo)
        .permute(&[1, 0, 2])
        .reshape(vec![n_rows, O_GROUPS * O_RANK])
}

#[allow(clippy::too_many_arguments)]
fn dspark_attn(
    m: &Model,
    c: &Config,
    w: &DsparkAttn,
    [cos_q, sin_q, cos_kv, sin_kv]: [&Tensor; 4],
    main_x: Option<&Tensor>,
    h: &Tensor,
    p: &Ports,
    kept: &Kept,
) -> Tensor {
    let blk: DimExpr = Picks * c.block_size;
    let lead = [blk.clone()];
    let (kv_rows, kv_in) = match main_x {
        Some(ctx) => (Rows + Picks * c.block_size, join_rows(ctx, h)),
        None => (blk.clone(), h.clone()),
    };
    let q_raw = h
        .matmul(&w.wq_a)
        .rms_norm(&w.q_norm, c.eps)
        .matmul(&w.wq_b)
        .reshape(vec![blk.clone(), Heads.into(), HeadDim.into()]);
    let q = rope_heads(&q_raw, Heads, NOPE, [cos_q, sin_q], &lead, false);
    let kv_raw = kv_in.matmul(&w.wkv).rms_norm(&w.kv_norm, c.eps);
    let kv_l = [kv_rows.clone()];
    let kv_cs = [cos_kv, sin_kv];
    let win_kv = crate::ernie55::rope_tail_at(&kv_raw, 1, NOPE, kv_cs, [&kv_l, &kv_l], false)
        .reshape(vec![kv_rows, 1u64.into(), HeadDim.into()]);
    let swa = win_kv.append(kept, [&p.kv_slots, &p.kv_pos]);
    let scale = 1.0 / (c.stack.head_dim as f32).sqrt();
    let mask = Mask::Back(c.sliding_window + c.block_size - 1);
    let out = m.attend_rows_sinks(
        mask,
        scale,
        [&q, &swa, &swa],
        [&p.block_slots, &p.attend_pos],
        None,
        w.attn_sink.stored(),
    );
    let o = rope_heads(&out, Heads, NOPE, [cos_q, sin_q], &lead, true);
    group_out_rows(&o, &w.wo_a, blk).matmul(&w.wo_b)
}

/// Cached DS4.1 DSpark MTP step graph with device embeddings.
pub fn stepper<R: Routed>(c: &Config) -> Graph {
    stepper_with::<R>(c, false)
}

/// Cached DS4.1 DSpark MTP step graph with host `Role::Ple` embeddings.
pub fn stepper_host_embed<R: Routed>(c: &Config) -> Graph {
    stepper_with::<R>(c, true)
}

fn stepper_with<R: Routed>(c: &Config, host_embed: bool) -> Graph {
    assert!(c.stack.layers >= 1 && c.block_size >= 1 && !c.target_layers.is_empty());
    assert!(c.markov_rank >= 1);
    let m = Model::new(c.dims());
    let w = DsparkWeights::<R>::declare(&m, c, host_embed);
    let p0 = entry_ports(&m, c.block_size, host_embed, true);
    let swa_ty = TensorType::new(rows([1u64.into(), HeadDim.into()]), DType::F32);
    let kept: Vec<Kept> = w.layers.iter().map(|_| m.kept(swa_ty.clone())).collect();
    let moe_c = c.moe_cfg();

    let run_pass = |p: &Ports, main_x: Option<&Tensor>| -> Graph {
        let blk: DimExpr = Picks * c.block_size;
        let lead = [blk.clone()];
        let emb = match &p.ple {
            Some(ple) => ple.clone(),
            None => m.embed(&p.block_tokens, w.embed.as_ref().expect("embed")),
        };
        let (cq, sq) = (
            m.embed(&p.block_pos, &w.plain_cos),
            m.embed(&p.block_pos, &w.plain_sin),
        );
        let (ckv, skv) = match main_x {
            Some(_) => (
                m.embed(&p.kv_pos, &w.plain_cos),
                m.embed(&p.kv_pos, &w.plain_sin),
            ),
            None => (cq.clone(), sq.clone()),
        };
        let mut state = emb
            .reshape(vec![blk.clone(), 1u64.into(), Hidden.into()])
            .expand(1, HC);
        let mut pre_prev: Option<Tensor> = None;
        let (hc_cfg, eps_cfg) = ((c.hc_mult, c.hc_sinkhorn_iters), (c.eps, c.hc_eps));
        for (i, layer) in w.layers.iter().enumerate() {
            let [apre, apost, acomb] = hc_mixes_at(&layer.hc_attn, &state, &lead, hc_cfg, eps_cfg);
            let x_a =
                hc_collapse_at(&state, pre_prev.as_ref(), &lead).rms_norm(&layer.attn_norm, c.eps);
            let cs = [&cq, &sq, &ckv, &skv];
            let [y_a] = m.composite(Composite::Attention, || {
                [dspark_attn(
                    &m,
                    c,
                    &layer.attn,
                    cs,
                    main_x,
                    &x_a,
                    p,
                    &kept[i],
                )]
            });
            let mid = hc_apply_at(&state, &y_a, &apost, &acomb, &lead);
            let [fpre, fpost, fcomb] = hc_mixes_at(&layer.hc_ffn, &mid, &lead, hc_cfg, eps_cfg);
            let x_f = hc_collapse_at(&mid, Some(&apre), &lead).rms_norm(&layer.ffn_norm, c.eps);
            let [y_f] = m.composite(Composite::Moe, || {
                [layer.ffn.apply(&m, &moe_c, &x_f, None, None)]
            });
            state = hc_apply_at(&mid, &y_f, &fpost, &fcomb, &lead);
            pre_prev = Some(fpre);
        }
        // Un-normed `x_pre` feeds confidence head, normed feeds logits.
        let x_pre = hc_collapse_at(&state, pre_prev.as_ref(), &lead);
        let base_logits = x_pre.clone().rms_norm(&w.norm, c.eps).matmul(&w.head);
        let [ids, conf, corrected] = w.markov.walk(c, &x_pre, &base_logits, &p.block_tokens);
        m.finish([
            (Role::Tokens, &ids),
            (Role::Taps, &conf),
            (Role::Logits, &corrected),
        ])
    };

    let t0 = p0.ctx_taps.as_ref().expect("entry 0 taps");
    let main_x0 = t0.matmul(&w.fc).rms_norm(&w.hidden_norm, c.eps);
    let _ = run_pass(&p0, Some(&main_x0));

    let p1 = entry_ports(&m, c.block_size, host_embed, false);
    let _ = run_pass(&p1, None);

    let ctx_ports = [
        port(Role::Taps, vec![Rows.into(), Embedding.into()], DType::F32),
        port(Role::Positions, vec![Rows.into()], DType::U32),
        port(Role::Slots, vec![Rows.into()], DType::U32),
    ];
    let [ctx_taps, ctx_pos, ctx_slots] = m.entry(EntryKind::Step, ctx_ports);
    let main_x2 = ctx_taps.matmul(&w.fc).rms_norm(&w.hidden_norm, c.eps);
    let cs2 = [
        &m.embed(&ctx_pos, &w.plain_cos),
        &m.embed(&ctx_pos, &w.plain_sin),
    ];
    let (rl, by) = ([Rows.into()], [&ctx_slots, &ctx_pos]);
    for (i, l) in w.layers.iter().enumerate() {
        let kv_raw = main_x2.matmul(&l.attn.wkv).rms_norm(&l.attn.kv_norm, c.eps);
        let win_kv = crate::ernie55::rope_tail_at(&kv_raw, 1, NOPE, cs2, [&rl, &rl], false)
            .reshape(vec![Rows.into(), 1u64.into(), HeadDim.into()]);
        let _ = win_kv.append(&kept[i], by);
    }
    m.finish([])
}
