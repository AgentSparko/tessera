//! DeepSeek-style decoders: low-rank attention, MoE, indexed keys.

use tessera_models_core::rope_scale::{
    ROPE_HALF, ROPE_POS, ROPE_TABLES, Scaled, look_up, rope_by_table, table_dims,
};
use tessera_models_core::shared::Indexer;
use tessera_models_core::shared::{
    Attend, CalibTaps, CodedExperts, Dense, ExpertSet, NOPE, PlainExperts, ROPE, Stack, Steps,
    Swiglu, TapSink, cat, port, push_visual, routed_calib, rows, step_ports_vis,
};
use tessera_trace::DimName::*;
use tessera_trace::{
    Act, CalibTap, Composite, DType, Dim, DimExpr, DimName, Embed, EntryKind, Graph, Kept, Linear,
    Mask, Model, Norm, Pairs, Role, Size, Tensor, TensorType, Vector, Weights,
};
use tessera_trace::{mask_port, pick, tokens};

/// Width of the low-rank query.
const Q_LATENT: DimName = DimName::named("QLatent");
/// Width of the low-rank keys and values.
const LATENT: DimName = DimName::named("Latent");
/// A dense layer's MLP width. Experts use `Ffn`.
pub(crate) const DENSE_FFN: DimName = DimName::named("DenseFfn");
const INDEX_HEADS: DimName = DimName::named("IndexHeads");
const INDEX_DIM: DimName = DimName::named("IndexDim");
/// Unrotated tail of an indexer key or query.
const INDEX_NOPE: DimName = DimName::named("IndexNope");
/// Keys an indexer keeps for each query.
const INDEX_KEEP: DimName = DimName::named("IndexKeep");
pub(crate) const DENSE_LAYERS: DimName = DimName::named("DenseLayers");
pub(crate) const MOE_LAYERS: DimName = DimName::named("MoeLayers");
/// Layers that run their own indexer.
pub(crate) const INDEX_LAYERS: DimName = DimName::named("IndexLayers");

#[derive(Clone)]
pub struct Config {
    /// Its `ffn` is an expert's width. Values use `head_dim`.
    pub stack: Stack,
    /// Leading layers with a dense MLP.
    pub dense_layers: u64,
    /// A head's unrotated key width, and its rotated width.
    pub nope: u64,
    pub rope: u64,
    pub rope_theta: f32,
    /// Host-computed rotation in place of `rope_theta`.
    pub rope_scale: Option<RopeScale>,
    pub q_latent: u64,
    pub latent: u64,
    pub dense_ffn: u64,
    pub experts: u64,
    pub top_k: u64,
    pub route_scale: f32,
    /// Some layers score keys first. None read them all.
    pub index: Option<Index>,
    pub eps: f32,
    /// Exposes visual embedding splice ports before layer 0.
    pub multimodal: bool,
    /// Emits tree-mask verification and snapshot KV compaction entries.
    pub tree_verify: bool,
}

/// A scaled rotation and its attention score factor.
#[derive(Clone, Debug, PartialEq)]
pub struct RopeScale {
    pub scaled: Scaled,
    pub score: f32,
}

/// The indexer's shape, and which layers run one.
#[derive(Clone, Copy)]
pub struct Index {
    pub heads: u64,
    pub dim: u64,
    pub keep: u64,
    /// Past the dense layers, every n-th layer indexes.
    pub every: u64,
    /// Interleaved RoPE pairs when true, split halves otherwise.
    pub rope_interleave: bool,
}

impl Config {
    /// GLM-5.3 at its released sizes.
    pub fn glm53(max_seqs: u64, max_context: u64) -> Self {
        let sizes = [154_880, 6144, 78, 64, 256, 2048];
        let index = Index {
            heads: 32,
            dim: 128,
            keep: 2048,
            every: 4,
            rope_interleave: true,
        };
        Self {
            stack: Stack::sized(sizes, max_seqs, max_context),
            dense_layers: 3,
            nope: 192,
            rope: 64,
            rope_theta: 8e6,
            rope_scale: None,
            q_latent: 2048,
            latent: 512,
            dense_ffn: 12_288,
            experts: 256,
            top_k: 8,
            route_scale: 2.5,
            index: Some(index),
            eps: 1e-5,
            multimodal: false,
            tree_verify: false,
        }
    }

    /// DeepSeek-V3 at its released sizes. Experts are picked without groups.
    pub fn deepseek_v3(max_seqs: u64, max_context: u64) -> Self {
        let sizes = [129_280, 7168, 61, 128, 128, 2048];
        Self {
            stack: Stack::sized(sizes, max_seqs, max_context),
            dense_layers: 3,
            nope: 128,
            rope: 64,
            rope_theta: 1e4,
            rope_scale: None,
            q_latent: 1536,
            latent: 512,
            dense_ffn: 18_432,
            experts: 256,
            top_k: 8,
            route_scale: 2.5,
            index: None,
            eps: 1e-6,
            multimodal: false,
            tree_verify: false,
        }
    }

    /// Three layers of low-rank attention. Weight rows hold whole blocks.
    pub fn deepseek_small() -> Self {
        Self {
            stack: Stack::sized([64, 64, 3, 2, 32, 32], 4, 16),
            dense_layers: 1,
            nope: 16,
            rope: 16,
            rope_theta: 1e4,
            rope_scale: None,
            q_latent: 32,
            latent: 32,
            dense_ffn: 64,
            experts: 32,
            top_k: 2,
            route_scale: 2.5,
            index: None,
            eps: 1e-6,
            multimodal: false,
            tree_verify: false,
        }
    }

    /// One dense layer, two routed. The middle reuses picked keys.
    pub fn glm53_small() -> Self {
        let index = Index {
            heads: 2,
            dim: 32,
            keep: 4,
            every: 2,
            rope_interleave: true,
        };
        // Rotations turn 128 channels at a time.
        Self {
            stack: Stack::sized([64, 128, 3, 2, 32, 128], 4, 16),
            index: Some(index),
            ..Self::deepseek_small()
        }
    }

    /// Whether layer `l` picks keys. Others reuse the last pick.
    pub fn indexes(&self, l: u64) -> bool {
        let Some(index) = &self.index else {
            return false;
        };
        let dense = self.dense_layers;
        l < dense || (l + 1 - dense).is_multiple_of(index.every)
    }

    pub fn dims(&self) -> Vec<Dim> {
        self.dims_with(&[])
    }

    /// As `dims`, with a caller's own named sizes.
    pub(crate) fn dims_with(&self, extra: &[(DimName, u64)]) -> Vec<Dim> {
        let layers = self.stack.layers;
        let indexing = (0..layers).filter(|&l| self.indexes(l)).count();
        let mut own = vec![
            (NOPE, self.nope),
            (ROPE, self.rope),
            (Q_LATENT, self.q_latent),
            (LATENT, self.latent),
            (DENSE_FFN, self.dense_ffn),
            (Experts, self.experts),
            (TopK, self.top_k),
            (DENSE_LAYERS, self.dense_layers),
            (MOE_LAYERS, layers - self.dense_layers),
            (INDEX_LAYERS, indexing as u64),
        ];
        let scaled = self.rope_scale.is_some();
        own.extend(table_dims(scaled, self.rope, self.stack.max_context));
        if let Some(i) = &self.index {
            own.extend([
                (INDEX_HEADS, i.heads),
                (INDEX_DIM, i.dim),
                (INDEX_KEEP, i.keep),
            ]);
            if self.rope > 0 && i.dim > self.rope {
                own.push((INDEX_NOPE, i.dim - self.rope));
            }
        }
        own.extend_from_slice(extra);
        self.stack.dims(&own)
    }
}

#[derive(Weights)]
pub struct Attention {
    #[shape(Hidden)]
    pub norm: Norm,
    #[shape(Hidden, Q_LATENT)]
    pub q_a: Linear,
    #[shape(Q_LATENT)]
    pub q_norm: Norm,
    #[shape(Q_LATENT, Heads * (NOPE + ROPE))]
    pub q_b: Linear,
    #[shape(Hidden, LATENT + ROPE)]
    pub kv_a: Linear,
    #[shape(LATENT)]
    pub kv_norm: Norm,
    /// Per head: an unrotated key part, then a value.
    #[shape(LATENT, Heads * (NOPE + HeadDim))]
    pub kv_b: Linear,
    #[shape(Heads * HeadDim, Hidden)]
    pub o: Linear,
}

/// Routed experts stored as `E`, and a shared one.
#[derive(Weights)]
pub struct MoeOf<E: ExpertSet> {
    #[shape(Hidden, Experts)]
    pub router: Linear,
    /// Added to scores for the pick only.
    #[shape(Experts)]
    pub router_bias: Vector,
    #[flatten]
    pub experts: E,
    pub shared: Swiglu,
}

pub type Moe = MoeOf<PlainExperts>;
pub type RotatedMoe = MoeOf<CodedExperts>;

/// Layer `l` uses `dense[l]`, or `moe[l - DENSE_LAYERS]`.
#[derive(Weights)]
pub struct MlaBody<R: Routed> {
    #[shape(Layers)]
    pub attn: Vec<Attention>,
    /// One per indexing layer, in layer order.
    #[shape(INDEX_LAYERS)]
    pub indexers: Vec<Indexer>,
    #[shape(Layers, Hidden)]
    pub mlp_norm: Vec<Norm>,
    #[shape(DENSE_LAYERS, Hidden, DENSE_FFN)]
    pub dense: Vec<Swiglu>,
    #[shape(MOE_LAYERS)]
    pub moe: Vec<R>,
    #[shape(Hidden)]
    pub norm: Norm,
    #[shape(Hidden, Vocab)]
    pub head: Linear,
    /// Cos, then sin, by position.
    #[shape(ROPE_TABLES, ROPE_POS, ROPE_HALF)]
    pub rope_tables: Vec<Embed>,
}

/// Full MLA weights including device token embeddings.
#[derive(Weights)]
pub struct Mla<R: Routed> {
    #[shape(Vocab, Hidden)]
    pub embed: Embed,
    #[flatten]
    pub body: MlaBody<R>,
}

/// One layer's kept KV cache and optional index keys.
pub(crate) struct Cache {
    pub(crate) kv: Kept,
    index: Option<Kept>,
}

/// The keys a layer reads.
enum Keys<'a> {
    All,
    /// Keys an earlier layer picked.
    Given(Tensor),
    /// Keys this indexer picks.
    Pick(&'a Indexer),
}

/// State one pass over the layers shares.
struct Pass<'a> {
    m: &'a Model,
    c: &'a Config,
    positions: &'a Tensor,
    /// RoPE logical positions. Equals `positions` outside tree verify.
    rope_positions: &'a Tensor,
    /// Optional `[Rows, 3]` tree ancestor mask for tree verification.
    tree_meta: Option<&'a Tensor>,
    /// Host-backed token embeddings when `Role::Ple` replaces `embed`.
    ple: Option<&'a Tensor>,
    /// Optional visual embeddings and keep mask (`1` text, `0` visual).
    visual: Option<(&'a Tensor, &'a Tensor)>,
    /// When stepping: each row's slot, and every layer's kept rows.
    step: Option<(&'a Tensor, &'a [Cache])>,
    /// Calibration taps recorded during tracing.
    calib: CalibTaps,
}

pub fn forward<R: Routed>(
    m: &Model,
    c: &Config,
    w: &Mla<R>,
    tokens: &Tensor,
    positions: &Tensor,
) -> Tensor {
    let pass = Pass {
        m,
        c,
        positions,
        rope_positions: positions,
        tree_meta: None,
        ple: None,
        visual: None,
        step: None,
        calib: CalibTaps::default(),
    };
    pass.logits(&w.body, Some(&w.embed), tokens)
}

impl Pass<'_> {
    fn note(&self, tap: CalibTap, t: &Tensor) {
        self.calib.note(tap, t);
    }

    fn logits<R: Routed>(&self, w: &MlaBody<R>, embed: Option<&Embed>, tokens: &Tensor) -> Tensor {
        self.logits_taps(w, embed, tokens, &[]).0
    }

    /// Logits, and joined tapped layers when requested.
    fn logits_taps<R: Routed>(
        &self,
        w: &MlaBody<R>,
        embed: Option<&Embed>,
        tokens: &Tensor,
        layers: &[u64],
    ) -> (Tensor, Option<Tensor>) {
        if layers.is_empty() {
            let [logits] = self.m.composite(Composite::Model, || {
                let x = self.trunk(w, embed, tokens, &[], |_, _| {});
                [x.rms_norm(&w.norm, self.c.eps).matmul(&w.head)]
            });
            return (logits, None);
        }
        let [logits, tapped] = self.m.composite(Composite::Model, || {
            let mut sink = TapSink::new(layers);
            let x = self.trunk(w, embed, tokens, layers, |at, row| sink.record(at, row));
            let h = x.rms_norm(&w.norm, self.c.eps);
            sink.record(self.c.stack.layers + 1, &h);
            let logits = h.matmul(&w.head);
            [logits, sink.join().expect("tap layers")]
        });
        (logits, Some(tapped))
    }

    /// The residual rows. `tap` sees each layer's, counting from 1.
    fn trunk<R: Routed>(
        &self,
        w: &MlaBody<R>,
        embed: Option<&Embed>,
        tokens: &Tensor,
        layers: &[u64],
        mut tap: impl FnMut(u64, &Tensor),
    ) -> Tensor {
        let (m, c) = (self.m, self.c);
        let base_emb = match self.ple {
            Some(p) => p.clone(),
            None => m.embed(tokens, embed.expect("embed")),
        };
        let axis = self.lead([]).len() as u32;
        let mut x = match self.visual {
            Some((embeds, mask)) => base_emb.mul(&mask.expand(axis, Hidden)).add(embeds),
            None => base_emb,
        };
        let mut indexers = w.indexers.iter();
        let mut keys: Option<Tensor> = None;
        for l in 0..w.attn.len() {
            let reused = keys.clone().filter(|_| !c.indexes(l as u64));
            let read = match (reused, &c.index) {
                (Some(k), _) => Keys::Given(k),
                (None, None) => Keys::All,
                (None, Some(_)) => {
                    Keys::Pick(indexers.next().expect("an indexer per indexing layer"))
                }
            };
            let picks = matches!(read, Keys::Pick(_));
            let layer = || self.layer(w, l, &x, read);
            let (out, picked) = self.region(Composite::Layer, picks, layer);
            x = out;
            keys = picked.or(keys);
            if !layers.is_empty() {
                let plain_id = l as u64 + 1;
                let gauge_id = 1000 + plain_id;
                if layers.contains(&plain_id) {
                    tap(plain_id, &x);
                }
                if layers.contains(&gauge_id) {
                    let row = match l.checked_sub(w.dense.len()) {
                        Some(i) => w.moe[i].tap_gauge(&x),
                        None => x.clone(),
                    };
                    tap(gauge_id, &row);
                }
            }
        }
        x
    }

    /// One decoder layer, and the keys its attention picked.
    fn layer<R: Routed>(
        &self,
        w: &MlaBody<R>,
        l: usize,
        x: &Tensor,
        read: Keys,
    ) -> (Tensor, Option<Tensor>) {
        let (m, c, a) = (self.m, self.c, &w.attn[l]);
        let h = x.rms_norm(&a.norm, c.eps);
        self.note(CalibTap::AttnIn, &h);
        let picks = matches!(read, Keys::Pick(_));
        let attend = || self.mla(l, a, &h, read, (None, &w.rope_tables));
        let (attn, keys) = self.region(Composite::Attention, picks, attend);
        let x = x.add(&attn);
        let h = x.rms_norm(&w.mlp_norm[l], c.eps);
        self.note(CalibTap::MlpIn, &h);
        let [mlp] = match l.checked_sub(w.dense.len()) {
            None => m.composite(Composite::Mlp, || {
                let [out, inner] = w.dense[l].eval_tapped(&h);
                self.note(CalibTap::DenseDownIn, &inner);
                [out]
            }),
            Some(i) => m.composite(Composite::Moe, || {
                [w.moe[i].apply_calib(m, c, &h, &self.calib)]
            }),
        };
        (x.add(&mlp), keys)
    }

    /// `body` as a `kind` region. Picked keys are output two.
    fn region(
        &self,
        kind: Composite,
        picks: bool,
        body: impl FnOnce() -> (Tensor, Option<Tensor>),
    ) -> (Tensor, Option<Tensor>) {
        if !picks {
            let [out] = self.m.composite(kind, || [body().0]);
            return (out, None);
        }
        let [out, keys] = self.m.composite(kind, || {
            let (out, keys) = body();
            [out, keys.expect("picked keys")]
        });
        (out, Some(keys))
    }

    /// The axes before a row's features: `[Seqs, Context]`, or `[Rows]`.
    fn lead(&self, rest: impl IntoIterator<Item = DimExpr>) -> Vec<DimExpr> {
        let lead = match self.step {
            Some(_) => vec![Rows.into()],
            None => rows([]),
        };
        lead.into_iter().chain(rest).collect()
    }

    /// The output, and the keys it picked, if any.
    fn mla(
        &self,
        l: usize,
        w: &Attention,
        h: &Tensor,
        read: Keys,
        (gate, tables): (Option<&Linear>, &[Embed]),
    ) -> (Tensor, Option<Tensor>) {
        let (m, c) = (self.m, self.c);
        let feature = self.lead([]).len() as u32;
        let shape = [Heads.into(), Heads.into(), HeadDim.into()];
        let heads = Attend::new(&w.o, self.lead([]), shape);
        let lead = self.lead([]);
        let looked = look_up(m, self.rope_positions, tables);
        assert_eq!(looked.is_some(), c.rope_scale.is_some(), "rotary tables");
        let turn = |t: Tensor| match &looked {
            None => t.rope(self.rope_positions, c.rope_theta, Pairs::Adjacent),
            Some([cos, sin]) => {
                rope_by_table(&t, [cos, sin], &lead, (ROPE_HALF.into(), Pairs::Adjacent))
            }
        };
        let qa = h.matmul(&w.q_a);
        let kv = h.matmul(&w.kv_a);
        let idx_k = match read {
            Keys::Pick(ix) => Some(h.matmul(&ix.wk)),
            _ => None,
        };
        let qr = qa.rms_norm(&w.q_norm, c.eps);
        self.note(CalibTap::QResid, &qr);
        let keys = match read {
            Keys::All => None,
            Keys::Given(k) => Some(k),
            Keys::Pick(ix) => Some(self.pick_keys(l, ix, &qr, h, idx_k.expect("picked indexer"))),
        };
        let q = heads.split(qr.matmul(&w.q_b), Heads, NOPE + ROPE);
        let head = feature + 1;
        let (nope, rope) = (q.slice(head, 0u64, NOPE), turn(q.slice(head, NOPE, ROPE)));
        let latent = kv.slice(feature, 0u64, LATENT).rms_norm(&w.kv_norm, c.eps);
        self.note(CalibTap::KvLatent, &latent);
        // Every head shares one rotary key part.
        let shared = turn(kv.slice(feature, LATENT, ROPE));
        let score = c.rope_scale.as_ref().map_or(1.0, |r| r.score);
        let scale = score / ((c.nope + c.rope) as f32).sqrt();
        let out = match &self.step {
            None => {
                let q = nope.concat(&rope);
                let [k, v] = keys_values(w, &latent, &shared);
                // Gated only: host lowering lacks narrow-value attention output.
                let pad = match gate {
                    Some(_) => (c.nope + c.rope).saturating_sub(c.stack.head_dim),
                    None => 0,
                };
                if pad == 0 {
                    m.attend(Mask::Causal, scale, [&q, &k, &v], keys.as_ref())
                } else {
                    let v = v.concat(&k.slice(head, 0u64, pad).scale(0.0));
                    let out = m.attend(Mask::Causal, scale, [&q, &k, &v], keys.as_ref());
                    out.slice(head, 0u64, HeadDim)
                }
            }
            Some((slots, caches)) => {
                let by = [*slots, self.positions];
                let kv_row = latent
                    .concat(&shared)
                    .reshape(self.lead([DimExpr::Const(1), LATENT + ROPE]));
                let k = kv_row.append(&caches[l].kv, by);
                absorbed(
                    m,
                    w,
                    [&nope, &rope],
                    &k,
                    (scale, by),
                    keys.as_ref(),
                    self.tree_meta,
                )
            }
        };
        let out = match gate {
            Some(g) => {
                let lead = self.lead([]);
                let by_head = h.matmul(g).act(Act::Sigmoid);
                let by_head = by_head.reshape(cat(&lead, [Heads.into(), 1u64.into()]));
                out.mul(&by_head.expand(lead.len() as u32 + 1, HeadDim))
            }
            None => out,
        };
        let o_in = heads.merge_in(out);
        self.note(CalibTap::OIn, &o_in);
        (w.o.apply(&o_in), keys)
    }

    /// Each query's best `INDEX_KEEP` visible keys.
    fn pick_keys(&self, l: usize, w: &Indexer, qr: &Tensor, h: &Tensor, k_proj: Tensor) -> Tensor {
        let (c, ix) = (self.c, self.c.index.as_ref().expect("an indexer config"));
        let pairs = if ix.rope_interleave {
            Pairs::Adjacent
        } else {
            Pairs::Halves
        };
        let step = self
            .step
            .as_ref()
            .map(|(slots, caches)| (*slots, caches[l].index.as_ref().expect("an index cache")));
        crate::kimi_k31::pick_index_keys_tree(
            w,
            [qr, h, self.positions, self.rope_positions],
            k_proj,
            &self.lead([]),
            step,
            self.tree_meta,
            (c.rope, ix.dim, c.rope_theta, pairs, c.eps, INDEX_NOPE),
        )
    }
}

/// Per-head keys and values from latents and rotary keys.
fn keys_values(w: &Attention, latent: &Tensor, shared: &Tensor) -> [Tensor; 2] {
    let per_head = latent
        .matmul(&w.kv_b)
        .reshape(rows([Heads.into(), NOPE + HeadDim]));
    let one = rows([DimExpr::Const(1), ROPE.into()]);
    let shared = shared.reshape(one).expand(2, Heads);
    let k = per_head.slice(3, 0u64, NOPE).concat(&shared);
    [k, per_head.slice(3, NOPE, HeadDim)]
}

/// Attention over latent keys, with `kv_b` folded into each side.
fn absorbed(
    m: &Model,
    w: &Attention,
    [nope, rope]: [&Tensor; 2],
    keys: &Tensor,
    (scale, by): (f32, [&Tensor; 2]),
    picked: Option<&Tensor>,
    tree_meta: Option<&Tensor>,
) -> Tensor {
    // Per head: key rows, then value rows, one view each.
    let set = || {
        w.kv_b
            .stored()
            .reshape(vec![Heads.into(), NOPE + HeadDim, LATENT.into()])
    };
    let swap = [1, 0, 2];
    let to_latent = set().slice(1, 0u64, NOPE).permute(&[0, 2, 1]);
    let q = nope.permute(&swap).matmul_rows(&to_latent).permute(&swap);
    let q = q.concat(rope);
    // One key head serves every query head.
    let out = match tree_meta {
        Some(meta) => m.attend_tree_rows(
            Mask::Causal,
            scale,
            [&q, keys, keys],
            by,
            [picked, None],
            meta,
        ),
        None => m.attend_rows(Mask::Causal, scale, [&q, keys, keys], by, picked),
    };
    let out = out.slice(2, 0u64, LATENT).permute(&swap);
    out.matmul_rows(&set().slice(1, NOPE, HeadDim))
        .permute(&swap)
}

/// Routed experts and a shared one, however they are stored.
pub trait Routed: Weights {
    /// The block's output, recording calibration taps in `taps`.
    fn apply_calib(&self, m: &Model, c: &Config, h: &Tensor, taps: &CalibTaps) -> Tensor;

    fn apply(&self, m: &Model, c: &Config, h: &Tensor) -> Tensor {
        self.apply_calib(m, c, h, &CalibTaps::default())
    }

    /// Rotates a tap into this layer's input gauge, when present.
    fn tap_gauge(&self, h: &Tensor) -> Tensor {
        h.clone()
    }
}

/// Each row's top experts, and their weights.
fn route(c: &Config, router: &Linear, bias: &Vector, h: &Tensor) -> [Tensor; 2] {
    let scores = h.matmul(router).act(Act::Sigmoid);
    let ids = scores.add_vector(bias).top_k(TopK);
    let gates = scores.take(&ids).unit_sum().scale(c.route_scale);
    [ids, gates]
}

impl<E: ExpertSet> Routed for MoeOf<E> {
    /// Each row's top experts, weighted, plus the shared expert.
    fn apply_calib(&self, m: &Model, c: &Config, h: &Tensor, taps: &CalibTaps) -> Tensor {
        let picks = route(c, &self.router, &self.router_bias, h);
        let shared = || self.shared.eval_tapped(h);
        routed_calib(m, &self.experts, h, picks, shared, taps)
    }

    fn tap_gauge(&self, h: &Tensor) -> Tensor {
        self.experts.tap_gauge(h)
    }
}

tessera_models_core::traced!(
    "deepseek",
    Config::deepseek_small,
    Config::deepseek_v3,
    [Moe]
);
tessera_models_core::traced!("glm53", Config::glm53_small, Config::glm53, [RotatedMoe]);

/// One forward entry: tokens and positions in, logits out.
pub fn program<R: Routed>(c: &Config) -> Graph {
    let m = Model::new(c.dims());
    let w: Mla<R> = tessera_trace::declare(&m);
    if !c.multimodal {
        let [tokens, positions] = tokens(&m);
        let logits = forward(&m, c, &w, &tokens, &positions);
        return m.finish([(Role::Logits, &logits)]);
    }
    let mut ports = vec![
        port(Role::Tokens, [Seqs, Context], DType::U32),
        port(Role::Positions, [Seqs, Context], DType::U32),
    ];
    push_visual(&mut ports, &rows([]), false);
    let ins = m.entry_many(EntryKind::Forward, &ports);
    let pass = Pass {
        m: &m,
        c,
        positions: &ins[1],
        rope_positions: &ins[1],
        tree_meta: None,
        ple: None,
        visual: Some((&ins[2], &ins[3])),
        step: None,
        calib: CalibTaps::default(),
    };
    let logits = pass.logits(&w.body, Some(&w.embed), &ins[0]);
    m.finish([(Role::Logits, &logits)])
}

/// Forward graph with per-layer calibration Gram taps as outputs.
pub fn calib_program<R: Routed>(c: &Config) -> Graph {
    let m = Model::new(c.dims());
    let w: Mla<R> = tessera_trace::declare(&m);
    let [tokens, positions] = tokens(&m);
    let pass = Pass {
        m: &m,
        c,
        positions: &positions,
        rope_positions: &positions,
        tree_meta: None,
        ple: None,
        visual: None,
        step: None,
        calib: CalibTaps::on(),
    };
    let logits = pass.logits(&w.body, Some(&w.embed), &tokens);
    pass.calib.finish(&m, &logits)
}

/// One step entry: rows in, each row's likeliest token out.
pub fn stepper<R: Routed>(c: &Config) -> Graph {
    stepper_of::<R>(c, false)
}

/// Step entry reading token embeddings from host `Role::Ple`.
pub fn stepper_host_embed<R: Routed>(c: &Config) -> Graph {
    stepper_of::<R>(c, true)
}

fn stepper_of<R: Routed>(c: &Config, host_embed: bool) -> Graph {
    let mut dims = c.dims();
    let size = Size::Bounded(c.stack.max_context);
    dims.push(Dim { name: Rows, size });
    let m = Model::new(dims);
    let (embed, body) = if host_embed {
        (None, tessera_trace::declare::<MlaBody<R>>(&m))
    } else {
        let w: Mla<R> = tessera_trace::declare(&m);
        (Some(w.embed), w.body)
    };
    let masked = c.stack.steps == Steps::Masked;
    let ple = host_embed.then(|| port(Role::Ple, [Rows, Hidden], DType::F32));
    let ([tokens, positions, slots], ple, vis, allowed) =
        step_ports_vis(&m, masked, ple, c.multimodal, false);
    let visual = vis.as_ref().map(|(_, e, mk)| (e, mk));
    let kv_ty = TensorType::new(rows([DimExpr::Const(1), LATENT + ROPE]), DType::F32);
    let idx_ty = TensorType::new(rows([INDEX_DIM.into()]), DType::F32);
    let cache = |l| Cache {
        kv: m.kept(kv_ty.clone()),
        index: c.indexes(l).then(|| m.kept(idx_ty.clone())),
    };
    let caches: Vec<Cache> = (0..c.stack.layers).map(cache).collect();
    let pass = Pass {
        m: &m,
        c,
        positions: &positions,
        rope_positions: &positions,
        tree_meta: None,
        ple: ple.as_ref(),
        visual,
        step: Some((&slots, &caches)),
        calib: CalibTaps::default(),
    };
    let (logits, taps) = pass.logits_taps(&body, embed.as_ref(), &tokens, &c.stack.taps);
    let mut g = pick(&m, &logits, allowed.as_ref(), taps.as_ref());
    if !c.stack.taps.is_empty() {
        // Shared unembed entry for headless MTP drafting.
        let [h_in] = m.entry(
            EntryKind::Forward,
            [port(Role::Taps, [Rows, Hidden], DType::F32)],
        );
        let head_logits = h_in.matmul(&body.head);
        let head_ids = head_logits.top_k(1u64).reshape([Rows]);
        g = m.finish([(Role::Tokens, &head_ids), (Role::Logits, &head_logits)]);
    }
    if !c.tree_verify {
        return g;
    }
    // Tree-mask speculative verification entry sharing weights and KV caches.
    let mut tports = vec![
        port(Role::Tokens, [Rows], DType::U32),
        port(Role::Positions, [Rows], DType::U32),
        port(Role::Slots, [Rows], DType::U32),
        port(Role::RopePositions, [Rows], DType::U32),
        port(Role::TreeMeta, vec![Rows.into(), 3u64.into()], DType::U32),
    ];
    if host_embed {
        tports.push(port(Role::Ple, [Rows, Hidden], DType::F32));
    }
    if c.multimodal {
        push_visual(&mut tports, &[Rows.into()], false);
    }
    if masked {
        tports.push(mask_port());
    }
    let mut tins = m.entry_many(EntryKind::Step, &tports).into_iter();
    let mut next = || tins.next().unwrap();
    let [ttok, tkv, tslot, trope, tmeta] = [next(), next(), next(), next(), next()];
    let tple = host_embed.then(&mut next);
    let tvis_owned = c.multimodal.then(|| (next(), next()));
    let tvis = tvis_owned.as_ref().map(|(e, mk)| (e, mk));
    let tallowed = tins.next();
    let tpass = Pass {
        m: &m,
        c,
        positions: &tkv,
        rope_positions: &trope,
        tree_meta: Some(&tmeta),
        ple: tple.as_ref(),
        visual: tvis,
        step: Some((&tslot, &caches)),
        calib: CalibTaps::default(),
    };
    let (tlogits, ttaps) = tpass.logits_taps(&body, embed.as_ref(), &ttok, &c.stack.taps);
    let _ = pick(&m, &tlogits, tallowed.as_ref(), ttaps.as_ref());
    // Snapshot KV compaction entry across all KV and indexer caches.
    let [cs, csrc, cdst] = m.entry(
        EntryKind::Step,
        [
            port(Role::Slots, [Rows], DType::U32),
            port(Role::CompactSrc, [Rows], DType::U32),
            port(Role::CompactDst, [Rows], DType::U32),
        ],
    );
    let mut compacts = Vec::with_capacity(caches.len() * 2);
    for cache in &caches {
        compacts.push(m.compact_kept(&cache.kv, &cs, &csrc, &cdst));
        if let Some(idx) = &cache.index {
            compacts.push(m.compact_kept(idx, &cs, &csrc, &cdst));
        }
    }
    let outs: Vec<(Role, &Tensor)> = compacts.iter().map(|t| (Role::CompactDst, t)).collect();
    m.finish_many(&outs)
}

/// Allocates one kept MLA KV cache.
pub(crate) fn mla_cache(m: &Model) -> Cache {
    let kv_ty = TensorType::new(rows([DimExpr::Const(1), LATENT + ROPE]), DType::F32);
    Cache {
        kv: m.kept(kv_ty),
        index: None,
    }
}

/// Gated MLA with optional shared cache and tree metadata.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gated_attention_with(
    m: &Model,
    c: &Config,
    (attn, gate): (&Attention, &Linear),
    h: &Tensor,
    positions: &Tensor,
    rope_positions: &Tensor,
    slots: Option<&Tensor>,
    cache: Option<&Cache>,
    tree_meta: Option<&Tensor>,
) -> Tensor {
    let owned = (slots.is_some() && cache.is_none()).then(|| mla_cache(m));
    let slice = cache
        .map(std::slice::from_ref)
        .or_else(|| owned.as_ref().map(std::slice::from_ref));
    let pass = Pass {
        m,
        c,
        positions,
        rope_positions,
        tree_meta,
        ple: None,
        visual: None,
        step: slots.zip(slice),
        calib: CalibTaps::default(),
    };
    pass.mla(0, attn, h, Keys::All, (Some(gate), &[])).0
}

/// Low-rank attention with a sigmoid gate on each head.
pub(crate) fn gated_attention(
    m: &Model,
    c: &Config,
    (attn, gate): (&Attention, &Linear),
    h: &Tensor,
    positions: &Tensor,
    slots: Option<&Tensor>,
) -> Tensor {
    gated_attention_with(m, c, (attn, gate), h, positions, positions, slots, None, None)
}

/// One cached MLA and MoE layer pass.
#[allow(clippy::too_many_arguments)]
pub(crate) fn step_layer<R: Routed>(
    m: &Model,
    c: &Config,
    attn: &Attention,
    indexer: Option<&Indexer>,
    mlp_norm: &Norm,
    moe: &R,
    x: &Tensor,
    positions: &Tensor,
    slots: &Tensor,
) -> Tensor {
    let kv_ty = TensorType::new(rows([DimExpr::Const(1), LATENT + ROPE]), DType::F32);
    let idx_ty = TensorType::new(rows([INDEX_DIM.into()]), DType::F32);
    let caches = [Cache {
        kv: m.kept(kv_ty),
        index: indexer.is_some().then(|| m.kept(idx_ty)),
    }];
    let pass = Pass {
        m,
        c,
        positions,
        rope_positions: positions,
        tree_meta: None,
        ple: None,
        visual: None,
        step: Some((slots, &caches)),
        calib: CalibTaps::default(),
    };
    let read = match indexer {
        Some(ix) => Keys::Pick(ix),
        None => Keys::All,
    };
    let [out] = m.composite(Composite::Layer, || {
        let h = x.rms_norm(&attn.norm, c.eps);
        let [a] = m.composite(Composite::Attention, || {
            [pass.mla(0, attn, &h, read, (None, &[])).0]
        });
        let x = x.add(&a);
        let h = x.rms_norm(mlp_norm, c.eps);
        let [mlp] = m.composite(Composite::Moe, || [moe.apply(m, c, &h)]);
        [x.add(&mlp)]
    });
    out
}
