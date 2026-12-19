//! Mistral 5 (NemoChonk): wide residuals, 3-Householder GDP, DSA, Latent MoE.

#[cfg(test)]
mod mistral5_test;
mod mtp;
mod parts;

pub use mtp::{mtp_config, mtp_stepper, mtp_stepper_host_embed, mtp_tap_layer};
pub use parts::{Block, FfnBlock, Mixer, Moe, RotatedMoe, Routed, WideReadout};
use parts::{GdpStep, MqaStep, declare_block, gdp_cache, wide_init};
use tessera_models_core::shared::{Stack, Steps, TapSink, part, port, rows};
use tessera_trace::DimName::*;
use tessera_trace::{
    Composite, DType, Dim, DimExpr, DimName, Embed, EntryKind, Graph, Kept, Linear, Model, Norm,
    PathSeg, Role, Size, Tensor, TensorType, mask_port, pick, step_ports_with, tokens,
};

pub(super) const STREAMS: DimName = DimName::named("Streams");
pub(super) const GDP_HEADS: DimName = DimName::named("GdpHeads");
pub(super) const GDP_DK: DimName = DimName::named("GdpDk");
pub(super) const GDP_DV: DimName = DimName::named("GdpDv");
pub(super) const HOUSEHOLDER: DimName = DimName::named("Householder");
pub(super) const WINDOW: DimName = DimName::named("Window");
pub(super) const CONV_HIST: DimName = DimName::named("ConvHist");
pub(super) const DENSE_FFN: DimName = DimName::named("DenseFfn");
pub(super) const SHARED_FFN: DimName = DimName::named("SharedFfn");
pub(super) const ROUTED_HIDDEN: DimName = DimName::named("RoutedHidden");
pub(super) const IDX_RAW: DimName = DimName::named("IdxRaw");
pub(super) const INDEX_HEADS: DimName = DimName::named("IndexHeads");
pub(super) const INDEX_DIM: DimName = DimName::named("IndexDim");
pub(super) const INDEX_KEEP: DimName = DimName::named("IndexKeep");
/// Active vocabulary prefix for headless MTP unembed.
const DRAFT_VOCAB: DimName = DimName::named("DraftVocab");

/// Nano 95B hybrid sublayer pattern.
const NANO_PATTERN: &str =
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
/// Flash 422B hybrid sublayer pattern.
const FLASH_PATTERN: &str =
    "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-";

/// Token mixer kind for one block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MixerKind {
    Gdp,
    SparseMqa,
}

/// Feed-forward branch kind for one block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FfnKind {
    None,
    Dense,
    Moe,
}

/// Space where router load-balancing bias is added.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BiasSpace {
    Score,
    Logit,
}

/// Parsed structure and sublayer indices for one decoder block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockSpec {
    pub mixer: MixerKind,
    pub ffn: FfnKind,
    pub has_indexer: bool,
    pub mixer_sub: usize,
    pub routed_ffn: Option<u64>,
    pub ffn_sub: Option<usize>,
}

/// Parses `hybrid_layer_pattern` and optional `dsa.sharing` into fused blocks.
pub fn parse_pattern(pattern: &str, sharing: Option<&str>) -> Result<Vec<BlockSpec>, String> {
    let modes: Option<Vec<&str>> = sharing.map(|s| s.split(',').collect());
    if let Some(m) = &modes
        && m.len() != pattern.len()
    {
        return Err(format!(
            "dsa.sharing length {} != pattern length {}",
            m.len(),
            pattern.len()
        ));
    }
    let mut blocks: Vec<BlockSpec> = Vec::new();
    for (idx, ch) in pattern.chars().enumerate() {
        match ch {
            'M' | '*' => {
                let mixer = if ch == 'M' {
                    MixerKind::Gdp
                } else {
                    MixerKind::SparseMqa
                };
                let has_indexer = match (&modes, mixer) {
                    (_, MixerKind::Gdp) => false,
                    (Some(m), MixerKind::SparseMqa) => m[idx] == "full",
                    (None, MixerKind::SparseMqa) => true,
                };
                blocks.push(BlockSpec {
                    mixer,
                    ffn: FfnKind::None,
                    has_indexer,
                    mixer_sub: idx,
                    ffn_sub: None,
                    routed_ffn: None,
                });
            }
            '-' | 'E' => {
                let last = blocks
                    .last_mut()
                    .filter(|b| b.ffn == FfnKind::None)
                    .ok_or_else(|| format!("unexpected {ch:?} at {idx} in pattern"))?;
                last.ffn = if ch == '-' {
                    FfnKind::Dense
                } else {
                    FfnKind::Moe
                };
                last.ffn_sub = Some(idx);
            }
            _ => return Err(format!("unknown pattern symbol {ch:?} at {idx}")),
        }
    }
    Ok(blocks)
}

/// GDP linear-attention configuration.
#[derive(Clone, Copy, Debug)]
pub struct GdpConfig {
    pub heads: u64,
    pub qk_dim: u64,
    pub v_dim: u64,
    pub conv_window: u64,
    pub householder: u32,
    pub decay_lower: Option<f32>,
}

/// DSA lightning indexer configuration.
#[derive(Clone, Copy, Debug)]
pub struct IndexConfig {
    pub raw_heads: u64,
    pub heads: u64,
    pub dim: u64,
    pub keep: u64,
    pub eps: f32,
}

/// Full Mistral 5 model configuration.
#[derive(Clone, Debug)]
pub struct Config {
    /// `ffn` is routed expert intermediate width.
    pub stack: Stack,
    pub kv_heads: u64,
    pub streams: u64,
    pub max_forget: f32,
    pub dense_ffn: u64,
    pub shared_ffn: u64,
    pub routed_hidden: u64,
    pub experts: u64,
    pub top_k: u64,
    pub route_scale: f32,
    pub clamp_scale: f32,
    pub bias_space: BiasSpace,
    pub shortcut_moe: bool,
    pub gdp: GdpConfig,
    pub index: IndexConfig,
    pub blocks: Vec<BlockSpec>,
    pub eps: f32,
    pub tree_verify: bool,
}

impl Config {
    /// NemoChonk-Nano-95B-A7B at released sizes.
    pub fn nano(max_seqs: u64, max_context: u64) -> Self {
        let blocks = parse_pattern(NANO_PATTERN, None).expect("valid nano pattern");
        Self {
            stack: Stack::sized(
                [262_144, 3072, blocks.len() as u64, 16, 256, 4096],
                max_seqs,
                max_context,
            ),
            kv_heads: 1,
            streams: 3,
            max_forget: 0.1,
            dense_ffn: 12_288,
            shared_ffn: 4096,
            routed_hidden: 768,
            experts: 512,
            top_k: 10,
            route_scale: 3.16,
            clamp_scale: 16.0,
            bias_space: BiasSpace::Score,
            shortcut_moe: true,
            gdp: GdpConfig {
                heads: 24,
                qk_dim: 128,
                v_dim: 64,
                conv_window: 4,
                householder: 3,
                decay_lower: None,
            },
            index: IndexConfig {
                raw_heads: 4,
                heads: 4,
                dim: 128,
                keep: 2048,
                eps: 1e-6,
            },
            blocks,
            eps: 1e-5,
            tree_verify: false,
        }
    }

    /// NemoChonk-Flash-422B-A24B at released sizes.
    pub fn flash(max_seqs: u64, max_context: u64) -> Self {
        let blocks = parse_pattern(FLASH_PATTERN, None).expect("valid flash pattern");
        Self {
            stack: Stack::sized(
                [262_144, 5632, blocks.len() as u64, 32, 256, 7168],
                max_seqs,
                max_context,
            ),
            dense_ffn: 22_528,
            shared_ffn: 7168,
            routed_hidden: 1536,
            bias_space: BiasSpace::Logit,
            gdp: GdpConfig {
                heads: 40,
                decay_lower: Some(-20.0),
                ..Self::nano(max_seqs, max_context).gdp
            },
            index: IndexConfig {
                raw_heads: 8,
                heads: 8,
                ..Self::nano(max_seqs, max_context).index
            },
            blocks,
            ..Self::nano(max_seqs, max_context)
        }
    }

    /// Four-block small config covering GDP, DSA, dense, and MoE.
    pub fn mistral5_small() -> Self {
        let blocks = parse_pattern("M-M*EME", None).expect("valid small pattern");
        let base = Self::nano(4, 16);
        Self {
            stack: Stack::sized([64, 128, blocks.len() as u64, 4, 32, 128], 4, 16),
            dense_ffn: 64,
            shared_ffn: 64,
            routed_hidden: 128,
            experts: 8,
            top_k: 2,
            gdp: GdpConfig {
                heads: 4,
                qk_dim: 16,
                v_dim: 8,
                ..base.gdp
            },
            index: IndexConfig {
                raw_heads: 2,
                heads: 4,
                dim: 16,
                keep: 4,
                ..base.index
            },
            blocks,
            ..base
        }
    }

    pub fn dims(&self) -> Vec<Dim> {
        let own = [
            (KvHeads, self.kv_heads),
            (STREAMS, self.streams),
            (GDP_HEADS, self.gdp.heads),
            (GDP_DK, self.gdp.qk_dim),
            (GDP_DV, self.gdp.v_dim),
            (HOUSEHOLDER, u64::from(self.gdp.householder)),
            (WINDOW, self.gdp.conv_window),
            (CONV_HIST, self.gdp.conv_window.saturating_sub(1)),
            (DENSE_FFN, self.dense_ffn),
            (SHARED_FFN, self.shared_ffn),
            (ROUTED_HIDDEN, self.routed_hidden),
            (Experts, self.experts),
            (TopK, self.top_k),
            (IDX_RAW, self.index.raw_heads),
            (INDEX_HEADS, self.index.heads),
            (INDEX_DIM, self.index.dim),
            (INDEX_KEEP, self.index.keep),
        ];
        self.stack.dims(&own)
    }
}

/// Full Mistral 5 weights.
pub struct Mistral5<R: Routed> {
    pub embed: Option<Embed>,
    pub blocks: Vec<Block<R>>,
    pub readout: WideReadout,
    pub norm: Norm,
    pub head: Linear,
}

impl<R: Routed> Mistral5<R> {
    pub fn declare(m: &Model, c: &Config) -> Self {
        Self::declare_with(m, c, true)
    }

    fn declare_with(m: &Model, c: &Config, with_embed: bool) -> Self {
        let mut root = Vec::new();
        let embed = with_embed.then(|| part(m, &mut root, "embed", &[Vocab.into(), Hidden.into()]));
        let mut blocks = Vec::with_capacity(c.blocks.len());
        for (i, &spec) in c.blocks.iter().enumerate() {
            let mut path = vec![PathSeg::Field("layers".into()), PathSeg::Index(i as u32)];
            blocks.push(declare_block(m, spec, &mut path));
        }
        let readout = part(m, &mut root, "readout", &[]);
        let norm = part(m, &mut root, "norm", &[Hidden.into()]);
        let head = part(m, &mut root, "head", &[Hidden.into(), Vocab.into()]);
        Self {
            embed,
            blocks,
            readout,
            norm,
            head,
        }
    }
}

enum BlockCache {
    Gdp { conv: [Kept; 3], state: Kept },
    Mqa { kv: [Kept; 2], index: Option<Kept> },
}

struct Pass<'a> {
    m: &'a Model,
    c: &'a Config,
    positions: &'a Tensor,
    step: Option<(&'a Tensor, &'a [BlockCache])>,
    tree: Option<(&'a Tensor, &'a Tensor, &'a Tensor)>,
}

impl Pass<'_> {
    fn lead(&self, rest: impl IntoIterator<Item = DimExpr>) -> Vec<DimExpr> {
        let lead = match self.step {
            Some(_) => vec![Rows.into()],
            None => rows([]),
        };
        lead.into_iter().chain(rest).collect()
    }

    fn run_block<R: Routed>(&self, l: usize, blk: &Block<R>, streams: &Tensor) -> Tensor {
        let (m, c) = (self.m, self.c);
        let lead = self.lead([]);
        let [next] = m.composite(Composite::Layer, || {
            let x_attn = blk
                .attn_conn
                .read(streams, &lead)
                .rms_norm(&blk.attn_norm, c.eps);
            let x_short = match &blk.ffn {
                FfnBlock::Moe { moe, .. } if c.shortcut_moe => {
                    Some(moe.read_shortcut(streams, &lead, c.eps))
                }
                _ => None,
            };
            let [y_attn] = m.composite(Composite::Attention, || match &blk.mixer {
                Mixer::Gdp(gdp) => {
                    let st = self.step.as_ref().map(|(sl, cs)| match &cs[l] {
                        BlockCache::Gdp { conv, state } => {
                            let (pos, parents) = match self.tree {
                                Some((rp, _, pa)) => (rp, Some(pa)),
                                None => (self.positions, None),
                            };
                            GdpStep {
                                conv,
                                state,
                                ids: [*sl, pos],
                                parents,
                            }
                        }
                        BlockCache::Mqa { .. } => panic!("expected GDP cache at block {l}"),
                    });
                    [gdp.apply(m, c, &x_attn, &lead, st)]
                }
                Mixer::Mqa { attn, indexer } => {
                    let tree_meta = self.tree.map(|(_, meta, _)| meta);
                    let st = self.step.as_ref().map(|(sl, cs)| match &cs[l] {
                        BlockCache::Mqa { kv, index } => MqaStep {
                            slots: sl,
                            kv,
                            index: index.as_ref(),
                            tree_meta,
                        },
                        BlockCache::Gdp { .. } => panic!("expected MQA cache at block {l}"),
                    });
                    [attn.apply(
                        m,
                        c,
                        indexer.as_deref(),
                        [&x_attn, self.positions],
                        &lead,
                        st,
                    )]
                }
            });
            let streams = blk.attn_conn.write(streams, &y_attn, &lead, c.max_forget);
            let streams = match &blk.ffn {
                FfnBlock::None => streams,
                FfnBlock::Dense { conn, norm, mlp } => {
                    let x_ffn = conn.read(&streams, &lead).rms_norm(norm, c.eps);
                    let [y_ffn] =
                        m.composite(Composite::Mlp, || [mlp.apply(&x_ffn, c.clamp_scale)]);
                    conn.write(&streams, &y_ffn, &lead, c.max_forget)
                }
                FfnBlock::Moe { conn, norm, moe } => {
                    let x_ffn = conn.read(&streams, &lead).rms_norm(norm, c.eps);
                    let short = x_short.as_ref().unwrap_or(&x_ffn);
                    let [y_ffn] = m.composite(Composite::Moe, || [moe.apply(m, c, &x_ffn, short)]);
                    conn.write(&streams, &y_ffn, &lead, c.max_forget)
                }
            };
            [streams]
        });
        next
    }

    fn logits_taps<R: Routed>(
        &self,
        w: &Mistral5<R>,
        tokens: &Tensor,
        ple: Option<&Tensor>,
        layers: &[u64],
    ) -> (Tensor, Option<Tensor>) {
        let (m, c) = (self.m, self.c);
        let lead = self.lead([]);
        let run = |tap: &mut dyn FnMut(u64, &Tensor)| -> Tensor {
            let x = match ple {
                Some(p) => p.clone(),
                None => m.embed(tokens, w.embed.as_ref().expect("embed")),
            };
            let mut streams = wide_init(&x, &lead);
            for (l, blk) in w.blocks.iter().enumerate() {
                streams = self.run_block(l, blk, &streams);
                let at = (l + 1) as u64;
                if layers.contains(&at) {
                    let snap = w.readout.read(&streams, &lead);
                    tap(at, &snap);
                }
            }
            let out = w.readout.read(&streams, &lead).rms_norm(&w.norm, c.eps);
            tap(c.stack.layers + 1, &out);
            out.matmul(&w.head)
        };
        if layers.is_empty() {
            let [logits] = m.composite(Composite::Model, || [run(&mut |_, _| {})]);
            return (logits, None);
        }
        let [logits, tapped] = m.composite(Composite::Model, || {
            let mut sink = TapSink::new(layers);
            let logits = run(&mut |at, r| sink.record(at, r));
            [logits, sink.join().expect("tap layers")]
        });
        (logits, Some(tapped))
    }
}

/// Forward pass: tokens and positions `[Seqs, Context]` to logits.
pub fn forward<R: Routed>(
    m: &Model,
    c: &Config,
    w: &Mistral5<R>,
    tokens: &Tensor,
    positions: &Tensor,
) -> Tensor {
    let pass = Pass {
        m,
        c,
        positions,
        step: None,
        tree: None,
    };
    pass.logits_taps(w, tokens, None, &[]).0
}

/// Whole-sequence forward graph.
pub fn program<R: Routed>(c: &Config) -> Graph {
    let m = Model::new(c.dims());
    let w = Mistral5::<R>::declare(&m, c);
    let [toks, pos] = tokens(&m);
    let out = forward(&m, c, &w, &toks, &pos);
    m.finish([(Role::Logits, &out)])
}

/// Ragged autoregressive step graph.
pub fn stepper<R: Routed>(c: &Config) -> Graph {
    build_step::<R>(c, false)
}

/// Step graph reading token embeddings from host `Role::Ple`.
pub fn stepper_host_embed<R: Routed>(c: &Config) -> Graph {
    build_step::<R>(c, true)
}

fn build_step<R: Routed>(c: &Config, host_embed: bool) -> Graph {
    let mut dims = c.dims();
    dims.push(Dim {
        name: Rows,
        size: Size::Bounded(c.stack.max_context),
    });
    if !c.stack.taps.is_empty() {
        dims.push(Dim {
            name: DRAFT_VOCAB,
            size: Size::Bounded(c.stack.vocab),
        });
    }
    let m = Model::new(dims);
    let w: Mistral5<R> = Mistral5::declare_with(&m, c, !host_embed);
    let masked = c.stack.steps == Steps::Masked;
    let ple_port = host_embed.then(|| port(Role::Ple, [Rows, Hidden], DType::F32));
    let ([tok, pos, slots], ple, allowed) = step_ports_with(&m, masked, ple_port);
    let kv_ty = TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32);
    let idx_ty = TensorType::new(rows([INDEX_DIM.into()]), DType::F32);
    let caches: Vec<BlockCache> = c
        .blocks
        .iter()
        .map(|spec| match spec.mixer {
            MixerKind::Gdp => {
                let (conv, state) = gdp_cache(&m);
                BlockCache::Gdp { conv, state }
            }
            MixerKind::SparseMqa => BlockCache::Mqa {
                kv: [m.kept(kv_ty.clone()), m.kept(kv_ty.clone())],
                index: spec.has_indexer.then(|| m.kept(idx_ty.clone())),
            },
        })
        .collect();
    let pass = Pass {
        m: &m,
        c,
        positions: &pos,
        step: Some((&slots, &caches)),
        tree: None,
    };
    let (logits, taps) = pass.logits_taps(&w, &tok, ple.as_ref(), &c.stack.taps);
    let mut g = pick(&m, &logits, allowed.as_ref(), taps.as_ref());
    if !c.stack.taps.is_empty() {
        let [h_in] = m.entry(
            EntryKind::Forward,
            [port(Role::Taps, [Rows, Hidden], DType::F32)],
        );
        let head_sub = w.head.stored().slice(0, 0u64, DRAFT_VOCAB);
        let head_logits = h_in.matmul_rows(&head_sub);
        let head_ids = head_logits.top_k(1u64).reshape([Rows]);
        let top_k = 16u64.min(c.stack.vocab);
        let head_top = head_logits.top_k(top_k);
        let head_vals = head_logits.take(&head_top);
        g = m.finish([
            (Role::Tokens, &head_ids),
            (Role::Logits, &head_logits),
            (Role::Candidates, &head_top),
            (Role::Picks, &head_vals),
        ]);
    }
    if !c.tree_verify {
        return g;
    }
    // Tree-mask verification entry sharing weights and kept state.
    let mut tports = vec![
        port(Role::Tokens, [Rows], DType::U32),
        port(Role::Positions, [Rows], DType::U32),
        port(Role::Slots, [Rows], DType::U32),
        port(Role::RopePositions, [Rows], DType::U32),
        port(Role::TreeMeta, vec![Rows.into(), 3u64.into()], DType::U32),
        port(Role::TreeParents, [Rows], DType::U32),
    ];
    if host_embed {
        tports.push(port(Role::Ple, [Rows, Hidden], DType::F32));
    }
    if masked {
        tports.push(mask_port());
    }
    let mut tins = m.entry_many(EntryKind::Step, &tports).into_iter();
    let mut next = || tins.next().unwrap();
    let [ttok, tkv, tslot, trope, tmeta, tpar] = [next(), next(), next(), next(), next(), next()];
    let tple = host_embed.then(&mut next);
    let tallowed = tins.next();
    let tpass = Pass {
        m: &m,
        c,
        positions: &tkv,
        step: Some((&tslot, &caches)),
        tree: Some((&trope, &tmeta, &tpar)),
    };
    let (tlogits, ttaps) = tpass.logits_taps(&w, &ttok, tple.as_ref(), &c.stack.taps);
    let _ = pick(&m, &tlogits, tallowed.as_ref(), ttaps.as_ref());
    // Snapshot KV compaction entry across MQA and indexer caches.
    let [cs, csrc, cdst] = m.entry(
        EntryKind::Step,
        [
            port(Role::Slots, [Rows], DType::U32),
            port(Role::CompactSrc, [Rows], DType::U32),
            port(Role::CompactDst, [Rows], DType::U32),
        ],
    );
    let mut compacts = Vec::new();
    for cache in &caches {
        if let BlockCache::Mqa { kv, index } = cache {
            compacts.push(m.compact_kept(&kv[0], &cs, &csrc, &cdst));
            compacts.push(m.compact_kept(&kv[1], &cs, &csrc, &cdst));
            if let Some(idx) = index {
                compacts.push(m.compact_kept(idx, &cs, &csrc, &cdst));
            }
        }
    }
    let outs: Vec<(Role, &Tensor)> = compacts.iter().map(|t| (Role::CompactDst, t)).collect();
    m.finish_many(&outs)
}

tessera_models_core::traced!("mistral5", Config::mistral5_small, Config::nano, [Moe]);
