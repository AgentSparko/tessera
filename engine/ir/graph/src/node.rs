//! Graph nodes and the ops they run.

use crate::dims::{Dim, DimExpr, Shape};
use crate::json::VERSION;
use crate::numerics::Numerics;
pub use crate::ops::Op;
use crate::stages::Stage;
use crate::types::TensorType;
use serde::{Deserialize, Serialize};

/// A traced program: weights, nodes in order, entry points.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Graph {
    pub version: u32,
    pub dims: Vec<Dim>,
    pub weights: Vec<Weight>,
    /// Rows kept between launches, as `[Seqs, Kept, ..]`.
    pub kept: Vec<TensorType>,
    pub nodes: Vec<Node>,
    pub regions: Vec<Region>,
    pub entries: Vec<Entry>,
}

impl Graph {
    pub fn new(dims: Vec<Dim>) -> Self {
        Self {
            version: VERSION,
            dims,
            weights: Vec::new(),
            kept: Vec::new(),
            nodes: Vec::new(),
            regions: Vec::new(),
            entries: Vec::new(),
        }
    }

    pub fn node(&self, id: NodeId) -> &Node {
        &self.nodes[id.0 as usize]
    }

    /// Outside arguments of nodes `start..end`, by first use.
    pub fn reads(&self, start: NodeId, end: NodeId) -> Vec<NodeId> {
        let mut out = Vec::new();
        for n in &self.nodes[start.0 as usize..end.0 as usize] {
            for &a in &n.args {
                if a < start && !out.contains(&a) {
                    out.push(a);
                }
            }
        }
        out
    }

    /// Whether `dst` forwards a weight's rows from `src`.
    fn passes_weight(&self, dst: &Node, src: &Node, gathered: bool) -> bool {
        let (s, d) = (&src.ty.shape.0, &dst.ty.shape.0);
        match &dst.op {
            Op::Select(Select::Gather) => matches!(src.op, Op::Weight(_)),
            Op::View(View::Reshape(_)) if !gathered && s.len() >= 2 && d.len() >= 2 => {
                let (sl, dl) = (&s[s.len() - 1], &d[d.len() - 1]);
                let val = |e: &DimExpr| e.value(&self.dims, &|_| None);
                sl == dl || val(sl).is_some_and(|v| Some(v) == val(dl))
            }
            Op::View(View::Slice { axis, .. }) if !gathered => (*axis as usize) + 1 < s.len(),
            _ => false,
        }
    }

    /// Which weights feed only the right side of matmuls.
    pub fn matmul_weights(&self) -> Vec<bool> {
        self.matmul_uses(MatmulUse::All)
    }

    /// Which weights feed only direct matmul right sides.
    pub fn direct_matmul_weights(&self) -> Vec<bool> {
        self.matmul_uses(MatmulUse::Direct)
    }

    /// Which 2D weights feed only reshaped stacked matmul right sides.
    pub fn stacked_matmul_weights(&self) -> Vec<bool> {
        self.matmul_uses(MatmulUse::Stacked)
    }

    fn matmul_uses(&self, mode: MatmulUse) -> Vec<bool> {
        let val = |e: &DimExpr| e.value(&self.dims, &|_| None);
        let (mut of, mut st) = (vec![None; self.nodes.len()], vec![0u8; self.nodes.len()]);
        for (i, n) in self.nodes.iter().enumerate() {
            if let Op::Weight(w) = n.op {
                if mode != MatmulUse::Stacked || n.ty.shape.0.len() == 2 {
                    of[i] = Some(w as usize);
                }
            } else if let Some(&a) = n.args.first()
                && let Some(w) = of[a.0 as usize]
            {
                let ai = a.0 as usize;
                match mode {
                    MatmulUse::All if self.passes_weight(n, &self.nodes[ai], st[ai] != 0) => {
                        of[i] = Some(w);
                        st[i] = u8::from(n.op == Op::Select(Select::Gather));
                    }
                    MatmulUse::Stacked => {
                        let d = st[ai];
                        let ok = match &n.op {
                            Op::View(View::Reshape(sh)) if d == 0 && sh.0.len() == 3 => {
                                let (sl, dl) = (&self.nodes[ai].ty.shape.0[1], &sh.0[2]);
                                sl == dl || val(sl).is_some_and(|v| Some(v) == val(dl))
                            }
                            Op::View(View::Slice { axis: 1, .. }) if d == 1 => true,
                            _ => false,
                        };
                        if ok {
                            (of[i], st[i]) = (Some(w), d + 1);
                        }
                    }
                    _ => {}
                }
            }
        }
        let nw = self.weights.len();
        let (mut ok, mut used) = (vec![true; nw], vec![false; nw]);
        for (ni, n) in self.nodes.iter().enumerate() {
            for (pos, &a) in n.args.iter().enumerate() {
                let ai = a.0 as usize;
                if let Some(w) = of[ai]
                    && (mode == MatmulUse::Direct || pos != 0 || of[ni] != Some(w))
                {
                    used[w] = true;
                    ok[w] &= n.op == Op::Matmul
                        && pos == 1
                        && (mode != MatmulUse::Stacked || st[ai] >= 1);
                }
            }
        }
        ok.into_iter().zip(used).map(|(d, u)| d && u).collect()
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MatmulUse {
    All,
    Direct,
    Stacked,
}

/// A weight the loader binds by path.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Weight {
    pub path: Vec<PathSeg>,
    pub ty: TensorType,
}

/// One step of a weight's path in the description.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum PathSeg {
    Field(String),
    Index(u32),
}

impl PathSeg {
    /// The path as text, steps joined by dots.
    pub fn dotted(path: &[PathSeg]) -> String {
        let mut steps = Vec::new();
        for seg in path {
            steps.push(match seg {
                PathSeg::Field(f) => f.clone(),
                PathSeg::Index(i) => i.to_string(),
            });
        }
        steps.join(".")
    }
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[serde(transparent)]
pub struct NodeId(pub u32);

/// An op on earlier nodes, with its inferred type.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Node {
    pub op: Op,
    pub args: Vec<NodeId>,
    pub ty: TensorType,
    /// Present exactly on ops that reduce.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub numerics: Option<Numerics>,
}

/// Over `[Seqs, Context, Heads, HeadDim]`. Key heads serve contiguous groups.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Attend {
    pub mask: Mask,
    pub scale: f32,
    /// Argument four lists each query's keys. Out-of-range ids are skipped.
    pub picked: bool,
    /// Query rows carry a slot and position: arguments four, five.
    #[serde(default)]
    pub ragged: bool,
    /// Sink logits follow: `[Heads]`, or one per query head.
    #[serde(default)]
    pub sinks: bool,
    /// Final argument biases each query's nearest `RelWin` keys.
    #[serde(default)]
    pub rel_bias: bool,
    /// Final argument carries `[Rows, 3]` tree masks `[base, lo, hi]`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub tree: bool,
    /// Final argument biases each key slot: `[Seqs, Keys, KvHeads]`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub slot_bias: bool,
}

impl Attend {
    /// Whether queries and keys pack variable-length sequences.
    pub fn packed(&self) -> bool {
        matches!(self.mask, Mask::Packed { .. })
    }

    /// Expected argument count.
    pub fn arity(&self) -> usize {
        self.listed()
            + usize::from(self.sinks)
            + usize::from(self.rel_bias)
            + usize::from(self.tree)
            + usize::from(self.slot_bias)
    }

    /// Arguments before any sinks or bias.
    fn listed(&self) -> usize {
        3 + usize::from(self.packed()) + 2 * usize::from(self.ragged) + usize::from(self.picked)
    }

    /// Argument index of the listed key ids, if `picked`.
    pub fn ids_arg(&self) -> Option<usize> {
        self.picked.then_some(if self.ragged { 5 } else { 3 })
    }

    /// Argument index of the per-head sink logits, if `sinks`.
    pub fn sinks_arg(&self) -> Option<usize> {
        self.sinks.then_some(self.listed())
    }

    /// Argument index of the relative bias, if `rel_bias`.
    pub fn rel_bias_arg(&self) -> Option<usize> {
        self.rel_bias
            .then_some(self.listed() + usize::from(self.sinks))
    }

    /// Argument index of the `[Rows, 3]` tree metadata, if `tree`.
    pub fn tree_meta_arg(&self) -> Option<usize> {
        self.tree
            .then_some(self.listed() + usize::from(self.sinks) + usize::from(self.rel_bias))
    }

    /// Argument index of the `[Seqs, Keys, KvHeads]` slot bias.
    pub fn slot_bias_arg(&self) -> Option<usize> {
        self.slot_bias.then_some(
            self.listed()
                + usize::from(self.sinks)
                + usize::from(self.rel_bias)
                + usize::from(self.tree),
        )
    }
}

fn one() -> u32 {
    1
}

fn is_one(v: &u32) -> bool {
    *v == 1
}

/// Causal depthwise filter along the sequence axis.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Conv {
    /// Steps between adjacent taps.
    #[serde(default = "one")]
    pub dilation: u32,
    /// Kept state `[Seqs, (K - 1) * dilation, C]`, for ragged rows.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state: Option<u32>,
    /// Rows carry parent indices `[Rows]` (`u32::MAX` for root).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub tree: bool,
}

/// The gated delta rule. Each value head keeps a state.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Delta {
    /// On the queries.
    pub scale: f32,
    /// Kept state `[Seqs, Heads, KeyDim, ValueDim]`, for ragged rows.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state: Option<u32>,
    /// Rows carry parent indices `[Rows]` (`u32::MAX` for root).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub tree: bool,
    /// Sequential Householder updates per token.
    #[serde(default = "one", skip_serializing_if = "is_one")]
    pub householder: u32,
}

/// Selective state-space recurrence. Each head keeps a state.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Ssm {
    /// Kept state `[Seqs, Heads, StateDim, HeadDim]`, for ragged rows.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state: Option<u32>,
}

/// Compressed group DSA indexer pooling `ratio` tokens per group.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct GroupIndex {
    /// Tokens pooled into one compressed group key.
    pub ratio: u32,
    /// Trailing rotary dimensions on each key.
    pub rope: u32,
    /// RoPE base frequency for compressed group keys.
    pub theta: f32,
    /// RMSNorm epsilon before group key rotation.
    pub eps: f32,
    /// Selected groups including the current group.
    pub group_topk: u32,
    /// Emitted token indices per query row.
    pub candidate_topk: u32,
    /// Kept per-slot incomplete group buffer `[Seqs, ratio, 2 * D]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw_state: Option<u32>,
    /// Kept compressed group key cache `[Seqs, Context, D / ratio]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group_cache: Option<u32>,
    /// Tree-verify mode: takes `kv_positions` (`[Rows]`) and `parents` (`[Rows]`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub tree: bool,
}

/// Hierarchical compressed attention: block compressor, sliding window, sinks.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Hca {
    /// Tokens pooled into one compressed block key.
    pub ratio: u32,
    /// Sliding-window size (`max(0, p - (window - 1))..=p`).
    pub window: u32,
    /// Trailing rotary dimensions on each compressed block key.
    pub rope: u32,
    /// Attention logit scale.
    pub scale: f32,
    /// RMSNorm epsilon before block key rotation.
    pub eps: f32,
    /// Kept per-slot state in ragged mode.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state: Option<u32>,
}

fn is_zero(n: &u32) -> bool {
    *n == 0
}

/// Softmax-gated pooling of consecutive rows with RMSNorm.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct PoolKv {
    pub ratio: u32,
    pub eps: f32,
    /// Kept partial-group state `[Seqs, 2 * ratio, D]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state: Option<u32>,
}

/// Writes completed compressed rows into paged kept cache.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct CacheComp {
    pub kept: u32,
    pub ratio: u32,
}

/// Sparse ReLU MQA indexer with optional candidate blocks.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct SparseIndex {
    pub ratio: u32,
    pub topk: u32,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub cand_topk: u32,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub block_size: u32,
    /// Offset in `cand` where candidate block ids start.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub cand_off: u32,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub has_cand: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub ragged: bool,
}

impl SparseIndex {
    /// Expected argument count.
    pub fn arity(&self) -> usize {
        3 + usize::from(self.has_cand) + 2 * usize::from(self.ragged)
    }

    /// Output width: top-k positions plus optional candidate blocks.
    pub fn out_len(&self) -> u64 {
        u64::from(self.topk) + u64::from(self.cand_topk)
    }
}

/// Shared-softmax MQA over sliding window, picked keys, sinks.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct DualAttend {
    pub window: u32,
    pub ratio: u32,
    pub scale: f32,
    /// Prefix of `ids` to read (`0` reads all entries).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub topk: u32,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub ragged: bool,
}

/// Multi-axis rotary parameters for QSA block keys.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct QsaMrope {
    /// Pairs per axis, zero-padded to three axes.
    pub sections: [u32; 3],
    /// Interleaved uses global frequencies. Contiguous resets per axis.
    pub interleaved: bool,
}

/// Block-compressed sparse attention indexer.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Qsa {
    /// Tokens pooled into one block key.
    pub compress: u32,
    /// Maximum tokens selected from complete blocks.
    pub budget: u32,
    /// Leading key channels rotated per block.
    pub rotary: u32,
    pub theta: f32,
    pub eps: f32,
    /// Query rows carry slot and position arguments.
    #[serde(default)]
    pub ragged: bool,
    /// Multi-axis rotary configuration for block keys.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mrope: Option<QsaMrope>,
    /// Kept compressed block key cache `[Seqs, Context, D / compress]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub block_cache: Option<u32>,
}

impl Qsa {
    /// Expected argument count.
    pub fn arity(&self) -> usize {
        3 + 2 * usize::from(self.ragged) + usize::from(self.mrope.is_some())
    }

    /// Argument index of key M-RoPE coordinates, if enabled.
    pub fn mrope_arg(&self) -> Option<usize> {
        self.mrope
            .is_some()
            .then_some(3 + 2 * usize::from(self.ragged))
    }

    /// Maximum tokens selected per query.
    pub fn picks(&self) -> u64 {
        u64::from(self.budget) + u64::from(self.compress) - 1
    }
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Mask {
    /// Query and key ends align, so queries see earlier keys.
    Causal,
    Bidirectional,
    /// Both ways, keys at most this far from the query.
    Within(u64),
    /// Causal, keys at most this far back.
    Back(u64),
    /// Per-row `[start, end)` segment bounds, causal or bidirectional.
    Packed {
        causal: bool,
    },
}

impl Mask {
    /// Keys a query sees before and after. `far` is all.
    pub fn window(self, far: usize) -> (usize, usize) {
        match self {
            Mask::Causal | Mask::Packed { causal: true } => (far, 0),
            Mask::Bidirectional | Mask::Packed { causal: false } => (far, far),
            Mask::Within(n) => (n as usize, n as usize),
            Mask::Back(n) => (n as usize, 0),
        }
    }

    /// Whether query and key ends align.
    pub fn causal(self) -> bool {
        matches!(
            self,
            Mask::Causal | Mask::Back(_) | Mask::Packed { causal: true }
        )
    }
}

/// Stages fused into one pass over each row.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Row(pub Vec<Stage>);

/// Which two elements of a row rotate together.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Pairs {
    /// Elements `2j` and `2j + 1`.
    Adjacent,
    /// Elements `j` and `j + width / 2`.
    #[default]
    Halves,
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub enum Act {
    /// `0.5 * x * (1 + erf(x / sqrt(2)))`.
    Gelu,
    GeluTanh,
    Silu,
    Sigmoid,
    Relu,
    /// `ln(1 + e^x)`.
    Softplus,
    Exp,
    Tanh,
    /// `sign(x) * sqrt(max(|x|, 1e-6))`.
    SignedSqrt,
}

impl Act {
    /// Whether zero maps to zero.
    pub fn keeps_zero(self) -> bool {
        match self {
            Act::Gelu | Act::GeluTanh | Act::Silu | Act::Relu | Act::Tanh | Act::SignedSqrt => true,
            Act::Sigmoid | Act::Softplus | Act::Exp => false,
        }
    }
}

/// Error function via Abramowitz and Stegun 7.1.26.
pub fn erf(x: f32) -> f32 {
    let a = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * a);
    let p = ((((1.061_405_4 * t - 1.453_152) * t + 1.421_413_7) * t - 0.284_496_74) * t
        + 0.254_829_6)
        * t;
    let m = 1.0 - p * (-(a * a)).exp();
    if x < 0.0 { -m } else { m }
}

/// Data-dependent picks.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub enum Select {
    /// The first's rows at the second's indices. Zeros past them.
    Gather,
    /// Row entries at the second argument's indices. Out-of-range gives zero.
    Take,
    /// Indices of each row's largest entries. Spare slots hold width.
    TopK {
        /// Best first, NaN and -inf skipped, ties to lower index.
        k: DimExpr,
    },
    /// Masks expert indices to one balanced owning rank.
    Balance {
        experts: u32,
        extra: u32,
        #[serde(default, skip_serializing_if = "is_zero_u32")]
        tp: u32,
    },
}

fn is_zero_u32(n: &u32) -> bool {
    *n == 0
}

/// Layout changes. They move data but compute nothing.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub enum View {
    Reshape(Shape),
    Slice {
        axis: u32,
        start: DimExpr,
        len: DimExpr,
    },
    Permute(Vec<u32>),
    /// Repeats a size-one axis.
    Expand {
        axis: u32,
        to: DimExpr,
    },
    /// Joins two arguments along the last axis.
    Concat,
}

/// A matcher may replace these contiguous nodes as one unit.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Region {
    pub kind: Composite,
    pub start: NodeId,
    /// One past the last node.
    pub end: NodeId,
    /// Equals `Graph::reads(start, end)`.
    pub inputs: Vec<NodeId>,
    /// Later nodes may read these and no other inside values.
    pub outputs: Vec<NodeId>,
    /// Set for `Composite::Named` alone.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub named: Option<Named>,
}

impl Region {
    /// A region with no name.
    pub fn new(
        kind: Composite,
        [start, end]: [NodeId; 2],
        inputs: Vec<NodeId>,
        outputs: Vec<NodeId>,
    ) -> Self {
        Region {
            kind,
            start,
            end,
            inputs,
            outputs,
            named: None,
        }
    }
}

/// A composite's name, port names, values and taps.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Named {
    pub name: String,
    /// One name per region input, in the same order.
    pub inputs: Vec<String>,
    /// One name per region output, in the same order.
    pub outputs: Vec<String>,
    pub values: Vec<Place>,
    /// Inside nodes a rule may read the form of.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub taps: Vec<Place>,
    /// `body_hash` of the region as traced.
    pub body: u64,
}

/// A named inside node: an output, then argument steps.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Place {
    pub name: String,
    /// The output the steps start from.
    pub output: u32,
    /// One argument index per step back.
    pub path: Vec<u32>,
}

/// Matchers find regions by kind. Inside nodes are the fallback.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub enum Composite {
    Attention,
    Mlp,
    Moe,
    /// One block a model repeats, such as a decoder layer.
    Layer,
    /// Embedding to logits.
    Model,
    /// A kind its model package names in `Region::named`.
    Named,
}

impl Composite {
    /// Whether it spans one block at most, through any trim.
    pub fn block(self) -> bool {
        !matches!(self, Composite::Layer | Composite::Model | Composite::Named)
    }
}

/// A way into the graph, with typed ports.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Entry {
    pub kind: EntryKind,
    pub inputs: Vec<Port>,
    pub outputs: Vec<Output>,
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub enum EntryKind {
    /// Whole sequences in, logits for every position out.
    Forward,
    /// New rows in. Kept rows carry what came before.
    Step,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Port {
    pub role: Role,
    pub ty: TensorType,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Output {
    pub role: Role,
    pub node: NodeId,
}

/// Activation or routing tensor tapped for Hessian calibration.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub enum CalibTap {
    AttnIn,
    QResid,
    KvLatent,
    OIn,
    MlpIn,
    DenseDownIn,
    SharedDownIn,
    RouterIds,
    RouterGates,
    RoutedInner,
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Tokens,
    /// Each token's 0-based position in its sequence.
    Positions,
    /// Each row's kept-row lane.
    Slots,
    /// The keys each query reads, by index.
    Keys,
    Logits,
    /// The rows a step returns, by index.
    Picks,
    /// One bit per vocabulary row. Clear bits forbid the token.
    Allowed,
    /// The token ids each pick chooses from.
    Candidates,
    /// Residual rows tapped after chosen layers.
    Taps,
    /// Per-layer n-gram embedding rows from the host.
    Ple,
    /// Per-row 3D M-RoPE coordinates `(t, h, w)`.
    Mrope,
    /// Pre-encoded visual embeddings spliced at image rows.
    Visual,
    /// Per-row text keep mask: 1 for text, 0 for visual.
    VisualMask,
    /// Per-layer Hessian calibration tap.
    Calib(CalibTap),
    /// Per-row RoPE position when distinct from KV position.
    RopePositions,
    /// Per-row `[base, mask_lo, mask_hi]` tree ancestor mask.
    TreeMeta,
    /// Per-row parent index in a speculative tree (`u32::MAX` for root).
    TreeParents,
    /// Source KV positions for snapshot compaction.
    CompactSrc,
    /// Destination KV positions for snapshot compaction.
    CompactDst,
    /// Per-row bounded-frame KV position.
    FramePositions,
    /// Per-slot KV logit bias `[Seqs, FrameContext, TotalBiasKvHeads]`.
    SlotBias,
}
