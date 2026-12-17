//! Ops: one table row each, with their facts.

use crate::dims::{DimExpr, Shape};
use crate::node::{
    Attend, CacheComp, Conv, Delta, DualAttend, GroupIndex, Hca, Mask, PoolKv, Qsa, Row, Select,
    SparseIndex, Ssm, View,
};
use crate::stages::{Pin, Stage};
use crate::types::DType;
use serde::{Deserialize, Serialize};

/// An op's arguments, state and pinned form site.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OpFacts {
    /// Arguments the op reads.
    pub args: usize,
    /// The op sums, so its node carries `Numerics`.
    pub reduces: bool,
    /// The result comes from outside the graph.
    pub source: bool,
    /// The op appends to kept rows.
    pub appends: bool,
    /// Kept state the op carries across launches.
    pub state: Option<u32>,
    pub pin: Pin,
}

impl OpFacts {
    /// Values for the columns a row leaves out.
    pub const PLAIN: OpFacts = OpFacts {
        args: 1,
        reduces: false,
        source: false,
        appends: false,
        state: None,
        pin: Pin::Plain,
    };
}

/// Defines `Op` and its facts from rows `Variant params => { columns }`.
macro_rules! ops {
    ($(
        $(#[$m:meta])*
        $name:ident
        $(($tb:ident: $tty:ty))?
        $({$($f:ident: $fty:ty),* $(,)?})?
        => {$($col:ident: $val:expr),* $(,)?}
    )*) => {
        #[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
        pub enum Op {$(
            $(#[$m])*
            $name $(($tty))? $({$($f: $fty),*})?,
        )*}

        impl Op {
            /// The variant's name, whatever its position.
            pub fn tag(&self) -> &'static str {
                match self {$(
                    Op::$name { .. } => stringify!($name),
                )*}
            }

            pub fn facts(&self) -> OpFacts {
                match self {$(
                    Op::$name $(($tb))? $({$($f),*})? => {
                        $(let _ = $tb;)?
                        $($(let _ = $f;)*)?
                        OpFacts {
                            $($col: $val,)*
                            ..OpFacts::PLAIN
                        }
                    }
                )*}
            }
        }
    };
}

ops! {
    /// An entry's input port.
    Input { entry: u32, port: u32 } => { args: 0, source: true }
    Weight(w: u32) => { args: 0, source: true }
    /// `x[.., K]` times `w[.., N, K]` transposed.
    Matmul => { args: 2, reduces: true, pin: Pin::Matmul }
    Attend(a: Attend) => {
        args: a.arity(),
        reduces: true,
        pin: Pin::Attention,
    }
    /// Queries, keys, values, log decays and write rates.
    Delta(d: Delta) => {
        args: 5 + 2 * usize::from(d.state.is_some()) + usize::from(d.tree),
        reduces: true,
        state: d.state,
        pin: Pin::Attention,
    }
    /// Inputs, state projections, log decays and step sizes.
    Ssm(s: Ssm) => {
        args: 5 + 2 * usize::from(s.state.is_some()),
        reduces: true,
        state: s.state,
        pin: Pin::Attention,
    }
    /// Block-compressed sparse attention indexer.
    Qsa(q: Qsa) => {
        args: q.arity(),
        reduces: true,
        appends: q.block_cache.is_some(),
    }
    /// Each channel sums its last `K` rows, weighted by taps.
    Conv(c: Conv) => {
        args: 2 + 2 * usize::from(c.state.is_some()) + usize::from(c.tree),
        state: c.state,
    }
    /// Compressed group DSA indexer returning candidate token indices.
    GroupIndex(gi: GroupIndex) => {
        args: 7 + usize::from(gi.raw_state.is_some()) + 2 * usize::from(gi.tree),
        reduces: true,
        appends: gi.group_cache.is_some(),
        state: gi.raw_state,
        pin: Pin::Attention,
    }
    /// Hierarchical compressed attention (block compressor + SWA + sinks).
    Hca(h: Hca) => {
        args: 9 + 2 * usize::from(h.state.is_some()),
        reduces: true,
        state: h.state,
        pin: Pin::Attention,
    }
    /// Softmax-gated pooling of consecutive KV rows.
    PoolKv(p: PoolKv) => {
        args: 3 + 2 * usize::from(p.state.is_some()),
        reduces: true,
        state: p.state,
    }
    /// Writes completed compressed rows into paged kept cache.
    CacheComp(c: CacheComp) => { args: 3, appends: true }
    /// Sparse ReLU MQA indexer with optional candidate blocks.
    SparseIndex(s: SparseIndex) => {
        args: s.arity(),
        reduces: true,
        pin: Pin::Attention,
    }
    /// Shared-softmax MQA over window, picked keys, sinks.
    DualAttend(d: DualAttend) => {
        args: 5 + 2 * usize::from(d.ragged),
        reduces: true,
        pin: Pin::Attention,
    }
    /// Scores `[.., Queries, Keys]`. Unseen keys become negative infinity.
    Mask(m: Mask) => {}
    /// Appends rows to kept rows. The result holds all.
    Append(kept: u32) => { args: 3, appends: true }
    /// Compacts accepted rows in kept cache: `[slots, src_pos, dst_pos]`.
    Compact(kept: u32) => { args: 3 }
    Row(r: Row) => {
        args: 1 + r.0.iter().map(Stage::operands).sum::<usize>(),
        reduces: r.0.iter().any(Stage::reduces),
    }
    Select(s: Select) => {
        args: 2 - usize::from(matches!(s, Select::TopK { .. } | Select::Balance { .. }))
    }
    View(v: View) => { args: 1 + usize::from(matches!(v, View::Concat)) }
    /// Truncates toward zero. The value must fit the target type.
    Cast(to: DType) => {}
    /// The mean over this axis. The axis goes away.
    Mean(axis: u32) => { reduces: true }
    /// The maximum over this axis. The axis goes away.
    Max(axis: u32) => {}
    /// The sum over this axis, slices weighted by argument two.
    Mix(axis: u32) => { args: 2, reduces: true, pin: Pin::Router }
}

impl Op {
    /// Whether this op sums, so it carries `Numerics`.
    pub fn reduces(&self) -> bool {
        self.facts().reduces
    }

    /// Whether the result reads state besides its arguments.
    pub fn stateful(&self) -> bool {
        self.facts().source || self.keeps()
    }

    /// Whether the op writes kept rows or state.
    pub fn keeps(&self) -> bool {
        self.facts().appends || self.recurrent() || matches!(self, Op::Compact(_))
    }

    /// Whether the op carries slot state across launches.
    pub fn recurrent(&self) -> bool {
        self.facts().state.is_some()
    }

    /// The op with `f` applied to each size it names.
    pub fn map_dims(&self, f: impl Fn(&DimExpr) -> DimExpr) -> Op {
        match self {
            Op::View(View::Reshape(s)) => {
                Op::View(View::Reshape(Shape(s.0.iter().map(f).collect())))
            }
            Op::View(View::Slice { axis, start, len }) => Op::View(View::Slice {
                axis: *axis,
                start: f(start),
                len: f(len),
            }),
            Op::View(View::Expand { axis, to }) => Op::View(View::Expand {
                axis: *axis,
                to: f(to),
            }),
            Op::Select(Select::TopK { k }) => Op::Select(Select::TopK { k: f(k) }),
            Op::View(View::Permute(_) | View::Concat)
            | Op::Select(Select::Gather | Select::Take | Select::Balance { .. })
            | Op::Input { .. }
            | Op::Weight(_)
            | Op::Matmul
            | Op::Attend(_)
            | Op::Delta(_)
            | Op::Ssm(_)
            | Op::Qsa(_)
            | Op::Conv(_)
            | Op::Mask(_)
            | Op::Append(_)
            | Op::Compact(_)
            | Op::Row(_)
            | Op::Cast(_)
            | Op::Mean(_)
            | Op::Max(_)
            | Op::Mix(_)
            | Op::GroupIndex(_)
            | Op::Hca(_)
            | Op::PoolKv(_)
            | Op::CacheComp(_)
            | Op::SparseIndex(_)
            | Op::DualAttend(_) => self.clone(),
        }
    }
}
