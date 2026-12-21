//! The kernels chosen for one entry, before buffers.

use crate::form::Load;
use crate::{KeptInfo, KernelRef, Share, Slot};
use std::collections::{BTreeMap, BTreeSet};
use tessera_graph::NodeId;

pub const QSA_SCREEN_TAG: u32 = 0x4000_0000;

/// Companion screen kept index for QSA `block_cache` slot `bk`.
pub fn qsa_screen_kept(bk: u32) -> u32 {
    debug_assert!(bk & QSA_SCREEN_TAG == 0);
    bk | QSA_SCREEN_TAG
}

pub(crate) fn qsa_kept_order(i: u32) -> (u32, u8) {
    (i & !QSA_SCREEN_TAG, u8::from(i & QSA_SCREEN_TAG != 0))
}

/// A value some op writes, or the plan is given.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Val(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Home {
    Weight(u32),
    /// Part of a weight: codes, `suh` or `svh`.
    Part(u32, u8),
    Input(u32),
    /// Kept rows. `room` elements hold the longest context.
    Kept {
        index: u32,
        room: usize,
        info: KeptInfo,
    },
    /// Written by an op. Its buffer may be reused.
    Temp,
    /// Sub-slice of another value, `skip` elements in.
    Slice(Val, usize),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Value {
    /// Its element count.
    pub len: usize,
    pub home: Home,
    /// The zone it lies in.
    pub zone: u32,
    pub form: &'static dyn Load,
    /// A split weight's part on this rank.
    pub share: Option<Share>,
    pub dims: u8,
    pub shape: [u32; 4],
    /// Exact byte span when tighter than `form.bytes(len)`.
    pub bytes: Option<usize>,
}

impl Value {
    /// This value at `offset` in `buffer`.
    pub(crate) fn slot(&self, buffer: u32, offset: usize) -> Slot {
        let (len, form, dims, shape) = (self.len, self.form, self.dims, self.shape);
        Slot {
            buffer,
            offset,
            len,
            form,
            dims,
            shape,
        }
    }
}

/// One launch, before it has buffers.
#[derive(Clone, Debug, PartialEq)]
pub struct Op {
    pub kernel: KernelRef,
    /// The proposing rule.
    pub rule: &'static str,
    pub site: Option<String>,
    pub reads: Vec<Val>,
    pub write: Val,
    /// Extra values this launch also writes.
    pub also: Vec<Val>,
    /// Zeroed `u32` counter elements this launch uses.
    pub counters: usize,
    pub covers: Vec<NodeId>,
    pub zone: u32,
}

/// The kernels chosen for one entry, in traced order.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Selected {
    pub values: Vec<Value>,
    pub ops: Vec<Op>,
    pub inputs: Vec<Val>,
    pub outputs: Vec<(Val, Vec<usize>)>,
    /// Outputs eligible for eager scheduling before trailing layers.
    pub early_outputs: Vec<Val>,
    /// Page table entries, when kept rows are paged.
    pub table: usize,
    /// Physical pages in the kept pool, when paged.
    pub pool_pages: usize,
    /// Secondary page table entries for dense index keys.
    pub index_table: usize,
    /// Physical pages in the dense index pool.
    pub index_pool_pages: usize,
    /// Peak zeroed `u32` counter elements across ops.
    pub counters: usize,
    /// Dynamic paged KV allocates one buffer per tensor.
    pub dynamic_kept: bool,
    /// Multi-step-entry graphs allocate one buffer per kept tensor.
    pub split_kept: bool,
    /// Rules that competed with another at some site.
    pub contested: BTreeSet<&'static str>,
    /// Rules with a fitting way at any node.
    pub offered: BTreeSet<&'static str>,
    /// Each rule's runnable ways, as the kernels they launch.
    pub ways: BTreeMap<&'static str, BTreeSet<Vec<&'static str>>>,
    /// Ranks that run together, and which this is.
    pub ranks: u32,
    pub rank: u32,
    /// Extra strip ordering edges `(before_op, after_op)`.
    pub strip_edges: Vec<(usize, usize)>,
    /// Ops strictly inside a strip region.
    pub strip_interior: Vec<bool>,
}

impl Selected {
    /// Underlying value of `v`, unwrapping any `Home::Slice`.
    pub(crate) fn base_val(&self, v: Val) -> Val {
        match self.values[v.0 as usize].home {
            Home::Slice(of, _) => of,
            _ => v,
        }
    }
}
