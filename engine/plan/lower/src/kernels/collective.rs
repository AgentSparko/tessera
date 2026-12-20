//! A sum or a gather every rank takes part in.

use crate::kernels::Map;
use crate::{Crossing, Kernel, Ring};
use tessera_graph::DType;

fn io_ok(bf16: bool, form: &dyn crate::form::Load) -> bool {
    (!bf16 && !form.narrow()) || (bf16 && form.name() == "bf16")
}

/// Sums `len` partials across ranks. The runner's transport does it.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(crate = crate, name = "all_reduce", sizes = [], work = self.len,
    crossing = Crossing { ring: Ring::Full, len: self.len },
    wire = self.wire, source = Map::plain(Vec::new()).source(), launches = Vec::new(),
    accepts = io_ok(self.bf16, form), emits = io_ok(self.bf16, form))]
pub struct AllReduce {
    pub len: usize,
    /// Each rank's part rounds to this before the add.
    pub wire: DType,
    pub bf16: bool,
}
impl AllReduce {
    /// Its kernel name. Runners find sums by it.
    pub const NAME: &'static str = "all_reduce";
}

/// Joins each rank's part of `rows` rows into `len` values.
#[derive(Clone, Debug, Kernel)]
#[launch(crate = crate, name = "all_gather", sizes = self.size_list(), work = self.len,
    crossing = Crossing { ring: Ring::Full, len: self.len },
    source = Map::plain(Vec::new()).source(), launches = Vec::new(),
    accepts = io_ok(self.bf16, form), emits = io_ok(self.bf16, form))]
pub struct AllGather {
    pub len: usize,
    pub rows: usize,
    pub bf16: bool,
    /// Per-rank column widths when uneven, empty when uniform.
    pub widths: Vec<usize>,
}
impl AllGather {
    /// Its kernel name. Runners find gathers by it.
    pub const NAME: &'static str = "all_gather";

    fn size_list(&self) -> Vec<usize> {
        let mut out = Vec::with_capacity(1 + self.widths.len());
        out.push(self.rows);
        out.extend_from_slice(&self.widths);
        out
    }
}

/// Sums `total` partials across ranks, keeping `len` at `start`.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(crate = crate, name = "reduce_scatter", sizes = [self.start, self.total],
    crossing = Crossing { ring: Ring::Half, len: self.total },
    work = self.total, wire = self.wire, source = Map::plain(Vec::new()).source(),
    launches = Vec::new(), accepts = io_ok(self.bf16, form), emits = io_ok(self.bf16, form))]
pub struct ReduceScatter {
    pub start: usize,
    pub total: usize,
    /// Each rank's part rounds to this before the add.
    pub wire: DType,
    pub bf16: bool,
}
impl ReduceScatter {
    /// Its kernel name. Runners find reduce-scatters by it.
    pub const NAME: &'static str = "reduce_scatter";
}

/// Joins each rank's contiguous rows into `len` values.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(crate = crate, name = "gather_rows", sizes = [self.start], work = self.len,
    crossing = Crossing { ring: Ring::Half, len: self.len },
    wire = self.wire, source = Map::plain(Vec::new()).source(), launches = Vec::new(),
    accepts = io_ok(self.bf16, form), emits = io_ok(self.bf16, form), shared)]
pub struct GatherRows {
    pub len: usize,
    pub start: usize,
    /// Each rank's slice crosses at this wire dtype.
    pub wire: DType,
    pub bf16: bool,
}
impl GatherRows {
    /// Its kernel name. Runners find row gathers by it.
    pub const NAME: &'static str = "gather_rows";
}
