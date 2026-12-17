//! Row norm kernels: plain, lane, layer and residual-add forms.

pub(crate) mod add_rms_norm;
#[cfg(test)]
mod add_rms_norm_test;
pub(crate) mod lane_norm;
pub(crate) mod layer_norm;
pub(crate) mod rms_norm;

use crate::AHEAD;
use tessera_graph::{Op, View};
use tessera_lower::form::{Load as Stored, plain};
use tessera_lower::module::Target;
use tessera_lower::{Knobs, T, Term, Tree};

/// SIMD groups sharing one wide row in block mode.
pub(crate) const WARPS: u32 = 8;

/// Maximum SIMD groups sharing one wide row.
pub(crate) const MAX_WARPS: u32 = 16;

/// Minimum width to split across a whole block.
pub(crate) const BLOCK_MIN: usize = 512;

/// Minimum width that prefers block mode for prefill batches.
const WIDE_BLOCK_MIN: usize = 1024;

/// Minimum width that widens block mode to 16 warps.
const WIDE_WARPS_MIN: usize = 4096;

/// Maximum rows where narrow block-wide RMS norm wins.
pub(crate) const BLOCK_ROWS: usize = 16;

/// Maximum wide trips held in registers across passes.
pub(crate) const CACHE_TRIPS: u32 = 8;

/// Tunable shape parameters for row RMS norm kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RowCfg {
    pub warps: u32,
    pub wide_warps: u32,
    pub block_min: usize,
    pub wide_block_min: usize,
    pub wide_warps_min: usize,
    pub block_rows: usize,
    pub wide_block_rows: Option<usize>,
    pub cache_trips: u32,
    pub ahead: u32,
}

impl Default for RowCfg {
    fn default() -> Self {
        Self {
            warps: WARPS,
            wide_warps: MAX_WARPS,
            block_min: BLOCK_MIN,
            wide_block_min: WIDE_BLOCK_MIN,
            wide_warps_min: WIDE_WARPS_MIN,
            block_rows: BLOCK_ROWS,
            wide_block_rows: None,
            cache_trips: CACHE_TRIPS,
            ahead: AHEAD,
        }
    }
}

macro_rules! norm_table {
    ($k:literal as $ty:ident) => {
        tessera_lower::knob_table! {
            kernel $k as $ty;
            warps = WARPS as usize, knob 1..=32;
            wide_warps = MAX_WARPS as usize, knob 1..=32;
            block_min = BLOCK_MIN, knob 32..=65536;
            wide_block_min = WIDE_BLOCK_MIN, knob 32..=65536;
            wide_warps_min = WIDE_WARPS_MIN, knob 32..=131072;
            block_rows = BLOCK_ROWS, knob 1..=65536;
            wide_block_rows, knob 1..=65536, unset;
            cache_trips = CACHE_TRIPS as usize, knob 0..=32;
            ahead = AHEAD as usize, knob 1..=16;
        }
    };
}

norm_table!("lane_norm" as LaneNormTune);
norm_table!("add_rms_norm" as AddRmsTune);
norm_table!("pair_rms_concat" as PairRmsTune);
norm_table!("layer_norm" as LayerNormTune);

macro_rules! read_row_cfg {
    ($tune:expr) => {
        Self {
            warps: $tune.warps() as u32,
            wide_warps: $tune.wide_warps() as u32,
            block_min: $tune.block_min(),
            wide_block_min: $tune.wide_block_min(),
            wide_warps_min: $tune.wide_warps_min(),
            block_rows: $tune.block_rows(),
            wide_block_rows: $tune.wide_block_rows(),
            cache_trips: $tune.cache_trips() as u32,
            ahead: $tune.ahead() as u32,
        }
    };
}

impl RowCfg {
    /// Reads shape knobs for `kernel` at `target`.
    pub(crate) fn at(knobs: &Knobs, kernel: &str, target: Target<'_>) -> Self {
        match kernel {
            "lane_norm" => read_row_cfg!(LaneNormTune::at(knobs, target)),
            "add_rms_norm" => read_row_cfg!(AddRmsTune::at(knobs, target)),
            "pair_rms_concat" => read_row_cfg!(PairRmsTune::at(knobs, target)),
            "layer_norm" => read_row_cfg!(LayerNormTune::at(knobs, target)),
            _ => panic!("no row knob table for {kernel}"),
        }
    }

    pub(crate) fn warps(self, width: usize) -> u32 {
        if width >= self.wide_warps_min {
            self.wide_warps
        } else {
            self.warps
        }
    }

    pub(crate) fn use_block(self, rows: usize, width: usize) -> bool {
        (rows <= self.block_rows && width >= self.block_min)
            || (width >= self.wide_block_min && self.wide_block_rows.is_none_or(|cap| rows <= cap))
    }
}

/// Shared launch geometry and forms for row-wise RMS norm kernels.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RowBase {
    pub lanes: usize,
    pub rows: usize,
    pub width: usize,
    pub eps: f32,
    pub weighted: bool,
    pub plus_one: bool,
    pub w_groups: u32,
    pub block: bool,
    pub warps: u32,
    pub cache_trips: u32,
    pub ahead: u32,
    pub w_form: &'static dyn Stored,
    pub out_form: &'static dyn Stored,
}

impl RowBase {
    pub(crate) fn spec(self, x_form: &'static dyn Stored) -> lane_norm::RowSpec {
        lane_norm::RowSpec::base(
            self.lanes,
            self.width,
            self.block,
            self.warps,
            self.cache_trips,
            self.ahead,
            x_form,
            self.w_form,
            self.out_form,
            self.weighted,
        )
    }

    pub(crate) fn tag(self) -> String {
        let tag = lane_norm::row_tag(
            self.width,
            self.block,
            self.warps,
            self.cache_trips,
            self.ahead,
            self.lanes,
        );
        if self.w_groups > 1 {
            format!("{tag}_g{}", self.w_groups)
        } else {
            tag
        }
    }
}

/// Peels an unshared `Reshape -> Slice` per row.
pub(crate) fn peel_row_slice(
    tree: &Tree,
    mut t: T,
    rows: usize,
    width: usize,
    form: &dyn Stored,
) -> Option<(T, usize, usize)> {
    while !tree.root(t) && matches!(tree.node(t).term, Term::Op(Op::View(View::Reshape(_)))) {
        t = tree.node(t).args[0];
    }
    if tree.root(t) {
        return None;
    }
    let Term::Op(Op::View(View::Slice { axis, start, .. })) = &tree.node(t).term else {
        return None;
    };
    let a = *axis as usize;
    if tree.node(t).shape.get(a).copied() != Some(1) {
        return None;
    }
    let q = tree.eval(start)? as usize;
    let src_id = tree.node(t).args[0];
    let src = tree.node(src_id);
    if plain(src.form).name() != form.name() {
        return None;
    }
    let outer: usize = src.shape[..a].iter().product();
    let q_cnt = src.shape[a];
    let inner: usize = src.shape[a + 1..].iter().product();
    if outer != rows || inner != width || q_cnt <= 1 || q >= q_cnt {
        return None;
    }
    Some((src_id, q_cnt * width, q * width))
}
