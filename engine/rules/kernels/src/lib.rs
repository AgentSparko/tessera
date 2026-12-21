//! Kernels and their lowering rules. Linking this crate registers them.

tessera_automod::dir!(
    "src",
    private,
    skip = [
        "argmax",
        "attn_res",
        "batched",
        "gate",
        "gate_down",
        "gate_mm",
        "gate_norm",
        "mean",
        "neighbours",
        "rope",
        "route",
        "ssm"
    ]
);
pub mod argmax;
pub mod attn_res;
pub mod batched;
pub mod gate;
pub mod gate_down;
pub mod gate_mm;
pub mod gate_norm;
pub mod mean;
pub mod neighbours;
pub mod rope;
pub mod route;
pub mod ssm;

pub use hadamard::{BLOCK, spin, spin_inline, spin_pair, spin_pair_inline};
pub use norm::rms_norm::RmsNorm;

use tessera_lower::form::{Load as Stored, plain, plan_entry, writable};
pub(crate) use tessera_lower::plan_target;
use tessera_lower::{Load, Ops};

/// Coerces input and output forms to supported plain/writable float forms.
pub(crate) fn io_pair(
    in_form: &'static dyn Stored,
    out_form: &'static dyn Stored,
) -> (&'static dyn Stored, &'static dyn Stored) {
    (plain(in_form), writable(out_form))
}

/// Unique entry name for a kernel specialized on `(in_form, out_form)`.
pub(crate) fn io_name(base: &str, in_form: &dyn Stored, out_form: &dyn Stored) -> String {
    plan_entry(base, &[in_form.name(), out_form.name()])
}

/// Elements one wide load brings a lane.
pub(crate) const WIDE: u32 = 4;

/// Trips unrolled, so a lane keeps several loads in flight.
pub(crate) const AHEAD: u32 = 4;

/// A SIMD group per row. It reads each row twice.
pub(crate) fn per_lane_row(
    rows: usize,
    width: usize,
    lanes: usize,
    trip: Ops,
    shared: f64,
) -> Load {
    let all = 4.0 * (rows * width) as f64;
    Load {
        threads: rows * lanes,
        group: 256,
        trips: width.div_ceil(lanes * WIDE as usize) as f64,
        trip,
        reads: vec![2.0 * all, shared],
        written: all,
        flight: (4 * WIDE * AHEAD) as f64,
        ..Load::default()
    }
}

/// One thread per row of `width`, reading each row twice.
pub(crate) fn per_row(rows: usize, width: usize, trip: Ops, shared: f64) -> Load {
    let all = 4.0 * (rows * width) as f64;
    Load {
        threads: rows,
        group: 256,
        trips: width as f64,
        trip,
        reads: vec![2.0 * all, shared],
        written: all,
        flight: 4.0,
        ..Load::default()
    }
}
