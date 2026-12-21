//! Packs values into arenas with the lowering copy kernel.

use crate::form::Load;
use crate::kernels::Map;
use crate::module::Target;
use crate::select::Selected;
use crate::{KernelRef, Knobs, Plan};
use tessera_steps::assign::{self as packing, Packing};

fn copy(from: &'static dyn Load, to: &'static dyn Load) -> KernelRef {
    KernelRef::new(Map::copy(from, to))
}

/// Buffers and steps for `s`, its ops in `order`.
pub fn assign(s: &Selected, order: &[usize]) -> Plan {
    packing::assign(s, order, Packing::default(), copy)
}

/// Buffers and steps, the MoE router aside when `side`.
pub fn assign_side(s: &Selected, order: &[usize], side: bool) -> Plan {
    let how = Packing {
        side,
        ..Packing::default()
    };
    packing::assign(s, order, how, copy)
}

/// Buffers and steps, deferring scratch reuse across wave steps.
pub fn assign_waves(s: &Selected, order: &[usize]) -> Plan {
    let how = Packing {
        waves: true,
        ..Packing::default()
    };
    packing::assign(s, order, how, copy)
}

/// Buffers and steps, splitting arenas above `max_buf`.
pub(crate) fn assign_capped(
    s: &Selected,
    order: &[usize],
    waves: bool,
    side: bool,
    max_buf: Option<u64>,
) -> Plan {
    let how = Packing {
        waves,
        side,
        max_buf,
    };
    packing::assign(s, order, how, copy)
}

/// Runs ready ops in concurrent waves with low growth.
pub fn schedule_waves(s: &Selected) -> Vec<usize> {
    tessera_steps::schedule_waves(s, copy)
}

crate::knob_table! {
    kernel "lanes" as LaneKnobs;
    // 1 moves the router beside compute. Unset: rows 1, sm_121.
    router, knob 0..=1, unset;
}

/// Whether `rows` plans on `chip` move the router aside.
pub fn router_side(knobs: &Knobs, chip: &str, rows: u64) -> bool {
    let tune = LaneKnobs::at(knobs, Target { rows, chip });
    tune.router()
        .map_or(rows == 1 && chip == "sm_121", |on| on == 1)
}
