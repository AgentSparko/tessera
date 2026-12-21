//! The MoE router lane: lowering, lifetimes and waits.

use crate::lanes::LaneSync;
use crate::lanes_test::{StubCommit, peek, val};
use tessera_lower::{Home, Keeping, KernelRef, Op, Plan, Selected, Val, assign_side};
use tessera_steps::hazard::overlaps;

/// One MoE layer: norm, router, route, shared, align, MoE, add.
fn moe_layer() -> Selected {
    let vals = |v: &[u32]| -> Vec<Val> { v.iter().map(|&v| Val(v)).collect() };
    let op = |name, side_route, r: &[u32], w, also: &[u32]| Op {
        kernel: KernelRef::new(StubCommit {
            name,
            keeping: Keeping::Stores,
            no_spare: false,
            side_route,
        }),
        also: vals(also),
        ..peek(name, false, vals(r), Val(w))
    };
    // Router input and shared output stay wider than route temporaries.
    let mut values = [vec![val(16, Home::Input(0))], vec![val(16, Home::Temp); 9]].concat();
    (values[2], values[6]) = (val(256, Home::Temp), val(128, Home::Temp));
    Selected {
        values,
        ops: vec![
            op("norm", false, &[0], 1, &[2]),
            op("router", false, &[2], 3, &[]),
            op("ds41_route", true, &[3], 4, &[5]),
            op("shared", false, &[1], 6, &[]),
            op("align", false, &[5], 7, &[]),
            op("moe", false, &[1, 7, 4], 8, &[]),
            op("add", false, &[6, 8], 9, &[]),
        ],
        inputs: vec![Val(0)],
        outputs: vec![(Val(9), vec![16])],
        ..Selected::default()
    }
}

#[test]
fn router_lane_waits() {
    let (s, order) = (moe_layer(), [0, 1, 2, 3, 4, 5, 6]);
    let lanes = |p: &Plan| -> Vec<u8> { p.steps.iter().map(|st| st.lane).collect() };
    let off = assign_side(&s, &order, false);
    let plan = assign_side(&s, &order, true);
    assert!(lanes(&off) == [0; 7] && lanes(&plan) == [0, 3, 3, 0, 0, 0, 0]);
    // Without extension, shared reuses the dead router input slot.
    assert!(overlaps(off.steps[1].reads[0], off.steps[3].write));
    // The shared step keeps clear of the side buffers.
    let (w, st) = (plan.steps[3].write, &plan.steps);
    let side = [st[1].reads[0], st[1].write, st[2].write];
    assert!(side.iter().all(|&r| !overlaps(r, w)));
    // Waits: router on norm, picks reader on route.
    let sync = LaneSync::plan(&plan.steps, false);
    assert_eq!(sync.waits[1], vec![sync.records[0].unwrap()]);
    assert_eq!(sync.waits[3..5], [vec![], vec![sync.records[2].unwrap()]]);
}
