//! Sliced-plan liveness and parity tests for L2-stripped `Home::Slice` outputs.

use tessera_lower::kernels::{Map, MapStage};
use tessera_lower::{
    Home, KernelRef, Op, Plan, Selected, Slot, Val, assign, assign_waves, schedule, schedule_waves,
};
use tessera_mem::Tensor;
use tessera_run::testing::{op, slice_parity, value as fval};

fn mop(k: KernelRef, site: &str, reads: Vec<Val>, write: Val, also: Vec<Val>) -> Op {
    let (rule, site) = ("test_map", Some(site.into()));
    Op {
        rule,
        site,
        also,
        ..op(k, reads, write)
    }
}

fn covers(spans: &[(u32, usize, usize)], slot: Slot) -> bool {
    let (lo, hi) = (slot.offset, slot.offset + slot.bytes());
    spans
        .iter()
        .any(|&(b, s, n)| b == slot.buffer && s <= lo && s + n >= hi)
}

fn clobber_plan() -> Plan {
    let scale = KernelRef::new(Map::plain(vec![MapStage::Scale(-9.5)]));
    let sel = Selected {
        values: vec![
            fval(16, Home::Input(0)),
            fval(16, Home::Temp),
            fval(16, Home::Temp),
        ],
        ops: vec![
            mop(scale.clone(), "layer.0.c", vec![Val(0)], Val(1), vec![]),
            mop(scale, "layer.1.c", vec![Val(1)], Val(2), vec![]),
        ],
        inputs: vec![Val(0)],
        outputs: vec![(Val(2), vec![16])],
        ..Selected::default()
    };
    assign(&sel, &schedule(&sel))
}

fn check_slice_parity(plan: &Plan, slices: usize) {
    let inp = Tensor::f32(vec![16], (0..16).map(|i| i as f32 * 0.5 + 1.0).collect());
    let alt = Tensor::f32(vec![16], (0..16).map(|i| -100.0 - i as f32).collect());
    slice_parity(plan, &clobber_plan(), (&inp, &alt), slices);
}

#[test]
fn sliced_layer_live_parity() {
    let scale = |s| KernelRef::new(Map::plain(vec![MapStage::Scale(s)]));
    let add = || KernelRef::new(Map::plain(vec![MapStage::Add]));
    // Layer 0 writes `mid` via `Home::Slice` strips.
    let sel = Selected {
        values: vec![
            fval(16, Home::Input(0)),        // 0: inp
            fval(16, Home::Temp),            // 1: mid
            fval(8, Home::Slice(Val(0), 0)), // 2: inp[0..8]
            fval(8, Home::Slice(Val(1), 0)), // 3: mid[0..8]
            fval(8, Home::Slice(Val(0), 8)), // 4: inp[8..16]
            fval(8, Home::Slice(Val(1), 8)), // 5: mid[8..16]
            fval(16, Home::Temp),            // 6: h1
            fval(16, Home::Temp),            // 7: out
        ],
        ops: vec![
            mop(scale(2.0), "layer.0.s0", vec![Val(2)], Val(3), vec![]),
            mop(scale(2.0), "layer.0.s1", vec![Val(4)], Val(5), vec![]),
            mop(add(), "layer.1.a", vec![Val(1), Val(0)], Val(6), vec![]),
            mop(scale(0.5), "layer.2.b", vec![Val(6)], Val(7), vec![]),
        ],
        inputs: vec![Val(0)],
        outputs: vec![(Val(7), vec![16])],
        strip_edges: vec![(0, 1)],
        strip_interior: vec![false, true, false, false],
        ..Selected::default()
    };
    for plan in [
        assign(&sel, &schedule(&sel)),
        assign_waves(&sel, &schedule_waves(&sel)),
    ] {
        let (cut, spans) = &plan.layer_live[0];
        assert!(covers(spans, plan.steps[*cut].reads[0]));
        check_slice_parity(&plan, 2);
    }

    // Verify `op.also` sliced outputs are also tracked.
    let also_sel = Selected {
        values: vec![
            fval(16, Home::Input(0)),        // 0: inp
            fval(16, Home::Temp),            // 1: primary
            fval(16, Home::Temp),            // 2: extra (`also`)
            fval(8, Home::Slice(Val(0), 0)), // 3
            fval(8, Home::Slice(Val(1), 0)), // 4
            fval(8, Home::Slice(Val(2), 0)), // 5
            fval(8, Home::Slice(Val(0), 8)), // 6
            fval(8, Home::Slice(Val(1), 8)), // 7
            fval(8, Home::Slice(Val(2), 8)), // 8
            fval(16, Home::Temp),            // 9: out
        ],
        ops: vec![
            mop(scale(2.0), "layer.0.s0", vec![Val(3)], Val(4), vec![Val(5)]),
            mop(scale(2.0), "layer.0.s1", vec![Val(6)], Val(7), vec![Val(8)]),
            mop(add(), "layer.1.a", vec![Val(1), Val(2)], Val(9), vec![]),
        ],
        inputs: vec![Val(0)],
        outputs: vec![(Val(9), vec![16])],
        strip_edges: vec![(0, 1)],
        strip_interior: vec![false, true, false],
        ..Selected::default()
    };
    let aplan = assign(&also_sel, &schedule(&also_sel));
    let (acut, aspans) = &aplan.layer_live[0];
    assert!(covers(aspans, aplan.steps[*acut].reads[0]));
    assert!(covers(aspans, aplan.steps[*acut].reads[1]));
}

#[test]
fn cross_layer_strip_cuts() {
    let scale = |s| KernelRef::new(Map::plain(vec![MapStage::Scale(s)]));
    let add = || KernelRef::new(Map::plain(vec![MapStage::Add]));
    // Cross-layer strip spans `layer.0` and `layer.1`.
    let cross = Selected {
        values: vec![
            fval(16, Home::Input(0)),        // 0: inp
            fval(16, Home::Temp),            // 1: ext
            fval(8, Home::Slice(Val(0), 0)), // 2: inp[0..8]
            fval(8, Home::Temp),             // 3: t0
            fval(8, Home::Slice(Val(1), 0)), // 4: ext[0..8]
            fval(8, Home::Slice(Val(0), 8)), // 5: inp[8..16]
            fval(8, Home::Temp),             // 6: t1
            fval(8, Home::Slice(Val(1), 8)), // 7: ext[8..16]
            fval(16, Home::Temp),            // 8: h1
            fval(16, Home::Temp),            // 9: out
        ],
        ops: vec![
            mop(scale(2.0), "layer.0.s0", vec![Val(2)], Val(3), vec![]),
            mop(scale(3.0), "layer.1.s0", vec![Val(3)], Val(4), vec![]),
            mop(scale(2.0), "layer.0.s1", vec![Val(5)], Val(6), vec![]),
            mop(scale(3.0), "layer.1.s1", vec![Val(6)], Val(7), vec![]),
            mop(add(), "layer.1.post", vec![Val(1), Val(0)], Val(8), vec![]),
            mop(scale(0.5), "layer.2.end", vec![Val(8)], Val(9), vec![]),
        ],
        inputs: vec![Val(0)],
        outputs: vec![(Val(9), vec![16])],
        strip_edges: vec![(0, 1), (1, 2), (2, 3)],
        strip_interior: vec![false, true, true, true, false, false],
        ..Selected::default()
    };
    let cplan = assign(&cross, &schedule(&cross));
    let cut_steps: Vec<usize> = cplan.layer_live.iter().map(|&(s, _)| s).collect();
    assert_eq!(cut_steps, vec![4, 5]);
    assert!(covers(&cplan.layer_live[0].1, cplan.steps[4].reads[0]));
    check_slice_parity(&cplan, 2);
}
