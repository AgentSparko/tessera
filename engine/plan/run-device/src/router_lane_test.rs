//! The MoE router lane: lowering, lifetimes and waits.

use crate::lanes::LaneSync;
use crate::lanes_test::{StubCommit, peek, val};
use tessera_lower::{Home, Keeping, KernelRef, Op, Plan, Selected, Val, assign_side};
use tessera_steps::hazard::overlaps;

/// One MoE layer: norm, router, route, shared, align, MoE, add.
fn moe_layer() -> Selected {
    let vals = |v: &[u32]| -> Vec<Val> { v.iter().map(|&v| Val(v)).collect() };
    let op = |name, r: &[u32], w, also: &[u32]| Op {
        kernel: KernelRef::new(StubCommit {
            name,
            keeping: Keeping::Stores,
            no_spare: false,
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
            op("norm", &[0], 1, &[2]),
            op("router", &[2], 3, &[]),
            op("cuda_moe_route", &[3], 4, &[5]),
            op("shared", &[1], 6, &[]),
            op("align", &[5], 7, &[]),
            op("moe", &[1, 7, 4], 8, &[]),
            op("add", &[6, 8], 9, &[]),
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
    assert_eq!(lanes(&off), [0; 7]);
    // Without extension, shared reuses the dead router input slot.
    assert!(overlaps(off.steps[1].reads[0], off.steps[3].write));
    let plan = assign_side(&s, &order, true);
    assert_eq!(lanes(&plan), [0, 3, 3, 0, 0, 0, 0]);
    // The shared step keeps clear of the side buffers.
    let (w, st) = (plan.steps[3].write, &plan.steps);
    let side = [st[1].reads[0], st[1].write, st[2].write];
    assert!(side.iter().all(|&r| !overlaps(r, w)));
    // Waits: router on norm, picks reader on route.
    let sync = LaneSync::plan(&plan.steps, false);
    assert_eq!(sync.waits[1], vec![sync.records[0].unwrap()]);
    assert_eq!(sync.waits[3..5], [vec![], vec![sync.records[2].unwrap()]]);
}

#[test]
fn plain_add_checks() {
    use crate::device::fuse_ar::check_narrow_step;
    use crate::device::split_ar::check_plain_add_with;
    use tessera_lower::form::{BF16_FORM, F32_FORM};
    use tessera_lower::kernels::{AllReduce, Map, MapStage, ReduceScatter};
    use tessera_lower::{Output, Slot, Step};
    use tessera_mem::DType;

    let slot = |b, n, bf| Slot {
        form: if bf { BF16_FORM } else { F32_FORM },
        ..Slot::floats(b, n)
    };
    let mk_s = |kernel, reads, write| Step {
        kernel,
        rule: "t",
        site: None,
        reads,
        write,
        also: vec![],
        covers: vec![],
        zone: 0,
        lane: 0,
        table: None,
        index_table: None,
    };
    let mk_add = |a: Slot, b: Slot, d: Slot, st| {
        mk_s(
            KernelRef::new(Map(
                vec![st],
                vec![None],
                vec![a.form, b.form],
                d.form,
                true,
            )),
            vec![a, b],
            d,
        )
    };
    let mk_p = |steps, out: Option<Slot>, ranks| Plan {
        steps,
        outputs: out
            .map(|s| Output {
                slot: s,
                shape: vec![s.len],
            })
            .into_iter()
            .collect(),
        ranks,
        ..Plan::default()
    };
    let addr = |s: Slot| (s.buffer as u64 + 1) * 1000;
    let (ai, ao, re, ou) = (
        slot(0, 7168, true),
        slot(1, 7168, true),
        slot(2, 7168, true),
        slot(3, 7168, true),
    );
    let ar = mk_s(
        KernelRef::new(AllReduce {
            len: 7168,
            wire: DType::Bf16,
            bf16: true,
        }),
        vec![ai],
        ao,
    );
    let p4 = mk_p(vec![ar.clone(), mk_add(re, ao, ou, MapStage::Add)], None, 4);
    let g = check_plain_add_with(&p4, &p4.steps[0], (ao, false), 1, false, addr).unwrap();
    assert_eq!(
        (g.weight, g.save, g.rows, g.width, g.from, g.resid, g.out),
        (0, None, 28, 256, 1000, 3000, 4000)
    );
    let p6 = mk_p(vec![ar.clone(), mk_add(re, ao, ou, MapStage::Add)], None, 6);
    assert_eq!(
        check_plain_add_with(&p6, &p6.steps[0], (ao, false), 1, false, addr)
            .unwrap()
            .width,
        7168
    );
    let ip = mk_p(vec![ar.clone(), mk_add(re, ao, re, MapStage::Add)], None, 4);
    assert_eq!(
        check_plain_add_with(&ip, &ip.steps[0], (ao, false), 1, false, addr)
            .unwrap()
            .out,
        3000
    );
    for bad in [
        mk_p(vec![ar.clone(), mk_add(re, ao, ai, MapStage::Add)], None, 4),
        mk_p(
            vec![ar.clone(), mk_add(re, ao, ou, MapStage::Add)],
            Some(ao),
            4,
        ),
        mk_p(vec![ar, mk_add(re, ao, ou, MapStage::Mul)], None, 4),
    ] {
        assert!(check_plain_add_with(&bad, &bad.steps[0], (ao, false), 1, false, addr).is_none());
    }
    let n = 128 * 7168;
    let (ri, rf, nb, rr, ro) = (
        slot(0, n * 4, false),
        slot(1, n, false),
        slot(2, n, true),
        slot(3, n, true),
        slot(4, n, true),
    );
    let rs = mk_s(
        KernelRef::new(ReduceScatter {
            start: 0,
            total: n * 4,
            wire: DType::Fp8,
            bf16: false,
        }),
        vec![ri],
        rf,
    );
    let nar_s = mk_s(
        KernelRef::new(StubCommit {
            name: "narrow",
            keeping: Keeping::Stores,
            no_spare: false,
        }),
        vec![rf],
        nb,
    );
    let rp = mk_p(vec![rs, nar_s, mk_add(rr, nb, ro, MapStage::Add)], None, 4);
    let nar = check_narrow_step(&rp, &rp.steps[0], 1).unwrap();
    let rg = check_plain_add_with(&rp, &rp.steps[0], (nar, true), 2, true, addr).unwrap();
    assert_eq!(
        (rg.weight, rg.rows, rg.width, rg.ar_round_bf16, rg.io_bf16),
        (0, 128, 7168, true, false)
    );
}
