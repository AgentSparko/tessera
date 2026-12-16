use crate::Error;
use crate::slice::{SliceOut, layer_tag, next_slice, plan_slices, start_slice, validate_spans};
use crate::testing::{host, layered_plan, lockstep, slice_parity, step};
use tessera_lower::{KernelRef, Output, Plan, Slot, Step};
use tessera_mem::Tensor;

fn mk_step(k: KernelRef, site: &str, reads: Vec<Slot>, write: Slot) -> Step {
    let site = Some(site.into());
    Step {
        site,
        ..step(k, reads, write)
    }
}

#[test]
fn cuts_hit_layers() {
    assert_eq!(layer_tag(Some("layer.0:model.w@n4")), Some("layer.0"));
    assert_eq!(layer_tag(Some("layer.12.attn@n9")), Some("layer.12"));
    assert_eq!(layer_tag(Some("embed:tok@n0")), None);
    let cuts = plan_slices(&layered_plan(6, 4, 0.5), 3).expect("cuts");
    assert_eq!(cuts.len(), 2);
    assert!(plan_slices(&layered_plan(6, 4, 0.5), usize::MAX / 2 + 1).is_none());
    // SSA layer_live spans take precedence over fallback analysis.
    let mut ssa = layered_plan(6, 4, 0.5);
    ssa.layer_live = vec![
        (4, vec![(0, 0, 16), (1, 0, 16)]),
        (8, vec![(0, 0, 16), (1, 0, 16)]),
    ];
    assert_eq!(
        plan_slices(&ssa, 3).unwrap()[0].spans,
        vec![(0, 0, 16), (1, 0, 16)]
    );
    for cut in &cuts {
        assert_eq!(cut.step % 2, 0);
        assert!(cut.spans.iter().map(|s| s.2).sum::<usize>() >= 32);
    }
    // Single-layer plans return None from plan_slices.
    let mut single = layered_plan(4, 4, 0.5);
    for (i, s) in single.steps.iter_mut().enumerate() {
        s.site = Some(format!("layer.0:w{i}@n{i}"));
    }
    assert!(plan_slices(&single, 3).is_none());
}

#[test]
fn cpu_slice_parity() {
    let (plan, other) = (layered_plan(6, 16, 0.75), layered_plan(2, 16, -2.5));
    let inp = Tensor::f32(vec![16], (0..16).map(|i| (i as f32) * 0.25 + 1.0).collect());
    let alt = Tensor::f32(vec![16], (0..16).map(|i| -10.0 - i as f32).collect());
    let (mut runner, mut st, inter) = slice_parity(&plan, &other, (&inp, &alt), 3);
    assert_eq!(inter, 2);
    assert!(next_slice(&mut *runner, &mut st, false).is_err());
}

#[test]
fn slice_guards() {
    let (settings, plan, other) = (host(), layered_plan(6, 8, 0.5), layered_plan(2, 8, -1.0));
    let inp = Tensor::f32(vec![8], (0..8).map(|i| i as f32 + 1.0).collect());
    let mut runner = lockstep(plan.clone(), &settings).unwrap();
    runner.feed(&[inp.view()]).unwrap();
    let outs: Vec<Slot> = plan.outputs.iter().map(|o| o.slot).collect();
    let SliceOut::Pending(mut st) = start_slice(&mut *runner, Vec::new(), outs.clone(), 3).unwrap()
    else {
        panic!("expected pending");
    };
    // Wrong active plan fails before touching stash.
    runner.replan(&other).unwrap();
    assert!(matches!(
        next_slice(&mut *runner, &mut st, true),
        Err(Error::Sizing)
    ));
    runner.replan(st.plan()).unwrap();
    assert!(next_slice(&mut *runner, &mut st, true).unwrap().is_some());
    // Cleared stash and OOB spans fail cleanly.
    let SliceOut::Pending(mut st2) = start_slice(&mut *runner, Vec::new(), outs, 3).unwrap() else {
        panic!("expected pending");
    };
    runner.clear_stash();
    assert!(matches!(
        next_slice(&mut *runner, &mut st2, true),
        Err(Error::Sizing)
    ));
    assert!(matches!(
        validate_spans(&[32], &[(0, 24, 16)]),
        Err(Error::Sizing)
    ));
    assert!(matches!(
        runner.stash_spans(&[(0, 9999, 4)]),
        Err(Error::Sizing)
    ));
}

#[test]
fn partial_alias_live() {
    let k = layered_plan(2, 8, 0.5).steps[0].kernel.clone();
    let (full, lo, out) = (Slot::floats(1, 8), Slot::floats(1, 4), Slot::floats(2, 4));
    let mut hi = Slot::floats(1, 4);
    hi.offset = 16;
    let plan = Plan {
        id: Plan::fresh(),
        buffers: vec![32, 32, 16],
        inputs: vec![Slot::floats(0, 8)],
        outputs: vec![Output {
            slot: out,
            shape: vec![4],
        }],
        steps: vec![
            mk_step(k.clone(), "layer.0@n0", vec![Slot::floats(0, 8)], full),
            mk_step(k.clone(), "layer.0@n1", vec![full], lo),
            mk_step(k.clone(), "layer.1@n2", vec![Slot::floats(0, 4)], full),
            mk_step(k, "layer.1@n3", vec![hi], out),
        ],
        ..Plan::default()
    };
    let cuts = plan_slices(&plan, 2).expect("cut at layer.1");
    assert_eq!(cuts[0].step, 2);
    // Upper half of buffer 1 stays live across cut.
    assert!(cuts[0].spans.contains(&(1, 16, 16)));
}
