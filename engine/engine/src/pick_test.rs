use crate::testing::{host_settings, open_engine, row};
use crate::{Allowed, Steps};
use tessera_graph::Role;
use tessera_lower::{Recipe, Wants};
use tessera_models::decoder::{Config, stepper};
use tessera_models::inkling2::{self, Plain};
use tessera_models::shared::Swiglu;
use tessera_testkit::{Noise, weights};
use tessera_trace::Norm;

#[test]
fn device_needs_argmax() {
    let mut g = stepper::<Norm, Swiglu>(&Config::toy(1, 16));
    assert!(Wants::top_of_logits(&g, 0));
    let ink = inkling2::stepper::<Plain>(&inkling2::Config::small());
    assert!(Wants::top_of_logits(&ink, 0));
    // Two token outputs, or two logits outputs.
    for at in [0, 1] {
        let mut two = g.clone();
        let extra = g.entries[0].outputs[at].clone();
        two.entries[0].outputs.push(extra);
        assert!(!Wants::top_of_logits(&two, 0));
    }
    // Token ids that are not the logits' argmax.
    g.entries[0].outputs[0].node = g.entries[0].outputs[1].node;
    assert!(!Wants::top_of_logits(&g, 0));
    g.entries[0].outputs.retain(|o| o.role != Role::Tokens);
    assert!(!Wants::top_of_logits(&g, 0));
}

#[test]
fn tight_budget_picks() {
    let mut c = Config::toy(2, 16);
    c.stack.steps = Steps::Scored;
    let g = stepper::<Norm, Swiglu>(&c);
    let w = weights(&g, &mut Noise(29));
    let mut engine = open_engine(&g, &w, 16, &Recipe::default(), &host_settings());
    let rows = [row(0, 3, 0), row(1, 9, 0)];
    let sets = [0, 0].map(|id| Allowed::Except(vec![id]));
    let want = engine.last_guided(&rows, &sets).unwrap();
    assert_eq!(engine.runner.base().plan.outputs.len(), 2);
    // Only the logits plan, now in place, fits the budget.
    engine.last_logits(&rows).unwrap();
    let base = engine.runner.base_mut();
    base.budget = Some(base.plan.buffers.iter().map(|&b| b as u64).sum());
    assert_eq!(engine.last_guided(&rows, &sets).unwrap(), want);
    assert_eq!(engine.runner.base().plan.outputs.len(), 1);
}
