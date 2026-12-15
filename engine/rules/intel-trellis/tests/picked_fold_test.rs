//! Fold checks: plan gating, bit parity and the gate.

use tessera_graph::Graph;
use tessera_intel_trellis::testutil as tu;
use tessera_rules as _;
use tessera_testkit::graphs::picked_trellis;

/// A batched three-bit site: four tokens, ten experts.
fn fold_graph() -> Graph {
    picked_trellis([10, 4, 640, 2560], true, true, 0)
}

macro_rules! fold_test {
    ($name:ident => $check:path) => {
        #[test]
        fn $name() {
            $check();
        }
    };
}

fold_test!(fold_k3_bits => tu::fold_k3_bits);
fold_test!(fold_k3_narrow => tu::fold_k3_narrow);
fold_test!(fold_k3_fits => tu::fold_k3_fits);

/// Knob `0` keeps the one-row entries, step for step.
#[test]
fn fold_knob_off() {
    tu::check_fold_knob_off(&fold_graph());
}

/// Knob `1` claims the batched site for the fold.
#[test]
fn fold_knob_on() {
    tu::check_fold_knob_on(&fold_graph());
}

/// The kill switch must give back the knob-off plan.
#[test]
fn fold_kill_switch() {
    tu::check_fold_kill_switch();
}

/// Child probe, spawned once with the fold kill switch set.
#[test]
fn fold_kill_probe() {
    tu::check_fold_kill_probe(&fold_graph());
}
