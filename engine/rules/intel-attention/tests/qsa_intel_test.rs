//! Verifies Intel Xe2 QSA block score and select rules.

use tessera_intel_attention::testutil as harness;

#[test]
fn qsa_intel_plan_gate() {
    harness::plan_gate();
}

#[test]
fn qsa_intel_cpu_parity() {
    let totals = harness::parity_suite();
    println!("{totals:?}");
    if totals.score_cases > 0 {
        assert!(totals.scores_compared > 0 && totals.picks_compared > 0);
    }
}

#[test]
fn qsa_intel_compile_gate() {
    harness::compile_gate();
}
