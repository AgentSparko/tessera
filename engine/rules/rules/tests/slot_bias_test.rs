//! Gate 0 duplicate-key `ln(2)` softmax invariance for `slot_bias`.

use tessera_rules as _;

#[test]
fn slot_bias_gate0() {
    tessera_rule_cases::testing::slot_bias::run_gate0();
}
