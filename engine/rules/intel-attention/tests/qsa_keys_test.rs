//! Verifies Intel Xe2 native QSA block key preparation.

use tessera_gpukit::testing;
use tessera_intel_attention::testutil as harness;

#[test]
fn prepares_whole_keys() {
    harness::prepares_whole_keys();
}

#[test]
fn prepares_ragged_keys() {
    harness::prepares_ragged_keys();
}

#[test]
fn prepares_exlr8_keys() {
    harness::prepares_exlr8_keys();
}

#[test]
fn prepares_split_mrope() {
    harness::prepares_split_mrope();
}

#[test]
fn prepares_expand_short_context() {
    harness::prepares_expand_short_context();
}

#[test]
fn emits_slm_tables() {
    harness::emits_slm_tables();
}

#[test]
fn table_port_bits() {
    harness::table_port_bits();
}

#[test]
fn runs_bf16_pinned() {
    harness::runs_bf16_pinned();
}

#[test]
fn keys_parity_whole() {
    if testing::intel_requested() {
        testing::require_gpu();
        harness::keys_parity_whole(&harness::intel_settings());
    }
}

#[test]
fn keys_parity_ragged() {
    if testing::intel_requested() {
        testing::require_gpu();
        harness::keys_parity_ragged(&harness::intel_settings());
    }
}
