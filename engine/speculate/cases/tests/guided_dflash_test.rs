//! Guided `BatchDFlash` parity tests.

#[test]
fn batch_dflash_guided() {
    tessera_speculate_cases::testing::guided::batch_dflash_guided();
}

#[test]
fn stateful_guided_dflash() {
    tessera_speculate_cases::testing::guided::stateful_guided_dflash();
}

#[test]
fn unguided_host_penalties() {
    tessera_speculate_cases::testing::guided::unguided_host_penalties();
}

#[test]
fn ranked_guided_dflash() {
    tessera_speculate_cases::testing::guided::ranked_guided_dflash();
}

#[test]
fn ranked_guided_mtp() {
    tessera_speculate_cases::testing::guided::ranked_guided_mtp();
}

/// Verifies bounded-KV solo DFlash parity across compactions.
#[test]
fn bounded_dflash_parity() {
    let run = tessera_speculate_cases::testing::guided::bounded_dflash_parity;
    run();
}

#[test]
fn guided_head_ranks() {
    tessera_speculate_cases::testing::guided_head::guided_head_ranks();
    tessera_speculate_cases::testing::guided_head::guided_head_cuda();
}
