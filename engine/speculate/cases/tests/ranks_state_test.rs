//! Ranked recurrent state and PLE replay parity tests.

#[test]
fn ranks_replay_snaps() {
    tessera_speculate_cases::testing::ranks_state::ranks_replay_snaps();
}

#[test]
fn ranks_ernie_warm_replay() {
    tessera_speculate_cases::testing::ranks_state::ranks_ernie_warm_replay();
}
