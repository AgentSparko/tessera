//! Ranked recurrent state, PLE, and host-tier KV replay tests.

#[test]
fn ranks_replay_snaps() {
    tessera_speculate_cases::testing::ranks_state::ranks_replay_snaps();
}

#[test]
fn ranks_replay_ple() {
    tessera_speculate_cases::testing::ranks_state::ranks_replay_ple();
}

#[test]
fn ranks_replay_paged() {
    tessera_speculate_cases::testing::ranks_state::ranks_replay_paged();
}

#[test]
fn tp_host_kv_replay() {
    use tessera_speculate_cases::testing::tp_host_kv::run_all;
    run_all();
}

#[test]
fn ranks_ernie_warm_replay() {
    tessera_speculate_cases::testing::ranks_state::ranks_ernie_warm_replay();
}
