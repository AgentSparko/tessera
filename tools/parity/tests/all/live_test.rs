use tessera_engine::qwen35;
use tessera_engine::testing::{host_settings, open_engine, toy_decoder};
use tessera_parity::live_sequences;
use tessera_testkit::{Noise, weights};

#[test]
fn dense_matches_fresh() {
    let (g, w) = toy_decoder(2, 48, 31);
    live_sequences(&|r| open_engine(&g, &w, 48, r, &host_settings()), 32);
}

#[test]
fn recurrent_matches_fresh() {
    let mut c = qwen35::small();
    (c.stack.max_seqs, c.stack.max_context) = (2, 48);
    let g = qwen35::stepper(&c);
    let w = weights(&g, &mut Noise(43));
    live_sequences(&|r| open_engine(&g, &w, 48, r, &host_settings()), 64);
}
