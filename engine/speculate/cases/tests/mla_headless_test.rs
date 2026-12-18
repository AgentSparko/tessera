//! Headless host-embed MLA MTP speculative decoding parity (TP=2).

use tessera_engine::comm::Sockets;
use tessera_engine::testing::{
    collect_ids, float_weights, gen_ids, host_settings, loopback_links, open_ranked_target,
    open_target, req, two_place,
};
use tessera_engine::{Engine, Event, PleConfig, PleStore, Reason, Recipe};
use tessera_graph::Graph;
use tessera_interp::Tensor;
use tessera_models::{mla, mtp};
use tessera_speculate::{BatchMtp, Drafter, MtpDrafter, MtpSpeculate};
use tessera_speculate_cases::testing::{
    asks, greedy_answers, mla_cfg, open_mtp, ple_file, run_all, spec_events, stored,
};
use tessera_testkit::{Noise, Scratch, weights};

/// Host-embed MLA graphs, base weights and PLE.
fn headless(seqs: u64, seed: u64, dir: &Scratch) -> ([Graph; 3], Vec<Tensor>, PleConfig) {
    let mut cfg = mla_cfg(true, 64);
    (cfg.stack.vocab, cfg.stack.max_seqs) = (128, seqs);
    let base_g = mla::stepper::<mla::Moe>(&cfg);
    let host_g = mla::stepper_host_embed::<mla::Moe>(&cfg);
    let mtp_g = mtp::headless_host_embed::<mla::Moe>(&mtp::config(&cfg, true));
    let base_t = weights(&base_g, &mut Noise(seed));
    let (vocab, hidden) = (cfg.stack.vocab as usize, cfg.stack.hidden as usize);
    let ple = ple_file(dir, base_t[0].floats().unwrap(), vocab, hidden);
    ([base_g, host_g, mtp_g], base_t, ple)
}

/// One rank of the TP=2 host-embed pair on `links`.
fn ranked_pair(
    [base_g, host_g, mtp_g]: &[Graph; 3],
    ple: &PleConfig,
    links: [Sockets; 2],
) -> (Engine, MtpDrafter) {
    let ([sums, ctl], s) = (links, host_settings());
    let [ts, ms] = Drafter::share_transport(Box::new(sums));
    let bw = stored(&weights(base_g, &mut Noise(97))[1..]);
    let mut te = open_ranked_target(host_g.clone(), 24, &s, two_place(true), (ts, ctl), &bw);
    te.set_ple(PleStore::open(ple.clone()).unwrap());
    let at = (&Recipe::default(), &s);
    let mut dr = MtpDrafter::open_ranked(mtp_g.clone(), 24, at, two_place(true), ms).unwrap();
    dr.load(&float_weights(mtp_g, 101)).unwrap();
    (te, dr)
}

#[test]
fn headless_ple_tp_matches() {
    let dir = Scratch::new("mla-ple-tp");
    let (graphs, base_t, ple) = headless(2, 97, &dir);
    let mut baseline = open_target(&graphs[0], &base_t, 24, &host_settings());
    let prompts: &[(&[u32], usize)] = &[(&[2, 6, 1, 9], 7), (&[4, 1, 5, 3], 7), (&[8, 3, 7], 6)];
    let expected = greedy_answers(&mut baseline, prompts);
    let [[s0, s1], [c0, c1]] = loopback_links();
    let (graphs_f, ple_f) = (graphs.clone(), ple.clone());
    let follower = std::thread::spawn(move || {
        let (mut te, mut dr) = ranked_pair(&graphs_f, &ple_f, [s1, c1]);
        BatchMtp::new(&mut te, &mut dr, 2)
            .unwrap()
            .with_prefill_chunk(3)
            .follow()
            .unwrap();
    });
    let (mut target, mut drafter) = ranked_pair(&graphs, &ple, [s0, c0]);
    assert!(!target.stateful(), "direct host embed must stay stateless");
    let mut batch = BatchMtp::new(&mut target, &mut drafter, 2)
        .unwrap()
        .with_prefill_chunk(3);
    let got = run_all(&mut batch, asks(prompts));
    drop(batch);
    target.dismiss().unwrap();
    follower.join().unwrap();
    for (evs, want) in got.iter().zip(&expected) {
        assert_eq!(&collect_ids(evs), want);
        assert_eq!(evs.last(), Some(&Event::Done(Reason::Length)));
    }
}

#[test]
fn solo_headless_ple() {
    let dir = Scratch::new("mla-ple-solo");
    let ([base_g, host_g, mtp_g], base_t, ple) = headless(1, 71, &dir);
    let mtp_t = weights(&mtp_g, &mut Noise(73));
    let settings = host_settings();
    let mut baseline = open_target(&base_g, &base_t, 24, &settings);
    let mut target = open_target(&host_g, &base_t[1..], 24, &settings);
    target.set_ple(PleStore::open(ple).unwrap());
    assert!(!target.stateful(), "direct host embed must stay stateless");
    let mut drafter = open_mtp(&mtp_g, &mtp_t, 24, &settings);
    let prompt = [3u32, 9, 4, 11];
    let mut sp = MtpSpeculate::new(&mut target, &mut drafter, 2)
        .unwrap()
        .with_prefill_chunk(2);
    let (got, _) = spec_events(|e| sp.generate(req(&prompt, 8), e));
    assert_eq!(collect_ids(&got), gen_ids(&mut baseline, req(&prompt, 8)));
}
