//! 2-rank solo speculative preflight and wire-parity tests.
use super::tp_kv_grow::{
    dflash_pair, dfly_graphs, load_dfly, open_target, paged_recipe, req, vocab_of,
};
use super::tp_kv_proto::dual_graphs;
use tessera_engine::kv::Aged;
use tessera_engine::testing::{float_weights, gen_ids, host_settings, loopback_links, two_place};
use tessera_engine::{Engine, Event, Reason, Recipe, ThinkLimit, TokenSeq};
use tessera_engine_hooks::{Error, Hooks};
use tessera_models::{decoder, dflash, mla, mtp, shared::Swiglu};
use tessera_speculate::{
    CostModel, DflyDrafter, DflySpeculate, Drafter, DualSelector, DualSpeculate, MtpDrafter,
    MtpSpeculate, SpecLen, Speculate,
};
use tessera_speculate_core::adaptive::ModeTokens;
use tessera_trace::Norm;
fn spawn_dflash_follow(
    tg: tessera_graph::Graph,
    dg: tessera_graph::Graph,
    recipe: Recipe,
    settings: tessera_engine::Settings,
    s1: impl tessera_engine::comm::Transport + Send + 'static,
    c1: impl tessera_engine::comm::Transport + Send + 'static,
) -> std::thread::JoinHandle<Result<(), Error>> {
    std::thread::spawn(move || {
        let [ts, ds] = Drafter::share_transport(Box::new(s1));
        let mut te = open_target(&tg, 197, (&recipe, &settings), ts, Box::new(c1));
        let mut dr = open_ranked_dflash(&dg, 211, (&recipe, &settings), ds);
        Speculate::new(&mut te, &mut dr).unwrap().follow()
    })
}
fn open_local_dflash(
    dg: &tessera_graph::Graph,
    ctx: usize,
    seed: u64,
    (r, s): (&Recipe, &tessera_engine::Settings),
) -> Drafter {
    let mut dr = Drafter::open(dg.clone(), ctx, 4, 0, r, s).unwrap();
    dr.load(&float_weights(dg, seed)).unwrap();
    dr
}
fn spawn_local_rows(
    tg: tessera_graph::Graph,
    dg: tessera_graph::Graph,
    (t_seed, d_seed, d_ctx): (u64, u64, usize),
    (t_rec, d_rec, settings): (Recipe, Recipe, tessera_engine::Settings),
    (s1, c1): (
        impl tessera_engine::comm::Transport + Send + 'static,
        impl tessera_engine::comm::Transport + Send + 'static,
    ),
) -> std::thread::JoinHandle<bool> {
    std::thread::spawn(move || {
        let mut te = open_target(&tg, t_seed, (&t_rec, &settings), Box::new(s1), Box::new(c1));
        let mut dr = open_local_dflash(&dg, d_ctx, d_seed, (&d_rec, &settings));
        matches!(
            Speculate::new(&mut te, &mut dr).unwrap().follow(),
            Err(Error::Rows)
        )
    })
}
/// Ranked target paired with mismatched unranked local drafters rejects cleanly.
pub fn tp_local_drafter_mismatch() {
    let (_, tg, dg, dcfg) = dfly_graphs();
    let (recipe, settings) = (Recipe::default(), host_settings());
    let prompt: Vec<u32> = (0..33).map(|i| (i % 7) + 1).collect();
    let [[s0, s1], [c0, c1]] = loopback_links();
    let (tg_f, dg_f, r_f, s_f) = (tg.clone(), dg.clone(), recipe.clone(), settings.clone());
    let mask = dcfg.mask_token;
    let f = std::thread::spawn(move || {
        let mut te = open_target(&tg_f, 7, (&r_f, &s_f), Box::new(s1), Box::new(c1));
        let mut dr = DflyDrafter::open(dg_f.clone(), 32, mask, &r_f, &s_f).unwrap();
        load_dfly(&mut dr, &float_weights(&dg_f, 19));
        matches!(
            DflySpeculate::new(&mut te, &mut dr).unwrap().follow(),
            Err(Error::Rows)
        )
    });
    let mut te = open_target(&tg, 7, (&recipe, &settings), Box::new(s0), Box::new(c0));
    let mut dr = DflyDrafter::open(dg.clone(), 64, mask, &recipe, &settings).unwrap();
    load_dfly(&mut dr, &float_weights(&dg, 19));
    let lead_err = matches!(
        DflySpeculate::new(&mut te, &mut dr)
            .unwrap()
            .generate(req(&prompt, 3), &mut |_| true),
        Err(Error::Rows)
    );
    assert!(f.join().unwrap() && lead_err);
    drop((te, dr));
    // Local DFlash drafters with permuted D2T reject cleanly.
    assert_d2t_perm_rejected(false);
}
fn open_dflash_pair_rank(
    tg: &tessera_graph::Graph,
    dg: &tessera_graph::Graph,
    rs: (&Recipe, &tessera_engine::Settings),
    ranked: bool,
    s: Box<dyn tessera_engine::comm::Transport>,
    c: Box<dyn tessera_engine::comm::Transport>,
) -> (Engine, Drafter) {
    if ranked {
        let [ts, ds] = Drafter::share_transport(s);
        (
            open_target(tg, 197, rs, ts, c),
            open_ranked_dflash(dg, 211, rs, ds),
        )
    } else {
        (
            open_target(tg, 197, rs, s, c),
            open_local_dflash(dg, 64, 211, rs),
        )
    }
}
/// Checks that equal-length permuted D2T tables reject in solo preflight.
pub(super) fn assert_d2t_perm_rejected(ranked: bool) {
    let (tg, dg, _) = dflash_pair();
    let (recipe, settings) = (Recipe::default(), host_settings());
    let d2t0: Vec<u32> = (0..vocab_of(&dg)).collect();
    let mut d2t1 = d2t0.clone();
    d2t1.swap(0, 1);
    let [[s0, s1], [c0, c1]] = loopback_links();
    let (tg_f, dg_f, r_f, s_f) = (tg.clone(), dg.clone(), recipe.clone(), settings.clone());
    let f = std::thread::spawn(move || {
        let (mut te, mut dr) = open_dflash_pair_rank(
            &tg_f,
            &dg_f,
            (&r_f, &s_f),
            ranked,
            Box::new(s1),
            Box::new(c1),
        );
        dr.set_d2t(d2t1).unwrap();
        matches!(
            Speculate::new(&mut te, &mut dr).unwrap().follow(),
            Err(Error::Rows)
        )
    });
    let (mut te, mut dr) = open_dflash_pair_rank(
        &tg,
        &dg,
        (&recipe, &settings),
        ranked,
        Box::new(s0),
        Box::new(c0),
    );
    dr.set_d2t(d2t0).unwrap();
    let lead_err = matches!(
        Speculate::new(&mut te, &mut dr)
            .unwrap()
            .generate(req(&[1, 2, 3, 4], 3), &mut |_| true),
        Err(Error::Rows)
    );
    assert!(f.join().unwrap() && lead_err);
    drop((te, dr));
}
fn enable_tier_on(te: &mut Engine) {
    let p = te.lanes().unwrap().pages();
    te.lanes_mut()
        .unwrap()
        .enable_tier(p, Box::new(Aged::default()));
}
fn run_asym_tiered(tier_lead: bool) {
    let (tg, dg, _) = dflash_pair();
    let (recipe, dense, settings) = (paged_recipe(), Recipe::default(), host_settings());
    let [[s0, s1], [c0, c1]] = loopback_links();
    let (tg_f, dg_f, r_f, d_f, s_f) = (
        tg.clone(),
        dg.clone(),
        recipe.clone(),
        dense.clone(),
        settings.clone(),
    );
    let f = std::thread::spawn(move || {
        let mut te = open_target(&tg_f, 197, (&r_f, &s_f), Box::new(s1), Box::new(c1));
        if !tier_lead {
            enable_tier_on(&mut te);
        }
        let mut dr = open_local_dflash(&dg_f, 64, 211, (&d_f, &s_f));
        matches!(
            Speculate::new(&mut te, &mut dr).unwrap().follow(),
            Err(Error::Rows)
        )
    });
    let mut te = open_target(&tg, 197, (&recipe, &settings), Box::new(s0), Box::new(c0));
    if tier_lead {
        enable_tier_on(&mut te);
    }
    let mut dr = open_local_dflash(&dg, 64, 211, (&dense, &settings));
    let lead_err = matches!(
        Speculate::new(&mut te, &mut dr)
            .unwrap()
            .generate(req(&[1, 2, 3], 2), &mut |_| true),
        Err(Error::Rows)
    );
    assert!(f.join().unwrap() && lead_err);
    drop((te, dr));
}
/// Asymmetric tiered TP targets reject symmetrically without hanging.
pub fn tp_solo_asym_tiered() {
    run_asym_tiered(false);
    run_asym_tiered(true);
}
fn open_ranked_dflash(
    dg: &tessera_engine::Graph,
    seed: u64,
    rs: (&Recipe, &tessera_engine::Settings),
    ds: Box<dyn tessera_engine::comm::Transport>,
) -> Drafter {
    let mut dr =
        Drafter::open_ranked(dg.clone(), 64, 4, 0, rs, two_place(false), ds, None).unwrap();
    dr.load(&float_weights(dg, seed)).unwrap();
    dr
}
/// Dual solo broadcasts ModeTokens so follower matches probe gating.
pub fn tp_dual_mode_tokens() {
    let (tg, dg, mg) = dual_graphs(1, 1);
    let (recipe, settings) = (Recipe::default(), host_settings());
    let prompt = [1u32, 2, 3];
    let mut base = Engine::open(tg.clone(), 64, &recipe, &settings).unwrap();
    base.load(&float_weights(&tg, 37)).unwrap();
    let want = gen_ids(&mut base, req(&prompt, 6));
    let vocab = vocab_of(&tg);
    let mtoks = ModeTokens {
        tool_open: (0..vocab).collect(),
        ..ModeTokens::default()
    };
    let cheap_mtp = CostModel {
        base_ms: 0.01,
        per_row_ms: 0.01,
        draft_round_ms: 0.01,
        draft_each_ms: 0.01,
    };
    let sel_lead = DualSelector::new(
        SpecLen::fixed(1).with_cost(CostModel::dual_dflash()),
        SpecLen::fixed(2).with_cost(cheap_mtp).with_mtp_seeds(),
    )
    .with_probe(1)
    .with_mode_tokens(mtoks);
    let [[s0, s1], [c0, c1]] = loopback_links();
    let (tg_f, dg_f, mg_f, r_f, s_f) = (
        tg.clone(),
        dg.clone(),
        mg.clone(),
        recipe.clone(),
        settings.clone(),
    );
    let f = std::thread::spawn(move || {
        let [ts, ds] = Drafter::share_transport(Box::new(s1));
        let [ds, ms] = Drafter::share_transport(Box::new(ds));
        let mut te = open_target(&tg_f, 37, (&r_f, &s_f), ts, Box::new(c1));
        let mut dr = open_ranked_dflash(&dg_f, 41, (&r_f, &s_f), ds);
        let mut mt =
            MtpDrafter::open_ranked(mg_f.clone(), 64, (&r_f, &s_f), two_place(false), ms).unwrap();
        mt.load(&float_weights(&mg_f, 43)).unwrap();
        DualSpeculate::new(&mut te, &mut dr, &mut mt, 2)
            .unwrap()
            .follow()
    });
    let [ts, ds] = Drafter::share_transport(Box::new(s0));
    let [ds, ms] = Drafter::share_transport(Box::new(ds));
    let mut te = open_target(&tg, 37, (&recipe, &settings), ts, Box::new(c0));
    let mut dr = open_ranked_dflash(&dg, 41, (&recipe, &settings), ds);
    let mut mt =
        MtpDrafter::open_ranked(mg.clone(), 64, (&recipe, &settings), two_place(false), ms)
            .unwrap();
    mt.load(&float_weights(&mg, 43)).unwrap();
    let mut got = Vec::new();
    DualSpeculate::new(&mut te, &mut dr, &mut mt, 2)
        .unwrap()
        .with_selector(sel_lead)
        .generate(req(&prompt, 6), &mut |e| {
            if let Event::Token(id) = e {
                got.push(id);
            }
            true
        })
        .unwrap();
    te.dismiss().unwrap();
    f.join().unwrap().unwrap();
    assert_eq!(got, want);
}
fn run_solo_dflash_ok(
    prompt: &[u32],
    max_tokens: usize,
    cfg_spec: impl FnOnce(Speculate<'_>) -> Speculate<'_>,
) {
    let (tg, dg, _) = dflash_pair();
    let (recipe, settings) = (Recipe::default(), host_settings());
    let mut base = Engine::open(tg.clone(), 64, &recipe, &settings).unwrap();
    base.load(&float_weights(&tg, 197)).unwrap();
    let want = gen_ids(&mut base, req(prompt, max_tokens));
    let [[s0, s1], [c0, c1]] = loopback_links();
    let f = spawn_dflash_follow(
        tg.clone(),
        dg.clone(),
        recipe.clone(),
        settings.clone(),
        s1,
        c1,
    );
    let [ts, ds] = Drafter::share_transport(Box::new(s0));
    let mut te = open_target(&tg, 197, (&recipe, &settings), ts, Box::new(c0));
    let mut dr = open_ranked_dflash(&dg, 211, (&recipe, &settings), ds);
    let mut got = Vec::new();
    cfg_spec(Speculate::new(&mut te, &mut dr).unwrap())
        .generate(req(prompt, max_tokens), &mut |e| {
            if let Event::Token(id) = e {
                got.push(id);
            }
            true
        })
        .unwrap();
    te.dismiss().unwrap();
    f.join().unwrap().unwrap();
    assert_eq!(got, want);
}
/// Solo prefill chunks above u32::MAX canonicalize identically on all ranks.
pub fn tp_solo_large_chunk() {
    run_solo_dflash_ok(&[1, 2, 3], 4, |s| s.with_prefill_chunk((1usize << 32) + 1));
}
fn ttt_recipe(every: usize) -> Recipe {
    let mut r = Recipe::default();
    r.shape.parse("spec:ttt_lr=1000").unwrap();
    r.shape.parse(&format!("spec:ttt_every={every}")).unwrap();
    r
}
/// Local DFlash drafters with different `ttt_every` reject symmetrically.
pub fn tp_local_ttt_mismatch() {
    let mut t_cfg = decoder::Config::toy(1, 48);
    (t_cfg.tied, t_cfg.stack.taps) = (false, vec![1, 2]);
    let tg = decoder::stepper::<Norm, Swiglu>(&t_cfg);
    let s = &t_cfg.stack;
    let spec = crate::testing::target_spec(s.vocab, s.hidden, s.layers, false);
    let mut d_cfg = dflash::Config::toy(&spec, 4, 0, 1, 48);
    d_cfg.sample_from_anchor = true;
    d_cfg.markov = Some(dflash::MarkovConfig {
        rank: 8,
        confidence: Some(true),
    });
    let dg = dflash::stepper::<Norm>(&d_cfg);
    let (base_r, r0, r1, settings) = (
        Recipe::default(),
        ttt_recipe(1),
        ttt_recipe(2),
        host_settings(),
    );
    let [[s0, s1], [c0, c1]] = loopback_links();
    let f = spawn_local_rows(
        tg.clone(),
        dg.clone(),
        (201, 203, 48),
        (base_r.clone(), r1, settings.clone()),
        (s1, c1),
    );
    let mut te = open_target(&tg, 201, (&base_r, &settings), Box::new(s0), Box::new(c0));
    let mut dr = open_local_dflash(&dg, 48, 203, (&r0, &settings));
    let lead_err = matches!(
        Speculate::new(&mut te, &mut dr)
            .unwrap()
            .generate(req(&[1, 2, 3, 4], 3), &mut |_| true),
        Err(Error::Rows)
    );
    assert!(f.join().unwrap() && lead_err);
}
/// Local MTP headed vs headless or slot mismatches reject symmetrically.
pub fn tp_local_mtp_mismatch() {
    let mut cfg = crate::testing::mla_cfg(true, 32);
    cfg.stack.max_seqs = 2;
    let tg = mla::stepper::<mla::Moe>(&cfg);
    let m_cfg = mtp::config(&cfg, true);
    let headed = mtp::stepper::<mla::Moe>(&m_cfg);
    let headless = mtp::headless_stepper::<mla::Moe>(&m_cfg);
    let mut cfg1 = m_cfg;
    cfg1.stack.max_seqs = 1;
    let one_slot = mtp::stepper::<mla::Moe>(&cfg1);
    let (recipe, settings) = (Recipe::default(), host_settings());
    for (g0, g1) in [(headed.clone(), headless), (headed, one_slot)] {
        let [[s0, s1], [c0, c1]] = loopback_links();
        let (tg_f, r_f, s_f) = (tg.clone(), recipe.clone(), settings.clone());
        let f = std::thread::spawn(move || {
            let mut te = open_target(&tg_f, 53, (&r_f, &s_f), Box::new(s1), Box::new(c1));
            let mut dr = MtpDrafter::open(g1.clone(), 32, &r_f, &s_f).unwrap();
            dr.load(&float_weights(&g1, 59)).unwrap();
            matches!(
                MtpSpeculate::new(&mut te, &mut dr, 1).unwrap().follow(),
                Err(Error::Rows)
            )
        });
        let mut te = open_target(&tg, 53, (&recipe, &settings), Box::new(s0), Box::new(c0));
        let mut dr = MtpDrafter::open(g0.clone(), 32, &recipe, &settings).unwrap();
        dr.load(&float_weights(&g0, 59)).unwrap();
        let lead_err = matches!(
            MtpSpeculate::new(&mut te, &mut dr, 1)
                .unwrap()
                .generate(req(&[1, 2, 3, 4], 3), &mut |_| true),
            Err(Error::Rows)
        );
        assert!(f.join().unwrap() && lead_err);
    }
}
/// Asymmetric ranked pairing failures defer past `::new` and reject together.
pub fn tp_solo_bad_taps() {
    let (tg, dg, _) = dflash_pair();
    let mut untap = decoder::Config::toy(1, 64);
    untap.tied = false;
    let tg_bad = decoder::stepper::<Norm, Swiglu>(&untap);
    let (recipe, settings) = (Recipe::default(), host_settings());
    let [[s0, s1], [c0, c1]] = loopback_links();
    let f = spawn_local_rows(
        tg_bad,
        dg.clone(),
        (197, 211, 64),
        (recipe.clone(), recipe.clone(), settings.clone()),
        (s1, c1),
    );
    let mut te = open_target(&tg, 197, (&recipe, &settings), Box::new(s0), Box::new(c0));
    let mut dr = open_local_dflash(&dg, 64, 211, (&recipe, &settings));
    let lead_err = matches!(
        Speculate::new(&mut te, &mut dr)
            .unwrap()
            .generate(req(&[1, 2, 3], 3), &mut |_| true),
        Err(Error::Rows)
    );
    assert!(f.join().unwrap() && lead_err);
}
/// Bad think markers reject locally without hanging followers or panicking.
pub fn tp_solo_bad_markers() {
    let (tg, dg, _) = dflash_pair();
    let (recipe, settings) = (Recipe::default(), host_settings());
    let prompt = [1u32, 2, 3];
    let mut base = Engine::open(tg.clone(), 64, &recipe, &settings).unwrap();
    base.load(&float_weights(&tg, 197)).unwrap();
    let mk_req = || {
        let mut r = req(&prompt, 4);
        r.sampling.top_k = usize::MAX;
        r
    };
    let want = gen_ids(&mut base, mk_req());
    let [[s0, s1], [c0, c1]] = loopback_links();
    let f = spawn_dflash_follow(
        tg.clone(),
        dg.clone(),
        recipe.clone(),
        settings.clone(),
        s1,
        c1,
    );
    let [ts, ds] = Drafter::share_transport(Box::new(s0));
    let mut te = open_target(&tg, 197, (&recipe, &settings), ts, Box::new(c0));
    let mut dr = open_ranked_dflash(&dg, 211, (&recipe, &settings), ds);
    let mut spec = Speculate::new(&mut te, &mut dr).unwrap();
    for bad_len in [0u8, 5u8] {
        let mut bad = req(&prompt, 4);
        bad.think = Some(ThinkLimit {
            open: TokenSeq {
                ids: [1, 2, 3, 4],
                len: bad_len,
            },
            close: TokenSeq::from_slice(&[2]).unwrap(),
            budget: 4,
            inside: false,
        });
        let mut evs = Vec::new();
        spec.generate(bad, &mut |e| {
            evs.push(e);
            true
        })
        .unwrap();
        assert_eq!(evs, vec![Event::Done(Reason::Guide)]);
    }
    let mut got = Vec::new();
    spec.generate(mk_req(), &mut |e| {
        if let Event::Token(id) = e {
            got.push(id);
        }
        true
    })
    .unwrap();
    drop(spec);
    te.dismiss().unwrap();
    f.join().unwrap().unwrap();
    assert_eq!(got, want);
}
/// One-sided local DFlash `OverBudget` votes on target sums before verify.
pub fn tp_local_dflash_overbudget() {
    let (tg, dg, _) = dflash_pair();
    let (recipe, settings) = (Recipe::default(), host_settings());
    let [[s0, s1], [c0, c1]] = loopback_links();
    let (tg_f, dg_f, r_f, s_f) = (tg.clone(), dg.clone(), recipe.clone(), settings.clone());
    let f = std::thread::spawn(move || {
        let mut te = open_target(&tg_f, 197, (&r_f, &s_f), Box::new(s1), Box::new(c1));
        let mut dr = open_local_dflash(&dg_f, 64, 211, (&r_f, &s_f));
        dr.runner_mut().base_mut().budget = Some(1);
        matches!(
            Speculate::new(&mut te, &mut dr).unwrap().follow(),
            Err(Error::Run(tessera_run::Error::OverBudget { .. }))
        )
    });
    let mut te = open_target(&tg, 197, (&recipe, &settings), Box::new(s0), Box::new(c0));
    let mut dr = open_local_dflash(&dg, 64, 211, (&recipe, &settings));
    let lead_err = matches!(
        Speculate::new(&mut te, &mut dr)
            .unwrap()
            .generate(req(&[1, 2, 3, 4], 4), &mut |_| true),
        Err(Error::Run(tessera_run::Error::OverBudget { .. }))
    );
    assert!(f.join().unwrap() && lead_err);
}
/// Target missing `Role::Logits` on one rank rejects preflight together.
pub fn tp_solo_vocab_mismatch() {
    let (tg, dg, _) = dflash_pair();
    let mut tg_no_log = tg.clone();
    for entry in &mut tg_no_log.entries {
        entry
            .outputs
            .retain(|o| o.role != tessera_graph::Role::Logits);
    }
    let (recipe, settings) = (Recipe::default(), host_settings());
    let [[s0, s1], [c0, c1]] = loopback_links();
    let f = spawn_local_rows(
        tg_no_log,
        dg.clone(),
        (197, 211, 64),
        (recipe.clone(), recipe.clone(), settings.clone()),
        (s1, c1),
    );
    let mut te = open_target(&tg, 197, (&recipe, &settings), Box::new(s0), Box::new(c0));
    let mut dr = open_local_dflash(&dg, 64, 211, (&recipe, &settings));
    let mut r = req(&[1], 3);
    r.logprobs = Some(2);
    let lead_err = matches!(
        Speculate::new(&mut te, &mut dr)
            .unwrap()
            .generate(r, &mut |_| true),
        Err(Error::Rows)
    );
    assert!(f.join().unwrap() && lead_err);
}
/// Local drafters producing different proposals fail together before verify.
pub fn tp_local_proposal_diverge() {
    let (tg, dg, _) = dflash_pair();
    let (recipe, settings) = (Recipe::default(), host_settings());
    let [[s0, s1], [c0, c1]] = loopback_links();
    let (tg_f, dg_f, r_f, s_f) = (tg.clone(), dg.clone(), recipe.clone(), settings.clone());
    let f = std::thread::spawn(move || {
        let mut te = open_target(&tg_f, 197, (&r_f, &s_f), Box::new(s1), Box::new(c1));
        let mut dr = open_local_dflash(&dg_f, 64, 213, (&r_f, &s_f));
        matches!(
            Speculate::new(&mut te, &mut dr).unwrap().follow(),
            Err(Error::Run(tessera_run::Error::OutputsDisagree))
        )
    });
    let mut te = open_target(&tg, 197, (&recipe, &settings), Box::new(s0), Box::new(c0));
    let mut dr = open_local_dflash(&dg, 64, 211, (&recipe, &settings));
    let lead_err = matches!(
        Speculate::new(&mut te, &mut dr)
            .unwrap()
            .generate(req(&[1, 2, 3], 3), &mut |_| true),
        Err(Error::Run(tessera_run::Error::OutputsDisagree))
    );
    assert!(f.join().unwrap() && lead_err);
}
/// Out-of-range `SpecLen` knobs clamp cleanly for follower decode.
pub fn tp_solo_oob_knobs() {
    let oob = |k: &str, n: &str| match (k, n) {
        ("spec", "skip_min") => Some(65),
        ("spec", "skip_max") => Some(500),
        ("spec", "lp_scale") => Some(9999),
        ("spec", "zero_streak") => Some(99),
        ("spec", "draft_mode") => Some(9),
        _ => None,
    };
    run_solo_dflash_ok(&[1, 2, 3], 4, |s| s.with_knobs(oob));
}
/// Divergent prefill anchors reject together before stop vs drafter init.
pub fn tp_solo_anchor_diverge() {
    let (tg, dg, _) = dflash_pair();
    let (recipe, settings) = (Recipe::default(), host_settings());
    let prompt = [1u32, 2, 3];
    let mut b0 = Engine::open(tg.clone(), 64, &recipe, &settings).unwrap();
    b0.load(&float_weights(&tg, 197)).unwrap();
    let a0 = gen_ids(&mut b0, req(&prompt, 1))[0];
    let [[s0, s1], [c0, c1]] = loopback_links();
    let (tg_f, dg_f, r_f, st_f) = (tg.clone(), dg.clone(), recipe.clone(), settings.clone());
    let f = std::thread::spawn(move || {
        let mut te = open_target(&tg_f, 197, (&r_f, &st_f), Box::new(s1), Box::new(c1));
        let mut h = super::tp_kv_grow::CollectiveKvHooks::with_xor(&mut te, 1);
        let mut dr = open_local_dflash(&dg_f, 64, 211, (&r_f, &st_f));
        matches!(
            Speculate::new(&mut h, &mut dr).unwrap().follow(),
            Err(Error::Run(tessera_run::Error::OutputsDisagree))
        )
    });
    let mut te = open_target(&tg, 197, (&recipe, &settings), Box::new(s0), Box::new(c0));
    let mut dr = open_local_dflash(&dg, 64, 211, (&recipe, &settings));
    let mut r = req(&prompt, 4);
    r.stop = vec![a0];
    let lead_err = matches!(
        Speculate::new(&mut te, &mut dr)
            .unwrap()
            .generate(r, &mut |_| true),
        Err(Error::Run(tessera_run::Error::OutputsDisagree))
    );
    assert!(f.join().unwrap() && lead_err);
}
/// Batch preflight rejects targets with mismatched full-entry logits width.
pub fn tp_batch_vocab_mismatch() {
    let (tg, dg, _) = dflash_pair();
    let mut tg_no_log = tg.clone();
    for entry in &mut tg_no_log.entries {
        entry
            .outputs
            .retain(|o| o.role != tessera_graph::Role::Logits);
    }
    let (recipe, settings) = (Recipe::default(), host_settings());
    let [[s0, s1], [c0, c1]] = loopback_links();
    let (dg_f, r_f, s_f) = (dg.clone(), recipe.clone(), settings.clone());
    let f = std::thread::spawn(move || {
        let [ts, ds] = Drafter::share_transport(Box::new(s1));
        let mut te = open_target(&tg_no_log, 197, (&r_f, &s_f), ts, Box::new(c1));
        let mut dr = open_ranked_dflash(&dg_f, 211, (&r_f, &s_f), ds);
        matches!(
            tessera_speculate::BatchDFlash::new(&mut te, &mut dr),
            Err(Error::Rows)
        )
    });
    let [ts, ds] = Drafter::share_transport(Box::new(s0));
    let mut te = open_target(&tg, 197, (&recipe, &settings), ts, Box::new(c0));
    let mut dr = open_ranked_dflash(&dg, 211, (&recipe, &settings), ds);
    let lead_err = matches!(
        tessera_speculate::BatchDFlash::new(&mut te, &mut dr),
        Err(Error::Rows)
    );
    assert!(f.join().unwrap() && lead_err);
}
fn tree_cfg() -> mla::Config {
    let mut cfg = mla::Config::glm53_small();
    (cfg.stack.max_seqs, cfg.stack.max_context) = (1, 48);
    (cfg.stack.taps, cfg.tree_verify) = (vec![2], true);
    cfg
}
const ONE_ROW: [tessera_engine_hooks::Row; 1] = [tessera_engine_hooks::Row {
    slot: 0,
    token: 1,
    position: 0,
}];
/// Tree verify missing a requested role fails cleanly across ranks.
pub fn tp_tree_missing_role() {
    let tg = mla::stepper::<mla::RotatedMoe>(&tree_cfg());
    let mut tg_bad = tg.clone();
    for entry in &mut tg_bad.entries {
        if entry
            .inputs
            .iter()
            .any(|p| p.role == tessera_graph::Role::TreeMeta)
        {
            entry
                .outputs
                .retain(|o| o.role != tessera_graph::Role::Taps);
        }
    }
    let (recipe, settings) = (Recipe::default(), host_settings());
    let [[s0, s1], [c0, c1]] = loopback_links();
    let (r_f, s_f) = (recipe.clone(), settings.clone());
    let (rope, meta, picks) = ([0u32], [0u32, 1, 0], [tessera_engine_hooks::Pick::Top]);
    let f = std::thread::spawn(move || {
        let mut te = open_target(&tg_bad, 197, (&r_f, &s_f), Box::new(s1), Box::new(c1));
        matches!(
            te.step_tree_verify(&ONE_ROW, &rope, &meta, &picks, true),
            Err(Error::Taps)
        )
    });
    let mut te = open_target(&tg, 197, (&recipe, &settings), Box::new(s0), Box::new(c0));
    let lead_err = matches!(
        te.step_tree_verify(&ONE_ROW, &rope, &meta, &picks, true),
        Err(Error::Taps)
    );
    assert!(f.join().unwrap() && lead_err);
}
/// DFly rejects dense target with shared paged drafter.
pub fn dfly_dense_target_peer() {
    let (_, tg, dg, dcfg) = dfly_graphs();
    let settings = host_settings();
    let dense = Recipe::default();
    let full = paged_recipe();
    let mut shared = paged_recipe();
    shared.share_kept(64);
    let mut t_dense = Engine::open(tg.clone(), 64, &dense, &settings).unwrap();
    let mut d_shared =
        DflyDrafter::open(dg.clone(), 64, dcfg.mask_token, &shared, &settings).unwrap();
    assert!(d_shared.lanes().unwrap().shared());
    assert!(matches!(
        tessera_speculate::BatchDfly::new(&mut t_dense, &mut d_shared),
        Err(Error::Rows)
    ));
    let mut d_full = DflyDrafter::open(dg.clone(), 64, dcfg.mask_token, &full, &settings).unwrap();
    assert!(!d_full.lanes().unwrap().shared());
    assert!(tessera_speculate::BatchDfly::new(&mut t_dense, &mut d_full).is_ok());
    let mut t_paged = Engine::open(tg, 64, &full, &settings).unwrap();
    let mut d_dense = DflyDrafter::open(dg, 64, dcfg.mask_token, &dense, &settings).unwrap();
    assert!(tessera_speculate::BatchDfly::new(&mut t_paged, &mut d_dense).is_ok());
}
/// Unranked mid-admission growth defers across fatal resizes.
pub fn unranked_defer_mid_grow() {
    let (tg, dg, _) = dflash_pair();
    let (recipe, settings) = (paged_recipe(), host_settings());
    let mut te = Engine::open(tg.clone(), 64, &recipe, &settings).unwrap();
    te.load(&float_weights(&tg, 197)).unwrap();
    let mut dr = Drafter::open(dg.clone(), 64, 4, 0, &Recipe::default(), &settings).unwrap();
    dr.load(&float_weights(&dg, 199)).unwrap();
    let mut h = super::tp_kv_grow::CollectiveKvHooks::new(&mut te, 1, None);
    h.fail_wire = true;
    let mut b = tessera_speculate::BatchDFlash::new(&mut h, &mut dr).unwrap();
    let p_short: Vec<u32> = vec![1, 2, 3, 4, 5, 6];
    let p_long: Vec<u32> = (0..22).map(|i| ((i * 3) % 7) + 1).collect();
    b.submit(req(&p_short, 4), Box::new(|_| true));
    b.submit(req(&p_long, 4), Box::new(|_| true));
    assert!(b.step().unwrap());
    assert_eq!(b.active.len() + b.prefilling.len(), 1);
    assert_eq!(b.core.waiting.len(), 1);
    assert!(matches!(b.step(), Err(Error::Wire)));
}
/// Lead-only pending state op rejects `step_tree_verify` on both ranks.
pub fn tp_tree_unsynced_lead() {
    let tg = mla::stepper::<mla::RotatedMoe>(&tree_cfg());
    let (recipe, settings) = (Recipe::default(), host_settings());
    let [[s0, s1], [c0, c1]] = loopback_links();
    let (tg_f, r_f, s_f) = (tg.clone(), recipe.clone(), settings.clone());
    let (rope, meta, picks) = ([0u32], [0u32, 1, 0], [tessera_engine_hooks::Pick::Host]);
    let f = std::thread::spawn(move || {
        let mut te = open_target(&tg_f, 197, (&r_f, &s_f), Box::new(s1), Box::new(c1));
        matches!(
            te.step_tree_verify(&ONE_ROW, &rope, &meta, &picks, true),
            Err(Error::Wire)
        )
    });
    let mut te = open_target(&tg, 197, (&recipe, &settings), Box::new(s0), Box::new(c0));
    te.clear_state_snaps(0, &[]);
    let lead_err = matches!(
        te.step_tree_verify(&ONE_ROW, &rope, &meta, &picks, true),
        Err(Error::Wire)
    );
    assert!(f.join().unwrap() && lead_err);
}
/// Tree verify with mismatched logits or taps widths rejects symmetrically.
pub fn tp_tree_width_mismatch() {
    let cfg = tree_cfg();
    let tg = mla::stepper::<mla::RotatedMoe>(&cfg);
    let mut cfg_v = cfg.clone();
    cfg_v.stack.vocab += 16;
    let tg_v = mla::stepper::<mla::RotatedMoe>(&cfg_v);
    let mut cfg_t = cfg;
    cfg_t.stack.taps = vec![1, 2];
    let tg_t = mla::stepper::<mla::RotatedMoe>(&cfg_t);
    let (recipe, settings) = (Recipe::default(), host_settings());
    let (rope, meta) = ([0u32], [0u32, 1, 0]);
    for (bad, picks, taps) in [
        (tg_v, [tessera_engine_hooks::Pick::Host], false),
        (tg_t, [tessera_engine_hooks::Pick::Top], true),
    ] {
        let [[s0, s1], [c0, c1]] = loopback_links();
        let (r_f, s_f) = (recipe.clone(), settings.clone());
        let f = std::thread::spawn(move || {
            let mut te = open_target(&bad, 197, (&r_f, &s_f), Box::new(s1), Box::new(c1));
            matches!(
                te.step_tree_verify(&ONE_ROW, &rope, &meta, &picks, taps),
                Err(Error::Rows)
            )
        });
        let mut te = open_target(&tg, 197, (&recipe, &settings), Box::new(s0), Box::new(c0));
        let lead_err = matches!(
            te.step_tree_verify(&ONE_ROW, &rope, &meta, &picks, taps),
            Err(Error::Rows)
        );
        assert!(f.join().unwrap() && lead_err);
    }
}
/// Unguided sampled DFlash prefill rejects divergent anchors across ranks.
pub fn tp_dflash_anchor_diverge() {
    let (tg, dg, _) = dflash_pair();
    let (recipe, settings) = (paged_recipe(), host_settings());
    let prompt = [1u32, 2, 3];
    let mut b0 = Engine::open(tg.clone(), 64, &recipe, &settings).unwrap();
    b0.load(&float_weights(&tg, 197)).unwrap();
    let a0 = gen_ids(&mut b0, req(&prompt, 1))[0];
    let alt = if a0 == 1 { 2 } else { 1 };
    let [[s0, s1], [c0, c1]] = loopback_links();
    let (tg_f, dg_f, r_f, st_f) = (tg.clone(), dg.clone(), recipe.clone(), settings.clone());
    let f = std::thread::spawn(move || {
        let [ts, ds] = Drafter::share_transport(Box::new(s1));
        let mut te = open_target(&tg_f, 197, (&r_f, &st_f), ts, Box::new(c1));
        let mut h = super::tp_kv_grow::CollectiveKvHooks::with_xor(&mut te, alt);
        let mut dr = open_ranked_dflash(&dg_f, 211, (&Recipe::default(), &st_f), ds);
        let mut b = tessera_speculate::BatchDFlash::new(&mut h, &mut dr).unwrap();
        matches!(
            b.follow(),
            Err(Error::Run(tessera_run::Error::OutputsDisagree))
        )
    });
    let [ts, ds] = Drafter::share_transport(Box::new(s0));
    let mut te = open_target(&tg, 197, (&recipe, &settings), ts, Box::new(c0));
    let mut dr = open_ranked_dflash(&dg, 211, (&Recipe::default(), &settings), ds);
    let mut b = tessera_speculate::BatchDFlash::new(&mut te, &mut dr).unwrap();
    let mut r = req(&prompt, 4);
    r.logprobs = Some(1);
    r.stop = vec![a0];
    b.submit(r, Box::new(|_| true));
    let mut res = Ok(true);
    while matches!(res, Ok(true)) {
        res = b.step();
    }
    let lead_err = matches!(res, Err(Error::Run(tessera_run::Error::OutputsDisagree)));
    assert!(f.join().unwrap() && lead_err);
}
/// Tree verify rejects asymmetric missing PLE store across ranks.
pub fn tp_tree_ple_port() {
    let tg = mla::stepper::<mla::RotatedMoe>(&tree_cfg());
    let mut tg_ple = tg.clone();
    for entry in &mut tg_ple.entries {
        if entry
            .inputs
            .iter()
            .any(|p| p.role == tessera_graph::Role::TreeMeta)
            && let Some(first) = entry.inputs.first().cloned()
        {
            entry.inputs.push(tessera_graph::Port {
                role: tessera_graph::Role::Ple,
                ..first
            });
        }
    }
    let (recipe, settings) = (Recipe::default(), host_settings());
    let [[s0, s1], [c0, c1]] = loopback_links();
    let (r_f, s_f) = (recipe.clone(), settings.clone());
    let (rope, meta, picks) = ([0u32], [0u32, 1, 0], [tessera_engine_hooks::Pick::Top]);
    let f = std::thread::spawn(move || {
        let mut te = open_target(&tg_ple, 197, (&r_f, &s_f), Box::new(s1), Box::new(c1));
        matches!(
            te.step_tree_verify(&ONE_ROW, &rope, &meta, &picks, false),
            Err(Error::Port { .. })
        )
    });
    let mut te = open_target(&tg, 197, (&recipe, &settings), Box::new(s0), Box::new(c0));
    let lead_err = matches!(
        te.step_tree_verify(&ONE_ROW, &rope, &meta, &picks, false),
        Err(Error::Run(tessera_run::Error::RankOrder))
    );
    assert!(f.join().unwrap() && lead_err);
}
/// Identical draft IDs with different model/suffix splits disagree across ranks.
pub fn tp_slot_split_diverge() {
    let (tg, _, _) = dflash_pair();
    let (recipe, settings) = (Recipe::default(), host_settings());
    let [[s0, s1], [c0, c1]] = loopback_links();
    let (tg_f, r_f, s_f) = (tg.clone(), recipe.clone(), settings.clone());
    let f = std::thread::spawn(move || {
        let mut te = open_target(&tg_f, 197, (&r_f, &s_f), Box::new(s1), Box::new(c1));
        matches!(
            tessera_speculate_core::follow::agree_slot_drafts(&mut te, [(&[1u32, 2][..], (2, 0))]),
            Err(Error::Run(tessera_run::Error::OutputsDisagree))
        )
    });
    let mut te = open_target(&tg, 197, (&recipe, &settings), Box::new(s0), Box::new(c0));
    let lead_err = matches!(
        tessera_speculate_core::follow::agree_slot_drafts(&mut te, [(&[1u32, 2][..], (1, 1))]),
        Err(Error::Run(tessera_run::Error::OutputsDisagree))
    );
    assert!(f.join().unwrap() && lead_err);
}
/// Full-entry `run_sliced` agrees asymmetric missing PLE store across ranks.
pub fn tp_sliced_ple_port() {
    let (tg, dg, _) = dflash_pair();
    let prompt = [1u32, 2, 3];
    let mut tg_ple = tg.clone();
    if let Some(first) = tg_ple.entries[0].inputs.first().cloned() {
        tg_ple.entries[0].inputs.push(tessera_graph::Port {
            role: tessera_graph::Role::Ple,
            ..first
        });
    }
    let (recipe, settings) = (Recipe::default(), host_settings());
    let [[s0, s1], [c0, c1]] = loopback_links();
    let (dg_f, r_f, st_f) = (dg.clone(), recipe.clone(), settings.clone());
    let f = std::thread::spawn(move || {
        let [ts, ds] = Drafter::share_transport(Box::new(s1));
        let mut te = open_target(&tg_ple, 197, (&r_f, &st_f), ts, Box::new(c1));
        let mut dr = open_ranked_dflash(&dg_f, 211, (&Recipe::default(), &st_f), ds);
        let mut b = tessera_speculate::BatchDFlash::new(&mut te, &mut dr).unwrap();
        matches!(b.follow(), Err(Error::Port { .. }))
    });
    let [ts, ds] = Drafter::share_transport(Box::new(s0));
    let mut te = open_target(&tg, 197, (&recipe, &settings), ts, Box::new(c0));
    let mut dr = open_ranked_dflash(&dg, 211, (&Recipe::default(), &settings), ds);
    let mut b = tessera_speculate::BatchDFlash::new(&mut te, &mut dr).unwrap();
    b.submit(req(&prompt, 4), Box::new(|_| true));
    let mut res = Ok(true);
    while matches!(res, Ok(true)) {
        res = b.step();
    }
    let lead_err = matches!(res, Err(Error::Run(tessera_run::Error::RankOrder)));
    assert!(f.join().unwrap() && lead_err);
}
