//! 2-rank solo speculative preflight and wire-parity tests.
use super::drive::{Lockstep, Solo};
use super::ranks;
use super::tp_kv_grow::{
    CollectiveKvHooks, SHORT, dflash_pair, dflash_rank, dfly_graphs, greedy, load_dfly, lockstep,
    open_target, paged_recipe, ramp, ranked_dflash, rejects, tier, vocab_of,
};
use super::tp_kv_proto::dual_graphs;
use tessera_engine::comm::Sockets;
use tessera_engine::testing::{float_weights, gen_ids, host_settings, req, two_place};
use tessera_engine::{
    Engine, Event, Graph, Reason, Recipe, Request, Settings, ThinkLimit, TokenSeq,
};
use tessera_engine_hooks::{Error, Hooks, Pick};
use tessera_graph::Role;
use tessera_models::{decoder, dflash, mla, mtp, shared::Swiglu};
use tessera_run::Error as RunError;
use tessera_speculate::{
    BatchDFlash, BatchDfly, CostModel, DflyDrafter, DflySpeculate, Drafter, DualSelector,
    DualSpeculate, MtpDrafter, MtpSpeculate, SpecLen, Speculate,
};
use tessera_speculate_core::adaptive::ModeTokens;
use tessera_trace::Norm;
type Pair = (Engine, Drafter);
fn open_local_dflash(dg: &Graph, ctx: usize, seed: u64, (r, s): (&Recipe, &Settings)) -> Drafter {
    let mut dr = Drafter::open(dg.clone(), ctx, 4, 0, r, s).unwrap();
    dr.load(&float_weights(dg, seed)).unwrap();
    dr
}
/// Opens a ranked target and a local 64-row DFlash drafter.
fn local_rank(
    (tg, dg): (&Graph, &Graph),
    (t_seed, d_seed): (u64, u64),
    (t_r, d_r, st): (&Recipe, &Recipe, &Settings),
    (s, c): (Sockets, Sockets),
) -> Pair {
    let te = open_target(tg, t_seed, (t_r, st), Box::new(s), Box::new(c));
    (te, open_local_dflash(dg, 64, d_seed, (d_r, st)))
}
fn solo(p: &mut Pair, r: Option<Request>) -> Result<(), Error> {
    Speculate::new(&mut p.0, &mut p.1).unwrap().lockstep(r)
}
fn batch(p: &mut Pair, r: Option<Request>) -> Result<(), Error> {
    BatchDFlash::new(&mut p.0, &mut p.1).unwrap().lockstep(r)
}
/// Ranked target paired with mismatched unranked local drafters rejects cleanly.
pub fn tp_local_drafter_mismatch() {
    let (_, tg, dg, dcfg) = dfly_graphs();
    let (recipe, settings) = (Recipe::default(), host_settings());
    let open = |rank, s, c| {
        let te = open_target(&tg, 7, (&recipe, &settings), Box::new(s), Box::new(c));
        let ctx = if rank == 0 { 64 } else { 32 };
        let mut dr =
            DflyDrafter::open(dg.clone(), ctx, dcfg.mask_token, &recipe, &settings).unwrap();
        load_dfly(&mut dr, &float_weights(&dg, 19));
        (te, dr)
    };
    let res = lockstep(open, req(&ramp(33, 1), 3), |(te, dr), r| {
        DflySpeculate::new(te, dr).unwrap().lockstep(r)
    });
    rejects!(res, Error::Rows);
    // Local DFlash drafters with permuted D2T reject cleanly.
    assert_d2t_perm_rejected(false);
}
/// Checks that equal-length permuted D2T tables reject in solo preflight.
pub(super) fn assert_d2t_perm_rejected(ranked: bool) {
    let (tg, dg) = dflash_pair();
    let (recipe, settings) = (Recipe::default(), host_settings());
    let opts = (&recipe, &recipe, &settings);
    let open = |rank, s, c| {
        let (te, mut dr) = if ranked {
            dflash_rank((&tg, &dg), (197, Some(211)), opts, (s, c))
        } else {
            local_rank((&tg, &dg), (197, 211), opts, (s, c))
        };
        let mut d2t: Vec<u32> = (0..vocab_of(&dg)).collect();
        if rank == 1 {
            d2t.swap(0, 1);
        }
        dr.set_d2t(d2t).unwrap();
        (te, dr)
    };
    rejects!(lockstep(open, req(&[1, 2, 3, 4], 3), solo), Error::Rows);
}
/// Asymmetric tiered TP targets reject symmetrically without hanging.
pub fn tp_solo_asym_tiered() {
    let (tg, dg) = dflash_pair();
    let (recipe, dense, settings) = (paged_recipe(), Recipe::default(), host_settings());
    for tier_lead in [false, true] {
        let open = |rank, s, c| {
            let mut te = open_target(&tg, 197, (&recipe, &settings), Box::new(s), Box::new(c));
            if (rank == 0) == tier_lead {
                let p = te.lanes().unwrap().pages();
                tier(te.lanes_mut().unwrap(), p);
            }
            (te, open_local_dflash(&dg, 64, 211, (&dense, &settings)))
        };
        rejects!(lockstep(open, req(&[1, 2, 3], 2), solo), Error::Rows);
    }
}
/// Dual solo broadcasts ModeTokens so follower matches probe gating.
pub fn tp_dual_mode_tokens() {
    let (tg, dg, mg) = dual_graphs(1, 1);
    let (recipe, settings) = (Recipe::default(), host_settings());
    let prompt = [1u32, 2, 3];
    let want = greedy(&tg, 37, &settings, [req(&prompt, 6)]).remove(0);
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
    let rs = (&recipe, &settings);
    let open = |_, s, c| {
        let [ts, ds] = Drafter::share_transport(Box::new(s));
        let [ds, ms] = Drafter::share_transport(Box::new(ds));
        let te = open_target(&tg, 37, rs, ts, Box::new(c));
        let dr = ranked_dflash(&dg, Some(41), rs, ds);
        let mut mt = MtpDrafter::open_ranked(mg.clone(), 64, rs, two_place(false), ms).unwrap();
        mt.load(&float_weights(&mg, 43)).unwrap();
        (te, dr, mt)
    };
    let (got, f) = ranks(
        open,
        |(te, dr, mt)| {
            let dual = DualSpeculate::new(te, dr, mt, 2).unwrap();
            let got = dual.with_selector(sel_lead).ids(req(&prompt, 6));
            te.dismiss().unwrap();
            got
        },
        |(te, dr, mt)| DualSpeculate::new(te, dr, mt, 2).unwrap().follow(),
    );
    f.unwrap();
    assert_eq!(got, want);
}
fn run_solo_dflash_ok(
    prompt: &[u32],
    max_tokens: usize,
    cfg_spec: impl FnOnce(Speculate<'_>) -> Speculate<'_>,
) {
    let (tg, dg) = dflash_pair();
    let (recipe, settings) = (Recipe::default(), host_settings());
    let want = greedy(&tg, 197, &settings, [req(prompt, max_tokens)]).remove(0);
    let opts = (&recipe, &recipe, &settings);
    let (got, f) = ranks(
        |_, s, c| dflash_rank((&tg, &dg), (197, Some(211)), opts, (s, c)),
        |(te, dr)| {
            let got = cfg_spec(Speculate::new(te, dr).unwrap()).ids(req(prompt, max_tokens));
            te.dismiss().unwrap();
            got
        },
        |(te, dr)| Speculate::new(te, dr).unwrap().follow(),
    );
    f.unwrap();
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
/// One-slot toy target and Markov DFlash drafter for TTT runs.
pub(super) fn ttt_pair() -> (Graph, Graph) {
    let mut t_cfg = decoder::Config::toy(1, 48);
    (t_cfg.tied, t_cfg.stack.taps) = (false, vec![1, 2]);
    let s = &t_cfg.stack;
    let spec = crate::testing::target_spec(s.vocab, s.hidden, s.layers, false);
    let mut d_cfg = dflash::Config::toy(&spec, 4, 0, 1, 48);
    d_cfg.sample_from_anchor = true;
    d_cfg.markov = Some(dflash::MarkovConfig {
        rank: 8,
        confidence: Some(true),
    });
    (
        decoder::stepper::<Norm, Swiglu>(&t_cfg),
        dflash::stepper::<Norm>(&d_cfg),
    )
}
/// Local DFlash drafters with different `ttt_every` reject symmetrically.
pub fn tp_local_ttt_mismatch() {
    let (tg, dg) = ttt_pair();
    let (base_r, settings) = (Recipe::default(), host_settings());
    let open = |rank, s, c| {
        let te = open_target(&tg, 201, (&base_r, &settings), Box::new(s), Box::new(c));
        let d_r = ttt_recipe(rank as usize + 1);
        (te, open_local_dflash(&dg, 48, 203, (&d_r, &settings)))
    };
    rejects!(lockstep(open, req(&[1, 2, 3, 4], 3), solo), Error::Rows);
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
    for gs in [[&headed, &headless], [&headed, &one_slot]] {
        let open = |rank: u32, s, c| {
            let te = open_target(&tg, 53, (&recipe, &settings), Box::new(s), Box::new(c));
            let g = gs[rank as usize];
            let mut dr = MtpDrafter::open(g.clone(), 32, &recipe, &settings).unwrap();
            dr.load(&float_weights(g, 59)).unwrap();
            (te, dr)
        };
        let res = lockstep(open, req(&[1, 2, 3, 4], 3), |(te, dr), r| {
            MtpSpeculate::new(te, dr, 1).unwrap().lockstep(r)
        });
        rejects!(res, Error::Rows);
    }
}
/// Local DFlash pairs on per-rank targets, default recipes.
fn local_pairs(
    tgs: [&Graph; 2],
    dg: &Graph,
    d_seeds: [u64; 2],
    r: Request,
) -> [Result<(), Error>; 2] {
    let (recipe, settings) = (Recipe::default(), host_settings());
    let opts = (&recipe, &recipe, &settings);
    let open = |rank: u32, s, c| {
        let at = rank as usize;
        local_rank((tgs[at], dg), (197, d_seeds[at]), opts, (s, c))
    };
    lockstep(open, r, solo)
}
/// Asymmetric ranked pairing failures defer past `::new` and reject together.
pub fn tp_solo_bad_taps() {
    let (tg, dg) = dflash_pair();
    let mut untap = decoder::Config::toy(1, 64);
    untap.tied = false;
    let tg_bad = decoder::stepper::<Norm, Swiglu>(&untap);
    let res = local_pairs([&tg, &tg_bad], &dg, [211; 2], req(&[1, 2, 3], 3));
    rejects!(res, Error::Rows);
}
/// Bad think markers reject locally without hanging followers or panicking.
pub fn tp_solo_bad_markers() {
    let (tg, dg) = dflash_pair();
    let (recipe, settings) = (Recipe::default(), host_settings());
    let prompt = [1u32, 2, 3];
    let mk_req = || {
        let mut r = req(&prompt, 4);
        r.sampling.top_k = usize::MAX;
        r
    };
    let want = greedy(&tg, 197, &settings, [mk_req()]).remove(0);
    let opts = (&recipe, &recipe, &settings);
    let (got, f) = ranks(
        |_, s, c| dflash_rank((&tg, &dg), (197, Some(211)), opts, (s, c)),
        |(te, dr)| {
            let mut spec = Speculate::new(te, dr).unwrap();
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
                assert_eq!(spec.answer(bad).0, vec![Event::Done(Reason::Guide)]);
            }
            let got = spec.ids(mk_req());
            drop(spec);
            te.dismiss().unwrap();
            got
        },
        |(te, dr)| Speculate::new(te, dr).unwrap().follow(),
    );
    f.unwrap();
    assert_eq!(got, want);
}
/// One-sided local DFlash `OverBudget` votes on target sums before verify.
pub fn tp_local_dflash_overbudget() {
    let (tg, dg) = dflash_pair();
    let (recipe, settings) = (Recipe::default(), host_settings());
    let opts = (&recipe, &recipe, &settings);
    let open = |rank, s, c| {
        let (te, mut dr) = local_rank((&tg, &dg), (197, 211), opts, (s, c));
        if rank == 1 {
            dr.runner_mut().base_mut().budget = Some(1);
        }
        (te, dr)
    };
    let res = lockstep(open, req(&[1, 2, 3, 4], 4), solo);
    rejects!(res, Error::Run(RunError::OverBudget { .. }));
}
/// `tg` with no `Role::Logits` outputs.
fn no_logits(tg: &Graph) -> Graph {
    let mut g = tg.clone();
    for entry in &mut g.entries {
        entry.outputs.retain(|o| o.role != Role::Logits);
    }
    g
}
/// Target missing `Role::Logits` on one rank rejects preflight together.
pub fn tp_solo_vocab_mismatch() {
    let (tg, dg) = dflash_pair();
    let mut r = req(&[1], 3);
    r.logprobs = Some(2);
    let res = local_pairs([&tg, &no_logits(&tg)], &dg, [211; 2], r);
    rejects!(res, Error::Rows);
}
/// Local drafters producing different proposals fail together before verify.
pub fn tp_local_proposal_diverge() {
    let (tg, dg) = dflash_pair();
    let res = local_pairs([&tg; 2], &dg, [211, 213], req(&[1, 2, 3], 3));
    rejects!(res, Error::Run(RunError::OutputsDisagree));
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
    let (tg, dg) = dflash_pair();
    let (recipe, settings) = (Recipe::default(), host_settings());
    let prompt = [1u32, 2, 3];
    let a0 = greedy(&tg, 197, &settings, [req(&prompt, 1)])[0][0];
    let opts = (&recipe, &recipe, &settings);
    let mut r = req(&prompt, 4);
    r.stop = vec![a0];
    let open = |_, s, c| local_rank((&tg, &dg), (197, 211), opts, (s, c));
    let res = lockstep(open, r, |(te, dr), r| match r {
        Some(_) => Speculate::new(te, dr).unwrap().lockstep(r),
        None => {
            let mut h = CollectiveKvHooks::with_xor(te, 1);
            Speculate::new(&mut h, dr).unwrap().lockstep(None)
        }
    });
    rejects!(res, Error::Run(RunError::OutputsDisagree));
}
/// Batch preflight rejects targets with mismatched full-entry logits width.
pub fn tp_batch_vocab_mismatch() {
    let (tg, dg) = dflash_pair();
    let tgs = [&tg, &no_logits(&tg)];
    let (recipe, settings) = (Recipe::default(), host_settings());
    let opts = (&recipe, &recipe, &settings);
    let open =
        |rank: u32, s, c| dflash_rank((tgs[rank as usize], &dg), (197, Some(211)), opts, (s, c));
    let rows = |(te, dr): &mut Pair| matches!(BatchDFlash::new(te, dr), Err(Error::Rows));
    assert_eq!(ranks(open, rows, rows), (true, true));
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
/// One-row tree verify on `[rank 0, rank 1]` ranked targets.
fn tree_verify(
    gs: [&Graph; 2],
    pick: Pick,
    taps: bool,
    clear_lead: bool,
) -> (Result<(), Error>, Result<(), Error>) {
    let (recipe, settings) = (Recipe::default(), host_settings());
    let open = |rank: u32, s, c| {
        open_target(
            gs[rank as usize],
            197,
            (&recipe, &settings),
            Box::new(s),
            Box::new(c),
        )
    };
    let run = |te: &mut Engine| {
        te.step_tree_verify(&ONE_ROW, &[0], &[0, 1, 0], &[pick], taps)
            .map(drop)
    };
    let lead = |te: &mut Engine| {
        if clear_lead {
            te.clear_state_snaps(0, &[]);
        }
        run(te)
    };
    ranks(open, lead, run)
}
fn tree_target() -> Graph {
    mla::stepper::<mla::RotatedMoe>(&tree_cfg())
}
/// Tree verify missing a requested role fails cleanly across ranks.
pub fn tp_tree_missing_role() {
    let tg = tree_target();
    let mut tg_bad = tg.clone();
    for entry in &mut tg_bad.entries {
        if entry.inputs.iter().any(|p| p.role == Role::TreeMeta) {
            entry.outputs.retain(|o| o.role != Role::Taps);
        }
    }
    let res = tree_verify([&tg, &tg_bad], Pick::Top, true, false);
    rejects!([res.0, res.1], Error::Taps);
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
        BatchDfly::new(&mut t_dense, &mut d_shared),
        Err(Error::Rows)
    ));
    let mut d_full = DflyDrafter::open(dg.clone(), 64, dcfg.mask_token, &full, &settings).unwrap();
    assert!(!d_full.lanes().unwrap().shared());
    assert!(BatchDfly::new(&mut t_dense, &mut d_full).is_ok());
    let mut t_paged = Engine::open(tg, 64, &full, &settings).unwrap();
    let mut d_dense = DflyDrafter::open(dg, 64, dcfg.mask_token, &dense, &settings).unwrap();
    assert!(BatchDfly::new(&mut t_paged, &mut d_dense).is_ok());
}
/// Unranked mid-admission growth defers across fatal resizes.
pub fn unranked_defer_mid_grow() {
    let (tg, dg) = dflash_pair();
    let (recipe, settings) = (paged_recipe(), host_settings());
    let mut te = Engine::open(tg.clone(), 64, &recipe, &settings).unwrap();
    te.load(&float_weights(&tg, 197)).unwrap();
    let mut dr = Drafter::open(dg.clone(), 64, 4, 0, &Recipe::default(), &settings).unwrap();
    dr.load(&float_weights(&dg, 199)).unwrap();
    let mut h = CollectiveKvHooks::new(&mut te, 1, None);
    h.fail_wire = true;
    let mut b = BatchDFlash::new(&mut h, &mut dr).unwrap();
    b.submit(req(&SHORT, 4), Box::new(|_| true));
    b.submit(req(&ramp(22, 3), 4), Box::new(|_| true));
    assert!(b.step().unwrap());
    assert_eq!(b.active.len() + b.prefilling.len(), 1);
    assert_eq!(b.core.waiting.len(), 1);
    assert!(matches!(b.step(), Err(Error::Wire)));
}
/// Lead-only pending state op rejects `step_tree_verify` on both ranks.
pub fn tp_tree_unsynced_lead() {
    let tg = tree_target();
    let res = tree_verify([&tg, &tg], Pick::Host, true, true);
    rejects!([res.0, res.1], Error::Wire);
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
    for (bad, pick, taps) in [(tg_v, Pick::Host, false), (tg_t, Pick::Top, true)] {
        let res = tree_verify([&tg, &bad], pick, taps, false);
        rejects!([res.0, res.1], Error::Rows);
    }
}
/// Unguided sampled DFlash prefill rejects divergent anchors across ranks.
pub fn tp_dflash_anchor_diverge() {
    let (tg, dg) = dflash_pair();
    let (recipe, settings) = (paged_recipe(), host_settings());
    let prompt = [1u32, 2, 3];
    let mut b0 = Engine::open(tg.clone(), 64, &recipe, &settings).unwrap();
    b0.load(&float_weights(&tg, 197)).unwrap();
    let a0 = gen_ids(&mut b0, req(&prompt, 1))[0];
    let alt = if a0 == 1 { 2 } else { 1 };
    let mut r = req(&prompt, 4);
    r.logprobs = Some(1);
    r.stop = vec![a0];
    let opts = (&recipe, &Recipe::default(), &settings);
    let open = |_, s, c| dflash_rank((&tg, &dg), (197, Some(211)), opts, (s, c));
    let res = lockstep(open, r, |(te, dr), r| match r {
        Some(_) => BatchDFlash::new(te, dr).unwrap().lockstep(r),
        None => {
            let mut h = CollectiveKvHooks::with_xor(te, alt);
            BatchDFlash::new(&mut h, dr).unwrap().lockstep(None)
        }
    });
    rejects!(res, Error::Run(RunError::OutputsDisagree));
}
/// Adds a PLE input shaped like the entry's first input.
fn add_ple(entry: &mut tessera_graph::Entry) {
    if let Some(first) = entry.inputs.first().cloned() {
        entry.inputs.push(tessera_graph::Port {
            role: Role::Ple,
            ..first
        });
    }
}
/// Tree verify rejects asymmetric missing PLE store across ranks.
pub fn tp_tree_ple_port() {
    let tg = tree_target();
    let mut tg_ple = tg.clone();
    for entry in &mut tg_ple.entries {
        if entry.inputs.iter().any(|p| p.role == Role::TreeMeta) {
            add_ple(entry);
        }
    }
    let (lead, fol) = tree_verify([&tg, &tg_ple], Pick::Top, false, false);
    assert!(
        matches!(lead, Err(Error::Run(RunError::RankOrder))),
        "{lead:?}"
    );
    assert!(matches!(fol, Err(Error::Port { .. })), "{fol:?}");
}
/// Identical draft IDs with different model/suffix splits disagree across ranks.
pub fn tp_slot_split_diverge() {
    let (tg, _) = dflash_pair();
    let (recipe, settings) = (Recipe::default(), host_settings());
    let open = |rank: u32, s, c| {
        let te = open_target(&tg, 197, (&recipe, &settings), Box::new(s), Box::new(c));
        (te, if rank == 0 { (1, 1) } else { (2, 0) })
    };
    let agree = |(te, split): &mut (Engine, (usize, usize))| {
        let res = tessera_speculate_core::follow::agree_slot_drafts(te, [(&[1u32, 2][..], *split)]);
        matches!(res, Err(Error::Run(RunError::OutputsDisagree)))
    };
    assert_eq!(ranks(open, agree, agree), (true, true));
}
/// Full-entry `run_sliced` agrees asymmetric missing PLE store across ranks.
pub fn tp_sliced_ple_port() {
    let (tg, dg) = dflash_pair();
    let mut tg_ple = tg.clone();
    add_ple(&mut tg_ple.entries[0]);
    let tgs = [&tg, &tg_ple];
    let (recipe, settings) = (Recipe::default(), host_settings());
    let opts = (&recipe, &recipe, &settings);
    let open =
        |rank: u32, s, c| dflash_rank((tgs[rank as usize], &dg), (197, Some(211)), opts, (s, c));
    let [lead, fol] = lockstep(open, req(&[1, 2, 3], 4), batch);
    assert!(
        matches!(lead, Err(Error::Run(RunError::RankOrder))),
        "{lead:?}"
    );
    assert!(matches!(fol, Err(Error::Port { .. })), "{fol:?}");
}
