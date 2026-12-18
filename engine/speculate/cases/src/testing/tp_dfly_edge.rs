//! Edge-case regression tests for DFly capped pools and peer context.
use super::tp_kv_grow::{
    dflash_pair, dfly_graphs, dfly_pair_ext, done_sink, load_dfly, mtp_pair, open_target,
    paged_recipe, req, run_dfly_tp,
};
use tessera_engine::testing::{float_weights, gen_ids, host_settings, loopback_links, two_place};
use tessera_engine::{Engine, Event, Graph, Recipe, Request, Settings};
use tessera_engine_hooks::{Error, Hooks, TapsIn, VisualPrompt, VisualSpan};
use tessera_graph::DType;
use tessera_models::hy4::dfly;
use tessera_run::{Error as RunError, Sum};
use tessera_speculate::{
    BatchDFlash, BatchDfly, BatchMtp, DflyDrafter, DflySpeculate, Drafter, MtpDrafter,
    MtpSpeculate, Speculate,
};
/// Runs one DFly request and returns tokens and completion.
fn run_one(b: &mut BatchDfly<'_>, ask: Request) -> (Vec<u32>, bool) {
    let (cap, cb) = done_sink();
    b.submit(ask, cb);
    while b.step().unwrap() {}
    cap.lock().unwrap().clone()
}
/// 2-rank capped 1-page `BatchDfly` finishes fitting tokens without aborting.
pub fn dfly_capped_fits_final() {
    let (plain_g, tg, dg, dcfg) = dfly_graphs();
    let tw = float_weights(&plain_g, 7);
    let p13: Vec<u32> = (0..13).map(|i| (i % 7) + 1).collect();
    let p12: Vec<u32> = (0..12).map(|i| ((i * 2) % 7) + 1).collect();
    let mut base = Engine::open(plain_g, 64, &Recipe::default(), &Settings::default()).unwrap();
    base.load(&tw).unwrap();
    let want_a = gen_ids(&mut base, req(&p13, 1));
    let want_b = gen_ids(&mut base, req(&p12, 2));
    let want_c = gen_ids(&mut base, req(&p12, 4));
    let mk_stop = || {
        let mut r = req(&p12, 3);
        r.stop = vec![want_c[1]];
        r
    };
    let want_d = gen_ids(&mut base, mk_stop());
    let ((got_a, got_b, got_c, got_d), _, _, f_res, _, _) =
        run_dfly_tp((tg, dg, dcfg.mask_token), Some(1), true, |b| {
            let a = run_one(b, req(&p13, 1));
            let bb = run_one(b, req(&p12, 2));
            let c = run_one(b, req(&p12, 4));
            // Prefill drafts, then stop hits ended NoRoom on verify.
            let d = run_one(b, mk_stop());
            assert!(!b.step().unwrap(), "finished slots must retire");
            (a, bb, c, d)
        });
    f_res.unwrap();
    assert_eq!(got_a, (want_a, true));
    assert_eq!(got_b, (want_b, true));
    assert_eq!(got_d, (want_d, true));
    assert_eq!(got_c, (want_c, true));
}
/// Builds Hy4 target and DFly graphs with custom contexts.
fn dfly_pair(t_ctx: u64, d_ctx: u64) -> (Graph, Graph, Graph, dfly::DflyConfig) {
    dfly_pair_ext(t_ctx, d_ctx, false)
}
/// Opens a 2-rank DFlash drafter with optional grid.
fn open_dflash_rank(
    dg: &Graph,
    r: &Recipe,
    s: &Settings,
    tr: Box<dyn tessera_engine::comm::Transport>,
    grid: Option<Box<dyn Sum>>,
) -> Drafter {
    let mut dr =
        Drafter::open_ranked(dg.clone(), 64, 4, 0, (r, s), two_place(false), tr, grid).unwrap();
    dr.load(&float_weights(dg, 199)).unwrap();
    dr
}
fn open_plain(g: &Graph, ctx: usize, r: &Recipe, s: &Settings, seed: u64) -> Engine {
    let mut e = Engine::open(g.clone(), ctx, r, s).unwrap();
    e.load(&float_weights(g, seed)).unwrap();
    e
}
fn open_local_dfly(g: &Graph, ctx: usize, mask: u32, r: &Recipe, s: &Settings) -> DflyDrafter {
    let mut dr = DflyDrafter::open(g.clone(), ctx, mask, r, s).unwrap();
    load_dfly(&mut dr, &float_weights(g, 19));
    dr
}
/// Larger DFly peer context stays within mapped `max_ctx` pages.
pub fn dfly_peer_larger_context() {
    let (plain_g, tg, dg, dcfg) = dfly_pair(64, 128);
    let p64: Vec<u32> = (0..64).map(|i| (i % 7) + 1).collect();
    let p8: Vec<u32> = (0..8).map(|i| ((i * 3) % 7) + 1).collect();
    let mut base = open_plain(&plain_g, 64, &Recipe::default(), &Settings::default(), 7);
    let want_p8 = gen_ids(&mut base, req(&p8, 6));
    let (recipe, settings) = (paged_recipe(), host_settings());
    let mut te = open_plain(&tg, 64, &recipe, &settings, 7);
    let mut dr = open_local_dfly(&dg, 128, dcfg.mask_token, &recipe, &settings);
    let mut non_greedy = req(&p64, 1);
    non_greedy.sampling.temperature = 0.7;
    non_greedy.sampling.seed = Some(42);
    let mut b = BatchDfly::new(&mut te, &mut dr).unwrap();
    assert!(b.reuse());
    // Concurrent slot 0 catches unmapped page-4 aliasing.
    let (cap0, cb0) = done_sink();
    let (cap1, cb1) = done_sink();
    b.submit(req(&p8, 6), cb0);
    b.submit(non_greedy, cb1);
    while b.step().unwrap() {}
    let ((t0, d0), (t1, d1)) = (cap0.lock().unwrap().clone(), cap1.lock().unwrap().clone());
    assert!(d0 && d1 && t1.len() == 1 && t0 == want_p8);
}
/// Dense DFly batches split activations exceeding aggregate drafter context.
pub fn dfly_batch_chunks_ctx() {
    let (plain_g, tg, dg, dcfg) = dfly_pair(128, 64);
    let p0: Vec<u32> = (0..40).map(|i| (i % 7) + 1).collect();
    let p1: Vec<u32> = (0..40).map(|i| ((i * 3 + 1) % 7) + 1).collect();
    let mut base = open_plain(&plain_g, 128, &Recipe::default(), &Settings::default(), 7);
    let (want0, want1) = (
        gen_ids(&mut base, req(&p0, 4)),
        gen_ids(&mut base, req(&p1, 4)),
    );
    let (recipe, settings) = (Recipe::default(), host_settings());
    let mut te = open_plain(&tg, 128, &recipe, &settings, 7);
    let mut dr = open_local_dfly(&dg, 64, dcfg.mask_token, &recipe, &settings);
    let mut b = BatchDfly::new(&mut te, &mut dr)
        .unwrap()
        .with_prefill_chunk(128);
    let (cap0, cb0) = done_sink();
    let (cap1, cb1) = done_sink();
    b.submit(req(&p0, 4), cb0);
    b.submit(req(&p1, 4), cb1);
    while b.step().unwrap() {}
    assert_eq!(*cap0.lock().unwrap(), (want0, true));
    assert_eq!(*cap1.lock().unwrap(), (want1, true));
}
/// Chunked DFly prefill preserves the last real KV row.
pub fn dfly_chunk_feed_tail() {
    let (plain_g, tg, dg, dcfg) = dfly_graphs();
    let p0: Vec<u32> = (0..12).map(|i| (i % 7) + 1).collect();
    let mut p1 = p0[..8].to_vec();
    p1.extend_from_slice(&[6, 5, 4, 3]);
    let mut base = open_plain(&plain_g, 64, &Recipe::default(), &Settings::default(), 7);
    let (want0, want1) = (
        gen_ids(&mut base, req(&p0, 4)),
        gen_ids(&mut base, req(&p1, 4)),
    );
    let (recipe, settings) = (paged_recipe(), host_settings());
    let mut te = open_plain(&tg, 64, &recipe, &settings, 7);
    let mut dr = open_local_dfly(&dg, 64, dcfg.mask_token, &recipe, &settings);
    let mut b = BatchDfly::new(&mut te, &mut dr)
        .unwrap()
        .with_prefill_chunk(8);
    assert!(b.reuse());
    assert_eq!(run_one(&mut b, req(&p0, 4)), (want0, true));
    assert_eq!(run_one(&mut b, req(&p1, 4)), (want1, true));
}
/// Multi-slot shared paged DFlash peers are rejected at open.
pub fn dflash_rejects_shared() {
    let (tg, dg, _) = dflash_pair();
    let mut recipe = paged_recipe();
    recipe.share_kept(64);
    let settings = host_settings();
    let mut te = open_plain(&tg, 64, &recipe, &settings, 197);
    let mut dr = Drafter::open(dg.clone(), 64, 4, 0, &recipe, &settings).unwrap();
    dr.load(&float_weights(&dg, 199)).unwrap();
    assert!(matches!(
        BatchDFlash::new(&mut te, &mut dr),
        Err(Error::Rows)
    ));
    assert!(matches!(Speculate::new(&mut te, &mut dr), Err(Error::Rows)));
}
/// 2-rank sharded DFlash and Engine unembed prep votes avoid deadlock.
pub fn tp_prep_vote_paths() {
    let (tg, dg, _) = dflash_pair();
    let (recipe, settings) = (Recipe::default(), host_settings());
    let open = |tg: Graph, dg: Graph, r: Recipe, s: Settings, sum, ctl| {
        let [ts, ds] = Drafter::share_transport(sum);
        let mut te =
            Engine::open_ranked(tg.clone(), 64, (&r, &s), two_place(false), ts, ctl).unwrap();
        te.load(&float_weights(&tg, 197)).unwrap();
        let mut dr =
            Drafter::open_ranked(dg.clone(), 64, 4, 0, (&r, &s), two_place(false), ds, None)
                .unwrap();
        dr.load(&float_weights(&dg, 199)).unwrap();
        (te, dr)
    };
    let [[s0, s1], [c0, c1]] = loopback_links();
    let (tg_f, dg_f, r_f, s_f) = (tg.clone(), dg.clone(), recipe.clone(), settings.clone());
    let f = std::thread::spawn(move || {
        let (mut te, mut dr) = open(tg_f, dg_f, r_f, s_f, Box::new(s1), Box::new(c1));
        dr.runner_mut().base_mut().budget = Some(1);
        let taps = vec![0.1f32; 4 * dr.tap_width()];
        let w = dr.draft_wants();
        let d_err = dr.run_taps_synced(&mut te, 0, 1, 4, 0, TapsIn::Host(&taps), w);
        // Rank-local host-width mismatch before unembed submit.
        let t_err = Hooks::pick_hidden_ext(&mut te, None, Some(&[0.0]), 1, None, false);
        (d_err.is_err(), t_err.is_err())
    });
    let (mut te, mut dr) = open(tg, dg, recipe, settings, Box::new(s0), Box::new(c0));
    let taps = vec![0.1f32; 4 * dr.tap_width()];
    let w = dr.draft_wants();
    let d_res = dr.run_taps_synced(&mut te, 0, 1, 4, 0, TapsIn::Host(&taps), w);
    let hid = vec![0.1f32; dr.tap_width() / 2];
    let t_res = Hooks::pick_hidden_ext(&mut te, None, Some(&hid), 1, None, false);
    let (fd, ft) = f.join().unwrap();
    assert!(fd && ft);
    assert!(matches!(
        d_res,
        Err(Error::Run(tessera_run::Error::OverBudget { .. }))
    ));
    assert!(t_res.is_err());
}
/// Solo DFly and MTP map shared pages, rejecting tiered.
pub fn solo_rejects_shared() {
    let (plain_g, tg, dg, dcfg) = dfly_graphs();
    let prompt: Vec<u32> = (0..20).map(|i| (i % 7) + 1).collect();
    let mut base = open_plain(&plain_g, 64, &Recipe::default(), &Settings::default(), 7);
    let want = gen_ids(&mut base, req(&prompt, 4));
    let mut recipe = paged_recipe();
    recipe.share_kept(64);
    let settings = host_settings();
    let mut te = open_plain(&tg, 64, &recipe, &settings, 7);
    let mut dr = open_local_dfly(&dg, 64, dcfg.mask_token, &recipe, &settings);
    let mut s = DflySpeculate::new(&mut te, &mut dr).unwrap();
    let mut toks = Vec::new();
    s.generate(req(&prompt, 4), &mut |ev| {
        if let Event::Token(t) = ev {
            toks.push(t);
        }
        true
    })
    .unwrap();
    assert_eq!(toks, want);
    assert_solo_tiered_rejected(&recipe, &settings, false);
}
fn assert_solo_tiered_rejected(recipe: &Recipe, settings: &Settings, on_target: bool) {
    let tier = |lanes: &mut tessera_engine_hooks::Lanes| {
        let p = lanes.pages();
        lanes.enable_tier(p, Box::new(tessera_engine::kv::Aged::default()));
    };
    let (_, tg, dg, dcfg) = dfly_graphs();
    let mut te = Engine::open(tg, 64, recipe, settings).unwrap();
    let mut dr = DflyDrafter::open(dg, 64, dcfg.mask_token, recipe, settings).unwrap();
    tier(
        if on_target {
            te.lanes_mut()
        } else {
            dr.lanes_mut()
        }
        .unwrap(),
    );
    assert!(matches!(
        DflySpeculate::new(&mut te, &mut dr),
        Err(Error::Rows)
    ));
    let (mtp_tg, mtp_dg, _) = mtp_pair();
    let mut m_te = Engine::open(mtp_tg, 64, recipe, settings).unwrap();
    let mut m_dr = MtpDrafter::open(mtp_dg, 64, recipe, settings).unwrap();
    tier(
        if on_target {
            m_te.lanes_mut()
        } else {
            m_dr.lanes_mut()
        }
        .unwrap(),
    );
    assert!(matches!(
        MtpSpeculate::new(&mut m_te, &mut m_dr, 2),
        Err(Error::Rows)
    ));
}
/// Ranked overlap stays off and mismatched layouts reject symmetrically.
pub fn tp_overlap_and_layout() {
    let (tg, dg, _) = dflash_pair();
    let settings = host_settings();
    let paged = paged_recipe();
    let dense = Recipe::default();
    let [[s0, s1], [c0, c1]] = loopback_links();
    let (dg_f, s_f, p_f) = (dg.clone(), settings.clone(), paged.clone());
    let f = std::thread::spawn(move || {
        let mut dr = Drafter::open_ranked(
            dg_f.clone(),
            64,
            4,
            0,
            (&Recipe::default(), &s_f),
            two_place(false),
            Box::new(s1),
            None,
        )
        .unwrap();
        dr.set_dedicated_sum(true);
        let ov = dr.supports_overlap();
        let bad = Drafter::open_ranked(
            dg_f,
            64,
            4,
            0,
            (&p_f, &s_f),
            two_place(false),
            Box::new(c1),
            None,
        )
        .is_err();
        (ov, bad)
    });
    let mut dr0 = Drafter::open_ranked(
        dg.clone(),
        64,
        4,
        0,
        (&dense, &settings),
        two_place(false),
        Box::new(s0),
        None,
    )
    .unwrap();
    dr0.set_dedicated_sum(true);
    let ov0 = dr0.supports_overlap();
    let bad0 = Drafter::open_ranked(
        dg,
        64,
        4,
        0,
        (&dense, &settings),
        two_place(false),
        Box::new(c0),
        None,
    )
    .is_err();
    let (ov1, bad1) = f.join().unwrap();
    assert!(!ov0 && !ov1 && bad0 && bad1);
    // Sampled BatchDFlash prefill agrees taps on non-fast-greedy path.
    let [[s0, s1], [c0, c1]] = loopback_links();
    let (tg_f, dg_f, r_f, s_f) = (tg.clone(), dflash_pair().1, dense.clone(), settings.clone());
    let f = std::thread::spawn(move || {
        let [ts, ds] = Drafter::share_transport(Box::new(s1));
        let mut te = open_target(&tg_f, 197, (&r_f, &s_f), ts, Box::new(c1));
        let mut dr = Drafter::open_ranked(
            dg_f.clone(),
            64,
            4,
            0,
            (&r_f, &s_f),
            two_place(false),
            ds,
            None,
        )
        .unwrap();
        dr.load(&float_weights(&dg_f, 199)).unwrap();
        BatchDFlash::new(&mut te, &mut dr).unwrap().follow()
    });
    let [ts, ds] = Drafter::share_transport(Box::new(s0));
    let mut te = open_target(&tg, 197, (&dense, &settings), ts, Box::new(c0));
    let dg0 = dflash_pair().1;
    let mut dr = Drafter::open_ranked(
        dg0.clone(),
        64,
        4,
        0,
        (&dense, &settings),
        two_place(false),
        ds,
        None,
    )
    .unwrap();
    dr.load(&float_weights(&dg0, 199)).unwrap();
    let mut b = BatchDFlash::new(&mut te, &mut dr).unwrap();
    let mut r = req(&[1, 2, 3, 4, 1, 2, 3, 4], 4);
    r.logprobs = Some(1);
    let (cap, cb) = done_sink();
    b.submit(r, cb);
    while b.step().unwrap() {}
    drop(b);
    let _ = te.dismiss();
    f.join().unwrap().unwrap();
    let (toks, done) = cap.lock().unwrap().clone();
    assert!(done && toks.len() == 4);
}
/// Asymmetric pre-runner open failure exits both ranks cleanly.
pub fn tp_open_early_err() {
    let (mtp_tg, mtp_dg, _) = mtp_pair();
    let settings = host_settings();
    let dense = Recipe::default();
    let [[s0, s1], [c0, c1]] = loopback_links();
    let (tg_f, dg_f, r_f, s_f) = (
        mtp_tg.clone(),
        mtp_dg.clone(),
        dense.clone(),
        settings.clone(),
    );
    let f = std::thread::spawn(move || {
        let [ts, ds] = Drafter::share_transport(Box::new(s1));
        let mut te = open_target(&tg_f, 197, (&r_f, &s_f), ts, Box::new(c1));
        let res = MtpDrafter::open_ranked(dg_f, 64, (&r_f, &s_f), two_place(false), ds);
        let ok = matches!(res, Err(Error::Run(tessera_run::Error::RankOrder)));
        let _ = te.follow();
        ok
    });
    let [ts, ds] = Drafter::share_transport(Box::new(s0));
    let mut te = open_target(&mtp_tg, 197, (&dense, &settings), ts, Box::new(c0));
    let res = MtpDrafter::open_ranked(mtp_dg, 1, (&dense, &settings), two_place(false), ds);
    let _ = te.dismiss();
    assert!(matches!(res, Err(Error::Rows)));
    assert!(f.join().unwrap());
}
/// Solo MTP skips tail prefill when prompt exceeds mapped pages.
pub fn solo_mtp_prompt_cap() {
    let (mtp_tg, mtp_dg, _) = mtp_pair();
    let settings = host_settings();
    let dense = Recipe::default();
    let prompt: Vec<u32> = (0..40).map(|i| (i % 7) + 1).collect();
    let mut base = Engine::open(mtp_tg.clone(), 64, &dense, &settings).unwrap();
    base.load(&float_weights(&mtp_tg, 23)).unwrap();
    let want = gen_ids(&mut base, req(&prompt, 4));
    let mut recipe = paged_recipe();
    recipe.share_kept(64);
    let mut te = Engine::open(mtp_tg.clone(), 64, &dense, &settings).unwrap();
    te.load(&float_weights(&mtp_tg, 23)).unwrap();
    let mut dr = MtpDrafter::open(mtp_dg.clone(), 64, &recipe, &settings).unwrap();
    dr.load(&float_weights(&mtp_dg, 29)).unwrap();
    dr.lanes_mut().unwrap().set_pool(2);
    assert_eq!(dr.lanes().unwrap().pages() * dr.lanes().unwrap().page, 32);
    let mut toks = Vec::new();
    let stats = MtpSpeculate::new(&mut te, &mut dr, 2)
        .unwrap()
        .generate(req(&prompt, 4), &mut |ev| {
            if let Event::Token(t) = ev {
                toks.push(t);
            }
            true
        })
        .unwrap();
    assert_eq!(toks, want);
    assert_eq!(stats.drafted, 0);
}
/// Grid whose trailing `check()` fails after all crossings finish.
struct FailCheckSum(bool);
impl Sum for FailCheckSum {
    fn sum(&mut self, _: u64, _: u64, _: usize, _: DType) -> Result<(), RunError> {
        Ok(())
    }
    fn check(&mut self) -> Result<(), RunError> {
        if self.0 {
            Err(RunError::Sizing)
        } else {
            Ok(())
        }
    }
}
/// Rank-1 post-cross submit failure exits both ranks without deadlock.
pub fn tp_submit_fail_sync() {
    let t0 = std::time::Instant::now();
    let (mtp_tg, mtp_dg, _) = mtp_pair();
    let (recipe, settings) = (Recipe::default(), host_settings());
    let [[s0, s1], [c0, c1]] = loopback_links();
    let (tg_f, dg_f, r_f, s_f) = (
        mtp_tg.clone(),
        mtp_dg.clone(),
        recipe.clone(),
        settings.clone(),
    );
    let f = std::thread::spawn(move || {
        let [ts, ds] = Drafter::share_transport(Box::new(s1));
        let mut place = two_place(false);
        place.grid = Some(Box::new(FailCheckSum(true)));
        let mut te =
            Engine::open_ranked(tg_f.clone(), 64, (&r_f, &s_f), place, ts, Box::new(c1)).unwrap();
        te.load(&float_weights(&tg_f, 23)).unwrap();
        let mut dr =
            MtpDrafter::open_ranked(dg_f.clone(), 64, (&r_f, &s_f), two_place(false), ds).unwrap();
        dr.load(&float_weights(&dg_f, 29)).unwrap();
        BatchMtp::new(&mut te, &mut dr, 2).unwrap().follow()
    });
    let [ts, ds] = Drafter::share_transport(Box::new(s0));
    let mut p0 = two_place(false);
    p0.grid = Some(Box::new(FailCheckSum(false)));
    let mut te = Engine::open_ranked(
        mtp_tg.clone(),
        64,
        (&recipe, &settings),
        p0,
        ts,
        Box::new(c0),
    )
    .unwrap();
    te.load(&float_weights(&mtp_tg, 23)).unwrap();
    let mut dr = MtpDrafter::open_ranked(
        mtp_dg.clone(),
        64,
        (&recipe, &settings),
        two_place(false),
        ds,
    )
    .unwrap();
    dr.load(&float_weights(&mtp_dg, 29)).unwrap();
    let lead = {
        let mut b = BatchMtp::new(&mut te, &mut dr, 2).unwrap();
        b.submit(req(&[1, 2, 3, 4], 2), Box::new(|_| true));
        b.step()
    };
    // Join follower while both transports remain live.
    let fol = f.join().unwrap();
    assert!(matches!(fol, Err(Error::Run(RunError::Sizing))), "{fol:?}");
    assert!(
        matches!(lead, Err(Error::Run(RunError::RankOrder))),
        "{lead:?}"
    );
    drop((te, dr));
    // Also cover drafter `exec_entry_with` post-cross submit failure.
    let (tg, dg, _) = dflash_pair();
    let [[s0, s1], [c0, c1]] = loopback_links();
    let (tg_f, dg_f, r_f, s_f) = (tg.clone(), dg.clone(), recipe.clone(), settings.clone());
    let f = std::thread::spawn(move || {
        let [ts, ds] = Drafter::share_transport(Box::new(s1));
        let mut te = open_target(&tg_f, 197, (&r_f, &s_f), ts, Box::new(c1));
        let mut dr = open_dflash_rank(&dg_f, &r_f, &s_f, ds, Some(Box::new(FailCheckSum(true))));
        let taps = vec![0.1f32; 4 * dr.tap_width()];
        let w = dr.draft_wants();
        dr.run_taps_synced(&mut te, 0, 1, 4, 0, TapsIn::Host(&taps), w)
    });
    let [ts, ds] = Drafter::share_transport(Box::new(s0));
    let mut te = open_target(&tg, 197, (&recipe, &settings), ts, Box::new(c0));
    let mut dr = open_dflash_rank(
        &dg,
        &recipe,
        &settings,
        ds,
        Some(Box::new(FailCheckSum(false))),
    );
    let taps = vec![0.1f32; 4 * dr.tap_width()];
    let w = dr.draft_wants();
    let d_lead = dr.run_taps_synced(&mut te, 0, 1, 4, 0, TapsIn::Host(&taps), w);
    let d_fol = f.join().unwrap();
    assert!(
        matches!(d_fol, Err(Error::Run(RunError::Sizing))),
        "{d_fol:?}"
    );
    assert!(
        matches!(d_lead, Err(Error::Run(RunError::RankOrder))),
        "{d_lead:?}"
    );
    assert!(t0.elapsed().as_secs() < 5);
    drop((te, dr));
}
/// Solo DFly TP visual request avoids duplicate SET_VISUAL broadcasts.
pub fn tp_dfly_solo_visual() {
    let (plain_g, tg, dg, dcfg) = dfly_pair_ext(64, 64, true);
    let hidden = dcfg.hidden as usize;
    let vis = VisualPrompt {
        embeddings: (0..2 * hidden)
            .map(|i| if i % 2 == 0 { 2.5 } else { -1.5 })
            .collect(),
        hidden,
        spans: vec![VisualSpan {
            pos: 1,
            len: 2,
            embed_off: 0,
            grid_h: 1,
            grid_w: 2,
            row_stride: 2,
        }],
    };
    let mk_vis = || {
        let mut r = req(&[2, 9, 9, 4, 1, 3], 4);
        r.visual = Some(vis.clone());
        r
    };
    let mk_txt = || req(&[2, 5, 6, 4], 3);
    let (recipe, settings) = (Recipe::default(), host_settings());
    let mut base = Engine::open(plain_g.clone(), 64, &recipe, &settings).unwrap();
    base.load(&float_weights(&plain_g, 7)).unwrap();
    let want_vis = gen_ids(&mut base, mk_vis());
    let want_txt = gen_ids(&mut base, mk_txt());
    let [[s0, s1], [c0, c1]] = loopback_links();
    let (tg_f, dg_f, r_f, s_f, mask) = (
        tg.clone(),
        dg.clone(),
        recipe.clone(),
        settings.clone(),
        dcfg.mask_token,
    );
    let f = std::thread::spawn(move || {
        let [ts, ds] = Drafter::share_transport(Box::new(s1));
        let mut te = open_target(&tg_f, 7, (&r_f, &s_f), ts, Box::new(c1));
        let mut dr =
            DflyDrafter::open_ranked(dg_f.clone(), 64, mask, (&r_f, &s_f), two_place(false), ds)
                .unwrap();
        load_dfly(&mut dr, &float_weights(&dg_f, 19));
        DflySpeculate::new(&mut te, &mut dr).unwrap().follow()
    });
    let [ts, ds] = Drafter::share_transport(Box::new(s0));
    let mut te = open_target(&tg, 7, (&recipe, &settings), ts, Box::new(c0));
    let mut dr = DflyDrafter::open_ranked(
        dg.clone(),
        64,
        dcfg.mask_token,
        (&recipe, &settings),
        two_place(false),
        ds,
    )
    .unwrap();
    load_dfly(&mut dr, &float_weights(&dg, 19));
    let (mut got_vis, mut got_txt) = (Vec::new(), Vec::new());
    {
        let mut s = DflySpeculate::new(&mut te, &mut dr).unwrap();
        s.generate(mk_vis(), &mut |ev| {
            if let Event::Token(t) = ev {
                got_vis.push(t);
            }
            true
        })
        .unwrap();
        s.generate(mk_txt(), &mut |ev| {
            if let Event::Token(t) = ev {
                got_txt.push(t);
            }
            true
        })
        .unwrap();
    }
    te.dismiss().unwrap();
    f.join().unwrap().unwrap();
    assert_eq!(got_vis, want_vis);
    assert_eq!(got_txt, want_txt);
}
/// Solo speculative wrappers reject tiered targets at new and runtime.
pub fn solo_target_tiered() {
    let mut recipe = paged_recipe();
    recipe.share_kept(64);
    let settings = host_settings();
    assert_solo_tiered_rejected(&recipe, &settings, true);
    // Single-rank tiered targets fail at solo `Speculate::new`.
    let (d_tg, d_dg, _) = dflash_pair();
    let dense = Recipe::default();
    let mut d_te = Engine::open(d_tg, 64, &recipe, &settings).unwrap();
    let mut d_dr = Drafter::open(d_dg, 64, 4, 0, &dense, &settings).unwrap();
    let tp = d_te.lanes().unwrap().pages();
    d_te.lanes_mut()
        .unwrap()
        .enable_tier(tp, Box::new(tessera_engine::kv::Aged::default()));
    assert!(matches!(
        Speculate::new(&mut d_te, &mut d_dr),
        Err(Error::Rows)
    ));
}
/// Solo MTP depth and post-open DFlash settings agree across ranks.
pub fn tp_solo_cfg_agree() {
    let (mtp_tg, mtp_dg, _) = mtp_pair();
    let (recipe, settings) = (Recipe::default(), host_settings());
    let open_mtp = |tg: &Graph, dg: &Graph, r: &Recipe, st: &Settings, s, c| {
        let [ts, ds] = Drafter::share_transport(Box::new(s));
        let te = open_target(tg, 23, (r, st), ts, Box::new(c));
        let mut dr =
            MtpDrafter::open_ranked(dg.clone(), 64, (r, st), two_place(false), ds).unwrap();
        dr.load(&float_weights(dg, 29)).unwrap();
        (te, dr)
    };
    let [[s0, s1], [c0, c1]] = loopback_links();
    let (tg_f, dg_f, r_f, s_f) = (
        mtp_tg.clone(),
        mtp_dg.clone(),
        recipe.clone(),
        settings.clone(),
    );
    let f = std::thread::spawn(move || {
        let (mut te, mut dr) = open_mtp(&tg_f, &dg_f, &r_f, &s_f, s1, c1);
        matches!(
            MtpSpeculate::new(&mut te, &mut dr, 1).unwrap().follow(),
            Err(Error::Rows)
        )
    });
    let (mut te, mut dr) = open_mtp(&mtp_tg, &mtp_dg, &recipe, &settings, s0, c0);
    let lead_err = matches!(
        MtpSpeculate::new(&mut te, &mut dr, 2)
            .unwrap()
            .generate(req(&[1, 2, 3, 4], 2), &mut |_| true),
        Err(Error::Rows)
    );
    assert!(f.join().unwrap() && lead_err);
    drop((te, dr));
    // Post-open DFlash `set_stage_cap` mismatch exits both ranks cleanly.
    let (tg, dg, _) = dflash_pair();
    let [[s0, s1], [c0, c1]] = loopback_links();
    let (tg_f, dg_f, r_f, s_f) = (tg.clone(), dg.clone(), recipe.clone(), settings.clone());
    let f = std::thread::spawn(move || {
        let [ts, ds] = Drafter::share_transport(Box::new(s1));
        let mut te = open_target(&tg_f, 197, (&r_f, &s_f), ts, Box::new(c1));
        let mut dr = open_dflash_rank(&dg_f, &r_f, &s_f, ds, None);
        dr.set_stage_cap(0);
        matches!(
            Speculate::new(&mut te, &mut dr).unwrap().follow(),
            Err(Error::Rows)
        )
    });
    let [ts, ds] = Drafter::share_transport(Box::new(s0));
    let mut te = open_target(&tg, 197, (&recipe, &settings), ts, Box::new(c0));
    let mut dr = open_dflash_rank(&dg, &recipe, &settings, ds, None);
    dr.set_stage_cap(64);
    let lead_err = matches!(
        Speculate::new(&mut te, &mut dr)
            .unwrap()
            .generate(req(&[1, 2, 3, 4], 2), &mut |_| true),
        Err(Error::Rows)
    );
    assert!(f.join().unwrap() && lead_err);
    drop((te, dr));
}
/// Unequal solo target context and permuted D2T reject symmetrically.
pub fn tp_solo_preflight() {
    let t0 = std::time::Instant::now();
    let (tg, dg, _) = dflash_pair();
    let (recipe, settings) = (Recipe::default(), host_settings());
    let prompt: Vec<u32> = (0..33).map(|i| (i % 7) + 1).collect();
    let [[s0, s1], [c0, c1]] = loopback_links();
    let (tg_f, dg_f, r_f, s_f) = (tg.clone(), dg.clone(), recipe.clone(), settings.clone());
    let f = std::thread::spawn(move || {
        let [ts, ds] = Drafter::share_transport(Box::new(s1));
        let mut te = Engine::open_ranked(
            tg_f.clone(),
            32,
            (&r_f, &s_f),
            two_place(false),
            ts,
            Box::new(c1),
        )
        .unwrap();
        te.load(&float_weights(&tg_f, 197)).unwrap();
        let mut dr = open_dflash_rank(&dg_f, &r_f, &s_f, ds, None);
        matches!(
            Speculate::new(&mut te, &mut dr).unwrap().follow(),
            Err(Error::Rows)
        )
    });
    let [ts, ds] = Drafter::share_transport(Box::new(s0));
    let mut te = open_target(&tg, 197, (&recipe, &settings), ts, Box::new(c0));
    let mut dr = open_dflash_rank(&dg, &recipe, &settings, ds, None);
    let lead_err = matches!(
        Speculate::new(&mut te, &mut dr)
            .unwrap()
            .generate(req(&prompt, 2), &mut |_| true),
        Err(Error::Rows)
    );
    assert!(f.join().unwrap() && lead_err);
    drop((te, dr));
    // Equal-length permuted D2T tables reject in solo preflight.
    super::tp_solo_edge::assert_d2t_perm_rejected(true);
    assert!(t0.elapsed().as_secs() < 5);
}
