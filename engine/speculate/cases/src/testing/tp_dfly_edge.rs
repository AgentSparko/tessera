//! Edge-case regression tests for DFly capped pools and peer context.
use super::drive::{Lockstep, Solo};
use super::ranks;
use super::tp_kv_grow::{
    DflyTp, dflash_pair, dflash_rank, dfly_graphs, dfly_pair_ext, dfly_rank, done_sink, greedy,
    load_dfly, lockstep, mtp_pair, mtp_rank, open_target, paged_recipe, ramp, rejects, run_dfly_tp,
    tier,
};
use crate::testing::run_all;
use tessera_engine::testing::{collect_ids, float_weights, gen_ids, host_settings, req, two_place};
use tessera_engine::{Engine, Event, Graph, Recipe, Request, Settings};
use tessera_engine_hooks::{Error, Hooks, TapsIn, VisualPrompt, VisualSpan};
use tessera_graph::DType;
use tessera_run::{Error as RunError, Sum};
use tessera_speculate::{
    BatchDFlash, BatchDfly, BatchMtp, DflyDrafter, DflySpeculate, Drafter, MtpDrafter,
    MtpSpeculate, Speculate,
};
/// Token ids of an answer and whether it finished.
fn toks_done(evs: &[Event]) -> (Vec<u32>, bool) {
    let done = evs.iter().any(|e| matches!(e, Event::Done(_)));
    (collect_ids(evs), done)
}
/// Runs one DFly request and returns tokens and completion.
fn run_one(b: &mut BatchDfly<'_>, ask: Request) -> (Vec<u32>, bool) {
    toks_done(&run_all(b, vec![ask])[0])
}
/// 2-rank capped 1-page `BatchDfly` finishes fitting tokens without aborting.
pub fn dfly_capped_fits_final() {
    let (plain_g, tg, dg, dcfg) = dfly_graphs();
    let (p13, p12) = (ramp(13, 1), ramp(12, 2));
    let mut base = open_plain(&plain_g, 64, &Recipe::default(), &Settings::default(), 7);
    let want_a = gen_ids(&mut base, req(&p13, 1));
    let want_b = gen_ids(&mut base, req(&p12, 2));
    let want_c = gen_ids(&mut base, req(&p12, 4));
    let mk_stop = || {
        let mut r = req(&p12, 3);
        r.stop = vec![want_c[1]];
        r
    };
    let want_d = gen_ids(&mut base, mk_stop());
    let tp = DflyTp {
        pool: Some(1),
        cap: Some(1),
        reuse: [true; 2],
        drift: false,
    };
    let ((got_a, got_b, got_c, got_d), _, _, f_res, _, _) =
        run_dfly_tp((&tg, &dg, dcfg.mask_token), tp, |b| {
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
    let (plain_g, tg, dg, dcfg) = dfly_pair_ext(64, 128, false);
    let p8 = ramp(8, 3);
    let want_p8 = greedy(&plain_g, 7, &Settings::default(), [req(&p8, 6)]).remove(0);
    let (recipe, settings) = (paged_recipe(), host_settings());
    let mut te = open_plain(&tg, 64, &recipe, &settings, 7);
    let mut dr = open_local_dfly(&dg, 128, dcfg.mask_token, &recipe, &settings);
    let mut non_greedy = req(&ramp(64, 1), 1);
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
    let (plain_g, tg, dg, dcfg) = dfly_pair_ext(128, 64, false);
    let p0 = ramp(40, 1);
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
    let got = run_all(&mut b, vec![req(&p0, 4), req(&p1, 4)]);
    for (evs, want) in got.iter().zip([want0, want1]) {
        assert_eq!(toks_done(evs), (want, true));
    }
}
/// Chunked DFly prefill preserves the last real KV row.
pub fn dfly_chunk_feed_tail() {
    let (plain_g, tg, dg, dcfg) = dfly_graphs();
    let p0 = ramp(12, 1);
    let mut p1 = p0[..8].to_vec();
    p1.extend_from_slice(&[6, 5, 4, 3]);
    let asks = || [req(&p0, 4), req(&p1, 4)];
    let want = greedy(&plain_g, 7, &Settings::default(), asks());
    let (recipe, settings) = (paged_recipe(), host_settings());
    let mut te = open_plain(&tg, 64, &recipe, &settings, 7);
    let mut dr = open_local_dfly(&dg, 64, dcfg.mask_token, &recipe, &settings);
    let mut b = BatchDfly::new(&mut te, &mut dr)
        .unwrap()
        .with_prefill_chunk(8);
    assert!(b.reuse());
    for (ask, want) in asks().into_iter().zip(want) {
        assert_eq!(run_one(&mut b, ask), (want, true));
    }
}
/// Multi-slot shared paged DFlash peers are rejected at open.
pub fn dflash_rejects_shared() {
    let (tg, dg) = dflash_pair();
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
/// Host taps for one 4-row synced drafter run.
fn run_taps(te: &mut Engine, dr: &mut Drafter) -> Result<(), Error> {
    let taps = vec![0.1f32; 4 * dr.tap_width()];
    let w = dr.draft_wants();
    dr.run_taps_synced(te, 0, 1, 4, 0, TapsIn::Host(&taps), w)
        .map(drop)
}
/// 2-rank sharded DFlash and Engine unembed prep votes avoid deadlock.
pub fn tp_prep_vote_paths() {
    let (tg, dg) = dflash_pair();
    let (recipe, settings) = (Recipe::default(), host_settings());
    let opts = (&recipe, &recipe, &settings);
    let (lead, fol) = ranks(
        |_, s, c| dflash_rank((&tg, &dg), (197, Some(199)), opts, (s, c)),
        |(te, dr)| {
            let d_res = run_taps(te, dr);
            let hid = vec![0.1f32; dr.tap_width() / 2];
            (
                d_res,
                Hooks::pick_hidden_ext(te, None, Some(&hid), 1, None, false),
            )
        },
        |(te, dr)| {
            dr.runner_mut().base_mut().budget = Some(1);
            let d_err = run_taps(te, dr);
            // Rank-local host-width mismatch before unembed submit.
            let t_err = Hooks::pick_hidden_ext(te, None, Some(&[0.0]), 1, None, false);
            (d_err.is_err(), t_err.is_err())
        },
    );
    assert!(fol.0 && fol.1);
    assert!(matches!(
        lead.0,
        Err(Error::Run(RunError::OverBudget { .. }))
    ));
    assert!(lead.1.is_err());
}
/// Solo DFly and MTP map shared pages, rejecting tiered.
pub fn solo_rejects_shared() {
    let (plain_g, tg, dg, dcfg) = dfly_graphs();
    let prompt = ramp(20, 1);
    let want = greedy(&plain_g, 7, &Settings::default(), [req(&prompt, 4)]).remove(0);
    let mut recipe = paged_recipe();
    recipe.share_kept(64);
    let settings = host_settings();
    let mut te = open_plain(&tg, 64, &recipe, &settings, 7);
    let mut dr = open_local_dfly(&dg, 64, dcfg.mask_token, &recipe, &settings);
    let toks = DflySpeculate::new(&mut te, &mut dr)
        .unwrap()
        .ids(req(&prompt, 4));
    assert_eq!(toks, want);
    assert_solo_tiered_rejected(&recipe, &settings, false);
}
fn assert_solo_tiered_rejected(recipe: &Recipe, settings: &Settings, on_target: bool) {
    let tiered = |lanes: Option<&mut tessera_engine_hooks::Lanes>| {
        let lanes = lanes.unwrap();
        let p = lanes.pages();
        tier(lanes, p);
    };
    let (_, tg, dg, dcfg) = dfly_graphs();
    let mut te = Engine::open(tg, 64, recipe, settings).unwrap();
    let mut dr = DflyDrafter::open(dg, 64, dcfg.mask_token, recipe, settings).unwrap();
    tiered(if on_target {
        te.lanes_mut()
    } else {
        dr.lanes_mut()
    });
    assert!(matches!(
        DflySpeculate::new(&mut te, &mut dr),
        Err(Error::Rows)
    ));
    let (mtp_tg, mtp_dg) = mtp_pair();
    let mut m_te = Engine::open(mtp_tg, 64, recipe, settings).unwrap();
    let mut m_dr = MtpDrafter::open(mtp_dg, 64, recipe, settings).unwrap();
    tiered(if on_target {
        m_te.lanes_mut()
    } else {
        m_dr.lanes_mut()
    });
    assert!(matches!(
        MtpSpeculate::new(&mut m_te, &mut m_dr, 2),
        Err(Error::Rows)
    ));
}
/// Ranked overlap stays off and mismatched layouts reject symmetrically.
pub fn tp_overlap_and_layout() {
    let (tg, dg) = dflash_pair();
    let settings = host_settings();
    let paged = paged_recipe();
    let dense = Recipe::default();
    let open = |rank, s: tessera_engine::comm::Sockets, c: tessera_engine::comm::Sockets| {
        let o = (&dense, &settings);
        let mut dr =
            Drafter::open_ranked(dg.clone(), 64, 4, 0, o, two_place(false), Box::new(s), None)
                .unwrap();
        dr.set_dedicated_sum(true);
        let ov = dr.supports_overlap();
        let bad_r = if rank == 0 { &dense } else { &paged };
        let bad = Drafter::open_ranked(
            dg.clone(),
            64,
            4,
            0,
            (bad_r, &settings),
            two_place(false),
            Box::new(c),
            None,
        );
        (dr, (ov, bad.is_err()))
    };
    let (l, f) = ranks(open, |r| r.1, |r| r.1);
    assert!(!l.0 && !f.0 && l.1 && f.1);
    // Sampled BatchDFlash prefill agrees taps on non-fast-greedy path.
    let opts = (&dense, &dense, &settings);
    let (got, f) = ranks(
        |_, s, c| dflash_rank((&tg, &dg), (197, Some(199)), opts, (s, c)),
        |(te, dr)| {
            let mut b = BatchDFlash::new(te, dr).unwrap();
            let mut r = req(&[1, 2, 3, 4, 1, 2, 3, 4], 4);
            r.logprobs = Some(1);
            let (cap, cb) = done_sink();
            b.submit(r, cb);
            while b.step().unwrap() {}
            drop(b);
            let _ = te.dismiss();
            cap.lock().unwrap().clone()
        },
        |(te, dr)| BatchDFlash::new(te, dr).unwrap().follow(),
    );
    f.unwrap();
    assert!(got.1 && got.0.len() == 4);
}
/// Asymmetric pre-runner open failure exits both ranks cleanly.
pub fn tp_open_early_err() {
    let (mtp_tg, mtp_dg) = mtp_pair();
    let (dense, settings) = (Recipe::default(), host_settings());
    let open = |rank, s, c: tessera_engine::comm::Sockets| {
        let [ts, ds] = Drafter::share_transport(Box::new(s));
        let te = open_target(&mtp_tg, 197, (&dense, &settings), ts, Box::new(c));
        let ctx = if rank == 0 { 1 } else { 64 };
        let o = (&dense, &settings);
        let res = MtpDrafter::open_ranked(mtp_dg.clone(), ctx, o, two_place(false), ds);
        (te, res.map(drop))
    };
    let (lead, fol) = ranks(
        open,
        |(te, res)| {
            let _ = te.dismiss();
            std::mem::replace(res, Ok(()))
        },
        |(te, res)| {
            let ok = matches!(res, Err(Error::Run(RunError::RankOrder)));
            let _ = te.follow();
            ok
        },
    );
    assert!(matches!(lead, Err(Error::Rows)));
    assert!(fol);
}
/// Solo MTP skips tail prefill when prompt exceeds mapped pages.
pub fn solo_mtp_prompt_cap() {
    let (mtp_tg, mtp_dg) = mtp_pair();
    let settings = host_settings();
    let dense = Recipe::default();
    let prompt = ramp(40, 1);
    let want = greedy(&mtp_tg, 23, &settings, [req(&prompt, 4)]).remove(0);
    let mut recipe = paged_recipe();
    recipe.share_kept(32);
    let mut te = open_plain(&mtp_tg, 64, &dense, &settings, 23);
    let mut dr = MtpDrafter::open(mtp_dg.clone(), 32, &recipe, &settings).unwrap();
    dr.load(&float_weights(&mtp_dg, 29)).unwrap();
    dr.lanes_mut().unwrap().set_pool(2);
    assert_eq!(dr.lanes().unwrap().pages() * dr.lanes().unwrap().page, 32);
    let (evs, stats) = MtpSpeculate::new(&mut te, &mut dr, 2)
        .unwrap()
        .answer(req(&prompt, 4));
    assert_eq!(collect_ids(&evs), want);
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
    let (mtp_tg, mtp_dg) = mtp_pair();
    let (recipe, settings) = (Recipe::default(), host_settings());
    let open = |rank, s, c| {
        let [ts, ds] = Drafter::share_transport(Box::new(s));
        let mut place = two_place(false);
        place.grid = Some(Box::new(FailCheckSum(rank == 1)));
        let mut te = Engine::open_ranked(
            mtp_tg.clone(),
            64,
            (&recipe, &settings),
            place,
            ts,
            Box::new(c),
        )
        .unwrap();
        te.load(&float_weights(&mtp_tg, 23)).unwrap();
        let o = (&recipe, &settings);
        let mut dr = MtpDrafter::open_ranked(mtp_dg.clone(), 64, o, two_place(false), ds).unwrap();
        dr.load(&float_weights(&mtp_dg, 29)).unwrap();
        (te, dr)
    };
    let [lead, fol] = lockstep(open, req(&[1, 2, 3, 4], 2), |(te, dr), r| {
        BatchMtp::new(te, dr, 2).unwrap().lockstep(r)
    });
    assert!(matches!(fol, Err(Error::Run(RunError::Sizing))), "{fol:?}");
    assert!(
        matches!(lead, Err(Error::Run(RunError::RankOrder))),
        "{lead:?}"
    );
    // Also cover drafter `exec_entry_with` post-cross submit failure.
    let (tg, dg) = dflash_pair();
    let open = |rank, s, c| {
        let [ts, ds] = Drafter::share_transport(Box::new(s));
        let te = open_target(&tg, 197, (&recipe, &settings), ts, Box::new(c));
        let grid: Option<Box<dyn Sum>> = Some(Box::new(FailCheckSum(rank == 1)));
        let o = (&recipe, &settings);
        let mut dr =
            Drafter::open_ranked(dg.clone(), 64, 4, 0, o, two_place(false), ds, grid).unwrap();
        dr.load(&float_weights(&dg, 199)).unwrap();
        (te, dr)
    };
    let taps = |(te, dr): &mut (Engine, Drafter)| run_taps(te, dr);
    let (d_lead, d_fol) = ranks(open, taps, taps);
    assert!(
        matches!(d_fol, Err(Error::Run(RunError::Sizing))),
        "{d_fol:?}"
    );
    assert!(
        matches!(d_lead, Err(Error::Run(RunError::RankOrder))),
        "{d_lead:?}"
    );
    assert!(t0.elapsed().as_secs() < 5);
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
    let want = greedy(&plain_g, 7, &settings, [mk_vis(), mk_txt()]);
    let (got, f) = ranks(
        |_, s, c| dfly_rank((&tg, &dg, dcfg.mask_token), (&recipe, &settings), (s, c)),
        |(te, dr)| {
            let mut s = DflySpeculate::new(te, dr).unwrap();
            let got = vec![s.ids(mk_vis()), s.ids(mk_txt())];
            drop(s);
            te.dismiss().unwrap();
            got
        },
        |(te, dr)| DflySpeculate::new(te, dr).unwrap().follow(),
    );
    f.unwrap();
    assert_eq!(got, want);
}
/// Solo speculative wrappers reject tiered targets at new and runtime.
pub fn solo_target_tiered() {
    let mut recipe = paged_recipe();
    recipe.share_kept(64);
    let settings = host_settings();
    assert_solo_tiered_rejected(&recipe, &settings, true);
    // Single-rank tiered targets fail at solo `Speculate::new`.
    let (d_tg, d_dg) = dflash_pair();
    let dense = Recipe::default();
    let mut d_te = Engine::open(d_tg, 64, &recipe, &settings).unwrap();
    let mut d_dr = Drafter::open(d_dg, 64, 4, 0, &dense, &settings).unwrap();
    let tp = d_te.lanes().unwrap().pages();
    tier(d_te.lanes_mut().unwrap(), tp);
    assert!(matches!(
        Speculate::new(&mut d_te, &mut d_dr),
        Err(Error::Rows)
    ));
}
/// Solo MTP depth and post-open DFlash settings agree across ranks.
pub fn tp_solo_cfg_agree() {
    let (mtp_tg, mtp_dg) = mtp_pair();
    let (recipe, settings) = (Recipe::default(), host_settings());
    let open = |_, s, c| mtp_rank((&mtp_tg, &mtp_dg), (23, 29), (&recipe, &settings), (s, c));
    let res = lockstep(open, req(&[1, 2, 3, 4], 2), |(te, dr), r| {
        let depth = if r.is_some() { 2 } else { 1 };
        MtpSpeculate::new(te, dr, depth).unwrap().lockstep(r)
    });
    rejects!(res, Error::Rows);
    // Post-open DFlash `set_stage_cap` mismatch exits both ranks cleanly.
    let (tg, dg) = dflash_pair();
    let opts = (&recipe, &recipe, &settings);
    let open = |rank, s, c| {
        let (te, mut dr) = dflash_rank((&tg, &dg), (197, Some(199)), opts, (s, c));
        dr.set_stage_cap(if rank == 0 { 64 } else { 0 });
        (te, dr)
    };
    let res = lockstep(open, req(&[1, 2, 3, 4], 2), |(te, dr), r| {
        Speculate::new(te, dr).unwrap().lockstep(r)
    });
    rejects!(res, Error::Rows);
}
/// Unequal solo target context and permuted D2T reject symmetrically.
pub fn tp_solo_preflight() {
    let t0 = std::time::Instant::now();
    let (tg, dg) = dflash_pair();
    let (recipe, settings) = (Recipe::default(), host_settings());
    let open = |rank, s, c| {
        let [ts, ds] = Drafter::share_transport(Box::new(s));
        let ctx = if rank == 0 { 64 } else { 32 };
        let o = (&recipe, &settings);
        let mut te =
            Engine::open_ranked(tg.clone(), ctx, o, two_place(false), ts, Box::new(c)).unwrap();
        te.load(&float_weights(&tg, 197)).unwrap();
        let mut dr =
            Drafter::open_ranked(dg.clone(), 64, 4, 0, o, two_place(false), ds, None).unwrap();
        dr.load(&float_weights(&dg, 199)).unwrap();
        (te, dr)
    };
    let res = lockstep(open, req(&ramp(33, 1), 2), |(te, dr), r| {
        Speculate::new(te, dr).unwrap().lockstep(r)
    });
    rejects!(res, Error::Rows);
    // Equal-length permuted D2T tables reject in solo preflight.
    super::tp_solo_edge::assert_d2t_perm_rejected(true);
    assert!(t0.elapsed().as_secs() < 5);
}
