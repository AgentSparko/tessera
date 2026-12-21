//! Integration tests for DFlash skip-drafting, tap alignment, and TP lockstep.

use tessera_engine::Prefix;
use tessera_engine::testing::{
    collect_ids, gen_ids, host_settings, loopback_links, open_target, req,
};
use tessera_models::decoder::{Config, stepper};
use tessera_models::dflash;
use tessera_models::shared::Swiglu;
use tessera_speculate::{BatchDFlash, Speculate};
use tessera_speculate_cases::testing::d2d::fast_skip_policy;
use tessera_speculate_cases::testing::{
    asks, dflash2_cfg, ids_of, open_dflash as open_dr, open_tp_pair, run_all, spec_events,
    target_spec,
};
use tessera_testkit::{Noise, weights};
use tessera_trace::Norm;
#[test]
fn dflash_skip_resume() {
    let settings = host_settings();
    let mut t_cfg = Config::toy(1, 48);
    t_cfg.stack.taps = vec![1, 2];
    let t_graph = stepper::<Norm, Swiglu>(&t_cfg);
    let t_w = weights(&t_graph, &mut Noise(101));
    let s = &t_cfg.stack;
    let spec = target_spec(s.vocab, s.hidden, s.layers, t_cfg.tied);
    let mut win_cfg = dflash2_cfg(&spec, 48);
    win_cfg.sliding_window = Some(8);
    let long_p = [3u32, 9, 4, 11, 2, 7, 1, 5, 6, 8, 10, 3];
    let plain_g = dflash::stepper::<Norm>(&dflash::Config::toy(&spec, 4, 0, 1, 48));
    let (plain_w, win_g) = (
        weights(&plain_g, &mut Noise(103)),
        dflash::stepper::<Norm>(&win_cfg),
    );
    let win_w = weights(&win_g, &mut Noise(107));
    for (dg, dw, prompt, exact_rows) in [
        (&plain_g, &plain_w, &[3u32, 9, 4, 11][..], true),
        (&win_g, &win_w, &long_p[..], false),
    ] {
        let mut ref_t = open_target(&t_graph, &t_w, 48, &settings);
        let want = gen_ids(&mut ref_t, req(prompt, 24));
        let mut target = open_target(&t_graph, &t_w, 48, &settings);
        let mut dr = open_dr(dg, dw, 48, &settings);
        let sl = fast_skip_policy(3, true);
        let win = tessera_engine::SpecStats::metrics_window();
        let (got, _) = spec_events(|e| {
            Speculate::new(&mut target, &mut dr)
                .unwrap()
                .with_spec_len(sl)
                .generate(req(prompt, 24), e)
        });
        let m = win.finish();
        assert_eq!(collect_ids(&got), want);
        assert!(
            m["tessera:spec_skip_steps_total"] > 0
                && m["tessera:spec_draft_us_total"] > 0
                && m["tessera:spec_verify_us_total"] > 0,
            "{m:?}"
        );
        assert!((2..=11).contains(&dr.launches()), "{}", dr.launches());
        if exact_rows {
            let (tap_rows, max_end) = dr.tap_stats();
            assert!(tap_rows == max_end as u64 && max_end > prompt.len() + 4);
        }
    }
    let guided = || {
        let mut r = req(&[3u32, 9, 4, 11], 20);
        r.guide = Some(Box::new(Prefix(vec![1; 10])));
        r
    };
    let want_g = gen_ids(&mut open_target(&t_graph, &t_w, 48, &settings), guided());
    let (mut target, mut dr) = (
        open_target(&t_graph, &t_w, 48, &settings),
        open_dr(&plain_g, &plain_w, 48, &settings),
    );
    let sl = fast_skip_policy(3, true);
    let (got_g, _) = spec_events(|e| {
        Speculate::new(&mut target, &mut dr)
            .unwrap()
            .with_spec_len(sl)
            .generate(guided(), e)
    });
    assert_eq!(collect_ids(&got_g), want_g);
}

#[test]
fn dflash_batch_skip() {
    let settings = host_settings();
    let mut cfg = Config::toy(2, 48);
    (cfg.tied, cfg.stack.taps) = (false, vec![1, 2]);
    let spec2 = target_spec(cfg.stack.vocab, cfg.stack.hidden, cfg.stack.layers, false);
    let t_graph = stepper::<Norm, Swiglu>(&cfg);
    let d_graph = dflash::stepper::<Norm>(&dflash::Config::toy(&spec2, 4, 0, 2, 48));
    let (t_w, d_w) = (
        weights(&t_graph, &mut Noise(109)),
        weights(&d_graph, &mut Noise(113)),
    );
    let prompts: [(&[u32], usize); 2] = [(&[2, 6, 1, 4], 20), (&[7, 3, 5], 20)];
    let mut base = open_target(&t_graph, &t_w, 48, &settings);
    let wants: Vec<Vec<u32>> = prompts
        .iter()
        .map(|&(p, m)| gen_ids(&mut base, req(p, m)))
        .collect();
    let run_checked = |batch: &mut BatchDFlash<'_>, ps: &[(&[u32], usize)], ws: &[Vec<u32>]| {
        assert_eq!(ids_of(&run_all(batch, asks(ps))), ws);
    };
    let mut base_c2 = 0u64;
    for (count, d_ctx) in [(1usize, 48usize), (2, 48), (1, 16)] {
        let d_g = dflash::stepper::<Norm>(&dflash::Config::toy(&spec2, 4, 0, 2, d_ctx as u64));
        let d_w_cur = if d_ctx == 48 {
            d_w.clone()
        } else {
            weights(&d_g, &mut Noise(113))
        };
        let run_one = |allow_zero: bool| {
            let mut te = open_target(&t_graph, &t_w, 48, &settings);
            let mut dr = open_dr(&d_g, &d_w_cur, d_ctx, &settings);
            let mut batch = BatchDFlash::new(&mut te, &mut dr)
                .unwrap()
                .with_spec_len(fast_skip_policy(3, allow_zero))
                .with_prefill_chunk(3);
            let win = tessera_engine::SpecStats::metrics_window();
            run_checked(&mut batch, &prompts[..count], &wants[..count]);
            let m = win.finish();
            assert!(
                m["tessera:spec_draft_us_total"] > 0 && m["tessera:spec_verify_us_total"] > 0,
                "{m:?}"
            );
            if allow_zero {
                assert!(m["tessera:spec_skip_steps_total"] > 0, "{m:?}");
            }
            dr.launches()
        };
        let (skip_n, base_n) = (run_one(true), run_one(false));
        if count == 2 {
            base_c2 = base_n;
        }
        let margin = if count == 1 { 4 } else { 2 };
        assert!(
            skip_n + margin <= base_n,
            "C={count} ctx={d_ctx}: {skip_n} vs {base_n}"
        );
    }
    let tp_run = |batched: bool| {
        let [[s0, s1], [c0, c1]] = loopback_links();
        let (tg_f, dg_f, s_f) = (t_graph.clone(), d_graph.clone(), settings.clone());
        let h = std::thread::spawn(move || {
            let (mut te, mut dr) =
                open_tp_pair((&tg_f, 109), (&dg_f, 113), &s_f, (Box::new(s1), c1));
            if batched {
                BatchDFlash::new(&mut te, &mut dr)
                    .unwrap()
                    .with_spec_len(fast_skip_policy(3, true))
                    .follow()
                    .unwrap();
            } else {
                Speculate::new(&mut te, &mut dr).unwrap().follow().unwrap();
            }
        });
        let (mut te, mut dr) = open_tp_pair(
            (&t_graph, 109),
            (&d_graph, 113),
            &settings,
            (Box::new(s0), c0),
        );
        if batched {
            let mut batch = BatchDFlash::new(&mut te, &mut dr)
                .unwrap()
                .with_spec_len(fast_skip_policy(3, true));
            run_checked(&mut batch, &prompts, &wants);
            assert!(
                dr.launches() + 2 <= base_c2,
                "TP: {} vs {base_c2}",
                dr.launches()
            );
        } else {
            let mut spec = Speculate::new(&mut te, &mut dr)
                .unwrap()
                .with_spec_len(fast_skip_policy(3, true));
            for ((p, m), want) in prompts.iter().zip(&wants) {
                let (got, _) = spec_events(|e| spec.generate(req(p, *m), e));
                assert_eq!(&collect_ids(&got), want);
            }
        }
        te.dismiss().unwrap();
        h.join().unwrap();
    };
    tp_run(true);
    tp_run(false);
}

/// One `#[test]` per shared check in `tessera_speculate_cases::testing`.
macro_rules! check_tests {
    ($($name:ident => $($check:ident)::+;)*) => {$(
        #[test]
        fn $name() {
            tessera_speculate_cases::testing::$($check)::+();
        }
    )*};
}

check_tests! {
    dflash_gumbel_coupled => run_gumbel_checks;
    dflash_staged_d2d_parity => d2d::dflash_staged_d2d_parity;
    dflash_online_ttt => run_ttt_checks;
    sampling_think_phase => sampling::run_sampling_checks;
    dflash_beam_tree => run_beam_checks;
    spec_len_dual => run_spec_len_checks;
    host_embed_tp_dual => ple::host_embed_tp_dual;
    host_embed_gpu_variants => ple::host_embed_gpu_variants;
    dflash_suffix_stitch => run_suffix_checks;
    mla_kfly_tree_parity => run_tree_checks;
    glm53f_tree_verify => run_glm53f_tree;
    mistral5_tree_verify => run_mistral5_tree;
    mla_tree_shards => mla_tree_shards;
    mla_tree_parity => mla_tree_parity;
    stateful_tree_verify => stateful_tree_verify;
    ple_mtp_reuses => mtp_reuse::ple_mtp_reuses;
    short_mtp_keeps => mtp_reuse::short_mtp_keeps;
    mixed_mtp_keeps => mtp_reuse::mixed_mtp_keeps;
    paged_mismatch_err => mtp_reuse::paged_mismatch_err;
}

#[test]
fn dflash_adaptive_no_drift() {
    tessera_speculate_cases::testing::drift::kimi_prose_calibration();
    tessera_speculate_cases::testing::drift::kimi_concave_no_drift();
}

/// Target hooks shim starting a paged pool below `max_pages`.
struct DynamicKvHooks<'a> {
    inner: &'a mut tessera_engine::Engine,
    view: tessera_engine_hooks::Lanes,
    min_pages: usize,
    max_pages: usize,
    resizes: Vec<usize>,
}

impl<'a> DynamicKvHooks<'a> {
    fn new(inner: &'a mut tessera_engine::Engine, min_pages: usize) -> Self {
        use tessera_engine_hooks::Hooks;
        let l = inner.lanes().expect("paged target");
        let max_pages = l.pages();
        let view = tessera_engine_hooks::Lanes::new(l.page, max_pages, inner.slots(), min_pages);
        Self {
            inner,
            view,
            min_pages,
            max_pages,
            resizes: Vec::new(),
        }
    }
}

impl tessera_engine_hooks::Hooks for DynamicKvHooks<'_> {
    tessera_speculate_cases::fwd_hooks_common!();
    fn logits_local(
        &mut self,
        rows: &[tessera_engine_hooks::Row],
        p: &[u32],
        t: bool,
        pk: bool,
    ) -> Result<(Vec<f32>, usize, Option<tessera_engine_hooks::TapsBuf>), tessera_engine_hooks::Error>
    {
        tessera_engine_hooks::Hooks::logits_local(self.inner, rows, p, t, pk)
    }
    fn launch_local(
        &mut self,
        rows: &[tessera_engine_hooks::Row],
        p: &[u32],
        hd: tessera_engine_hooks::Head,
        t: bool,
        pk: bool,
    ) -> Result<(Vec<u32>, Option<tessera_engine_hooks::TapsBuf>), tessera_engine_hooks::Error>
    {
        tessera_engine_hooks::Hooks::launch_local(self.inner, rows, p, hd, t, pk)
    }
    fn lanes(&self) -> Option<&tessera_engine_hooks::Lanes> {
        Some(&self.view)
    }
    fn min_pool_pages(&self) -> usize {
        self.min_pages
    }
    fn max_pool_pages(&self) -> usize {
        self.max_pages
    }
    fn resize_kv_pool(
        &mut self,
        target_pages: usize,
    ) -> Result<usize, tessera_engine_hooks::Error> {
        let got = target_pages.clamp(self.min_pages, self.max_pages);
        self.view = tessera_engine_hooks::Lanes::new(
            self.view.page,
            self.max_pages,
            self.inner.slots(),
            got,
        );
        self.resizes.push(got);
        Ok(got)
    }
}

/// `BatchDFlash` grows paged KV mid-decode and on follower admit.
#[test]
fn dflash_grows_kv_pool() {
    use tessera_engine::testing::open_engine;
    use tessera_engine::{Recipe, Sampling, Settings};
    use tessera_speculate::SlotDraft;
    use tessera_speculate_cases::testing::{open_drafter, run_each};

    let mut cfg = Config::toy(2, 64);
    cfg.tied = false;
    cfg.stack.taps = vec![1, 2];
    let spec = target_spec(cfg.stack.vocab, cfg.stack.hidden, cfg.stack.layers, false);
    let t_graph = stepper::<Norm, Swiglu>(&cfg);
    let d_graph = dflash::stepper::<Norm>(&dflash::Config::toy(&spec, 4, 0, 2, 64));
    let (tw, dw) = (
        weights(&t_graph, &mut Noise(197)),
        weights(&d_graph, &mut Noise(199)),
    );
    let settings = Settings::default();
    let p_edge: Vec<u32> = (0..14).map(|i| (i % 7) + 1).collect();
    let p_long: Vec<u32> = (0..22).map(|i| ((i * 3) % 7) + 1).collect();
    let mut base = open_engine(&t_graph, &tw, 64, &Recipe::default(), &settings);
    let want_edge = gen_ids(&mut base, req(&p_edge, 10));
    let want_long = gen_ids(&mut base, req(&p_long, 8));

    let mut recipe = Recipe {
        kept: &tessera_lower::kept::PAGED16,
        ..Recipe::default()
    };
    recipe.shape.parse("kv:keep_percent=100").unwrap();
    let mut te = open_engine(&t_graph, &tw, 64, &recipe, &settings);
    let mut dr = open_drafter(&d_graph, &dw, 64, 4, 0, &settings);
    let knob = te.knob_reader();
    let mut hooks = DynamicKvHooks::new(&mut te, 1);
    {
        let mut batch = BatchDFlash::new(&mut hooks, &mut dr)
            .unwrap()
            .with_knobs(knob);
        let mut sampled_edge = req(&p_edge, 10);
        sampled_edge.sampling = Sampling {
            temperature: 0.9,
            top_k: 1,
            seed: Some(7),
            ..Default::default()
        };
        let got = ids_of(&run_each(
            &mut batch,
            vec![req(&p_edge, 10), sampled_edge, req(&p_long, 8)],
        ));
        assert_eq!(got, vec![want_edge.clone(), want_edge, want_long]);
    }
    // Grows past 1 page on decode, shrinks when idle.
    assert!(hooks.resizes.iter().any(|&p| p >= 2), "{:?}", hooks.resizes);
    assert_eq!(
        hooks.resizes.last().copied(),
        Some(1),
        "{:?}",
        hooks.resizes
    );

    // Follower rank grows when admitting prompts past initial pool.
    let mut te_l = open_engine(&t_graph, &tw, 64, &recipe, &settings);
    let mut dr_l = open_drafter(&d_graph, &dw, 64, 4, 0, &settings);
    let mut te_f = open_engine(&t_graph, &tw, 64, &recipe, &settings);
    let mut dr_f = open_drafter(&d_graph, &dw, 64, 4, 0, &settings);
    let mut hooks_l = DynamicKvHooks::new(&mut te_l, 1);
    let mut hooks_f = DynamicKvHooks::new(&mut te_f, 1);
    {
        let mut lead = BatchDFlash::new(&mut hooks_l, &mut dr_l).unwrap();
        let mut follower = BatchDFlash::new(&mut hooks_f, &mut dr_f).unwrap();
        lead.submit(req(&p_long, 4), Box::new(|_| true));
        let admitted = SlotDraft::admit_local(&mut lead, false).unwrap();
        assert_eq!(admitted.len(), 1);
        SlotDraft::admit(&mut follower, admitted, true).unwrap();
    }
    assert!(
        hooks_l.resizes.iter().any(|&p| p >= 2),
        "{:?}",
        hooks_l.resizes
    );
    assert!(
        hooks_f.resizes.iter().any(|&p| p >= 2),
        "{:?}",
        hooks_f.resizes
    );
}

/// 2-rank batch on `DynamicKvHooks`, follower capped at `$cap` pages.
macro_rules! resize_run {
    ($open:expr, |$h:ident, $dr:ident| $new:expr, $cap:expr, |$b:ident| $lead:expr) => {
        ranks(
            $open,
            |(te, dr)| {
                let knob = te.knob_reader();
                let mut hooks = DynamicKvHooks::new(te, 1);
                let out = {
                    let ($h, $dr) = (&mut hooks, dr);
                    let $b = &mut $new.with_knobs(knob);
                    $lead
                };
                let l_rs = hooks.resizes;
                let _ = te.dismiss();
                (out, l_rs)
            },
            |(te, dr)| {
                let mut hooks = DynamicKvHooks::new(te, 1);
                if let Some(cap) = $cap {
                    hooks.max_pages = cap;
                }
                let ($h, $dr) = (&mut hooks, dr);
                let res = $new.follow();
                (res, hooks.resizes)
            },
        )
    };
}

/// Checks grow, idle shrink, and 1-page cap rejection.
macro_rules! resize_case {
    ($open:expr, |$h:ident, $dr:ident| $new:expr, $asks:expr, $want:expr, $prompts:expr) => {{
        let ((got, l_rs), (f_res, f_rs)) = resize_run!($open, |$h, $dr| $new, None::<usize>, |b| {
            ids_of(&run_each(b, $asks))
        });
        assert!(f_res.is_ok() && got == $want);
        grew(&l_rs, 2);
        grew(&f_rs, 2);
        for p in $prompts {
            let ((err_l, l_rs), (err_f, f_rs)) = resize_run!($open, |$h, $dr| $new, Some(1), |b| {
                b.lockstep(Some(req(p, 8)))
            });
            assert!(no_room(&err_l) && no_room(&err_f));
            assert!(l_rs.last().is_none_or(|&n| n == 1) && f_rs.last().is_none_or(|&n| n == 1));
        }
    }};
}

fn no_room(e: &Result<(), tessera_engine_hooks::Error>) -> bool {
    use tessera_engine_hooks::Error;
    matches!(e, Err(Error::Kept(tessera_engine::kv::Error::NoRoom(_))))
}

/// 2-rank paged `BatchDFlash` and `BatchMtp` sync grow and shrink.
#[test]
fn tp_spec_kv_resize() {
    use tessera_engine::{Recipe, Settings};
    use tessera_speculate::BatchMtp;
    use tessera_speculate_cases::testing::tp_kv_grow::{
        dflash_pair, dflash_rank, greedy, grew, mtp_pair, mtp_rank, paged_recipe, ramp,
    };
    use tessera_speculate_cases::testing::{Lockstep, ranks, run_each};

    let (recipe, dense, settings) = (paged_recipe(), Recipe::default(), host_settings());
    let (p_edge, p_long) = (ramp(14, 1), ramp(22, 3));
    let prompts = [&p_long[..], &p_edge[..]];
    // Ranked paged BatchDFlash: grow, idle shrink, and cap rejection.
    let (tg, dg) = dflash_pair();
    let asks = || vec![req(&p_edge, 8), req(&p_long, 6)];
    let want = greedy(&tg, 197, &Settings::default(), asks());
    let opts = (&recipe, &dense, &settings);
    let open = |_, s, c| dflash_rank((&tg, &dg), (197, Some(199)), opts, (s, c));
    resize_case!(
        open,
        |h, dr| BatchDFlash::new(h, dr).unwrap(),
        asks(),
        want,
        prompts
    );
    // Ranked paged BatchMtp: grow, idle shrink, and cap rejection.
    let (tg, dg) = mtp_pair();
    let asks = || vec![req(&p_long, 6), req(&p_edge, 6)];
    let want = greedy(&tg, 211, &Settings::default(), asks());
    let open = |_, s, c| {
        let (te, mut dr) = mtp_rank((&tg, &dg), (211, 223), (&recipe, &settings), (s, c));
        dr.lanes_mut().unwrap().set_pool(1);
        (te, dr)
    };
    resize_case!(
        open,
        |h, dr| BatchMtp::new(h, dr, 2).unwrap(),
        asks(),
        want,
        prompts
    );
}

#[test]
fn dflash_tree_and_conv() {
    use tessera_speculate_cases::testing::dflash_tree as dt;
    dt::tp_tree_fallback_sync();
    dt::slot_transition_nonzero_tree();
    dt::tp4_conv_proj_parity();
}
