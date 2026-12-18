//! End-to-end online TTT drafter head verification harness.

use super::helpers::{open_dflash_on as open_dr, open_tp_dflash_on};
use super::ranks;
use super::tp_kv_grow::open_rejects;
use crate::testing::{asks, ids_of, open_mtp, run_all, spec_events, target_spec};
use tessera_engine::comm::Sockets;
use tessera_engine::testing::{collect_ids, gen_ids, host_settings, open_target, req};
use tessera_engine::{Engine, Recipe, Sampling};
use tessera_graph::PathSeg;
use tessera_models::decoder::{Config, stepper};
use tessera_models::dflash;
use tessera_models::shared::Swiglu;
use tessera_speculate::{BatchDFlash, CostModel, Drafter, DualSpeculate, SpecLen, Speculate};
use tessera_testkit::{Noise, weights};
use tessera_trace::Norm;

fn ttt_recipe(lr_bps: usize, every: usize) -> Recipe {
    let mut r = Recipe::default();
    if lr_bps > 0 {
        r.shape.parse(&format!("spec:ttt_lr={lr_bps}")).unwrap();
        r.shape.parse(&format!("spec:ttt_every={every}")).unwrap();
    }
    r
}

/// Runs solo, sampling, skip, TP=2 batch, and dual TTT checks.
pub fn run_ttt_checks() {
    check_solo_markov();
    check_batch_tp2();
}

fn check_solo_markov() {
    let settings = host_settings();
    let mut t_cfg = Config::toy(1, 48);
    (t_cfg.tied, t_cfg.stack.taps) = (false, vec![1, 2]);
    let t_graph = stepper::<Norm, Swiglu>(&t_cfg);
    let t_w = weights(&t_graph, &mut Noise(201));
    let s = &t_cfg.stack;
    let spec = target_spec(s.vocab, s.hidden, s.layers, false);
    let mut d_cfg = dflash::Config::toy(&spec, 4, 0, 1, 48);
    d_cfg.sample_from_anchor = true;
    d_cfg.markov = Some(dflash::MarkovConfig {
        rank: 8,
        confidence: Some(true),
    });
    let d_graph = dflash::stepper::<Norm>(&d_cfg);
    let d_w = weights(&d_graph, &mut Noise(203));

    let prompt = [3u32, 9, 4, 11];
    let want_greedy = gen_ids(
        &mut open_target(&t_graph, &t_w, 48, &settings),
        req(&prompt, 24),
    );
    let top1_req = || {
        let mut r = req(&prompt, 20);
        r.sampling = Sampling {
            temperature: 0.9,
            top_k: 1,
            seed: Some(7),
            ..Sampling::default()
        };
        r
    };
    let sampled_req = || {
        let mut r = req(&prompt, 20);
        r.sampling = Sampling {
            temperature: 0.7,
            top_p: 0.9,
            seed: Some(42),
            ..Sampling::default()
        };
        r
    };
    let want_top1 = gen_ids(&mut open_target(&t_graph, &t_w, 48, &settings), top1_req());

    // Default `ttt_lr = 0` disables fast weights with zero allocation.
    let mut target = open_target(&t_graph, &t_w, 48, &settings);
    let mut dr_off = open_dr(&d_graph, &d_w, 48, &Recipe::default(), &settings);
    assert!(!dr_off.ttt_enabled());
    assert_eq!(dr_off.ttt_stats(0), (0, 0));
    let (got_off, _) = spec_events(|e| {
        Speculate::new(&mut target, &mut dr_off)
            .unwrap()
            .generate(req(&prompt, 24), e)
    });
    assert_eq!(collect_ids(&got_off), want_greedy);

    // Enabled `spec:ttt_lr=1000`: exact greedy, sampling, and skip parity.
    let r_on = ttt_recipe(1000, 2);
    let mut target = open_target(&t_graph, &t_w, 48, &settings);
    let mut dr = open_dr(&d_graph, &d_w, 48, &r_on, &settings);
    assert!(dr.ttt_enabled());
    let (got_g, _) = spec_events(|e| {
        Speculate::new(&mut target, &mut dr)
            .unwrap()
            .generate(req(&prompt, 24), e)
    });
    assert_eq!(collect_ids(&got_g), want_greedy);
    assert!(dr.ttt_stats(0).1 > 0);

    // Soft top-32 path preserves top-1 parity and slot reset.
    let (got_t1, _) = spec_events(|e| {
        Speculate::new(&mut target, &mut dr)
            .unwrap()
            .generate(top1_req(), e)
    });
    assert_eq!(collect_ids(&got_t1), want_top1);
    let (got_s1, _) = spec_events(|e| {
        Speculate::new(&mut target, &mut dr)
            .unwrap()
            .generate(sampled_req(), e)
    });
    let (got_s2, _) = spec_events(|e| {
        Speculate::new(&mut target, &mut dr)
            .unwrap()
            .generate(sampled_req(), e)
    });
    assert_eq!(collect_ids(&got_s1), collect_ids(&got_s2));

    // Compatible with skip cooldown.
    let sl = SpecLen::adaptive(
        dr.draft_k(),
        CostModel {
            base_ms: 4.5,
            per_row_ms: 0.35,
            draft_round_ms: 4.0,
            draft_each_ms: 0.0,
        },
    )
    .with_pow2_levels()
    .with_allow_zero();
    let before_sk = dr.launches();
    let (got_sk, _) = spec_events(|e| {
        Speculate::new(&mut target, &mut dr)
            .unwrap()
            .with_spec_len(sl)
            .generate(req(&prompt, 24), e)
    });
    assert_eq!(collect_ids(&got_sk), want_greedy);
    assert!(dr.launches() - before_sk < 20);
}

fn check_batch_tp2() {
    let settings = host_settings();
    let mut cfg = Config::toy(2, 48);
    (cfg.tied, cfg.stack.taps) = (false, vec![1, 2]);
    let spec2 = target_spec(cfg.stack.vocab, cfg.stack.hidden, cfg.stack.layers, false);
    let t_graph = stepper::<Norm, Swiglu>(&cfg);
    let t_w = weights(&t_graph, &mut Noise(211));
    let mut mk_cfg = dflash::Config::toy(&spec2, 4, 0, 2, 48);
    mk_cfg.sample_from_anchor = true;
    mk_cfg.markov = Some(dflash::MarkovConfig {
        rank: 8,
        confidence: Some(true),
    });
    let d_graph = dflash::stepper::<Norm>(&mk_cfg);
    let prompts: [(&[u32], usize); 2] = [(&[2, 6, 1, 4], 20), (&[7, 3, 5], 20)];
    let mut base = open_target(&t_graph, &t_w, 48, &settings);
    let wants: Vec<Vec<u32>> = prompts
        .iter()
        .map(|&(p, m)| gen_ids(&mut base, req(p, m)))
        .collect();
    let r_on = ttt_recipe(1000, 2);

    let open = |_, s: Sockets, c| {
        let links = (Box::new(s) as _, c);
        open_tp_dflash_on(
            (&t_graph, 211),
            (&d_graph, 213),
            48,
            false,
            (&r_on, &settings),
            links,
        )
    };
    for batched in [false, true] {
        let lead = |(te, dr): &mut (Engine, Drafter)| {
            assert!(dr.ttt_enabled());
            let field = |name: &str| {
                let at = d_graph
                    .weights
                    .iter()
                    .position(|wt| matches!(wt.path.last(), Some(PathSeg::Field(f)) if f == name));
                at.unwrap() as u32
            };
            assert!(
                dr.share(field("head")).is_some(),
                "head must stay vocab-sharded"
            );
            assert!(
                dr.share(field("markov_w2")).is_some(),
                "markov_w2 must stay vocab-sharded"
            );
            if batched {
                let mut batch = BatchDFlash::new(te, dr).unwrap();
                assert_eq!(ids_of(&run_all(&mut batch, asks(&prompts))), wants);
            } else {
                let mut spec = Speculate::new(te, dr).unwrap();
                for ((p, m), want) in prompts.iter().zip(&wants) {
                    let (got, _) = spec_events(|e| spec.generate(req(p, *m), e));
                    assert_eq!(&collect_ids(&got), want);
                }
            }
            te.dismiss().unwrap();
        };
        let follow = |(te, dr): &mut (Engine, Drafter)| {
            if batched {
                BatchDFlash::new(te, dr).unwrap().follow().unwrap();
            } else {
                Speculate::new(te, dr).unwrap().follow().unwrap();
            }
        };
        ranks(open, lead, follow);
    }

    // Mismatched `ttt_every` across TP ranks fails cleanly on open.
    open_rejects(&d_graph, [&r_on, &ttt_recipe(1000, 4)], &settings);

    // Mixed Gumbel and greedy batch trains and resets cleanly.
    let mut te_m = open_target(&t_graph, &t_w, 48, &settings);
    let mut dr_m = open_dr(
        &d_graph,
        &weights(&d_graph, &mut Noise(213)),
        48,
        &r_on,
        &settings,
    );
    let sampled_r = || {
        let mut r = req(prompts[1].0, prompts[1].1);
        r.sampling = Sampling {
            temperature: 0.7,
            top_p: 0.9,
            seed: Some(99),
            ..Sampling::default()
        };
        r
    };
    let run_mix = |te_m: &mut Engine, dr_m: &mut Drafter| {
        let mut batch = BatchDFlash::new(te_m, dr_m)
            .unwrap()
            .with_knobs(|k, n| (k == "spec" && n == "gumbel_coupled").then_some(1));
        let reqs = vec![req(prompts[0].0, prompts[0].1), sampled_r()];
        let mut got = ids_of(&run_all(&mut batch, reqs));
        (got.remove(0), got.remove(0))
    };
    let (g1, s1) = run_mix(&mut te_m, &mut dr_m);
    assert_eq!(g1, wants[0]);
    assert!(!s1.is_empty());
    let (bytes, updates) = dr_m.ttt_stats(0);
    assert!(updates > 0 && bytes < (16 << 20));
    let (g2, s2) = run_mix(&mut te_m, &mut dr_m);
    assert_eq!((g2, s2), (wants[0].clone(), s1));

    // DualSpeculate with TTT enabled matches target output identically.
    let mut dual_cfg = tessera_models::mla::Config::deepseek_small();
    dual_cfg.stack.max_context = 48;
    dual_cfg.stack.layers = 3;
    dual_cfg.stack.taps = vec![1, 2, 3];
    let dual_t = tessera_models::mla::stepper::<tessera_models::mla::Moe>(&dual_cfg);
    let dual_tw = weights(&dual_t, &mut Noise(223));
    let mut te = open_target(&dual_t, &dual_tw, 48, &settings);
    let want_dual = gen_ids(&mut te, req(&[2, 6, 1, 4], 18));
    let spec1 = target_spec(
        dual_cfg.stack.vocab,
        dual_cfg.stack.hidden,
        dual_cfg.stack.layers,
        false,
    );
    let mut dg1_cfg = dflash::Config::toy(&spec1, 4, 0, 1, 48);
    dg1_cfg.target_layers = vec![1, 2];
    let dg1 = dflash::stepper::<Norm>(&dg1_cfg);
    let dw1 = weights(&dg1, &mut Noise(227));
    let mut dr1 = open_dr(&dg1, &dw1, 48, &r_on, &settings);
    let mtp_g = tessera_models::mtp::stepper::<tessera_models::mla::Moe>(
        &tessera_models::mtp::config(&dual_cfg, false),
    );
    let mut mtp = open_mtp(&mtp_g, &weights(&mtp_g, &mut Noise(229)), 48, &settings);
    let mut te2 = open_target(&dual_t, &dual_tw, 48, &settings);
    let (got_dual, _) = spec_events(|e| {
        DualSpeculate::new(&mut te2, &mut dr1, &mut mtp, 2)
            .unwrap()
            .generate(req(&[2, 6, 1, 4], 18), e)
    });
    assert_eq!(collect_ids(&got_dual), want_dual);
}
