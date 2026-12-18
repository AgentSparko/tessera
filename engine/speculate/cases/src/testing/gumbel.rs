//! End-to-end Gumbel-Max coupled speculation verification harness.

mod decouple;

use super::ranks;
use crate::testing::{
    ids_of, open_dflash, open_tp_pair, run_all, spec_events, target_spec, thirds_guide,
};
use tessera_engine::testing::{collect_ids, host_settings, open_target, req};
use tessera_engine::{Engine, Request, Sampling};
use tessera_engine_hooks::gumbel;
use tessera_engine_hooks::sample::{Sampler, argmax};
use tessera_graph::Graph;
use tessera_interp::Tensor;
use tessera_models::decoder::{Config, stepper};
use tessera_models::dflash;
use tessera_models::shared::Swiglu;
use tessera_speculate::{BatchDFlash, Drafter, SpecLen, SpecStats, Speculate};
use tessera_testkit::{Noise, weights};
use tessera_trace::Norm;

/// Verifies Gumbel invariance, BPE gain, guided chunks, DSpark, and TP.
pub fn run_gumbel_checks() {
    check_bpe_drift_gain();
    let settings = host_settings();
    let mut cfg = Config::toy(2, 48);
    (cfg.tied, cfg.stack.taps) = (false, vec![1, 2]);
    let spec2 = target_spec(cfg.stack.vocab, cfg.stack.hidden, cfg.stack.layers, false);
    let t_graph = stepper::<Norm, Swiglu>(&cfg);
    let d_graph = dflash::stepper::<Norm>(&dflash::Config::toy(&spec2, 4, 0, 2, 48));
    let mut dspark_cfg = dflash::Config::toy(&spec2, 4, 0, 2, 48);
    dspark_cfg.markov = Some(dflash::MarkovConfig {
        rank: 4,
        confidence: Some(true),
    });
    let ds_graph = dflash::stepper::<Norm>(&dspark_cfg);
    let (tw, dw, dsw) = (
        weights(&t_graph, &mut Noise(211)),
        weights(&d_graph, &mut Noise(223)),
        weights(&ds_graph, &mut Noise(227)),
    );
    let sampled = Sampling {
        temperature: 0.85,
        top_p: 0.95,
        top_k: 8,
        min_p: 0.0,
        seed: Some(777),
        ..Sampling::default()
    };
    let prompt = [2u32, 5, 1, 4, 3];
    let knob_on = |_: &str, k: &str| (k == "gumbel_coupled").then_some(1);
    let run_solo = |dg: &Graph, w: &[Tensor], max_k: usize, g: usize| -> (Vec<u32>, SpecStats) {
        let mut te = open_target(&t_graph, &tw, 48, &settings);
        let mut dr = open_dflash(dg, w, 48, &settings);
        let r = Request {
            sampling: sampled,
            ..req(&prompt, 16)
        };
        let (evs, st) = spec_events(|e| {
            Speculate::new(&mut te, &mut dr)
                .unwrap()
                .with_spec_len(SpecLen::fixed(max_k))
                .with_knobs(|_, k| (k == "gumbel_coupled").then_some(g))
                .generate(r, e)
        });
        (collect_ids(&evs), st)
    };
    // Sequence invariance across draft lengths and DSpark `[Tokens, Taps, Logits]`.
    let (seq_k1, _) = run_solo(&d_graph, &dw, 1, 1);
    let (seq_k3, _) = run_solo(&d_graph, &dw, 3, 1);
    let (seq_ds, _) = run_solo(&ds_graph, &dsw, 3, 1);
    assert_eq!(seq_k1, seq_k3);
    assert_eq!(seq_ds, seq_k3);
    assert_eq!(seq_k3.len(), 16);
    // Proposal-temperature decoupling (`spec:draft_temp_cap=500`) preserves exact token identity.
    let (seq_cap, _) = {
        let mut te = open_target(&t_graph, &tw, 48, &settings);
        let mut dr = open_dflash(&d_graph, &dw, 48, &settings);
        let r = Request {
            sampling: sampled,
            ..req(&prompt, 16)
        };
        let (evs, st) = spec_events(|e| {
            Speculate::new(&mut te, &mut dr)
                .unwrap()
                .with_spec_len(SpecLen::fixed(3))
                .with_knobs(|_, k| match k {
                    "gumbel_coupled" => Some(1),
                    "draft_temp_cap" => Some(500),
                    _ => None,
                })
                .generate(r, e)
        });
        (collect_ids(&evs), st)
    };
    assert_eq!(seq_cap, seq_k3);
    // Legacy default (`spec:gumbel_coupled=0`) remains deterministic.
    let (leg_a, _) = run_solo(&d_graph, &dw, 3, 0);
    let (leg_b, _) = run_solo(&d_graph, &dw, 3, 0);
    assert_eq!(leg_a, leg_b);
    // Guided forced spans stay invariant across prefill chunk sizes.
    let run_guided = |chunk: usize| -> Vec<u32> {
        let mut te = open_target(&t_graph, &tw, 48, &settings);
        let mut dr = open_dflash(&d_graph, &dw, 48, &settings);
        let r = Request {
            sampling: sampled,
            guide: Some(thirds_guide()),
            ..req(&prompt, 14)
        };
        let (evs, _) = spec_events(|e| {
            Speculate::new(&mut te, &mut dr)
                .unwrap()
                .with_prefill_chunk(chunk)
                .with_knobs(knob_on)
                .generate(r, e)
        });
        collect_ids(&evs)
    };
    assert_eq!(run_guided(2), run_guided(8));
    // Mixed greedy and sampled batch matches solo under 2-rank TP.
    let greedy_p = [7u32, 3, 5, 1];
    let (want_g, _) = spec_events(|e| {
        let mut te = open_target(&t_graph, &tw, 48, &settings);
        let mut dr = open_dflash(&d_graph, &dw, 48, &settings);
        Speculate::new(&mut te, &mut dr)
            .unwrap()
            .generate(req(&greedy_p, 12), e)
    });
    let want_pair = [seq_k3.clone(), collect_ids(&want_g)];
    let open = |_, s, c| {
        open_tp_pair(
            (&t_graph, 211),
            (&d_graph, 223),
            &settings,
            (Box::new(s), c),
        )
    };
    for cap in [0usize, 500] {
        let knob_tp = move |_: &str, k: &str| match k {
            "gumbel_coupled" => Some(1),
            "draft_temp_cap" if cap > 0 => Some(cap),
            _ => None,
        };
        let lead = |(te, dr): &mut (Engine, Drafter)| {
            let mut batch = BatchDFlash::new(te, dr).unwrap().with_knobs(knob_tp);
            let sampled_r = Request {
                sampling: sampled,
                ..req(&prompt, 16)
            };
            let got = ids_of(&run_all(&mut batch, vec![sampled_r, req(&greedy_p, 12)]));
            drop(batch);
            te.dismiss().unwrap();
            got
        };
        let follow = |(te, dr): &mut (Engine, Drafter)| {
            let b = BatchDFlash::new(te, dr).unwrap();
            b.with_knobs(knob_tp).follow().unwrap();
        };
        assert_eq!(ranks(open, lead, follow).0, want_pair);
    }

    // 2-rank TP `Speculate` tests `SPEC_REQ_CAP_TAG` with exact parity.
    let knob_cap = |_: &str, k: &str| match k {
        "gumbel_coupled" => Some(1),
        "draft_temp_cap" => Some(500),
        _ => None,
    };
    let lead = |(te, dr): &mut (Engine, Drafter)| {
        let r = Request {
            sampling: sampled,
            ..req(&prompt, 16)
        };
        let sp = Speculate::new(te, dr)
            .unwrap()
            .with_spec_len(SpecLen::fixed(3));
        let (evs, _) = spec_events(|e| sp.with_knobs(knob_cap).generate(r, e));
        te.dismiss().unwrap();
        evs
    };
    let follow = |(te, dr): &mut (Engine, Drafter)| {
        Speculate::new(te, dr).unwrap().follow().unwrap();
    };
    assert_eq!(collect_ids(&ranks(open, lead, follow).0), seq_k3);
    decouple::run_decouple_checks();
}

fn check_bpe_drift_gain() {
    let (vocab, trials) = (128usize, 20_000u64);
    for temp in [0.6f32, 0.8, 1.0] {
        let cfg = Sampling {
            temperature: temp,
            top_p: 0.98,
            seed: Some(77),
            ..Sampling::default()
        };
        let (mut pl, mut ql) = (vec![-9.0f32; vocab], vec![-9.0f32; vocab]);
        for &(id, p, q) in &[
            (2, -4.0, 2.3),
            (40, 2.5, 2.45),
            (85, 2.4, 2.38),
            (110, 2.2, 2.18),
            (120, 2.0, 1.98),
        ] {
            (pl[id], ql[id]) = (p, q);
        }
        let s = Sampler::new(cfg);
        let (wp, wq) = (
            s.weights(&mut pl.clone(), None, &[]),
            s.weights(&mut ql.clone(), None, &[]),
        );
        let greedy = argmax(&ql, None);
        let (mut ag, mut ac, mut am, mut ap) = (0usize, 0usize, 0usize, 0usize);
        let (mut pp, mut qp) = (vec![-9.0f32; vocab], vec![-9.0f32; vocab]);
        for i in 0..vocab {
            (pp[(i * 37 + 13) % vocab], qp[(i * 37 + 13) % vocab]) = (pl[i], ql[i]);
        }
        let (wp2, wq2) = (s.weights(&mut pp, None, &[]), s.weights(&mut qp, None, &[]));
        for pos in 0..trials {
            let u = gumbel::uniform(555, pos, 0) as f32;
            ag += usize::from(wp.holds(greedy, u));
            ac += usize::from(wp.draw(u) == wq.draw(u));
            am += usize::from(wp.draw_gumbel(555, pos) == wq.draw_gumbel(555, pos));
            ap += usize::from(wp2.draw_gumbel(555, pos) == wq2.draw_gumbel(555, pos));
        }
        let f = |c: usize| c as f64 / trials as f64;
        let (rg, rc, rm, rp) = (f(ag), f(ac), f(am), f(ap));
        assert!(
            rm > rg + 0.15 && rm > rc + 0.10 && (rm - rp).abs() < 0.015,
            "T={temp}: g={rg:.3} c={rc:.3} m={rm:.3} p={rp:.3}"
        );
    }
}
