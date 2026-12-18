//! Parity checks for device-side D2D tap staging across skip cooldowns.

use super::ranks;
use super::{open_dflash as open_dr, open_tp_pair, spec_events, target_spec};
use tessera_engine::comm::Sockets;
use tessera_engine::testing::{collect_ids, gen_ids, open_target, req};
use tessera_engine_hooks::{Hooks, Row, TapsIn};
use tessera_models::decoder::{Config, stepper};
use tessera_models::dflash;
use tessera_models::shared::Swiglu;
use tessera_speculate::{BatchDFlash, CostModel, SpecLen, Speculate};
use tessera_speculate_core::spec_len::StagedTaps;
use tessera_testkit::{Noise, weights};
use tessera_trace::Norm;

/// Builds an adaptive policy tuned to trigger `k=0` skips.
pub fn fast_skip_policy(max_k: usize, allow_zero: bool) -> SpecLen {
    let cost = CostModel {
        base_ms: 4.5,
        per_row_ms: 0.35,
        draft_round_ms: 4.0,
        draft_each_ms: 0.0,
    };
    let mut sl = SpecLen::adaptive(max_k, cost).with_pow2_levels();
    for _ in 0..2 {
        for &(r, ms) in &[(1, 4.5), (2, 5.3), (4, 6.4)] {
            sl.observe_verify(r, ms);
        }
        sl.observe_draft(4.0);
    }
    if allow_zero { sl.with_allow_zero() } else { sl }
}

fn drain_batch(batch: &mut BatchDFlash<'_>, prompts: &[(&[u32], usize)]) -> Vec<Vec<u32>> {
    let mut rxs = Vec::with_capacity(prompts.len());
    for &(p, m) in prompts {
        let (tx, rx) = std::sync::mpsc::channel();
        batch.submit(req(p, m), Box::new(move |e| tx.send(e).is_ok()));
        rxs.push(rx);
    }
    while batch.step().unwrap() {}
    rxs.into_iter()
        .map(|rx| collect_ids(&rx.try_iter().collect::<Vec<_>>()))
        .collect()
}

/// Verifies D2D tap staging parity on CPU, GPU, and TP=2.
pub fn dflash_staged_d2d_parity() {
    let mut cfg = Config::toy(2, 48);
    (cfg.tied, cfg.stack.taps) = (false, vec![1, 2]);
    let spec2 = target_spec(cfg.stack.vocab, cfg.stack.hidden, cfg.stack.layers, false);
    let t_graph = stepper::<Norm, Swiglu>(&cfg);
    let d_graph = dflash::stepper::<Norm>(&dflash::Config::toy(&spec2, 4, 0, 2, 48));
    let (t_w, d_w) = (
        weights(&t_graph, &mut Noise(127)),
        weights(&d_graph, &mut Noise(131)),
    );
    let prompts: [(&[u32], usize); 2] = [(&[2, 6, 1, 4], 20), (&[7, 3, 5], 20)];
    for settings in tessera_run_device::testing::runs() {
        let mut base = open_target(&t_graph, &t_w, 48, &settings);
        let wants: Vec<Vec<u32>> = prompts
            .iter()
            .map(|&(p, m)| gen_ids(&mut base, req(p, m)))
            .collect();
        let is_gpu = settings.gpu().is_some();
        {
            let mut te = open_target(&t_graph, &t_w, 48, &settings);
            let mut dr = open_dr(&d_graph, &d_w, 48, &settings);
            let w_taps = te.tap_width().unwrap();
            let mut s_d2d = StagedTaps::new(0, 32);
            let mut s_host = StagedTaps::new(0, 0);
            let mut s_ovf = StagedTaps::new(1, 2);
            for (step, toks) in [[2u32, 6, 1].as_slice(), &[4, 7], &[3, 5]]
                .iter()
                .enumerate()
            {
                let rows: Vec<Row> = toks
                    .iter()
                    .enumerate()
                    .map(|(j, &tok)| Row {
                        slot: 0,
                        position: (step * 3 + j) as u32,
                        token: tok,
                    })
                    .collect();
                let raw = te.step_taps_only(&rows).unwrap();
                let (mut c0, mut c1, mut c2) = (None, None, None);
                let (off, keep) = if step == 0 { (1, 2) } else { (0, toks.len()) };
                let r_mut = dr.runner_mut();
                s_d2d
                    .push_slice(r_mut, te.runner(), &raw, &mut c0, (off, keep, w_taps))
                    .unwrap();
                s_host
                    .push_slice(r_mut, te.runner(), &raw, &mut c1, (off, keep, w_taps))
                    .unwrap();
                s_ovf
                    .push_slice(r_mut, te.runner(), &raw, &mut c2, (off, keep, w_taps))
                    .unwrap();
            }
            if is_gpu {
                assert!(s_d2d.is_device() && !s_host.is_device() && !s_ovf.is_device());
            }
            let r_mut = dr.runner_mut();
            s_d2d.drain_host(r_mut, w_taps).unwrap();
            let (TapsIn::Host(a), TapsIn::Host(b), TapsIn::Host(c)) = (
                s_d2d.as_in().unwrap(),
                s_host.as_in().unwrap(),
                s_ovf.as_in().unwrap(),
            ) else {
                panic!("expected drained host slices");
            };
            assert_eq!(a.len(), 6 * w_taps);
            assert!(a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()));
            assert!(a.iter().zip(c).all(|(x, y)| x.to_bits() == y.to_bits()));
        }
        let run_solo = |cap: usize| {
            let mut te = open_target(&t_graph, &t_w, 48, &settings);
            let mut dr = open_dr(&d_graph, &d_w, 48, &settings);
            dr.set_stage_cap(cap);
            let sl = fast_skip_policy(3, true);
            let (ev, _) = spec_events(|e| {
                Speculate::new(&mut te, &mut dr)
                    .unwrap()
                    .with_spec_len(sl)
                    .generate(req(prompts[0].0, prompts[0].1), e)
            });
            (collect_ids(&ev), dr.launches(), dr.stage_stats())
        };
        let (ids_d2d, l_d2d, s_d2d) = run_solo(32);
        let (ids_host, l_host, s_host) = run_solo(0);
        let (ids_ovf, l_ovf, s_ovf) = run_solo(2);
        assert_eq!(ids_d2d, wants[0]);
        assert_eq!(ids_host, wants[0]);
        assert_eq!(ids_ovf, wants[0]);
        assert!(l_d2d < 15 && l_host < 15 && l_ovf < 15);
        if is_gpu {
            assert!(s_d2d.0 > 0 && s_d2d.1 == 0, "solo d2d={s_d2d:?}");
            assert!(s_host.0 == 0 && s_host.1 > 0, "solo host={s_host:?}");
            assert!(s_ovf.0 > 0 && s_ovf.1 > 0, "solo ovf={s_ovf:?}");
        }
        let run_batch = |cap: usize| {
            let mut te = open_target(&t_graph, &t_w, 48, &settings);
            let mut dr = open_dr(&d_graph, &d_w, 48, &settings);
            dr.set_stage_cap(cap);
            let mut batch = BatchDFlash::new(&mut te, &mut dr)
                .unwrap()
                .with_spec_len(fast_skip_policy(3, true))
                .with_prefill_chunk(3);
            let outs = drain_batch(&mut batch, &prompts);
            (outs, dr.launches(), dr.stage_stats())
        };
        let (bo_d2d, bl_d2d, bs_d2d) = run_batch(32);
        let (bo_host, bl_host, bs_host) = run_batch(0);
        let (bo_ovf, bl_ovf, bs_ovf) = run_batch(2);
        assert_eq!(bo_d2d, wants);
        assert_eq!(bo_host, wants);
        assert_eq!(bo_ovf, wants);
        assert!(bl_d2d < 25 && bl_host < 25 && bl_ovf < 25);
        if is_gpu {
            assert!(bs_d2d.0 > 0 && bs_d2d.1 == 0, "batch d2d={bs_d2d:?}");
            assert!(bs_host.0 == 0 && bs_host.1 > 0, "batch host={bs_host:?}");
            assert!(bs_ovf.0 > 0 && bs_ovf.1 > 0, "batch ovf={bs_ovf:?}");
        }
        if is_gpu {
            let open = |_, s: Sockets, c| {
                open_tp_pair(
                    (&t_graph, 127),
                    (&d_graph, 131),
                    &settings,
                    (Box::new(s), c),
                )
            };
            let skip = || fast_skip_policy(3, true);
            let (l_stats, f_stats) = ranks(
                open,
                |(te, dr)| {
                    let mut batch = BatchDFlash::new(te, dr).unwrap().with_spec_len(skip());
                    assert_eq!(drain_batch(&mut batch, &prompts), wants);
                    te.dismiss().unwrap();
                    dr.stage_stats()
                },
                |(te, dr)| {
                    let b = BatchDFlash::new(te, dr).unwrap();
                    b.with_spec_len(skip()).follow().unwrap();
                    dr.stage_stats()
                },
            );
            assert!(l_stats.0 > 0 && l_stats.1 == 0, "tp0={l_stats:?}");
            assert!(f_stats.0 > 0 && f_stats.1 == 0, "tp1={f_stats:?}");
        }
    }
}
