use crate::mtp_draft::{MtpDrafter, MtpJob, draft_mtp, draft_mtp_batch};
use crate::mtp_headless::{draft_batch_headless, read_last_ext, split_tail_prefill};
use crate::spec_len::{CostModel, ProbeHold, SpecLen};
use crate::speculate::Drafter;
use tessera_engine::testing::{
    host_settings, loopback_links, open_ranked_target, open_target, ple_table, two_place,
};
use tessera_engine::{Engine, PleConfig, PleStore, Recipe, Settings, Weight};
use tessera_engine_hooks::{Hooks, TapsBuf, TapsIn};
use tessera_graph::Graph;
use tessera_interp::Tensor;
use tessera_models::{mistral5, mla, mtp, qwen4_exp};
use tessera_run_device::testing::runs;
use tessera_speculate_cases::testing::{mla_cfg, ple_file};
use tessera_testkit::{Noise, max_abs_diff, weights};

fn cfg_mla() -> mla::Config {
    let mut c = mla_cfg(true, 64);
    (c.stack.vocab, c.stack.max_seqs) = (128, 2);
    c
}

fn run_draft(
    t: &mut dyn Hooks,
    d: &mut MtpDrafter,
    spec: &SpecLen,
    slot: u32,
    toks: &[u32],
    tb: &TapsBuf,
    avail: usize,
) -> (Vec<u32>, Option<Vec<f32>>) {
    draft_mtp(t, d, spec, slot, 0, toks, tb, None, toks.len(), avail, None).unwrap()
}

fn job(
    slot: u32,
    old_start: u32,
    new_start: usize,
    tokens: &[u32],
    tap_row_off: usize,
) -> MtpJob<'_> {
    MtpJob {
        slot,
        old_start,
        new_start,
        tokens,
        tap_row_off,
    }
}

fn ws(ts: &[Tensor]) -> Vec<Weight> {
    ts.iter().cloned().map(Weight::Floats).collect()
}

type Link = Box<dyn tessera_engine::comm::Transport>;

/// Seeded tap values near zero.
fn noise_taps(seed: u64, n: usize) -> Vec<f32> {
    let mut rng = Noise(seed);
    (0..n).map(|_| rng.draw() * 0.2).collect()
}

/// A loaded MTP drafter. Ranked with `sums`.
fn open_mtp(g: Graph, ctx: usize, w: &[Tensor], s: &Settings, sums: Option<Link>) -> MtpDrafter {
    let r = &Recipe::default();
    let mut d = match sums {
        Some(sums) => MtpDrafter::open_ranked(g, ctx, (r, s), two_place(true), sums),
        None => MtpDrafter::open(g, ctx, r, s),
    }
    .unwrap();
    d.load(&ws(w)).unwrap();
    d
}

/// One rank of a TP=2 target and MTP pair.
fn ranked_pair(
    (tg, mg): (Graph, Graph),
    (tw, mw): (&[Tensor], &[Tensor]),
    ctx: usize,
    (sums, ctl): (Link, Link),
) -> (Engine, MtpDrafter) {
    let s = host_settings();
    let [ts, ms] = Drafter::share_transport(sums);
    let t = open_ranked_target(tg, ctx, &s, two_place(true), (ts, ctl), &ws(tw));
    (t, open_mtp(mg, ctx, mw, &s, Some(ms)))
}

/// Runs `rank` on two ranks. Gives rank 0 output.
fn on_two<R: Send + 'static>(rank: impl Fn((Link, Link)) -> R + Clone + Send + 'static) -> R {
    let [[s0, s1], [c0, c1]] = loopback_links();
    let follow = rank.clone();
    let f = std::thread::spawn(move || follow((Box::new(s1), Box::new(c1))));
    let out = rank((Box::new(s0), Box::new(c0)));
    f.join().unwrap();
    out
}

/// Base, body, MTP and headless weights, and PLE.
fn setup(cfg: &mla::Config, seed: u64, tag: &str) -> ([Vec<Tensor>; 4], PleConfig) {
    let bg = mla::stepper::<mla::Moe>(cfg);
    let hg = mtp::headless_host_embed::<mla::Moe>(&mtp::config(cfg, true));
    let (bt, ht) = (
        weights(&bg, &mut Noise(seed)),
        weights(&hg, &mut Noise(seed + 1)),
    );
    let mut ft = vec![bt[0].clone()];
    ft.extend(ht.iter().cloned());
    ft.push(bt.last().unwrap().clone());
    let dir = tessera_testkit::scratch(&format!("{}-{tag}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (v, h) = (cfg.stack.vocab as usize, cfg.stack.hidden as usize);
    let ple = ple_file(&dir, bt[0].floats().unwrap(), v, h);
    let body = bt[1..].to_vec();
    ([bt, body, ft, ht], ple)
}

#[test]
fn mla_draft_parity_tp1() {
    let cfg = cfg_mla();
    let (bg, hg, fg, mg) = (
        mla::stepper::<mla::Moe>(&cfg),
        mla::stepper_host_embed::<mla::Moe>(&cfg),
        mtp::stepper::<mla::Moe>(&mtp::config(&cfg, true)),
        mtp::headless_host_embed::<mla::Moe>(&mtp::config(&cfg, true)),
    );
    let ([bt, body, ft, ht], ple) = setup(&cfg, 41, "mtp-tp1");
    let s = host_settings();
    let (mut t_full, mut t_host) = (
        open_target(&bg, &bt, 24, &s),
        open_target(&hg, &body, 24, &s),
    );
    t_host.set_ple(PleStore::open(ple).unwrap());
    let mut dr_full = open_mtp(fg, 24, &ft, &s, None);
    let mut dr_head = open_mtp(mg, 24, &ht, &s, None);
    dr_full.warm(8).unwrap();
    let toks = [3u32, 9, 4, 11];
    let taps = noise_taps(55, toks.len() * cfg.stack.hidden as usize);
    let (wf, wh) = (dr_full.wants(), dr_head.wants());
    let fo = dr_full
        .run_taps(&mut t_full, (0, 0), &toks, TapsIn::Host(&taps), wf, true)
        .unwrap();
    let ho = dr_head
        .run_taps(&mut t_host, (0, 0), &toks, TapsIn::Host(&taps), wh, true)
        .unwrap();
    assert!(
        max_abs_diff(
            &dr_head.read_floats(ho[0]).unwrap(),
            &dr_full.read_floats(fo[1]).unwrap()
        ) < 1e-4
    );
    let ft0 = dr_full.ids(fo[0]).unwrap()[0];
    let (ht0, _, _) =
        read_last_ext(&mut t_host, &dr_head, &ho, toks.len(), false, None, false).unwrap();
    assert_eq!(ht0, ft0);
    let (spec, tb) = (SpecLen::fixed(2), TapsBuf::Host(taps));
    let (fd, _) = run_draft(&mut t_full, &mut dr_full, &spec, 1, &toks, &tb, 2);
    let (hd, _) = run_draft(&mut t_host, &mut dr_head, &spec, 1, &toks, &tb, 2);
    assert_eq!((hd.len(), &hd), (2, &fd));
}

fn run_tp2_rank(
    cfg: &mla::Config,
    headless: bool,
    taps: Vec<f32>,
    tag: &str,
    links: (Link, Link),
) -> (Vec<f32>, Vec<Vec<u32>>) {
    let (tg, dg) = if headless {
        (
            mla::stepper_host_embed::<mla::Moe>(cfg),
            mtp::headless_host_embed::<mla::Moe>(&mtp::config(cfg, true)),
        )
    } else {
        (
            mla::stepper::<mla::Moe>(cfg),
            mtp::stepper::<mla::Moe>(&mtp::config(cfg, true)),
        )
    };
    let ([bt, body, ft, ht], ple) = setup(cfg, 67, tag);
    let (tw, dw) = if headless { (body, ht) } else { (bt, ft) };
    let (mut t, mut d) = ranked_pair((tg, dg), (&tw, &dw), 24, links);
    if headless {
        t.set_ple(PleStore::open(ple).unwrap());
    }
    let w = d.wants();
    let o = d
        .run_taps(
            &mut t,
            (0, 0),
            &[2, 6, 1],
            TapsIn::Host(&taps[..3 * d.hidden()]),
            w,
            true,
        )
        .unwrap();
    let hid = d.read_floats(o[usize::from(!headless)]).unwrap();
    let jobs = [job(0, 3, 6, &[1, 7, 2], 0), job(1, 0, 3, &[4, 5, 3], 3)];
    let res = draft_mtp_batch(&mut t, &mut d, &jobs, &TapsBuf::Host(taps), None, 2).unwrap();
    (hid, res)
}

#[test]
fn mla_draft_parity_tp2() {
    let cfg = cfg_mla();
    let taps = noise_taps(83, 6 * cfg.stack.hidden as usize);
    let run_pair = |headless: bool| {
        let (cf, tf) = (cfg.clone(), taps.clone());
        on_two(move |links: (Link, Link)| {
            let tag = format!("tp2-{}", links.0.rank());
            run_tp2_rank(&cf, headless, tf.clone(), &tag, links)
        })
    };
    let ((fh, fd), (hh, hd)) = (run_pair(false), run_pair(true));
    assert!(max_abs_diff(&hh, &fh) < 1e-4);
    assert_eq!(hd.len(), 2);
    assert_eq!(hd[0].len(), 2);
    assert_eq!(hd, fd);
}

fn check_qwen4_case(
    tg: &tessera_graph::Graph,
    mg: &tessera_graph::Graph,
    hid_w: usize,
    tap_w: usize,
    use_ple: bool,
) {
    let tw = weights(tg, &mut Noise(101));
    let mw = weights(mg, &mut Noise(103));
    let taps_data = noise_taps(107, 6 * tap_w);
    for settings in runs() {
        let mut target = open_target(tg, &tw, 16, &settings);
        if use_ple {
            target.set_ple(PleStore::open(ple_table().1).unwrap());
        }
        let mut drafter = open_mtp(mg.clone(), 16, &mw, &settings, None);
        assert_eq!(drafter.tap_width(), tap_w);
        assert_eq!(drafter.hidden(), tap_w);
        assert_eq!(drafter.unembed_width(), hid_w);
        assert_eq!(target.tap_width(), Some(tap_w));

        let wants = drafter.wants();
        let toks = [2u32, 5, 1];
        let outs = drafter
            .run_taps(
                &mut target,
                (0, 0),
                &toks,
                TapsIn::Host(&taps_data[..3 * tap_w]),
                wants,
                true,
            )
            .unwrap();
        assert_eq!(outs.len(), 2);
        let (tok0, _, kept) =
            read_last_ext(&mut target, &drafter, &outs, toks.len(), true, None, false).unwrap();
        let sample_all = drafter.read_floats(outs[0]).unwrap();
        let (direct_ids, _) = target
            .pick_hidden_ext(
                None,
                Some(&sample_all[2 * hid_w..3 * hid_w]),
                1,
                None,
                false,
            )
            .unwrap();
        assert_eq!(tok0, direct_ids[0]);
        let multi_all = drafter.read_floats(outs[1]).unwrap();
        let want_chain = &multi_all[2 * tap_w..3 * tap_w];
        match kept {
            TapsBuf::Host(v) => {
                assert_eq!(v.len(), tap_w);
                assert!(max_abs_diff(&v, want_chain) < 1e-5);
            }
            TapsBuf::Device { slot, addr, rows } => {
                assert_eq!(rows, 1);
                assert_eq!(slot, outs[1]);
                let base = drafter.address(outs[1]).unwrap();
                assert_eq!(addr, base + (2 * tap_w * 4) as u64);
            }
        }

        let tb = TapsBuf::Host(taps_data[..3 * tap_w].to_vec());
        let mut draft =
            |spec: &SpecLen| run_draft(&mut target, &mut drafter, spec, 1, &toks, &tb, 3);
        let (d_fix, lp_none) = draft(&SpecLen::fixed(3));
        assert!(d_fix.len() == 3 && lp_none.is_none());
        let adapt = SpecLen::adaptive(3, CostModel::mtp());
        let (d_adp, lp_some) = draft(&adapt);
        assert!(d_adp.len() <= 3 && lp_some.is_some());

        let jobs = [job(0, 3, 6, &[1, 4, 2], 0), job(1, 3, 6, &[3, 2, 1], 3)];
        let full_tb = TapsBuf::Host(taps_data.clone());
        let batch_out =
            draft_mtp_batch(&mut target, &mut drafter, &jobs, &full_tb, None, 3).unwrap();
        assert_eq!(
            (batch_out.len(), batch_out[0].len(), batch_out[1].len()),
            (2, 3, 3)
        );
        let mut headless = |caps: &[usize], specs: &[SpecLen]| {
            let tb = (&full_tb, None);
            let hold = (None, ProbeHold::None);
            draft_batch_headless(
                &mut target,
                &mut drafter,
                &jobs,
                tb,
                (caps, specs, None),
                hold,
            )
            .unwrap()
        };
        let (adp_out, adp_lps, _) = headless(&[3, 3], &[adapt.clone(), adapt]);
        assert_eq!(
            (adp_out.len(), adp_out[0].len(), adp_out[1].len()),
            (2, adp_lps[0].len(), adp_lps[1].len())
        );

        // Per-slot heterogeneous caps compact active rows before chaining.
        for caps in [[3, 1], [2, 0], [0, 0]] {
            let (out, _, exec) = headless(&caps, &[]);
            assert_eq!(([out[0].len(), out[1].len()], exec), (caps, caps.to_vec()));
        }
    }
}

/// Fixed draft on dense qwen4. Ranked with `links`.
fn qwen4_draft(cfg: &qwen4_exp::Config, taps: Vec<f32>, links: Option<(Link, Link)>) -> Vec<u32> {
    let tg = qwen4_exp::stepper::<qwen4_exp::DenseMlp>(cfg);
    let mg = qwen4_exp::mtp_stepper::<qwen4_exp::DenseMlp>(&qwen4_exp::mtp_config(cfg));
    let (tw, mw) = (weights(&tg, &mut Noise(131)), weights(&mg, &mut Noise(137)));
    let s = host_settings();
    let (mut t, mut d) = match links {
        Some(links) => ranked_pair((tg, mg), (&tw, &mw), 16, links),
        None => (
            open_target(&tg, &tw, 16, &s),
            open_mtp(mg, 16, &mw, &s, None),
        ),
    };
    let (spec, tb) = (SpecLen::fixed(3), TapsBuf::Host(taps));
    run_draft(&mut t, &mut d, &spec, 0, &[2, 5, 1], &tb, 3).0
}

fn check_qwen4_tp2(cfg: &qwen4_exp::Config) {
    let taps = noise_taps(139, 3 * (cfg.hc_count * cfg.stack.hidden) as usize);
    let want = qwen4_draft(cfg, taps.clone(), None);
    let cf = cfg.clone();
    let got = on_two(move |links: (Link, Link)| qwen4_draft(&cf, taps.clone(), Some(links)));
    assert_eq!(got, want);
}

#[test]
fn qwen4_dual_width_chain() {
    let mut moe_cfg = qwen4_exp::Config::tiny();
    moe_cfg.stack.taps = vec![qwen4_exp::mtp_tap_layer(&moe_cfg)];
    check_qwen4_case(
        &qwen4_exp::stepper::<qwen4_exp::Moe>(&moe_cfg),
        &qwen4_exp::mtp_stepper::<qwen4_exp::Moe>(&qwen4_exp::mtp_config(&moe_cfg)),
        moe_cfg.stack.hidden as usize,
        (moe_cfg.hc_count * moe_cfg.stack.hidden) as usize,
        true,
    );
    let mut dense_cfg = qwen4_exp::Config::dense_tiny();
    dense_cfg.stack.taps = vec![qwen4_exp::mtp_tap_layer(&dense_cfg)];
    check_qwen4_case(
        &qwen4_exp::stepper::<qwen4_exp::DenseMlp>(&dense_cfg),
        &qwen4_exp::mtp_stepper::<qwen4_exp::DenseMlp>(&qwen4_exp::mtp_config(&dense_cfg)),
        dense_cfg.stack.hidden as usize,
        (dense_cfg.hc_count * dense_cfg.stack.hidden) as usize,
        false,
    );
    check_qwen4_tp2(&dense_cfg);
}

#[test]
fn mistral5_headless_mtp() {
    let mut cfg = mistral5::Config::mistral5_small();
    (cfg.stack.ffn, cfg.stack.max_seqs, cfg.stack.max_context) = (512, 2, 16);
    cfg.stack.taps = vec![mistral5::mtp_tap_layer(&cfg)];
    let taps = noise_taps(151, 3 * cfg.stack.hidden as usize);
    let go = |c: &mistral5::Config, tp: Vec<f32>, links: Option<(Link, Link)>| {
        let tg = mistral5::stepper::<mistral5::Moe>(c);
        let mg = mistral5::mtp_stepper::<mistral5::Moe>(&mistral5::mtp_config(c));
        let (tw, mw) = (weights(&tg, &mut Noise(151)), weights(&mg, &mut Noise(157)));
        let s = host_settings();
        let (mut t, mut d) = match links {
            Some(l) => ranked_pair((tg, mg), (&tw, &mw), 16, l),
            None => (
                open_target(&tg, &tw, 16, &s),
                open_mtp(mg, 16, &mw, &s, None),
            ),
        };
        assert!(t.stateful());
        let (spec, tb) = (SpecLen::fixed(3), TapsBuf::Host(tp));
        run_draft(&mut t, &mut d, &spec, 0, &[2, 5, 1], &tb, 3).0
    };
    let want = go(&cfg, taps.clone(), None);
    let (cf, tf) = (cfg.clone(), taps.clone());
    assert_eq!(on_two(move |l| go(&cf, tf.clone(), Some(l))), want);
    assert_eq!(want.len(), 3);
}

#[test]
fn split_prep_tp2() {
    let mut cfg = cfg_mla();
    cfg.stack.taps = vec![cfg.stack.layers - 1];
    let tg = mla::stepper::<mla::Moe>(&cfg);
    let mg = mtp::stepper::<mla::Moe>(&mtp::config(&cfg, false));
    let hidden = cfg.stack.hidden as usize;
    let taps = noise_taps(163, 3 * hidden);
    let [[s0, s1], [c0, c1]] = loopback_links();
    let (tg1, mg1, taps1) = (tg.clone(), mg.clone(), taps.clone());
    let f = std::thread::spawn(move || {
        let (tw1, mw1) = (
            weights(&tg1, &mut Noise(151)),
            weights(&mg1, &mut Noise(157)),
        );
        let (mut t, mut d) =
            ranked_pair((tg1, mg1), (&tw1, &mw1), 24, (Box::new(s1), Box::new(c1)));
        // Force a rank-local replan OverBudget before submit.
        d.core.runner.base_mut().budget = Some(1);
        split_tail_prefill(
            &mut t,
            &mut d,
            0,
            0,
            vec![1, 2, 3],
            TapsBuf::Host(taps1),
            hidden,
        )
        .err()
    });
    let (tw, mw) = (weights(&tg, &mut Noise(151)), weights(&mg, &mut Noise(157)));
    let (mut t, mut d) = ranked_pair((tg, mg), (&tw, &mw), 24, (Box::new(s0), Box::new(c0)));
    let e0 = split_tail_prefill(
        &mut t,
        &mut d,
        0,
        0,
        vec![1, 2, 3],
        TapsBuf::Host(taps),
        hidden,
    )
    .err();
    let e1 = f.join().unwrap();
    assert!(
        matches!(
            e0,
            Some(tessera_engine_hooks::Error::Run(
                tessera_run::Error::OverBudget { .. }
            ))
        ),
        "expected agreed OverBudget on rank 0, got {e0:?}"
    );
    assert!(
        matches!(
            e1,
            Some(tessera_engine_hooks::Error::Run(
                tessera_run::Error::OverBudget { .. }
            ))
        ),
        "expected agreed OverBudget on rank 1, got {e1:?}"
    );
}
