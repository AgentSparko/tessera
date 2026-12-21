use super::{
    CostModel, DraftAction, LoadDepth, ProbeHold, SkipCooldown, SpecLen, StepTiming,
    batch_should_chain, prune_batch_depths,
};
use tessera_engine_comm::{Reader, Writer};

const SLOTS8: [u32; 8] = [0, 1, 2, 3, 4, 5, 6, 7];

fn timed(ranks: &mut [LoadDepth; 2], streams: usize, depth: usize, ms: f64) {
    ranks[0].time(streams, depth, ms);
    let sent = ranks[0].take().expect("timed");
    assert_eq!(ranks[1].take(), None);
    ranks.iter_mut().for_each(|r| r.observe(sent));
}

fn pick(ranks: &mut [LoadDepth; 2], specs: &[&SpecLen]) -> usize {
    let a = ranks[0].pick(specs.iter().copied(), 2);
    assert_eq!(ranks[1].pick(specs.iter().copied(), 2), a);
    a
}

fn spec_rate(max_k: usize, acc: f64) -> SpecLen {
    let mut s = SpecLen::fixed(max_k).with_mtp_seeds();
    s.seed = [acc; SpecLen::MAX_K + 1];
    s.seed[0] = 0.0;
    s
}

fn split(l: &mut LoadDepth, n: usize, vr: usize, vm: f64, ds: &[usize], dm: Option<f64>) {
    l.time_split(n, vr, vm, ds, dm);
    if let Some(m) = l.take() {
        l.observe(m);
    }
}

fn cal_ranks(mid_ds: &[usize], mid_ms: f64, full_ms: f64) -> [LoadDepth; 2] {
    let mut ranks = [LoadDepth::new(64), LoadDepth::new(64)];
    let pts = [
        (8, 34.0, &[0; 8][..], 4.0),
        (12, 38.0, &[1, 1, 1, 1, 0, 0, 0, 0], 9.0),
        (16, 45.0, mid_ds, mid_ms),
        (24, 57.0, &[4, 4, 4, 4, 0, 0, 0, 0], 18.0),
        (32, full_ms, &[4; 8], 26.0),
    ];
    for _ in 0..2 {
        for &(vrows, vms, ds, dms) in &pts {
            ranks[0].time_split(8, vrows, vms, ds, Some(dms));
            let sent = ranks[0].take().expect("split timing");
            assert_eq!(ranks[1].take(), None);
            ranks.iter_mut().for_each(|r| r.observe(sent));
        }
    }
    ranks
}

#[test]
fn depth_follows_cost() {
    let spec = SpecLen::fixed(2).with_mtp_seeds();
    let mut ranks = [LoadDepth::new(4), LoadDepth::new(4)];
    assert_eq!(pick(&mut ranks, &[&spec]), 2);
    for ms in [90.0, 30.0] {
        timed(&mut ranks, 1, 2, ms);
    }
    assert_eq!(pick(&mut ranks, &[&spec]), 1);
    for _ in 0..2 {
        timed(&mut ranks, 1, 1, 24.0);
    }
    for _ in 0..5 {
        assert_eq!(pick(&mut ranks, &[&spec]), 2);
    }
    timed(&mut ranks, 1, 2, 30.0);
    // Depth 1 has no time in the last 4 rounds.
    assert_eq!(pick(&mut ranks, &[&spec]), 1);
    assert_eq!(pick(&mut ranks, &[&spec, &spec]), 2);
    ranks[1].set_probe(0);
    assert_eq!(ranks[1].pick([&spec].into_iter(), 2), 2);
}

#[test]
fn hetero_prefers_high_acc() {
    let (hi, lo) = (spec_rate(4, 0.96), spec_rate(4, 0.15));
    let specs = [&hi, &hi, &hi, &hi, &lo, &lo, &lo, &lo];
    let mut ranks = cal_ranks(&[1; 8], 9.5, 70.0);
    let (a, _) = ranks[0].pick_hetero(&SLOTS8, &specs, &[4; 8], false);
    assert_eq!(a, ranks[1].pick_hetero(&SLOTS8, &specs, &[4; 8], false).0);
    let (hs, ls): (usize, usize) = (a[..4].iter().sum(), a[4..].iter().sum());
    assert!(hs > ls && a[0] >= 2 && a[4] == 0, "unexpected: {a:?}");
    let mut load = LoadDepth::new(0);
    let s4 = &SLOTS8[..4];
    assert_eq!(
        load.pick_hetero(s4, &specs[..4], &[3, 3, 3, 1], false).0,
        [3, 3, 3, 1]
    );
    assert_eq!(
        load.pick_hetero(s4, &specs[..4], &[16; 4], false).0,
        [16; 4]
    );
}

#[test]
fn hetero_reprobes_zero_slot() {
    let (hi, lo) = (spec_rate(4, 0.96), spec_rate(4, 0.05));
    let specs = [&hi, &hi, &hi, &hi, &lo, &lo, &lo, &lo];
    let mut ranks = cal_ranks(&[2, 2, 2, 2, 0, 0, 0, 0], 12.5, 72.0);
    let reprobed = (0..30).any(|_| {
        let (a, _) = ranks[0].pick_hetero(&SLOTS8, &specs, &[4; 8], false);
        assert_eq!(a, ranks[1].pick_hetero(&SLOTS8, &specs, &[4; 8], false).0);
        ranks.iter_mut().for_each(|r| r.record_kept(&SLOTS8, &a));
        a[4..].iter().any(|&d| d >= 1)
    });
    assert!(reprobed, "expected zero-draft slot re-probe");
}

#[test]
fn hetero_reprobes_all_zero() {
    let lo = spec_rate(4, 0.01);
    let (specs, owned, empty) = ([&lo; 8], vec![lo.clone(); 8], vec![Vec::new(); 8]);
    let mut load = LoadDepth::new(64);
    for _ in 0..2 {
        for rec in [
            ((1 << 30) | (8 << 16) | (8 << 1), 30.0),
            ((1 << 30) | (8 << 16) | (12 << 1) | 1, 40.0),
            ((1 << 30) | (8 << 16) | (16 << 1) | 1, 50.0),
            ((1 << 31) | (8 << 16), 2.0),
            ((1 << 31) | (((1 << 8) | 8) << 16) | 8, 12.0),
        ] {
            load.observe(rec);
        }
    }
    let saw = (0..30).any(|_| {
        let (got, forced) = load.pick_hetero(&SLOTS8, &specs, &[4; 8], false);
        let kept = prune_batch_depths(&owned, &got, &empty, Some(&load), forced);
        load.record_kept(&SLOTS8, &kept);
        kept.iter().any(|&d| d >= 1)
    });
    assert!(saw, "expected forced re-probe kept past pruning");
}

#[test]
fn chain_and_verify_probes() {
    let mut s = SpecLen::adaptive(15, CostModel::mtp());
    s.seed = [0.40; SpecLen::MAX_K + 1];
    s.seed[0] = 0.0;
    let no = [vec![], vec![]];
    assert!(!batch_should_chain(
        &[s.clone(), s],
        &[1, 1],
        &no,
        &[0, 1],
        None
    ));

    let s = spec_rate(1, 0.95).with_conf_prior();
    let (specs, owned, lps) = ([&s; 4], vec![s.clone(); 4], vec![vec![-10.0f32]; 4]);
    let mut load = LoadDepth::new(64);
    let mut hit_8 = false;
    for _ in 0..10 {
        let (got, hold) = load.pick_hetero(&SLOTS8[..4], &specs, &[1; 4], false);
        let kept = prune_batch_depths(&owned, &got, &lps, Some(&load), hold);
        load.record_kept(&SLOTS8[..4], &kept);
        let rows = 4 + kept.iter().sum::<usize>();
        hit_8 |= rows == 8;
        split(&mut load, 4, rows, 30.0 + rows as f64, &got, Some(5.0));
    }
    assert!(hit_8, "verify probe must reach bucket 8 past pruning");

    let lo = spec_rate(1, 0.05);
    let (owned, mut load, mut d1) = (vec![lo.clone(); 10], LoadDepth::new(64), [0; 10]);
    d1[0] = 1;
    for _ in 0..3 {
        split(&mut load, 10, 10, 30.0, &[0; 10], None);
        split(&mut load, 10, 11, 40.0, &d1, None);
    }
    let e10 = vec![vec![]; 10];
    let kept = prune_batch_depths(&owned, &[1; 10], &e10, Some(&load), ProbeHold::None);
    assert_eq!(kept.iter().sum::<usize>(), 0);
}

#[test]
fn hetero_zero_probe() {
    let lo = spec_rate(1, 0.01);
    let (specs, slots) = ([&lo; 32], (0..32u32).collect::<Vec<_>>());
    let mut load = LoadDepth::new(64);
    let mut zeros_after_50 = 0usize;
    for r in 0..160 {
        let (got, _) = load.pick_hetero(&slots, &specs, &[1; 32], false);
        load.record_kept(&slots, &got);
        let drafted: usize = got.iter().sum();
        zeros_after_50 += usize::from(r >= 50 && drafted == 0);
        let vms = if drafted == 0 { 30.0 } else { 42.0 };
        split(&mut load, 32, 32 + drafted, vms, &got, Some(5.0));
    }
    assert!(zeros_after_50 > 0, "stale zero-draft bucket must refresh");
}

#[test]
fn calibrated_timing_cooldown() {
    let cs = [
        CostModel::dflash(),
        CostModel::dual_dflash(),
        CostModel::mtp(),
        CostModel::mtp_metal(),
    ];
    assert!(
        cs.iter()
            .all(|c| c.draft_ms(0) == 0.0 && c.draft_ms(1) == c.draft_round_ms)
    );
    let df = |k| SpecLen::adaptive(k, CostModel::dflash());
    assert_eq!(
        df(7).with_block_draft().with_fine_levels().levels(),
        &[1, 2, 3, 4, 5, 6, 7]
    );
    assert_eq!(
        df(15).with_block_draft().with_fine_levels().levels(),
        &[1, 2, 3, 4, 5, 6, 7, 8, 11, 15]
    );
    assert_eq!(df(15).with_pow2_levels().levels(), &[1, 3, 7, 15]);
    assert_eq!(
        SpecLen::adaptive(4, CostModel::mtp())
            .with_mtp_seeds()
            .with_fine_levels()
            .levels(),
        &[1, 2, 3, 4]
    );
    let mut t = StepTiming::default();
    assert!(!t.observe_verify(0, 5.0) && !t.observe_verify(1, f64::NAN));
    assert!(!t.observe_verify(1, 250.0) && !t.observe_verify(1, 4.5) && t.observe_verify(1, 4.5));
    assert!(!t.observe_verify(1, 90.0) && !t.observe_verify(1, 0.5));
    assert!((t.verify_ms(1).unwrap() - 4.5).abs() < 1e-6);
    assert!(!t.observe_verify(1, 30.0) && !t.observe_verify(1, 30.0) && t.observe_verify(1, 30.0));
    assert!((t.verify_ms(1).unwrap() - 30.0).abs() < 1e-6);
    let mut b = StepTiming::default();
    assert!(!b.observe_verify(10, 120.0) && b.observe_verify(12, 120.0));
    assert_eq!(b.verify_ms(10), b.verify_ms(12));
    assert!(!b.observe_verify(13, 160.0) && b.observe_verify(16, 160.0));
    assert_eq!(b.verify_ms(14), b.verify_ms(16));
    let cal = |s: &mut SpecLen, pts: &[(usize, f64)], d: f64| {
        for &(r, m) in pts {
            assert!(
                !s.observe_verify(r, m * 5.0) && !s.observe_verify(r, m) && s.observe_verify(r, m)
            );
        }
        assert!(!s.observe_draft(d * 6.0) && !s.observe_draft(d) && s.observe_draft(d));
    };
    let mut mono = df(15).with_pow2_levels();
    cal(&mut mono, &[(1, 4.5), (4, 7.0), (8, 6.2)], 1.8);
    assert!(mono.verify_ms(8) >= mono.verify_ms(4) && mono.verify_ms(6) <= mono.verify_ms(8));
    let mut wt = StepTiming::default();
    let (st, sm) = StepTiming::pack_single(false, 1, 0, 16, 4.5, 0.0);
    let (bt, bm) = StepTiming::pack_single(true, 4, 2, 16, 6.4, 1.85);
    let (r, tot) = wt.apply_tagged(bt, bm).1.expect("steady feeds EKF");
    assert!(wt.apply_tagged(st, sm).1.is_none() && r == 4 && (tot - 8.25).abs() < 2e-3);
    // Multi-slot batch tags decode cleanly without mutating single-slot timing.
    assert!(StepTiming::unpack_batch(bt, bm).is_none());
    let (bs_t, bs_m) = StepTiming::pack_batch(true, 64, 15.2, 3.45);
    let (bv_t, bv_m) = StepTiming::pack_batch(false, 16, 11.0, 0.0);
    let (br_t, br_m) = StepTiming::pack_batch(true, 300, 20.0, 4.0);
    let (r1, tot1, dm1, d1) = StepTiming::unpack_batch(bs_t, bs_m).expect("split batch");
    assert!(r1 == 64 && d1 && (tot1 - 18.65).abs() < 2e-3 && (dm1.unwrap() - 3.45).abs() < 2e-3);
    let (r2, tot2, dm2, d2) = StepTiming::unpack_batch(bv_t, bv_m).expect("verify batch");
    assert!(r2 == 16 && !d2 && dm2.is_none() && (tot2 - 11.0).abs() < 1e-6);
    let (r3, tot3, dm3, d3) = StepTiming::unpack_batch(br_t, br_m).expect("wide batch");
    assert!(r3 == 300 && d3 && dm3.is_none() && (tot3 - 24.0).abs() < 1e-6);
    assert!(!wt.apply_tagged(bs_t, bs_m).0 && !wt.apply_tagged(bv_t, bv_m).0);
    let mut prose = SpecLen::adaptive(15, CostModel::dual_dflash())
        .with_pow2_levels()
        .with_allow_zero();
    cal(
        &mut prose,
        &[(1, 4.5), (2, 5.3), (4, 6.4), (8, 7.3), (16, 9.6)],
        1.85,
    );
    let mut w = Writer::default();
    prose.encode(&mut w);
    let mut dec = SpecLen::decode(&mut Reader(&w.0)).expect("decode");
    let mut code = prose.fresh();
    for _ in 0..10 {
        prose.observe(7, 0, None);
        dec.observe(7, 0, None);
        code.observe(15, 15, None);
    }
    assert!(dec.is_block_draft() && dec.allow_zero() && dec.cost == prose.cost);
    assert!(prose.choose(None, 15, 0) == 0 && dec.choose(None, 15, 0) == 0);
    assert!(
        code.choose(None, 15, 0) == 15 && prose.choose_for(DraftAction::Probe, None, 15, 0) == 1
    );
    let mut cd = SkipCooldown::default();
    assert!((0..4).all(|_| cd.decide(&prose, 15) == DraftAction::Skip));
    assert_eq!(cd.decide(&prose, 15), DraftAction::Probe);
    cd.on_step_result(&prose, 15, DraftAction::Probe, 1, 0);
    assert_eq!(cd.decide(&prose, 15), DraftAction::Skip);
    cd.on_step_result(&prose, 15, DraftAction::Probe, 1, 1);
    assert_eq!(cd.decide(&prose, 15), DraftAction::Probe);
    cd.on_step_result(&code, 15, DraftAction::Probe, 7, 7);
    assert_eq!(cd.decide(&code, 15), DraftAction::Run);
}

#[test]
fn prune_favors_confident() {
    let spec = SpecLen::adaptive(4, CostModel::mtp_metal())
        .with_levels(&[1, 2, 3, 4])
        .with_conf_prior()
        .with_allow_zero();
    let specs = [spec.clone(), spec];
    let lps = vec![
        vec![-0.01, -0.01, -0.01, -0.01],
        vec![-3.0, -3.0, -3.0, -3.0],
    ];
    let kept = prune_batch_depths(&specs, &[4, 4], &lps, None, ProbeHold::None);
    assert!(kept[0] > kept[1]);
}

#[test]
fn batch_depth_caps() {
    let caps = |policy| [1, 2, 3, 4, 16].map(|n| super::batch_cap(policy, n).min(3));
    assert_eq!(caps(0), [3; 5]);
    assert_eq!(caps(1), [3, 2, 1, 0, 0]);
    assert_eq!(caps(2), [3, 2, 1, 1, 1]);
}
