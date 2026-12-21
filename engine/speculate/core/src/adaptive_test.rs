use crate::adaptive::{BatchAdaptive, Mode, ModeTokens, SlotAsk, StepCost};
use std::collections::HashMap;

#[test]
fn adaptive_budget() {
    let mut cost = StepCost::new((44.0, 8.0, 6.0), Some((256, 8)));
    // Cold capture spike before steady observations is ignored.
    cost.observe(4, 1800.0);
    assert_eq!(cost.observations(), 0);
    for step in 0..40 {
        let rows = [2, 4, 8, 12, 16][step % 5];
        let touched = 256.0 * (1.0 - (1.0 - 8.0 / 256.0f64).powf(0.8 * rows as f64));
        let ms = 50.0 + 1.3 * touched + 0.5 * rows as f64;
        cost.observe(rows, ms);
    }
    assert!(cost.observations() >= 38);
    let p4 = cost.cost(4);
    let p16 = cost.cost(16);
    assert!((p4 - 84.0).abs() < 6.0, "p4={p4}");
    assert!((p16 - 168.0).abs() < 12.0, "p16={p16}");
    // Post-warmup outlier spike does not corrupt learned model.
    cost.observe(4, 900.0);
    assert!((cost.cost(4) - p4).abs() < 1e-6);

    // Fast hardware rescales down cleanly after two steady samples.
    let mut fast = StepCost::new((44.0, 8.0, 6.0), None);
    fast.observe(4, 10.0);
    fast.observe(4, 10.2);
    assert!(fast.cost(4) < 15.0);

    // Dense top_k == experts uses dense cost without NaN.
    let mut dense = StepCost::new((44.0, 8.0, 6.0), Some((8, 8)));
    dense.observe(4, 20.0);
    dense.observe(4, 20.2);
    dense.observe(8, 25.0);
    assert!(dense.cost(4).is_finite() && dense.cost(8).is_finite());

    // Heterogeneous batch gives more drafts to easy slot.
    let mut ctl = BatchAdaptive::new(7, (44.0, 8.0, 6.0), Some((256, 8)));
    ctl.set_tokens(ModeTokens {
        backticks: HashMap::from([(10, "``".into()), (11, "`\n".into())]),
        tool_open: vec![20],
        tool_close: vec![21],
    });
    let mut easy = ctl.new_slot();
    let mut hard = ctl.new_slot();
    easy.scan(ctl.tokens(), &[10, 11]);
    assert_eq!(easy.mode(), Mode::Code);
    for _ in 0..12 {
        ctl.observe(&mut easy, 7, 7);
        ctl.observe(&mut hard, 2, 0);
    }
    let ks = ctl.alloc_drafts(
        (0, 0, 0.0),
        &[
            SlotAsk {
                rates: &easy,
                avail: 7,
                cond: None,
            },
            SlotAsk {
                rates: &hard,
                avail: 7,
                cond: None,
            },
        ],
    );
    assert!(ks[0] > ks[1], "expected easy > hard, got {ks:?}");
    assert!(ks[1] >= 1);

    // Tool markers switch mode cleanly.
    hard.scan(ctl.tokens(), &[20]);
    assert_eq!(hard.mode(), Mode::Tool);
    hard.scan(ctl.tokens(), &[21]);
    assert_eq!(hard.mode(), Mode::Prose);
}

#[test]
fn adaptive_c4_alloc() {
    use tessera_engine_hooks::row_bucket;
    let ask = |r, c| SlotAsk {
        rates: r,
        avail: 7,
        cond: Some(c),
    };
    let (low, hi, med) = ([0.30; 7], [0.90; 7], [0.70; 7]);
    // Low-p C=4 with 14ms draft jump picks k=0.
    let mut ctl = BatchAdaptive::new(7, (24.0, 5.0, 14.0), Some((384, 8)));
    let s = ctl.new_slot();
    assert_eq!(
        ctl.alloc_drafts(
            (0, 0, 0.0),
            &[ask(&s, &low), ask(&s, &low), ask(&s, &low), ask(&s, &low)]
        ),
        [0; 4]
    );
    assert!(ctl.step_cost_for(4, false) + 13.0 < ctl.step_cost_for(4, true));
    // Heterogeneous C=4 allocates drafts to high-p slot only.
    let mut ctl_h = BatchAdaptive::new(7, (24.0, 5.0, 6.0), Some((384, 8)));
    let sh = ctl_h.new_slot();
    let ks_h = ctl_h.alloc_drafts(
        (0, 0, 0.0),
        &[
            ask(&sh, &hi),
            ask(&sh, &low),
            ask(&sh, &low),
            ask(&sh, &low),
        ],
    );
    assert!(ks_h[0] >= 4 && ks_h[1..] == [0, 0, 0], "got {ks_h:?}");
    // Moderate C=4 aligns to a compact `row_bucket` at most 16.
    let mut ctl_m = BatchAdaptive::new(7, (24.0, 5.0, 4.0), Some((384, 8)));
    let sm = ctl_m.new_slot();
    let ks_m = ctl_m.alloc_drafts(
        (0, 0, 0.0),
        &[
            ask(&sm, &med),
            ask(&sm, &med),
            ask(&sm, &med),
            ask(&sm, &med),
        ],
    );
    let rows = 4 + ks_m.iter().sum::<usize>();
    assert!(
        rows == row_bucket(rows) && rows > 4 && rows <= 16,
        "rows={rows} ks={ks_m:?}"
    );
    // Mixed C=8 batch does not starve moderate slots.
    let mut ctl_mix = BatchAdaptive::new(15, (7.0, 0.5, 2.5), Some((256, 8)));
    let smix = ctl_mix.new_slot();
    let (fast, slow) = ([0.92; 15], [0.58; 15]);
    let ask15 = |r, c| SlotAsk {
        rates: r,
        avail: 15,
        cond: Some(c),
    };
    let ks_mix = ctl_mix.alloc_drafts(
        (0, 0, 0.0),
        &[
            ask15(&smix, &fast),
            ask15(&smix, &fast),
            ask15(&smix, &fast),
            ask15(&smix, &fast),
            ask15(&smix, &slow),
            ask15(&smix, &slow),
            ask15(&smix, &slow),
            ask15(&smix, &slow),
        ],
    );
    assert!(
        ks_mix[4..].iter().all(|&k| k >= 2),
        "moderate slots starved: {ks_mix:?}"
    );
}
