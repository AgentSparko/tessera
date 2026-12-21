use super::{SuffixCfg, SuffixState};
use crate::spec_len::{CostModel, SpecLen, SpecStats};

#[test]
fn suffix_promotes_direct() {
    let mut hist = vec![
        10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 10, 20,
    ];
    let mut st = SuffixState::new(SuffixCfg::default(), &hist);
    let mut drafts = vec![30, 40];
    assert!(st.extend(&hist, &mut drafts, 15));
    assert_eq!(drafts, vec![30, 40, 50, 60, 70]);
    assert_eq!(st.observe(5, 5), (2, 2));
    assert!(st.is_hot());
    hist.extend_from_slice(&[30, 40, 50, 60, 70, 80]);
    let direct = st.peek_direct(&hist, 15).expect("hot direct match");
    assert_eq!(direct[..5], [90, 100, 110, 120, 130]);
    st.set_direct(direct.len());
    assert_eq!(st.observe(direct.len(), 4), (0, 0));
    assert!(st.is_hot());
}

#[test]
fn suffix_backs_off() {
    let hist = vec![1, 2, 3, 4, 99, 1, 2];
    let mut st = SuffixState::new(SuffixCfg::default(), &hist);
    let mut drafts = vec![3, 4];
    assert!(st.extend(&hist, &mut drafts, 15));
    assert_eq!(st.observe(drafts.len(), 2), (2, 2));
    assert!(!st.is_hot());
    let mut next = vec![3, 4];
    assert!(!st.extend(&hist, &mut next, 15));
    assert_eq!(next, vec![3, 4]);
}

#[test]
fn suffix_disabled_noop() {
    let hist = vec![1, 2, 3, 4, 5, 6, 1, 2];
    let mut st = SuffixState::new(SuffixCfg::OFF, &hist);
    let mut drafts = vec![3, 4];
    assert!(!st.extend(&hist, &mut drafts, 15));
    assert_eq!(drafts, vec![3, 4]);
    assert_eq!(st.observe(2, 2), (2, 2));
}

#[test]
fn suffix_self_stricter() {
    let mut hist = vec![99];
    let mut st = SuffixState::new(SuffixCfg::default(), &hist);
    hist.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 1, 2]);
    let mut short = vec![3, 4];
    assert!(!st.extend(&hist, &mut short, 15));
    hist.extend_from_slice(&[3, 4]);
    let mut long = vec![5, 6];
    assert!(st.extend(&hist, &mut long, 15));
    assert_eq!(long[2], 7);
    assert!(st.trim(&mut long));
    assert_eq!(long, vec![5, 6]);
    st.reset_round();
    assert!(!st.is_hot());
}

#[test]
fn suffix_l3_cap() {
    let prompt: Vec<u32> = (1..=60).collect();
    let mut hist = prompt.clone();
    let mut st = SuffixState::new(SuffixCfg::default(), &hist).with_cap(64);
    for t in 100..400u32 {
        hist.push(t);
    }
    let _ = st.peek_direct(&hist, 8);
    assert!(st.table_len() <= 64, "len={}", st.table_len());
    // Prompt prefix remains matchable after deterministic compaction.
    hist.extend_from_slice(&[1, 2, 3, 4, 5, 6]);
    let spec = SpecLen::fixed(6).with_cost(CostModel::dflash());
    let bypass = st
        .peek_bypass(&hist, &[], &spec, 12)
        .expect("prompt match survives compaction");
    assert_eq!(&bypass[..4], &[7, 8, 9, 10]);
}

#[test]
fn suffix_dflash_modes() {
    let custom = SuffixCfg::from_knob(|k, n| match (k, n) {
        ("spec", "suffix_min") => Some(3),
        ("spec", "suffix_max") => Some(32),
        ("spec", "suffix_bypass") => Some(8),
        _ => None,
    });
    assert_eq!(
        (custom.min_len, custom.max_k, custom.bypass_min),
        (3, 32, 8)
    );
    assert_eq!(SuffixCfg::from_knob(|_, _| None), SuffixCfg::default());
    let mut hist: Vec<u32> = (10..30).collect();
    hist.extend_from_slice(&[10, 11, 12, 13, 14, 15]);
    let mut st = SuffixState::new(SuffixCfg::default(), &hist);
    let flat_cost = CostModel {
        base_ms: 40.0,
        per_row_ms: 0.5,
        draft_round_ms: 6.0,
        draft_each_ms: 0.0,
    };
    let spec_flat = SpecLen::fixed(6).with_cost(flat_cost);
    let bypass = st
        .peek_bypass(&hist, &[], &spec_flat, 15)
        .expect("cold strong match bypasses GPU draft");
    assert!(bypass.len() >= 6);
    assert_eq!(&bypass[..4], &[16, 17, 18, 19]);
    st.set_direct(bypass.len());
    assert_eq!(st.observe(bypass.len(), bypass.len()), (0, 0));
    assert!(st.is_hot());
    // Steep MoE verify slope prevents wasteful over-stitching.
    let steep = CostModel {
        base_ms: 10.0,
        per_row_ms: 25.0,
        draft_round_ms: 6.0,
        draft_each_ms: 0.0,
    };
    let spec_steep = SpecLen::fixed(6).with_cost(steep);
    let mut drafts = vec![16, 17, 18, 19, 20, 21];
    assert!(!st.stitch((&hist, &[]), &mut drafts, (&spec_steep, None, 15)));
    assert_eq!(drafts.len(), 6);
    // Flat verify curve stitches past DSpark block_size=7.
    assert!(st.stitch((&hist, &[]), &mut drafts, (&spec_flat, None, 15)));
    assert!(drafts.len() > 6, "stitched len={}", drafts.len());
    assert_eq!(&drafts[6..9], &[22, 23, 24]);
    assert_eq!(st.observe(drafts.len(), drafts.len()), (6, 6));
}

fn counter_val(name: &str) -> u64 {
    tessera_engine_settings::metrics::text()
        .lines()
        .find_map(|l| l.strip_prefix(name)?.strip_prefix(' ')?.parse().ok())
        .unwrap_or(0)
}

#[test]
fn suffix_split_metrics() {
    let hist = vec![10, 20, 30, 40, 50, 60, 70, 80, 10, 20];

    let off = SuffixState::new(SuffixCfg::OFF, &hist);
    assert_eq!(off.split_counts(4, 3), ((4, 3), (0, 0)));

    let mut st = SuffixState::new(SuffixCfg::default(), &hist);
    assert_eq!(st.split_counts(4, 2), ((4, 2), (0, 0)));

    // Mode A bypass: all tokens attributed to suffix.
    st.set_direct(6);
    assert_eq!(st.split_counts(6, 4), ((0, 0), (6, 4)));
    assert_eq!(st.split_counts(5, 7), ((0, 0), (5, 5)));
    assert_eq!(st.observe(6, 4), (0, 0));

    // Mode B stitch: drafter prefix + suffix tail.
    let mut drafts = vec![30, 40];
    assert!(st.extend(&hist, &mut drafts, 15));
    let total = drafts.len();
    assert!(total > 2);
    assert_eq!(st.split_counts(total, 1), ((2, 1), (total - 2, 0)));
    assert_eq!(st.split_counts(total, 2), ((2, 2), (total - 2, 0)));
    assert_eq!(st.split_counts(total, 4), ((2, 2), (total - 2, 2)));
    assert_eq!(st.split_counts(2, 2), ((2, 2), (0, 0)));
    assert_eq!(st.split_counts(3, 3), ((2, 2), (1, 1)));

    let snap = || {
        [
            "tessera:spec_drafter_steps_total",
            "tessera:spec_drafter_draft_tokens_total",
            "tessera:spec_drafter_accepted_tokens_total",
            "tessera:spec_suffix_steps_total",
            "tessera:spec_suffix_bypass_steps_total",
            "tessera:spec_suffix_draft_tokens_total",
            "tessera:spec_suffix_accepted_tokens_total",
        ]
        .map(counter_val)
    };
    let b = snap();
    SpecStats::record_source_metrics((0, 0), (0, 0));
    SpecStats::record_source_metrics((4, 3), (0, 0));
    SpecStats::record_source_metrics((0, 0), (8, 6));
    SpecStats::record_source_metrics((3, 3), (5, 2));
    let a = snap();
    let d: Vec<u64> = a.iter().zip(b).map(|(x, y)| x - y).collect();
    assert_eq!(d, [2, 7, 6, 2, 1, 13, 8]);
}

#[test]
fn suffix_cursor_boilerplate() {
    let prompt: Vec<u32> = (0u32..40)
        .flat_map(|i| [1, 2, 3, 4, 5, 6, 1000 + i, 7, 8, 9, 10, 11])
        .collect();
    let mut hist = prompt.clone();
    let mut st = SuffixState::new(SuffixCfg::default(), &hist);
    let flat = SpecLen::fixed(5).with_cost(CostModel::default());
    hist.extend_from_slice(&prompt[6..18]);
    let d0 = st.peek_bypass(&hist, &[], &flat, 64).unwrap();
    assert_eq!(&d0[..4], &prompt[18..22]);
    st.set_direct(d0.len());
    st.observe(d0.len(), d0.len());
    hist.extend_from_slice(&prompt[18..30]);
    assert_eq!(st.peek_bypass(&hist, &[], &flat, 64).unwrap()[0], 1002);
    hist.extend_from_slice(&[9999, 9998]);
    hist.extend_from_slice(&prompt[30..36]);
    assert_eq!(
        st.peek_bypass(&hist, &[], &flat, 64).unwrap()[0],
        prompt[36]
    );
}
