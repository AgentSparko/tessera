use super::{CostModel, DraftAction, SkipEvent, SkipState, SpecLen};

#[test]
fn skip_state_steps() {
    let spec = SpecLen::adaptive(4, CostModel::mtp_metal()).with_allow_zero();
    let (z, r) = (
        SkipEvent::Verified(&spec, 4, 0, 0),
        SkipEvent::Ready(&spec, 4),
    );
    let (h, t) = (SkipEvent::Hold, SkipEvent::Throttle(true));
    let rows: [(&[SkipEvent], DraftAction); 5] = [
        (&[], DraftAction::Run),
        (&[h], DraftAction::Skip),
        (&[z, z, z, z, z, r], DraftAction::Skip),
        (&[t, z, z, z, z, z, r], DraftAction::Run),
        (&[h, z, z, z, z, z, r], DraftAction::Run),
    ];
    for (i, (events, want)) in rows.into_iter().enumerate() {
        let mut state = SkipState::default();
        let got = events.iter().fold(DraftAction::Run, |_, &e| state.step(e));
        assert_eq!(got, want, "row {i}");
    }
}

#[test]
fn stale_regime() {
    let mut spec = SpecLen::adaptive(7, CostModel::dflash());
    for _ in 0..4 {
        for r in 1..=8 {
            spec.observe_verify(r, 2.0 * (90.0 + 10.0 * r as f64));
        }
    }
    for _ in 0..60 {
        spec.observe_verify(8, 170.0);
    }
    let (v4, v8) = (spec.verify_ms(4), spec.verify_ms(8));
    assert!(v4 < v8, "v4={v4} v8={v8}");
}

#[test]
fn high_m_suffix_timing() {
    use crate::suffix::{SuffixCfg, SuffixState};
    use tessera_engine_comm::{Reader, Writer};

    let mut spec = SpecLen::fixed(5).with_cost(CostModel::dflash());
    for &(r, ms) in &[(6, 35.0), (32, 55.0), (128, 88.0)] {
        assert!(!spec.observe_verify(r, ms));
        assert!(spec.observe_verify(r, ms));
    }
    assert!((spec.verify_ms(128) - 88.0).abs() < 1e-6);
    assert!(spec.verify_ms(64) > 55.0 && spec.verify_ms(64) < 88.0);
    let mut w = Writer::default();
    spec.encode(&mut w);
    let dec = SpecLen::decode(&mut Reader(&w.0)).expect("decode high-M");
    assert_eq!(dec.verify_ms(128), spec.verify_ms(128));
    let mut hist: Vec<u32> = (10..260).collect();
    let cfg = SuffixCfg {
        min_len: 4,
        max_k: 128,
        bypass_min: 6,
    };
    let mut st = SuffixState::new(cfg, &hist);
    hist.extend_from_slice(&[10, 11, 12, 13, 14, 15, 16, 17]);
    let mut last_k = 0usize;
    for _ in 0..8 {
        let Some(byp) = st.peek_bypass(&hist, &[], &dec, 128) else {
            break;
        };
        last_k = byp.len();
        st.set_direct(last_k);
        assert_eq!(st.observe(last_k, last_k), (0, 0));
        hist.extend_from_slice(&byp);
    }
    assert!(last_k >= 120, "calibrated high-M suffix k={last_k}");
}
