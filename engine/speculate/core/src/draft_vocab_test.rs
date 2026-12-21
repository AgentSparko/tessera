use crate::draft_vocab::*;

#[test]
fn vocab_buckets_widen() {
    let full = 248_320;
    assert_eq!(draft_vocab_bucket(0, full), 65_536);
    assert_eq!(draft_vocab_bucket(65_536, full), 81_920);
    assert_eq!(draft_vocab_bucket(248_000, full), full);
    let mut en: Vec<u32> = (0..38).map(|i| 100 + i * 1_500).collect();
    en.extend([75_000, 82_000, 140_000]);
    assert_eq!(initial_draft_vocab(&en, full), 65_536);
    let mut st = DraftVocabState::new(&en, Some(full));
    assert_eq!(
        (st.limit(), st.rank_limit(0, 4)),
        (Some(65_536), Some(16_384))
    );
    st.observe(&[120_000, 100, 200, 300, 400, 500]);
    assert_eq!(st.limit(), Some(65_536));
    st.observe(&[125_000, 130_000, 135_000]);
    assert_eq!(
        (st.limit(), st.rank_limit(3, 4)),
        (Some(147_456), Some(36_864))
    );
    let small = DraftVocabState::new(&[1, 2], Some(32_768));
    assert_eq!(small.limit(), Some(32_768));
    // Block-cyclic mod-4 bijection on 157_184 vocab.
    let (v, s) = (157_184, CYCLIC_STRIPE);
    let c: Vec<usize> = (0..4).map(|r| cyclic_rank_rows(v, r, 4, s)).collect();
    assert_eq!(c.iter().sum::<usize>(), v);
    assert!(c.iter().max().unwrap() - c.iter().min().unwrap() <= s);
    for g in [0, 1, 255, 256, 511, 1023, 1024, 65_535, 157_183] {
        let (r, l) = cyclic_owner(g, 4, s).unwrap();
        assert_eq!(cyclic_global(r, l, 4, s), Some(g));
    }
    let d2t: Vec<u32> = (0..2500u32).map(|i| i * 3 + 7).collect();
    for r in 0..4 {
        let sh = cyclic_d2t_shard(&d2t, r, 4, s);
        assert_eq!(sh.len(), cyclic_rank_rows(d2t.len(), r, 4, s));
        assert!(
            sh.iter()
                .enumerate()
                .all(|(l, &t)| t == d2t[cyclic_global(r, l, 4, s).unwrap()])
        );
    }
    assert!(cyclic_d2t_shard(&[0; 2048], 4, 4, s).is_empty() && st.rank_limit(4, 4).is_none());
    assert!(cyclic_owner(0, 0, s).is_none() && cyclic_global(0, 0, 4, 0).is_none());
    assert_eq!(cyclic_rank_rows(1024, 0, usize::MAX, 2), 0);
}
