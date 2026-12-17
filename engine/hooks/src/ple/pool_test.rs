use super::pool::{MultiSpan, read_multi};
use crate::ple_test::row as r;
use std::fs::File;
use tessera_testkit::Scratch;

fn multi_spans(file: &File, buf: &mut [u8], count: usize, width: usize) -> Vec<MultiSpan> {
    (0..count)
        .map(|i| MultiSpan {
            file,
            direct: None,
            at: (i * width) as u64,
            bytes: width,
            // SAFETY: Each span covers a disjoint `width`-byte slice of `buf`.
            dst: unsafe { buf.as_mut_ptr().add(i * width) },
        })
        .collect()
}

#[test]
fn warm_cache_hits() {
    let dir = Scratch::new("ple-warm");
    let (_, mut cfg) = super::ple_table_in(&dir);
    cfg.stop_at_eos = false;
    cfg.cache_rows = 256;

    // Simulate rejected drafts at pos 2, 3 left in history.
    let prev = [r(0, 10, 0), r(0, 20, 1), r(0, 30, 2), r(0, 40, 3)];
    let wrong = [r(0, 99, 2), r(0, 88, 3)];
    let actual = [r(0, 55, 2), r(0, 66, 3), r(0, 77, 4)];

    let mut clean = crate::PleStore::open(cfg.clone()).unwrap();
    clean.fill(&prev, 4).unwrap();
    let want = clean.fill(&actual, 3).unwrap();

    // Warm wrong speculative rows first without polluting history.
    let mut warmed = crate::PleStore::open(cfg).unwrap();
    warmed.fill(&prev, 4).unwrap();
    warmed.warm_cache(wrong.to_vec());
    warmed.warm_cache(actual[..1].to_vec());
    warmed.warm_cache(actual[..2].to_vec());
    warmed.warm_cache(actual.to_vec());
    let got = warmed.fill(&actual, 3).unwrap();
    assert_eq!(got.floats().unwrap(), want.floats().unwrap());
    // All `actual` rows were warmed, so `fill` reads nothing.
    assert_eq!(warmed.table_stats(0).1, 0);
}

#[test]
fn ple_read_multi_threshold() {
    let dir = Scratch::new("ple-multi");
    let path = dir.join("multi.bin");
    let raw: Vec<u8> = (0..300 * 16).map(|i| (i * 37 % 251) as u8).collect();
    std::fs::write(&path, &raw).unwrap();
    let file = File::open(&path).unwrap();
    let mut pool = None;
    let mut cold = Vec::new();
    for count in [1usize, 16, 256, 300] {
        let mut buf = vec![0u8; count * 16];
        let spans = multi_spans(&file, &mut buf, count, 16);
        read_multi(&mut pool, &spans, &mut cold).unwrap();
        assert_eq!(buf, raw[..count * 16]);
    }
}

#[test]
fn warm_stream_parity() {
    let dir = Scratch::new("ple-multistream");
    let (_, mut cfg) = super::ple_table_in(&dir);
    cfg.stop_at_eos = false;
    for (cache_rows, check_hits) in [(512usize, true), (16usize, false)] {
        cfg.cache_rows = cache_rows;
        for streams in [1u32, 4, 16] {
            let mut base = crate::PleStore::open(cfg.clone()).unwrap();
            let mut opt = crate::PleStore::open(cfg.clone()).unwrap();
            for s in 0..streams {
                let p0 = vec![r(s, (s * 7 + 1) % 15, 0), r(s, (s * 7 + 2) % 15, 1)];
                let p1 = vec![r(s, (s * 7 + 3) % 15, 2), r(s, (s * 7 + 4) % 15, 3)];
                let w0 = base.fill(&p0, 2).unwrap();
                opt.set_hint(p1.clone());
                let g0 = opt.fill(&p0, 2).unwrap();
                opt.start_hint(|n| n);
                assert_eq!(g0.floats().unwrap(), w0.floats().unwrap());
                let w1 = base.fill(&p1, 2).unwrap();
                let g1 = opt.fill(&p1, 2).unwrap();
                assert_eq!(g1.floats().unwrap(), w1.floats().unwrap());
            }
            for step in 4u32..12 {
                let rows: Vec<crate::Row> = (0..streams)
                    .map(|s| r(s, (s * 5 + step * 3) % 15, step))
                    .collect();
                opt.warm_cache(rows.clone());
                let want = base.fill(&rows, streams as usize).unwrap();
                let got = opt.fill(&rows, streams as usize).unwrap();
                let wb: Vec<u32> = want.floats().unwrap().iter().map(|v| v.to_bits()).collect();
                let gb: Vec<u32> = got.floats().unwrap().iter().map(|v| v.to_bits()).collect();
                assert_eq!(gb, wb, "cache={cache_rows} streams={streams} step={step}");
                if check_hits {
                    assert_eq!(opt.table_stats(0).1, 0, "warmed rows must hit cache");
                }
            }
        }
    }
}

#[test]
fn clock_scan_resistant() {
    let dir = Scratch::new("ple-clock");
    let path = dir.join("direct.bin");
    let vocab = 128u32;
    crate::ple_test::write_f32_table(&path, vocab, 1, |i, _| (i + 1) as f32);
    // Single 4-way set holds all rows.
    let cfg = crate::PleConfig::direct(path, 0, crate::PleRowFormat::F32, vocab as usize, 1, 4);
    let mut store = crate::PleStore::open(cfg).unwrap();
    // Warm two hot rows and set their ref bits.
    let hot = [r(0, 1, 0), r(0, 2, 1)];
    store.fill(&hot, 2).unwrap();
    store.fill(&hot, 2).unwrap();
    assert_eq!(store.table_stats(0).1, 0);
    // Stream ten cold rows via warm_cache then fill.
    for tok in 10u32..20 {
        let cold = [r(0, tok, tok)];
        store.warm_cache(cold.to_vec());
        store.warm_rows(&cold);
        let out = store.fill(&cold, 1).unwrap();
        assert_eq!(out.floats().unwrap(), &[(tok + 1) as f32]);
        assert_eq!(store.table_stats(0).1, 0);
    }
    // Hot rows survive warmed cold scan without disk reads.
    let out = store.fill(&hot, 2).unwrap();
    assert_eq!(out.floats().unwrap(), &[2.0, 3.0]);
    assert_eq!(store.table_stats(0).1, 0);
}

#[test]
fn fill_owned_matches_full() {
    let dir = Scratch::new("ple-owned-slice");
    let (_, mut cfg) = super::ple_table_in(&dir);
    (cfg.stop_at_eos, cfg.cache_rows) = (false, 256);
    let r = |slot, token, position| crate::Row {
        slot,
        token,
        position,
    };
    let mut full = crate::PleStore::open(cfg.clone()).unwrap();
    let mut ranks: Vec<_> = (0..4)
        .map(|_| crate::PleStore::open(cfg.clone()).unwrap())
        .collect();
    // Covers full, straddling, pure-tail, and repeat rows.
    let launches = [
        (
            vec![
                r(0, 1, 0),
                r(0, 2, 1),
                r(0, 3, 2),
                r(0, 3, 2),
                r(0, 4, 3),
                r(1, 5, 0),
                r(1, 6, 1),
            ],
            12,
        ),
        (vec![r(0, 7, 4), r(0, 8, 5), r(1, 9, 2)], 16),
        (
            (0..8u32).map(|i| r(0, (i * 3 + 1) % 15, 6 + i)).collect(),
            8,
        ),
    ];
    for (idx, (rows, filled)) in launches.iter().enumerate() {
        let want = full.fill(rows, *filled).unwrap();
        let (w, wf, each) = (want.shape[1], want.floats().unwrap(), filled / 4);
        for (rk, store) in ranks.iter_mut().enumerate() {
            let (lo, hi) = (rk * each, (rk + 1) * each);
            if idx == 0 {
                store.warm_rows_owned(rows, Some((lo, hi)));
            }
            let got = store.fill_owned(rows, *filled, Some((lo, hi))).unwrap();
            assert_eq!(
                (got.shape.as_slice(), got.floats().unwrap()),
                (&[hi - lo, w][..], &wf[lo * w..hi * w])
            );
            if let Some((nr, nf)) = launches.get(idx + 1) {
                let ne = nf / 4;
                store.set_hint(nr.clone());
                store.start_hint_owned(|_| *nf, |_| Some((rk * ne, (rk + 1) * ne)));
            }
        }
    }
}
