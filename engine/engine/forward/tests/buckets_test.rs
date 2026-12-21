//! Row buckets and zigzag orders across ranks.

use tessera_engine_forward::probe::launch_of;
use tessera_engine_forward::variants::{
    Buckets, bucket_ranks, row_bucket_capped, row_bucket_for, zigzag_order,
};
use tessera_engine_hooks::{Row, row_bucket};
use tessera_engine_settings::FAST_MAX_ROWS;
use tessera_lower::{Device, Knobs, Settings};

#[test]
fn zigzag_balances_chunks() {
    for (filled, chunks, ranks, page) in [(4096, 2, 4, 64), (2048, 1, 4, 64), (16, 2, 2, 8)] {
        let (perm, inv) = zigzag_order(filled, chunks, ranks, page, 1).expect("order");
        assert_eq!(perm.len(), filled);
        assert_eq!(inv.len(), filled);
        for i in 0..filled {
            assert_eq!(perm[inv[i] as usize], i);
            assert_eq!(inv[perm[i]] as usize, i);
        }
        let len = filled / chunks;
        let per = len / ranks;
        for c in 0..chunks {
            let base = c * len;
            let mut sums = Vec::with_capacity(ranks);
            for r in 0..ranks {
                let slice = &perm[base + r * per..base + (r + 1) * per];
                assert!(slice.iter().all(|&i| i >= base && i < base + len));
                assert!(slice.windows(2).all(|w| w[0] < w[1]));
                sums.push(slice.iter().sum::<usize>());
            }
            assert!(sums.iter().all(|&s| s == sums[0]), "imbalanced: {sums:?}");
        }
    }
    let (p2, _) = zigzag_order(16384, 1, 4, 64, 2).expect("ratio-2 order");
    assert!(
        p2.as_chunks::<2>()
            .0
            .iter()
            .all(|c| c[0] % 2 == 0 && c[1] == c[0] + 1)
    );
    assert!(zigzag_order(4, 2, 2, 8, 1).is_none());
    assert!(zigzag_order(16, 1, 1, 8, 1).is_none());
    assert!(zigzag_order(8, 1, 4, 8, 2).is_none());
}

#[test]
fn buckets_under_double() {
    // A split second half starts with a real row.
    for ranks in 1..=24 {
        for n in 1..=4 * FAST_MAX_ROWS {
            let filled = row_bucket_for(n, ranks);
            assert!(
                n <= filled && filled < 2 * n,
                "n={n} ranks={ranks}: {filled}"
            );
        }
    }
}

#[test]
fn row_bucket_for_ranks() {
    for ranks in [0, 1, 2, 4, 8, 16, 31, 32] {
        for n in [0, 1, 9, 10, 64, 65, 256, 257, 512, 1024, 2048, 3000] {
            assert_eq!(row_bucket_for(n, ranks), row_bucket(n));
        }
    }
    let ns = [65, 192, 193, 289, 512, 768, 1024, 1536, 2048, 2305];
    let ws = [96, 192, 288, 384, 576, 768, 1152, 1536, 2304, 3072];
    for (n, want) in ns.into_iter().zip(ws) {
        assert_eq!(row_bucket_for(n, 6), want);
    }
    assert_eq!(row_bucket_capped(1920, (6, 64), 2048), 1920);
    assert_eq!(row_bucket_capped(1921, (6, 64), 2048), 2048);
    assert_eq!(row_bucket_capped(769, (6, 64), 1024), 1024);
    assert_eq!(row_bucket_capped(97, (6, 512), 2048), 128);
    let dev = Device::guess(&Settings::default()).ranked(vec![0; 3]);
    assert_eq!(bucket_ranks(&dev), (3, 64));
    assert_eq!(bucket_ranks(&dev.clone().uneven(vec![33, 32, 32])), (1, 0));
    let mut off = dev.clone();
    off.knobs = Knobs::default();
    off.knobs.parse("ranks:own_rows=0").unwrap();
    assert_eq!(bucket_ranks(&off), (1, 0));
    for ranks in [3, 5, 6, 7, 9, 10, 12, 23, 24] {
        let mut prev = 0;
        for n in 0..=4096 {
            let b = row_bucket_for(n, ranks);
            assert!(b >= n.max(1) && b >= prev && row_bucket_for(b, ranks) == b);
            assert!(n <= 64 || b.is_multiple_of(2 * ranks));
            prev = b;
        }
    }
    assert_eq!(row_bucket_for(2048, 5), 2080);
}

#[test]
fn launch_clamps_prefill_picks() {
    let rows: Vec<_> = (0..64)
        .map(|i| Row {
            slot: i / 16,
            token: 1,
            position: i % 16,
        })
        .collect();
    let ctx = Buckets::PLAIN;
    let p = |r: &[Row], n: usize, slots: usize| {
        let picks: Vec<u32> = (0..n as u32).map(|i| i * 4).collect();
        launch_of(r, &picks, slots, 2048, ctx).1[1]
    };
    assert_eq!(p(&rows, 1, 4), 1);
    assert_eq!(p(&rows, 2, 4), 4);
    assert_eq!(p(&rows, 3, 4), 4);
    assert_eq!(p(&rows, 5, 8), 8);
    for slots in [2, 3] {
        assert_eq!(p(&rows, 2, slots), slots);
    }
    for slots in 5..=7 {
        assert_eq!(p(&rows, 5, slots), slots);
    }
    assert_eq!(p(&rows, 9, 10), 10);
    assert_eq!(p(&rows[..10], 10, 10), 10);
    assert_eq!(p(&rows[..10], 10, 1), 12);
    assert_eq!(p(&rows[..2], 2, 4), 2);
}
