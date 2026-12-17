use super::{context_bucket, row_bucket};

#[test]
fn buckets_round_up() {
    assert_eq!(context_bucket(1, 2048), 2048);
    assert_eq!(context_bucket(256, 2048), 2048);
    assert_eq!(context_bucket(2048, 2048), 2048);
    assert_eq!(context_bucket(1, 1024), 256);
    assert_eq!(context_bucket(300, 1024), 512);
    for n in 1..=9 {
        assert_eq!(row_bucket(n), n);
    }
    // 32 slots of MTP-2 verify plan 96 rows, not 128.
    let rows = [
        0, 10, 12, 13, 64, 65, 96, 97, 250, 257, 2049, 3073, 5391, 6145,
    ];
    let want = [
        1, 12, 12, 16, 64, 96, 96, 128, 256, 512, 3072, 4096, 6144, 8192,
    ];
    for (n, want) in rows.into_iter().zip(want) {
        assert_eq!(row_bucket(n), want, "{n}");
    }
}
