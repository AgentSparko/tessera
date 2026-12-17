use super::round::yoco_tail_split;

#[test]
fn yoco_split_buckets() {
    let cfg = (16384, 2413, 64);
    assert_eq!(yoco_tail_split(1420, 0, 0, cfg), 64);
    assert_eq!(yoco_tail_split(4972, 0, 0, cfg), 2924);
    assert_eq!(yoco_tail_split(4972, 0, 2048, cfg), 64);
    assert_eq!(yoco_tail_split(7997, 0, 0, cfg), 3901);
    assert_eq!(yoco_tail_split(7997, 0, 4096, cfg), 64);
    assert_eq!(yoco_tail_split(8700, 0, 0, cfg), 2556);
    assert_eq!(yoco_tail_split(8700, 0, 6144, cfg), 64);
    assert_eq!(yoco_tail_split(16384, 0, 0, cfg), 4096);
    assert_eq!(yoco_tail_split(16384, 0, 12288, cfg), 64);
    assert_eq!(yoco_tail_split(33129, 0, 16384, cfg), 2413);
    assert_eq!(yoco_tail_split(43238, 0, 32768, cfg), 2413);
    assert_eq!(yoco_tail_split(43238, 0, 40825, cfg), 64);
    assert_eq!(yoco_tail_split(48700, 0, 32768, cfg), 3644);
    assert_eq!(yoco_tail_split(48700, 0, 45056, cfg), 64);
    assert_eq!(yoco_tail_split(43238, 0, 32768, (16384, 0, 64)), 64);
}
