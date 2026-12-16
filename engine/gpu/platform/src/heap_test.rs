use crate::heap::{
    HEAP_ARENAS, HEAP_MMAP_BYTES, HEAP_TRIM_BYTES, M_ARENA_MAX, M_MMAP_THRESHOLD, M_TRIM_THRESHOLD,
    heap_opts,
};

#[test]
fn heap_opts_parse() {
    assert_eq!(HEAP_MMAP_BYTES, 1 << 20);
    let all = vec![
        (M_ARENA_MAX, HEAP_ARENAS),
        (M_MMAP_THRESHOLD, HEAP_MMAP_BYTES),
        (M_TRIM_THRESHOLD, HEAP_TRIM_BYTES),
    ];
    assert_eq!(heap_opts(|_| None), all);
    assert_eq!(
        heap_opts(|k| match k {
            "MALLOC_ARENA_MAX" => Some(" 010".into()),
            "MALLOC_MMAP_THRESHOLD_" => Some("0x".into()),
            "GLIBC_TUNABLES" => Some("ignored:glibc.malloc.trim_threshold=+".into()),
            _ => None,
        }),
        Vec::new()
    );
    assert_eq!(
        heap_opts(|k| match k {
            "MALLOC_ARENA_MAX" => Some("\n8".into()),
            "GLIBC_TUNABLES" => Some("glibc.malloc.arena_max=1:".into()),
            _ => None,
        }),
        all
    );
    assert_eq!(
        heap_opts(|k| {
            (k == "GLIBC_TUNABLES")
                .then(|| "glibc.malloc.arena_max=8:glibc.malloc.arena_max=0".into())
        }),
        vec![
            (M_MMAP_THRESHOLD, HEAP_MMAP_BYTES),
            (M_TRIM_THRESHOLD, HEAP_TRIM_BYTES),
        ]
    );
}
