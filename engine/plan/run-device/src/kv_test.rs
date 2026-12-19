#[test]
#[should_panic(expected = "dev snap past snap")]
fn snap_at_overflow_panics() {
    crate::kv::snap_at(u64::MAX - 8, 8, 16);
}

#[test]
#[should_panic(expected = "kv upload past allocation")]
fn kv_upload_overflow_panics() {
    // Wrapping `off + len` passes a plain check in release.
    crate::paged::bound("kv upload", usize::MAX, 1, usize::MAX);
}
