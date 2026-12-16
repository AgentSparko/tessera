//! Process glibc heap tuning and trimming on Linux.

/// glibc `mallopt` parameter ids.
#[cfg_attr(not(all(target_os = "linux", target_env = "gnu")), allow(dead_code))]
pub(crate) const M_TRIM_THRESHOLD: i32 = -1;
#[cfg_attr(not(all(target_os = "linux", target_env = "gnu")), allow(dead_code))]
pub(crate) const M_MMAP_THRESHOLD: i32 = -3;
#[cfg_attr(not(all(target_os = "linux", target_env = "gnu")), allow(dead_code))]
pub(crate) const M_ARENA_MAX: i32 = -8;

/// Default glibc arena cap and mmap/trim thresholds.
#[cfg_attr(not(all(target_os = "linux", target_env = "gnu")), allow(dead_code))]
pub(crate) const HEAP_ARENAS: i32 = 4;
#[cfg_attr(not(all(target_os = "linux", target_env = "gnu")), allow(dead_code))]
pub(crate) const HEAP_MMAP_BYTES: i32 = 1 << 20;
#[cfg_attr(not(all(target_os = "linux", target_env = "gnu")), allow(dead_code))]
pub(crate) const HEAP_TRIM_BYTES: i32 = 128 << 10;

/// Parses a glibc `_dl_strtoul` `size_t` value.
#[cfg_attr(not(all(target_os = "linux", target_env = "gnu")), allow(dead_code))]
fn parse_size(raw: &str) -> Option<u64> {
    let raw = raw.trim_start_matches([' ', '\t']);
    let (neg, rest) = match raw.strip_prefix('-') {
        Some(tail) => (true, tail),
        None => (false, raw.strip_prefix('+').unwrap_or(raw)),
    };
    if rest.is_empty() {
        return Some(0);
    }
    if !rest.as_bytes()[0].is_ascii_digit() {
        return None;
    }
    let (base, digits) =
        if let Some(hex) = rest.strip_prefix("0x").or_else(|| rest.strip_prefix("0X")) {
            (16u64, hex)
        } else if rest.starts_with('0') {
            (8u64, rest)
        } else {
            (10u64, rest)
        };
    let mut result = 0u64;
    for b in digits.bytes() {
        let digit = match b {
            b'0'..=b'9' if u64::from(b - b'0') < base => u64::from(b - b'0'),
            b'a'..=b'f' if base == 16 => u64::from(b - b'a' + 10),
            b'A'..=b'F' if base == 16 => u64::from(b - b'A' + 10),
            _ => return None,
        };
        result = result.checked_mul(base)?.checked_add(digit)?;
    }
    Some(if neg { result.wrapping_neg() } else { result })
}

/// Whether `GLIBC_TUNABLES` sets `name` to a value at least `min`.
#[cfg_attr(not(all(target_os = "linux", target_env = "gnu")), allow(dead_code))]
fn tunable_set(tunables: Option<&str>, name: &str, min: u64) -> bool {
    let Some(raw) = tunables else {
        return false;
    };
    if raw.is_empty() {
        return false;
    }
    let bytes = raw.as_bytes();
    let mut i = 0;
    let mut found = false;
    loop {
        let name_start = i;
        while i < bytes.len() && bytes[i] != b'=' && bytes[i] != b':' {
            i += 1;
        }
        if i == bytes.len() {
            return false;
        }
        if bytes[i] == b':' {
            i += 1;
            continue;
        }
        let key = &raw[name_start..i];
        i += 1;
        let val_start = i;
        while i < bytes.len() && bytes[i] != b'=' && bytes[i] != b':' {
            i += 1;
        }
        if i < bytes.len() && bytes[i] == b'=' {
            return false;
        }
        let val = &raw[val_start..i];
        if key == name && parse_size(val).is_some_and(|n| n >= min) {
            found = true;
        }
        if i == bytes.len() {
            break;
        }
    }
    found
}

/// Returns glibc `mallopt` pairs not overridden by environment variables.
#[cfg_attr(not(all(target_os = "linux", target_env = "gnu")), allow(dead_code))]
pub(crate) fn heap_opts(env: impl Fn(&str) -> Option<String>) -> Vec<(i32, i32)> {
    let tunables = env("GLIBC_TUNABLES");
    let has = |var, tunable, min| {
        env(var).is_some_and(|v| parse_size(&v).is_some_and(|n| n >= min))
            || tunable_set(tunables.as_deref(), tunable, min)
    };
    let mut opts = Vec::with_capacity(3);
    if !has("MALLOC_ARENA_MAX", "glibc.malloc.arena_max", 1) {
        opts.push((M_ARENA_MAX, HEAP_ARENAS));
    }
    if !has("MALLOC_MMAP_THRESHOLD_", "glibc.malloc.mmap_threshold", 0) {
        opts.push((M_MMAP_THRESHOLD, HEAP_MMAP_BYTES));
    }
    if !has("MALLOC_TRIM_THRESHOLD_", "glibc.malloc.trim_threshold", 0) {
        opts.push((M_TRIM_THRESHOLD, HEAP_TRIM_BYTES));
    }
    opts
}

/// Configures glibc heap.
/// # Safety
/// Call single-threaded at startup.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
#[allow(
    clippy::disallowed_methods,
    reason = "startup reads glibc allocator env overrides before settings init"
)]
pub unsafe fn configure_heap() {
    use std::sync::Once;
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        unsafe extern "C" {
            fn mallopt(param: std::ffi::c_int, value: std::ffi::c_int) -> std::ffi::c_int;
        }
        for (param, value) in heap_opts(|k| std::env::var(k).ok()) {
            // SAFETY: single-threaded startup with valid glibc `mallopt` pair.
            unsafe {
                let _ = mallopt(param, value);
            }
        }
    });
}

/// Non-glibc targets have no `mallopt`.
/// # Safety
/// Call single-threaded at startup.
#[cfg(not(all(target_os = "linux", target_env = "gnu")))]
pub unsafe fn configure_heap() {}

/// Releases unused glibc heap pages back to Linux.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
pub fn trim_heap() {
    unsafe extern "C" {
        fn malloc_trim(pad: usize) -> std::ffi::c_int;
    }
    // SAFETY: `malloc_trim(0)` is safe to call anytime.
    unsafe {
        let _ = malloc_trim(0);
    }
}

/// Non-glibc targets have no `malloc_trim`.
#[cfg(not(all(target_os = "linux", target_env = "gnu")))]
pub fn trim_heap() {}

/// Guard that trims the glibc heap when dropped.
pub struct TrimGuard;

impl Drop for TrimGuard {
    fn drop(&mut self) {
        trim_heap();
    }
}
