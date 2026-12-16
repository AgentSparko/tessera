use super::pool::{BatchSlot, MultiSpan, ReadPool, ReadTask, drain_spans, read_multi};
use std::fs::File;
use std::io;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Barrier, OnceLock};
use std::time::Duration;
use tessera_testkit::Scratch;

fn multi_spans(file: &File, buf: &mut [u8], count: usize, width: usize) -> Vec<MultiSpan> {
    (0..count)
        .map(|i| MultiSpan {
            file,
            at: (i * width) as u64,
            bytes: width,
            // SAFETY: Each span covers a disjoint `width`-byte slice of `buf`.
            dst: unsafe { buf.as_mut_ptr().add(i * width) },
        })
        .collect()
}

#[test]
fn ple_pool_partial_startup() {
    let dir = Scratch::new("ple-partial");
    let path = dir.join("spans.bin");
    let raw: Vec<u8> = (0u8..=255).collect();
    std::fs::write(&path, &raw).unwrap();
    let file = File::open(&path).unwrap();

    for allow in [1usize, 0] {
        let mut spawned = 0usize;
        let pool = ReadPool::new_with(
            4,
            |f| {
                if spawned < allow {
                    spawned += 1;
                    std::thread::Builder::new().spawn(f)
                } else {
                    Err(io::Error::other("injected spawn failure"))
                }
            },
            drain_spans,
        );
        assert_eq!(pool.worker_count(), allow);
        let mut buf = vec![0u8; raw.len()];
        let spans = multi_spans(&file, &mut buf, 16, 16);
        pool.read_multi(&spans).unwrap();
        assert_eq!(buf, raw);
    }
}

#[test]
fn ple_pool_worker_unwind() {
    static GATE: OnceLock<Barrier> = OnceLock::new();
    static ROLE: AtomicUsize = AtomicUsize::new(0);
    static SURVIVOR_DONE: AtomicBool = AtomicBool::new(false);

    fn panicking_worker(task: ReadTask, cursor: &AtomicUsize) -> io::Result<()> {
        let role = ROLE.fetch_add(1, Ordering::Relaxed);
        GATE.get_or_init(|| Barrier::new(2)).wait();
        if role == 0 {
            let _ = cursor.fetch_add(1, Ordering::Relaxed);
            panic!("injected ple worker panic");
        }
        std::thread::sleep(Duration::from_millis(20));
        let res = drain_spans(task, cursor);
        SURVIVOR_DONE.store(true, Ordering::Release);
        res
    }

    let dir = Scratch::new("ple-unwind");
    let path = dir.join("unwind.bin");
    let raw = vec![0x5Au8; 64];
    std::fs::write(&path, &raw).unwrap();
    let file = File::open(&path).unwrap();
    let pool = ReadPool::new_with(
        2,
        |f| std::thread::Builder::new().spawn(f),
        panicking_worker,
    );
    let mut buf = vec![0u8; raw.len()];
    let spans = multi_spans(&file, &mut buf, 4, 16);
    assert!(pool.read_multi(&spans).is_err());
    assert!(SURVIVOR_DONE.load(Ordering::Acquire));
    assert!(pool.read_multi(&spans).is_err());
    drop(pool);
}

#[test]
fn warm_cache_hits() {
    let dir = Scratch::new("ple-warm");
    let (_, mut cfg) = super::ple_table_in(&dir);
    cfg.stop_at_eos = false;
    cfg.cache_rows = 256;

    // Simulate rejected drafts at pos 2, 3 left in history.
    let r = |slot, token, position| crate::Row {
        slot,
        token,
        position,
    };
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
    let mut uring = BatchSlot::new();
    let mut fallback = BatchSlot::unavailable();
    let mut pool = None;
    let mut cold = Vec::new();
    for count in [1usize, 16, 256, 257, 300] {
        let mut buf = vec![0u8; count * 16];
        let spans = multi_spans(&file, &mut buf, count, 16);
        read_multi(&mut uring, &mut pool, &spans, &mut cold).unwrap();
        assert_eq!(buf, raw[..count * 16]);
        let mut fb = vec![0u8; count * 16];
        let fb_spans = multi_spans(&file, &mut fb, count, 16);
        read_multi(&mut fallback, &mut pool, &fb_spans, &mut cold).unwrap();
        assert_eq!(fb, buf);
    }
}

#[cfg(all(
    target_os = "linux",
    target_pointer_width = "64",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[test]
#[ignore = "requires Linux io_uring support"]
fn ple_uring_required() {
    let mut uring = BatchSlot::new();
    assert!(uring.get_mut().is_some(), "Linux io_uring must initialize");
    let dir = Scratch::new("ple-uring-req");
    let path = dir.join("multi.bin");
    let raw: Vec<u8> = (0..260 * 16).map(|i| (i * 29 % 251) as u8).collect();
    std::fs::write(&path, &raw).unwrap();
    let file = File::open(&path).unwrap();
    let (mut pool, mut cold) = (None, Vec::new());
    let mut buf = vec![0u8; 257 * 16];
    let spans = multi_spans(&file, &mut buf, 257, 16);
    read_multi(&mut uring, &mut pool, &spans, &mut cold).unwrap();
    assert_eq!(buf, raw[..257 * 16]);
}

#[test]
fn warm_stream_parity() {
    let dir = Scratch::new("ple-multistream");
    let (_, mut cfg) = super::ple_table_in(&dir);
    cfg.stop_at_eos = false;
    let r = |slot, token, position| crate::Row {
        slot,
        token,
        position,
    };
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
    let raw: Vec<u8> = (0..vocab)
        .flat_map(|i| ((i + 1) as f32).to_le_bytes())
        .collect();
    std::fs::write(&path, &raw).unwrap();
    // Single 4-way set holds all rows.
    let cfg = crate::PleConfig::direct(path, 0, crate::PleRowFormat::F32, vocab as usize, 1, 4);
    let mut store = crate::PleStore::open(cfg).unwrap();
    // Warm two hot rows and set their ref bits.
    let hot = [
        crate::Row {
            slot: 0,
            token: 1,
            position: 0,
        },
        crate::Row {
            slot: 0,
            token: 2,
            position: 1,
        },
    ];
    store.fill(&hot, 2).unwrap();
    store.fill(&hot, 2).unwrap();
    assert_eq!(store.table_stats(0).1, 0);
    // Stream ten cold rows via warm_cache then fill.
    for tok in 10u32..20 {
        let cold = [crate::Row {
            slot: 0,
            token: tok,
            position: tok,
        }];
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
