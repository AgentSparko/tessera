use crate::read_pool::{ReadPool, ReadTask, drain_spans};
use crate::uring_pool::SpanIo as MultiSpan;
use std::fs::File;
use std::io;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Barrier, OnceLock};
use std::time::Duration;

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
#[expect(clippy::disallowed_methods, reason = "scratch file in OS temp dir")]
fn ple_pool_partial_startup() {
    let path = std::env::temp_dir().join(format!("tessera-rp-partial-{}", std::process::id()));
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
    let _ = std::fs::remove_file(&path);
}

#[test]
#[expect(clippy::disallowed_methods, reason = "scratch file in OS temp dir")]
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

    let path = std::env::temp_dir().join(format!("tessera-rp-unwind-{}", std::process::id()));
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
    let _ = std::fs::remove_file(&path);
}
