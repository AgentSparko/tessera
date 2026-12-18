use crate::file_at::open_direct;
use crate::read_pool::read_multi;
use crate::uring_pool::SpanIo;
use std::fs::File;
use std::sync::Arc;

const ROW_BYTES: usize = 24;
const FILE_ROWS: usize = 3072;

fn make_spans(
    file: &File,
    direct: Option<&File>,
    buf: &mut [u8],
    count: usize,
    shift: usize,
) -> Vec<SpanIo> {
    let direct_ptr = direct.map(|f| f as *const File);
    let mut out = Vec::with_capacity(count + 1);
    out.push(SpanIo {
        file,
        direct: direct_ptr,
        at: 0,
        bytes: 0,
        dst: buf.as_mut_ptr(),
    });
    for i in 0..count {
        let row = (i * 7 + shift) % FILE_ROWS;
        out.push(SpanIo {
            file,
            direct: direct_ptr,
            at: (row * ROW_BYTES) as u64,
            bytes: ROW_BYTES,
            // SAFETY: Each span writes a disjoint `ROW_BYTES` slice of `buf`.
            dst: unsafe { buf.as_mut_ptr().add(i * ROW_BYTES) },
        });
    }
    out
}

fn check_rows(raw: &[u8], buf: &[u8], count: usize, shift: usize) {
    for i in 0..count {
        let row = (i * 7 + shift) % FILE_ROWS;
        let expected = &raw[row * ROW_BYTES..(row + 1) * ROW_BYTES];
        assert_eq!(&buf[i * ROW_BYTES..(i + 1) * ROW_BYTES], expected);
    }
}

#[test]
#[expect(clippy::disallowed_methods, reason = "scratch file in OS temp dir")]
fn batch_multi_round_fidelity() {
    let path = std::env::temp_dir().join(format!("tessera-up-batch-{}", std::process::id()));
    let raw: Vec<u8> = (0..FILE_ROWS * ROW_BYTES)
        .map(|i| ((i * 29 + 11) % 251) as u8)
        .collect();
    std::fs::write(&path, &raw).unwrap();
    let file = Arc::new(File::open(&path).unwrap());
    let direct = open_direct(&path, raw.len() as u64, 0);
    let mut pool = None;
    let mut cold = Vec::new();
    for (round, count) in [(0, 4usize), (1, 600), (2, 2560), (3, 2560)] {
        let mut buf = vec![0u8; count * ROW_BYTES];
        let spans = make_spans(&file, direct.as_deref(), &mut buf, count, round * 13);
        read_multi(&mut pool, &spans, &mut cold).unwrap();
        check_rows(&raw, &buf, count, round * 13);
    }
    #[cfg(all(
        target_os = "linux",
        target_pointer_width = "64",
        any(target_arch = "aarch64", target_arch = "x86_64")
    ))]
    linux_check(&file, direct.as_deref(), &raw);
    let _ = std::fs::remove_file(&path);
}

#[cfg(all(
    target_os = "linux",
    target_pointer_width = "64",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
fn linux_check(file: &Arc<File>, direct: Option<&File>, raw: &[u8]) {
    use crate::uring_pool::linux::{DirectRing, POOL, UringPool, spawn_helper, spawn_helper_with};
    use crate::uring_pool::try_read_batch;

    let tids_now = || {
        POOL.get().map_or_else(Vec::new, |m| {
            m.lock()
                .unwrap_or_else(|e| e.into_inner())
                .helpers
                .iter()
                .map(|h| h.tid)
                .collect()
        })
    };
    let mut buf = vec![0u8; 2560 * ROW_BYTES];
    let spans = make_spans(file, direct, &mut buf, 2560, 5);
    if !try_read_batch(&spans).unwrap() {
        return;
    }
    check_rows(raw, &buf, 2560, 5);
    let tids = tids_now();
    if std::thread::available_parallelism().is_ok_and(|n| n.get() > 1) {
        assert!(!tids.is_empty());
    }
    std::thread::scope(|s| {
        for shift in [17usize, 31] {
            let f = Arc::clone(file);
            s.spawn(move || {
                let mut local = vec![0u8; 2560 * ROW_BYTES];
                let part = make_spans(&f, None, &mut local, 2560, shift);
                assert!(try_read_batch(&part).unwrap());
                check_rows(raw, &local, 2560, shift);
            });
        }
    });
    assert_eq!(tids_now(), tids);
    let Some(mut ring) = DirectRing::try_new() else {
        return;
    };
    let mut pbuf = vec![0u8; 32 * ROW_BYTES];
    let pspans = make_spans(file, None, &mut pbuf, 32, 3);
    let h0 = spawn_helper_with(|| (), |_, _| panic!("injected uring worker panic")).unwrap();
    let mut pool = UringPool {
        helpers: vec![h0, spawn_helper().unwrap()],
    };
    assert!(pool.dispatch(&mut ring, &pspans, 3).is_err());
    assert_eq!(pool.helpers.len(), 1);
    pool.dispatch(&mut ring, &pspans, 2).unwrap();
    check_rows(raw, &pbuf, 32, 3);
}
