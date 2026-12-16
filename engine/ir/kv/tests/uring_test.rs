use tessera_kv::uring::BatchSlot;

#[test]
fn unavailable_slot_none() {
    let mut disabled = BatchSlot::unavailable();
    assert!(disabled.get_mut().is_none());
}

#[cfg(all(
    target_os = "linux",
    target_pointer_width = "64",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod linux_uring {
    use std::fs::File;
    use std::io::{ErrorKind, Seek, SeekFrom};
    use std::path::PathBuf;
    use tessera_kv::uring::{BatchReader, ReadSpan};

    fn run_ring_suite(mut ring: BatchReader, tag: &str) {
        let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("tessera-uring-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let (p0, p1) = (dir.join("a.bin"), dir.join("b.bin"));
        let raw0: Vec<u8> = (0..260 * 16).map(|i| ((i * 31 + 7) % 251) as u8).collect();
        let raw1: Vec<u8> = (0..260 * 16).map(|i| ((i * 17 + 3) % 251) as u8).collect();
        std::fs::write(&p0, &raw0).unwrap();
        std::fs::write(&p1, &raw1).unwrap();
        let mut f0 = File::open(&p0).unwrap();
        let f1 = File::open(&p1).unwrap();

        // Exercise empty, single, ring-sized, and 257-span tail batches.
        for count in [0usize, 1, 16, 256, 257, 300] {
            let mut buf = vec![0u8; count * 16];
            let mut spans = Vec::with_capacity(count + 1);
            spans.push(ReadSpan {
                file: &f0,
                at: 0,
                bytes: 0,
                dst: buf.as_mut_ptr(),
            });
            for i in 0..count {
                let (file, row) = if i % 2 == 0 {
                    (&f0, i % 260)
                } else {
                    (&f1, (259 - (i % 260)) % 260)
                };
                spans.push(ReadSpan {
                    file,
                    at: (row * 16) as u64,
                    bytes: 16,
                    // SAFETY: Disjoint 16-byte slices in `buf`.
                    dst: unsafe { buf.as_mut_ptr().add(i * 16) },
                });
            }
            // SAFETY: Files and `buf` outlive `read_spans`.
            unsafe { ring.read_spans(&spans) }.unwrap();
            for i in 0..count {
                let (src, row) = if i % 2 == 0 {
                    (&raw0, i % 260)
                } else {
                    (&raw1, (259 - (i % 260)) % 260)
                };
                assert_eq!(&buf[i * 16..(i + 1) * 16], &src[row * 16..(row + 1) * 16]);
            }
        }

        // Reject signed-unrepresentable offsets without moving the seek cursor.
        f0.seek(SeekFrom::Start(1)).unwrap();
        for bad_off in [u64::MAX, (i64::MAX as u64) + 1] {
            let mut tmp = [0u8; 16];
            let s = [ReadSpan {
                file: &f0,
                at: bad_off,
                bytes: 16,
                dst: tmp.as_mut_ptr(),
            }];
            // SAFETY: File and `tmp` outlive `read_spans`.
            let err = unsafe { ring.read_spans(&s) }.unwrap_err();
            assert_eq!(err.kind(), ErrorKind::InvalidInput);
            assert_eq!(f0.stream_position().unwrap(), 1);
        }

        // EOF drains cleanly and keeps the ring reusable.
        let mut bad = vec![0u8; 260 * 16];
        let eof_spans: Vec<ReadSpan> = (0..260)
            .map(|i| ReadSpan {
                file: &f0,
                at: if i == 5 {
                    (raw0.len() - 4) as u64
                } else {
                    (i * 16) as u64
                },
                bytes: 16,
                // SAFETY: Disjoint 16-byte slices in `bad`.
                dst: unsafe { bad.as_mut_ptr().add(i * 16) },
            })
            .collect();
        // SAFETY: Files and `bad` outlive `read_spans`.
        let err = unsafe { ring.read_spans(&eof_spans) }.unwrap_err();
        assert_eq!(err.kind(), ErrorKind::UnexpectedEof);
        assert_eq!(&bad[5 * 16..5 * 16 + 4], &raw0[raw0.len() - 4..]);

        // Move ring across threads and reuse after EOF.
        let mut ring = std::thread::spawn(move || {
            let mut ok = vec![0u8; 32];
            let s = [
                ReadSpan {
                    file: &f0,
                    at: 16,
                    bytes: 16,
                    dst: ok.as_mut_ptr(),
                },
                ReadSpan {
                    file: &f1,
                    at: 32,
                    bytes: 16,
                    // SAFETY: Disjoint slice in `ok`.
                    dst: unsafe { ok.as_mut_ptr().add(16) },
                },
            ];
            // SAFETY: Files and `ok` outlive `read_spans`.
            unsafe { ring.read_spans(&s) }.unwrap();
            assert_eq!(&ok[..16], &raw0[16..32]);
            assert_eq!(&ok[16..], &raw1[32..48]);
            ring
        })
        .join()
        .unwrap();
        let _ = &mut ring;
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn uring_if_ready() {
        if let Some(ring) = BatchReader::open() {
            run_ring_suite(ring, "opt");
        }
    }

    #[test]
    #[ignore = "requires Linux io_uring support"]
    fn batch_uring_required() {
        let ring = BatchReader::open().expect("Linux io_uring ring must open");
        run_ring_suite(ring, "req");
    }
}
