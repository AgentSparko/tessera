use crate::socket_link::SocketLink;
use crate::*;
use std::{fs::*, io::Write, net::TcpStream, time::Duration};
use tessera_testkit::{TCP_TIMEOUT, tcp_pair};

#[test]
fn rank_order() {
    let parts = [[1.0f32, 2.0], [10.0, 20.0], [100.0, 200.0]];
    assert_eq!(summed(parts.iter().map(|p| &p[..]), |x| x), [111.0, 222.0]);
}

/// A sized scratch file, open for reading and writing.
fn sized(name: &str, len: usize) -> File {
    let path = tessera_testkit::scratch(&format!("{name}-{}", std::process::id()));
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(path)
        .unwrap();
    file.set_len(len as u64).unwrap();
    file
}

#[test]
fn handles_must_fit() {
    // Each rank pads 224 bytes to one 64 KiB block.
    assert_eq!(Shm::room(3, 8), 3 << 16);
    let short = sized("short", Shm::room(2, 8) - 1);
    assert!(matches!(Shm::over(0, 2, short, 8), Err(Error::Fit(_))));
    let late = sized("late", Shm::room(2, 8));
    assert!(matches!(Shm::over(2, 2, late, 8), Err(Error::Fit(_))));
    let own = Sockets::over(0, vec![None, None]);
    assert!(matches!(own, Err(Error::Fit(_))));
}

/// Three ranks on threads, each sending its rank's byte, twice.
fn rounds<T: Transport + Send>(ranks: Vec<T>) {
    let seen: Vec<_> = std::thread::scope(|s| {
        let runs: Vec<_> = ranks
            .into_iter()
            .enumerate()
            .map(|(r, mut t)| {
                s.spawn(move || {
                    assert_eq!((t.rank(), t.ranks()), (r as u32, 3));
                    let a = t.exchange(&[r as u8; 3]).unwrap();
                    let b = t.exchange(&[r as u8 + 10]).unwrap();
                    [a, b].concat()
                })
            })
            .collect();
        runs.into_iter().map(|t| t.join().unwrap()).collect()
    });
    let want: [&[u8]; 6] = [&[0; 3], &[1; 3], &[2; 3], &[10], &[11], &[12]];
    assert!(seen.iter().all(|r| *r == want));
}

/// Every pair of `n` ranks connected on loopback.
fn connected(n: usize) -> Vec<Vec<Option<TcpStream>>> {
    let mut peers: Vec<Vec<_>> = (0..n).map(|_| (0..n).map(|_| None).collect()).collect();
    for a in 0..n {
        let (h, t) = peers.split_at_mut(a + 1);
        for (o, peer) in t.iter_mut().enumerate() {
            let (c, s) = tcp_pair().unwrap();
            (h[a][a + 1 + o], peer[a]) = (Some(c), Some(s));
        }
    }
    peers
}

#[test]
fn sockets_exchange() {
    let f = |(r, p)| Sockets::over(r as u32, p).unwrap();
    rounds(connected(3).into_iter().enumerate().map(f).collect());
}

#[test]
fn memory_exchange() {
    let wait = Duration::from_secs(10);
    let regions = exchange_regions(3, 16);
    let f = |l| Blocking::new(l, 16, wait);
    for links in [Memory::ranks(3, &regions), Memory::deferred(3, &regions)] {
        rounds(links.into_iter().map(f).collect());
    }
}

#[test]
fn socket_link_exchange() {
    let regions = exchange_regions(3, 64);
    let link = |(r, peers)| SocketLink::over(r as u32, peers, &regions).unwrap();
    let links = connected(3).into_iter().enumerate().map(link);
    rounds(links.map(|l| Blocking::new(l, 64, TCP_TIMEOUT)).collect());
}

#[test]
fn socket_link_bad_frames() {
    let header = |len: u64| [0u64, 0, len].map(u64::to_le_bytes).concat();
    let cases = [
        (header(65), false),
        ([header(8), vec![1; 4]].concat(), true),
    ];
    for (bytes, close) in cases {
        let mut pair = connected(2);
        let mut raw = pair[1][0].take().unwrap();
        let mut link = SocketLink::over(0, vec![None, pair[0][1].take()], &[64]).unwrap();
        raw.write_all(&bytes).unwrap();
        if close {
            drop(raw);
        }
        let failed = (0..2_000).find_map(|_| {
            std::thread::sleep(Duration::from_millis(1));
            link.poll(&mut Vec::new()).err()
        });
        assert!(matches!(failed, Some(Error::Link(_))), "{failed:?}");
    }
}

#[test]
fn socket_link_reset_drains() {
    let mk = |(r, p)| SocketLink::over(r as u32, p, &[4096, 16]).unwrap();
    let links: Vec<_> = connected(2).into_iter().enumerate().map(mk).collect();
    let landed: Vec<Vec<u8>> = std::thread::scope(|s| {
        let runs: Vec<_> = (links.into_iter().enumerate())
            .map(|(r, mut link)| {
                s.spawn(move || {
                    let mine = Span::new(0, 0, 4096);
                    link.write(mine, &[r as u8 + 1; 4096]).unwrap();
                    let put = Put {
                        to: 1 - r as u32,
                        from: mine,
                        into: mine,
                        flag: Span::new(1, 0, 16),
                        words: [1, 1],
                        tag: 7,
                    };
                    for _ in 0..8 {
                        link.put(put).unwrap();
                    }
                    link.reset().unwrap();
                    link.read(mine).unwrap()
                })
            })
            .collect();
        runs.into_iter().map(|t| t.join().unwrap()).collect()
    });
    assert_eq!(landed, [vec![2; 4096], vec![1; 4096]]);
    let (a, b) = tcp_pair().unwrap();
    let mut lone = SocketLink::over(0, vec![None, Some(a)], &[64]).unwrap();
    drop(b);
    assert!(matches!(lone.reset(), Err(Error::Link(_))));
}

#[test]
fn shm_exchange() {
    let file = sized("shm", Shm::room(3, 16));
    let f = |r| Shm::over(r, 3, file.try_clone().unwrap(), 16).unwrap();
    rounds((0..3).map(f).collect());
}

#[test]
fn shm_overlapping_put() {
    let regions = [64, 16];
    let file = sized("shm-overlap", ShmLink::room(1, &regions));
    let mut link = ShmLink::over(0, 1, file, &regions).unwrap();
    let source = Span::new(0, 0, 32);
    let bytes: Vec<u8> = (0..32).map(|i| i as u8).collect();
    link.write(source, &bytes).unwrap();
    link.put(Put {
        to: 0,
        from: source,
        into: Span::new(0, 8, 32),
        flag: Span::new(1, 0, 16),
        words: [1, 32],
        tag: 1,
    })
    .unwrap();
    assert_eq!(link.read(Span::new(0, 8, 32)).unwrap(), bytes);
}

#[test]
fn socket_large_put() {
    let (a, b) = tcp_pair().unwrap();
    let len = 200 * 1024;
    let mut tx = SocketLink::over(0, vec![None, Some(a)], &[len, 16]).unwrap();
    let mut rx = SocketLink::over(1, vec![Some(b), None], &[len, 16]).unwrap();
    let payload: Vec<u8> = (0..len).map(|i| (i * 31 % 251) as u8).collect();
    let span = Span::new(0, 0, len);
    tx.write(span, &payload).unwrap();
    for ord in 1..=3u64 {
        let put = Put {
            to: 1,
            from: span,
            into: span,
            flag: Span::new(1, 0, 16),
            words: [ord, len as u64],
            tag: ord,
        };
        tx.put(put).unwrap();
        let mut done = Vec::new();
        while rx.load(Span::new(1, 0, 8)).unwrap() != ord {
            tx.poll(&mut done).unwrap();
            rx.poll(&mut done).unwrap();
            std::thread::yield_now();
        }
        assert_eq!(rx.load(Span::new(1, 8, 8)).unwrap(), len as u64);
        assert_eq!(rx.read(span).unwrap(), payload);
    }
}

#[test]
fn sockets_zero_threads() {
    use {crate::sockets::*, std::io::ErrorKind::*, std::io::Read, std::thread::*};
    let (ms, cap) = (Duration::from_millis, VISIT_BYTES);
    let (b0, b1) = (&std::sync::Barrier::new(4), &std::sync::Barrier::new(4));
    std::thread::scope(|sc| {
        for (r, p) in connected(4).into_iter().enumerate() {
            let mut sock = Sockets::over(r as u32, p).unwrap();
            sc.spawn(move || {
                b0.wait();
                #[cfg(target_os = "linux")]
                let snap = |p| -> std::collections::BTreeSet<_> {
                    let d = std::fs::read_dir(p).unwrap();
                    d.flatten().map(|e| e.file_name()).collect()
                };
                #[cfg(target_os = "linux")]
                let base = (r == 0).then(|| (snap("/proc/self/task"), snap("/proc/self/fd")));
                for k in 0..16u8 {
                    assert_eq!(sock.exchange(&[k.wrapping_add(r as u8)]).unwrap()[0], [k]);
                    assert!(sock.exchange(&[]).unwrap().iter().all(Vec::is_empty));
                    assert_eq!(sock.exchange(&[k ^ r as u8; 64]).unwrap()[3], [k ^ 3; 64]);
                }
                let big = 128 << 10;
                let a = vec![r as u8; if r == 0 { big } else { r - 1 }];
                let ga = sock.exchange(&a).unwrap();
                assert_eq!((ga[0].len(), ga[1].len(), &ga[2]), (big, 0, &vec![2]));
                let gs = sock.exchange(&vec![r as u8 + 7; big]).unwrap();
                assert_eq!((gs[0].len(), gs[3][999]), (big, 10));
                b1.wait();
                #[cfg(target_os = "linux")]
                if let Some((t, f)) = &base {
                    assert!(snap("/proc/self/task").is_subset(t));
                    assert!(snap("/proc/self/fd").is_subset(f));
                }
            });
        }
    });
    let one = |a| Sockets::over(0, vec![None, Some(a)]).unwrap();
    let (a, mut b) = tcp_pair().unwrap();
    a.set_read_timeout(Some(ms(250))).unwrap();
    let t = spawn(move || {
        b.read_exact(&mut [0u8; 10]).unwrap();
        for x in [20u64.to_le_bytes().as_slice(), &[0x5A; 20]].concat() {
            b.write_all(&[x]).unwrap();
            sleep(ms(15));
        }
    });
    assert_eq!(one(a).exchange(&[1, 2]).unwrap()[1], [0x5A; 20]);
    t.join().unwrap();
    let ((a1, mut b1), (a2, _hold)) = (tcp_pair().unwrap(), tcp_pair().unwrap());
    a2.set_read_timeout(Some(ms(40))).unwrap();
    let mut sock = Sockets::over(0, vec![None, Some(a1), Some(a2)]).unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    spawn(move || {
        let _ = b1.write_all(&(1u64 << 30).to_le_bytes());
        while b1.write_all(&[7u8; 32 << 10]).is_ok() {}
    });
    spawn(move || drop(tx.send(sock.exchange(&[1]))));
    assert!(matches!(rx.recv_timeout(ms(300)).unwrap(), Err(Error::Io(e)) if e.kind() == TimedOut));
    // Single receive visit bounds allocation on a 1 GiB frame.
    let (mut va, mut vb) = tcp_pair().unwrap();
    va.set_nonblocking(true).unwrap();
    let w = spawn(move || {
        vb.write_all(&(1u64 << 30).to_le_bytes()).unwrap();
        vb.write_all(&vec![3u8; 128 << 10]).unwrap();
        vb
    });
    let (mut st, mut b) = (PeerState::for_test(1), [0u8; 64]);
    let mut step = |s: &mut PeerState, n| {
        for _ in 0..500 {
            match va.peek(&mut b[..n]) {
                Ok(k) if k >= n => return assert!(step_rx(&mut va, s).unwrap()),
                Ok(0) => panic!("unexpected eof before {n} bytes"),
                Err(e) if !matches!(e.kind(), WouldBlock | Interrupted) => panic!("peek: {e}"),
                _ => sleep(ms(1)),
            }
        }
        panic!("timed out waiting for {n} bytes");
    };
    step(&mut st, 64);
    let sum = |s: &PeerState| s.rx_chunks.iter().map(Vec::capacity).sum::<usize>();
    let g1 = st.rx_got;
    assert!(st.rx_expected == (1 << 30) && !st.rx_done && g1 > 0 && g1 <= cap);
    assert!(sum(&st) > 0 && sum(&st) <= cap);
    step(&mut st, 1);
    assert!(!st.rx_done && st.rx_got > g1 && st.rx_got - g1 <= cap && sum(&st) <= 2 * cap);
    drop(w.join().unwrap());
    let max = u64::MAX.to_le_bytes();
    for (w, k) in [(&[1, 2, 3, 4][..], UnexpectedEof), (&max, InvalidData)] {
        let (a, mut b) = tcp_pair().unwrap();
        b.write_all(w).unwrap();
        b.shutdown(std::net::Shutdown::Write).unwrap();
        assert!(matches!(one(a).exchange(&[]), Err(Error::Io(e)) if e.kind() == k));
    }
}

#[test]
fn control_inline_spill() {
    use {crate::ControlTransport, std::cell::Cell, std::rc::Rc};
    struct Counted<T>(T, Rc<Cell<usize>>);
    impl<T: Transport> Transport for Counted<T> {
        fn rank(&self) -> u32 {
            self.0.rank()
        }
        fn ranks(&self) -> u32 {
            self.0.ranks()
        }
        fn max_exchange(&self) -> Option<usize> {
            self.0.max_exchange()
        }
        fn exchange(&mut self, m: &[u8]) -> Result<Vec<Vec<u8>>, Error> {
            self.1.set(self.1.get() + 1);
            self.0.exchange(m)
        }
    }
    let w = Duration::from_secs(10);
    let m = |n, c| Memory::ranks(n, &exchange_regions(n, c));
    let blk = |n| Blocking::new(m(n, 64).remove(0), 64, w);
    let fit = |a, b, c| matches!(ControlTransport::new(blk(a), blk(b), c), Err(Error::Fit(_)));
    assert!(fit(2, 3, 32) && fit(2, 2, usize::MAX) && fit(2, 2, 64));
    std::thread::scope(|sc| {
        for (r, (fl, sl)) in m(3, 128).into_iter().zip(m(3, 4096)).enumerate() {
            sc.spawn(move || {
                let (fc, slc) = (Rc::new(Cell::new(0)), Rc::new(Cell::new(0)));
                let cf = Counted(Blocking::new(fl, 128, w), fc.clone());
                let cs = Counted(Blocking::new(sl, 4096, w), slc.clone());
                let mut ctl = ControlTransport::new(cf, cs, 64).unwrap();
                assert_eq!(ctl.exchange(&[]).unwrap(), vec![Vec::<u8>::new(); 3]);
                assert_eq!(ctl.exchange(&[r as u8]).unwrap()[2], [2]);
                assert_eq!(ctl.exchange(&[r as u8 + 5; 64]).unwrap()[1], [6; 64]);
                assert_eq!((fc.get(), slc.get()), (3, 0));
                let a = vec![r as u8; if r == 0 { 1024 } else { r - 1 }];
                let g = ctl.exchange(&a).unwrap();
                assert_eq!((g[0].len(), g[1].is_empty(), &g[2]), (1024, true, &vec![2]));
                assert_eq!(ctl.exchange(&[99 + r as u8]).unwrap()[2], vec![101]);
                assert_eq!((fc.get(), slc.get()), (5, 1));
            });
        }
    });
}

#[test]
fn max_u64_exchange() {
    use crate::{
        exchange_max_u64 as ex, maxed, pack_max_key as pk, unpack_max_id as id,
        unpack_max_val as val,
    };
    assert!(pk(f32::NAN, 0) == 0 && pk(f32::NEG_INFINITY, 0) == 0 && val(0).is_none());
    for v in [-f32::MAX, -1.5, -0.0, 0.0, 1.5, f32::MAX, f32::INFINITY] {
        assert_eq!(val(pk(v, 3)), Some(if v == 0.0 { 0.0 } else { v }));
    }
    assert!(pk(-0.0, 5) > pk(0.0, 9) && pk(0.0, 5) > pk(-0.0, 9));
    assert!(pk(f32::INFINITY, 2) > pk(f32::MAX, 0) && pk(-1.0, 1) > pk(-2.0, 0));
    let keys = [
        [pk(-0.0, 100), pk(f32::NAN, 1)],
        [pk(0.0, 42), pk(-3.5, 200)],
        [pk(0.0, 77), pk(-3.5, 150)],
        [pk(-1e-6, 0), pk(f32::NEG_INFINITY, 0)],
    ];
    let want = maxed(keys.iter().map(|k| &k[..]));
    assert!((id(want[0], 9), id(want[1], 9), id(0, 77)) == (42, 150, 77));
    assert_eq!(maxed(keys.iter().rev().map(|k| &k[..])), want);
    let regs = exchange_regions(4, 32);
    std::thread::scope(|s| {
        for (r, l) in Memory::ranks(4, &regs).into_iter().enumerate() {
            let (mine, want) = (keys[r], &want);
            s.spawn(move || {
                let mut tr = Blocking::new(l, 32, Duration::from_secs(10));
                assert_eq!(&ex(&mut tr, &mine).unwrap(), want);
            });
        }
    });
    use crate::{exchange_max_u128 as ex64, pack_max_f64 as pk64, unpack_max_f64 as id64};
    let big = f64::from(1u32 << 28);
    assert!(pk64(f64::NAN, 0) == 0 && pk64(f64::NEG_INFINITY, 0) == 0);
    assert!(pk64(big + 3.570159769554866, 1) > pk64(big + 0.08482025135306255, 0));
    assert!(pk64(-0.0, 5) > pk64(0.0, 9) && pk64(-1.0, 1) > pk64(-2.0, 0));
    let k64 = [
        [pk64(big + 0.08482025135306255, 0), pk64(f64::NAN, 3)],
        [pk64(big + 3.570159769554866, 1), pk64(-0.0, 11)],
        [pk64(big + 3.570159769554866, 2), pk64(0.0, 7)],
        [pk64(f64::NEG_INFINITY, 0), pk64(-1.0, 0)],
    ];
    let want64 = maxed(k64.iter().map(|k| &k[..]));
    assert!((id64(want64[0], 9), id64(want64[1], 9), id64(0, 77)) == (1, 7, 77));
    let regs64 = exchange_regions(4, 64);
    std::thread::scope(|s| {
        for (r, l) in Memory::ranks(4, &regs64).into_iter().enumerate() {
            let (mine, want) = (k64[r], &want64);
            s.spawn(move || {
                let mut tr = Blocking::new(l, 64, Duration::from_secs(10));
                assert_eq!(&ex64(&mut tr, &mine).unwrap(), want);
            });
        }
    });
}
