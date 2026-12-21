use crate::attic::{SLICE, SpanPlan, key_ok, lcm, plan_span, read_key};
#[cfg(target_os = "linux")]
use crate::attic::{Session, Vmm, available};
#[cfg(target_os = "linux")]
use std::cell::RefCell;
#[cfg(target_os = "linux")]
use tessera_engine_settings::{Attic, AtticKey, AtticLender, Settings};

#[cfg(target_os = "linux")]
#[derive(Default)]
struct MockVmm {
    gran: Option<usize>,
    fail_import: bool,
    fail_whole_access: bool,
    next_va: RefCell<u64>,
    next_h: RefCell<u64>,
    mapped: RefCell<Vec<(u64, usize)>>,
    unmapped: RefCell<Vec<(u64, usize)>>,
    freed_va: RefCell<Vec<(u64, usize)>>,
    syncs: RefCell<usize>,
}

#[cfg(target_os = "linux")]
impl MockVmm {
    fn new(gran: usize) -> Self {
        Self {
            gran: Some(gran),
            next_va: RefCell::new(0x1_0000_0000),
            next_h: RefCell::new(1),
            ..Self::default()
        }
    }
}

#[cfg(target_os = "linux")]
impl Vmm for MockVmm {
    fn granularity(&self) -> Option<usize> {
        self.gran
    }

    fn import_fd(&self, fd: i32) -> Result<u64, String> {
        if self.fail_import || fd < 0 {
            return Err("mock import failed".into());
        }
        let mut h = self.next_h.borrow_mut();
        *h += 1;
        Ok(*h)
    }

    fn create(&self, _size: usize) -> Result<u64, String> {
        let mut h = self.next_h.borrow_mut();
        *h += 1;
        Ok(*h)
    }

    fn release(&self, _handle: u64) {}

    fn reserve(&self, size: usize, _align: usize) -> Result<u64, String> {
        let mut va = self.next_va.borrow_mut();
        let out = *va;
        *va += size as u64 + SLICE as u64;
        Ok(out)
    }

    fn free_va(&self, va: u64, size: usize) {
        self.freed_va.borrow_mut().push((va, size));
    }

    fn map(&self, va: u64, size: usize, _handle: u64) -> Result<(), String> {
        self.mapped.borrow_mut().push((va, size));
        Ok(())
    }

    fn unmap(&self, va: u64, size: usize) {
        self.unmapped.borrow_mut().push((va, size));
    }

    fn set_access(&self, _va: u64, size: usize) -> Result<(), String> {
        if self.fail_whole_access && size > 6 * SLICE {
            return Err("cross-segment access refused".into());
        }
        Ok(())
    }

    fn sync(&self) {
        *self.syncs.borrow_mut() += 1;
    }
}

#[cfg(target_os = "linux")]
mod fake_lender {
    use std::ffi::{c_int, c_void};
    use std::os::unix::ffi::OsStrExt;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::thread::{self, JoinHandle};

    const BASE: u64 = 0x2_8020_0000;

    #[derive(Clone, Copy)]
    pub(super) enum Mode {
        Attic,
        Dispram,
    }

    pub(super) struct Server {
        pub(super) path: PathBuf,
        pub(super) free: Arc<AtomicU64>,
        pub(super) disconnects: Arc<AtomicU64>,
        stop: Arc<AtomicBool>,
        join: Option<JoinHandle<()>>,
    }

    fn send_reply(sock: i32, body: &str, fd: i32) {
        let mut iov = libc::iovec {
            iov_base: body.as_ptr() as *mut c_void,
            iov_len: body.len(),
        };
        let mut ctrl = [0u64; 8];
        let mut msg: libc::msghdr = unsafe { std::mem::zeroed() };
        msg.msg_iov = &mut iov;
        msg.msg_iovlen = 1;
        if fd >= 0 {
            msg.msg_control = ctrl.as_mut_ptr().cast();
            msg.msg_controllen = unsafe { libc::CMSG_SPACE(size_of::<c_int>() as u32) } as _;
            unsafe {
                let c = libc::CMSG_FIRSTHDR(&msg);
                (*c).cmsg_level = libc::SOL_SOCKET;
                (*c).cmsg_type = libc::SCM_RIGHTS;
                (*c).cmsg_len = libc::CMSG_LEN(size_of::<c_int>() as u32) as _;
                std::ptr::copy_nonoverlapping(
                    (&raw const fd).cast::<u8>(),
                    libc::CMSG_DATA(c),
                    size_of::<c_int>(),
                );
            }
        }
        let _ = unsafe { libc::sendmsg(sock, &msg, libc::MSG_NOSIGNAL) };
    }

    fn info_body(mode: Mode, total: u64, free: u64, largest: u64) -> String {
        match mode {
            Mode::Attic => {
                format!(r#"{{"ok":true,"size":{total},"free":{free},"largest":{largest}}}"#)
            }
            Mode::Dispram => format!(
                r#"{{"base": {BASE}, "size": {total}, "free": {free}, "largest": {largest}}}"#
            ),
        }
    }

    fn refuse_body(mode: Mode, err: &str, total: u64, free: u64, largest: u64) -> String {
        match mode {
            Mode::Attic => format!(r#"{{"ok":false,"error":"{err}"}}"#),
            Mode::Dispram => format!(
                r#"{{"ok": false, "error": "{err}", "base": {BASE}, "size": {total}, "free": {free}, "largest": {largest}}}"#
            ),
        }
    }

    fn serve_client(
        cfd: i32,
        mode: Mode,
        key: &str,
        (total, max_run): (u64, u64),
        free: &AtomicU64,
        refuse_once: &AtomicBool,
    ) {
        let mut buf = [0u8; 2048];
        let mut lent = 0u64;
        loop {
            let n = unsafe { libc::recv(cfd, buf.as_mut_ptr().cast(), buf.len(), 0) };
            if n <= 0 {
                break;
            }
            let req: serde_json::Value =
                serde_json::from_slice(&buf[..n as usize]).expect("a JSON request");
            if req["key"].as_str() != Some(key) {
                match mode {
                    Mode::Attic => {
                        send_reply(cfd, r#"{"ok":false,"error":"wrong key"}"#, -1);
                        continue;
                    }
                    Mode::Dispram => {
                        send_reply(
                            cfd,
                            r#"{"ok": false, "error": "missing or unknown key"}"#,
                            -1,
                        );
                        break;
                    }
                }
            }
            let cur = free.load(Ordering::Relaxed);
            let largest = cur.min(max_run);
            match req["op"].as_str() {
                Some("info") => send_reply(cfd, &info_body(mode, total, cur, largest), -1),
                Some("alloc") => {
                    let want = req["size"].as_u64().expect("an alloc size");
                    if refuse_once.swap(false, Ordering::Relaxed) {
                        let next = cur / 2;
                        free.store(next, Ordering::Relaxed);
                        let body = refuse_body(mode, "shrunk", total, next, next.min(max_run));
                        send_reply(cfd, &body, -1);
                        continue;
                    }
                    if want == 0 || want > largest {
                        let body =
                            refuse_body(mode, "not enough free carveout", total, cur, largest);
                        send_reply(cfd, &body, -1);
                        continue;
                    }
                    let mut pipes = [-1i32; 2];
                    assert_eq!(unsafe { libc::pipe(pipes.as_mut_ptr()) }, 0);
                    free.fetch_sub(want, Ordering::Relaxed);
                    lent += want;
                    let body = match mode {
                        Mode::Attic => format!(r#"{{"ok":true,"size":{want}}}"#),
                        Mode::Dispram => {
                            format!(r#"{{"ok": true, "base": {BASE}, "size": {want}}}"#)
                        }
                    };
                    send_reply(cfd, &body, pipes[0]);
                    unsafe {
                        libc::close(pipes[0]);
                        libc::close(pipes[1]);
                    }
                }
                _ => send_reply(cfd, r#"{"ok":false,"error":"unknown op"}"#, -1),
            }
        }
        unsafe { libc::close(cfd) };
        free.fetch_add(lent, Ordering::Relaxed);
    }

    impl Server {
        pub(super) fn start(
            path: &Path,
            mode: Mode,
            key: &str,
            total: u64,
            max_run: u64,
            refuse_once: bool,
        ) -> Self {
            let _ = std::fs::remove_file(path);
            let lfd = unsafe {
                libc::socket(libc::AF_UNIX, libc::SOCK_SEQPACKET | libc::SOCK_CLOEXEC, 0)
            };
            assert!(lfd >= 0);
            let mut addr: libc::sockaddr_un = unsafe { std::mem::zeroed() };
            addr.sun_family = libc::AF_UNIX as libc::sa_family_t;
            let raw = path.as_os_str().as_bytes();
            assert!(raw.len() < addr.sun_path.len());
            for (d, &s) in addr.sun_path.iter_mut().zip(raw.iter()) {
                *d = s as libc::c_char;
            }
            let len = size_of::<libc::sockaddr_un>() as libc::socklen_t;
            assert_eq!(unsafe { libc::bind(lfd, (&raw const addr).cast(), len) }, 0);
            assert_eq!(unsafe { libc::listen(lfd, 8) }, 0);
            let free = Arc::new(AtomicU64::new(total));
            let disconnects = Arc::new(AtomicU64::new(0));
            let stop = Arc::new(AtomicBool::new(false));
            let key = key.to_string();
            let (f, d, st) = (free.clone(), disconnects.clone(), stop.clone());
            let r1 = Arc::new(AtomicBool::new(refuse_once));
            let join = thread::spawn(move || {
                while !st.load(Ordering::Relaxed) {
                    let mut pfd = libc::pollfd {
                        fd: lfd,
                        events: libc::POLLIN,
                        revents: 0,
                    };
                    if unsafe { libc::poll(&mut pfd, 1, 20) } <= 0 {
                        continue;
                    }
                    let cfd =
                        unsafe { libc::accept(lfd, std::ptr::null_mut(), std::ptr::null_mut()) };
                    if cfd >= 0 {
                        serve_client(cfd, mode, &key, (total, max_run), &f, &r1);
                        d.fetch_add(1, Ordering::Relaxed);
                    }
                }
                unsafe { libc::close(lfd) };
            });
            Self {
                path: path.to_path_buf(),
                free,
                disconnects,
                stop,
                join: Some(join),
            }
        }

        pub(super) fn wait_free(&self, want: u64) {
            for _ in 0..50 {
                if self.free.load(Ordering::Relaxed) == want {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            assert_eq!(self.free.load(Ordering::Relaxed), want);
        }
    }

    impl Drop for Server {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::Relaxed);
            if let Some(j) = self.join.take() {
                let _ = j.join();
            }
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

#[test]
fn plans_and_keys() {
    assert_eq!(lcm(SLICE, 1 << 20), SLICE);
    assert_eq!(
        plan_span(3 * SLICE + 1, SLICE, 2 * SLICE as u64),
        SpanPlan {
            total: 4 * SLICE,
            carve: 2 * SLICE,
            tail: 2 * SLICE,
        }
    );
    assert!(key_ok("abc_123-XYZ"));
    assert!(!key_ok("") && !key_ok("bad key") && !key_ok("bad\"key") && !key_ok("bad\\key"));

    let dir = tessera_testkit::Scratch::new("attic-key");
    let key_path = dir.join("k");
    std::fs::write(&key_path, "  secret_key_1\n").unwrap();
    assert_eq!(read_key(&key_path).unwrap(), "secret_key_1");
    std::fs::write(&key_path, vec![b'a'; 4097]).unwrap();
    assert!(read_key(&key_path).is_err());
}

#[cfg(target_os = "linux")]
#[test]
fn borrow_failopen_and_release() {
    use fake_lender::{Mode, Server};
    use std::sync::atomic::Ordering;
    let dir = tessera_testkit::Scratch::new("at");
    let sock = dir.join("a.sock");
    let key_path = dir.join("key");
    std::fs::write(&key_path, "testkey_42\n").unwrap();
    let cfg = Attic::spark_attic(sock.clone(), key_path.clone());
    let cap = (4 * SLICE) as u64;
    let srv = Server::start(&sock, Mode::Attic, "testkey_42", cap, cap, false);
    let mut vmm = MockVmm::new(SLICE);
    vmm.fail_whole_access = true;
    let mut sess = Session::default();

    assert_eq!(sess.alloc(None, &vmm, 4 * SLICE), None);
    assert!(!sess.has_conn());
    assert_eq!(
        available(&Settings {
            attic: Some(cfg.clone()),
            ..Settings::default()
        }),
        cap
    );

    let va = sess.alloc(Some(&cfg), &vmm, 8 * SLICE).expect("borrowed");
    assert_eq!((sess.lender(), sess.borrowed()), ("atticd", cap));
    assert_eq!((sess.carve_of(va), sess.carve_of(0)), (cap, 0));
    assert_eq!(srv.free.load(Ordering::Relaxed), 0);
    assert_eq!(vmm.mapped.borrow().len(), 2);
    assert_eq!(sess.alloc(Some(&cfg), &vmm, SLICE), None);
    assert!(sess.free(&vmm, va));
    assert_eq!((sess.borrowed(), sess.has_conn()), (0, false));
    assert_eq!((*vmm.syncs.borrow(), vmm.unmapped.borrow().len()), (1, 2));
    srv.wait_free(cap);
    assert!(srv.disconnects.load(Ordering::Relaxed) >= 1);

    std::fs::write(&key_path, "wrong_key\n").unwrap();
    assert_eq!(Session::default().alloc(Some(&cfg), &vmm, 2 * SLICE), None);
    let missing = Attic::spark_attic(dir.join("nope.sock"), key_path.clone());
    assert_eq!(
        Session::default().alloc(Some(&missing), &vmm, 2 * SLICE),
        None
    );

    std::fs::write(&key_path, "testkey_42\n").unwrap();
    let sock2 = dir.join("b.sock");
    let srv2 = Server::start(&sock2, Mode::Attic, "testkey_42", cap, cap, true);
    let cfg2 = Attic::spark_attic(sock2, key_path);
    let mut retry = Session::default();
    let va2 = retry.alloc(Some(&cfg2), &vmm, 4 * SLICE).expect("retried");
    assert_eq!(retry.borrowed(), (2 * SLICE) as u64);
    retry.release_all(&vmm);
    srv2.wait_free(cap / 2);
    let half = SLICE / 2;
    let vd = sess.alloc(Some(&cfg), &vmm, half).expect("unaligned");
    assert_eq!(
        (sess.borrowed(), sess.carve_of(vd)),
        (SLICE as u64, half as u64)
    );
    let vt = sess.alloc(Some(&cfg), &vmm, 3 * SLICE).expect("target");
    assert!(sess.free(&vmm, vd));
    assert_eq!(
        (sess.carve_of(vd), sess.carve_of(vt)),
        (0, (3 * SLICE) as u64)
    );
    assert_eq!(sess.alloc(Some(&cfg), &vmm, half), None);
    assert!(sess.free(&vmm, vt));
    drop((va2, srv, srv2));
}

#[cfg(target_os = "linux")]
#[test]
fn dispram_and_fallback() {
    use fake_lender::{Mode, Server};
    use std::sync::atomic::Ordering;
    let dir = tessera_testkit::Scratch::new("dp");
    let dsock = dir.join("dispram.sock");
    let asock = dir.join("attic.sock");
    let key_path = dir.join("key");
    std::fs::write(&key_path, "attic_key\n").unwrap();
    let cap = (4 * SLICE) as u64;
    let dsrv = Server::start(&dsock, Mode::Dispram, Attic::DISPRAM_KEY, cap, cap, false);
    let vmm = MockVmm::new(SLICE);

    // Fallback skips missing atticd and borrows from dispramd.
    let auto = Attic {
        lenders: vec![
            AtticLender {
                socket: dir.join("missing.sock"),
                key: AtticKey::File(dir.join("missing.key")),
            },
            AtticLender {
                socket: dsock.clone(),
                key: AtticKey::Inline(Attic::DISPRAM_KEY.into()),
            },
        ],
    };
    let s_with = |a: &Attic| Settings {
        attic: Some(a.clone()),
        ..Settings::default()
    };
    assert_eq!(available(&s_with(&auto)), cap);
    let mut sess = Session::default();
    let va = sess.alloc(Some(&auto), &vmm, 8 * SLICE).expect("dispram");
    assert_eq!((sess.lender(), sess.borrowed()), ("dispramd", cap));
    assert_eq!(dsrv.free.load(Ordering::Relaxed), 0);
    assert!(sess.free(&vmm, va));
    dsrv.wait_free(cap);

    // Lender order picks dispramd first when both run.
    let end = |socket, key| AtticLender { socket, key };
    let asrv = Server::start(&asock, Mode::Attic, "attic_key", cap, cap, false);
    let a_end = end(asock, AtticKey::File(key_path));
    let d_end = end(dsock.clone(), AtticKey::Inline(Attic::DISPRAM_KEY.into()));
    let mut k_sess = Session::default();
    let k_cfg = Attic {
        lenders: vec![d_end, a_end],
    };
    assert!(k_sess.alloc(Some(&k_cfg), &vmm, 2 * SLICE).is_some());
    assert!(k_sess.lender() == "dispramd" && asrv.free.load(Ordering::Relaxed) == cap);
    k_sess.release_all(&vmm);
    dsrv.wait_free(cap);

    // Fragmented dispramd uses largest contiguous run.
    let fsock = dir.join("frag.sock");
    let two = (2 * SLICE) as u64;
    let fsrv = Server::start(&fsock, Mode::Dispram, Attic::DISPRAM_KEY, cap, two, false);
    let fcfg = Attic::dispram(fsock);
    assert_eq!(available(&s_with(&fcfg)), two);
    let mut fsess = Session::default();
    assert!(fsess.alloc(Some(&fcfg), &vmm, 4 * SLICE).is_some());
    assert_eq!(fsess.borrowed(), two);
    fsess.release_all(&vmm);
    fsrv.wait_free(cap);

    let rsock = dir.join("retry.sock");
    let rsrv = Server::start(&rsock, Mode::Dispram, Attic::DISPRAM_KEY, cap, cap, true);
    let rcfg = Attic::dispram(rsock);
    let mut rsess = Session::default();
    assert!(rsess.alloc(Some(&rcfg), &vmm, 4 * SLICE).is_some());
    assert_eq!(rsess.borrowed(), two);
    rsess.release_all(&vmm);
    rsrv.wait_free(cap / 2);

    let bad = Attic {
        lenders: vec![end(dsock, AtticKey::Inline("wrong_key".into()))],
    };
    assert_eq!(Session::default().alloc(Some(&bad), &vmm, 2 * SLICE), None);
    drop((dsrv, asrv, fsrv, rsrv));
}
