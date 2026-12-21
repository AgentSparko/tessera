use crate::sums::*;
use std::sync::{Arc, Mutex, atomic::AtomicU64, atomic::Ordering::*, mpsc, mpsc::Receiver};
use std::thread::{sleep, spawn};
use std::time::Duration;
use tessera_device::{Backend, Options, flatten, resident::Error};

/// `[0=ack,1=abort,2=done,3=fault,4=join,5=ret,6..9=lanes,9=pub,10=smp,11=rdy]`.
#[derive(Default)]
struct State([AtomicU64; 12], Mutex<Vec<u8>>);
impl State {
    fn set(&self, ids: &[usize]) {
        ids.iter().for_each(|&i| self.0[i].store(1, Release));
    }
    fn got(&self, i: usize) -> bool {
        self.0[i].load(Acquire) != 0
    }
    fn wait(&self, i: usize) -> bool {
        while !self.got(i) {
            sleep(Duration::from_millis(1));
        }
        true
    }
    fn live(&self) {
        sleep(Duration::from_millis(20));
        assert!(!self.got(5));
    }
}
impl AbortHandle for Arc<State> {
    fn trigger(&self) {
        self.set(&[1]);
    }
}
/// `(state, flags[1=fence_fail, 2=join_err], gates[0=sub,1=pre,2=smp,3=drop])`.
struct Mock(Arc<State>, u8, [Option<mpsc::Receiver<()>>; 4]);
impl Mock {
    fn new(flags: u8, init: &[usize]) -> (Self, Arc<State>) {
        let s: Arc<State> = Arc::default();
        s.set(init);
        (Self(Arc::clone(&s), flags, Default::default()), s)
    }
    fn gate(&mut self, i: usize) -> mpsc::Sender<()> {
        let (tx, rx) = mpsc::channel();
        self.2[i] = Some(rx);
        tx
    }
}
impl Drop for Mock {
    fn drop(&mut self) {
        let _ = self.2[3].take().map(|g| g.recv());
        self.0.set(&[5]);
    }
}
impl StopTarget for Mock {
    type Abort = Arc<State>;
    fn abort_handle(&self) -> Self::Abort {
        self.0.clone()
    }
    fn poll_fault(&mut self) -> Result<bool, Error> {
        Ok(!self.0.got(3))
    }
    fn submit_stop(&mut self, _: u64, _: u8, l: &[u8], _: Duration) -> SubmitOutcome {
        let _ = self.2[0].take().map(|g| g.recv());
        match self.fence_lanes(l) {
            true => SubmitOutcome::Ok,
            false => SubmitOutcome::FenceErr(Error::Plan("fence failed".into())),
        }
    }
    fn fence_lanes(&mut self, lanes: &[u8]) -> bool {
        self.0.1.lock().unwrap().extend_from_slice(lanes);
        self.1 & 1 == 0
    }
    fn streams_done(&self, t: u64, g: u64, lanes: &[u8]) -> bool {
        self.0.0[0].load(Acquire) >= t && self.grid_and_lanes_done(g, lanes)
    }
    fn grid_and_lanes_done(&self, g: u64, lanes: &[u8]) -> bool {
        self.0.0[2].load(Acquire) >= g && lanes.iter().all(|&l| self.0.got(6 + l as usize))
    }
    fn signal_abort(&self) {
        self.0.set(&[1]);
    }
    fn join(&mut self) -> Result<(), Error> {
        self.0.set(&[4]);
        if self.1 & 2 == 0 {
            Ok(())
        } else {
            Err(Error::Plan("join fault".into()))
        }
    }
    fn take_hooks(&mut self) -> StopHooks {
        let mk = |rx: Option<mpsc::Receiver<()>>, b| {
            let (s, g) = (self.0.clone(), rx?);
            Some(Box::new(move || {
                s.set(&[b]);
                let _ = g.recv();
            }) as Gate)
        };
        let s = self.0.clone();
        let a: Gate = Box::new(move || s.set(&[11]));
        (mk(self.2[1].take(), 9), Some(a), mk(self.2[2].take(), 10))
    }
}
fn go(m: Mock, fl: &[u8], sl: &[u8], lim: Duration, lag: u64) -> Receiver<(StopResult, bool)> {
    let deadline = deadline_in(lim);
    sleep(Duration::from_millis(lag));
    let cfg = StopCfg {
        target: 1,
        start_gen: 1,
        stop_lane: sl[0],
        fault_lanes: fl.to_vec(),
        stop_lanes: sl.to_vec(),
        deadline,
    };
    let (tx, rx) = mpsc::channel();
    spawn(move || {
        let (back, res) = bounded_stop(m, cfg);
        let _ = tx.send((res, back.is_some()));
    });
    rx
}

#[test]
fn sums_bf16_vs_f16() {
    let msg = reject_bf16("all-reduce").to_string();
    assert!(msg.contains("sums=grid") && msg.contains("BF16") && msg.contains("--sums arx"));
    let c = |o| check_bf16_slice(o, true).is_err() && !check_bf16_slice(o, false).unwrap();
    assert!(c("reduce-scatter") && c("gather-rows"));
    assert!(!CAPTURABLE && check_capture(true).is_err() && check_capture(false).is_ok());
    assert!(!gather_fits(ROOM as usize + 1, 1, 1) && !gather_fits(8, 4, 1));
    assert!(!gather_fits(4, ROOM as usize + 1, 1) && gather_fits(4, 8, 2));
    assert!(STOP_TIMEOUT > Duration::ZERO && STOP_TIMEOUT <= Duration::from_secs(30));
    let opt = Options::plain(Backend::Cuda);
    let t = flatten("sum.cu", KERNEL, &|_| None, &opt).unwrap().text;
    assert!(t.contains("tessera_sums_move_fwd"));
    assert!(t.contains("want_prev") && t.contains("store_release_gpu64(&j->seq, ack_val)"));
    assert!(t.contains("n == 0u && ack != nullptr") && t.contains("n > total"));
    assert!(!t.contains("load_acquire_gpu64(&j->seq) + 1") && t.contains("width_sum != cols"));
    assert!(t.contains("rem > cur.len") && t.contains("rem <= r_cnt"));
    let c = |d: u32, l: u32, t: u32, r: u32| (t - d > l).then(|| (d + l, r.min(t - d - l)));
    let (r, m, b, f, x) = (ROOM, u32::MAX, ROOM << 1, 0xfffc_0000, 0xfff8_0000);
    assert!(c(x, r, m, r) == Some((f, 0x3_ffff)) && c(f, 0x3_ffff, m, r).is_none());
    assert!(c(0xfff0_0000, b, m, b) == Some((x, 0x7_ffff)) && c(x, 0x7_ffff, m, b).is_none());
    assert!(c(0xfff4_0000, r, f, r) == Some((x, r)) && c(x, r, f, r).is_none());
}

#[test]
fn sums_stop_bounded() {
    let ms = Duration::from_millis;
    // A result while gates stay closed shows no wait.
    let run = |m, fl, sl, lim| go(m, fl, sl, lim, 0).recv().unwrap();
    let to = |r: StopResult| r.quarantined && format!("{:?}", r.result).contains("timed out");
    let wg = |a: &AtomicU64, v| {
        while a.load(Acquire) < v {
            sleep(Duration::from_millis(1));
        }
    };
    // Two lanes serialized by ack_val preserve distinct results before stop.
    let reg = Arc::new([const { AtomicU64::new(0) }; 3]);
    let rr = reg.clone();
    let res_t = spawn(move || {
        (1..=3u64)
            .filter_map(|w| {
                wg(&rr[0], w);
                let v = rr[2].load(Acquire);
                rr[1].store(w, Release);
                (v != 0).then_some(v)
            })
            .collect::<Vec<_>>()
    });
    let (mut log, mut dl) = (LaneLog::default(), LaneLog::default());
    for l in [1, 2] {
        log.record(l);
        dl.record(l);
    }
    let (stop_lane, fl, sl) = log.take_stop(0);
    assert_eq!((stop_lane, &fl[..], &sl[..]), (2, &[1, 2][..], &[1, 2][..]));
    let hs = [(1, 0xAA, 15), (2, 0xBB, 0), (3, 0, 0)].map(|(a, v, d)| {
        let r = reg.clone();
        spawn(move || {
            sleep(ms(d));
            wg(&r[1], a - 1);
            r[2].store(v, Release);
            r[0].store(a, Release);
            wg(&r[1], a);
        })
    });
    hs.into_iter().for_each(|h| h.join().unwrap());
    assert_eq!(res_t.join().unwrap(), [0xAA, 0xBB]);
    let (ok, s) = Mock::new(0, &[0, 2, 7, 8]);
    let (r, k) = run(ok, &fl, &sl, STOP_TIMEOUT);
    assert!(r.result.is_ok() && !r.quarantined && k && s.wait(5) && *s.1.lock().unwrap() == [1, 2]);
    let (two, s) = Mock::new(0, &[2, 8]);
    spawn_reap(two, 1, dl.take_fault());
    s.live();
    s.set(&[7]);
    assert!(s.wait(5) && *s.1.lock().unwrap() == [1, 2]);
    let (mut sub, s) = Mock::new(0, &[]);
    let stx = sub.gate(0);
    assert!(to(run(sub, &[1], &[1, 2], ms(40)).0) && s.got(1));
    s.live();
    let _ = stx.send(());
    s.set(&[2, 8]);
    s.live();
    s.set(&[7]);
    assert!(s.wait(5));
    let (mut pj, s) = Mock::new(0, &[0, 2, 6]);
    let ptx = pj.gate(1);
    assert!(to(run(pj, &[0], &[0], ms(40)).0) && s.got(4) && s.got(9));
    s.live();
    let _ = ptx.send(());
    assert!(s.wait(5));
    // Reject late READY published after expiry despite stale sample.
    let (mut late, s) = Mock::new(0, &[0, 2, 6]);
    let (ptx, wtx) = (late.gate(1), late.gate(2));
    let rx = go(late, &[0], &[0], ms(30), 0);
    assert!(s.wait(10) && s.wait(9));
    sleep(ms(45));
    let _ = ptx.send(());
    assert!(s.wait(11) && !s.got(5));
    let _ = wtx.send(());
    let (r, kept) = rx.recv().unwrap();
    assert!(to(r) && !kept && s.got(1) && s.wait(5));
    // Dispatch does not renew an expired entry deadline.
    let (exp, s) = Mock::new(0, &[0, 2, 6]);
    let (r, kept) = go(exp, &[0], &[0], ms(10), 20).recv().unwrap();
    assert!(to(r) && !kept && s.got(1) && s.wait(5) && *s.1.lock().unwrap() == [0]);
    let (mut cln, s) = Mock::new(2, &[0, 2, 6]);
    let dtx = cln.gate(3);
    let r = run(cln, &[0], &[0], STOP_TIMEOUT).0;
    assert!(r.result.unwrap_err().to_string().contains("join fault") && r.quarantined);
    s.live();
    let _ = dtx.send(());
    assert!(s.wait(5));
    let (unc, s) = Mock::new(1, &[2, 3]);
    let r = run(unc, &[1], &[1], ms(40)).0;
    assert!(r.result.is_err() && r.quarantined);
    s.live();
}
