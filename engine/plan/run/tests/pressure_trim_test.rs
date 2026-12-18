//! Rank-synced pressure trim, error agreement, and SharedSum lifecycle tests.

use std::cell::Cell;
use std::ops::Range;
use std::rc::Rc;
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};
use std::sync::{
    Arc,
    mpsc::{self, Receiver, Sender},
};
use tessera_engine_comm::{Error as CommError, Transport};
use tessera_gpukit::Platform;
use tessera_lower::Plan;
use tessera_mem::DType;
use tessera_run::{Base, Error as RunError, Rank, RankRun, Run, SharedSum, Sum};

const PRESSURED: u8 = 1;
const FAIL_TRIM: u8 = 2;
const FAIL_FINISH: u8 = 4;
const DROPPED: u8 = 8;

type Link = (Sender<Vec<u8>>, Receiver<Vec<u8>>, Arc<AtomicUsize>);

struct Peer(u32, Option<Link>);

impl Transport for Peer {
    fn rank(&self) -> u32 {
        self.0
    }
    fn ranks(&self) -> u32 {
        if self.1.is_some() { 2 } else { 1 }
    }
    fn exchange(&mut self, mine: &[u8]) -> Result<Vec<Vec<u8>>, CommError> {
        let Some((tx, rx, calls)) = &self.1 else {
            return Ok(vec![mine.to_vec()]);
        };
        calls.fetch_add(1, Ordering::SeqCst);
        tx.send(mine.to_vec()).unwrap();
        let mut out = vec![Vec::new(); 2];
        out[self.0 as usize] = mine.to_vec();
        out[(1 - self.0) as usize] = rx.recv().unwrap();
        Ok(out)
    }
}

fn chan_pair() -> (Peer, Peer, Arc<AtomicUsize>) {
    let ((tx0, rx1), (tx1, rx0)) = (mpsc::channel(), mpsc::channel());
    let c = Arc::new(AtomicUsize::new(0));
    (
        Peer(0, Some((tx0, rx0, c.clone()))),
        Peer(1, Some((tx1, rx1, c.clone()))),
        c,
    )
}

struct MockDev {
    base: Base,
    platform: Platform,
    flags: Arc<AtomicU8>,
    trims: Arc<AtomicUsize>,
    excess: Option<u64>,
    applied: Arc<AtomicUsize>,
}

impl Drop for MockDev {
    fn drop(&mut self) {
        self.flags.fetch_or(DROPPED, Ordering::SeqCst);
    }
}

impl Run for MockDev {
    fn base(&self) -> &Base {
        &self.base
    }
    fn base_mut(&mut self) -> &mut Base {
        &mut self.base
    }
    fn replan(&mut self, _: &Plan) -> Result<(), RunError> {
        Ok(())
    }
    fn submit(&mut self, _: Range<usize>) -> Result<(), RunError> {
        Ok(())
    }
    fn repeat(&mut self, _: usize, _: usize) -> Result<f64, RunError> {
        Ok(0.0)
    }
    fn device(&self) -> String {
        "test".into()
    }
    fn platform(&self) -> Platform {
        self.platform.clone()
    }
    fn precision(&self) -> tessera_codegen::Precision {
        tessera_codegen::Precision::EXACT
    }
}

impl RankRun for MockDev {
    fn can_graph(&self, _: Range<usize>) -> bool {
        false
    }
    fn refresh_with(&mut self, _: Option<&mut (dyn Sum + 'static)>) -> Result<(), RunError> {
        Ok(())
    }
    fn replan_with(
        &mut self,
        _: &Plan,
        _: Option<&mut (dyn Sum + 'static)>,
    ) -> Result<(), RunError> {
        Ok(())
    }
    fn run_with(
        &mut self,
        _: Range<usize>,
        _: bool,
        _: bool,
        _: &mut (dyn Sum + 'static),
    ) -> Result<Option<usize>, RunError> {
        Ok(None)
    }
    fn finish_device(&self) -> Result<(), RunError> {
        if self.flags.load(Ordering::SeqCst) & FAIL_FINISH != 0 {
            Err(RunError::InputCount)
        } else {
            Ok(())
        }
    }
    fn has_cache_pressure(&self, has_plans: bool) -> bool {
        self.platform.integrated
            && has_plans
            && (self.flags.load(Ordering::SeqCst) & PRESSURED != 0)
    }
    fn trim_caches_with(&mut self, _: Option<&mut (dyn Sum + 'static)>) -> Result<(), RunError> {
        self.trims.fetch_add(1, Ordering::SeqCst);
        if self.flags.load(Ordering::SeqCst) & FAIL_TRIM != 0 {
            Err(RunError::InputCount)
        } else {
            Ok(())
        }
    }
    fn retain(&mut self) {}
    fn unified_excess(&self) -> Option<u64> {
        self.platform.integrated.then_some(self.excess).flatten()
    }
    fn apply_unified_excess(&mut self, excess: u64) -> Option<usize> {
        if !self.platform.integrated {
            return None;
        }
        self.applied.store(excess as usize, Ordering::SeqCst);
        Some(excess as usize)
    }
}

fn mk_rank(
    platform: Platform,
    flags: Arc<AtomicU8>,
    peer: Peer,
    excess: Option<u64>,
) -> (Rank<Peer>, Arc<AtomicUsize>) {
    let trims = Arc::new(AtomicUsize::new(0));
    let mut base = Base::new(Default::default(), &platform);
    base.plan = Arc::new(Plan {
        rank: peer.0,
        ranks: peer.ranks(),
        ..Plan::default()
    });
    let dev = Box::new(MockDev {
        base,
        platform,
        flags,
        trims: trims.clone(),
        excess,
        applied: Arc::new(AtomicUsize::new(0)),
    });
    (Rank::with_runner(dev, peer).unwrap(), trims)
}

#[test]
fn mixed_rank_pressure_sync() {
    let gb10 = Platform::preset("cuda", "sm_121").unwrap();
    let disc = Platform::preset("cuda", "sm_80").unwrap();
    assert!(gb10.integrated && !disc.integrated);
    let f = |v| Arc::new(AtomicU8::new(v));

    // Mixed integrated and discrete ranks stay in lockstep.
    let (t0, t1, calls) = chan_pair();
    let (f0, d1) = (f(0), disc.clone());
    let (mut r0, c0) = mk_rank(gb10.clone(), f0.clone(), t0, None);
    let h = std::thread::spawn(move || {
        let (mut r1, c1) = mk_rank(d1, f(0), t1, None);
        assert!(!r1.check_memory_pressure(true).unwrap());
        assert!(r1.check_memory_pressure(false).unwrap());
        c1.load(Ordering::SeqCst)
    });
    assert!(!r0.check_memory_pressure(true).unwrap());
    f0.store(PRESSURED, Ordering::SeqCst);
    assert!(r0.check_memory_pressure(true).unwrap());
    assert_eq!((c0.load(Ordering::SeqCst), h.join().unwrap()), (1, 1));
    assert_eq!(calls.load(Ordering::SeqCst), 6);

    // All-discrete cluster short-circuits after the initial vote.
    let (t0, t1, d_calls) = chan_pair();
    let (mut r0, _) = mk_rank(disc.clone(), f(PRESSURED), t0, None);
    let d2 = disc.clone();
    let h = std::thread::spawn(move || {
        let (mut r1, _) = mk_rank(d2, f(PRESSURED), t1, None);
        assert!(!r1.check_memory_pressure(true).unwrap());
        assert!(!r1.check_memory_pressure(true).unwrap());
    });
    assert!(!r0.check_memory_pressure(true).unwrap());
    assert!(!r0.check_memory_pressure(true).unwrap());
    h.join().unwrap();
    assert_eq!(d_calls.load(Ordering::SeqCst), 2);

    // One rank failing trim causes peers to error before continuing.
    let (t0, t1, _) = chan_pair();
    let (mut r0, _) = mk_rank(gb10, f(PRESSURED | FAIL_TRIM), t0, None);
    let h =
        std::thread::spawn(move || mk_rank(disc, f(0), t1, None).0.check_memory_pressure(false));
    assert!(matches!(
        r0.check_memory_pressure(true),
        Err(RunError::InputCount)
    ));
    assert!(matches!(h.join().unwrap(), Err(RunError::RankOrder)));
}

#[test]
fn rank_drop_shared_reclaim() {
    struct TrackSum(Rc<Cell<usize>>);
    impl Sum for TrackSum {
        fn sum(&mut self, _: u64, _: u64, _: usize, _: DType) -> Result<(), RunError> {
            Ok(())
        }
        fn rs_scratch(&self, _: usize) -> Option<u64> {
            Some(0x1000)
        }
        fn reclaim_scratch(&mut self) -> Result<(), RunError> {
            self.0.set(self.0.get() + 1);
            Ok(())
        }
    }

    let gb10 = Platform::preset("cuda", "sm_121").unwrap();
    let reclaims = Rc::new(Cell::new(0));
    // Reclaim waits for all dirty shares, including >64 shares.
    let mut many = SharedSum::share::<65>(Box::new(TrackSum(reclaims.clone())));
    assert_eq!(many[0].rs_scratch(64), Some(0x1000));
    assert_eq!(many[64].rs_scratch(64), Some(0x1000));
    many[0].reclaim_scratch().unwrap();
    assert_eq!(reclaims.get(), 0);
    many[64].reclaim_scratch().unwrap();
    assert_eq!(reclaims.get(), 1);

    // Rank drop releases SharedSum only when finish_device quiesces.
    for (fail, expect) in [(0, 2), (FAIL_FINISH, 2)] {
        let [a, mut b] = SharedSum::share::<2>(Box::new(TrackSum(reclaims.clone())));
        assert_eq!(
            (a.rs_scratch(64), b.rs_scratch(64)),
            (Some(0x1000), Some(0x1000))
        );
        let flags = Arc::new(AtomicU8::new(fail));
        let (r, _) = mk_rank(gb10.clone(), flags.clone(), Peer(0, None), None);
        drop(r.with_grid(Some(a)).unwrap());
        assert!(flags.load(Ordering::SeqCst) & DROPPED != 0);
        b.reclaim_scratch().unwrap();
        assert_eq!(reclaims.get(), expect);
    }
}

#[test]
fn sync_cache_budget_min() {
    let gb10 = Platform::preset("cuda", "sm_121").unwrap();
    let disc = Platform::preset("cuda", "sm_80").unwrap();
    let f = || Arc::new(AtomicU8::new(0));
    let cases = [
        (gb10.clone(), 900, Some(300), Some(300), Some(300)),
        (disc, 500, None, Some(500), None),
    ];
    for (other, own, peer, want0, want1) in cases {
        let (t0, t1, _) = chan_pair();
        let (mut r0, _) = mk_rank(gb10.clone(), f(), t0, Some(own));
        let h = std::thread::spawn(move || {
            let budget = mk_rank(other, f(), t1, peer).0.sync_cache_budget();
            budget.unwrap()
        });
        assert_eq!(r0.sync_cache_budget().unwrap(), want0);
        assert_eq!(h.join().unwrap(), want1);
    }
}

#[test]
fn unified_budget_full() {
    use tessera_engine_settings::Memory::{Bytes, Device, Off};
    let mem = 16u64 << 30;
    let mut p = Platform {
        memory: mem,
        ..Default::default()
    };
    let b = |m, p: &_| Base::new(m, p).budget;
    assert_eq!(b(Device, &p), Some(mem - mem / 10));
    p.integrated = true;
    assert_eq!(
        (b(Device, &p), b(Off, &p), b(Bytes(1), &p)),
        (Some(mem), None, Some(1))
    );
}
