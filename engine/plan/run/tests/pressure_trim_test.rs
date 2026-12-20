//! Rank-synced pressure trim, error agreement, and SharedSum lifecycle tests.

use std::sync::{
    Arc,
    atomic::{AtomicU8, AtomicUsize, Ordering::SeqCst},
};
use std::{cell::Cell, ops::Range, rc::Rc};
use tessera_engine_comm::Transport;
use tessera_gpukit::Platform;
use tessera_lower::Plan;
use tessera_mem::DType;
use tessera_run::testing::{Scripted, pair};
use tessera_run::{Base, CacheTrim, Error as RunError, Rank, RankRun, Run, SharedSum, Sum};

const PRESSURED: u8 = 1;
const PARTIAL: u8 = 16;
const FAIL_TRIM: u8 = 2;
const FAIL_FINISH: u8 = 4;
const DROPPED: u8 = 8;
const FAIL_OOM: u8 = 32;
const FAIL_FATAL: u8 = 64;

struct MockDev {
    base: Base,
    platform: Platform,
    flags: Arc<AtomicU8>,
    trims: Arc<AtomicUsize>,
    excess: Option<u64>,
}

impl Drop for MockDev {
    fn drop(&mut self) {
        self.flags.fetch_or(DROPPED, SeqCst);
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
    fn precision(&self) -> tessera_lower::Precision {
        tessera_lower::Precision::EXACT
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
        let f = self.flags.load(SeqCst);
        if f & FAIL_OOM != 0 {
            Err(RunError::Gpu(tessera_gpukit::Error::Gpu("out of memory")))
        } else if f & FAIL_FATAL != 0 {
            Err(RunError::Gpu(tessera_gpukit::Error::Gpu("command buffer")))
        } else {
            Ok(())
        }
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
        (self.flags.load(SeqCst) & FAIL_FINISH == 0)
            .then_some(())
            .ok_or(RunError::InputCount)
    }
    fn cache_pressure(&self, plans: usize, _steps: usize) -> CacheTrim {
        let f = self.flags.load(SeqCst);
        match (self.platform.integrated && plans > 0, f) {
            (true, f) if f & PRESSURED != 0 => CacheTrim::Full,
            (true, f) if f & PARTIAL != 0 => CacheTrim::Partial,
            _ => CacheTrim::None,
        }
    }
    fn trim_caches_with(
        &mut self,
        _: Option<&mut (dyn Sum + 'static)>,
        trim: CacheTrim,
    ) -> Result<(), RunError> {
        self.trims.fetch_add(trim as usize, SeqCst);
        (self.flags.load(SeqCst) & FAIL_TRIM == 0)
            .then_some(())
            .ok_or(RunError::InputCount)
    }
    fn retain(&mut self) {}
    fn unified_excess(&self) -> Option<u64> {
        self.platform.integrated.then_some(self.excess).flatten()
    }
    fn apply_unified_excess(&mut self, excess: u64) -> Option<usize> {
        self.platform.integrated.then_some(excess as usize)
    }
}

/// Whether `r` failed on rank disagreement.
fn disordered<T>(r: Result<T, RunError>) -> bool {
    matches!(r, Err(RunError::RankOrder))
}

fn mk_rank<T: Transport>(
    platform: Platform,
    flags: Arc<AtomicU8>,
    peer: T,
    excess: Option<u64>,
) -> (Rank<T>, Arc<AtomicUsize>) {
    let trims = Arc::new(AtomicUsize::new(0));
    let mut base = Base::new(Default::default(), &platform);
    base.plan = Arc::new(Plan {
        rank: peer.rank(),
        ranks: peer.ranks(),
        ..Plan::default()
    });
    let dev = Box::new(MockDev {
        base,
        platform,
        flags,
        trims: trims.clone(),
        excess,
    });
    (Rank::with_runner(dev, peer).unwrap(), trims)
}

#[test]
fn mixed_rank_pressure_sync() {
    let g = || Platform::preset("cuda", "sm_121").unwrap();
    let d = || Platform::preset("cuda", "sm_80").unwrap();
    assert!(g().integrated && !d().integrated);
    let f = |v| Arc::new(AtomicU8::new(v));
    let (t0, t1, calls) = pair();
    let f0 = f(0);
    let (mut r0, c0) = mk_rank(g(), f0.clone(), t0, None);
    let h = std::thread::spawn(move || {
        let (mut r1, c1) = mk_rank(d(), f(0), t1, None);
        for w in [CacheTrim::None, CacheTrim::Partial, CacheTrim::Full] {
            assert_eq!(r1.check_memory_pressure(0, 0).unwrap(), w);
        }
        c1.load(SeqCst)
    });
    for (fl, w) in [
        (0, CacheTrim::None),
        (PARTIAL, CacheTrim::Partial),
        (PRESSURED, CacheTrim::Full),
    ] {
        f0.store(fl, SeqCst);
        assert_eq!(r0.check_memory_pressure(2, 2000).unwrap(), w);
    }
    assert_eq!(
        (c0.load(SeqCst), h.join().unwrap(), calls.load(SeqCst)),
        (3, 3, 10)
    );
    let run_pair = |p0: Platform, fl0: u8, p1: Platform, fl1: u8, n: usize, w: CacheTrim| {
        let (t0, t1, c) = pair();
        let (mut r0, c0) = mk_rank(p0, f(fl0), t0, None);
        let h = std::thread::spawn(move || {
            let (mut r1, c1) = mk_rank(p1, f(fl1), t1, None);
            for _ in 0..n {
                assert_eq!(r1.check_memory_pressure(2, 2000).unwrap(), w);
            }
            c1.load(SeqCst)
        });
        for _ in 0..n {
            assert_eq!(r0.check_memory_pressure(2, 2000).unwrap(), w);
        }
        (c0.load(SeqCst), h.join().unwrap(), c.load(SeqCst))
    };
    let (c0, c1, _) = run_pair(g(), PARTIAL, g(), PRESSURED, 1, CacheTrim::Full);
    assert_eq!((c0, c1), (2, 2));
    assert_eq!(
        run_pair(d(), PRESSURED, d(), PRESSURED, 2, CacheTrim::None).2,
        2
    );
    let (t0, t1, _) = pair();
    let mut r0 = mk_rank(g(), f(PRESSURED | FAIL_TRIM), t0, None).0;
    let h = std::thread::spawn(move || mk_rank(d(), f(0), t1, None).0.check_memory_pressure(0, 0));
    assert!(matches!(
        r0.check_memory_pressure(2, 2000),
        Err(RunError::InputCount)
    ));
    assert!(disordered(h.join().unwrap()));
    for (p0, e0, p1, e1, want) in [
        (g(), Some(900), g(), Some(300), (Some(300), Some(300))),
        (g(), Some(500), d(), None, (Some(500), None)),
    ] {
        let (t0, t1, _) = pair();
        let mut r0 = mk_rank(p0, f(0), t0, e0).0;
        let h =
            std::thread::spawn(move || mk_rank(p1, f(0), t1, e1).0.sync_cache_budget().unwrap());
        assert_eq!((r0.sync_cache_budget().unwrap(), h.join().unwrap()), want);
    }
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
        fn supports_rs_add_norm(&self, rows: usize, width: usize, wire: DType) -> bool {
            rows == 16 && width == 6144 && wire == DType::Bf16
        }
        fn reclaim_scratch(&mut self) -> Result<(), RunError> {
            self.0.set(self.0.get() + 1);
            Ok(())
        }
    }
    let gb10 = Platform::preset("cuda", "sm_121").unwrap();
    let reclaims = Rc::new(Cell::new(0));
    let mut many = SharedSum::share::<65>(Box::new(TrackSum(reclaims.clone())));
    assert_eq!(
        (many[0].rs_scratch(64), many[64].rs_scratch(64)),
        (Some(0x1000), Some(0x1000))
    );
    assert!(many[0].supports_rs_add_norm(16, 6144, DType::Bf16));
    assert!(!many[0].supports_rs_add_norm(2048, 6144, DType::Bf16));
    many[0].reclaim_scratch().unwrap();
    assert_eq!(reclaims.get(), 0);
    many[64].reclaim_scratch().unwrap();
    assert_eq!(reclaims.get(), 1);
    for (fail, expect) in [(0, 2), (FAIL_FINISH, 2)] {
        let [a, mut b] = SharedSum::share::<2>(Box::new(TrackSum(reclaims.clone())));
        assert_eq!(
            (a.rs_scratch(64), b.rs_scratch(64)),
            (Some(0x1000), Some(0x1000))
        );
        let flags = Arc::new(AtomicU8::new(fail));
        let r = mk_rank(gb10.clone(), flags.clone(), Scripted::quiet(1), None).0;
        drop(r.with_grid(Some(a)).unwrap());
        assert!(flags.load(SeqCst) & DROPPED != 0);
        b.reclaim_scratch().unwrap();
        assert_eq!(reclaims.get(), expect);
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

#[test]
fn agree_replan_normalizes_oom() {
    let disc = Platform::preset("cuda", "sm_80").unwrap();
    let ((t0, t1, _), f0, d1) = (pair(), Arc::new(AtomicU8::new(FAIL_OOM)), disc.clone());
    let p2 = |rank| Plan {
        rank,
        ranks: 2,
        ..Plan::default()
    };
    let h = std::thread::spawn(move || {
        let (mut r1, _) = mk_rank(d1, Arc::new(AtomicU8::new(0)), t1, None);
        r1.require_replan_vote();
        let p = p2(1);
        [0; 5].map(|_| r1.replan(&p))
    });
    let (mut r0, _) = mk_rank(disc, f0.clone(), t0, None);
    r0.require_replan_vote();
    let p = p2(0);
    let oom0 = r0.replan(&p);
    f0.store(FAIL_FATAL, SeqCst);
    let fat0 = r0.replan(&p);
    f0.store(0, SeqCst);
    let (abr0, ok0, abr2_0) = (r0.abort_replan(), r0.replan(&p), r0.abort_replan());
    let [oom1, fat1, abr1, ok1, abr2_1] = h.join().unwrap();
    let over = |r: Result<(), RunError>| matches!(r, Err(RunError::OverBudget { .. }));
    assert!(over(oom0) && over(oom1));
    assert!(matches!(fat0, Err(RunError::Gpu(_))) && disordered(fat1));
    assert!(disordered(abr0) && disordered(abr1));
    assert!(ok0.is_ok() && ok1.is_ok());
    assert!(disordered(abr2_0) && disordered(abr2_1));
}
