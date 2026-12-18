//! Unit tests for rank-agreed solo KV pool growth and rollback.

use crate::solo_pool::{PoolOps, SoloPool};
use std::sync::mpsc;
use tessera_engine_hooks::Error;
use tessera_engine_hooks::lanes::Lanes;

struct FakeOps {
    lanes: Option<Lanes>,
    ctx: usize,
    max_pages: usize,
    fail_above: Option<usize>,
    fail_kind: u8,
    tx: mpsc::Sender<usize>,
    rx: mpsc::Receiver<usize>,
    barrier: Option<(mpsc::Sender<u8>, mpsc::Receiver<u8>)>,
}

impl PoolOps for FakeOps {
    fn max_pool_pages(&self) -> usize {
        self.max_pages
    }
    fn slots(&self) -> usize {
        1
    }
    fn ranked(&self) -> bool {
        true
    }
    fn lanes(&self) -> Option<&Lanes> {
        self.lanes.as_ref()
    }
    fn lanes_mut(&mut self) -> Option<&mut Lanes> {
        self.lanes.as_mut()
    }
    fn sync_min(&mut self, value: usize) -> Result<usize, Error> {
        self.tx.send(value).unwrap();
        Ok(value.min(self.rx.recv().unwrap()))
    }
    fn resize_kv_pool(&mut self, target_pages: usize) -> Result<usize, Error> {
        let Some(lanes) = &mut self.lanes else {
            return Ok(0);
        };
        let cur = lanes.pages();
        let local_fail = target_pages > cur && self.fail_above.is_some_and(|c| target_pages > c);
        let tag = if !local_fail { 0u8 } else { self.fail_kind };
        let fail_tag = match &self.barrier {
            Some((btx, brx)) => {
                btx.send(tag).unwrap();
                tag.max(brx.recv().unwrap())
            }
            None => tag,
        };
        match fail_tag {
            3 => return Err(Error::Run(tessera_run::Error::Inconsistent)),
            2 => return Err(Error::Kept(tessera_kv::Error::NoRoom(target_pages))),
            1 => {
                return Err(Error::Run(tessera_run::Error::OverBudget {
                    planned: target_pages as u64,
                    budget: cur as u64,
                }));
            }
            _ => {}
        }
        lanes.set_pool(target_pages);
        Ok(target_pages)
    }
}

type RankOut = (Result<bool, Error>, usize);

fn run_pair(
    start: (usize, usize),
    fail_above: Option<usize>,
    fail_kind: u8,
    barrier: bool,
    need: usize,
) -> (RankOut, RankOut) {
    let ((tx0, rx1), (tx1, rx0)) = (mpsc::channel(), mpsc::channel());
    let (b0, b1) = match barrier {
        true => {
            let ((s0, r1), (s1, r0)) = (mpsc::channel(), mpsc::channel());
            (Some((s0, r0)), Some((s1, r1)))
        }
        false => (None, None),
    };
    let mk = |init, fail, kind, (tx, rx), barrier| FakeOps {
        lanes: Some(Lanes::new(16, 4, 1, init)),
        ctx: 64,
        max_pages: 4,
        fail_above: fail,
        fail_kind: kind,
        tx,
        rx,
        barrier,
    };
    let mut a = mk(start.0, None, 0, (tx0, rx0), b0);
    let mut b = mk(start.1, fail_above, fail_kind, (tx1, rx1), b1);
    let init = start.0.min(start.1);
    let make_pool = |o: &FakeOps| {
        let l = Lanes::new(16, 4, 1, init);
        SoloPool::from_parts(o.ctx, Some(&l), o.max_pages)
    };
    let mut pa = make_pool(&a);
    let mut pb = make_pool(&b);
    let h = std::thread::spawn(move || {
        (
            pb.ensure_ops(&mut b, need),
            b.lanes.as_ref().map_or(0, Lanes::pages),
        )
    });
    let ra = pa.ensure_ops(&mut a, need);
    (
        (ra, a.lanes.as_ref().map_or(0, Lanes::pages)),
        h.join().unwrap(),
    )
}

#[test]
fn tp_peer_oom_retry() {
    // Peer OverBudget at doubled goal retries exact need across ranks.
    let ((ra, pa), (rb, pb)) = run_pair((2, 2), Some(3), 1, false, 40);
    assert_eq!((ra.unwrap(), rb.unwrap(), pa, pb), (true, true, 3, 3));
    // Peer GPU OOM at doubled goal retries exact need.
    let ((ra, pa), (rb, pb)) = run_pair((2, 2), Some(3), 2, false, 40);
    assert_eq!((ra.unwrap(), rb.unwrap(), pa, pb), (true, true, 3, 3));
    // Peer OOM at exact need rolls back leader symmetrically.
    let ((ra, pa), (rb, pb)) = run_pair((2, 2), Some(2), 1, false, 40);
    assert_eq!((ra.unwrap(), rb.unwrap(), pa, pb), (false, false, 2, 2));
    // Peer Inconsistent error rolls back leader and propagates Inconsistent.
    let ((ra, pa), (rb, pb)) = run_pair((2, 2), Some(2), 3, false, 40);
    assert!(matches!(
        ra,
        Err(Error::Run(tessera_run::Error::Inconsistent))
    ));
    assert!(matches!(
        rb,
        Err(Error::Run(tessera_run::Error::Inconsistent))
    ));
    assert_eq!((pa, pb), (2, 2));
    // Unequal starting pages still enter collective replan without deadlock.
    let ((ra, pa), (rb, pb)) = run_pair((2, 4), None, 0, true, 56);
    assert_eq!((ra.unwrap(), rb.unwrap(), pa, pb), (true, true, 4, 4));
    // Collective replan peer OOM retries exact need cleanly.
    let ((ra, pa), (rb, pb)) = run_pair((2, 2), Some(3), 1, true, 40);
    assert_eq!((ra.unwrap(), rb.unwrap(), pa, pb), (true, true, 3, 3));
}

#[test]
fn cap_below_clamps_oom() {
    let lanes = Lanes::new(16, 4, 1, 2);
    let mut p = SoloPool::from_parts(64, Some(&lanes), 4);
    assert_eq!((p.max_ctx, p.cur_rows), (64, 32));
    assert_eq!(p.cap_below(50), 48);
    assert_eq!(p.cap_below(40), 32);
    assert_eq!(p.clamp_oom(), 32);
}
