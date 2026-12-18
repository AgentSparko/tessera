//! TP host-tier KV move replay regression tests.

use std::collections::HashSet;
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use tessera_codegen::Precision;
use tessera_engine::comm::{Backed, HostPool, Sockets, Transport};
use tessera_engine::kv::{
    Aged, EVICT_COLD, EVICT_PINNED, Error as KvError, KvConfig, Lanes, Move, PageCopy,
};
use tessera_engine::testing::{
    KV_MOVES_TAG, copies_empty, decode_kv_moves, encode_kv_moves, grow_kept, host_settings,
    loopback_links, req, row, toy_decoder, two_place, wrap_runner,
};
use tessera_engine::{Batch, Engine, Error, Event, Fair, Recipe, Weight};
use tessera_engine_hooks::{Hooks, Kept};
use tessera_gpukit::Platform;
use tessera_lower::{Launching, Plan, kept as layout};
use tessera_run::{Base, Error as RunError, Run, SavedKv, TapStageOp, TapStageOut};

const TIER_HOST_BIT: u32 = 1 << 30;

#[derive(Clone, Debug, PartialEq, Eq)]
enum Trace {
    Move(u32, Move, Vec<(u32, u32)>),
    Copy(u32, PageCopy),
    Launch(u32),
}

#[derive(Clone, Copy)]
enum Fault {
    None,
    Deny(Move),
    DenyOnce(Move),
    Err(Move),
}

struct SharedState {
    trace: Mutex<Vec<Trace>>,
    opened: Mutex<Vec<(u32, bool, String)>>,
    done: AtomicUsize,
    host_live: Mutex<HashSet<u32>>,
}

impl SharedState {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            trace: Mutex::new(Vec::new()),
            opened: Mutex::new(Vec::new()),
            done: AtomicUsize::new(0),
            host_live: Mutex::new(HashSet::new()),
        })
    }
}

struct SpyRun {
    inner: Box<dyn Run>,
    rank: u32,
    vram_pages: u32,
    seen: usize,
    flying: Vec<u32>,
    fault: Fault,
    wait_pass: bool,
    shared: Arc<SharedState>,
}

impl SpyRun {
    fn wrap(
        eng: &mut Engine,
        rank: u32,
        vram: u32,
        fault: Fault,
        wait_pass: bool,
        shared: Arc<SharedState>,
    ) {
        wrap_runner(eng, |inner| {
            Box::new(Self {
                inner,
                rank,
                vram_pages: vram,
                seen: 0,
                flying: Vec::new(),
                fault,
                wait_pass,
                shared,
            })
        });
    }
}

macro_rules! fwd_spy {
    (mut $f:ident($($a:ident: $t:ty),*) -> $r:ty) => {
        fn $f(&mut self, $($a: $t),*) -> $r { self.inner.$f($($a),*) }
    };
    (ref $f:ident($($a:ident: $t:ty),*) -> $r:ty) => {
        fn $f(&self, $($a: $t),*) -> $r { self.inner.$f($($a),*) }
    };
}

impl Run for SpyRun {
    fwd_spy!(ref base() -> &Base);
    fwd_spy!(mut base_mut() -> &mut Base);
    fwd_spy!(mut replan(plan: &Plan) -> Result<(), RunError>);
    fwd_spy!(mut replan_shared(plan: Arc<Plan>) -> Result<(), RunError>);
    fwd_spy!(mut gather(plan: &Plan, jobs: &mut Vec<tessera_run::kernels::Pending>) -> ());
    fwd_spy!(mut build(jobs: Vec<tessera_run::kernels::Pending>) -> Result<(), RunError>);
    fwd_spy!(mut stage_weights(plan: &Plan) -> Result<(), RunError>);
    fwd_spy!(mut drop_extra_weights(base: &Plan) -> Result<(), RunError>);
    fwd_spy!(mut upload_weight(w: u32, s: tessera_lower::Slot, b: &[u8]) -> Result<(), RunError>);
    fwd_spy!(mut upload_held_weight(w: u32, p: Option<u8>, s: tessera_lower::Slot, n: usize, b: &[u8]) -> Result<(), RunError>);
    fwd_spy!(mut download_kept_pages(p: &[u32], g: usize, dst: &mut [u8]) -> Result<bool, RunError>);
    fwd_spy!(mut upload_kept_pages(p: &[u32], g: usize, src: &[u8]) -> Result<bool, RunError>);
    fwd_spy!(mut copy_state(slot: u32, snap: u32, save: bool) -> Result<bool, RunError>);
    fwd_spy!(mut restore_state(dst_slot: u32, src_slot: u32, snap: u32) -> Result<bool, RunError>);
    fwd_spy!(mut clear_state_snaps(slot: u32, keep: &[u32]) -> ());
    fwd_spy!(mut trim_caches() -> Result<(), RunError>);
    fwd_spy!(mut check_memory_pressure(plans: usize, steps: usize) -> Result<tessera_run::CacheTrim, RunError>);
    fwd_spy!(ref supports_overlap() -> bool);
    fwd_spy!(mut set_lane(lane: u8) -> ());
    fwd_spy!(mut record_lane(lane: u8, slot: usize) -> Result<(), RunError>);
    fwd_spy!(mut wait_lane(lane: u8, slot: usize) -> Result<(), RunError>);
    fwd_spy!(ref check_ready() -> Result<(), RunError>);
    fwd_spy!(ref address(slot: tessera_lower::Slot) -> Option<u64>);
    fwd_spy!(mut copy_from(dst: tessera_lower::Slot, off: usize, src: u64, n: usize) -> Result<(), RunError>);
    fwd_spy!(mut tap_stage(op: TapStageOp<'_>) -> Result<TapStageOut, RunError>);
    fwd_spy!(mut launching(how: Launching) -> ());
    fwd_spy!(mut knobs(knobs: &tessera_lower::Knobs, chip: &str) -> ());
    fwd_spy!(mut persist(grid: Box<dyn tessera_run::Grid>) -> Result<(), RunError>);
    fwd_spy!(mut profiling(on: bool) -> ());
    fwd_spy!(mut take_profile() -> Option<tessera_run::Profile>);
    fwd_spy!(mut repeat(step: usize, times: usize) -> Result<f64, RunError>);
    fwd_spy!(mut clocked(steps: Range<usize>) -> Result<Option<f64>, RunError>);
    fwd_spy!(mut refresh() -> Result<Vec<tessera_run::Reload>, RunError>);
    fwd_spy!(ref dump() -> Result<Vec<std::path::PathBuf>, RunError>);
    fwd_spy!(mut marks(step: usize) -> Result<Option<tessera_run::Marks>, RunError>);
    fwd_spy!(ref step_attrs(step: usize) -> Option<tessera_gpukit::device::KernelAttrs>);
    fwd_spy!(ref device() -> String);
    fwd_spy!(ref compiled() -> (usize, usize));
    fwd_spy!(ref platform() -> Platform);
    fwd_spy!(ref precision() -> Precision);
    fwd_spy!(mut take_host_kv() -> Option<SavedKv>);
    fwd_spy!(mut stash_host_kv(pool: Option<SavedKv>) -> ());

    fn open_host_kv(
        &mut self,
        pages: usize,
        _page: usize,
        by: Backed,
    ) -> Result<HostPool, RunError> {
        if pages == 0 {
            return Ok(HostPool::None);
        }
        let info = &self.inner.plan().kept_info;
        let repl = !info.is_empty() && info.iter().all(|i| i.replicated);
        let kind = match by {
            Backed::Own => "own".into(),
            Backed::Lead => "lead".into(),
            Backed::Follow(offer) => format!("follow:{offer}"),
        };
        self.shared
            .opened
            .lock()
            .unwrap()
            .push((self.rank, repl, kind));
        Ok(match by {
            Backed::Lead => HostPool::Shared("spy-shared-offer".into()),
            Backed::Follow(offer) => {
                assert_eq!(offer, "spy-shared-offer");
                HostPool::Own
            }
            Backed::Own => HostPool::Own,
        })
    }

    fn move_kv_pages(&mut self, kind: Move, pairs: &[(u32, u32)]) -> Result<bool, RunError> {
        match self.fault {
            Fault::Deny(k) if k == kind => return Ok(false),
            Fault::DenyOnce(k) if k == kind => {
                self.fault = Fault::None;
                return Ok(false);
            }
            Fault::Err(k) if k == kind => return Err(RunError::Sizing),
            _ => {}
        }
        // Mirror SharedPool barrier: rank 0 publishes before followers pass.
        if self.rank == 0 {
            match kind {
                Move::Demote => {
                    let mut live = self.shared.host_live.lock().unwrap();
                    live.extend(pairs.iter().map(|&(_, h)| h));
                    self.seen += 1;
                    self.shared.done.store(self.seen, Ordering::Release);
                }
                Move::Depart => self.flying.extend(pairs.iter().map(|&(_, h)| h)),
                Move::Settle => {
                    let mut live = self.shared.host_live.lock().unwrap();
                    live.extend(self.flying.drain(..));
                    self.seen += 1;
                    self.shared.done.store(self.seen, Ordering::Release);
                }
                Move::Promote => {
                    let live = self.shared.host_live.lock().unwrap();
                    for &(_, h) in pairs {
                        assert!(live.contains(&h), "rank 0 promoted unwritten host {h}");
                    }
                }
            }
        } else {
            match kind {
                Move::Demote | Move::Settle => {
                    let want = self.seen + 1;
                    if self.wait_pass {
                        let mut spins = 0usize;
                        while self.shared.done.load(Ordering::Acquire) < want {
                            spins += 1;
                            assert!(spins < 10_000_000, "pass timed out");
                            std::thread::yield_now();
                        }
                    } else {
                        let done = self.shared.done.load(Ordering::Acquire);
                        assert!(done >= want, "follower passed {want} before rank 0 {done}");
                    }
                    self.seen = want;
                }
                Move::Promote => {
                    let live = self.shared.host_live.lock().unwrap();
                    for &(_, h) in pairs {
                        assert!(live.contains(&h), "follower promoted unwritten host {h}");
                    }
                }
                Move::Depart => {}
            }
        }
        self.shared
            .trace
            .lock()
            .unwrap()
            .push(Trace::Move(self.rank, kind, pairs.to_vec()));
        Ok(true)
    }

    fn copy_kept_pages(
        &mut self,
        page: usize,
        copies: &[PageCopy],
        sparse: Option<bool>,
    ) -> Result<bool, RunError> {
        for &c in copies {
            self.shared
                .trace
                .lock()
                .unwrap()
                .push(Trace::Copy(self.rank, c));
        }
        self.inner.copy_kept_pages(page, copies, sparse)
    }

    fn submit(&mut self, steps: Range<usize>) -> Result<(), RunError> {
        self.shared
            .trace
            .lock()
            .unwrap()
            .push(Trace::Launch(self.rank));
        let table = self.inner.plan().table;
        let saved = table.and_then(|slot| {
            let buf = self.inner.held_mut().mapped_slot(slot)?;
            let raw = buf.to_vec();
            let (chunks, _) = buf.as_chunks_mut::<4>();
            let live = self.shared.host_live.lock().unwrap();
            for word in chunks {
                let v = u32::from_le_bytes(*word);
                if (v & TIER_HOST_BIT) != 0 {
                    let h = v & !TIER_HOST_BIT;
                    assert!(
                        live.contains(&h),
                        "rank {} read unwritten host {h}",
                        self.rank
                    );
                    let clamped = h % self.vram_pages;
                    *word = clamped.to_le_bytes();
                }
            }
            Some((slot, raw))
        });
        let res = self.inner.submit(steps);
        if let Some((slot, raw)) = saved
            && let Some(buf) = self.inner.held_mut().mapped_slot(slot)
        {
            buf.copy_from_slice(&raw);
        }
        res
    }

    fn queue(&mut self, steps: Range<usize>) -> Result<(), RunError> {
        self.submit(steps)
    }
}

fn open_tiered(
    links: [Sockets; 2],
    rank: u32,
    fault: Fault,
    wait_pass: bool,
    shared: Arc<SharedState>,
) -> Engine {
    let (g, raw) = toy_decoder(2, 128, 37);
    let ws: Vec<_> = raw.into_iter().map(Weight::Floats).collect();
    let r = Recipe {
        kept: &layout::PAGED16,
        kept_rows: Some(64),
        ..Recipe::default()
    };
    let s = host_settings();
    let [sm, ct] = links;
    let mut e = Engine::open_ranked(g, 128, (&r, &s), two_place(false), sm, Box::new(ct)).unwrap();
    e.load(&ws).unwrap();
    let vram = Hooks::lanes(&e).unwrap().kv_pages() as u32;
    SpyRun::wrap(&mut e, rank, vram, fault, wait_pass, shared);
    let cfg = KvConfig::parse("ram:,size=16M").unwrap();
    e.set_kv_store(&cfg).unwrap();
    assert!(Hooks::lanes(&e).is_some_and(|l| l.tiered()));
    e
}

fn drain(batch: &mut Batch<'_>) {
    while batch.step().unwrap() {}
}

/// Runs all TP host-tier KV replay regression checks.
pub fn run_all() {
    lanes_tier_unwind();
    tp_host_pool_share();
    tp_host_kv_replays();
    tp_host_kv_fails();
    for (fault, many) in [
        (Move::Demote, true),
        (Move::Demote, false),
        (Move::Depart, false),
    ] {
        tp_host_kv_retry(fault, many);
    }
    tp_promote_retry();
    tp_cow_retry();
    tp_host_kv_wire();
    tp_hooks_grow_kept();
}

fn tp_host_kv_replays() {
    let shared = SharedState::new();
    let [[s0, s1], [c0, c1]] = loopback_links();
    let sf = shared.clone();
    let follower = std::thread::spawn(move || {
        let mut e = open_tiered([s1, c1], 1, Fault::None, false, sf);
        e.follow()
    });
    let mut lead = open_tiered([s0, c0], 0, Fault::None, false, shared.clone());
    let mut batch = Batch::new(&mut lead, Box::new(Fair));
    batch.reuse();
    batch.budget(16);

    // Request 0 leaves a partial tail page.
    let p0: Vec<u32> = (0..20).map(|i| (i % 15) + 1).collect();
    let got0 = Arc::new(Mutex::new(Vec::new()));
    let out0 = got0.clone();
    batch.submit(
        req(&p0, 1),
        Box::new(move |ev| {
            if let Event::Token(t) = ev {
                out0.lock().unwrap().push(t);
            }
            true
        }),
    );
    drain(&mut batch);
    assert_eq!(got0.lock().unwrap().len(), 1);

    // Request 1 exceeds VRAM, triggering Demote, Depart, and Settle.
    let p1: Vec<u32> = (0..80).map(|i| ((i + 7) % 15) + 1).collect();
    batch.submit(req(&p1, 2), Box::new(|_| true));
    drain(&mut batch);

    // Request 2 adopts p0's demoted tail, triggering Promote and COW.
    let mut p2 = p0.clone();
    p2.push(9);
    batch.submit(req(&p2, 2), Box::new(|_| true));
    drain(&mut batch);

    drop(batch);
    lead.dismiss().unwrap();
    follower.join().unwrap().unwrap();

    let trace = shared.trace.lock().unwrap().clone();
    let r0_moves: Vec<_> = trace
        .iter()
        .filter_map(|t| match t {
            Trace::Move(0, k, p) => Some((*k, p.clone())),
            _ => None,
        })
        .collect();
    let r1_moves: Vec<_> = trace
        .iter()
        .filter_map(|t| match t {
            Trace::Move(1, k, p) => Some((*k, p.clone())),
            _ => None,
        })
        .collect();
    assert_eq!(r1_moves, r0_moves, "follower moves must match rank 0");
    for want in [Move::Demote, Move::Depart, Move::Settle, Move::Promote] {
        assert!(
            r0_moves.iter().any(|(k, _)| *k == want),
            "expected {want:?} in trace: {r0_moves:?}"
        );
    }

    // Every rank 0 Move precedes rank 1's matching Move.
    let mut r0_idx = Vec::new();
    let mut r1_idx = Vec::new();
    for (i, ev) in trace.iter().enumerate() {
        match ev {
            Trace::Move(0, ..) => r0_idx.push(i),
            Trace::Move(1, ..) => r1_idx.push(i),
            _ => {}
        }
    }
    assert_eq!(r0_idx.len(), r1_idx.len());
    for (&a, &b) in r0_idx.iter().zip(&r1_idx) {
        assert!(a < b, "rank 0 move {a} must precede follower move {b}");
    }

    // Follower Promote precedes follower COW copy.
    let f_promote = trace
        .iter()
        .position(|t| matches!(t, Trace::Move(1, Move::Promote, _)))
        .expect("follower promote");
    let f_copy = trace
        .iter()
        .position(|t| matches!(t, Trace::Copy(1, _)))
        .expect("follower copy");
    assert!(f_promote < f_copy, "follower promote must precede COW copy");
}

fn tp_host_kv_fails() {
    let cases = [
        (Fault::None, Fault::Deny(Move::Demote), false),
        (Fault::None, Fault::Err(Move::Demote), true),
        (Fault::None, Fault::Deny(Move::Settle), false),
        (Fault::Deny(Move::Settle), Fault::None, false),
    ];
    for (lead_fault, fol_fault, expect_sizing) in cases {
        let shared = SharedState::new();
        let [[s0, s1], [c0, c1]] = loopback_links();
        let sf = shared.clone();
        let follower = std::thread::spawn(move || {
            let mut e = open_tiered([s1, c1], 1, fol_fault, false, sf);
            e.follow()
        });
        let mut lead = open_tiered([s0, c0], 0, lead_fault, false, shared.clone());
        let lanes = Hooks::lanes(&lead).unwrap();
        let (pages, vram) = (lanes.pages(), lanes.kv_pages());
        let need = vram * 16;
        let mut kept = Kept::paged(2, 128, pages, 16);
        let (slot, _) = kept.admit(&vec![1; need + 32], 0).unwrap();
        let rows: Vec<_> = (0..need + 32).map(|p| row(slot, 1, p as u32)).collect();
        grow_kept(&mut lead, &mut kept, &rows[..need]).unwrap();

        let err = if matches!(lead_fault, Fault::Deny(Move::Settle))
            || matches!(fol_fault, Fault::Deny(Move::Settle))
        {
            // Trigger Demote and Depart, then Settle next.
            grow_kept(&mut lead, &mut kept, &rows[need..need + 16]).unwrap();
            let more = [row(slot, 1, (need + 16) as u32)];
            grow_kept(&mut lead, &mut kept, &more).unwrap_err()
        } else {
            grow_kept(&mut lead, &mut kept, &rows[need..need + 16]).unwrap_err()
        };
        assert!(
            matches!(err, Error::Kept(tessera_engine::kv::Error::TierFull)),
            "unexpected lead error: {err:?}"
        );
        if matches!(lead_fault, Fault::Deny(Move::Settle)) {
            lead.dismiss().unwrap();
            follower.join().unwrap().unwrap();
        } else {
            let ferr = follower.join().unwrap().unwrap_err();
            if expect_sizing {
                assert!(matches!(ferr, Error::Run(RunError::Sizing)), "{ferr:?}");
            } else {
                assert!(
                    matches!(ferr, Error::Kept(tessera_engine::kv::Error::TierFull)),
                    "{ferr:?}"
                );
            }
        }
    }
}

fn tp_host_kv_wire() {
    for (kind, pairs) in [
        (Move::Promote, vec![(0, 1), (2, 3)]),
        (Move::Demote, vec![(1, 0)]),
        (Move::Depart, vec![(3, 4)]),
        (Move::Settle, vec![]),
    ] {
        let frame = encode_kv_moves(kind, &pairs);
        assert_eq!(
            u32::from_le_bytes(frame[..4].try_into().unwrap()),
            KV_MOVES_TAG
        );
        assert_eq!(decode_kv_moves(&frame[4..]), Some((kind, pairs)));
    }

    let tag = KV_MOVES_TAG.to_le_bytes();
    let frame = |body: &[u32]| {
        let mut out = tag.to_vec();
        for &w in body {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    };
    let bads = vec![
        tag.to_vec(),                // Missing header
        frame(&[1]),                 // Missing count
        frame(&[99, 1, 0, 1]),       // Invalid move tag
        frame(&[1, 2, 0, 1]),        // Truncated pairs
        frame(&[1, 1, 0, 1, 42]),    // Trailing bytes
        frame(&[1, u32::MAX, 0, 1]), // Count overflow
        frame(&[3, 1, 0, 1]),        // Settle with pairs
        frame(&[1, 0]),              // Demote without pairs
    ];
    for b in &bads {
        assert_eq!(decode_kv_moves(&b[4..]), None, "accepted bad frame {b:?}");
    }

    let [[_, s1], [mut c0, c1]] = loopback_links();
    let n = bads.len();
    let follower = std::thread::spawn(move || {
        let (g, raw) = toy_decoder(2, 128, 37);
        let ws: Vec<_> = raw.into_iter().map(Weight::Floats).collect();
        let r = Recipe {
            kept: &layout::PAGED16,
            kept_rows: Some(64),
            ..Recipe::default()
        };
        let s = host_settings();
        let mut e =
            Engine::open_ranked(g, 128, (&r, &s), two_place(false), s1, Box::new(c1)).unwrap();
        e.load(&ws).unwrap();
        for _ in 0..n {
            assert!(matches!(e.heed(), Err(Error::Wire)));
        }
    });
    for b in &bads {
        c0.exchange(b).unwrap();
    }
    follower.join().unwrap();
}

fn tp_hooks_grow_kept() {
    let shared = SharedState::new();
    let [[s0, s1], [c0, c1]] = loopback_links();
    let sf = shared.clone();
    let run_side = |mut e: Engine| {
        let lanes = Hooks::lanes(&e).unwrap();
        let (pages, vram) = (lanes.pages(), lanes.kv_pages());
        let need = vram * 16;
        let mut kept = Kept::paged(2, 128, pages, 16);
        let (slot, _) = kept.admit(&vec![1; need + 32], 0).unwrap();
        let rows: Vec<_> = (0..need + 32).map(|p| row(slot, 1, p as u32)).collect();
        Hooks::grow_kept(&mut e, &mut kept, &rows[..need]).unwrap();
        Hooks::grow_kept(&mut e, &mut kept, &rows[need..need + 16]).unwrap();
        Hooks::grow_kept(&mut e, &mut kept, &[rows[need + 16]]).unwrap();
        let (s1_id, skip) = {
            kept.finish(slot, (0..need as u32 + 17).collect());
            let mut prompt: Vec<u32> = (0..20).collect();
            prompt.push(99);
            kept.admit(&prompt, 20).unwrap()
        };
        assert_eq!(skip, 20);
        Hooks::grow_kept(&mut e, &mut kept, &[row(s1_id, 99, 20)]).unwrap();
        assert!(copies_empty(&e));
        e
    };
    let follower = std::thread::spawn(move || {
        let e = open_tiered([s1, c1], 1, Fault::None, true, sf);
        let _ = run_side(e);
    });
    let mut lead = open_tiered([s0, c0], 0, Fault::None, true, shared.clone());
    lead = run_side(lead);
    follower.join().unwrap();

    let trace = shared.trace.lock().unwrap();
    let moves_of = |r: u32| -> Vec<_> {
        trace
            .iter()
            .filter_map(|t| match t {
                Trace::Move(rank, k, p) if *rank == r => Some((*k, p.clone())),
                _ => None,
            })
            .collect()
    };
    let (m0, m1) = (moves_of(0), moves_of(1));
    assert_eq!(m0, m1);
    for want in [Move::Demote, Move::Depart, Move::Settle] {
        assert!(
            m0.iter().any(|(k, _)| *k == want),
            "missing {want:?}: {m0:?}"
        );
    }

    // Unsynced state ops reject Hooks::grow_kept with Wire.
    let pages = Hooks::lanes(&lead).unwrap().pages();
    let mut kept = Kept::paged(2, 128, pages, 16);
    lead.clear_state_snaps(0, &[]);
    assert!(matches!(
        Hooks::grow_kept(&mut lead, &mut kept, &[row(0, 1, 0)]),
        Err(Error::Wire)
    ));
}

fn run_retry_case(fault: Move, body: impl FnOnce(&mut Engine, &mut Kept, usize)) -> Vec<Trace> {
    let shared = SharedState::new();
    let [[s0, s1], [c0, c1]] = loopback_links();
    let sf = shared.clone();
    let follower = std::thread::spawn(move || {
        let mut e = open_tiered([s1, c1], 1, Fault::DenyOnce(fault), false, sf);
        let first = e.follow();
        assert!(matches!(
            first,
            Err(Error::Kept(tessera_engine::kv::Error::TierFull))
        ));
        e.follow()
    });
    let mut lead = open_tiered([s0, c0], 0, Fault::None, false, shared.clone());
    let lanes = Hooks::lanes(&lead).unwrap();
    let (pages, vram) = (lanes.pages(), lanes.kv_pages());
    let mut kept = Kept::paged(2, 128, pages, 16);
    body(&mut lead, &mut kept, vram);
    lead.dismiss().unwrap();
    follower.join().unwrap().unwrap();

    let trace = shared.trace.lock().unwrap().clone();
    let pick = |r: u32| -> Vec<Vec<(u32, u32)>> {
        trace
            .iter()
            .filter_map(|t| match t {
                Trace::Move(rank, k, p) if *rank == r && *k == fault => Some(p.clone()),
                _ => None,
            })
            .collect()
    };
    let (r0, r1) = (pick(0), pick(1));
    assert_eq!(r0.len(), 2, "expected failed + retried {fault:?}: {r0:?}");
    assert_eq!(r1.len(), 1, "expected 1 follower {fault:?}: {r1:?}");
    assert_eq!(r0[0], r0[1], "retry must reuse unwound {fault:?} pairs");
    assert_eq!(r1[0], r0[1], "follower must match retried {fault:?} pairs");
    trace
}

fn tp_host_kv_retry(fault: Move, many: bool) {
    let trace = run_retry_case(fault, |lead, kept, vram| {
        let need = vram * 16 - 1;
        let (s0, _) = kept.admit(&vec![1; need], 0).unwrap();
        let rows0: Vec<_> = (0..need).map(|p| row(s0, 1, p as u32)).collect();
        grow_kept(lead, kept, &rows0).unwrap();

        let len = if many { need - 16 } else { 16 };
        let (slot, _) = kept.admit(&vec![2; len], 0).unwrap();
        let ask: Vec<_> = (0..len).map(|p| row(slot, 2, p as u32)).collect();
        let first = grow_kept(lead, kept, &ask);
        assert!(matches!(
            first,
            Err(Error::Kept(tessera_engine::kv::Error::TierFull))
        ));
        grow_kept(lead, kept, &ask).unwrap();
    });
    if fault == Move::Demote && !many {
        let departs = |r: u32| -> Vec<Vec<(u32, u32)>> {
            trace
                .iter()
                .filter_map(|t| match t {
                    Trace::Move(rank, Move::Depart, p) if *rank == r => Some(p.clone()),
                    _ => None,
                })
                .collect()
        };
        let (d0, d1) = (departs(0), departs(1));
        assert_eq!(d0.len(), 1);
        assert_eq!(d1, d0);
    }
}

fn tp_promote_retry() {
    run_retry_case(Move::Promote, |lead, kept, vram| {
        let (s0, _) = kept.admit(&[1; 32], 0).unwrap();
        let rows0: Vec<_> = (0..32).map(|p| row(s0, 1, p as u32)).collect();
        grow_kept(lead, kept, &rows0).unwrap();

        // Fill remaining VRAM so slot 0 page 0 demotes.
        let fill = (vram - 1) * 16;
        let (s1, _) = kept.admit(&vec![2; fill], 0).unwrap();
        let rows1: Vec<_> = (0..fill).map(|p| row(s1, 2, p as u32)).collect();
        grow_kept(lead, kept, &rows1).unwrap();

        // Writing slot 0 page 0 triggers Promote on retry.
        let ask = [row(s0, 1, 0)];
        let first = grow_kept(lead, kept, &ask);
        assert!(matches!(
            first,
            Err(Error::Kept(tessera_engine::kv::Error::TierFull))
        ));
        grow_kept(lead, kept, &ask).unwrap();
    });
}

fn tp_cow_retry() {
    let run_cow = |deny: bool| -> Vec<PageCopy> {
        let shared = SharedState::new();
        let [[s0, s1], [c0, c1]] = loopback_links();
        let sf = shared.clone();
        let fault = match deny {
            true => Fault::DenyOnce(Move::Promote),
            false => Fault::None,
        };
        let follower = std::thread::spawn(move || {
            let mut e = open_tiered([s1, c1], 1, fault, false, sf);
            if deny {
                let first = e.follow();
                assert!(matches!(
                    first,
                    Err(Error::Kept(tessera_engine::kv::Error::TierFull))
                ));
            }
            e.follow()
        });
        let mut lead = open_tiered([s0, c0], 0, Fault::None, false, shared.clone());
        let lanes = Hooks::lanes(&lead).unwrap();
        let (pages, vram) = (lanes.pages(), lanes.kv_pages());
        let mut kept = Kept::paged(2, 128, pages, 16);
        for (tok, n) in [(1, 20), (2, (vram - 1) * 16)] {
            let (s, _) = kept.admit(&vec![tok; n], 0).unwrap();
            let rows: Vec<_> = (0..n).map(|p| row(s, tok, p as u32)).collect();
            grow_kept(&mut lead, &mut kept, &rows).unwrap();
            kept.finish(s, vec![tok; n]);
        }
        let mut prompt = vec![1; 20];
        prompt.push(3);
        let (slot, skip) = kept.admit(&prompt, 20).unwrap();
        assert_eq!(skip, 20);
        let ask = [row(slot, 3, 20)];
        if deny {
            let first = grow_kept(&mut lead, &mut kept, &ask);
            assert!(matches!(
                first,
                Err(Error::Kept(tessera_engine::kv::Error::TierFull))
            ));
            assert!(copies_empty(&lead), "failed grow must not queue copies");
        }
        grow_kept(&mut lead, &mut kept, &ask).unwrap();
        assert!(!copies_empty(&lead), "retry must queue follower COW copy");
        lead.dismiss().unwrap();
        follower.join().unwrap().unwrap();

        let trace = shared.trace.lock().unwrap();
        let p0: Vec<_> = trace
            .iter()
            .filter_map(|t| match t {
                Trace::Move(0, Move::Promote, p) => Some(p.clone()),
                _ => None,
            })
            .collect();
        let p1: Vec<_> = trace
            .iter()
            .filter_map(|t| match t {
                Trace::Move(1, Move::Promote, p) => Some(p.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(p0.len(), if deny { 2 } else { 1 });
        assert_eq!(p1.len(), 1);
        assert_eq!(p1[0], *p0.last().unwrap());
        trace
            .iter()
            .filter_map(|t| match t {
                Trace::Copy(0, c) => Some(*c),
                _ => None,
            })
            .collect()
    };
    let control = run_cow(false);
    let retried = run_cow(true);
    assert_eq!(control.len(), 1);
    assert_eq!(control[0].rows, 4);
    assert_eq!(retried, control, "retry must emit identical COW copy");
}

fn lanes_tier_unwind() {
    let mut lanes = Lanes::new_split(16, 32, 2, 4, 16);
    let mut policy = Box::new(Aged::default());
    policy.ahead = 1;
    lanes.enable_tier(16, policy);
    let mut prio = vec![EVICT_COLD; lanes.pages()];
    prio[3] = EVICT_PINNED;
    let mut allow = |_, _: &[(u32, u32)]| Ok::<bool, KvError>(true);
    lanes
        .ensure_vram(&[0, 1, 2, 3], &[], &prio, &mut allow)
        .unwrap();

    // Insufficient victims and failed Demote unwind host IDs and order.
    let pinned = vec![EVICT_PINNED; lanes.pages()];
    let err = lanes.ensure_vram(&[4], &[4], &pinned, &mut allow);
    assert!(matches!(err, Err(KvError::TierFull)));

    let mut d0 = Vec::new();
    let mut deny_demote = |kind, pairs: &[(u32, u32)]| {
        assert_eq!(kind, Move::Demote);
        d0 = pairs.to_vec();
        Ok::<bool, KvError>(false)
    };
    assert!(matches!(
        lanes.ensure_vram(&[4], &[4], &prio, &mut deny_demote),
        Err(KvError::TierFull)
    ));
    let mut d1 = Vec::new();
    let mut err_demote = |kind, pairs: &[(u32, u32)]| {
        assert_eq!(kind, Move::Demote);
        d1 = pairs.to_vec();
        Err::<bool, KvError>(KvError::TierFull)
    };
    assert!(matches!(
        lanes.ensure_vram(&[4], &[4], &prio, &mut err_demote),
        Err(KvError::TierFull)
    ));
    assert_eq!(d1, d0);
    let mut d2 = Vec::new();
    let mut ok_demote = |kind, pairs: &[(u32, u32)]| {
        if kind == Move::Demote {
            d2 = pairs.to_vec();
        }
        Ok::<bool, KvError>(true)
    };
    lanes
        .ensure_vram(&[4], &[4], &prio, &mut ok_demote)
        .unwrap();
    assert_eq!(d2, d0);

    // Fail Promote via Ok(false) and Err without leaking VRAM.
    let mut p_first = Vec::new();
    let mut deny_p = |kind, pairs: &[(u32, u32)]| match kind {
        Move::Settle => Ok::<bool, KvError>(true),
        Move::Promote => {
            p_first = pairs.to_vec();
            Ok(false)
        }
        other => panic!("unexpected {other:?}"),
    };
    let err = lanes.ensure_vram(&[], &[0], &prio, &mut deny_p);
    assert!(matches!(err, Err(KvError::TierFull)));
    assert_eq!(p_first.len(), 1);
    let promo_host = p_first[0].1;

    let mut p_second = Vec::new();
    let mut err_p = |kind, pairs: &[(u32, u32)]| match kind {
        Move::Promote => {
            p_second = pairs.to_vec();
            Err::<bool, KvError>(KvError::TierFull)
        }
        other => panic!("unexpected {other:?}"),
    };
    let err = lanes.ensure_vram(&[], &[0], &prio, &mut err_p);
    assert!(matches!(err, Err(KvError::TierFull)));
    assert_eq!(p_second, p_first);

    // Succeed Promote while failing Depart to verify host release.
    let mut d_first = Vec::new();
    let mut deny_d = |kind, pairs: &[(u32, u32)]| match kind {
        Move::Promote => {
            assert_eq!(pairs, p_first.as_slice());
            Ok::<bool, KvError>(true)
        }
        Move::Depart => {
            d_first = pairs.to_vec();
            Err(KvError::TierFull)
        }
        other => panic!("unexpected {other:?}"),
    };
    let err = lanes.ensure_vram(&[], &[0], &prio, &mut deny_d);
    assert!(matches!(err, Err(KvError::TierFull)));
    assert_eq!(d_first.len(), 1);

    // Retry keeps table_stale true and reuses freed promoted host.
    let mut d_retry = Vec::new();
    let mut ok_d = |kind, pairs: &[(u32, u32)]| match kind {
        Move::Depart => {
            d_retry = pairs.to_vec();
            Ok::<bool, KvError>(true)
        }
        other => panic!("unexpected {other:?}"),
    };
    let moved = lanes.ensure_vram(&[], &[0], &prio, &mut ok_d).unwrap();
    assert!(moved, "prior Promote must still report table_stale");
    assert_eq!(d_retry, vec![(d_first[0].0, promo_host)]);
}

fn open_kv_model(
    kv_heads: u64,
    links: [Sockets; 2],
    rank: u32,
    shared: Arc<SharedState>,
) -> Engine {
    let mut cfg = tessera_models::decoder::Config::toy(2, 128);
    cfg.kv_heads = kv_heads;
    let g = tessera_models::decoder::stepper::<tessera_trace::Norm, tessera_models::shared::Swiglu>(
        &cfg,
    );
    let ws: Vec<_> = tessera_testkit::weights(&g, &mut tessera_testkit::Noise(37))
        .into_iter()
        .map(Weight::Floats)
        .collect();
    let r = Recipe {
        kept: &layout::PAGED16,
        kept_rows: Some(64),
        ..Recipe::default()
    };
    let s = host_settings();
    let [sm, ct] = links;
    let mut e = Engine::open_ranked(g, 128, (&r, &s), two_place(false), sm, Box::new(ct)).unwrap();
    e.load(&ws).unwrap();
    let vram = Hooks::lanes(&e).unwrap().kv_pages() as u32;
    SpyRun::wrap(&mut e, rank, vram, Fault::None, false, shared);
    let kv = KvConfig::parse("ram:,size=16M").unwrap();
    e.set_kv_store(&kv).unwrap();
    assert!(Hooks::lanes(&e).is_some_and(|l| l.tiered()));
    e
}

fn tp_host_pool_share() {
    let cases = [
        (2, false, "own", "own"),
        (1, true, "lead", "follow:spy-shared-offer"),
    ];
    for (kv_heads, want_repl, want0, want1) in cases {
        let shared = SharedState::new();
        let [[s0, s1], [c0, c1]] = loopback_links();
        let sf = shared.clone();
        let follower = std::thread::spawn(move || {
            let mut e = open_kv_model(kv_heads, [s1, c1], 1, sf);
            e.follow()
        });
        let mut lead = open_kv_model(kv_heads, [s0, c0], 0, shared.clone());
        lead.dismiss().unwrap();
        follower.join().unwrap().unwrap();
        let mut got = shared.opened.lock().unwrap().clone();
        got.sort_by_key(|(rank, _, _)| *rank);
        assert_eq!(
            got,
            vec![
                (0, want_repl, want0.to_string()),
                (1, want_repl, want1.to_string()),
            ]
        );
    }
}
