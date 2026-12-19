//! Dual-root RoCE link driven by a host proxy thread.

use crate::fabric::Fabric;
use crate::pace::{Pace, Spinning, Step};
use crate::pin::Pinning;
use crate::pin_cpu;
use crate::verbs::{Engine, Region};
use crate::verbs_lane::{LaneEngine, SharedEngine};
use crate::{Error, Transport};
use std::collections::VecDeque;
use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

/// Send buffer bytes per parity.
pub const SEND_BYTES: usize = 64 << 20;
/// Epilogue-direct staging slots appended after parity buffers.
pub const DIRECT_SLOTS: usize = 3;
/// Byte stride per epilogue-direct staging slot.
pub const DIRECT_SLOT_BYTES: usize = 256 << 10;
/// Receive slot bytes per peer per parity.
pub const SLOT_BYTES: usize = 16 << 20;
/// Maximum ranks supported by arx.
pub const MAX_RANKS: usize = 8;

/// Control word indexes in region 3.
const CTL_STOP: usize = 5;
const CTL_ERR: usize = 7;
const CTL_GPU_ERR: usize = 8;
const CTL_DIRECT_ACK: usize = 9;
const CTL_QUIESCED: usize = 11;
/// Word offset of the 64-entry work ring in region 3.
const CTL_RING: usize = 16;
const RING_CAP: usize = 64;
const WORK_WORDS: usize = 7;

/// Scatter piece op posted by the GPU.
const MODE_SCATTER_PIECE: u64 = 3;
/// Single-lane full send op for small collectives.
const MODE_FULL_SINGLE: u64 = 5;
/// Ring reduce-scatter hop 1 to paired neighbor.
const MODE_RS_RING_HOP1: u64 = 6;
/// Ring reduce-scatter hop 2 to cross neighbor.
const MODE_RS_RING_HOP2: u64 = 7;
/// Direct-staged full send from a fixed slot in region 0.
const MODE_DIRECT_FULL: u64 = 8;
/// Tag bit marking signaled direct-stage send completions.
const DIRECT_WR_TAG: u64 = 1u64 << 63;
const DIRECT_QP_SHIFT: u32 = 55;
const DIRECT_SEQ_MASK: u64 = (1u64 << DIRECT_QP_SHIFT) - 1;
/// Non-canonical NaN prefix tagging inline RDMA tail words.
const TAIL_TAG: u64 = 0x7FF5_D1A9_0000_0000;

/// Flag value encoding matching arx.cu (`seq * 32 + piece + 1`).
const FLAG_STRIDE: u64 = 32;

/// Device addresses and topology exposed to GPU kernels.
#[derive(Clone, Copy, Debug)]
pub struct ArxMem {
    pub send: u64,
    pub recv: u64,
    pub flag: u64,
    pub ctl: u64,
    pub rank: u32,
    pub ranks: u32,
    pub lanes: u32,
    pub mesh: bool,
}

/// Pinned RDMA buffers with dedicated proxy threads.
pub struct ArxLink {
    mem: ArxMem,
    ctl: *const AtomicU64,
    fault: Arc<Mutex<Option<String>>>,
    threads: Vec<JoinHandle<()>>,
    _shared: Option<Arc<SharedEngine>>,
}

// The proxy threads own the regions until drop joins them.
unsafe impl Send for ArxLink {}

impl ArxLink {
    pub const SEND_BYTES: usize = SEND_BYTES;
    pub const DIRECT_SLOTS: usize = DIRECT_SLOTS;
    pub const DIRECT_SLOT_BYTES: usize = DIRECT_SLOT_BYTES;
    pub const SLOT_BYTES: usize = SLOT_BYTES;

    /// Connects RDMA lanes over pinned memory and spawns proxy threads.
    pub fn connect(
        rank: u32,
        ranks: u32,
        fabric: &Fabric,
        boot: &mut dyn Transport,
        pinning: Option<Arc<dyn Pinning>>,
    ) -> Result<Self, Error> {
        if ranks < 2 || ranks as usize > MAX_RANKS || rank >= ranks {
            let what = format!("arx rank {rank} of {ranks} (supports 2..={MAX_RANKS})");
            return Err(Error::Fit(what));
        }
        let pin = pinning
            .as_ref()
            .ok_or_else(|| Error::Fit("arx needs GPU pinned memory".into()))?;
        let send_total = 2 * SEND_BYTES + DIRECT_SLOTS * DIRECT_SLOT_BYTES;
        let sizes = [send_total, 2 * ranks as usize * SLOT_BYTES, 4096, 4096];
        let engine =
            Engine::connect_regions(rank, ranks, fabric, SLOT_BYTES, &sizes, Some(pin), boot)?;
        let dev = |i: usize| {
            engine.regions[i]
                .device()
                .ok_or_else(|| Error::Fit(format!("arx region {i} has no device address")))
        };
        let mem = ArxMem {
            send: dev(0)?,
            recv: dev(1)?,
            flag: dev(2)?,
            ctl: dev(3)?,
            rank,
            ranks,
            lanes: engine.lanes as u32,
            mesh: engine.wiring.relay.is_none(),
        };
        let ctl = engine.regions[3].base as *const AtomicU64;
        let fault = Arc::new(Mutex::new(None));
        let mut link = Self {
            mem,
            ctl,
            fault: Arc::clone(&fault),
            threads: Vec::new(),
            _shared: None,
        };
        match LaneEngine::split(engine) {
            Ok((workers, shared)) => {
                link._shared = Some(shared);
                let count = workers.len();
                let sync = Arc::new(LaneSync::new(count, fault));
                let ready = Arc::new(AtomicUsize::new(0));
                for worker in workers {
                    let lane = worker.lane();
                    let sync_tx = Arc::clone(&sync);
                    let ready_tx = Arc::clone(&ready);
                    let handle = thread::Builder::new()
                        .name(format!("arx-proxy-{rank}-l{lane}"))
                        .spawn(move || run_lane_proxy(worker, sync_tx, ready_tx))?;
                    link.threads.push(handle);
                }
                while ready.load(Ordering::Acquire) < count {
                    thread::yield_now();
                }
            }
            Err(engine) => {
                let ready = Arc::new(AtomicBool::new(false));
                let ready_tx = Arc::clone(&ready);
                let handle = thread::Builder::new()
                    .name(format!("arx-proxy-{rank}"))
                    .spawn(move || run_proxy(*engine, fault, ready_tx))?;
                link.threads.push(handle);
                while !ready.load(Ordering::Acquire) {
                    thread::yield_now();
                }
            }
        }
        Ok(link)
    }

    pub fn mem(&self) -> ArxMem {
        self.mem
    }

    /// Returns any proxy or GPU wait error.
    pub fn check(&self) -> Result<(), Error> {
        let ctl = |i: usize| unsafe { &*self.ctl.add(i) };
        if ctl(CTL_ERR).load(Ordering::Acquire) != 0 {
            let msg = self
                .fault
                .lock()
                .ok()
                .and_then(|g| g.clone())
                .unwrap_or_else(|| "arx proxy stopped".into());
            return Err(Error::Link(msg));
        }
        let gpu = ctl(CTL_GPU_ERR).load(Ordering::Acquire);
        if gpu != 0 {
            let why = match gpu {
                1 => "saw proxy error",
                2 => "timed out waiting for peers",
                _ => "failed",
            };
            return Err(Error::Link(format!("arx rank {} GPU {why}", self.mem.rank)));
        }
        Ok(())
    }
}

impl Drop for ArxLink {
    fn drop(&mut self) {
        if !self.threads.is_empty() {
            let stop = unsafe { &*self.ctl.add(CTL_STOP) };
            stop.store(1, Ordering::Release);
            for thread in self.threads.drain(..) {
                let _ = thread.join();
            }
        }
    }
}

fn record_fault_ctl(rank: u32, ctl: &Region, fault: &Mutex<Option<String>>, err: Error) -> String {
    let msg = format!("arx rank {rank} proxy: {err}");
    if let Ok(mut slot) = fault.lock()
        && slot.is_none()
    {
        *slot = Some(msg.clone());
    }
    ctl.word(CTL_ERR).store(1, Ordering::Release);
    msg
}

fn record_fault(engine: &Engine, fault: &Mutex<Option<String>>, err: Error) -> String {
    record_fault_ctl(engine.rank, &engine.regions[3], fault, err)
}

fn direct_wr_id(qp_idx: usize, seq: u64) -> u64 {
    DIRECT_WR_TAG | ((qp_idx as u64) << DIRECT_QP_SHIFT) | (seq & DIRECT_SEQ_MASK)
}

fn valid_direct(slice: usize, lo: usize, len: usize) -> bool {
    let off = slice.checked_sub(2 * SEND_BYTES);
    lo == 0
        && off.is_some_and(|o| {
            o.is_multiple_of(DIRECT_SLOT_BYTES) && o / DIRECT_SLOT_BYTES < DIRECT_SLOTS
        })
        && len <= DIRECT_SLOT_BYTES
}

fn retire_tag(inflight: &mut VecDeque<(u64, u128)>, id: u64) {
    if (id & DIRECT_WR_TAG) == 0 {
        return;
    }
    let qp_idx = ((id >> DIRECT_QP_SHIFT) & 0x7F) as u32;
    let seq = id & DIRECT_SEQ_MASK;
    if let Some((_, mask)) = inflight
        .iter_mut()
        .find(|(s, _)| (*s & DIRECT_SEQ_MASK) == seq)
    {
        *mask &= !(1u128 << qp_idx);
    }
}

fn clear_reset(inflight: &mut VecDeque<(u64, u128)>, reset: u128) {
    for (_, mask) in inflight.iter_mut() {
        *mask &= !reset;
    }
    inflight.retain(|&(_, mask)| mask != 0);
}

fn pop_acked(inflight: &mut VecDeque<(u64, u128)>) -> Option<u64> {
    let mut acked = None;
    while let Some(&(seq, mask)) = inflight.front() {
        if mask != 0 {
            break;
        }
        inflight.pop_front();
        acked = Some(seq);
    }
    acked
}

fn publish_acked(engine: &Engine, inflight: &mut VecDeque<(u64, u128)>) {
    if let Some(seq) = pop_acked(inflight) {
        engine.regions[3]
            .word(CTL_DIRECT_ACK)
            .store(seq, Ordering::Release);
    }
}

/// Cross-lane coordination for direct-stage acks and fault quiescing.
pub(crate) struct LaneSync {
    lanes: usize,
    lane_ack: Vec<AtomicU64>,
    single_tail_ring: AtomicU64,
    quiesced_lanes: AtomicUsize,
    fault: Arc<Mutex<Option<String>>>,
}

impl LaneSync {
    pub(crate) fn new(lanes: usize, fault: Arc<Mutex<Option<String>>>) -> Self {
        Self {
            lanes,
            lane_ack: (0..lanes).map(|_| AtomicU64::new(0)).collect(),
            single_tail_ring: AtomicU64::new(0),
            quiesced_lanes: AtomicUsize::new(0),
            fault,
        }
    }

    pub(crate) fn publish_ack_word(&self, ack_word: &AtomicU64, lane: usize, seq: u64) {
        self.lane_ack[lane].store(seq, Ordering::SeqCst);
        let min = self
            .lane_ack
            .iter()
            .map(|a| a.load(Ordering::SeqCst))
            .min()
            .unwrap_or(0);
        ack_word.fetch_max(min, Ordering::Release);
    }

    pub(crate) fn mark_quiesced_word(&self, quiesced_word: &AtomicU64) {
        if self.quiesced_lanes.fetch_add(1, Ordering::AcqRel) + 1 == self.lanes {
            quiesced_word.store(1, Ordering::Release);
        }
    }
}

fn wait_stop(
    engine: &mut Engine,
    inflight: &mut VecDeque<(u64, u128)>,
    fault: Option<(&Mutex<Option<String>>, Error)>,
) {
    let (all_ok, reset) = engine.quiesce();
    clear_reset(inflight, reset);
    let mut log_msg = fault.map(|(slot, err)| record_fault(engine, slot, err));
    let mut quiesced = all_ok || inflight.is_empty();
    if quiesced {
        engine.regions[3]
            .word(CTL_QUIESCED)
            .store(1, Ordering::Release);
        if let Some(msg) = log_msg.take() {
            let _ = writeln!(std::io::stderr(), "{msg}");
        }
    }
    let started = std::time::Instant::now();
    while engine.regions[3].word(CTL_STOP).load(Ordering::Acquire) == 0 {
        if !quiesced {
            engine.poll_drain(|id| retire_tag(inflight, id));
            publish_acked(engine, inflight);
            let (ok, r) = engine.quiesce();
            clear_reset(inflight, r);
            if ok || inflight.is_empty() || started.elapsed() >= std::time::Duration::from_secs(10)
            {
                quiesced = true;
                engine.regions[3]
                    .word(CTL_QUIESCED)
                    .store(1, Ordering::Release);
                if let Some(msg) = log_msg.take() {
                    let _ = writeln!(std::io::stderr(), "{msg}");
                }
            }
        }
        thread::sleep(std::time::Duration::from_millis(1));
    }
    if let Some(msg) = log_msg {
        let _ = writeln!(std::io::stderr(), "{msg}");
    }
}

fn run_proxy(mut engine: Engine, fault: Arc<Mutex<Option<String>>>, ready: Arc<AtomicBool>) {
    let _pin = pin_cpu::isolate_current_thread();
    ready.store(true, Ordering::Release);
    let mut direct_inflight: VecDeque<(u64, u128)> = VecDeque::with_capacity(8);
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        proxy_loop(&mut engine, Spinning::default(), &mut direct_inflight)
    }));
    match res {
        Ok(Ok(())) => {}
        Ok(Err(err)) => wait_stop(&mut engine, &mut direct_inflight, Some((&fault, err))),
        Err(_) => wait_stop(
            &mut engine,
            &mut direct_inflight,
            Some((&fault, Error::Link("arx proxy panicked".into()))),
        ),
    }
}

fn flag_val(seq: u64, piece: u64) -> u64 {
    seq * FLAG_STRIDE + piece + 1
}

#[derive(Clone, Copy)]
struct RelayWork {
    seq: u64,
    piece: u64,
    lo: usize,
    hi: usize,
    scatter: bool,
    single: bool,
}

struct RingHop {
    op: u64,
    flag: u64,
    par: usize,
    slice: usize,
    lo: usize,
    len: usize,
    slot: usize,
}

fn post_ring_rs(
    engine: &mut Engine,
    hop: RingHop,
    (from, to): (usize, usize),
) -> Result<(), Error> {
    let RingHop {
        op,
        flag,
        par,
        slice,
        lo,
        len,
        slot,
    } = hop;
    let rank = engine.rank;
    let (pair_ch, cross_ch) = if rank.is_multiple_of(2) {
        (to, from)
    } else {
        (from, to)
    };
    let pair_peer = engine.wiring.channels[pair_ch].peer;
    let cross_peer = engine.wiring.channels[cross_ch].peer;
    if op == MODE_RS_RING_HOP1 {
        let opp = ((rank + 2) % engine.ranks) as usize;
        let opp_src = opp * slice + lo;
        return engine.post(
            pair_ch,
            (0, par * SEND_BYTES + opp_src),
            len,
            engine.slot(par, pair_peer) + lo,
            pair_peer,
            flag,
        );
    }
    let cross_src = cross_peer as usize * slice + lo;
    let pair_src = pair_peer as usize * slice + lo;
    engine.post(
        cross_ch,
        (0, par * SEND_BYTES + cross_src),
        len,
        slot,
        rank,
        flag,
    )?;
    engine.post(
        pair_ch,
        (0, par * SEND_BYTES + pair_src),
        len,
        slot,
        rank,
        flag,
    )
}

/// Returns the 8-byte-aligned inline tail offset for `len`.
pub(crate) fn tail_offset(len: usize) -> usize {
    (len + 7) & !7
}

/// Assigns a balanced RDMA lane for single-lane traffic.
pub fn single_lane_for(rank: usize, peer: usize, ranks: usize, lanes: usize) -> usize {
    if lanes <= 1 || ranks < 2 {
        return 0;
    }
    let dist = (peer + ranks - rank) % ranks;
    let full = ((ranks - 1) / lanes) * lanes;
    if dist <= full {
        return (dist - 1) % lanes;
    }
    let rem = dist - full - 1;
    let off = rem + usize::from(lanes.is_multiple_of(2) && rem >= lanes / 2);
    (rank + lanes - (off % lanes)) % lanes
}

/// Picks the relay lane distinct from own send to `next`.
pub(crate) fn single_relay_lane(rank: usize, next: usize, ranks: usize, lanes: usize) -> usize {
    if lanes <= 1 {
        return 0;
    }
    (single_lane_for(rank, next, ranks, lanes) + 1) % lanes
}

fn drain_direct(engine: &Engine, inflight: &mut VecDeque<(u64, u128)>) -> Result<(), Error> {
    let res = engine.poll_with(|id| retire_tag(inflight, id));
    if res.is_ok() {
        publish_acked(engine, inflight);
    }
    res
}

fn post_work(
    engine: &mut Engine,
    sends: &[usize],
    base: usize,
    poll: bool,
    inflight: &mut VecDeque<(u64, u128)>,
) -> Result<Option<RelayWork>, Error> {
    let w = |i: usize| engine.regions[3].word(base + i).load(Ordering::Relaxed);
    let op = w(0);
    let seq = w(1);
    let piece = w(2);
    let slice = w(3) as usize;
    let lo = w(4) as usize;
    let hi = w(5) as usize;
    let par = (seq & 1) as usize;
    let len = hi.saturating_sub(lo);
    let rank = engine.rank;
    let slot = engine.slot(par, rank) + lo;
    let flag = flag_val(seq, piece);
    if matches!(op, MODE_RS_RING_HOP1 | MODE_RS_RING_HOP2)
        && let Some(relay) = engine.wiring.relay
    {
        let hop = RingHop {
            op,
            flag,
            par,
            slice,
            lo,
            len,
            slot,
        };
        post_ring_rs(engine, hop, relay)?;
        if poll {
            drain_direct(engine, inflight)?;
        }
        return Ok(None);
    }
    let direct = op == MODE_DIRECT_FULL;
    let single = op == MODE_FULL_SINGLE;
    if direct && !valid_direct(slice, lo, len) {
        return Err(Error::Link("arx direct send offset out of bounds".into()));
    }
    let send_base = if direct { slice } else { par * SEND_BYTES + lo };
    let tail_off = tail_offset(len);
    if single {
        engine.regions[0]
            .word((send_base + tail_off) / 8)
            .store(flag ^ TAIL_TAG, Ordering::Release);
    }
    let scatter = op == MODE_SCATTER_PIECE;
    if scatter && let Some((from, to)) = engine.wiring.relay {
        // Balance ring links: even clockwise, odd counter-clockwise.
        let hop = if rank.is_multiple_of(2) { to } else { from };
        let via = engine.wiring.channels[hop].peer;
        let opp = (rank + 2) % engine.ranks;
        let src = opp as usize * slice + lo;
        engine.post(
            hop,
            (0, par * SEND_BYTES + src),
            len,
            engine.slot(par, via) + lo,
            via,
            flag,
        )?;
    }
    if direct {
        inflight.push_back((seq, 0));
    }
    for &c in sends {
        let peer = engine.wiring.channels[c].peer as usize;
        if single {
            let lane = single_lane_for(rank as usize, peer, engine.ranks as usize, engine.lanes);
            engine.post_lane_raw(c, lane, (0, send_base), tail_off + 8, slot)?;
        } else if direct {
            match engine.post_direct(c, (0, send_base), len, slot, rank, flag, |q| {
                direct_wr_id(q, seq)
            }) {
                Ok(m) => {
                    if let Some((_, mask)) = inflight.back_mut() {
                        *mask |= m;
                    }
                }
                Err((m, err)) => {
                    if let Some((_, mask)) = inflight.back_mut() {
                        *mask |= m;
                        if *mask == 0 {
                            inflight.pop_back();
                        }
                    }
                    return Err(err);
                }
            }
        } else {
            let src = match scatter {
                true => par * SEND_BYTES + peer * slice + lo,
                false => send_base,
            };
            engine.post(c, (0, src), len, slot, rank, flag)?;
        }
    }
    if direct && inflight.back().is_some_and(|&(_, mask)| mask == 0) {
        inflight.pop_back();
        engine.regions[3]
            .word(CTL_DIRECT_ACK)
            .store(seq, Ordering::Release);
    }
    if poll || !inflight.is_empty() {
        drain_direct(engine, inflight)?;
    }
    Ok(Some(RelayWork {
        seq,
        piece,
        lo,
        hi,
        scatter,
        single,
    }))
}

fn proxy_loop(
    engine: &mut Engine,
    mut pace: impl Pace,
    direct_inflight: &mut VecDeque<(u64, u128)>,
) -> Result<(), Error> {
    let mut ring_done = 0u64;
    let mut pending: VecDeque<RelayWork> = VecDeque::with_capacity(32);
    let sends = engine.wiring.sends.clone();
    let relay = engine.wiring.relay;
    while engine.regions[3].word(CTL_STOP).load(Ordering::Acquire) == 0 {
        if engine.regions[3].word(CTL_GPU_ERR).load(Ordering::Acquire) != 0 {
            wait_stop(engine, direct_inflight, None);
            return Ok(());
        }
        if !direct_inflight.is_empty() {
            drain_direct(engine, direct_inflight)?;
        }
        if let Some((from, to)) = relay {
            let prev = engine.wiring.channels[from].peer;
            let next = engine.wiring.channels[to].peer;
            let rank = engine.rank;
            while let Some(&item) = pending.front() {
                let par = (item.seq & 1) as usize;
                let flag = flag_val(item.seq, item.piece);
                let (src_peer, out_ch, dst_peer) = match item.scatter {
                    true if rank.is_multiple_of(2) => (rank, from, next),
                    true => (rank, to, prev),
                    false => (prev, to, prev),
                };
                let len = item.hi.saturating_sub(item.lo);
                let tail_off = tail_offset(len);
                let src_slot = engine.slot(par, src_peer) + item.lo;
                let ready = if item.single {
                    engine.regions[1]
                        .word((src_slot + tail_off) / 8)
                        .load(Ordering::Acquire)
                        == flag ^ TAIL_TAG
                } else {
                    engine.arrived(src_peer, flag)
                };
                if !ready {
                    break;
                }
                pending.pop_front();
                let dst_slot = engine.slot(par, dst_peer) + item.lo;
                if item.single {
                    let lane = single_relay_lane(
                        rank as usize,
                        next as usize,
                        engine.ranks as usize,
                        engine.lanes,
                    );
                    engine.post_lane_raw(out_ch, lane, (1, src_slot), tail_off + 8, dst_slot)?;
                } else {
                    engine.post(out_ch, (1, src_slot), len, dst_slot, dst_peer, flag)?;
                }
                pace.worked();
            }
        }
        let ring_base = CTL_RING + (ring_done as usize % RING_CAP) * WORK_WORDS;
        let tag = engine.regions[3]
            .word(ring_base + WORK_WORDS - 1)
            .load(Ordering::Acquire);
        if tag == ring_done + 1 {
            pace.worked();
            ring_done += 1;
            if let Some(item) = post_work(
                engine,
                &sends,
                ring_base,
                ring_done.is_multiple_of(16),
                direct_inflight,
            )? && relay.is_some()
            {
                pending.push_back(item);
            }
            continue;
        }
        let busy = (relay.is_some() && !pending.is_empty()) || !direct_inflight.is_empty();
        match pace.idle(busy) {
            Step::Spin => std::hint::spin_loop(),
            Step::Poll => drain_direct(engine, direct_inflight)?,
            Step::Nap(nap) => {
                drain_direct(engine, direct_inflight)?;
                thread::sleep(nap);
            }
        }
    }
    Ok(())
}

fn drain_direct_lane(
    worker: &LaneEngine,
    sync: &LaneSync,
    inflight: &mut VecDeque<(u64, u128)>,
) -> Result<(), Error> {
    let res = worker.poll_with(|id| retire_tag(inflight, id));
    if res.is_ok()
        && let Some(seq) = pop_acked(inflight)
    {
        sync.publish_ack_word(worker.region(3).word(CTL_DIRECT_ACK), worker.lane(), seq);
    }
    res
}

fn wait_stop_lane(
    worker: &mut LaneEngine,
    sync: &LaneSync,
    inflight: &mut VecDeque<(u64, u128)>,
    fault: Option<Error>,
) {
    let (all_ok, reset) = worker.quiesce();
    clear_reset(inflight, reset);
    let mut log_msg =
        fault.map(|err| record_fault_ctl(worker.rank(), worker.region(3), &sync.fault, err));
    let mut quiesced = all_ok || inflight.is_empty();
    if quiesced {
        sync.mark_quiesced_word(worker.region(3).word(CTL_QUIESCED));
        if let Some(msg) = log_msg.take() {
            let _ = writeln!(std::io::stderr(), "{msg}");
        }
    }
    let started = std::time::Instant::now();
    while worker.region(3).word(CTL_STOP).load(Ordering::Acquire) == 0 {
        if !quiesced {
            worker.poll_drain(|id| retire_tag(inflight, id));
            if let Some(seq) = pop_acked(inflight) {
                sync.publish_ack_word(worker.region(3).word(CTL_DIRECT_ACK), worker.lane(), seq);
            }
            let (ok, r) = worker.quiesce();
            clear_reset(inflight, r);
            if ok || inflight.is_empty() || started.elapsed() >= std::time::Duration::from_secs(10)
            {
                quiesced = true;
                sync.mark_quiesced_word(worker.region(3).word(CTL_QUIESCED));
                if let Some(msg) = log_msg.take() {
                    let _ = writeln!(std::io::stderr(), "{msg}");
                }
            }
        }
        thread::sleep(std::time::Duration::from_millis(1));
    }
    if let Some(msg) = log_msg {
        let _ = writeln!(std::io::stderr(), "{msg}");
    }
}

#[allow(clippy::too_many_arguments)]
fn post_work_lane(
    worker: &mut LaneEngine,
    sends: &[usize],
    single_sends: &[usize],
    base: usize,
    ring_done: u64,
    poll: bool,
    sync: &LaneSync,
    inflight: &mut VecDeque<(u64, u128)>,
) -> Result<(), Error> {
    let w = |i: usize| worker.region(3).word(base + i).load(Ordering::Relaxed);
    let (op, seq, piece) = (w(0), w(1), w(2));
    let (slice, lo, hi) = (w(3) as usize, w(4) as usize, w(5) as usize);
    let par = (seq & 1) as usize;
    let len = hi.saturating_sub(lo);
    let rank = worker.rank();
    let slot = worker.slot(par, rank) + lo;
    let flag = flag_val(seq, piece);
    let direct = op == MODE_DIRECT_FULL;
    let single = op == MODE_FULL_SINGLE;
    if direct && !valid_direct(slice, lo, len) {
        return Err(Error::Link("arx direct send offset out of bounds".into()));
    }
    let send_base = if direct { slice } else { par * SEND_BYTES + lo };
    if single {
        let tail_off = tail_offset(len);
        if worker.lane() == 0 {
            worker
                .region(0)
                .word((send_base + tail_off) / 8)
                .store(flag ^ TAIL_TAG, Ordering::Release);
            sync.single_tail_ring.store(ring_done, Ordering::Release);
        } else {
            let ctl = worker.region(3);
            while sync.single_tail_ring.load(Ordering::Acquire) < ring_done {
                if ctl.word(CTL_STOP).load(Ordering::Acquire) != 0
                    || ctl.word(CTL_ERR).load(Ordering::Acquire) != 0
                    || ctl.word(CTL_GPU_ERR).load(Ordering::Acquire) != 0
                {
                    return Ok(());
                }
                std::hint::spin_loop();
            }
        }
        for &c in single_sends {
            worker.post_raw(c, (0, send_base), tail_off + 8, slot)?;
        }
    } else if direct {
        inflight.push_back((seq, 0));
        for &c in sends {
            match worker.post_direct(c, (0, send_base), len, slot, rank, flag, |q| {
                direct_wr_id(q, seq)
            }) {
                Ok(m) => {
                    if let Some((_, mask)) = inflight.back_mut() {
                        *mask |= m;
                    }
                }
                Err((m, err)) => {
                    if let Some((_, mask)) = inflight.back_mut() {
                        *mask |= m;
                        if *mask == 0 {
                            inflight.pop_back();
                        }
                    }
                    return Err(err);
                }
            }
        }
        if inflight.back().is_some_and(|&(_, mask)| mask == 0) {
            inflight.pop_back();
            sync.publish_ack_word(worker.region(3).word(CTL_DIRECT_ACK), worker.lane(), seq);
        }
    } else {
        let scatter = op == MODE_SCATTER_PIECE;
        for &c in sends {
            let peer = worker.channel_peer(c) as usize;
            let src = match scatter {
                true => par * SEND_BYTES + peer * slice + lo,
                false => send_base,
            };
            worker.post(c, (0, src), len, slot, rank, flag)?;
        }
    }
    if poll || !inflight.is_empty() {
        drain_direct_lane(worker, sync, inflight)?;
    }
    Ok(())
}

fn lane_proxy_loop(
    worker: &mut LaneEngine,
    mut pace: impl Pace,
    sync: &LaneSync,
    direct_inflight: &mut VecDeque<(u64, u128)>,
) -> Result<(), Error> {
    let mut ring_done = 0u64;
    let sends = worker.sends().to_vec();
    let (rank, ranks, lanes, lane) = (
        worker.rank() as usize,
        worker.ranks() as usize,
        worker.lanes(),
        worker.lane(),
    );
    let single_sends: Vec<usize> = sends
        .iter()
        .copied()
        .filter(|&c| single_lane_for(rank, worker.channel_peer(c) as usize, ranks, lanes) == lane)
        .collect();
    while worker.region(3).word(CTL_STOP).load(Ordering::Acquire) == 0 {
        if worker.region(3).word(CTL_GPU_ERR).load(Ordering::Acquire) != 0
            || worker.region(3).word(CTL_ERR).load(Ordering::Acquire) != 0
        {
            wait_stop_lane(worker, sync, direct_inflight, None);
            return Ok(());
        }
        if !direct_inflight.is_empty() {
            drain_direct_lane(worker, sync, direct_inflight)?;
        }
        let ring_base = CTL_RING + (ring_done as usize % RING_CAP) * WORK_WORDS;
        let tag = worker
            .region(3)
            .word(ring_base + WORK_WORDS - 1)
            .load(Ordering::Acquire);
        if tag == ring_done + 1 {
            pace.worked();
            ring_done += 1;
            post_work_lane(
                worker,
                &sends,
                &single_sends,
                ring_base,
                ring_done,
                ring_done.is_multiple_of(16),
                sync,
                direct_inflight,
            )?;
            continue;
        }
        let busy = !direct_inflight.is_empty();
        match pace.idle(busy) {
            Step::Spin => std::hint::spin_loop(),
            Step::Poll => drain_direct_lane(worker, sync, direct_inflight)?,
            Step::Nap(nap) => {
                drain_direct_lane(worker, sync, direct_inflight)?;
                thread::sleep(nap);
            }
        }
    }
    Ok(())
}

fn run_lane_proxy(mut worker: LaneEngine, sync: Arc<LaneSync>, ready: Arc<AtomicUsize>) {
    let _pin = pin_cpu::isolate_current_thread();
    ready.fetch_add(1, Ordering::Release);
    let mut direct_inflight: VecDeque<(u64, u128)> = VecDeque::with_capacity(8);
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        lane_proxy_loop(
            &mut worker,
            Spinning::default(),
            &sync,
            &mut direct_inflight,
        )
    }));
    match res {
        Ok(Ok(())) => {}
        Ok(Err(err)) => wait_stop_lane(&mut worker, &sync, &mut direct_inflight, Some(err)),
        Err(_) => wait_stop_lane(
            &mut worker,
            &sync,
            &mut direct_inflight,
            Some(Error::Link("arx proxy panicked".into())),
        ),
    }
}
