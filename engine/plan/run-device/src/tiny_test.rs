//! Mock GPU device for the device runner tests.

use crate::testing::host;
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard};
use tessera_engine_comm::{Error as CommError, Transport};
use tessera_engine_settings::{Backend, Memory, Settings};
use tessera_gpukit::device::{Caches, Device, KernelStats, cached_context};
use tessera_gpukit::launch::{Bound, KernelArgs, Launch};
use tessera_gpukit::{Error as GpuError, Limits, Platform};
use tessera_lower::{KeptInfo, KernelRef, Launching, Plan, Slot, Step};
use tessera_mem::DType;
use tessera_run::{Error as RunError, Rank, Run, Sum, marks};

#[derive(Clone, Copy)]
struct HandOp(u64, u64, u64, usize, bool);
#[derive(Clone, Copy)]
struct StampOp(u64, u64, usize, u32);
type GraphOps = (Vec<u64>, Vec<HandOp>, Vec<StampOp>, Vec<(u64, u64, usize)>);
#[derive(Default)]
pub struct MockState {
    pub events: Vec<String>,
    pub fail_capture: bool,
    pub capture_msg: Option<String>,
    pub fail_finish: usize,
    pub peer_fault_before_finish: usize,
    pub drain_failures: u64,
    pub grid_running: bool,
    pub attr_calls: Vec<(u32, u32)>,
    pub compiled: Vec<(String, Vec<String>, bool)>,
    pub launched: Vec<(u32, u32, u32, u32)>,
    recording: Option<GraphOps>,
    pub defer_replays: bool,
    pending_replays: Vec<GraphOps>,
    pub last_replayed: Vec<u64>,
    pub last_chunks: Option<(usize, usize)>,
    pub mem: HashMap<u64, Vec<u8>>,
    pub pinned: HashSet<u64>,
    pub globals: HashMap<u64, u64>,
    pub next_ptr: u64,
    pub modules: HashSet<u64>,
    pub next_mod: u64,
    pub allocs: usize,
    pub frees: usize,
    pub downloads: usize,
    pub uploads: usize,
    pub queued_uploads: usize,
    pub drop_q: bool,
    pub fail_upload: usize,
    pub fail_queue: usize,
    pub d2d_copies: usize,
    pub unified: bool,
    pub mapped: bool,
    pub compiles: usize,
    pub captures: usize,
    pub replays: usize,
    pub hand_job: u64,
    pub stamp_clock: u64,
    pub fixed_stats: Option<(u32, u32, u32)>,
    pub use_stamps: bool,
    pub gated: bool,
    pub clock_us: f64,
    pub stamps: Vec<f64>,
    pub marked_launches: usize,
    /// Queue mode: lanes, tickets and in-flight reads, without graphs.
    pub lanes: bool,
    pub lane: u8,
    pub fail_launch: usize,
    pub fail_alloc: bool,
    pub local_queue: bool,
    pub queued: u64,
    pub finished: u64,
    pub in_flight: Vec<(u64, usize)>,
    pub observed: Vec<Vec<u8>>,
    pub l2: Vec<(u64, usize, usize)>,
    pub pins: usize,
    pub unpins: usize,
    pub peak_pins: usize,
}
#[derive(Clone)]
pub struct TinyDevice(pub Arc<Mutex<MockState>>);
pub struct TinyModule(Arc<Mutex<MockState>>, u64, Option<u64>);
impl Drop for TinyModule {
    fn drop(&mut self) {
        let mut s = self.0.lock().unwrap();
        assert!(!s.grid_running, "dropped module while grid ran");
        assert!(s.modules.remove(&self.1), "double module drop {}", self.1);
        if let Some(sym) = self.2 {
            s.globals.remove(&sym);
        }
        s.events.push(format!("drop_module:{}", self.1));
    }
}
#[derive(Clone)]
pub struct TinyKernel(Arc<TinyModule>);
pub struct TinyGraph(Arc<Mutex<MockState>>, GraphOps);
impl Drop for TinyGraph {
    fn drop(&mut self) {
        let mut s = self.0.lock().unwrap();
        assert!(!s.grid_running, "dropped graph while grid ran");
        let first = self.1.0.first().copied().unwrap_or(0);
        s.events.push(format!("drop_graph:{first:#x}"));
    }
}
fn span_at(mem: &HashMap<u64, Vec<u8>>, ptr: u64, len: usize) -> (u64, usize) {
    for (&base, buf) in mem {
        if ptr >= base && (ptr - base) as usize + len <= buf.len() {
            return (base, (ptr - base) as usize);
        }
    }
    panic!("outside live buffer at {ptr:#x} len {len}");
}
fn span_ref(mem: &HashMap<u64, Vec<u8>>, ptr: u64, len: usize) -> &[u8] {
    let (b, o) = span_at(mem, ptr, len);
    &mem[&b][o..o + len]
}
fn span_mut(mem: &mut HashMap<u64, Vec<u8>>, ptr: u64, len: usize) -> &mut [u8] {
    let (b, o) = span_at(mem, ptr, len);
    &mut mem.get_mut(&b).unwrap()[o..o + len]
}
fn run_hand(mem: &mut HashMap<u64, Vec<u8>>, HandOp(job, from, to, len, gather): HandOp) {
    let seq = u64::from_le_bytes(span_ref(mem, job, 8).try_into().unwrap()) + 1;
    span_mut(mem, job, 8).copy_from_slice(&seq.to_le_bytes());
    if len == 0 {
        return;
    }
    let src = span_ref(mem, from, len * 4).to_vec();
    let out = if gather {
        [src.as_slice(), &src].concat()
    } else {
        let f = |&c| (f32::from_le_bytes(c) * 2.0).to_le_bytes();
        src.as_chunks::<4>().0.iter().flat_map(f).collect()
    };
    span_mut(mem, to, out.len()).copy_from_slice(&out);
}
fn run_stamp(m: &mut HashMap<u64, Vec<u8>>, clk: &mut u64, StampOp(st, ac, s, md): StampOp) {
    *clk += 1_000;
    let now = *clk;
    let rd = |m: &HashMap<u64, Vec<u8>>, p, i| {
        u64::from_ne_bytes(span_ref(m, p + (i * 8) as u64, 8).try_into().unwrap())
    };
    let wr = |m: &mut HashMap<u64, Vec<u8>>, p, i, v: u64| {
        span_mut(m, p + (i * 8) as u64, 8).copy_from_slice(&v.to_ne_bytes());
    };
    let add = |m: &mut HashMap<u64, Vec<u8>>, i, f| {
        wr(m, ac, i, rd(m, ac, i) + now.wrapping_sub(rd(m, st, f)));
    };
    match md {
        0 => (wr(m, st, 0, now), wr(m, st, s, now)),
        1 => (add(m, s, 0), wr(m, st, 0, now)),
        2 | 4 => (add(m, s, s), ()),
        3 => (wr(m, st, s, now), ()),
        5 => (add(m, s, 0), add(m, s + 1, s + 1)),
        _ => ((), ()),
    };
}
impl MockState {
    fn track(&mut self, ptr: u64, len: usize) {
        if self.lanes {
            self.in_flight.push((ptr, len));
        }
    }
    fn write_marks(&mut self, sym: u64) {
        self.marked_launches += 1;
        let Some(&ledger) = self.globals.get(&sym).filter(|&&p| p != 0) else {
            return;
        };
        span_mut(&mut self.mem, ledger, 4).copy_from_slice(&3u32.to_ne_bytes());
        let bytes: Vec<u8> = [10u64, 1000, 20, 4000, 35, 9000]
            .into_iter()
            .flat_map(u64::to_ne_bytes)
            .collect();
        span_mut(&mut self.mem, ledger + marks::COUNTS as u64, bytes.len()).copy_from_slice(&bytes);
    }
    fn replay_ops(&mut self, (ptrs, hands, stamps, uploads): &GraphOps) {
        for &p in ptrs {
            let live = self
                .mem
                .iter()
                .any(|(&b, m)| (b..b + m.len() as u64).contains(&p));
            assert!(live, "replayed stale pointer {p:#x}");
        }
        hands.iter().for_each(|&op| run_hand(&mut self.mem, op));
        for &op in stamps {
            run_stamp(&mut self.mem, &mut self.stamp_clock, op);
        }
        for &(dst, src, len) in uploads {
            let bytes = span_ref(&self.mem, src, len).to_vec();
            span_mut(&mut self.mem, dst, len).copy_from_slice(&bytes);
            self.observed.push(bytes);
        }
        self.replays += 1;
        self.last_replayed = ptrs.clone();
    }
}
impl TinyDevice {
    pub fn state(&self) -> MutexGuard<'_, MockState> {
        self.0.lock().unwrap()
    }
    pub fn reset(&self) {
        let mut s = self.state();
        *s = MockState {
            mem: std::mem::take(&mut s.mem),
            pinned: std::mem::take(&mut s.pinned),
            globals: std::mem::take(&mut s.globals),
            modules: std::mem::take(&mut s.modules),
            next_ptr: s.next_ptr,
            next_mod: s.next_mod,
            ..MockState::default()
        };
    }
    pub fn counts(&self) -> (usize, usize, usize, usize, usize) {
        let s = self.state();
        (s.allocs, s.frees, s.compiles, s.captures, s.replays)
    }
}
impl Launch for TinyDevice {
    type Kernel = TinyKernel;
    fn launch(
        &self,
        kernel: &TinyKernel,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared: u32,
        args: &mut KernelArgs,
    ) -> Result<(), GpuError> {
        let mut s = self.state();
        assert!(s.modules.contains(&kernel.0.1), "launched unloaded module");
        s.launched.push((grid.0, grid.1, block.0, shared));
        if s.lanes {
            let lane = s.lane;
            s.events.push(format!("launch:{lane}"));
        }
        if s.launched.len() == s.fail_launch {
            return Err(GpuError::Cuda("injected launch failure".into()));
        }
        let (mut ptrs, mut vals) = (Vec::new(), Vec::new());
        for b in args.bound() {
            match b {
                Bound::Pointer(p) => ptrs.push(p),
                Bound::Bytes(bs) if bs.len() == 4 => {
                    vals.push(u32::from_le_bytes(bs.try_into().unwrap()))
                }
                Bound::Bytes(_) => {}
            }
        }
        for &p in &ptrs {
            if s.pinned.contains(&p) && s.mem[&p].len() >= 4 {
                s.track(p, 4);
            }
        }
        let hand = (s.hand_job != 0 && ptrs.first() == Some(&s.hand_job) && ptrs.len() == 3)
            .then(|| HandOp(ptrs[0], ptrs[1], ptrs[2], vals[0] as usize, vals[1] != 0));
        let stamp = (ptrs.len() == 2 && vals.len() == 2 && ptrs[0] != s.hand_job)
            .then(|| StampOp(ptrs[0], ptrs[1], vals[0] as usize, vals[1]));
        if let Some((rec_ptrs, rec_hands, rec_stamps, _)) = &mut s.recording {
            rec_ptrs.extend_from_slice(&ptrs);
            rec_hands.extend(hand);
            rec_stamps.extend(stamp);
        } else if let Some(op) = hand {
            run_hand(&mut s.mem, op);
        } else if let Some(op) = stamp {
            let st = &mut *s;
            run_stamp(&mut st.mem, &mut st.stamp_clock, op);
        } else if let Some(sym) = kernel.0.2 {
            s.clock_us += 25.0;
            s.write_marks(sym);
        } else {
            s.clock_us += 10.0;
        }
        Ok(())
    }
}
impl Device for TinyDevice {
    type Kernel = TinyKernel;
    type Graph = TinyGraph;
    const BACKEND: Backend = Backend::Cuda;
    fn compile(&self, source: &str, entry: &str) -> Result<TinyKernel, GpuError> {
        self.compile_with(source, entry, &[])
    }
    fn compile_with(&self, src: &str, entry: &str, flags: &[&str]) -> Result<TinyKernel, GpuError> {
        let mut s = self.state();
        assert!(!s.grid_running, "compile while grid ran");
        s.compiles += 1;
        s.next_mod += 1;
        let id = s.next_mod;
        s.modules.insert(id);
        let marked = src.starts_with(marks::ON) && entry != "tessera_stamp";
        let owned = flags.iter().map(|f| (*f).to_string()).collect();
        s.compiled.push((entry.to_string(), owned, marked));
        let sym = marked.then(|| {
            let at = 0xF000_0000 + id * 8;
            s.globals.insert(at, 0);
            at
        });
        Ok(TinyKernel(Arc::new(TinyModule(self.0.clone(), id, sym))))
    }
    fn global(&self, kernel: &TinyKernel, name: &str) -> Result<Option<u64>, GpuError> {
        Ok((name == "tessera_marks").then_some(kernel.0.2).flatten())
    }
    fn resident(&self, _: &TinyKernel, threads: u32, shared: u32) -> Result<u32, GpuError> {
        let mut s = self.state();
        s.attr_calls.push((threads, shared));
        let d = (98_304 / 1024u32.saturating_add(shared).max(1)).clamp(1, 6);
        Ok(s.fixed_stats.map_or(d, |(_, _, cta)| cta))
    }
    fn stats(&self, _: &TinyKernel) -> Option<KernelStats> {
        let f = self.state().fixed_stats;
        let (regs, shared_bytes) = f.map_or((32, 1024), |(r, s, _)| (r, s));
        Some(KernelStats {
            regs,
            shared_bytes,
            local_bytes: 0,
            max_threads: 512,
        })
    }
    fn replay(&self, graph: &TinyGraph) -> Result<(), GpuError> {
        let mut s = self.state();
        if s.defer_replays {
            s.pending_replays.push(graph.1.clone());
        } else {
            s.replay_ops(&graph.1);
        }
        Ok(())
    }
    fn replay_chunks(&self, graph: &TinyGraph, chunks: (usize, usize)) -> Result<(), GpuError> {
        self.state().last_chunks = Some(chunks);
        self.replay(graph)
    }
    fn capturing(&self) -> bool {
        self.state().recording.is_some()
    }
    fn capture<E: From<GpuError>>(
        &self,
        f: impl FnOnce() -> Result<(), E>,
    ) -> Result<TinyGraph, E> {
        {
            let mut s = self.state();
            assert!(!s.grid_running, "capture while grid ran");
            if std::mem::take(&mut s.fail_capture) {
                s.events.push("capture_err".into());
                let msg = s.capture_msg.clone().unwrap_or("out of memory".into());
                return Err(GpuError::Cuda(msg).into());
            }
            s.recording = Some(Default::default());
        }
        let res = f();
        let mut s = self.state();
        let ops = s.recording.take().unwrap_or_default();
        res?;
        s.captures += 1;
        Ok(TinyGraph(self.0.clone(), ops))
    }
    fn alloc(&self, size: usize) -> Result<u64, GpuError> {
        let mut s = self.state();
        assert!(!s.grid_running, "alloc while grid ran");
        if std::mem::take(&mut s.fail_alloc) {
            return Err(GpuError::Cuda("out of memory".into()));
        }
        let ptr = s.next_ptr;
        s.next_ptr += (size.max(4096) as u64).next_multiple_of(4096) + 4096;
        s.mem.insert(ptr, vec![0u8; size.max(1)]);
        s.allocs += 1;
        s.events.push(format!("alloc:{ptr:#x}"));
        Ok(ptr)
    }
    fn free(&self, ptr: u64) {
        let mut s = self.state();
        assert!(!s.grid_running, "free while grid ran");
        assert!(s.mem.remove(&ptr).is_some(), "double free {ptr:#x}");
        s.frees += 1;
        s.events.push(format!("free:{ptr:#x}"));
    }
    fn pin(&self, size: usize) -> Result<(u64, u64), GpuError> {
        let mut buf = vec![0u8; size.max(1)];
        let ptr = buf.as_mut_ptr() as u64;
        let mut s = self.state();
        assert!(!s.grid_running, "pin while grid ran");
        s.mem.insert(ptr, buf);
        s.pinned.insert(ptr);
        s.pins += 1;
        s.peak_pins = s.peak_pins.max(s.pinned.len());
        Ok((ptr, ptr))
    }
    fn unpin(&self, ptr: u64) {
        let mut s = self.state();
        assert!(!s.grid_running, "unpin while grid ran");
        if s.pinned.remove(&ptr) {
            s.mem.remove(&ptr);
            s.unpins += 1;
        }
    }
    fn register(&self, host: *mut u8, _size: usize) -> Result<u64, GpuError> {
        Ok(host as u64)
    }
    fn upload(&self, ptr: u64, bytes: &[u8]) -> Result<(), GpuError> {
        let mut s = self.state();
        assert!(!s.gated, "upload while gated");
        s.uploads += 1;
        s.events.push(format!("upload:{ptr:#x}:{}", bytes.len()));
        if s.uploads == s.fail_upload {
            return Err(GpuError::Cuda("injected upload failure".into()));
        }
        if let Some(slot) = s.globals.get_mut(&ptr) {
            *slot = u64::from_ne_bytes(bytes.try_into().unwrap());
            return Ok(());
        }
        span_mut(&mut s.mem, ptr, bytes.len()).copy_from_slice(bytes);
        Ok(())
    }
    fn download(&self, ptr: u64, bytes: &mut [u8]) -> Result<(), GpuError> {
        let mut s = self.state();
        assert!(!s.gated, "download while gated");
        s.downloads += 1;
        if s.use_stamps {
            s.clock_us += 50.0;
        }
        bytes.copy_from_slice(span_ref(&s.mem, ptr, bytes.len()));
        Ok(())
    }
    fn copy_d2d(&self, dst: u64, src: u64, size: usize) -> Result<(), GpuError> {
        if size == 0 || dst == src {
            return Ok(());
        }
        let mut s = self.state();
        s.d2d_copies += 1;
        s.track(dst, size);
        let data = span_ref(&s.mem, src, size).to_vec();
        span_mut(&mut s.mem, dst, size).copy_from_slice(&data);
        Ok(())
    }
    fn unified(&self) -> bool {
        self.state().unified
    }
    fn mapped(&self, ptr: u64, size: usize) -> Option<std::ptr::NonNull<u8>> {
        let mut s = self.state();
        let b = s.mapped.then(|| s.mem.get_mut(&ptr)).flatten()?;
        let p = (size <= b.len()).then_some(b.as_mut_ptr())?;
        std::ptr::NonNull::new(p)
    }
    fn zero(&self, ptr: u64, len: usize) -> Result<(), GpuError> {
        let mut s = self.state();
        assert!(!s.gated, "zero while gated");
        assert!(!s.grid_running, "zero while grid ran");
        if s.use_stamps {
            s.clock_us += 2.0;
        }
        span_mut(&mut s.mem, ptr, len).fill(0);
        Ok(())
    }
    fn finish(&self) -> Result<Option<f64>, GpuError> {
        let mut s = self.state();
        assert!(!s.gated, "finish while gated");
        if s.fail_finish > 0 {
            s.fail_finish -= 1;
            s.drain_failures += 1;
            s.events.push("finish_err".into());
            return Err(GpuError::Cuda("finish failed".into()));
        }
        if s.peer_fault_before_finish > 0 {
            s.peer_fault_before_finish -= 1;
            s.drain_failures += 1;
        }
        for ops in std::mem::take(&mut s.pending_replays) {
            s.replay_ops(&ops);
        }
        s.events.push("finish_ok".into());
        for (ptr, len) in std::mem::take(&mut s.in_flight) {
            let obs = span_ref(&s.mem, ptr, len).to_vec();
            s.observed.push(obs);
        }
        s.finished = s.queued;
        Ok(None)
    }
    fn stamp(&self) -> Result<bool, GpuError> {
        let mut s = self.state();
        if s.use_stamps {
            let now = s.clock_us * 1e-6;
            s.stamps.push(now);
        }
        Ok(s.use_stamps)
    }
    fn stamps(&self) -> Result<Vec<f64>, GpuError> {
        let mut s = self.state();
        assert!(!s.gated, "stamps while gated");
        let pts = std::mem::take(&mut s.stamps);
        Ok(pts.windows(2).map(|w| w[1] - w[0]).collect())
    }
    fn gate(&self) -> Result<bool, GpuError> {
        let mut s = self.state();
        s.gated |= s.use_stamps;
        Ok(s.use_stamps)
    }
    fn release(&self) {
        self.state().gated = false;
    }
    fn graphs(&self) -> bool {
        !self.state().lanes
    }
    fn has_lanes(&self) -> bool {
        self.state().lanes
    }
    fn set_lane(&self, lane: u8) {
        let mut s = self.state();
        s.lane = lane;
        if s.lanes {
            s.events.push(format!("lane:{lane}"));
        }
    }
    fn active_lane(&self) -> u8 {
        self.state().lane
    }
    fn note_queued(&self) -> u64 {
        let mut s = self.state();
        if s.lanes {
            (s.queued += 1, s.queued).1
        } else {
            u64::MAX
        }
    }
    fn finished_ticket(&self) -> u64 {
        self.state().finished
    }
    fn drain_failures(&self) -> u64 {
        self.state().drain_failures
    }
    fn thread_local_queue(&self) -> bool {
        self.state().local_queue
    }
    fn queue_upload(&self, ptr: u64, pinned: &[u8]) -> Result<(), GpuError> {
        let mut s = self.state();
        assert!(!s.gated, "queue_upload while gated");
        s.queued_uploads += 1;
        s.events
            .push(format!("queue_upload:{ptr:#x}:{}", pinned.len()));
        if s.queued_uploads == s.fail_queue {
            return Err(GpuError::Cuda("injected queue failure".into()));
        }
        if let Some((_, _, _, uploads)) = &mut s.recording {
            uploads.push((ptr, pinned.as_ptr() as u64, pinned.len()));
            return Ok(());
        }
        s.track(pinned.as_ptr() as u64, pinned.len());
        if !s.drop_q {
            span_mut(&mut s.mem, ptr, pinned.len()).copy_from_slice(pinned);
        }
        Ok(())
    }
    fn with_l2_persist<T, E: From<GpuError>>(
        &self,
        l2: (u64, usize, usize),
        f: impl FnOnce() -> Result<T, E>,
    ) -> Result<T, E> {
        self.state().l2.push(l2);
        f()
    }
    fn platform(&self) -> Platform {
        Platform::assumed(Limits::assumed())
    }
    fn name(&self) -> String {
        "tiny".into()
    }
    fn caches() -> &'static Caches<Self> {
        static CACHE: Caches<TinyDevice> = Caches::new();
        &CACHE
    }
    fn error(msg: String) -> GpuError {
        GpuError::Cuda(msg)
    }
    fn open() -> Result<Self, GpuError> {
        let s = MockState {
            next_ptr: 0x10_0000,
            ..Default::default()
        };
        Ok(Self(Arc::new(Mutex::new(s))))
    }
}
#[derive(Default)]
pub struct SumLog {
    pub starts: usize,
    pub stops: usize,
    pub checks: usize,
    pub timed: bool,
}
pub struct MockSum {
    ctx: &'static TinyDevice,
    hand_kernel: TinyKernel,
    job: u64,
    capturable: bool,
    allow_gather: bool,
    running: bool,
    timed: bool,
    log: Arc<Mutex<SumLog>>,
    pub fail_pause: Arc<Mutex<VecDeque<bool>>>,
    pub check_finishes: bool,
    pub fail_check_finish: Arc<Mutex<bool>>,
}
impl MockSum {
    pub fn new(ctx: &'static TinyDevice, cap: bool, gath: bool) -> (Self, Arc<Mutex<SumLog>>, u64) {
        let (hand_kernel, job) = (ctx.compile("", "hand").unwrap(), ctx.alloc(64).unwrap());
        ctx.state().hand_job = job;
        let (log, fail_pause, fail_check_finish) = (Arc::default(), Arc::default(), Arc::default());
        let sum = Self {
            ctx,
            hand_kernel,
            job,
            capturable: cap,
            allow_gather: gath,
            running: false,
            timed: false,
            log: Arc::clone(&log),
            fail_pause,
            check_finishes: false,
            fail_check_finish,
        };
        (sum, log, job)
    }
    fn start(&mut self) {
        if !self.running {
            self.running = true;
            self.ctx.state().grid_running = true;
            self.log.lock().unwrap().starts += 1;
        }
    }
    fn stop(&mut self) {
        if std::mem::take(&mut self.running) {
            let _ = self.hand(self.job, self.job, 0, false);
            self.ctx.state().grid_running = false;
            self.log.lock().unwrap().stops += 1;
        }
    }
    fn hand(&self, from: u64, to: u64, len: usize, gather: bool) -> Result<(), RunError> {
        let mut a = KernelArgs::new();
        a.device_ptr(self.job).device_ptr(from).device_ptr(to);
        a.u32(len as u32).u32(u32::from(gather));
        self.ctx
            .launch(&self.hand_kernel, (1, 1, 1), (1, 1, 1), 0, &mut a)?;
        Ok(())
    }
}
impl Drop for MockSum {
    fn drop(&mut self) {
        self.stop();
    }
}
impl Sum for MockSum {
    fn sum(&mut self, from: u64, to: u64, len: usize, _: DType) -> Result<(), RunError> {
        if len == 0 || !self.ctx.capturing() {
            self.start();
        }
        if len > 0 {
            self.hand(from, to, len, false)?;
        }
        Ok(())
    }
    fn gather(&mut self, a: u64, b: u64, n: usize, _: usize, _: usize) -> Result<bool, RunError> {
        if !self.allow_gather {
            return Ok(false);
        }
        if !self.ctx.capturing() {
            self.start();
        }
        self.hand(a, b, n, true)?;
        Ok(true)
    }
    fn capturable(&self) -> bool {
        self.capturable
    }
    fn pause(&mut self) -> Result<(), RunError> {
        if self.fail_pause.lock().unwrap().pop_front() == Some(true) {
            self.ctx.state().events.push("pause_err".into());
            return Err(RunError::Grid("pause failed".into()));
        }
        self.stop();
        self.ctx.state().events.push("pause_ok".into());
        Ok(())
    }
    fn check(&mut self) -> Result<(), RunError> {
        self.log.lock().unwrap().checks += 1;
        if self.check_finishes {
            if std::mem::take(&mut *self.fail_check_finish.lock().unwrap()) {
                self.ctx.state().fail_finish = 1;
            }
            self.ctx.finish()?;
        }
        Ok(())
    }
    fn timing(&mut self, on: bool) {
        self.timed = on;
        self.log.lock().unwrap().timed = on;
    }
    fn spent(&mut self) -> Result<Option<[f64; 2]>, RunError> {
        Ok(self.timed.then_some([0.001, 0.002]))
    }
}
pub struct CountTransport(pub Arc<Mutex<usize>>);
impl Transport for CountTransport {
    fn rank(&self) -> u32 {
        0
    }
    fn ranks(&self) -> u32 {
        2
    }
    fn exchange(&mut self, mine: &[u8]) -> Result<Vec<Vec<u8>>, CommError> {
        *self.0.lock().unwrap() += 1;
        Ok(vec![mine.to_vec(), mine.to_vec()])
    }
}
pub fn step_of(lane: u8, kernel: KernelRef, reads: Vec<Slot>, write: Slot) -> Step {
    let mut s = Step::new(kernel, "test", reads, write);
    s.lane = lane;
    s
}
pub fn settings(kernels: Option<PathBuf>) -> Settings {
    let mut s = host();
    (s.memory, s.kernels) = (Memory::Off, kernels);
    s
}
pub fn held(r: &dyn Run, slot: Slot, at: usize) -> Vec<u8> {
    let mut out = vec![0u8; 256];
    r.held().download(slot, at, &mut out).unwrap();
    out
}
pub fn graphed(graphs: bool) -> Launching {
    Launching { graphs, pdl: false }
}
pub fn make_plan(buffers: Vec<usize>, steps: Vec<Step>) -> Plan {
    let mut p = Plan::default();
    (p.id, p.zones, p.buffers, p.steps) = (Plan::fresh(), vec![0; buffers.len()], buffers, steps);
    p
}
pub fn kept_info(slots: u32, context: u32, width: u32, page_rows: u32) -> KeptInfo {
    KeptInfo {
        slots,
        context,
        width,
        page_rows,
        interleaved: false,
        sparse: false,
        replicated: false,
    }
}
pub fn rank_on(
    plan: Plan,
    k: Option<PathBuf>,
    grid: Option<Box<dyn Sum>>,
) -> (Rank<CountTransport>, Arc<Mutex<usize>>) {
    let ex = Arc::new(Mutex::new(0));
    let r = crate::testing::rank::<TinyDevice, _>(plan, &settings(k), CountTransport(ex.clone()));
    let mut rk = r.unwrap().with_grid(grid).unwrap();
    rk.launching(graphed(true));
    (rk, ex)
}
pub fn open_runner_with(plan: Plan, graphs: bool, k: Option<PathBuf>) -> Box<dyn Run> {
    let mut r = crate::testing::device::<TinyDevice>(plan, &settings(k)).unwrap();
    r.launching(graphed(graphs));
    r
}
pub fn open_runner(plan: Plan, graphs: bool) -> Box<dyn Run> {
    open_runner_with(plan, graphs, None)
}
static LOCK: Mutex<()> = Mutex::new(());
pub fn lock_ctx() -> (MutexGuard<'static, ()>, &'static TinyDevice) {
    let g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let ctx = cached_context::<TinyDevice>().unwrap();
    ctx.reset();
    (g, ctx)
}
