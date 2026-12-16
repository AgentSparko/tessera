//! Shared mock GPU device for `tessera-run` integration tests.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, MutexGuard};
use tessera_engine_comm::{Error as CommError, Transport};
use tessera_engine_settings::{Backend, Memory, Settings};
use tessera_gpukit::device::{Caches, Device, KernelStats, cached_context};
use tessera_gpukit::launch::{Bound, KernelArgs, Launch};
use tessera_gpukit::{Error as GpuError, Limits, Platform};
use tessera_lower::{KernelRef, Launching, Slot, Step};
use tessera_run_device::marks;
use tessera_run_device::testing::host;

#[derive(Clone, Copy)]
struct HandOp {
    job: u64,
    from: u64,
    to: u64,
    len: usize,
    gather: bool,
}

#[derive(Clone, Copy)]
struct StampOp {
    starts: u64,
    accum: u64,
    slot: usize,
    mode: u32,
}

#[derive(Default)]
pub struct MockState {
    pub events: Vec<String>,
    pub fail_capture: bool,
    pub capture_msg: Option<String>,
    pub fail_finish: usize,
    pub grid_running: bool,
    pub attr_calls: Vec<(u32, u32)>,
    pub compiled: Vec<(String, Vec<String>, bool)>,
    pub launched: Vec<(u32, u32, u32, u32)>,
    recording: Option<(Vec<u64>, Vec<HandOp>, Vec<StampOp>)>,
    pub last_replayed: Vec<u64>,
    pub last_chunks: Option<(usize, usize)>,
    pub mem: HashMap<u64, Vec<u8>>,
    pub pinned: HashMap<u64, Box<[u8]>>,
    pub globals: HashMap<u64, u64>,
    pub next_ptr: u64,
    pub modules: HashSet<u64>,
    pub next_mod: u64,
    pub allocs: usize,
    pub frees: usize,
    pub downloads: usize,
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
}

#[derive(Clone)]
pub struct TinyDevice(pub Arc<Mutex<MockState>>);

pub struct TinyModule {
    state: Arc<Mutex<MockState>>,
    id: u64,
    sym: Option<u64>,
}

impl Drop for TinyModule {
    fn drop(&mut self) {
        let mut s = self.state.lock().unwrap();
        assert!(!s.grid_running, "dropped module while grid ran");
        assert!(s.modules.remove(&self.id), "double module drop {}", self.id);
        if let Some(sym) = self.sym {
            s.globals.remove(&sym);
        }
        s.events.push(format!("drop_module:{}", self.id));
    }
}

#[derive(Clone)]
pub struct TinyKernel(Arc<TinyModule>);

pub struct TinyGraph {
    state: Arc<Mutex<MockState>>,
    ptrs: Vec<u64>,
    hands: Vec<HandOp>,
    stamps: Vec<StampOp>,
}

impl Drop for TinyGraph {
    fn drop(&mut self) {
        let mut s = self.state.lock().unwrap();
        assert!(!s.grid_running, "dropped graph while grid ran");
        let first = self.ptrs.first().copied().unwrap_or(0);
        s.events.push(format!("drop_graph:{first:#x}"));
    }
}

fn span_ref(mem: &HashMap<u64, Vec<u8>>, ptr: u64, len: usize) -> &[u8] {
    for (&base, buf) in mem {
        if ptr >= base && (ptr - base) as usize + len <= buf.len() {
            let off = (ptr - base) as usize;
            return &buf[off..off + len];
        }
    }
    panic!("read outside live buffer at {ptr:#x} len {len}");
}

fn span_mut(mem: &mut HashMap<u64, Vec<u8>>, ptr: u64, len: usize) -> &mut [u8] {
    for (&base, buf) in mem {
        if ptr >= base && (ptr - base) as usize + len <= buf.len() {
            let off = (ptr - base) as usize;
            return &mut buf[off..off + len];
        }
    }
    panic!("write outside live buffer at {ptr:#x} len {len}");
}

fn run_hand(mem: &mut HashMap<u64, Vec<u8>>, op: HandOp) {
    let seq = u64::from_le_bytes(span_ref(mem, op.job, 8).try_into().unwrap()) + 1;
    span_mut(mem, op.job, 8).copy_from_slice(&seq.to_le_bytes());
    if op.len == 0 {
        return;
    }
    let src = span_ref(mem, op.from, op.len * 4).to_vec();
    let mut out = Vec::with_capacity(if op.gather { src.len() * 2 } else { src.len() });
    if op.gather {
        out.extend_from_slice(&src);
        out.extend_from_slice(&src);
    } else {
        for &chunk in src.as_chunks::<4>().0 {
            out.extend_from_slice(&(f32::from_le_bytes(chunk) * 2.0).to_le_bytes());
        }
    }
    span_mut(mem, op.to, out.len()).copy_from_slice(&out);
}

fn run_stamp(mem: &mut HashMap<u64, Vec<u8>>, clock: &mut u64, op: StampOp) {
    *clock += 1_000;
    let now = *clock;
    let rd = |m: &HashMap<u64, Vec<u8>>, p: u64, i: usize| {
        u64::from_ne_bytes(span_ref(m, p + (i * 8) as u64, 8).try_into().unwrap())
    };
    let wr = |m: &mut HashMap<u64, Vec<u8>>, p: u64, i: usize, v: u64| {
        span_mut(m, p + (i * 8) as u64, 8).copy_from_slice(&v.to_ne_bytes());
    };
    let add = |m: &mut HashMap<u64, Vec<u8>>, i: usize, from: usize| {
        let v = rd(m, op.accum, i) + now.wrapping_sub(rd(m, op.starts, from));
        wr(m, op.accum, i, v);
    };
    match op.mode {
        0 => {
            wr(mem, op.starts, 0, now);
            wr(mem, op.starts, op.slot, now);
        }
        1 => {
            add(mem, op.slot, 0);
            wr(mem, op.starts, 0, now);
        }
        2 | 4 => add(mem, op.slot, op.slot),
        3 => wr(mem, op.starts, op.slot, now),
        5 => {
            add(mem, op.slot, 0);
            add(mem, op.slot + 1, op.slot + 1);
        }
        _ => {}
    }
}

impl MockState {
    fn alloc_buf(&mut self, size: usize) -> Result<u64, GpuError> {
        assert!(!self.grid_running, "alloc while grid ran");
        let ptr = self.next_ptr;
        self.next_ptr += (size.max(4096) as u64).next_multiple_of(4096) + 4096;
        self.mem.insert(ptr, vec![0u8; size.max(1)]);
        self.allocs += 1;
        self.events.push(format!("alloc:{ptr:#x}"));
        Ok(ptr)
    }

    fn free_buf(&mut self, ptr: u64) {
        assert!(!self.grid_running, "free while grid ran");
        assert!(self.mem.remove(&ptr).is_some(), "double free {ptr:#x}");
        self.frees += 1;
        self.events.push(format!("free:{ptr:#x}"));
    }

    fn finish_stream(&mut self) -> Result<Option<f64>, GpuError> {
        assert!(!self.gated, "finish while gated");
        if self.fail_finish > 0 {
            self.fail_finish -= 1;
            self.events.push("finish_err".into());
            return Err(GpuError::Cuda("finish failed".into()));
        }
        self.events.push("finish_ok".into());
        Ok(None)
    }

    fn compile_module(&mut self, source: &str, entry: &str, flags: &[&str]) -> (u64, Option<u64>) {
        assert!(!self.grid_running, "compile while grid ran");
        self.compiles += 1;
        self.next_mod += 1;
        let id = self.next_mod;
        self.modules.insert(id);
        let marked = source.starts_with(marks::ON) && entry != "tessera_stamp";
        let owned = flags.iter().map(|f| (*f).to_string()).collect();
        self.compiled.push((entry.to_string(), owned, marked));
        let sym = marked.then(|| {
            let at = 0xF000_0000 + id * 8;
            self.globals.insert(at, 0);
            at
        });
        (id, sym)
    }

    fn write_marks(&mut self, sym: u64) {
        self.marked_launches += 1;
        let Some(&ledger) = self.globals.get(&sym).filter(|&&p| p != 0) else {
            return;
        };
        span_mut(&mut self.mem, ledger, 4).copy_from_slice(&3u32.to_ne_bytes());
        let recs: [u64; 6] = [10, 1000, 20, 4000, 35, 9000];
        let mut bytes = [0u8; 48];
        for (i, w) in recs.iter().enumerate() {
            bytes[i * 8..(i + 1) * 8].copy_from_slice(&w.to_ne_bytes());
        }
        span_mut(&mut self.mem, ledger + marks::COUNTS as u64, bytes.len()).copy_from_slice(&bytes);
    }

    fn occupancy(&mut self, threads: u32, shared: u32) -> u32 {
        self.attr_calls.push((threads, shared));
        if let Some((_, _, cta)) = self.fixed_stats {
            return cta;
        }
        let total = 1024u32.saturating_add(shared);
        (98_304 / total.max(1)).clamp(1, 6)
    }

    fn replay_graph(&mut self, graph: &TinyGraph) {
        for &ptr in &graph.ptrs {
            let live = self
                .mem
                .iter()
                .any(|(&b, m)| ptr >= b && ptr < b + m.len() as u64);
            assert!(live, "replayed stale pointer {ptr:#x}");
        }
        for &op in &graph.hands {
            run_hand(&mut self.mem, op);
        }
        let mut clock = self.stamp_clock;
        for &op in &graph.stamps {
            run_stamp(&mut self.mem, &mut clock, op);
        }
        self.stamp_clock = clock;
        self.replays += 1;
        self.last_replayed = graph.ptrs.clone();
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

    pub fn stats_snapshot(&self) -> (usize, usize, usize, usize, usize) {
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
        assert!(s.modules.contains(&kernel.0.id), "launched unloaded module");
        s.launched.push((grid.0, grid.1, block.0, shared));
        let (mut ptrs, mut vals) = (Vec::new(), Vec::new());
        for b in args.bound() {
            match b {
                Bound::Pointer(p) => ptrs.push(p),
                Bound::Bytes(bs) if bs.len() == 4 => {
                    vals.push(u32::from_le_bytes(bs.try_into().unwrap()));
                }
                Bound::Bytes(_) => {}
            }
        }
        let hand =
            (s.hand_job != 0 && ptrs.first() == Some(&s.hand_job) && ptrs.len() == 3).then(|| {
                HandOp {
                    job: ptrs[0],
                    from: ptrs[1],
                    to: ptrs[2],
                    len: vals[0] as usize,
                    gather: vals[1] != 0,
                }
            });
        let stamp =
            (ptrs.len() == 2 && vals.len() == 2 && ptrs[0] != s.hand_job).then(|| StampOp {
                starts: ptrs[0],
                accum: ptrs[1],
                slot: vals[0] as usize,
                mode: vals[1],
            });
        if let Some((rec_ptrs, rec_hands, rec_stamps)) = &mut s.recording {
            rec_ptrs.extend_from_slice(&ptrs);
            if let Some(op) = hand {
                rec_hands.push(op);
            }
            if let Some(op) = stamp {
                rec_stamps.push(op);
            }
        } else if let Some(op) = hand {
            run_hand(&mut s.mem, op);
        } else if let Some(op) = stamp {
            let mut clock = s.stamp_clock;
            run_stamp(&mut s.mem, &mut clock, op);
            s.stamp_clock = clock;
        } else if let Some(sym) = kernel.0.sym {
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
    fn compile_with(
        &self,
        source: &str,
        entry: &str,
        flags: &[&str],
    ) -> Result<TinyKernel, GpuError> {
        let (id, sym) = self.state().compile_module(source, entry, flags);
        Ok(TinyKernel(Arc::new(TinyModule {
            state: self.0.clone(),
            id,
            sym,
        })))
    }
    fn global(&self, kernel: &TinyKernel, name: &str) -> Result<Option<u64>, GpuError> {
        Ok((name == "tessera_marks").then_some(kernel.0.sym).flatten())
    }
    fn resident(&self, _: &TinyKernel, threads: u32, shared: u32) -> Result<u32, GpuError> {
        Ok(self.state().occupancy(threads, shared))
    }
    fn stats(&self, _: &TinyKernel) -> Option<KernelStats> {
        let (regs, shared_bytes) = self
            .state()
            .fixed_stats
            .map_or((32, 1024), |(r, sm, _)| (r, sm));
        Some(KernelStats {
            regs,
            shared_bytes,
            local_bytes: 0,
            max_threads: 512,
        })
    }
    fn replay(&self, graph: &TinyGraph) -> Result<(), GpuError> {
        self.state().replay_graph(graph);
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
        record: impl FnOnce() -> Result<(), E>,
    ) -> Result<TinyGraph, E> {
        {
            let mut s = self.state();
            assert!(!s.grid_running, "capture while grid ran");
            if std::mem::take(&mut s.fail_capture) {
                s.events.push("capture_err".into());
                let msg = s
                    .capture_msg
                    .clone()
                    .unwrap_or_else(|| "out of memory".into());
                return Err(GpuError::Cuda(msg).into());
            }
            s.recording = Some((Vec::new(), Vec::new(), Vec::new()));
        }
        let res = record();
        let mut s = self.state();
        let (ptrs, hands, stamps) = s.recording.take().unwrap_or_default();
        res?;
        s.captures += 1;
        Ok(TinyGraph {
            state: self.0.clone(),
            ptrs,
            hands,
            stamps,
        })
    }
    fn alloc(&self, size: usize) -> Result<u64, GpuError> {
        self.state().alloc_buf(size)
    }
    fn free(&self, ptr: u64) {
        self.state().free_buf(ptr);
    }
    fn pin(&self, size: usize) -> Result<(u64, u64), GpuError> {
        let mut buf = vec![0u8; size.max(1)].into_boxed_slice();
        let ptr = buf.as_mut_ptr() as u64;
        self.state().pinned.insert(ptr, buf);
        Ok((ptr, ptr))
    }
    fn unpin(&self, ptr: u64) {
        self.state().pinned.remove(&ptr);
    }
    fn register(&self, host: *mut u8, _size: usize) -> Result<u64, GpuError> {
        Ok(host as u64)
    }
    fn upload(&self, ptr: u64, bytes: &[u8]) -> Result<(), GpuError> {
        let mut s = self.state();
        assert!(!s.gated, "upload while gated");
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
        let data = span_ref(&s.mem, src, size).to_vec();
        span_mut(&mut s.mem, dst, size).copy_from_slice(&data);
        Ok(())
    }
    fn unified(&self) -> bool {
        self.state().unified
    }
    fn mapped(&self, ptr: u64, size: usize) -> Option<std::ptr::NonNull<u8>> {
        let mut s = self.state();
        if !s.mapped {
            return None;
        }
        let buf = s.mem.get_mut(&ptr)?;
        (size <= buf.len())
            .then(|| std::ptr::NonNull::new(buf.as_mut_ptr()))
            .flatten()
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
        self.state().finish_stream()
    }
    fn stamp(&self) -> Result<bool, GpuError> {
        let mut s = self.state();
        if !s.use_stamps {
            return Ok(false);
        }
        let now = s.clock_us * 1e-6;
        s.stamps.push(now);
        Ok(true)
    }
    fn stamps(&self) -> Result<Vec<f64>, GpuError> {
        let mut s = self.state();
        assert!(!s.gated, "stamps while gated");
        let pts = std::mem::take(&mut s.stamps);
        Ok(pts.windows(2).map(|w| w[1] - w[0]).collect())
    }
    fn gate(&self) -> Result<bool, GpuError> {
        let mut s = self.state();
        if !s.use_stamps {
            return Ok(false);
        }
        s.gated = true;
        Ok(true)
    }
    fn release(&self) {
        self.state().gated = false;
    }
    fn graphs(&self) -> bool {
        true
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
        let state = MockState {
            next_ptr: 0x10_0000,
            ..Default::default()
        };
        Ok(Self(Arc::new(Mutex::new(state))))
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

pub fn step_of(kernel: KernelRef, rule: &'static str, read: Slot, write: Slot, lane: u8) -> Step {
    Step {
        kernel,
        rule,
        site: None,
        reads: vec![read],
        write,
        also: Vec::new(),
        covers: Vec::new(),
        zone: 0,
        lane,
        table: None,
        index_table: None,
    }
}

pub fn settings(kernels: Option<std::path::PathBuf>) -> Settings {
    Settings {
        memory: Memory::Off,
        kernels,
        ..host()
    }
}

pub fn graphed(graphs: bool) -> Launching {
    Launching { graphs, pdl: false }
}

static LOCK: Mutex<()> = Mutex::new(());

pub fn lock_ctx() -> (MutexGuard<'static, ()>, &'static TinyDevice) {
    let guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let ctx = cached_context::<TinyDevice>().unwrap();
    ctx.reset();
    (guard, ctx)
}
