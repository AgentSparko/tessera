//! Device buffers and caches, shared by every GPU backend.

use crate::backend::Backend;
use crate::{Error, Platform};
use std::collections::HashMap;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

/// Static register and memory counts for one compiled kernel.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KernelStats {
    pub regs: u32,
    pub shared_bytes: u32,
    pub local_bytes: u32,
    pub max_threads: u32,
}

/// Kernel resource usage and SM occupancy at one launch shape.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KernelAttrs {
    pub regs: u32,
    pub local_bytes: u32,
    pub shared_bytes: u32,
    pub ctas_per_sm: u32,
}

/// Opaque 64-byte handle for GPU IPC memory sharing.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IpcHandle(pub [u8; 64]);

/// The lane host copies queue on, below compute priority.
pub const COPY_LANE: u8 = 2;

static ORDINAL: AtomicUsize = AtomicUsize::new(0);

/// Sets the GPU ordinal opened on first context use.
pub fn select(ordinal: usize) {
    ORDINAL.store(ordinal, Ordering::Relaxed);
}

/// The GPU ordinal selected for the process-wide context.
#[cfg(any(feature = "cuda", feature = "rocm", feature = "intel"))]
pub fn ordinal() -> usize {
    ORDINAL.load(Ordering::Relaxed)
}

/// A backend context: memory, kernels and process-wide caches.
pub trait Device: Clone + Send + Sync + 'static {
    type Kernel: Clone + Send + 'static;
    /// A whole plan's launches, recorded once.
    type Graph: Send + 'static;

    const BACKEND: Backend;

    /// Opens the default device.
    fn open() -> Result<Self, Error>;
    /// Wraps a message as this backend's error.
    fn error(msg: String) -> Error;
    fn caches() -> &'static Caches<Self>;
    fn name(&self) -> String;
    /// The device as asked, with its table row.
    fn platform(&self) -> Platform;
    fn alloc(&self, size: usize) -> Result<u64, Error>;
    /// Allocates device memory for kept KV rows.
    fn alloc_kept(&self, size: usize) -> Result<u64, Error> {
        self.alloc(size)
    }
    /// Carveout bytes backing `ptr`, or zero.
    fn attic_bytes(&self, _ptr: u64) -> u64 {
        0
    }
    /// Skipped when the context is already gone.
    fn free(&self, ptr: u64);
    /// Device bytes free now, where the backend can tell.
    fn free_memory(&self) -> Option<u64> {
        None
    }
    fn upload(&self, ptr: u64, bytes: &[u8]) -> Result<(), Error>;
    fn download(&self, ptr: u64, bytes: &mut [u8]) -> Result<(), Error>;
    /// Uploads spans in one async batch, then waits.
    fn upload_batch(&self, spans: &[(u64, &[u8])]) -> Result<(), Error> {
        for &(ptr, bytes) in spans {
            self.upload(ptr, bytes)?;
        }
        Ok(())
    }
    /// Downloads spans in one async batch, then waits.
    fn download_batch(&self, spans: &mut [(u64, &mut [u8])]) -> Result<(), Error> {
        for (ptr, bytes) in spans {
            self.download(*ptr, bytes)?;
        }
        Ok(())
    }
    fn zero(&self, ptr: u64, size: usize) -> Result<(), Error>;
    /// Copies `size` bytes from `src` to `dst` on device.
    fn copy_d2d(&self, dst: u64, src: u64, size: usize) -> Result<(), Error> {
        if size == 0 || dst == src {
            return Ok(());
        }
        let mut tmp = vec![0u8; size];
        self.download(src, &mut tmp)?;
        self.upload(dst, &tmp)
    }
    fn compile(&self, source: &str, entry: &str) -> Result<Self::Kernel, Error>;
    /// Whether `compile` would load a stored image.
    fn image_cached(&self, _source: &str, _entry: &str) -> bool {
        false
    }
    /// Compiles `source` with extra backend compiler flags.
    fn compile_with(
        &self,
        source: &str,
        entry: &str,
        flags: &[&str],
    ) -> Result<Self::Kernel, Error> {
        let _ = flags;
        self.compile(source, entry)
    }
    /// Waits for every launch. Returns the device's own seconds.
    fn finish(&self) -> Result<Option<f64>, Error>;

    /// Issues a non-zero ticket for newly queued async work.
    fn note_queued(&self) -> u64 {
        u64::MAX
    }

    /// Highest ticket guaranteed complete after `finish()`.
    fn finished_ticket(&self) -> u64 {
        0
    }

    /// Count of failed stream drains observed on this context.
    fn drain_failures(&self) -> u64 {
        0
    }

    /// True when `finish()` only drains the calling thread's queue.
    fn thread_local_queue(&self) -> bool {
        false
    }

    /// Waits for every launch, then releases the queues.
    fn close(&self) -> Result<(), Error> {
        self.finish().map(drop)
    }

    /// Lets this thread's launches overlap the one before.
    fn programmatic(&self, _on: bool) {}

    /// Runs `f` with a persisting L2 window, when supported.
    fn with_l2_persist<T, E: From<Error>>(
        &self,
        _l2: (u64, usize, usize),
        f: impl FnOnce() -> Result<T, E>,
    ) -> Result<T, E> {
        f()
    }

    /// Records a timing stamp. False where the device keeps none.
    fn stamp(&self) -> Result<bool, Error> {
        Ok(false)
    }

    /// Seconds between each pair of stamps. Waits, then frees all.
    fn stamps(&self) -> Result<Vec<f64>, Error> {
        Ok(Vec::new())
    }

    /// Holds queued work until `release`. False where it cannot.
    fn gate(&self) -> Result<bool, Error> {
        Ok(false)
    }

    /// Ends a `gate`.
    fn release(&self) {}

    /// The device address of `kernel`'s global `name`, where kept.
    fn global(&self, _kernel: &Self::Kernel, _name: &str) -> Result<Option<u64>, Error> {
        Ok(None)
    }

    /// Ticks per second of the clock kernels read.
    fn ticks(&self) -> f64 {
        1e9
    }

    /// The bytes at `ptr`, when the host addresses them.
    fn mapped(&self, _ptr: u64, _size: usize) -> Option<NonNull<u8>> {
        None
    }

    /// Pinned host memory: its host and device addresses.
    fn pin(&self, _size: usize) -> Result<(u64, u64), Error> {
        Err(Self::error("this device cannot pin host memory".into()))
    }

    /// Pinned host memory via the legacy host allocator.
    fn pin_fallback(&self, size: usize) -> Result<(u64, u64), Error> {
        self.pin(size)
    }

    fn unpin(&self, _host: u64) {}

    /// Whether pinned host memory serves kernels as device memory does.
    fn unified(&self) -> bool {
        false
    }

    /// The device's NUMA node on multi-node hosts, if known.
    fn numa_node(&self) -> Option<u32> {
        None
    }

    /// Narrows the calling thread to the device's NUMA CPUs.
    fn bind_numa(&self) {}

    /// Maps existing host memory for the device. Returns its address.
    fn register(&self, _host: *mut u8, _size: usize) -> Result<u64, Error> {
        Err(Self::error("this device cannot map host memory".into()))
    }

    fn unregister(&self, _host: *mut u8) {}

    /// Exports a device allocation for peer GPU processes.
    fn ipc_export(&self, _ptr: u64) -> Result<IpcHandle, Error> {
        Err(Self::error("this device has no GPU IPC".into()))
    }

    /// Maps a peer GPU allocation into this device's address space.
    fn ipc_open(&self, _handle: IpcHandle) -> Result<u64, Error> {
        Err(Self::error("this device has no GPU IPC".into()))
    }

    /// Unmaps a peer GPU allocation opened with `ipc_open`.
    fn ipc_close(&self, _ptr: u64) {}

    /// Makes a mapped peer allocation resident on this device.
    fn make_resident(&self, _ptr: u64, _len: usize) -> Result<(), Error> {
        Err(Self::error("this device has no residency control".into()))
    }

    /// Drops residency for a range `make_resident` pinned. Best effort.
    fn evict(&self, _ptr: u64, _len: usize) {}

    /// Page size residency ranges of `size` bytes must align to.
    fn resident_page(&self, _size: usize) -> usize {
        64 * 1024
    }

    /// Blocks of `kernel` one unit holds at once.
    fn resident(&self, _kernel: &Self::Kernel, _threads: u32, _shared: u32) -> Result<u32, Error> {
        Err(Self::error("this device has no persistent grids".into()))
    }

    /// Static register and memory counts for `kernel`.
    fn stats(&self, _kernel: &Self::Kernel) -> Option<KernelStats> {
        None
    }

    /// Resource counts and active CTAs/SM for `kernel`.
    fn attrs(&self, kernel: &Self::Kernel, threads: u32, shared: u32) -> Option<KernelAttrs> {
        let s = self.stats(kernel)?;
        let ctas_per_sm = self.resident(kernel, threads, shared).unwrap_or(0);
        Some(KernelAttrs {
            regs: s.regs,
            local_bytes: s.local_bytes,
            shared_bytes: s.shared_bytes.saturating_add(shared),
            ctas_per_sm,
        })
    }

    /// Whether `capture` records launches here.
    fn graphs(&self) -> bool {
        false
    }

    /// Whether this device supports concurrent execution lanes.
    fn has_lanes(&self) -> bool {
        false
    }

    /// Selects the active execution lane on this thread.
    fn set_lane(&self, _lane: u8) {}

    /// Active execution lane on this thread (`0` = default).
    fn active_lane(&self) -> u8 {
        0
    }

    /// Records sync event `slot` on `lane`.
    fn record_lane(&self, _lane: u8, _slot: usize) -> Result<(), Error> {
        Ok(())
    }

    /// Makes `lane` wait on sync event `slot`.
    fn wait_lane(&self, _lane: u8, _slot: usize) -> Result<(), Error> {
        Ok(())
    }

    /// Whether this device supports concurrent encoding with explicit barriers.
    fn has_barriers(&self) -> bool {
        false
    }

    /// Toggles concurrent launch mode on this thread's open encoder.
    fn set_concurrent(&self, _on: bool) {}

    /// Orders prior concurrent launches before subsequent ones.
    fn barrier(&self) -> Result<(), Error> {
        Ok(())
    }

    /// Queues `pinned` on the active lane. It must outlive that.
    fn queue_upload(&self, ptr: u64, pinned: &[u8]) -> Result<(), Error> {
        self.upload(ptr, pinned)
    }

    /// Queues a copy into `pinned` on the active lane.
    fn queue_download(&self, ptr: u64, pinned: &mut [u8]) -> Result<(), Error> {
        self.download(ptr, pinned)
    }

    /// Whether this thread is recording a device graph now.
    fn capturing(&self) -> bool {
        false
    }

    /// Runs `record` and keeps its launches as one graph.
    fn capture<E: From<Error>>(
        &self,
        record: impl FnOnce() -> Result<(), E>,
    ) -> Result<Self::Graph, E> {
        let _ = record;
        Err(Self::error("this device cannot record graphs".into()).into())
    }

    /// Runs `record` with an L2 persistence window into one graph.
    fn capture_l2<E: From<Error>>(
        &self,
        _l2: (u64, usize, usize),
        record: impl FnOnce() -> Result<(), E>,
    ) -> Result<Self::Graph, E> {
        self.capture(record)
    }

    /// Runs a captured graph, after copies.
    fn replay(&self, _: &Self::Graph) -> Result<(), Error> {
        Err(Self::error("this device cannot record graphs".into()))
    }

    /// Runs a captured graph with chunked flush limits.
    fn replay_chunks(&self, graph: &Self::Graph, _chunks: (usize, usize)) -> Result<(), Error> {
        self.replay(graph)
    }
}

type KernelKey = ((usize, usize), (usize, usize), &'static str);
type KernelMap<K> = OnceLock<Mutex<HashMap<KernelKey, K>>>;

/// One backend's context and kernels, made on first use.
pub struct Caches<D: Device> {
    ctx: OnceLock<Result<D, String>>,
    sources: KernelMap<D::Kernel>,
}

impl<D: Device> Caches<D> {
    pub const fn new() -> Self {
        Self {
            ctx: OnceLock::new(),
            sources: OnceLock::new(),
        }
    }
}

impl<D: Device> Default for Caches<D> {
    fn default() -> Self {
        Self::new()
    }
}

/// The process-wide context, opened on first use.
pub fn cached_context<D: Device>() -> Result<&'static D, Error> {
    let ctx = D::caches()
        .ctx
        .get_or_init(|| D::open().map_err(|e| e.to_string()));
    ctx.as_ref().map_err(|msg| D::error(msg.clone()))
}

/// Closes the process-wide context if open, then drops cached kernels.
pub fn close_cached<D: Device>() -> Result<(), Error> {
    let caches = D::caches();
    if let Some(Ok(ctx)) = caches.ctx.get() {
        ctx.close()?;
    }
    if let Some(map) = caches.sources.get() {
        map.lock().unwrap_or_else(|e| e.into_inner()).clear();
    }
    Ok(())
}

/// Keyed by address. Each embedded image builds once.
fn lookup<D: Device>(
    map: &KernelMap<D::Kernel>,
    key: KernelKey,
    build: impl FnOnce(&D) -> Result<D::Kernel, Error>,
) -> Result<D::Kernel, Error> {
    let map = map.get_or_init(Default::default);
    if let Some(existing) = map.lock().unwrap().get(&key) {
        return Ok(existing.clone());
    }
    let kernel = build(cached_context::<D>()?)?;
    map.lock().unwrap().insert(key, kernel.clone());
    Ok(kernel)
}

/// Compile `source` and resolve `entry`, once per process.
pub fn cached_source<D: Device>(
    source: &'static str,
    entry: &'static str,
) -> Result<D::Kernel, Error> {
    cached_prefixed::<D>("", source, entry)
}

/// Compile `prefix` before `source`, once per process.
pub fn cached_prefixed<D: Device>(
    prefix: &'static str,
    source: &'static str,
    entry: &'static str,
) -> Result<D::Kernel, Error> {
    let pkey = match prefix.is_empty() {
        true => (0, 0),
        false => (prefix.as_ptr() as usize, prefix.len()),
    };
    let key = (pkey, (source.as_ptr() as usize, source.len()), entry);
    lookup(&D::caches().sources, key, |c: &D| match prefix.is_empty() {
        true => c.compile(source, entry),
        false => c.compile(&format!("{prefix}{source}"), entry),
    })
}

/// Whether `cached_prefixed` would skip the compiler for these inputs.
pub fn source_ready<D: Device>(
    prefix: &'static str,
    source: &'static str,
    entry: &'static str,
) -> bool {
    let pkey = match prefix.is_empty() {
        true => (0, 0),
        false => (prefix.as_ptr() as usize, prefix.len()),
    };
    let key = (pkey, (source.as_ptr() as usize, source.len()), entry);
    let map = D::caches().sources.get_or_init(Default::default);
    if map.lock().unwrap().contains_key(&key) {
        return true;
    }
    match cached_context::<D>() {
        Ok(ctx) => ctx.image_cached(&format!("{prefix}{source}"), entry),
        Err(_) => false,
    }
}

/// Monotonic host thread id for thread-confined queues.
fn host_thread_id() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    thread_local! {
        static ID: u64 = NEXT.fetch_add(1, Ordering::Relaxed);
    }
    ID.with(|&id| id)
}

/// Synchronizes host-mapped buffer access after queued device work.
#[derive(Default)]
pub struct QueueFence {
    pending: AtomicU64,
    poisoned: AtomicBool,
    state: Mutex<(u64, u64)>,
}

impl QueueFence {
    pub fn new() -> Self {
        Self::default()
    }

    /// Records a non-zero ticket for newly queued work on `ctx`.
    pub fn mark<D: Device>(&self, ctx: &D, ticket: u64) {
        debug_assert_ne!(ticket, 0);
        let who = if ctx.thread_local_queue() {
            host_thread_id()
        } else {
            0
        };
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if self.poisoned.load(Ordering::Acquire) {
            return;
        }
        if who != 0 && st.0 != 0 && st.1 != 0 && st.1 != who {
            *st = (u64::MAX, 0);
            self.poisoned.store(true, Ordering::Release);
            self.pending.store(u64::MAX, Ordering::Release);
            return;
        }
        st.0 = st.0.max(ticket);
        st.1 = who;
        self.pending.store(st.0, Ordering::Release);
    }

    /// Blocks direct buffer access after an incomplete drain.
    pub fn poison(&self) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.0 = u64::MAX;
        st.1 = 0;
        self.poisoned.store(true, Ordering::Release);
        self.pending.store(u64::MAX, Ordering::Release);
    }

    /// True while a prior drain failed.
    pub fn is_poisoned(&self) -> bool {
        self.poisoned.load(Ordering::Acquire)
    }

    /// Fails when a prior drain left detached work running.
    pub fn check_poison<D: Device>(&self, _ctx: &D) -> Result<(), Error> {
        if self.is_poisoned() {
            return Err(D::error(
                "device runner is poisoned after drain failure".into(),
            ));
        }
        Ok(())
    }

    /// Rejects poisoned buffers and foreign-thread local-queue access.
    pub fn check_access<D: Device>(&self, ctx: &D) -> Result<(), Error> {
        self.check_poison(ctx)?;
        if !ctx.thread_local_queue() || self.pending.load(Ordering::Acquire) == 0 {
            return Ok(());
        }
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.check_poison(ctx)?;
        if st.0 != 0 && st.1 != 0 && st.1 != host_thread_id() {
            return Err(D::error(
                "queued device work belongs to another host thread".into(),
            ));
        }
        Ok(())
    }

    /// Clears the fence after the runner drained the stream.
    pub fn clear(&self) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        *st = (0, 0);
        self.poisoned.store(false, Ordering::Release);
        self.pending.store(0, Ordering::Release);
    }

    /// Drains `ctx` when queued work has not finished yet.
    pub fn sync<D: Device>(&self, ctx: &D) -> Result<(), Error> {
        self.check_poison(ctx)?;
        if self.pending.load(Ordering::Acquire) == 0 {
            return Ok(());
        }
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.check_poison(ctx)?;
        let (need, who) = *st;
        if need == 0 {
            return Ok(());
        }
        if who != 0 && who != host_thread_id() {
            return Err(D::error(
                "queued device work belongs to another host thread".into(),
            ));
        }
        if need != u64::MAX && ctx.finished_ticket() >= need {
            *st = (0, 0);
            self.pending.store(0, Ordering::Release);
            return Ok(());
        }
        ctx.finish()?;
        if need != u64::MAX && ctx.finished_ticket() < need {
            *st = (u64::MAX, 0);
            self.poisoned.store(true, Ordering::Release);
            self.pending.store(u64::MAX, Ordering::Release);
            return Err(D::error(
                "queued device work failed before fence drain".into(),
            ));
        }
        *st = (0, 0);
        self.pending.store(0, Ordering::Release);
        Ok(())
    }
}

/// A device allocation, freed on drop.
pub struct DeviceBuffer<D: Device> {
    ctx: D,
    ptr: u64,
    size: usize,
    /// The host address, when the memory is pinned.
    host: Option<NonNull<u8>>,
    /// Runner fence synchronized before host-mapped access.
    fence: Option<Arc<QueueFence>>,
    /// Carveout bytes backing this allocation.
    attic: u64,
}

// The host address is plain memory the buffer owns.
unsafe impl<D: Device> Send for DeviceBuffer<D> {}
unsafe impl<D: Device> Sync for DeviceBuffer<D> {}

impl<D: Device> DeviceBuffer<D> {
    /// Allocate one device buffer outside any pool.
    pub fn alloc(ctx: &D, size: usize) -> Result<Self, Error> {
        Ok(Self {
            ptr: ctx.alloc(size)?,
            ctx: ctx.clone(),
            size,
            host: None,
            fence: None,
            attic: 0,
        })
    }

    /// Allocates one device buffer for kept KV rows.
    pub fn kept(ctx: &D, size: usize) -> Result<Self, Error> {
        let ptr = ctx.alloc_kept(size)?;
        Ok(Self {
            ptr,
            ctx: ctx.clone(),
            size,
            host: None,
            fence: None,
            attic: ctx.attic_bytes(ptr).min(size as u64),
        })
    }

    /// Pinned host memory the device maps.
    pub fn pinned(ctx: &D, size: usize) -> Result<Self, Error> {
        let (host, ptr) = ctx.pin(size)?;
        Ok(Self {
            ptr,
            ctx: ctx.clone(),
            size,
            host: NonNull::new(host as *mut u8),
            fence: None,
            attic: 0,
        })
    }

    /// Carveout bytes backing this buffer.
    pub fn attic_bytes(&self) -> u64 {
        self.attic
    }

    /// Attaches a runner queue fence to this buffer.
    pub fn with_fence(mut self, fence: Arc<QueueFence>) -> Self {
        self.fence = Some(fence);
        self
    }

    fn sync_host(&self) -> Result<(), Error> {
        match &self.fence {
            Some(fence) => fence.sync(&self.ctx),
            None => Ok(()),
        }
    }

    fn check_access(&self) -> Result<(), Error> {
        match &self.fence {
            Some(fence) => fence.check_access(&self.ctx),
            None => Ok(()),
        }
    }

    fn check_sync(&self) -> Result<(), Error> {
        if self.ctx.thread_local_queue() {
            self.sync_host()
        } else {
            self.check_access()
        }
    }

    fn host(&self) -> Option<NonNull<u8>> {
        if D::BACKEND == Backend::Metal && self.ctx.capturing() {
            return None;
        }
        self.check_access().ok()?;
        if let Some(host) = self.host {
            self.sync_host().ok()?;
            return Some(host);
        }
        let mapped = self.ctx.mapped(self.ptr, self.size)?;
        self.sync_host().ok()?;
        Some(mapped)
    }

    pub fn size(&self) -> usize {
        self.size
    }

    /// Raw device address, for binding as a kernel argument.
    pub fn device_ptr(&self) -> u64 {
        self.ptr
    }

    fn assert_fits(&self, len: usize) {
        assert!(
            len <= self.size,
            "device buffer copy of {len} bytes exceeds allocation of {}",
            self.size
        );
    }

    fn checked_end(&self, at: usize, len: usize) -> usize {
        let end = at
            .checked_add(len)
            .expect("device buffer copy offset overflow");
        self.assert_fits(end);
        end
    }

    /// Host to device. Synchronous.
    pub fn write_bytes(&self, bytes: &[u8]) -> Result<(), Error> {
        self.assert_fits(bytes.len());
        self.check_sync()?;
        self.ctx.upload(self.ptr, bytes)
    }

    /// Device to host. Synchronous.
    pub fn read_bytes(&self, bytes: &mut [u8]) -> Result<(), Error> {
        self.assert_fits(bytes.len());
        self.check_sync()?;
        self.ctx.download(self.ptr, bytes)
    }

    #[cfg(any(feature = "cuda", feature = "rocm", feature = "intel"))]
    pub fn write_f32(&self, data: &[f32]) -> Result<(), Error> {
        // The byte view is exact: f32 is plain data.
        let bytes =
            unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), data.len() * 4) };
        self.write_bytes(bytes)
    }

    #[cfg(any(feature = "cuda", feature = "rocm", feature = "intel"))]
    pub fn read_f32(&self, out: &mut [f32]) -> Result<(), Error> {
        let bytes =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), out.len() * 4) };
        self.read_bytes(bytes)
    }

    /// Zero the whole allocation.
    pub fn zero(&self) -> Result<(), Error> {
        self.check_sync()?;
        self.ctx.zero(self.ptr, self.size)
    }
}

/// Device memory for a zone, mapped when shared.
impl<D: Device> tessera_mem::Backing for DeviceBuffer<D> {
    fn bytes(&self) -> usize {
        self.size
    }

    fn mapped(&self) -> Option<&[u8]> {
        let at = self.host()?;
        // The mapping lives as long as the allocation.
        Some(unsafe { std::slice::from_raw_parts(at.as_ptr(), self.size) })
    }

    fn mapped_mut(&mut self) -> Option<&mut [u8]> {
        let at = self.host()?;
        Some(unsafe { std::slice::from_raw_parts_mut(at.as_ptr(), self.size) })
    }

    fn queue_safe(&self) -> bool {
        self.host.is_none() || self.fence.is_some()
    }

    fn upload(&mut self, at: usize, bytes: &[u8]) -> Result<(), tessera_mem::Error> {
        let end = self.checked_end(at, bytes.len());
        if let Some(host) = self.host
            && (D::BACKEND != Backend::Metal || !self.ctx.capturing())
        {
            self.sync_host()
                .map_err(|e| tessera_mem::Error::Device(e.to_string()))?;
            // SAFETY: `host` covers `self.size` bytes, checked by `assert_fits`.
            let dst = unsafe { std::slice::from_raw_parts_mut(host.as_ptr(), self.size) };
            dst[at..end].copy_from_slice(bytes);
            return Ok(());
        }
        self.check_sync()
            .map_err(|e| tessera_mem::Error::Device(e.to_string()))?;
        let ptr = self
            .ptr
            .checked_add(at as u64)
            .expect("device buffer address overflow");
        self.ctx
            .upload(ptr, bytes)
            .map_err(|e| tessera_mem::Error::Device(e.to_string()))
    }

    fn download(&self, at: usize, out: &mut [u8]) -> Result<(), tessera_mem::Error> {
        let end = self.checked_end(at, out.len());
        if let Some(host) = self.host
            && (D::BACKEND != Backend::Metal || !self.ctx.capturing())
        {
            self.sync_host()
                .map_err(|e| tessera_mem::Error::Device(e.to_string()))?;
            // SAFETY: `host` covers `self.size` bytes, checked by `assert_fits`.
            let src = unsafe { std::slice::from_raw_parts(host.as_ptr(), self.size) };
            out.copy_from_slice(&src[at..end]);
            return Ok(());
        }
        self.check_sync()
            .map_err(|e| tessera_mem::Error::Device(e.to_string()))?;
        let ptr = self
            .ptr
            .checked_add(at as u64)
            .expect("device buffer address overflow");
        self.ctx
            .download(ptr, out)
            .map_err(|e| tessera_mem::Error::Device(e.to_string()))
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

impl<D: Device> Drop for DeviceBuffer<D> {
    fn drop(&mut self) {
        match self.host {
            Some(host) => self.ctx.unpin(host.as_ptr() as u64),
            None => self.ctx.free(self.ptr),
        }
    }
}

/// Reusable device buffers. `allocate` zeroes each one it returns.
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub struct BufferPool<D: Device> {
    free: Vec<DeviceBuffer<D>>,
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
impl<D: Device> Default for BufferPool<D> {
    fn default() -> Self {
        Self { free: Vec::new() }
    }
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
impl<D: Device> BufferPool<D> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn allocate(&mut self, ctx: &D, size: usize) -> Result<DeviceBuffer<D>, Error> {
        let buf = match self.free.iter().position(|b| b.size >= size) {
            Some(idx) => self.free.swap_remove(idx),
            None => DeviceBuffer::alloc(ctx, size)?,
        };
        buf.zero()?;
        Ok(buf)
    }

    pub fn release(&mut self, buffer: DeviceBuffer<D>) {
        self.free.push(buffer);
    }
}

/// A backend module's buffer types and cached entry points.
#[cfg(any(feature = "cuda", feature = "rocm"))]
macro_rules! backend_api {
    ($ctx:ty) => {
        pub type BufferPool = $crate::device::BufferPool<$ctx>;
    };
}
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(crate) use backend_api;
