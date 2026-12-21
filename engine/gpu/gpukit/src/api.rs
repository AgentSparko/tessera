//! A CUDA or HIP context: modules, kernels, graphs and memory.

use std::cell::Cell;
use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::LocalKey;

use crate::backend::Backend;
use crate::device::{COPY_LANE, Caches, IpcHandle, KernelStats};
use crate::dl::image_hash;
use crate::gate::Gate;
use crate::launch::{self, KernelArgs, Launch};
use crate::{Error, Platform};

pub use crate::launch::{Handle, LaunchSpec};

/// The launch entry point CUDA and HIP share.
pub type LaunchFn = unsafe extern "C" fn(
    Handle,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    Handle,
    *mut Handle,
    *mut Handle,
) -> c_int;

/// Other entry point types CUDA and HIP share.
pub(crate) mod entry {
    use super::Handle;
    use std::ffi::{c_char, c_int, c_void};

    pub(crate) type Init = unsafe extern "C" fn(u32) -> c_int;
    /// Writes one int, such as a count or version.
    pub(crate) type Int = unsafe extern "C" fn(*mut c_int) -> c_int;
    pub(crate) type Name = unsafe extern "C" fn(*mut c_char, c_int, c_int) -> c_int;
    pub(crate) type Attribute = unsafe extern "C" fn(*mut c_int, c_int, c_int) -> c_int;
    /// Writes a device's total memory in bytes.
    pub(crate) type Total = unsafe extern "C" fn(*mut usize, c_int) -> c_int;
    /// Writes free, then total memory in bytes.
    pub(crate) type MemInfo = unsafe extern "C" fn(*mut usize, *mut usize) -> c_int;
    pub(crate) type Load = unsafe extern "C" fn(*mut Handle, *const c_void) -> c_int;
    pub(crate) type Function = unsafe extern "C" fn(*mut Handle, Handle, *const c_char) -> c_int;
    /// Unloads, destroys or synchronizes one handle.
    pub(crate) type OnHandle = unsafe extern "C" fn(Handle) -> c_int;
    pub(crate) type Alloc = unsafe extern "C" fn(*mut u64, usize) -> c_int;
    pub(crate) type Free = unsafe extern "C" fn(u64) -> c_int;
    pub(crate) type HostAlloc = unsafe extern "C" fn(*mut *mut c_void, usize, u32) -> c_int;
    pub(crate) type HostMap = unsafe extern "C" fn(*mut u64, *mut c_void, u32) -> c_int;
    pub(crate) type HostFree = unsafe extern "C" fn(*mut c_void) -> c_int;
    pub(crate) type Register = unsafe extern "C" fn(*mut c_void, usize, u32) -> c_int;
    /// Blocks of a function one unit holds: threads, shared bytes.
    pub(crate) type Occupancy = unsafe extern "C" fn(*mut c_int, Handle, c_int, usize) -> c_int;
    pub(crate) type FuncAttr = unsafe extern "C" fn(*mut c_int, c_int, Handle) -> c_int;
    pub(crate) type Stream = unsafe extern "C" fn(*mut Handle, u32) -> c_int;
    pub(crate) type PriorityStream = unsafe extern "C" fn(*mut Handle, u32, c_int) -> c_int;
    pub(crate) type PriorityRange = unsafe extern "C" fn(*mut c_int, *mut c_int) -> c_int;
    pub(crate) type StreamWait = unsafe extern "C" fn(Handle, Handle, u32) -> c_int;
    pub(crate) type Capture = unsafe extern "C" fn(Handle, c_int) -> c_int;
    pub(crate) type EndCapture = unsafe extern "C" fn(Handle, *mut Handle) -> c_int;
    pub(crate) type Replay = unsafe extern "C" fn(Handle, Handle) -> c_int;
    /// Milliseconds between two events.
    pub(crate) type Elapsed = unsafe extern "C" fn(*mut f32, Handle, Handle) -> c_int;
    /// A module global's address and size, by name.
    pub(crate) type Global =
        unsafe extern "C" fn(*mut u64, *mut usize, Handle, *const c_char) -> c_int;
    pub(crate) type IpcExport = unsafe extern "C" fn(*mut crate::device::IpcHandle, u64) -> c_int;
    pub(crate) type IpcOpen =
        unsafe extern "C" fn(*mut u64, crate::device::IpcHandle, u32) -> c_int;
    pub(crate) type IpcClose = unsafe extern "C" fn(u64) -> c_int;
}

/// The kind of handle to free.
pub enum Kind {
    Module,
    Exec,
    Graph,
    Stream,
    Event,
}

/// One kernel launch.
pub struct Call {
    pub kernel: Handle,
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub shared_bytes: u32,
    pub stream: Handle,
    pub params: *mut Handle,
}

/// # Safety
/// `call` holds live handles and parameters.
pub unsafe fn plain(f: LaunchFn, call: &Call) -> c_int {
    let ([gx, gy, gz], [bx, by, bz]) = (call.grid, call.block);
    let null = std::ptr::null_mut();
    unsafe {
        f(
            call.kernel,
            gx,
            gy,
            gz,
            bx,
            by,
            bz,
            call.shared_bytes,
            call.stream,
            call.params,
            null,
        )
    }
}

/// Which device to open.
#[derive(Debug, Clone, Default)]
pub struct ContextConfig {
    /// Zero-based. The backend's visible-devices variable still applies.
    pub device_ordinal: usize,
}

/// One backend's driver calls.
pub trait Api: Sync + Sized + 'static {
    /// Device state beyond the shared parts.
    type Own;

    const BACKEND: Backend;

    fn error(msg: String) -> Error;
    /// The device as asked, with its table row.
    fn describe(ctx: &Context<Self>) -> Platform;
    fn open() -> Result<Context<Self>, Error>;
    fn caches() -> &'static Caches<Context<Self>>;
    /// This thread's capture stream, or null.
    fn capturing() -> &'static LocalKey<Cell<Handle>>;
    /// This thread's active execution lane.
    fn active_lane() -> &'static LocalKey<Cell<u8>>;
    /// Lets this thread's launches overlap the one before.
    fn programmatic(_on: bool) {}
    /// Runs after the modules unload.
    fn close(&self, _own: &Self::Own) {}
    /// Turns a failed return code into an error naming `what`.
    fn check(&self, code: c_int, what: &str) -> Result<(), Error>;
    fn set_current(&self, own: &Self::Own, device: c_int) -> Result<(), Error>;
    /// Waits for the default stream, where all plain work runs.
    fn synchronize(&self) -> Result<(), Error> {
        self.wait(std::ptr::null_mut())
    }
    fn wait(&self, stream: Handle) -> Result<(), Error>;
    fn stream(&self) -> Result<Handle, Error>;
    fn stream_high(&self) -> Result<Handle, Error> {
        self.stream()
    }
    fn begin_capture(&self, stream: Handle) -> Result<(), Error>;
    fn end_capture(&self, stream: Handle, graph: &mut Handle) -> Result<(), Error>;
    /// Whether this device supports L2 persistence windows.
    fn l2_persist_supported(&self, _own: &Self::Own) -> bool {
        false
    }
    /// Whether the requested L2 persistence window is already active.
    fn l2_persist_unchanged(&self, _own: &Self::Own, _l2: (u64, usize, usize)) -> bool {
        true
    }
    /// Sets an L2 persistence window on the default stream.
    fn set_l2_persist(&self, _own: &Self::Own, _l2: (u64, usize, usize)) -> Result<(), Error> {
        Ok(())
    }
    /// Sets an L2 persistence window on a capture stream.
    fn apply_capture_l2_persist(
        &self,
        _own: &Self::Own,
        _stream: Handle,
        _l2: (u64, usize, usize),
    ) -> Result<(), Error> {
        Ok(())
    }
    fn instantiate(&self, graph: Handle) -> Result<Handle, Error>;
    /// Runs a graph on `stream`.
    fn replay(&self, exec: Handle, stream: Handle) -> Result<(), Error>;
    /// Runs before a graph replays to drain prep work.
    fn before_replay(&self, _own: &Self::Own) -> Result<(), Error> {
        Ok(())
    }
    fn destroy(&self, kind: Kind, handle: Handle);
    fn load(&self, image: &[u8]) -> Result<Handle, Error>;
    fn function(&self, module: Handle, name: &CStr) -> Result<Handle, Error>;
    fn launch(&self, call: &Call) -> Result<(), Error>;
    /// Launches `kernel` with mutable argument inspection hook.
    fn launch_with(
        &self,
        _own: &Self::Own,
        kernel: &Kernel<Self>,
        spec: LaunchSpec,
        args: &mut KernelArgs,
    ) -> Result<(), Error> {
        let mut params = args.pointers();
        self.launch(&Call {
            kernel: kernel.raw,
            grid: spec.grid,
            block: spec.block,
            shared_bytes: spec.shared_bytes,
            stream: spec.stream,
            params: params.as_mut_ptr(),
        })
    }
    fn alloc(&self, size: usize) -> Result<u64, Error>;
    fn alloc_kept(&self, _own: &Self::Own, _device: c_int, size: usize) -> Result<u64, Error> {
        self.alloc(size)
    }
    fn on_alloc(&self, _own: &Self::Own, _ptr: u64, _size: usize) {}
    fn on_pin(&self, _own: &Self::Own, _host: u64, _dev: u64, _size: usize) {}
    fn on_unpin(&self, _own: &Self::Own, _host: u64) {}
    fn on_write(&self, _own: &Self::Own, _ptr: u64, _size: usize) {}
    fn free(&self, ptr: u64);
    fn free_ptr(&self, _own: &Self::Own, _device: c_int, ptr: u64) {
        self.free(ptr);
    }
    /// Device bytes free now.
    fn free_memory(&self) -> Result<u64, Error>;
    /// Pinned host memory the device maps: (host, device).
    fn host_alloc(&self, size: usize) -> Result<(u64, u64), Error>;
    fn host_free(&self, host: u64);
    /// Whether any retired VMM spans or apart fences need polling.
    fn has_retired_pins(&self, _own: &Self::Own) -> bool {
        false
    }
    /// Tracks a launch submitted on an apart stream.
    fn on_apart(&self, _own: &Self::Own, _stream: Handle) -> Option<u64> {
        None
    }
    /// Clears an untracked apart launch token after `Apart::wait`.
    fn on_apart_done(&self, _own: &Self::Own, _id: u64) {}
    /// Hands an untracked apart stream to the backend on drop.
    fn on_apart_drop(&self, _own: &Self::Own, _id: u64, _stream: Handle) {}
    /// Backend-specific pinned host allocation, defaulting to `host_alloc`.
    fn pin_alloc(
        &self,
        _own: &Self::Own,
        _device: c_int,
        size: usize,
        _lanes: &[usize],
        _can_sync: bool,
    ) -> Result<(u64, u64), Error> {
        self.host_alloc(size)
    }
    /// Frees memory returned by `pin_alloc` without blocking.
    fn pin_free(
        &self,
        _own: &Self::Own,
        _device: c_int,
        host: u64,
        _lanes: &[usize],
        _can_sync: bool,
    ) {
        self.host_free(host);
    }
    /// Marks a pinned span retired without driver calls.
    fn retire_pin(&self, _own: &Self::Own, _host: u64) {}
    /// Polls deferred pinned spans once streams complete.
    fn drain_pins(&self, _own: &Self::Own, _lanes: &[usize]) {}
    /// Maps existing host memory for the device. Returns its address.
    fn register(&self, host: *mut c_void, size: usize) -> Result<u64, Error>;
    fn unregister(&self, host: *mut c_void);
    fn ipc_export(&self, ptr: u64) -> Result<IpcHandle, Error>;
    fn ipc_open(&self, handle: IpcHandle) -> Result<u64, Error>;
    fn ipc_close(&self, ptr: u64);
    fn occupancy(&self, kernel: Handle, threads: u32, shared: u32) -> Result<u32, Error>;
    /// Raises the dynamic shared memory limit on `kernel`.
    fn allow_shared(&self, _kernel: Handle, _shared: u32) -> Result<(), Error> {
        Ok(())
    }
    /// Static register and memory counts for `kernel`.
    fn stats(&self, _kernel: Handle) -> Option<KernelStats> {
        None
    }
    fn upload(&self, ptr: u64, bytes: &[u8]) -> Result<(), Error>;
    fn download(&self, ptr: u64, bytes: &mut [u8]) -> Result<(), Error>;
    /// Queues an async H2D copy on `stream`.
    fn upload_async(&self, ptr: u64, bytes: &[u8], _stream: Handle) -> Result<(), Error> {
        self.upload(ptr, bytes)
    }
    /// Queues an async D2H copy on `stream`.
    fn download_async(&self, ptr: u64, bytes: &mut [u8], _stream: Handle) -> Result<(), Error> {
        self.download(ptr, bytes)
    }
    fn copy_d2d(&self, dst: u64, src: u64, size: usize, stream: Handle) -> Result<(), Error>;
    fn zero(&self, ptr: u64, size: usize) -> Result<(), Error>;
    /// A timing event, recorded on the default stream.
    fn event(&self) -> Result<Handle, Error>;
    /// A non-timing event for cross-stream sync.
    fn sync_event(&self) -> Result<Handle, Error>;
    fn record_event(&self, event: Handle, stream: Handle) -> Result<(), Error>;
    fn wait_event(&self, stream: Handle, event: Handle) -> Result<(), Error>;
    /// Milliseconds from `from` to `to`, once both are done.
    fn elapsed(&self, from: Handle, to: Handle) -> Result<f32, Error>;
    /// The address of `module`'s global `name`, if it has one.
    fn global(&self, module: Handle, name: &CStr) -> Option<u64>;
    /// Ticks per second of the clock kernels read.
    fn ticks(_ctx: &Context<Self>) -> f64 {
        1e9
    }
    /// Image of `source`, and whether a pack supplied it.
    fn compile_image(
        ctx: &Context<Self>,
        name: &str,
        source: &str,
        flags: &[&str],
        allow_pack: bool,
    ) -> Result<(Vec<u8>, bool), Error>;
    /// Whether `compile_image` would find its image on disk.
    fn cached(_ctx: &Context<Self>, _name: &str, _source: &str) -> bool {
        false
    }

    /// Fills a handle through `f`, then checks its code.
    fn out(&self, what: &str, f: impl FnOnce(&mut Handle) -> c_int) -> Result<Handle, Error> {
        let mut handle = std::ptr::null_mut();
        let code = f(&mut handle);
        self.check(code, what).map(|_| handle)
    }

    /// Fills an int through `f`, then checks its code.
    fn int(&self, what: &str, f: impl FnOnce(&mut c_int) -> c_int) -> Result<c_int, Error> {
        let mut value = 0;
        let code = f(&mut value);
        self.check(code, what).map(|_| value)
    }

    /// Fails unless `ordinal` is below the count `f` reports.
    fn visible(&self, f: entry::Int, what: &str, ordinal: usize, kind: &str) -> Result<(), Error> {
        let count = self.int(what, |c| unsafe { f(c) })?;
        if ordinal < count as usize {
            return Ok(());
        }
        Err(Self::error(format!(
            "device ordinal {ordinal} out of range ({count} visible {kind} devices)"
        )))
    }

    /// The name `f` reports for `device`.
    fn device_name(&self, f: entry::Name, what: &str, device: c_int) -> Result<String, Error> {
        let mut buf = [0 as c_char; 256];
        self.check(unsafe { f(buf.as_mut_ptr(), 256, device) }, what)?;
        let name = unsafe { CStr::from_ptr(buf.as_ptr()) };
        Ok(name.to_string_lossy().into_owned())
    }
}

/// A device plus a cache of loaded modules.
pub struct Context<A: Api>(Arc<Inner<A>>);

impl<A: Api> Clone for Context<A> {
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

struct Inner<A: Api> {
    api: &'static A,
    own: A::Own,
    device: c_int,
    name: String,
    numa_node: Option<u32>,
    modules: Mutex<HashMap<u64, Arc<Module<A>>>>,
    /// Held through a capture, and by every other device call.
    exclusive: Mutex<()>,
    /// Events recorded since the last read, as addresses.
    stamps: Mutex<Vec<usize>>,
    /// Secondary execution lane streams, as addresses.
    lanes: Mutex<Vec<usize>>,
    /// Reusable cross-lane sync events, as addresses.
    lane_events: Mutex<Vec<usize>>,
    /// Made on first use.
    gate: Mutex<Option<Gate<A>>>,
    /// Tickets issued for queued async work on this context.
    queued: AtomicU64,
    /// Highest queued ticket known complete after `synchronize()`.
    finished: AtomicU64,
    /// Failed stream drains observed on this context.
    drain_failures: AtomicU64,
}

// The driver is thread-safe. Calls set the device first.
unsafe impl<A: Api> Send for Inner<A> {}
unsafe impl<A: Api> Sync for Inner<A> {}

impl<A: Api> Drop for Inner<A> {
    fn drop(&mut self) {
        // Modules must unload before their context goes.
        if self.api.set_current(&self.own, self.device).is_ok() {
            if let Ok(mut gate) = self.gate.lock() {
                gate.take();
            }
            if let Ok(mut lanes) = self.lanes.lock() {
                for s in lanes.drain(..) {
                    self.api.destroy(Kind::Stream, s as Handle);
                }
            }
            if let Ok(mut events) = self.lane_events.lock() {
                for e in events.drain(..) {
                    self.api.destroy(Kind::Event, e as Handle);
                }
            }
        }
        if let Ok(mut modules) = self.modules.lock() {
            modules.clear();
        }
        self.api.close(&self.own);
    }
}

impl<A: Api> Context<A> {
    pub(crate) fn made(
        api: &'static A,
        own: A::Own,
        device: c_int,
        name: String,
        numa_node: Option<u32>,
    ) -> Self {
        if let Some(node) = numa_node {
            crate::numa::bind_cpu(node);
        }
        Self(Arc::new(Inner {
            api,
            own,
            device,
            name,
            numa_node,
            modules: Mutex::new(HashMap::new()),
            exclusive: Mutex::new(()),
            stamps: Mutex::new(Vec::new()),
            lanes: Mutex::new(Vec::new()),
            lane_events: Mutex::new(Vec::new()),
            gate: Mutex::new(None),
            queued: AtomicU64::new(0),
            finished: AtomicU64::new(0),
            drain_failures: AtomicU64::new(0),
        }))
    }

    /// Narrows the calling thread to the device's NUMA CPUs.
    pub fn bind_numa(&self) {
        if let Some(node) = self.0.numa_node {
            crate::numa::bind_cpu(node);
        }
    }

    pub(crate) fn own(&self) -> &A::Own {
        &self.0.own
    }

    pub fn api(&self) -> &'static A {
        self.0.api
    }

    pub fn name(&self) -> &str {
        &self.0.name
    }

    #[cfg(feature = "rocm")]
    pub fn device(&self) -> c_int {
        self.0.device
    }

    /// Make this device current on the calling thread.
    pub fn set_current(&self) -> Result<(), Error> {
        self.0.api.set_current(&self.0.own, self.0.device)
    }

    /// The lock, unless this thread is the one capturing.
    fn hold(&self) -> Option<MutexGuard<'_, ()>> {
        match A::capturing().with(Cell::get).is_null() {
            true => Some(self.0.exclusive.lock().unwrap_or_else(|e| e.into_inner())),
            false => None,
        }
    }

    /// Runs `f` under the lock with this device current.
    fn locked<T>(&self, f: impl FnOnce(&'static A) -> Result<T, Error>) -> Result<T, Error> {
        let _hold = self.hold();
        self.set_current()?;
        f(self.0.api)
    }

    fn lane_handles(&self) -> Vec<usize> {
        self.0
            .lanes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    fn drain_if_retired(&self, api: &A) {
        if A::capturing().with(Cell::get).is_null() && api.has_retired_pins(&self.0.own) {
            api.drain_pins(&self.0.own, &self.lane_handles());
        }
    }

    fn stream_of(&self, api: &A, lane: u8) -> Result<Handle, Error> {
        if lane == 0 {
            return Ok(A::capturing().with(Cell::get));
        }
        let idx = (lane - 1) as usize;
        let mut lanes = self.0.lanes.lock().unwrap_or_else(|e| e.into_inner());
        while lanes.len() <= idx {
            // Copies and overlap yield to compute and comm.
            let stream = match lanes.len() + 1 >= COPY_LANE as usize {
                true => api.stream()?,
                false => api.stream_high()?,
            };
            lanes.push(stream as usize);
        }
        Ok(lanes[idx] as Handle)
    }

    fn event_of(&self, api: &A, slot: usize) -> Result<Handle, Error> {
        let mut events = self.0.lane_events.lock().unwrap_or_else(|e| e.into_inner());
        while events.len() <= slot {
            events.push(api.sync_event()? as usize);
        }
        Ok(events[slot] as Handle)
    }

    /// Selects the active execution lane on this thread.
    pub fn set_lane(&self, lane: u8) {
        A::active_lane().with(|c| c.set(lane));
    }

    /// Active execution lane on this thread.
    pub fn active_lane(&self) -> u8 {
        A::active_lane().with(Cell::get)
    }

    /// Records sync event `slot` on `lane`.
    pub fn record_lane(&self, lane: u8, slot: usize) -> Result<(), Error> {
        self.locked(|a| {
            let stream = self.stream_of(a, lane)?;
            let ev = self.event_of(a, slot)?;
            a.record_event(ev, stream)
        })
    }

    /// Makes `lane` wait on sync event `slot`.
    pub fn wait_lane(&self, lane: u8, slot: usize) -> Result<(), Error> {
        self.locked(|a| {
            let stream = self.stream_of(a, lane)?;
            let ev = self.event_of(a, slot)?;
            a.wait_event(stream, ev)
        })
    }

    /// Copies pinned `bytes` to the device on the active lane.
    pub fn queue_upload(&self, ptr: u64, bytes: &[u8]) -> Result<(), Error> {
        self.locked(|a| {
            a.on_write(&self.0.own, ptr, bytes.len());
            let stream = self.stream_of(a, A::active_lane().with(Cell::get))?;
            a.upload_async(ptr, bytes, stream)
        })
    }

    /// Copies device bytes to pinned `bytes` on the active lane.
    pub fn queue_download(&self, ptr: u64, bytes: &mut [u8]) -> Result<(), Error> {
        self.locked(|a| {
            let stream = self.stream_of(a, A::active_lane().with(Cell::get))?;
            a.download_async(ptr, bytes, stream)
        })
    }

    /// Records a timing event after the work queued so far.
    pub fn stamp(&self) -> Result<(), Error> {
        let event = self.locked(|a| a.event())?;
        let mut stamps = self.0.stamps.lock().unwrap_or_else(|e| e.into_inner());
        stamps.push(event as usize);
        Ok(())
    }

    /// Seconds between each pair of stamps. Waits, then frees all.
    pub fn stamps(&self) -> Result<Vec<f64>, Error> {
        self.synchronize()?;
        let taken = std::mem::take(&mut *self.0.stamps.lock().unwrap_or_else(|e| e.into_inner()));
        let events: Vec<Handle> = taken.into_iter().map(|e| e as Handle).collect();
        let gaps = self.locked(|a| {
            let pairs = events.windows(2);
            let ms: Result<Vec<f32>, Error> = pairs.map(|w| a.elapsed(w[0], w[1])).collect();
            for e in &events {
                a.destroy(Kind::Event, *e);
            }
            ms
        })?;
        Ok(gaps.into_iter().map(|ms| ms as f64 / 1e3).collect())
    }

    /// The device address of `kernel`'s module global `name`.
    pub fn global(&self, kernel: &Kernel<A>, name: &str) -> Result<Option<u64>, Error> {
        let name = CString::new(name).map_err(|e| A::error(format!("global {name:?}: {e}")))?;
        let module = kernel._module.raw;
        self.locked(|a| Ok(a.global(module, &name)))
    }

    /// Holds the default stream until `release`.
    pub fn gate(&self) -> Result<(), Error> {
        let mut gate = self.0.gate.lock().unwrap_or_else(|e| e.into_inner());
        let _hold = self.hold();
        self.set_current()?;
        if gate.is_none() {
            *gate = Some(Gate::new(self)?);
        }
        gate.as_ref().map_or(Ok(()), Gate::close)
    }

    /// Lets the default stream run past the gate.
    pub fn release(&self) {
        let gate = self.0.gate.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(gate) = gate.as_ref() {
            gate.open();
        }
    }

    /// Runs `record` and keeps its launches as one graph.
    pub fn capture<E: From<Error>>(
        &self,
        record: impl FnOnce() -> Result<(), E>,
    ) -> Result<Graph<A>, E> {
        self.capture_l2((0, 0, 0), record)
    }

    /// Runs `record` with an L2 persistence window into one graph.
    pub fn capture_l2<E: From<Error>>(
        &self,
        l2: (u64, usize, usize),
        record: impl FnOnce() -> Result<(), E>,
    ) -> Result<Graph<A>, E> {
        struct CaptureGuard<A: Api> {
            api: &'static A,
            stream: Handle,
            graph: Handle,
            active: bool,
            prev_lane: u8,
        }
        impl<A: Api> Drop for CaptureGuard<A> {
            fn drop(&mut self) {
                if self.active {
                    A::active_lane().with(|c| c.set(self.prev_lane));
                    A::capturing().with(|c| c.set(std::ptr::null_mut()));
                    let _ = self.api.end_capture(self.stream, &mut self.graph);
                }
                if !self.graph.is_null() {
                    self.api.destroy(Kind::Graph, self.graph);
                }
                if !self.stream.is_null() {
                    self.api.destroy(Kind::Stream, self.stream);
                }
            }
        }
        let _l2 = self.lock_l2();
        let _hold = self.hold();
        self.set_current()?;
        let api = self.0.api;
        let prev_lane = A::active_lane().with(Cell::get);
        let mut guard = CaptureGuard {
            api,
            stream: api.stream()?,
            graph: std::ptr::null_mut(),
            active: false,
            prev_lane,
        };
        api.apply_capture_l2_persist(&self.0.own, guard.stream, l2)?;
        api.begin_capture(guard.stream)?;
        guard.active = true;
        A::capturing().with(|c| c.set(guard.stream));
        A::active_lane().with(|c| c.set(0));
        let recorded = record();
        guard.active = false;
        A::active_lane().with(|c| c.set(prev_lane));
        A::capturing().with(|c| c.set(std::ptr::null_mut()));
        // The capture ends either way, or the stream stays stuck.
        let ended = api.end_capture(guard.stream, &mut guard.graph);
        self.drain_if_retired(api);
        recorded.and(ended.map_err(E::from))?;
        let exec = api.instantiate(guard.graph)?;
        drop(guard);
        Ok(Graph::new(api, exec))
    }

    /// Runs a captured graph on the active lane.
    pub fn replay(&self, graph: &Graph<A>) -> Result<(), Error> {
        self.set_current()?;
        self.0.api.before_replay(&self.0.own)?;
        let stream = self.stream_of(self.0.api, A::active_lane().with(Cell::get))?;
        self.0.api.replay(graph.exec, stream)
    }

    /// Load a code image, reusing identical images.
    pub fn load_module(&self, image: &[u8]) -> Result<Arc<Module<A>>, Error> {
        let key = image_hash(image);
        if let Some(existing) = self.0.modules.lock().unwrap().get(&key) {
            return Ok(Arc::clone(existing));
        }
        self.set_current()?;
        let module = Arc::new(Module {
            api: self.0.api,
            raw: self.0.api.load(image)?,
        });
        self.0
            .modules
            .lock()
            .unwrap()
            .insert(key, Arc::clone(&module));
        Ok(module)
    }

    /// Pinned host memory the device maps: (host, device).
    pub fn pin(&self, size: usize) -> Result<(u64, u64), Error> {
        let _policy = crate::numa::prefer(self.0.numa_node);
        self.locked(|a| {
            let can_sync = A::capturing().with(Cell::get).is_null();
            let lanes = self.lane_handles();
            let (host, dev) = a.pin_alloc(&self.0.own, self.0.device, size, &lanes, can_sync)?;
            a.on_pin(&self.0.own, host, dev, size);
            Ok((host, dev))
        })
    }

    /// Pinned host memory via the legacy host allocator, bypassing VMM.
    pub fn pin_fallback(&self, size: usize) -> Result<(u64, u64), Error> {
        let _policy = crate::numa::prefer(self.0.numa_node);
        self.locked(|a| {
            self.drain_if_retired(a);
            let (host, dev) = a.host_alloc(size)?;
            a.on_pin(&self.0.own, host, dev, size);
            Ok((host, dev))
        })
    }

    pub fn unpin(&self, host: u64) {
        let can_sync = A::capturing().with(Cell::get).is_null();
        let _hold = self.hold();
        if self.set_current().is_err() {
            self.0.api.retire_pin(&self.0.own, host);
            return;
        }
        let lanes = self.lane_handles();
        self.0.api.on_unpin(&self.0.own, host);
        self.0
            .api
            .pin_free(&self.0.own, self.0.device, host, &lanes, can_sync);
    }

    /// Maps `size` bytes at `host` for the device.
    pub fn register(&self, host: *mut u8, size: usize) -> Result<u64, Error> {
        self.locked(|a| a.register(host.cast(), size))
    }

    pub fn unregister(&self, host: *mut u8) {
        let _hold = self.hold();
        if self.set_current().is_ok() {
            self.0.api.unregister(host.cast());
        }
    }

    pub fn ipc_export(&self, ptr: u64) -> Result<IpcHandle, Error> {
        self.locked(|a| a.ipc_export(ptr))
    }

    pub fn ipc_open(&self, handle: IpcHandle) -> Result<u64, Error> {
        self.locked(|a| a.ipc_open(handle))
    }

    pub fn ipc_close(&self, ptr: u64) {
        let _hold = self.hold();
        if self.set_current().is_ok() {
            self.0.api.ipc_close(ptr);
        }
    }

    /// Blocks of `kernel` one unit holds at once.
    pub fn resident(&self, kernel: &Kernel<A>, threads: u32, shared: u32) -> Result<u32, Error> {
        self.locked(|a| {
            Self::opt_in(a, kernel, shared)?;
            a.occupancy(kernel.raw, threads, shared)
        })
    }

    fn opt_in(api: &A, kernel: &Kernel<A>, shared: u32) -> Result<(), Error> {
        if shared <= kernel.shared.load(Ordering::Relaxed) {
            return Ok(());
        }
        api.allow_shared(kernel.raw, shared)?;
        kernel.shared.store(shared, Ordering::Relaxed);
        Ok(())
    }

    /// Static register and memory counts for `kernel`.
    pub fn stats(&self, kernel: &Kernel<A>) -> Option<KernelStats> {
        self.locked(|a| Ok(a.stats(kernel.raw))).ok().flatten()
    }

    /// Compile for this device and resolve `entry`.
    pub fn compile_kernel(&self, source: &str, entry: &str) -> Result<Kernel<A>, Error> {
        self.compile_kernel_with(source, entry, &[])
    }

    /// Compile with extra flags and resolve `entry`.
    pub(crate) fn compile_kernel_with(
        &self,
        source: &str,
        entry: &str,
        flags: &[&str],
    ) -> Result<Kernel<A>, Error> {
        let (image, from_pack) = A::compile_image(self, entry, source, flags, flags.is_empty())?;
        match self.load_module(&image).and_then(|m| m.function(entry)) {
            Ok(kernel) => Ok(kernel),
            Err(_) if from_pack => {
                let (image, _) = A::compile_image(self, entry, source, flags, false)?;
                self.load_module(&image)?.function(entry)
            }
            Err(err) => Err(err),
        }
    }
}

/// Clears this thread's programmatic-launch flag on exit.
struct ClearPdl<A: Api>(std::marker::PhantomData<A>);

impl<A: Api> Drop for ClearPdl<A> {
    fn drop(&mut self) {
        A::programmatic(false);
    }
}

impl<A: Api> Launch for Context<A> {
    type Kernel = Kernel<A>;

    fn launch(
        &self,
        kernel: &Kernel<A>,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared_bytes: u32,
        args: &mut KernelArgs,
    ) -> Result<(), Error> {
        let _clear = ClearPdl::<A>(std::marker::PhantomData);
        self.locked(|api| {
            Self::opt_in(api, kernel, shared_bytes)?;
            let stream = self.stream_of(api, A::active_lane().with(Cell::get))?;
            api.launch_with(
                &self.0.own,
                kernel,
                LaunchSpec {
                    grid: [grid.0, grid.1, grid.2],
                    block: [block.0, block.1, block.2],
                    shared_bytes,
                    stream,
                },
                args,
            )
        })
    }

    fn launch_apart(
        &self,
        kernel: &Kernel<A>,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        args: &mut KernelArgs,
    ) -> Result<Box<dyn launch::Apart>, Error> {
        A::programmatic(false);
        self.locked(|api| {
            self.drain_if_retired(api);
            let stream = shared::Stream::new(api, api.stream()?);
            let mut params = args.pointers();
            api.launch(&Call {
                kernel: kernel.raw,
                grid: [grid.0, grid.1, grid.2],
                block: [block.0, block.1, block.2],
                shared_bytes: 0,
                stream: stream.raw,
                params: params.as_mut_ptr(),
            })?;
            let untracked_id = api.on_apart(&self.0.own, stream.raw);
            Ok(
                Box::new(shared::Apart::new(self.clone(), stream, untracked_id))
                    as Box<dyn launch::Apart>,
            )
        })
    }
}

/// A loaded module, unloaded when its last kernel drops.
pub struct Module<A: Api> {
    api: &'static A,
    raw: Handle,
}

impl<A: Api> Module<A> {
    pub fn function(self: &Arc<Self>, name: &str) -> Result<Kernel<A>, Error> {
        let c_name = CString::new(name)
            .map_err(|e| A::error(format!("kernel name {name:?} has a NUL: {e}")))?;
        let raw = self.api.function(self.raw, &c_name).map_err(|e| match e {
            // The bare driver error does not name the entry.
            Error::Cuda(msg) => A::error(format!("{msg} for entry {name:?}")),
            #[cfg(feature = "rocm")]
            Error::Rocm(msg) => A::error(format!("{msg} for entry {name:?}")),
            other => other,
        })?;
        Ok(Kernel {
            _module: Arc::clone(self),
            raw,
            name: Arc::from(name),
            shared: Arc::new(AtomicU32::new(DEFAULT_SHARED)),
        })
    }
}

/// Dynamic shared memory available before opt-in.
const DEFAULT_SHARED: u32 = 48 * 1024;

// Thread-safe for the same reason as `Inner`.
unsafe impl<A: Api> Send for Module<A> {}
unsafe impl<A: Api> Sync for Module<A> {}

impl<A: Api> Drop for Module<A> {
    fn drop(&mut self) {
        self.api.destroy(Kind::Module, self.raw);
    }
}

/// A resolved kernel entry point that keeps its module alive.
pub struct Kernel<A: Api> {
    /// Holding it keeps the module loaded.
    _module: Arc<Module<A>>,
    pub(crate) raw: Handle,
    name: Arc<str>,
    /// Highest dynamic shared size already opted into.
    shared: Arc<AtomicU32>,
}

#[cfg(feature = "rocm")]
impl<A: Api> Kernel<A> {
    pub(crate) fn module_raw(&self) -> Handle {
        self._module.raw
    }

    pub(crate) fn name(&self) -> &str {
        &self.name
    }
}

impl<A: Api> Clone for Kernel<A> {
    fn clone(&self) -> Self {
        Self {
            _module: Arc::clone(&self._module),
            raw: self.raw,
            name: Arc::clone(&self.name),
            shared: Arc::clone(&self.shared),
        }
    }
}

// Thread-safe like `Inner`, and the Arc keeps the module alive.
unsafe impl<A: Api> Send for Kernel<A> {}
unsafe impl<A: Api> Sync for Kernel<A> {}

mod shared;
pub use shared::Graph;
pub(crate) use shared::shared_api;

/// Bytes a second from clock in kHz and bus bits.
pub(crate) fn bandwidth(clock_khz: i32, bus_bits: i32) -> f64 {
    // Memory moves on both clock edges.
    2.0 * clock_khz as f64 * 1e3 * bus_bits as f64 / 8.0
}

/// A device's memory. Integrated devices may use all host memory.
pub(crate) fn device_memory(total: u64, integrated: bool) -> u64 {
    match integrated {
        true => total.max(crate::platform::host_memory()),
        false => total,
    }
}
