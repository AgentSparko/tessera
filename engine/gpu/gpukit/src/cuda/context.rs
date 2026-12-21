//! The CUDA driver behind the shared context.

use std::cell::Cell;
use std::ffi::c_int;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use super::driver::{
    self, AccessPolicyWindow, CU_ACCESS_PROPERTY_NORMAL, CU_ACCESS_PROPERTY_PERSISTING,
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
    CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH, CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID,
    CU_DEVICE_ATTRIBUTE_HOST_NUMA_VMM, CU_DEVICE_ATTRIBUTE_INTEGRATED,
    CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE,
    CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE,
    CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK,
    CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
    CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK, CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE,
    CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, CU_DEVICE_ATTRIBUTE_VMM_SUPPORTED,
    CU_DEVICE_ATTRIBUTE_WARP_SIZE, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
    CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION, CU_LIMIT_PERSISTING_L2_CACHE_SIZE,
    CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW, CU_STREAM_CAPTURE_MODE_RELAXED,
    CU_STREAM_NON_BLOCKING, CUcontext, Driver, HostNuma, LaunchAttribute, LaunchConfig,
    StreamAttrValue,
};
use super::{HostNumaVmm, has_stranded, retain_stranded, retry_global_stranded};
use crate::api::{self, Api, Call, Handle};
use crate::backend::Backend;
use crate::cache;
use crate::platform::{Asked, Platform};
use crate::{Error, Limits};

pub use crate::api::ContextConfig;

/// A CUDA context plus a cache of loaded modules.
pub type Context = api::Context<Driver>;
pub type Kernel = api::Kernel<Driver>;

#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub(super) struct L2Window {
    pub(super) base_ptr: u64,
    pub(super) window_bytes: usize,
    pub(super) persist_bytes: usize,
}

impl L2Window {
    pub(super) const fn new(base_ptr: u64, window_bytes: usize, persist_bytes: usize) -> Self {
        Self {
            base_ptr,
            window_bytes,
            persist_bytes,
        }
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct L2PersistState {
    limit_bytes: Option<usize>,
    window: L2Window,
    lines_active: bool,
}

impl L2PersistState {
    /// Returns `(set_limit, reset_lines)` needed before applying `want`.
    pub(super) fn transition(&self, want: L2Window) -> (bool, bool) {
        (
            self.limit_bytes != Some(want.persist_bytes),
            self.lines_active && want.persist_bytes == 0,
        )
    }

    pub(super) fn unchanged(&self, want: L2Window) -> bool {
        self.limit_bytes == Some(want.persist_bytes)
            && self.window == want
            && (want.persist_bytes != 0 || !self.lines_active)
    }

    pub(super) fn commit(&mut self, want: L2Window) {
        self.limit_bytes = Some(want.persist_bytes);
        self.window = want;
        self.lines_active = want.persist_bytes > 0;
    }
}

fn l2_stream_attr(w: L2Window) -> StreamAttrValue {
    let window = if w.persist_bytes == 0 || w.window_bytes == 0 || w.base_ptr == 0 {
        AccessPolicyWindow {
            base_ptr: std::ptr::null_mut(),
            num_bytes: 0,
            hit_ratio: 0.0,
            hit_prop: CU_ACCESS_PROPERTY_NORMAL,
            miss_prop: CU_ACCESS_PROPERTY_NORMAL,
            pad: 0,
        }
    } else {
        let ratio = (w.persist_bytes as f64 / w.window_bytes as f64).clamp(0.0, 1.0) as f32;
        AccessPolicyWindow {
            base_ptr: w.base_ptr as *mut std::ffi::c_void,
            num_bytes: w.window_bytes,
            hit_ratio: ratio,
            hit_prop: CU_ACCESS_PROPERTY_PERSISTING,
            miss_prop: CU_ACCESS_PROPERTY_NORMAL,
            pad: 0,
        }
    };
    StreamAttrValue {
        window,
        pad: [0; 4],
    }
}

/// Driver context, capabilities and carveout state.
pub struct Own {
    raw: CUcontext,
    device: c_int,
    compute_capability: (i32, i32),
    platform: Platform,
    host_numa: Mutex<HostNuma>,
    host_numa_enabled: AtomicBool,
    host_numa_live: AtomicUsize,
    host_numa_retired: AtomicUsize,
    host_numa_apart: AtomicUsize,
    attic: Mutex<crate::attic::Session>,
    attic_live: AtomicUsize,
    max_persisting_l2: usize,
    max_access_window: usize,
    l2_persist: Mutex<L2PersistState>,
}

// SAFETY: driver context is thread-safe per device.
unsafe impl Send for Own {}
unsafe impl Sync for Own {}

impl Context {
    /// Initialize the driver and open a context on one device.
    pub fn new(config: ContextConfig) -> Result<Self, Error> {
        let driver = driver::driver()?;
        driver.check(unsafe { (driver.cu_init)(0) }, "cuInit")?;
        let (count, ordinal) = (driver.cu_device_get_count, config.device_ordinal);
        driver.visible(count, "cuDeviceGetCount", ordinal, "CUDA")?;
        let device_count = driver.int("cuDeviceGetCount", |n| unsafe { (count)(n) })?;
        let device = driver.int("cuDeviceGet", |d| unsafe {
            (driver.cu_device_get)(d, ordinal as c_int)
        })?;

        let mut raw: CUcontext = std::ptr::null_mut();
        driver.check(
            unsafe { (driver.cu_ctx_create)(&mut raw, 0, device) },
            "cuCtxCreate",
        )?;
        let get_name = driver.cu_device_get_name;
        let name = driver.device_name(get_name, "cuDeviceGetName", device)?;

        let attr = |a| {
            driver.int("cuDeviceGetAttribute", |v| unsafe {
                (driver.cu_device_get_attribute)(v, a, device)
            })
        };
        let major = attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?;
        let minor = attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?;
        let group_bytes = attr(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK)? as usize;
        let dynamic_group_bytes = attr(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)
            .map(|v| v as usize)
            .unwrap_or(group_bytes);
        let limits = Limits {
            lanes: attr(CU_DEVICE_ATTRIBUTE_WARP_SIZE)? as usize,
            group_bytes,
            dynamic_group_bytes,
            group_threads: attr(CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK)? as usize,
            compiler: true,
            pdl: false,
            msl_bfloat: false,
            tensor_ops: false,
            max_buffer_bytes: None,
        };
        let version = driver.int("cuDriverGetVersion", |v| unsafe {
            (driver.cu_driver_get_version)(v)
        });
        let mut total: usize = 0;
        let asked = unsafe { (driver.cu_device_total_mem)(&mut total, device) };
        driver.check(asked, "cuDeviceTotalMem")?;
        let integrated = attr(CU_DEVICE_ATTRIBUTE_INTEGRATED)? != 0;
        let platform = Platform::new(Asked {
            backend: crate::backend::Backend::Cuda.name(),
            arch: format!("sm_{major}{minor}"),
            name: name.clone(),
            // 13000 is `13.0`.
            driver: version.map(|v| format!("{}.{}", v / 1000, (v % 1000) / 10))?,
            limits,
            units: attr(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)? as usize,
            bandwidth: api::bandwidth(
                attr(CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE)?,
                attr(CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH)?,
            ),
            integrated,
            memory: api::device_memory(total as u64, integrated),
        });
        let max_persisting_l2 = attr(CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE)
            .ok()
            .filter(|&v| v > 0)
            .map_or(0, |v| v as usize);
        let max_access_window = attr(CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE)
            .ok()
            .filter(|&v| v > 0)
            .map_or(0, |v| v as usize);
        let pci = driver
            .device_name(
                driver.cu_device_get_pci_bus_id,
                "cuDeviceGetPCIBusId",
                device,
            )
            .ok();
        let numa = pci.as_deref().and_then(crate::numa::device_node);
        let numa_id = attr(CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID)
            .ok()
            .filter(|&id| id >= 0)
            .or_else(|| numa.map(|n| n as c_int));
        let vmm_ok = attr(CU_DEVICE_ATTRIBUTE_VMM_SUPPORTED).is_ok_and(|v| v != 0);
        let host_numa_ok = integrated
            && device_count == 1
            && vmm_ok
            && numa_id.is_some()
            && match attr(CU_DEVICE_ATTRIBUTE_HOST_NUMA_VMM) {
                Ok(v) => v != 0,
                Err(_) => true,
            };
        let host_numa_ready = host_numa_ok && driver::vmm_table().is_some();
        let own = Own {
            raw,
            device,
            compute_capability: (major, minor),
            platform,
            host_numa: Mutex::new(HostNuma::new(host_numa_ready, numa_id.unwrap_or(0))),
            host_numa_enabled: AtomicBool::new(host_numa_ready),
            host_numa_live: AtomicUsize::new(0),
            host_numa_retired: AtomicUsize::new(0),
            host_numa_apart: AtomicUsize::new(0),
            attic: Mutex::new(crate::attic::Session::default()),
            attic_live: AtomicUsize::new(0),
            max_persisting_l2,
            max_access_window,
            l2_persist: Mutex::new(L2PersistState::default()),
        };
        Ok(Self::made(driver, own, device, name, numa))
    }

    /// The device as asked, with its table row.
    pub fn platform(&self) -> Platform {
        self.own().platform.clone()
    }

    /// (major, minor), e.g. (12, 1) for sm_121.
    pub fn compute_capability(&self) -> (i32, i32) {
        self.own().compute_capability
    }
}

thread_local! {
    /// Whether this thread's next launch may overlap the last.
    static PROGRAMMATIC: Cell<bool> = const { Cell::new(false) };
}

impl Driver {
    pub(super) fn streams_not_capturing(&self, lanes: &[usize]) -> bool {
        let all = std::iter::once(std::ptr::null_mut()).chain(lanes.iter().map(|&s| s as Handle));
        for stream in all {
            let mut status: c_int = 0;
            let rc = unsafe { (self.cu_stream_is_capturing)(stream, &mut status) };
            if rc != driver::CUDA_SUCCESS || status != driver::CU_STREAM_CAPTURE_STATUS_NONE {
                return false;
            }
        }
        true
    }

    fn flush_retired_hosts(&self, own: &Own) {
        if own.host_numa_retired.load(Ordering::Acquire) == 0 {
            return;
        }
        let hosts = {
            let mut pool = own.host_numa.lock().unwrap_or_else(|e| e.into_inner());
            let hosts = pool.take_retired_hosts();
            own.host_numa_retired
                .store(pool.retired_count(), Ordering::Release);
            hosts
        };
        let mut failed = Vec::new();
        for host in hosts {
            let rc = unsafe { (self.cu_mem_free_host)(host as *mut std::ffi::c_void) };
            if rc != driver::CUDA_SUCCESS {
                failed.push(host);
            }
        }
        if !failed.is_empty() {
            let mut pool = own.host_numa.lock().unwrap_or_else(|e| e.into_inner());
            for host in failed {
                pool.retire_host(host);
            }
            own.host_numa_retired
                .store(pool.retired_count(), Ordering::Release);
        }
    }

    fn sync_numa(own: &Own, pool: &HostNuma) {
        own.host_numa_enabled
            .store(pool.can_use(), Ordering::Release);
        own.host_numa_live.store(pool.tracked(), Ordering::Release);
        own.host_numa_retired
            .store(pool.retired_count(), Ordering::Release);
        own.host_numa_apart
            .store(pool.apart_count(), Ordering::Release);
    }

    fn host_vmm<'a>(
        &'a self,
        table: &'static driver::VmmTable,
        streams: &'a [usize],
        can_sync: bool,
    ) -> HostNumaVmm<'a> {
        HostNumaVmm {
            driver: self,
            table,
            streams,
            can_sync,
        }
    }

    /// A launch that may overlap the kernel before it.
    fn overlap(&self, call: &Call) -> Result<(), Error> {
        let mut attr = LaunchAttribute {
            id: CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION,
            pad: 0,
            value: [1, 0, 0, 0, 0, 0, 0, 0],
        };
        let config = LaunchConfig {
            grid: call.grid,
            block: call.block,
            shared_bytes: call.shared_bytes,
            pad: 0,
            stream: call.stream,
            attrs: &mut attr,
            attr_count: 1,
            pad2: 0,
        };
        let null = std::ptr::null_mut();
        let code = unsafe { (self.cu_launch_kernel_ex)(&config, call.kernel, call.params, null) };
        self.check(code, "cuLaunchKernelEx")
    }

    fn clamp_l2(&self, own: &Own, l2: (u64, usize, usize)) -> L2Window {
        if own.max_persisting_l2 == 0
            || own.max_access_window == 0
            || l2.0 == 0
            || l2.1 == 0
            || l2.2 == 0
        {
            return L2Window::default();
        }
        L2Window::new(
            l2.0,
            l2.1.min(own.max_access_window),
            l2.2.min(own.max_persisting_l2),
        )
    }

    fn sync_l2_limit(&self, cur: &mut L2PersistState, want: L2Window) -> Result<(), Error> {
        let (set_limit, reset_lines) = cur.transition(want);
        if set_limit {
            let code = unsafe {
                (self.cu_ctx_set_limit)(CU_LIMIT_PERSISTING_L2_CACHE_SIZE, want.persist_bytes)
            };
            self.check(code, "cuCtxSetLimit")?;
            cur.limit_bytes = Some(want.persist_bytes);
        }
        if reset_lines {
            let code = unsafe { (self.cu_ctx_reset_persisting_l2_cache)() };
            self.check(code, "cuCtxResetPersistingL2Cache")?;
            cur.lines_active = false;
        }
        Ok(())
    }
}

impl Api for Driver {
    type Own = Own;

    const BACKEND: Backend = Backend::Cuda;

    api::shared_api! {
        context: Context,
        error: Error::Cuda,
        check: Driver::check,
        synchronize: (cu_stream_synchronize, "cuStreamSynchronize"),
        begin_capture: (
            cu_stream_begin_capture, "cuStreamBeginCapture", CU_STREAM_CAPTURE_MODE_RELAXED
        ),
        end_capture: (cu_stream_end_capture, "cuStreamEndCapture"),
        replay: (cu_graph_launch, "cuGraphLaunch"),
        unload: (cu_module_unload, cu_graph_exec_destroy, cu_graph_destroy, cu_stream_destroy),
        events: (
            cu_event_create,
            cu_event_record,
            cu_stream_wait_event,
            cu_event_elapsed_time,
            cu_event_destroy
        ),
        global: cu_module_get_global,
        load: (cu_module_load_data, "cuModuleLoadData"),
        function: (cu_module_get_function, "cuModuleGetFunction"),
        alloc: (cu_mem_alloc, "cuMemAlloc"),
        free: cu_mem_free,
        free_memory: (cu_mem_get_info, "cuMemGetInfo"),
        host_alloc: (
            cu_mem_host_alloc, "cuMemHostAlloc", driver::CU_MEMHOSTALLOC_DEVICEMAP,
            cu_mem_host_get_device_pointer, "cuMemHostGetDevicePointer"
        ),
        host_free: cu_mem_free_host,
        register: (
            cu_mem_host_register, "cuMemHostRegister", driver::CU_MEMHOSTREGISTER_DEVICEMAP,
            cu_mem_host_unregister
        ),
        ipc: (
            cu_ipc_get_mem_handle, "cuIpcGetMemHandle",
            cu_ipc_open_mem_handle, "cuIpcOpenMemHandle",
            driver::CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS,
            cu_ipc_close_mem_handle
        ),
        occupancy: (cu_occupancy, "cuOccupancyMaxActiveBlocksPerMultiprocessor"),
        func_attr: (cu_func_get_attribute, "cuFuncGetAttribute"),
        zero: (cu_memset_d8, "cuMemsetD8"),
    }

    fn programmatic(on: bool) {
        PROGRAMMATIC.with(|p| p.set(on));
    }

    fn attic_bytes(&self, own: &Own, ptr: u64) -> u64 {
        own.attic
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .carve_of(ptr)
    }

    fn alloc_kept(&self, own: &Own, device: c_int, size: usize) -> Result<u64, Error> {
        let cfg = crate::attic::current();
        if cfg.is_some() {
            let vmm = driver::CudaVmm {
                driver: self,
                table: driver::vmm_table(),
                device,
            };
            let mut session = own.attic.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(va) = session.alloc(cfg.as_ref(), &vmm, size) {
                own.attic_live.fetch_add(1, Ordering::Relaxed);
                return Ok(va);
            }
        }
        self.alloc(size)
    }

    fn free_ptr(&self, own: &Own, device: c_int, ptr: u64) {
        if own.attic_live.load(Ordering::Relaxed) > 0 {
            let vmm = driver::CudaVmm {
                driver: self,
                table: driver::vmm_table(),
                device,
            };
            let mut session = own.attic.lock().unwrap_or_else(|e| e.into_inner());
            if session.free(&vmm, ptr) {
                own.attic_live.fetch_sub(1, Ordering::Relaxed);
                return;
            }
        }
        self.free(ptr);
    }

    fn has_retired_pins(&self, own: &Own) -> bool {
        own.host_numa_retired.load(Ordering::Acquire) > 0
            || own.host_numa_apart.load(Ordering::Acquire) > 0
            || has_stranded()
    }

    fn on_apart(&self, own: &Own, stream: Handle) -> Option<u64> {
        if !own.host_numa_enabled.load(Ordering::Acquire)
            && own.host_numa_live.load(Ordering::Acquire) == 0
        {
            return None;
        }
        let mut ev: Handle = std::ptr::null_mut();
        let ok = unsafe {
            (self.cu_event_create)(&mut ev, driver::CU_EVENT_DISABLE_TIMING) == driver::CUDA_SUCCESS
                && !ev.is_null()
                && (self.cu_event_record)(ev, stream) == driver::CUDA_SUCCESS
        };
        let mut pool = own.host_numa.lock().unwrap_or_else(|e| e.into_inner());
        let untracked = match ok {
            true => {
                pool.track_apart(ev as usize);
                None
            }
            false => {
                if !ev.is_null() {
                    unsafe { (self.cu_event_destroy)(ev) };
                }
                Some(pool.mark_apart_untracked())
            }
        };
        own.host_numa_apart
            .store(pool.apart_count(), Ordering::Release);
        untracked
    }

    fn on_apart_done(&self, own: &Own, id: u64) {
        let mut pool = own.host_numa.lock().unwrap_or_else(|e| e.into_inner());
        pool.clear_apart_untracked(id);
        own.host_numa_apart
            .store(pool.apart_count(), Ordering::Release);
    }

    fn on_apart_drop(&self, own: &Own, id: u64, stream: Handle) {
        let mut pool = own.host_numa.lock().unwrap_or_else(|e| e.into_inner());
        pool.defer_apart_stream(id, stream as usize);
        own.host_numa_apart
            .store(pool.apart_count(), Ordering::Release);
    }

    fn pin_alloc(
        &self,
        own: &Own,
        device: c_int,
        size: usize,
        lanes: &[usize],
        can_sync: bool,
    ) -> Result<(u64, u64), Error> {
        let safe = can_sync && self.streams_not_capturing(lanes);
        if safe {
            self.flush_retired_hosts(own);
        }
        let active = own.host_numa_enabled.load(Ordering::Acquire) || self.has_retired_pins(own);
        if active && let Some(table) = driver::vmm_table() {
            let vmm = self.host_vmm(table, lanes, safe);
            if safe {
                retry_global_stranded(&vmm);
            }
            let mut pool = own.host_numa.lock().unwrap_or_else(|e| e.into_inner());
            let allocated = pool.alloc(&vmm, device, size);
            Self::sync_numa(own, &pool);
            if let Some(va) = allocated {
                return Ok((va, va));
            }
        }
        self.host_alloc(size)
    }

    fn pin_free(&self, own: &Own, _device: c_int, host: u64, lanes: &[usize], can_sync: bool) {
        let safe = can_sync && self.streams_not_capturing(lanes);
        if !safe {
            self.retire_pin(own, host);
            return;
        }
        self.flush_retired_hosts(own);
        let active = own.host_numa_live.load(Ordering::Acquire) > 0 || self.has_retired_pins(own);
        if active && let Some(table) = driver::vmm_table() {
            let vmm = self.host_vmm(table, lanes, true);
            retry_global_stranded(&vmm);
            let mut pool = own.host_numa.lock().unwrap_or_else(|e| e.into_inner());
            let owned = pool.free(&vmm, host);
            Self::sync_numa(own, &pool);
            if owned {
                return;
            }
        }
        self.host_free(host);
    }

    fn retire_pin(&self, own: &Own, host: u64) {
        let mut pool = own.host_numa.lock().unwrap_or_else(|e| e.into_inner());
        if !pool.retire(host) {
            pool.retire_host(host);
        }
        Self::sync_numa(own, &pool);
    }

    fn drain_pins(&self, own: &Own, lanes: &[usize]) {
        if !self.has_retired_pins(own) {
            return;
        }
        let safe = self.streams_not_capturing(lanes);
        if safe {
            self.flush_retired_hosts(own);
        }
        if let Some(table) = driver::vmm_table() {
            let vmm = self.host_vmm(table, lanes, safe);
            if safe {
                retry_global_stranded(&vmm);
            }
            let mut pool = own.host_numa.lock().unwrap_or_else(|e| e.into_inner());
            pool.poll_retired(&vmm);
            Self::sync_numa(own, &pool);
        }
    }

    fn close(&self, own: &Own) {
        let current = self.set_current(own, own.device).is_ok();
        if own.attic_live.load(Ordering::Relaxed) > 0 && current {
            let vmm = driver::CudaVmm {
                driver: self,
                table: driver::vmm_table(),
                device: own.device,
            };
            let mut session = own.attic.lock().unwrap_or_else(|e| e.into_inner());
            session.release_all(&vmm);
            own.attic_live.store(0, Ordering::Relaxed);
        }
        if current {
            self.flush_retired_hosts(own);
        }
        let table = driver::vmm_table();
        let has_numa = own.host_numa_live.load(Ordering::Acquire) > 0
            || own.host_numa_retired.load(Ordering::Acquire) > 0
            || own.host_numa_apart.load(Ordering::Acquire) > 0;
        if has_numa
            && current
            && let Some(table) = table
        {
            let vmm = self.host_vmm(table, &[], false);
            let mut pool = own.host_numa.lock().unwrap_or_else(|e| e.into_inner());
            pool.poll_retired(&vmm);
            pool.destroy_events(&vmm);
            Self::sync_numa(own, &pool);
        }
        let destroyed = unsafe { (self.cu_ctx_destroy)(own.raw) } == driver::CUDA_SUCCESS;
        let left_hosts = {
            let mut pool = own.host_numa.lock().unwrap_or_else(|e| e.into_inner());
            let n = pool.take_retired_hosts().len();
            Self::sync_numa(own, &pool);
            if destroyed { 0 } else { n }
        };
        if left_hosts > 0 {
            eprintln!("tessera: cuda: {left_hosts} deferred host pins retained on shutdown");
        }
        if own.host_numa_live.load(Ordering::Acquire) > 0
            && let Some(table) = table
        {
            let vmm = self.host_vmm(table, &[], false);
            let mut pool = own.host_numa.lock().unwrap_or_else(|e| e.into_inner());
            match destroyed {
                true => pool.release_all(&vmm, false),
                false => pool.release_safe(&vmm),
            }
            let (stranded, pinned) = pool.take_stranded(destroyed);
            if !stranded.is_empty() || pinned > 0 {
                eprintln!(
                    "tessera: cuda: {} host-numa VMM resources retained on shutdown",
                    stranded.len() + pinned
                );
                if !stranded.is_empty() {
                    retain_stranded(stranded);
                }
            }
            Self::sync_numa(own, &pool);
        }
    }

    fn set_current(&self, own: &Own, _: c_int) -> Result<(), Error> {
        let code = unsafe { (self.cu_ctx_set_current)(own.raw) };
        self.check(code, "cuCtxSetCurrent")
    }

    fn l2_persist_supported(&self, own: &Own) -> bool {
        own.max_persisting_l2 > 0 && own.max_access_window > 0
    }

    fn l2_persist_unchanged(&self, own: &Own, l2: (u64, usize, usize)) -> bool {
        if !self.l2_persist_supported(own) {
            return true;
        }
        let want = self.clamp_l2(own, l2);
        let cur = own.l2_persist.lock().unwrap_or_else(|e| e.into_inner());
        cur.unchanged(want)
    }

    fn set_l2_persist(&self, own: &Own, l2: (u64, usize, usize)) -> Result<(), Error> {
        if !self.l2_persist_supported(own) {
            return Ok(());
        }
        let want = self.clamp_l2(own, l2);
        let mut cur = own.l2_persist.lock().unwrap_or_else(|e| e.into_inner());
        if cur.unchanged(want) {
            return Ok(());
        }
        self.sync_l2_limit(&mut cur, want)?;
        let val = l2_stream_attr(want);
        let code = unsafe {
            (self.cu_stream_set_attribute)(
                std::ptr::null_mut(),
                CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW,
                &val,
            )
        };
        self.check(code, "cuStreamSetAttribute")?;
        cur.commit(want);
        Ok(())
    }

    fn apply_capture_l2_persist(
        &self,
        own: &Own,
        stream: Handle,
        l2: (u64, usize, usize),
    ) -> Result<(), Error> {
        if !self.l2_persist_supported(own) {
            return Ok(());
        }
        let want = self.clamp_l2(own, l2);
        if want.persist_bytes == 0 {
            return Ok(());
        }
        let val = l2_stream_attr(want);
        let code = unsafe {
            (self.cu_stream_set_attribute)(stream, CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW, &val)
        };
        self.check(code, "cuStreamSetAttribute")
    }

    fn stream(&self) -> Result<Handle, Error> {
        self.out("cuStreamCreate", |s| unsafe {
            (self.cu_stream_create)(s, CU_STREAM_NON_BLOCKING)
        })
    }

    fn stream_high(&self) -> Result<Handle, Error> {
        let (mut least, mut greatest) = (0, 0);
        let rc = unsafe { (self.cu_ctx_stream_priority)(&mut least, &mut greatest) };
        if rc != 0 {
            return self.stream();
        }
        self.out("cuStreamCreateWithPriority", |s| unsafe {
            (self.cu_stream_create_priority)(s, CU_STREAM_NON_BLOCKING, greatest)
        })
    }

    fn instantiate(&self, graph: Handle) -> Result<Handle, Error> {
        self.out("cuGraphInstantiate", |e| unsafe {
            (self.cu_graph_instantiate)(e, graph, 0)
        })
    }

    fn launch(&self, call: &Call) -> Result<(), Error> {
        if PROGRAMMATIC.with(|p| p.replace(false)) {
            return self.overlap(call);
        }
        let code = unsafe { api::plain(self.cu_launch_kernel, call) };
        self.check(code, "cuLaunchKernel")
    }

    fn allow_shared(&self, kernel: Handle, shared: u32) -> Result<(), Error> {
        let bytes = c_int::try_from(shared)
            .map_err(|_| Error::Cuda(format!("shared bytes {shared} out of range")))?;
        let code = unsafe {
            (self.cu_func_set_attribute)(
                kernel,
                CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                bytes,
            )
        };
        self.check(code, "cuFuncSetAttribute")
    }

    fn upload(&self, ptr: u64, bytes: &[u8]) -> Result<(), Error> {
        let code = unsafe { (self.cu_memcpy_htod)(ptr, bytes.as_ptr().cast(), bytes.len()) };
        self.check(code, "cuMemcpyHtoD")
    }

    fn download(&self, ptr: u64, bytes: &mut [u8]) -> Result<(), Error> {
        let code = unsafe { (self.cu_memcpy_dtoh)(bytes.as_mut_ptr().cast(), ptr, bytes.len()) };
        self.check(code, "cuMemcpyDtoH")
    }

    fn upload_async(&self, ptr: u64, bytes: &[u8], stream: Handle) -> Result<(), Error> {
        let code =
            unsafe { (self.cu_memcpy_htod_async)(ptr, bytes.as_ptr().cast(), bytes.len(), stream) };
        self.check(code, "cuMemcpyHtoDAsync")
    }

    fn download_async(&self, ptr: u64, bytes: &mut [u8], stream: Handle) -> Result<(), Error> {
        let code = unsafe {
            (self.cu_memcpy_dtoh_async)(bytes.as_mut_ptr().cast(), ptr, bytes.len(), stream)
        };
        self.check(code, "cuMemcpyDtoHAsync")
    }

    fn copy_d2d(&self, dst: u64, src: u64, size: usize, stream: Handle) -> Result<(), Error> {
        let code = unsafe { (self.cu_memcpy_dtod_async)(dst, src, size, stream) };
        self.check(code, "cuMemcpyDtoDAsync")
    }

    fn compile_image(
        ctx: &Context,
        name: &str,
        source: &str,
        flags: &[&str],
        allow_pack: bool,
    ) -> Result<(Vec<u8>, bool), Error> {
        let (major, minor) = ctx.compute_capability();
        let target = format!("sm_{major}{minor}");
        let has_cubin = driver::NVRTC.has_cubin();
        let (arch, ext) = match has_cubin {
            true => (sm_arch(&target)?, "cubin"),
            false => (compute_arch(&target)?, "ptx"),
        };
        let local = with_key(&arch, name, source, flags, |key, _| {
            cache::current().load_local(key, ext)
        });
        if let Some(bytes) = local {
            return Ok((bytes, false));
        }
        if allow_pack
            && flags.is_empty()
            && let Ok(Some(bytes)) = with_pack_args(&target, |a, base| {
                cache::current().load_pack("cuda", a, base, source, "cubin")
            })
        {
            return Ok((bytes, true));
        }
        let image = match has_cubin {
            true => compile_cubin_with(&target, name, source, flags)?,
            false => compile_ptx_with(&target, name, source, flags)?,
        };
        Ok((image, false))
    }

    fn cached(ctx: &Context, name: &str, source: &str) -> bool {
        let (major, minor) = ctx.compute_capability();
        image_cached(&format!("sm_{major}{minor}"), name, source, &[])
    }
}

const CUDA_FLAGS: [&str; 2] = ["--std=c++17", "--diag-suppress=177"];

pub(super) fn with_pack_args<T>(
    target: &str,
    then: impl FnOnce(&str, &[&str]) -> T,
) -> Result<T, Error> {
    let arch = sm_arch(target)?;
    let gpu_arch = format!("--gpu-architecture={arch}");
    let base = [gpu_arch.as_str(), CUDA_FLAGS[0], CUDA_FLAGS[1]];
    Ok(then(&arch, &base))
}

/// Normalizes a target string to `compute_XY[a|f]` for NVRTC PTX output.
pub(super) fn compute_arch(target: &str) -> Result<String, Error> {
    let (major, minor, suffix) = crate::backend::cuda_arch(target)?;
    Ok(format!("compute_{major}{minor}{suffix}"))
}

/// Normalizes a target string to `sm_XY[a|f]` for NVRTC CUBIN output.
pub(super) fn sm_arch(target: &str) -> Result<String, Error> {
    let (major, minor, suffix) = crate::backend::cuda_arch(target)?;
    Ok(format!("sm_{major}{minor}{suffix}"))
}

/// Reports the loaded NVRTC `(major, minor)` version, if present.
pub fn nvrtc_version() -> Option<(i32, i32)> {
    driver::NVRTC.version()
}

fn with_key<T>(
    arch: &str,
    name: &str,
    source: &str,
    extra: &[&str],
    then: impl FnOnce(cache::CacheKey<'_>, &str) -> T,
) -> T {
    let gpu_arch = format!("--gpu-architecture={arch}");
    let mut opts = Vec::with_capacity(1 + CUDA_FLAGS.len() + extra.len());
    opts.push(gpu_arch.as_str());
    opts.extend_from_slice(&CUDA_FLAGS);
    opts.extend_from_slice(extra);
    let compiler = driver::NVRTC.version_tag();
    let unit = match name.is_empty() {
        true => "kernel.cu".into(),
        false if name.contains('.') => name.to_string(),
        false => format!("{name}.cu"),
    };
    let key = cache::CacheKey {
        backend: "cuda",
        compiler: &compiler,
        arch,
        unit: &unit,
        base: &opts,
        source,
    };
    then(key, &unit)
}

fn compile_cached(
    arch: &str,
    ext: &str,
    name: &str,
    source: &str,
    extra: &[&str],
    build: impl FnOnce(&str, &str, &[&str]) -> Result<Vec<u8>, Error>,
) -> Result<Vec<u8>, Error> {
    with_key(arch, name, source, extra, |key, unit| {
        cache::current().load_or(key, ext, |opts| build(unit, source, opts))
    })
}

/// Whether `compile_image` would find its image on disk.
fn image_cached(target: &str, name: &str, source: &str, flags: &[&str]) -> bool {
    let (arch, ext) = match driver::NVRTC.has_cubin() {
        true => (sm_arch(target), "cubin"),
        false => (compute_arch(target), "ptx"),
    };
    let local = arch.is_ok_and(|arch| {
        with_key(&arch, name, source, flags, |key, _| {
            cache::current().has(key, ext)
        })
    });
    if local {
        return true;
    }
    flags.is_empty()
        && with_pack_args(target, |a, base| {
            cache::current().has_pack("cuda", a, base, source, "cubin")
        })
        .unwrap_or(false)
}

/// Compiles CUDA `source` to PTX with extra NVRTC flags.
pub fn compile_ptx_with(
    target: &str,
    name: &str,
    source: &str,
    extra: &[&str],
) -> Result<Vec<u8>, Error> {
    let arch = compute_arch(target)?;
    compile_cached(&arch, "ptx", name, source, extra, |u, s, opts| {
        driver::NVRTC.compile(u, s, opts)
    })
}

/// Compiles CUDA `source` to native CUBIN with extra flags.
fn compile_cubin_with(
    target: &str,
    name: &str,
    source: &str,
    extra: &[&str],
) -> Result<Vec<u8>, Error> {
    let arch = sm_arch(target)?;
    compile_cached(&arch, "cubin", name, source, extra, |u, s, opts| {
        driver::NVRTC.compile_cubin(u, s, opts)
    })
}
