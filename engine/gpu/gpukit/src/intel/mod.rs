//! Intel GPU backend. Level Zero and ocloc load at runtime.

mod ocloc;
mod ze;

use std::cell::RefCell;
use std::ffi::{CString, c_void};
use std::ptr::{null, null_mut};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use crate::cache::{self, CacheKey};
use crate::device::{Caches, Device, IpcHandle, KernelStats};
use crate::launch::{Bound, KernelArgs, Launch};
use crate::platform::Asked;
use crate::{Error, Limits, Platform, backend::Backend};
use ze::{Api, Handle, Owned, check, enumerate};

const INTEL_VENDOR: u32 = 0x8086;
const NO_EVENT: Handle = Handle(null_mut());
const IN_ORDER_LIST: u32 = 8;
const STAMP_SLAB: usize = 4096;

struct Capture {
    list: Handle,
    kernels: Vec<Kernel>,
}

thread_local! {
    static CAPTURING: RefCell<Option<Capture>> = const { RefCell::new(None) };
}

struct StampSlab {
    ptr: *mut u64,
    used: usize,
    api: &'static Api,
    context: Arc<Owned>,
}

// Accesses serialize under the queue mutex.
unsafe impl Send for StampSlab {}

impl StampSlab {
    fn alloc(api: &'static Api, context: &Arc<Owned>) -> Result<Self, Error> {
        let mut ptr = null_mut();
        check(
            unsafe {
                (api.alloc_host)(
                    context.raw(),
                    &ze::HostDesc::default(),
                    STAMP_SLAB * size_of::<u64>(),
                    8,
                    &mut ptr,
                )
            },
            "zeMemAllocHost",
        )?;
        Ok(Self {
            ptr: ptr.cast(),
            used: 0,
            api,
            context: context.clone(),
        })
    }

    fn values(&self) -> &[u64] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.used) }
    }
}

impl Drop for StampSlab {
    fn drop(&mut self) {
        unsafe { (self.api.free)(self.context.raw(), self.ptr.cast()) };
    }
}

struct Queues {
    /// The work list, then the host list. `None` once closed.
    lists: Option<[Owned; 2]>,
    pending: Vec<Kernel>,
    replayed: Vec<Arc<GraphData>>,
    stamps: Vec<StampSlab>,
}

impl Queues {
    fn list(&self, host: bool) -> Result<Handle, Error> {
        match &self.lists {
            Some(lists) => Ok(lists[host as usize].raw()),
            None => Err(Error::Intel("the command lists are closed".into())),
        }
    }

    fn wait(&mut self, api: &Api) -> Result<(), Error> {
        check(
            unsafe { (api.wait)(self.list(false)?, u64::MAX) },
            "zeCommandListHostSynchronize",
        )?;
        self.pending.clear();
        self.replayed.clear();
        Ok(())
    }

    /// Waits for the work list, then destroys both lists.
    fn close(&mut self, api: &Api) -> Result<(), Error> {
        if self.lists.is_some() {
            self.wait(api)?;
            self.lists = None;
        }
        Ok(())
    }

    fn stamp_slot(&mut self, api: &'static Api, context: &Arc<Owned>) -> Result<*mut u64, Error> {
        let need = self.stamps.last().is_none_or(|s| s.used == STAMP_SLAB);
        if need {
            self.stamps.push(StampSlab::alloc(api, context)?);
        }
        let slab = self.stamps.last_mut().expect("slab allocated");
        let dst = unsafe { slab.ptr.add(slab.used) };
        slab.used += 1;
        Ok(dst)
    }
}

struct State {
    queues: Mutex<Queues>,
    ipc_exports: Mutex<Vec<ze::Export>>,
    context: Arc<Owned>,
    device: Handle,
    group: u32,
    timer_hz: f64,
    timer_mask: u64,
    api: &'static Api,
    platform: Platform,
    drain_failures: AtomicU64,
}

impl Drop for State {
    fn drop(&mut self) {
        let queues = self.queues.get_mut().unwrap_or_else(|e| e.into_inner());
        let _ = queues.wait(self.api);
        queues.stamps.clear();
        self.ipc_exports
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }
}

#[derive(Clone)]
pub struct Context(Arc<State>);

#[derive(Clone)]
pub struct Kernel(Arc<Loaded>);

struct Loaded {
    kernel: Owned,
    _module: Owned,
    context: Arc<Owned>,
}

pub struct Graph(Arc<GraphData>);

struct GraphData {
    list: Owned,
    _kernels: Vec<Kernel>,
    _context: Arc<Owned>,
}

fn devices(api: &Api) -> Result<Vec<(Handle, Handle, ze::Properties)>, Error> {
    check(unsafe { (api.init)(1) }, "zeInit")?;
    let drivers = enumerate("zeDriverGet", |n, out| unsafe { (api.drivers)(n, out) })?;
    let mut out = Vec::new();
    for driver in drivers {
        let devices = enumerate("zeDeviceGet", |n, out| unsafe {
            (api.devices)(driver, n, out)
        })?;
        for device in devices {
            let mut props = ze::Properties::default();
            check(
                unsafe { (api.properties)(device, &mut props) },
                "zeDeviceGetProperties",
            )?;
            if props.vendor == INTEL_VENDOR && props.device_type == 1 {
                out.push((driver, device, props));
            }
        }
    }
    Ok(out)
}

fn intel_bandwidth(arch: &str, memories: &[ze::Memory]) -> f64 {
    if let Some(chip) = tessera_platform::chips::chip("intel", arch, "") {
        return chip.bandwidth;
    }
    memories
        .iter()
        .filter(|m| m.clock > 0 && m.bus > 0)
        .map(|m| 2.0 * m.clock as f64 * 1e6 * m.bus as f64 / 8.0)
        .fold(0.0, f64::max)
}

fn platform(
    api: &Api,
    driver: Handle,
    device: Handle,
    props: &ze::Properties,
) -> Result<Platform, Error> {
    let mut compute = ze::Compute::default();
    check(
        unsafe { (api.compute)(device, &mut compute) },
        "zeDeviceGetComputeProperties",
    )?;
    let mut version = ze::Driver::default();
    check(
        unsafe { (api.driver_properties)(driver, &mut version) },
        "zeDriverGetProperties",
    )?;
    let memories = enumerate("zeDeviceGetMemoryProperties", |n, out| unsafe {
        (api.memory)(device, n, out)
    })?;
    let integrated = props.flags & 1 != 0;
    let subgroups =
        &compute.subgroups[..(compute.subgroup_count as usize).min(compute.subgroups.len())];
    let Some(lanes) = subgroups.iter().copied().max() else {
        return Err(Error::Intel("subgroup sizes are missing".into()));
    };
    let lanes = lanes as usize;
    let memory = if integrated {
        crate::platform::host_memory()
    } else {
        memories.iter().map(|m| m.bytes).sum()
    };
    let arch = format!("{:#06x}", props.device_id);
    let bandwidth = intel_bandwidth(&arch, &memories);
    Ok(Platform::new(Asked {
        backend: Backend::Intel.name(),
        arch,
        name: unsafe { tessera_dl::message(props.name.0.as_ptr()) },
        driver: version.version.to_string(),
        limits: Limits {
            lanes,
            group_bytes: compute.local_bytes as usize,
            dynamic_group_bytes: 0,
            group_threads: compute.group_size as usize,
            compiler: true,
            pdl: false,
            msl_bfloat: false,
            tensor_ops: false,
            max_buffer_bytes: None,
        },
        units: props.slices as usize * props.subslices as usize,
        bandwidth,
        integrated,
        memory,
    }))
}

impl Context {
    pub fn new(ordinal: usize) -> Result<Self, Error> {
        let api = ze::api()?;
        let devices = devices(api)?;
        let count = devices.len();
        let (driver, device, props) = devices.into_iter().nth(ordinal).ok_or_else(|| {
            Error::Intel(format!(
                "device {ordinal} is unavailable ({count} Intel GPUs found)"
            ))
        })?;
        ocloc::compiler()?;
        let platform = platform(api, driver, device, &props)?;
        let groups = enumerate("zeDeviceGetCommandQueueGroupProperties", |n, out| unsafe {
            (api.groups)(device, n, out)
        })?;
        let group = groups
            .iter()
            .position(|g| g.flags & 1 != 0 && g.queues > 0)
            .ok_or_else(|| Error::Intel("no compute queue".into()))? as u32;
        let context = Arc::new(Owned::create(
            "zeContextCreate",
            api.context_destroy,
            |out| unsafe { (api.context_create)(driver, &ze::ContextDesc::default(), out) },
        )?);
        let queue = |mode| {
            let desc = ze::QueueDesc {
                ordinal: group,
                mode,
                flags: 2,
                ..Default::default()
            };
            Owned::create(
                "zeCommandListCreateImmediate",
                api.list_destroy,
                |out| unsafe { (api.list_create)(context.raw(), device, &desc, out) },
            )
        };
        let timer_hz = if props.timer > 0 {
            props.timer as f64
        } else {
            1e9
        };
        let timer_mask = match props.timestamp_bits {
            0 | 64.. => u64::MAX,
            bits => (1u64 << bits) - 1,
        };
        let queues = Mutex::new(Queues {
            lists: Some([queue(2)?, queue(1)?]),
            pending: Vec::new(),
            replayed: Vec::new(),
            stamps: Vec::new(),
        });
        Ok(Self(Arc::new(State {
            queues,
            ipc_exports: Mutex::new(Vec::new()),
            context,
            device,
            group,
            timer_hz,
            timer_mask,
            api,
            platform,
            drain_failures: AtomicU64::new(0),
        })))
    }

    fn wait_queues(&self, queues: &mut Queues) -> Result<(), Error> {
        queues.wait(self.0.api).inspect_err(|_| {
            self.0.drain_failures.fetch_add(1, Ordering::AcqRel);
        })
    }

    fn transfer(
        &self,
        dst: *mut c_void,
        src: *const c_void,
        size: usize,
        host: bool,
    ) -> Result<(), Error> {
        if size == 0 {
            return Ok(());
        }
        let api = self.0.api;
        let mut queues = self.0.queues.lock().unwrap_or_else(|e| e.into_inner());
        let list = if host {
            self.wait_queues(&mut queues)?;
            queues.list(true)?
        } else {
            active_list(&queues)?
        };
        check(
            unsafe { (api.copy)(list, dst, src, size, NO_EVENT, 0, null()) },
            "zeCommandListAppendMemoryCopy",
        )
    }

    fn cache_key<'a>(
        &'a self,
        compiler: &'a str,
        source: &'a str,
        flags: &'a [&'a str],
    ) -> CacheKey<'a> {
        CacheKey {
            backend: Self::BACKEND.name(),
            compiler,
            arch: &self.0.platform.arch,
            unit: "opencl-c",
            base: flags,
            source,
        }
    }

    fn load(&self, image: &[u8], entry: &str) -> Result<Kernel, Error> {
        let state = &self.0;
        let api = state.api;
        let entry = CString::new(entry).map_err(|e| Self::error(e.to_string()))?;
        let desc = ze::ModuleDesc {
            len: image.len(),
            image: image.as_ptr(),
            ..Default::default()
        };
        let mut log = Handle::default();
        let module = Owned::create("zeModuleCreate", api.module_destroy, |out| unsafe {
            (api.module_create)(state.context.raw(), state.device, &desc, out, &mut log)
        });
        let log = (!log.0.is_null()).then(|| Owned::new(log, api.log_destroy));
        let module = module.map_err(|e| {
            let detail = log
                .and_then(|log| build_log(api, log.raw()))
                .unwrap_or_default();
            Self::error(format!("{e}: {detail}"))
        })?;
        let desc = ze::KernelDesc {
            name: entry.as_ptr(),
            ..Default::default()
        };
        let kernel = Owned::create("zeKernelCreate", api.kernel_destroy, |out| unsafe {
            (api.kernel_create)(module.raw(), &desc, out)
        })
        .map_err(|e| Self::error(format!("kernel {}: {e}", entry.to_string_lossy())))?;
        // Allow indirect USM and IPC pointer dereferences.
        check(
            unsafe { (api.indirect_access)(kernel.raw(), 7) },
            "zeKernelSetIndirectAccess",
        )?;
        Ok(Kernel(Arc::new(Loaded {
            kernel,
            _module: module,
            context: state.context.clone(),
        })))
    }
}

fn build_log(api: &Api, log: Handle) -> Option<String> {
    let mut size = 0;
    check(
        unsafe { (api.log_string)(log, &mut size, null_mut()) },
        "zeModuleBuildLogGetString",
    )
    .ok()?;
    let mut bytes = vec![0u8; size];
    check(
        unsafe { (api.log_string)(log, &mut size, bytes.as_mut_ptr().cast()) },
        "zeModuleBuildLogGetString",
    )
    .ok()?;
    Some(
        String::from_utf8_lossy(&bytes)
            .trim_end_matches('\0')
            .into(),
    )
}

fn active_list(queues: &Queues) -> Result<Handle, Error> {
    CAPTURING.with(|c| {
        c.borrow()
            .as_ref()
            .map_or_else(|| queues.list(false), |cap| Ok(cap.list))
    })
}

struct CaptureGuard;

impl Drop for CaptureGuard {
    fn drop(&mut self) {
        CAPTURING.with(|c| {
            let _ = c.borrow_mut().take();
        });
    }
}

impl Device for Context {
    type Kernel = Kernel;
    type Graph = Graph;

    const BACKEND: Backend = Backend::Intel;

    fn open() -> Result<Self, Error> {
        Self::new(crate::device::ordinal())
    }

    fn error(msg: String) -> Error {
        Error::Intel(msg)
    }

    fn caches() -> &'static Caches<Self> {
        static CACHE: Caches<Context> = Caches::new();
        &CACHE
    }

    fn name(&self) -> String {
        self.0.platform.name.clone()
    }

    fn platform(&self) -> Platform {
        self.0.platform.clone()
    }

    fn alloc(&self, size: usize) -> Result<u64, Error> {
        let state = &self.0;
        let mut ptr = null_mut();
        check(
            unsafe {
                (state.api.alloc)(
                    state.context.raw(),
                    &ze::AllocDesc::default(),
                    size.max(1),
                    0,
                    state.device,
                    &mut ptr,
                )
            },
            "zeMemAllocDevice",
        )?;
        Ok(ptr as u64)
    }

    fn free(&self, ptr: u64) {
        let mut exports = self.0.ipc_exports.lock().unwrap_or_else(|e| e.into_inner());
        exports.retain(|e| e.ptr != ptr);
        drop(exports);
        let mut queues = self.0.queues.lock().unwrap_or_else(|e| e.into_inner());
        if self.wait_queues(&mut queues).is_ok() {
            unsafe { (self.0.api.free)(self.0.context.raw(), ptr as *mut c_void) };
        }
    }

    fn upload(&self, ptr: u64, bytes: &[u8]) -> Result<(), Error> {
        self.transfer(ptr as *mut c_void, bytes.as_ptr().cast(), bytes.len(), true)
    }

    fn download(&self, ptr: u64, bytes: &mut [u8]) -> Result<(), Error> {
        self.transfer(
            bytes.as_mut_ptr().cast(),
            ptr as *const c_void,
            bytes.len(),
            true,
        )
    }

    fn upload_batch(&self, spans: &[(u64, &[u8])]) -> Result<(), Error> {
        let api = self.0.api;
        let mut queues = self.0.queues.lock().unwrap_or_else(|e| e.into_inner());
        for &(ptr, bytes) in spans {
            if bytes.is_empty() {
                continue;
            }
            check(
                unsafe {
                    (api.copy)(
                        queues.list(false)?,
                        ptr as *mut c_void,
                        bytes.as_ptr().cast(),
                        bytes.len(),
                        NO_EVENT,
                        0,
                        null(),
                    )
                },
                "zeCommandListAppendMemoryCopy",
            )?;
        }
        self.wait_queues(&mut queues)
    }

    fn download_batch(&self, spans: &mut [(u64, &mut [u8])]) -> Result<(), Error> {
        let api = self.0.api;
        let mut queues = self.0.queues.lock().unwrap_or_else(|e| e.into_inner());
        for (ptr, bytes) in spans {
            if bytes.is_empty() {
                continue;
            }
            check(
                unsafe {
                    (api.copy)(
                        queues.list(false)?,
                        bytes.as_mut_ptr().cast(),
                        *ptr as *const c_void,
                        bytes.len(),
                        NO_EVENT,
                        0,
                        null(),
                    )
                },
                "zeCommandListAppendMemoryCopy",
            )?;
        }
        self.wait_queues(&mut queues)
    }

    fn copy_d2d(&self, dst: u64, src: u64, size: usize) -> Result<(), Error> {
        if dst == src {
            return Ok(());
        }
        self.transfer(dst as *mut c_void, src as *const c_void, size, false)
    }

    fn zero(&self, ptr: u64, size: usize) -> Result<(), Error> {
        if size == 0 {
            return Ok(());
        }
        let queues = self.0.queues.lock().unwrap_or_else(|e| e.into_inner());
        let list = active_list(&queues)?;
        check(
            unsafe {
                (self.0.api.fill)(
                    list,
                    ptr as *mut c_void,
                    (&0u8 as *const u8).cast(),
                    1,
                    size,
                    NO_EVENT,
                    0,
                    null(),
                )
            },
            "zeCommandListAppendMemoryFill",
        )
    }

    fn compile(&self, source: &str, entry: &str) -> Result<Kernel, Error> {
        self.compile_with(source, entry, &[])
    }

    fn image_cached(&self, source: &str, _entry: &str) -> bool {
        let Some(id) = ocloc::compiler().ok().and_then(ocloc::Compiler::identity) else {
            return false;
        };
        cache::current()
            .without_flags()
            .has(self.cache_key(id, source, &[]), "spv")
    }

    fn compile_with(&self, source: &str, entry: &str, flags: &[&str]) -> Result<Kernel, Error> {
        let compiler = ocloc::compiler()?;
        let compile = |opts: &[&str]| compiler.spirv(&self.0.platform.arch, source, opts);
        let image = match compiler.identity() {
            Some(id) => cache::current().without_flags().load_or(
                self.cache_key(id, source, flags),
                "spv",
                compile,
            )?,
            None => compile(flags)?,
        };
        self.load(&image, entry)
    }

    fn finish(&self) -> Result<Option<f64>, Error> {
        let mut queues = self.0.queues.lock().unwrap_or_else(|e| e.into_inner());
        self.wait_queues(&mut queues)?;
        Ok(None)
    }

    fn drain_failures(&self) -> u64 {
        self.0.drain_failures.load(Ordering::Acquire)
    }

    fn close(&self) -> Result<(), Error> {
        let mut queues = self.0.queues.lock().unwrap_or_else(|e| e.into_inner());
        queues.close(self.0.api).inspect_err(|_| {
            self.0.drain_failures.fetch_add(1, Ordering::AcqRel);
        })
    }

    fn stamp(&self) -> Result<bool, Error> {
        let state = &self.0;
        let mut queues = state.queues.lock().unwrap_or_else(|e| e.into_inner());
        let dst = queues.stamp_slot(state.api, &state.context)?;
        check(
            unsafe { (state.api.write_stamp)(queues.list(false)?, dst, NO_EVENT, 0, null()) },
            "zeCommandListAppendWriteGlobalTimestamp",
        )?;
        Ok(true)
    }

    fn stamps(&self) -> Result<Vec<f64>, Error> {
        let state = &self.0;
        let mut queues = state.queues.lock().unwrap_or_else(|e| e.into_inner());
        self.wait_queues(&mut queues)?;
        let mut out = Vec::new();
        let mut prev: Option<u64> = None;
        for slab in &queues.stamps {
            for &tick in slab.values() {
                if let Some(last) = prev {
                    let delta = tick.wrapping_sub(last) & state.timer_mask;
                    out.push(delta as f64 / state.timer_hz);
                }
                prev = Some(tick);
            }
        }
        queues.stamps.truncate(1);
        if let Some(first) = queues.stamps.first_mut() {
            first.used = 0;
        }
        Ok(out)
    }

    fn ticks(&self) -> f64 {
        self.0.timer_hz
    }

    fn pin(&self, size: usize) -> Result<(u64, u64), Error> {
        let mut ptr = null_mut();
        check(
            unsafe {
                (self.0.api.alloc_host)(
                    self.0.context.raw(),
                    &ze::HostDesc::default(),
                    size.max(1),
                    64,
                    &mut ptr,
                )
            },
            "zeMemAllocHost",
        )?;
        let addr = ptr as u64;
        Ok((addr, addr))
    }

    fn unpin(&self, host: u64) {
        self.free(host);
    }

    fn ipc_export(&self, ptr: u64) -> Result<IpcHandle, Error> {
        let (handle, export) = ze::ipc_export(self.0.api, &self.0.context, ptr)?;
        self.0
            .ipc_exports
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(export);
        Ok(handle)
    }

    fn ipc_open(&self, handle: IpcHandle) -> Result<u64, Error> {
        ze::ipc_open(self.0.api, self.0.context.raw(), self.0.device, handle)
    }

    fn ipc_close(&self, ptr: u64) {
        let mut queues = self.0.queues.lock().unwrap_or_else(|e| e.into_inner());
        let _ = self.wait_queues(&mut queues);
        unsafe { (self.0.api.ipc_close)(self.0.context.raw(), ptr as *const c_void) };
    }

    fn make_resident(&self, ptr: u64, len: usize) -> Result<(), Error> {
        // At import time no store is in flight yet.
        let mut queues = self.0.queues.lock().unwrap_or_else(|e| e.into_inner());
        self.wait_queues(&mut queues)?;
        check(
            unsafe {
                (self.0.api.make_resident)(
                    self.0.context.raw(),
                    self.0.device,
                    ptr as *mut c_void,
                    len,
                )
            },
            "zeContextMakeMemoryResident",
        )
    }

    fn evict(&self, ptr: u64, len: usize) {
        let mut queues = self.0.queues.lock().unwrap_or_else(|e| e.into_inner());
        let _ = self.wait_queues(&mut queues);
        unsafe { (self.0.api.evict)(self.0.context.raw(), self.0.device, ptr as *mut c_void, len) };
    }

    fn resident_page(&self, size: usize) -> usize {
        // Residency ranges align to the page size this query reports.

        // A failed query falls back to the smallest device page.
        let state = &self.0;
        let mut page = 0usize;
        let queried = check(
            unsafe {
                (state.api.page_size)(ze::Ctx(state.context.raw()), state.device, size, &mut page)
            },
            "zeVirtualMemQueryPageSize",
        );
        if queried.is_ok() && page.is_power_of_two() {
            page
        } else {
            64 * 1024
        }
    }

    fn stats(&self, kernel: &Kernel) -> Option<KernelStats> {
        let mut props = ze::KernelProps::default();
        check(
            unsafe { (self.0.api.kernel_props)(kernel.0.kernel.raw(), &mut props) },
            "zeKernelGetProperties",
        )
        .ok()?;
        Some(KernelStats {
            regs: 0,
            shared_bytes: props.local_bytes,
            local_bytes: props.spill_bytes,
            max_threads: props.max_subgroup.saturating_mul(props.max_subgroups),
        })
    }

    fn graphs(&self) -> bool {
        true
    }

    fn capturing(&self) -> bool {
        CAPTURING.with(|c| c.borrow().is_some())
    }

    fn capture<E: From<Error>>(&self, record: impl FnOnce() -> Result<(), E>) -> Result<Graph, E> {
        let state = &self.0;
        let desc = ze::ListDesc {
            ordinal: state.group,
            flags: IN_ORDER_LIST,
            ..Default::default()
        };
        let list = Owned::create(
            "zeCommandListCreate",
            state.api.list_destroy,
            |out| unsafe {
                (state.api.list_regular)(state.context.raw(), state.device, &desc, out)
            },
        )?;
        CAPTURING.with(|c| {
            *c.borrow_mut() = Some(Capture {
                list: list.raw(),
                kernels: Vec::new(),
            });
        });
        let _guard = CaptureGuard;
        let recorded = record();
        let captured = CAPTURING.with(|c| c.borrow_mut().take());
        recorded?;
        check(
            unsafe { (state.api.list_close)(list.raw()) },
            "zeCommandListClose",
        )?;
        let kernels = captured.map_or_else(Vec::new, |c| c.kernels);
        Ok(Graph(Arc::new(GraphData {
            list,
            _kernels: kernels,
            _context: state.context.clone(),
        })))
    }

    fn replay(&self, graph: &Graph) -> Result<(), Error> {
        let api = self.0.api;
        let mut queues = self.0.queues.lock().unwrap_or_else(|e| e.into_inner());
        // Level Zero forbids concurrent re-submission of the same list.
        if queues.replayed.iter().any(|g| Arc::ptr_eq(g, &graph.0)) {
            self.wait_queues(&mut queues)?;
        }
        let work = queues.list(false)?;
        let handle = graph.0.list.raw();
        check(
            unsafe { (api.barrier)(work, NO_EVENT, 0, null()) },
            "zeCommandListAppendBarrier",
        )?;
        check(
            unsafe { (api.append_lists)(work, 1, &handle, NO_EVENT, 0, null()) },
            "zeCommandListImmediateAppendCommandListsExp",
        )?;
        check(
            unsafe { (api.barrier)(work, NO_EVENT, 0, null()) },
            "zeCommandListAppendBarrier",
        )?;
        queues.replayed.push(Arc::clone(&graph.0));
        Ok(())
    }
}

impl Launch for Context {
    type Kernel = Kernel;

    fn launch(
        &self,
        kernel: &Kernel,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared: u32,
        args: &mut KernelArgs,
    ) -> Result<(), Error> {
        if grid.0 == 0 || grid.1 == 0 || grid.2 == 0 {
            return Ok(());
        }
        if !Arc::ptr_eq(&self.0.context, &kernel.0.context) {
            return Err(Self::error("kernel belongs to another context".into()));
        }
        let api = self.0.api;
        let mut queues = self.0.queues.lock().unwrap_or_else(|e| e.into_inner());
        let k = kernel.0.kernel.raw();
        check(
            unsafe { (api.group_size)(k, block.0, block.1, block.2) },
            "zeKernelSetGroupSize",
        )?;
        for (index, arg) in args.bound().enumerate() {
            let call = |size, ptr| {
                check(
                    unsafe { (api.argument)(k, index as u32, size, ptr) },
                    "zeKernelSetArgumentValue",
                )
            };
            match arg {
                Bound::Pointer(ptr) => {
                    call(size_of::<*const c_void>(), (&ptr as *const u64).cast())?
                }
                Bound::Bytes(bytes) => call(bytes.len(), bytes.as_ptr().cast())?,
            }
        }
        if shared > 0 {
            check(
                unsafe { (api.argument)(k, args.bound().count() as u32, shared as usize, null()) },
                "zeKernelSetArgumentValue",
            )?;
        }
        let list = active_list(&queues)?;
        check(
            unsafe { (api.launch)(list, k, &[grid.0, grid.1, grid.2], NO_EVENT, 0, null()) },
            "zeCommandListAppendLaunchKernel",
        )?;
        let captured = CAPTURING.with(|c| {
            let mut slot = c.borrow_mut();
            if let Some(cap) = slot.as_mut() {
                cap.kernels.push(kernel.clone());
                return true;
            }
            false
        });
        if !captured {
            queues.pending.push(kernel.clone());
        }
        Ok(())
    }
}

pub fn cached_context() -> Result<&'static Context, Error> {
    crate::device::cached_context()
}
