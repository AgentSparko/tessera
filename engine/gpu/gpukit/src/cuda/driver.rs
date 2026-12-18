//! CUDA driver and NVRTC bindings, loaded at runtime with dlopen.

use crate::Error;
use crate::api::{LaunchFn, entry};
use crate::dl::once;
use crate::rtc::Rtc;
use crate::rtc_search::{Root, Search};
use std::ffi::{c_char, c_int, c_void};
use std::sync::{Mutex, OnceLock};
use tessera_dl::message;

pub type CUresult = c_int;
pub(crate) type CUdevice = c_int;
pub(crate) type CUdeviceptr = u64;
pub type CUcontext = *mut c_void;
pub(crate) type CUfunction = *mut c_void;
pub(crate) type CUstream = *mut c_void;
pub(crate) type CUgraph = *mut c_void;
pub(crate) type CUgraphExec = *mut c_void;

pub(crate) const CUDA_SUCCESS: CUresult = 0;
pub(crate) const CUDA_ERROR_INVALID_VALUE: CUresult = 1;
pub(crate) const CUDA_ERROR_NOT_SUPPORTED: CUresult = 801;
pub(crate) const CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK: c_int = 1;
pub(crate) const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK: c_int = 8;
pub(crate) const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN: c_int = 97;
pub(crate) const CU_DEVICE_ATTRIBUTE_WARP_SIZE: c_int = 10;
pub(crate) const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
pub(crate) const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
pub(crate) const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;
pub(crate) const CU_DEVICE_ATTRIBUTE_INTEGRATED: c_int = 18;
pub(crate) const CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE: c_int = 36;
pub(crate) const CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH: c_int = 37;
pub(crate) const CU_DEVICE_ATTRIBUTE_VMM_SUPPORTED: c_int = 102;
pub(crate) const CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE: c_int = 108;
pub(crate) const CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE: c_int = 109;
pub(crate) const CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID: c_int = 134;
pub(crate) const CU_DEVICE_ATTRIBUTE_HOST_NUMA_VMM: c_int = 141;
pub(crate) const CU_LIMIT_PERSISTING_L2_CACHE_SIZE: c_int = 6;
pub(crate) const CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW: c_int = 1;
pub(crate) const CU_ACCESS_PROPERTY_NORMAL: c_int = 0;
pub(crate) const CU_ACCESS_PROPERTY_PERSISTING: c_int = 2;
pub(crate) const CU_STREAM_NON_BLOCKING: u32 = 1;
pub(crate) const CU_STREAM_CAPTURE_STATUS_NONE: c_int = 0;
pub(crate) const CU_EVENT_DISABLE_TIMING: u32 = 2;
pub(crate) const CU_MEMHOSTALLOC_DEVICEMAP: u32 = 2;
pub(crate) const CU_MEMHOSTREGISTER_DEVICEMAP: u32 = 2;
pub(crate) const CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS: u32 = 1;
pub(crate) const CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION: u32 = 6;
pub(crate) const CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: c_int = 8;

/// `CUlaunchAttribute`: an id, then a 64-byte value.
#[repr(C)]
pub(crate) struct LaunchAttribute {
    pub id: u32,
    pub pad: u32,
    pub value: [u64; 8],
}

/// `CUlaunchConfig`, in the driver's layout.
#[repr(C)]
pub(crate) struct LaunchConfig {
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub shared_bytes: u32,
    pub pad: u32,
    pub stream: CUstream,
    pub attrs: *mut LaunchAttribute,
    pub attr_count: u32,
    pub pad2: u32,
}
/// `CUaccessPolicyWindow`, 32 bytes in the driver layout.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct AccessPolicyWindow {
    pub base_ptr: *mut c_void,
    pub num_bytes: usize,
    pub hit_ratio: f32,
    pub hit_prop: c_int,
    pub miss_prop: c_int,
    pub pad: c_int,
}

/// `CUstreamAttrValue`, 64 bytes in the driver layout.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct StreamAttrValue {
    pub window: AccessPolicyWindow,
    pub pad: [u64; 4],
}

/// Other threads may still synchronize while a capture is open.
pub(crate) const CU_STREAM_CAPTURE_MODE_RELAXED: c_int = 2;

type CuDeviceGet = unsafe extern "C" fn(*mut CUdevice, c_int) -> CUresult;
type CuCtxCreate = unsafe extern "C" fn(*mut CUcontext, u32, CUdevice) -> CUresult;
type CuCtxDestroy = unsafe extern "C" fn(CUcontext) -> CUresult;
type CuCtxSetCurrent = unsafe extern "C" fn(CUcontext) -> CUresult;
type CuCtxSetLimit = unsafe extern "C" fn(c_int, usize) -> CUresult;
type CuCtxResetPersistingL2Cache = unsafe extern "C" fn() -> CUresult;
type CuStreamSetAttribute =
    unsafe extern "C" fn(CUstream, c_int, *const StreamAttrValue) -> CUresult;
type CuStreamIsCapturing = unsafe extern "C" fn(CUstream, *mut c_int) -> CUresult;
type CuMemcpyHtoD = unsafe extern "C" fn(CUdeviceptr, *const c_void, usize) -> CUresult;
type CuMemcpyDtoH = unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize) -> CUresult;
type CuMemcpyHtoDAsync =
    unsafe extern "C" fn(CUdeviceptr, *const c_void, usize, CUstream) -> CUresult;
type CuMemcpyDtoHAsync =
    unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize, CUstream) -> CUresult;
type CuMemcpyDtoDAsync =
    unsafe extern "C" fn(CUdeviceptr, CUdeviceptr, usize, CUstream) -> CUresult;
type CuMemsetD8 = unsafe extern "C" fn(CUdeviceptr, u8, usize) -> CUresult;
type CuFuncSetAttribute = unsafe extern "C" fn(CUfunction, c_int, c_int) -> CUresult;
type CuLaunchKernelEx = unsafe extern "C" fn(
    *const LaunchConfig,
    CUfunction,
    *mut *mut c_void,
    *mut *mut c_void,
) -> CUresult;
type CuGraphInstantiate = unsafe extern "C" fn(*mut CUgraphExec, CUgraph, u64) -> CUresult;
type CuGetErrorName = unsafe extern "C" fn(CUresult, *mut *const c_char) -> CUresult;
type CuGetErrorString = unsafe extern "C" fn(CUresult, *mut *const c_char) -> CUresult;

tessera_dl::library! {
    /// Resolved driver entry points. The dlopen handle stays open.
    pub struct Driver as "CUDA driver" in [if cfg!(windows) { "nvcuda.dll" } else { "libcuda.so.1" }] {
        pub(crate) cu_init: entry::Init = "cuInit",
        pub(crate) cu_driver_get_version: entry::Int = "cuDriverGetVersion",
        pub(crate) cu_device_get_count: entry::Int = "cuDeviceGetCount",
        pub(crate) cu_device_get: CuDeviceGet = "cuDeviceGet",
        pub(crate) cu_device_get_name: entry::Name = "cuDeviceGetName",
        pub(crate) cu_device_get_pci_bus_id: entry::Name = "cuDeviceGetPCIBusId",
        pub(crate) cu_device_get_attribute: entry::Attribute = "cuDeviceGetAttribute",
        pub(crate) cu_device_total_mem: entry::Total = "cuDeviceTotalMem_v2",
        pub(crate) cu_ctx_create: CuCtxCreate = "cuCtxCreate_v2",
        pub(crate) cu_ctx_destroy: CuCtxDestroy = "cuCtxDestroy_v2",
        pub(crate) cu_ctx_set_current: CuCtxSetCurrent = "cuCtxSetCurrent",
        pub(crate) cu_ctx_set_limit: CuCtxSetLimit = "cuCtxSetLimit",
        pub(crate) cu_ctx_reset_persisting_l2_cache: CuCtxResetPersistingL2Cache =
            "cuCtxResetPersistingL2Cache",
        pub(crate) cu_stream_set_attribute: CuStreamSetAttribute = "cuStreamSetAttribute",
        pub(crate) cu_module_load_data: entry::Load = "cuModuleLoadData",
        pub(crate) cu_module_unload: entry::OnHandle = "cuModuleUnload",
        pub(crate) cu_module_get_function: entry::Function = "cuModuleGetFunction",
        pub(crate) cu_mem_alloc: entry::Alloc = "cuMemAlloc_v2",
        pub(crate) cu_mem_free: entry::Free = "cuMemFree_v2",
        pub(crate) cu_mem_get_info: entry::MemInfo = "cuMemGetInfo_v2",
        pub(crate) cu_mem_host_alloc: entry::HostAlloc = "cuMemHostAlloc",
        pub(crate) cu_mem_host_get_device_pointer: entry::HostMap =
            "cuMemHostGetDevicePointer_v2",
        pub(crate) cu_mem_free_host: entry::HostFree = "cuMemFreeHost",
        pub(crate) cu_mem_host_register: entry::Register = "cuMemHostRegister_v2",
        pub(crate) cu_mem_host_unregister: entry::HostFree = "cuMemHostUnregister",
        pub(crate) cu_ipc_get_mem_handle: entry::IpcExport = "cuIpcGetMemHandle",
        pub(crate) cu_ipc_open_mem_handle: entry::IpcOpen = "cuIpcOpenMemHandle_v2",
        pub(crate) cu_ipc_close_mem_handle: entry::IpcClose = "cuIpcCloseMemHandle",
        pub(crate) cu_occupancy: entry::Occupancy =
            "cuOccupancyMaxActiveBlocksPerMultiprocessor",
        pub(crate) cu_func_set_attribute: CuFuncSetAttribute = "cuFuncSetAttribute",
        pub(crate) cu_func_get_attribute: entry::FuncAttr = "cuFuncGetAttribute",
        pub(crate) cu_memcpy_htod: CuMemcpyHtoD = "cuMemcpyHtoD_v2",
        pub(crate) cu_memcpy_dtoh: CuMemcpyDtoH = "cuMemcpyDtoH_v2",
        pub(crate) cu_memcpy_htod_async: CuMemcpyHtoDAsync = "cuMemcpyHtoDAsync_v2",
        pub(crate) cu_memcpy_dtoh_async: CuMemcpyDtoHAsync = "cuMemcpyDtoHAsync_v2",
        pub(crate) cu_memcpy_dtod_async: CuMemcpyDtoDAsync = "cuMemcpyDtoDAsync_v2",
        pub(crate) cu_memset_d8: CuMemsetD8 = "cuMemsetD8_v2",
        pub(crate) cu_launch_kernel: LaunchFn = "cuLaunchKernel",
        pub(crate) cu_launch_kernel_ex: CuLaunchKernelEx = "cuLaunchKernelEx",
        pub(crate) cu_stream_create: entry::Stream = "cuStreamCreate",
        pub(crate) cu_stream_create_priority: entry::PriorityStream = "cuStreamCreateWithPriority",
        pub(crate) cu_ctx_stream_priority: entry::PriorityRange = "cuCtxGetStreamPriorityRange",
        pub(crate) cu_stream_destroy: entry::OnHandle = "cuStreamDestroy_v2",
        pub(crate) cu_stream_synchronize: entry::OnHandle = "cuStreamSynchronize",
        pub(crate) cu_stream_query: entry::OnHandle = "cuStreamQuery",
        pub(crate) cu_stream_wait_event: entry::StreamWait = "cuStreamWaitEvent",
        pub(crate) cu_stream_begin_capture: entry::Capture = "cuStreamBeginCapture_v2",
        pub(crate) cu_stream_end_capture: entry::EndCapture = "cuStreamEndCapture",
        pub(crate) cu_stream_is_capturing: CuStreamIsCapturing = "cuStreamIsCapturing",
        pub(crate) cu_graph_instantiate: CuGraphInstantiate = "cuGraphInstantiateWithFlags",
        pub(crate) cu_graph_launch: entry::Replay = "cuGraphLaunch",
        pub(crate) cu_graph_exec_destroy: entry::OnHandle = "cuGraphExecDestroy",
        pub(crate) cu_graph_destroy: entry::OnHandle = "cuGraphDestroy",
        pub(crate) cu_event_create: entry::Stream = "cuEventCreate",
        pub(crate) cu_event_record: entry::Replay = "cuEventRecord",
        pub(crate) cu_event_query: entry::OnHandle = "cuEventQuery",
        pub(crate) cu_event_elapsed_time: entry::Elapsed = "cuEventElapsedTime",
        pub(crate) cu_event_destroy: entry::OnHandle = "cuEventDestroy_v2",
        pub(crate) cu_module_get_global: entry::Global = "cuModuleGetGlobal_v2",
        cu_get_error_name: CuGetErrorName = "cuGetErrorName",
        cu_get_error_string: CuGetErrorString = "cuGetErrorString",
    }
}

impl Driver {
    /// The name of a driver return code.
    pub fn error_name(&self, code: CUresult) -> String {
        let mut p: *const c_char = std::ptr::null();
        unsafe { (self.cu_get_error_name)(code, &mut p) };
        if p.is_null() {
            return format!("CUDA error {code}");
        }
        unsafe { message(p) }
    }

    /// Turn a failed return code into an error naming `what`.
    pub fn check(&self, code: CUresult, what: &str) -> Result<(), Error> {
        if code == CUDA_SUCCESS {
            return Ok(());
        }
        let mut p: *const c_char = std::ptr::null();
        unsafe { (self.cu_get_error_string)(code, &mut p) };
        let msg = unsafe { message(p) };
        Err(Error::Cuda(format!(
            "{what} failed: {} ({code}) {msg}",
            self.error_name(code)
        )))
    }
}

/// The process-wide driver, opened on first use.
pub fn driver() -> Result<&'static Driver, Error> {
    static DRIVER: OnceLock<Result<Driver, String>> = OnceLock::new();
    once(
        &DRIVER,
        || Driver::open(&[]),
        |msg| Error::Cuda(format!("CUDA driver unavailable: {msg}")),
    )
}

/// NVRTC ships with the CUDA toolkit.
pub(crate) static NVRTC: Rtc = Rtc {
    name: "NVRTC",
    prefix: "nvrtc",
    code: "PTX",
    #[cfg(windows)]
    libraries: &[],
    #[cfg(not(windows))]
    libraries: &[
        "libnvrtc.so",
        "libnvrtc.so.13",
        "libnvrtc.so.12",
        "libnvrtc.so.11",
    ],
    #[cfg(windows)]
    search: Search {
        noun: "CUDA toolkit",
        homes: &["CUDA_PATH", "CUDA_HOME"],
        roots: &[
            Root::Exe,
            Root::Versions {
                parent: r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA",
                prefix: "v",
            },
        ],
        subdirs: &[".", "bin/x64", "bin"],
        library: "nvrtc64_",
        builtins: "nvrtc-builtins64_",
    },
    #[cfg(not(windows))]
    search: Search {
        noun: "CUDA toolkit",
        homes: &["CUDA_HOME", "CUDA_PATH"],
        roots: &[
            Root::Fixed("/usr/local/cuda"),
            Root::Versions {
                parent: "/usr/local",
                prefix: "cuda-",
            },
            Root::Fixed("/opt/cuda"),
        ],
        subdirs: &["lib64", "targets/{arch}/lib"],
        library: "libnvrtc.so.",
        builtins: "libnvrtc-builtins.so.",
    },
    install: "install the CUDA toolkit",
    error: Error::Cuda,
    // NVRTC 13.0 corrupts memory when two threads compile at once.
    serial: Some(&NVRTC_ONE),
    lib: OnceLock::new(),
};

static NVRTC_ONE: Mutex<()> = Mutex::new(());

pub(crate) const CU_MEM_ALLOCATION_TYPE_PINNED: c_int = 1;
pub(crate) const CU_MEM_LOCATION_TYPE_DEVICE: c_int = 1;
pub(crate) const CU_MEM_LOCATION_TYPE_HOST_NUMA: c_int = 3;
pub(crate) const CU_MEM_HANDLE_TYPE_NONE: c_int = 0;
pub(crate) const CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR: c_int = 1;
pub(crate) const CU_MEM_ACCESS_FLAGS_PROT_READWRITE: c_int = 3;
pub(crate) const CU_MEM_ALLOC_GRANULARITY_MINIMUM: c_int = 0;

/// `CUmemLocation`, in the driver layout.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct MemLocation {
    pub kind: c_int,
    pub id: c_int,
}

/// `CUmemAllocationProp`, 32 bytes in the driver layout.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct MemAllocationProp {
    pub kind: c_int,
    pub handle_types: c_int,
    pub location: MemLocation,
    pub win32_metadata: *mut c_void,
    pub alloc_flags: [u8; 8],
}

/// `CUmemAccessDesc`, 12 bytes in the driver layout.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct MemAccessDesc {
    pub location: MemLocation,
    pub flags: c_int,
}

type CuMemGranularity =
    unsafe extern "C" fn(*mut usize, *const MemAllocationProp, c_int) -> CUresult;
type CuMemImport = unsafe extern "C" fn(*mut u64, *mut c_void, c_int) -> CUresult;
type CuMemCreate = unsafe extern "C" fn(*mut u64, usize, *const MemAllocationProp, u64) -> CUresult;
type CuMemRelease = unsafe extern "C" fn(u64) -> CUresult;
type CuMemReserve = unsafe extern "C" fn(*mut u64, usize, usize, u64, u64) -> CUresult;
type CuMemAddrFree = unsafe extern "C" fn(u64, usize) -> CUresult;
type CuMemMap = unsafe extern "C" fn(u64, usize, usize, u64, u64) -> CUresult;
type CuMemUnmap = unsafe extern "C" fn(u64, usize) -> CUresult;
type CuMemSetAccess = unsafe extern "C" fn(u64, usize, *const MemAccessDesc, usize) -> CUresult;

mod vmm_dl {
    use super::{
        CuMemAddrFree, CuMemCreate, CuMemGranularity, CuMemImport, CuMemMap, CuMemRelease,
        CuMemReserve, CuMemSetAccess, CuMemUnmap,
    };

    tessera_dl::library! {
        /// Optional CUDA virtual-memory symbols for display carveout.
        pub(crate) struct VmmTable as "CUDA VMM" in [if cfg!(windows) { "nvcuda.dll" } else { "libcuda.so.1" }] {
            pub(crate) cu_mem_granularity: CuMemGranularity = "cuMemGetAllocationGranularity",
            pub(crate) cu_mem_import: CuMemImport = "cuMemImportFromShareableHandle",
            pub(crate) cu_mem_create: CuMemCreate = "cuMemCreate",
            pub(crate) cu_mem_release: CuMemRelease = "cuMemRelease",
            pub(crate) cu_mem_reserve: CuMemReserve = "cuMemAddressReserve",
            pub(crate) cu_mem_addr_free: CuMemAddrFree = "cuMemAddressFree",
            pub(crate) cu_mem_map: CuMemMap = "cuMemMap",
            pub(crate) cu_mem_unmap: CuMemUnmap = "cuMemUnmap",
            pub(crate) cu_mem_set_access: CuMemSetAccess = "cuMemSetAccess",
        }
    }

    pub(crate) fn open() -> Result<VmmTable, String> {
        VmmTable::open(&[])
    }
}

pub(crate) use vmm_dl::VmmTable;

/// Optional process-wide CUDA VMM table.
pub(crate) fn vmm_table() -> Option<&'static VmmTable> {
    static VMM: OnceLock<Option<VmmTable>> = OnceLock::new();
    VMM.get_or_init(|| vmm_dl::open().ok()).as_ref()
}

/// CUDA VMM adapter bound to one active device context.
pub(crate) struct CudaVmm<'a> {
    pub(crate) driver: &'a Driver,
    pub(crate) table: Option<&'static VmmTable>,
    pub(crate) device: CUdevice,
}

impl CudaVmm<'_> {
    fn prop(&self, handle_types: c_int) -> MemAllocationProp {
        MemAllocationProp {
            kind: CU_MEM_ALLOCATION_TYPE_PINNED,
            handle_types,
            location: MemLocation {
                kind: CU_MEM_LOCATION_TYPE_DEVICE,
                id: self.device,
            },
            win32_metadata: std::ptr::null_mut(),
            alloc_flags: [0; 8],
        }
    }

    fn ok(&self, code: CUresult, what: &str) -> Result<(), String> {
        self.driver.check(code, what).map_err(|e| e.to_string())
    }
}

impl crate::attic::Vmm for CudaVmm<'_> {
    fn granularity(&self) -> Option<usize> {
        let table = self.table?;
        let mut g_plain = 0usize;
        let mut g_fd = 0usize;
        let p_plain = self.prop(CU_MEM_HANDLE_TYPE_NONE);
        let p_fd = self.prop(CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR);
        let rc1 = unsafe {
            (table.cu_mem_granularity)(&mut g_plain, &p_plain, CU_MEM_ALLOC_GRANULARITY_MINIMUM)
        };
        let rc2 = unsafe {
            (table.cu_mem_granularity)(&mut g_fd, &p_fd, CU_MEM_ALLOC_GRANULARITY_MINIMUM)
        };
        if rc1 != CUDA_SUCCESS || rc2 != CUDA_SUCCESS || g_plain == 0 || g_fd == 0 {
            return None;
        }
        Some(crate::attic::lcm(g_plain, g_fd))
    }

    fn import_fd(&self, fd: i32) -> Result<u64, String> {
        let mut h = 0u64;
        let raw = fd as usize as *mut c_void;
        let table = self.table.ok_or("CUDA VMM unavailable")?;
        let rc =
            unsafe { (table.cu_mem_import)(&mut h, raw, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) };
        self.ok(rc, "cuMemImportFromShareableHandle")?;
        Ok(h)
    }

    fn create(&self, size: usize) -> Result<u64, String> {
        let mut h = 0u64;
        let prop = self.prop(CU_MEM_HANDLE_TYPE_NONE);
        let table = self.table.ok_or("CUDA VMM unavailable")?;
        let rc = unsafe { (table.cu_mem_create)(&mut h, size, &prop, 0) };
        self.ok(rc, "cuMemCreate")?;
        Ok(h)
    }

    fn release(&self, handle: u64) {
        if let Some(t) = self.table {
            unsafe { (t.cu_mem_release)(handle) };
        }
    }

    fn reserve(&self, size: usize, align: usize) -> Result<u64, String> {
        let mut va = 0u64;
        let table = self.table.ok_or("CUDA VMM unavailable")?;
        let rc = unsafe { (table.cu_mem_reserve)(&mut va, size, align, 0, 0) };
        self.ok(rc, "cuMemAddressReserve")?;
        Ok(va)
    }

    fn free_va(&self, va: u64, size: usize) {
        if let Some(t) = self.table {
            unsafe { (t.cu_mem_addr_free)(va, size) };
        }
    }

    fn map(&self, va: u64, size: usize, handle: u64) -> Result<(), String> {
        let table = self.table.ok_or("CUDA VMM unavailable")?;
        let rc = unsafe { (table.cu_mem_map)(va, size, 0, handle, 0) };
        self.ok(rc, "cuMemMap")
    }

    fn unmap(&self, va: u64, size: usize) {
        if let Some(t) = self.table {
            unsafe { (t.cu_mem_unmap)(va, size) };
        }
    }

    fn set_access(&self, va: u64, size: usize) -> Result<(), String> {
        let desc = MemAccessDesc {
            location: MemLocation {
                kind: CU_MEM_LOCATION_TYPE_DEVICE,
                id: self.device,
            },
            flags: CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
        };
        let table = self.table.ok_or("CUDA VMM unavailable")?;
        let rc = unsafe { (table.cu_mem_set_access)(va, size, &desc, 1) };
        self.ok(rc, "cuMemSetAccess")
    }

    fn sync(&self) {
        unsafe { (self.driver.cu_stream_synchronize)(std::ptr::null_mut()) };
    }
}

pub(crate) use crate::numa::host_vmm::*;

/// Other processes on a CUDA device, from NVML.
pub mod nvml {
    use super::driver;
    use crate::api::Api;
    use std::ffi::{CStr, c_char, c_int, c_uint, c_void};
    use std::sync::OnceLock;
    use tessera_platform::pressure::{Pressure, Process};

    type Handle = *mut c_void;

    const NVML_SUCCESS: c_int = 0;
    const NVML_ERROR_INSUFFICIENT_SIZE: c_int = 7;
    /// Linux `PATH_MAX`. NVML names a process by its path.
    const PATH_MAX: usize = 4096;

    /// `nvmlProcessInfo_t`, in the v2 and v3 layout.
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct Info {
        pid: c_uint,
        _used_memory: u64,
        _gpu_instance: c_uint,
        _compute_instance: c_uint,
    }

    type Init = unsafe extern "C" fn() -> c_int;
    type ByBus = unsafe extern "C" fn(*const c_char, *mut Handle) -> c_int;
    type Running = unsafe extern "C" fn(Handle, *mut c_uint, *mut Info) -> c_int;
    type ProcessName = unsafe extern "C" fn(c_uint, *mut c_char, c_uint) -> c_int;

    tessera_dl::library! {
        /// NVML entry points. A missing library means unknown.
        struct Nvml as "NVML" in [if cfg!(windows) { "nvml.dll" } else { "libnvidia-ml.so.1" }] {
            init: Init = "nvmlInit_v2",
            by_bus: ByBus = "nvmlDeviceGetHandleByPciBusId_v2",
            compute: Running = "nvmlDeviceGetComputeRunningProcesses_v3",
            graphics: Running = "nvmlDeviceGetGraphicsRunningProcesses_v3",
            process_name: ProcessName = "nvmlSystemGetProcessName",
        }
    }

    /// NVML, opened and initialized once per process.
    fn nvml() -> Option<&'static Nvml> {
        static NVML: OnceLock<Option<Nvml>> = OnceLock::new();
        let open = || {
            let nvml = Nvml::open(&[]).ok()?;
            (unsafe { (nvml.init)() } == NVML_SUCCESS).then_some(nvml)
        };
        NVML.get_or_init(open).as_ref()
    }

    impl Nvml {
        fn device(&self, bus: &CStr) -> Option<Handle> {
            let mut handle: Handle = std::ptr::null_mut();
            let code = unsafe { (self.by_bus)(bus.as_ptr(), &mut handle) };
            (code == NVML_SUCCESS).then_some(handle)
        }

        /// The executable's file name, when this process may see it.
        fn name(&self, pid: c_uint) -> Option<String> {
            let mut buf = vec![0 as c_char; PATH_MAX];
            let code = unsafe { (self.process_name)(pid, buf.as_mut_ptr(), PATH_MAX as c_uint) };
            if code != NVML_SUCCESS {
                return None;
            }
            let path = unsafe { CStr::from_ptr(buf.as_ptr()) }.to_string_lossy();
            let name = path.rsplit(['/', '\\']).next().unwrap_or_default();
            Some(name.to_string()).filter(|n| !n.is_empty())
        }
    }

    /// Every process `list` reports, asking again while the list grows.
    fn running(list: Running, device: Handle) -> Option<Vec<Info>> {
        let mut infos: Vec<Info> = Vec::new();
        loop {
            let mut count = infos.len() as c_uint;
            let out = match infos.is_empty() {
                true => std::ptr::null_mut(),
                false => infos.as_mut_ptr(),
            };
            match unsafe { list(device, &mut count, out) } {
                NVML_SUCCESS => {
                    infos.truncate(count as usize);
                    return Some(infos);
                }
                NVML_ERROR_INSUFFICIENT_SIZE => infos.resize(count as usize, Info::default()),
                _ => return None,
            }
        }
    }

    /// CUDA device `ordinal`'s PCI bus id, without a context.
    fn bus_id(ordinal: usize) -> Option<std::ffi::CString> {
        let driver = driver().ok()?;
        driver
            .check(unsafe { (driver.cu_init)(0) }, "cuInit")
            .ok()?;
        let get = |d: &mut c_int| unsafe { (driver.cu_device_get)(d, ordinal as c_int) };
        let device = driver.int("cuDeviceGet", get).ok()?;
        let get_bus = driver.cu_device_get_pci_bus_id;
        let bus = driver
            .device_name(get_bus, "cuDeviceGetPCIBusId", device)
            .ok()?;
        std::ffi::CString::new(bus).ok()
    }

    /// A CUDA device by ordinal, for NVML queries.
    pub struct Gpu(pub usize);

    impl Pressure for Gpu {
        fn others(&self) -> Option<Vec<Process>> {
            let nvml = nvml()?;
            let device = nvml.device(&bus_id(self.0)?)?;
            let mut infos = running(nvml.compute, device)?;
            // Some devices fail the graphics query.
            infos.extend(running(nvml.graphics, device).unwrap_or_default());
            let mut others: Vec<Process> = Vec::new();
            for info in infos {
                if info.pid == std::process::id() || others.iter().any(|p| p.pid == info.pid) {
                    continue;
                }
                let name = nvml.name(info.pid);
                others.push(Process {
                    pid: info.pid,
                    name,
                });
            }
            Some(others)
        }
    }
}
