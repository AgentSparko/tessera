//! HIP runtime and hiprtc bindings, loaded at runtime with dlopen.

use crate::Error;
use crate::api::{LaunchFn, entry};
use crate::dl::once;
use crate::rtc::Rtc;
use crate::rtc_search::{Root, Search};
use std::ffi::{c_char, c_int, c_void};
use std::sync::OnceLock;
use tessera_dl::message;

pub type HipError = c_int;
pub(crate) type HipDeviceptr = u64;
pub(crate) type HipGraph = *mut c_void;
pub(crate) type HipGraphExec = *mut c_void;
pub(crate) type HipGraphNode = *mut c_void;

pub(crate) const HIP_SUCCESS: HipError = 0;
pub(crate) const MEMCPY_HOST_TO_DEVICE: c_int = 1;
pub(crate) const MEMCPY_DEVICE_TO_HOST: c_int = 2;
pub(crate) const MEMCPY_DEVICE_TO_DEVICE: c_int = 3;
pub(crate) const HOST_MALLOC_MAPPED: u32 = 2;
pub(crate) const HOST_REGISTER_MAPPED: u32 = 2;
pub(crate) const IPC_LAZY_ENABLE_PEER: u32 = 1;
/// `hipDeviceAttribute_t`, with HIP 6 and 7 numbering.
pub(crate) const ATTR_INTEGRATED: c_int = 16;
pub(crate) const ATTR_COMPUTE_CAPABILITY_MAJOR: c_int = 23;
pub(crate) const ATTR_MEMORY_BUS_WIDTH: c_int = 59;
pub(crate) const ATTR_MEMORY_CLOCK_RATE: c_int = 60;
pub(crate) const ATTR_COMPUTE_CAPABILITY_MINOR: c_int = 61;
pub(crate) const ATTR_MULTIPROCESSOR_COUNT: c_int = 63;
pub(crate) const ATTR_WARP_SIZE: c_int = 87;
/// AMD attributes start at 10000.
pub(crate) const ATTR_WALL_CLOCK_RATE: c_int = 10017;
pub(crate) const HIP_STREAM_NON_BLOCKING: u32 = 1;
/// Other threads may still synchronize while a capture is open.
pub(crate) const HIP_STREAM_CAPTURE_MODE_RELAXED: c_int = 2;

/// `hipDeviceProp_tR0600` layout for ROCm 6 and 7.
#[repr(C)]
struct DeviceProp {
    _head: [u8; 280],
    _luid_mask: u32,
    _mem_a: [usize; 2],
    _regs_warp: [c_int; 2],
    _mem_pitch: usize,
    _dims: [c_int; 8],
    _const_mem: usize,
    major: c_int,
    minor: c_int,
    _tex_align: [usize; 2],
    _tex: [c_int; 46],
    _surf_align: usize,
    _caps_a: [c_int; 16],
    _shared_mp: usize,
    _caps_b: [c_int; 12],
    _shared_optin: usize,
    _caps_c: [c_int; 4],
    _shared_res: usize,
    _caps_d: [c_int; 108],
    gcn_arch_name: [c_char; 256],
    _max_shared_mp: usize,
    _clock_arch: [u32; 2],
    _hdp: [*mut c_void; 2],
    _tail: [c_int; 6],
}

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(size_of::<DeviceProp>() == 1472);
    assert!(align_of::<DeviceProp>() == 8);
    assert!(std::mem::offset_of!(DeviceProp, major) == 360);
    assert!(std::mem::offset_of!(DeviceProp, minor) == 364);
    assert!(std::mem::offset_of!(DeviceProp, gcn_arch_name) == 1160);
};

impl DeviceProp {
    /// Zeroed properties buffer for `hipGetDevicePropertiesR0600`.
    fn zeroed() -> Self {
        // SAFETY: plain C scalars and pointers accept zero.
        unsafe { std::mem::zeroed() }
    }
}

type HipSetDevice = unsafe extern "C" fn(c_int) -> HipError;
type HipGetDeviceProperties = unsafe extern "C" fn(*mut DeviceProp, c_int) -> HipError;
type HipMemcpy = unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int) -> HipError;
type HipMemcpyAsync =
    unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int, *mut c_void) -> HipError;
type HipMemset = unsafe extern "C" fn(HipDeviceptr, c_int, usize) -> HipError;
type HipGraphInstantiate = unsafe extern "C" fn(
    *mut HipGraphExec,
    HipGraph,
    *mut HipGraphNode,
    *mut c_char,
    usize,
) -> HipError;
type HipGetErrorName = unsafe extern "C" fn(HipError) -> *const c_char;
type HipGetErrorString = unsafe extern "C" fn(HipError) -> *const c_char;

tessera_dl::library! {
    /// Resolved runtime entry points. The dlopen handle stays open.
    pub struct Runtime as "HIP runtime" in [
        "libamdhip64.so",
        "libamdhip64.so.7",
        "libamdhip64.so.6",
        "/opt/rocm/lib/libamdhip64.so",
    ] {
        pub hip_init: entry::Init = "hipInit",
        pub hip_runtime_get_version: entry::Int = "hipRuntimeGetVersion",
        pub hip_device_get_attribute: entry::Attribute = "hipDeviceGetAttribute",
        pub hip_device_total_mem: entry::Total = "hipDeviceTotalMem",
        pub hip_get_device_count: entry::Int = "hipGetDeviceCount",
        pub hip_set_device: HipSetDevice = "hipSetDevice",
        pub hip_device_get_name: entry::Name = "hipDeviceGetName",
        pub hip_device_get_pci_bus_id: entry::Name = "hipDeviceGetPCIBusId",
        hip_get_device_properties: HipGetDeviceProperties = "hipGetDevicePropertiesR0600",
        pub hip_module_load_data: entry::Load = "hipModuleLoadData",
        pub hip_module_unload: entry::OnHandle = "hipModuleUnload",
        pub hip_module_get_function: entry::Function = "hipModuleGetFunction",
        pub hip_malloc: entry::Alloc = "hipMalloc",
        pub hip_mem_get_info: entry::MemInfo = "hipMemGetInfo",
        pub hip_free: entry::Free = "hipFree",
        pub hip_host_malloc: entry::HostAlloc = "hipHostMalloc",
        pub hip_host_get_device_pointer: entry::HostMap = "hipHostGetDevicePointer",
        pub hip_host_free: entry::HostFree = "hipHostFree",
        pub hip_host_register: entry::Register = "hipHostRegister",
        pub hip_host_unregister: entry::HostFree = "hipHostUnregister",
        pub hip_ipc_get_mem_handle: entry::IpcExport = "hipIpcGetMemHandle",
        pub hip_ipc_open_mem_handle: entry::IpcOpen = "hipIpcOpenMemHandle",
        pub hip_ipc_close_mem_handle: entry::IpcClose = "hipIpcCloseMemHandle",
        pub hip_occupancy: entry::Occupancy = "hipModuleOccupancyMaxActiveBlocksPerMultiprocessor",
        pub hip_func_get_attribute: entry::FuncAttr = "hipFuncGetAttribute",
        pub hip_memcpy: HipMemcpy = "hipMemcpy",
        pub hip_memcpy_async: HipMemcpyAsync = "hipMemcpyAsync",
        pub hip_memset: HipMemset = "hipMemset",
        pub hip_module_launch_kernel: LaunchFn = "hipModuleLaunchKernel",
        pub hip_stream_create: entry::Stream = "hipStreamCreateWithFlags",
        pub hip_stream_create_priority: entry::PriorityStream = "hipStreamCreateWithPriority",
        pub hip_stream_priority_range: entry::PriorityRange = "hipDeviceGetStreamPriorityRange",
        pub hip_stream_destroy: entry::OnHandle = "hipStreamDestroy",
        pub hip_stream_synchronize: entry::OnHandle = "hipStreamSynchronize",
        pub hip_stream_wait_event: entry::StreamWait = "hipStreamWaitEvent",
        pub hip_stream_begin_capture: entry::Capture = "hipStreamBeginCapture",
        pub hip_stream_end_capture: entry::EndCapture = "hipStreamEndCapture",
        pub hip_graph_instantiate: HipGraphInstantiate = "hipGraphInstantiate",
        pub hip_graph_launch: entry::Replay = "hipGraphLaunch",
        pub hip_graph_exec_destroy: entry::OnHandle = "hipGraphExecDestroy",
        pub hip_graph_destroy: entry::OnHandle = "hipGraphDestroy",
        pub hip_event_create: entry::Stream = "hipEventCreateWithFlags",
        pub hip_event_record: entry::Replay = "hipEventRecord",
        pub hip_event_elapsed_time: entry::Elapsed = "hipEventElapsedTime",
        pub hip_event_destroy: entry::OnHandle = "hipEventDestroy",
        pub hip_module_get_global: entry::Global = "hipModuleGetGlobal",
        hip_get_error_name: HipGetErrorName = "hipGetErrorName",
        hip_get_error_string: HipGetErrorString = "hipGetErrorString",
    }
}

impl Runtime {
    /// Turn a failed return code into an error naming `what`.
    pub fn check(&self, code: HipError, what: &str) -> Result<(), Error> {
        if code == HIP_SUCCESS {
            return Ok(());
        }
        let name = unsafe { message((self.hip_get_error_name)(code)) };
        let msg = unsafe { message((self.hip_get_error_string)(code)) };
        Err(Error::Rocm(format!("{what} failed: {name} ({code}) {msg}")))
    }

    /// Reads `(arch, target)` from `hipGetDevicePropertiesR0600`.
    pub(crate) fn device_arch(
        &self,
        device: c_int,
        major: i32,
        minor: i32,
    ) -> Result<(String, String), Error> {
        let mut prop = DeviceProp::zeroed();
        let code = unsafe { (self.hip_get_device_properties)(&mut prop, device) };
        self.check(code, "hipGetDevicePropertiesR0600")?;
        if prop.major != major || prop.minor != minor {
            return Err(Error::Rocm(format!(
                "hipGetDevicePropertiesR0600 mismatch: ({}, {}) != ({major}, {minor})",
                prop.major, prop.minor
            )));
        }
        parse_arch(&prop.gcn_arch_name).ok_or_else(|| {
            Error::Rocm(format!(
                "hipGetDevicePropertiesR0600 returned invalid gcnArchName for device {device}"
            ))
        })
    }
}

/// Extracts `(arch, target)` from a NUL-terminated `gcnArchName` buffer.
pub(crate) fn parse_arch(raw: &[c_char]) -> Option<(String, String)> {
    let len = raw.iter().position(|&c| c == 0).unwrap_or(raw.len());
    let mut bytes = Vec::with_capacity(len);
    for &c in &raw[..len] {
        bytes.push(c as u8);
    }
    let text = std::str::from_utf8(&bytes).ok()?.trim();
    if text.is_empty() {
        return None;
    }
    let mut parts = text.split(':');
    let arch = parts.next()?;
    let valid_arch = !arch.is_empty()
        && arch.as_bytes()[0].is_ascii_alphabetic()
        && arch
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_');
    if !valid_arch {
        return None;
    }
    for feat in parts {
        let valid_feat = !feat.is_empty()
            && feat
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'_'));
        if !valid_feat {
            return None;
        }
    }
    Some((arch.to_string(), text.to_string()))
}

/// The process-wide HIP runtime, opened on first use.
pub fn runtime() -> Result<&'static Runtime, Error> {
    static RUNTIME: OnceLock<Result<Runtime, String>> = OnceLock::new();
    once(&RUNTIME, open_runtime, |msg| {
        Error::Rocm(format!("HIP runtime unavailable: {msg}"))
    })
}

/// The runtime file name before its major version.
const RUNTIME_STEM: &str = "libamdhip64.so.";

/// Opens the runtime from the library path or ROCm.
fn open_runtime() -> Result<Runtime, String> {
    let (roots, found) = HIPRTC.search.newest(RUNTIME_STEM);
    Runtime::open(&found).map_err(|e| {
        HIPRTC
            .search
            .failure(&["libamdhip64.so.N"], &roots, Some(&e))
    })
}

/// hiprtc compiles the CUDA-dialect sources for AMD devices.
pub(crate) static HIPRTC: Rtc = Rtc {
    name: "hiprtc",
    prefix: "hiprtc",
    code: "Code",
    libraries: &["libhiprtc.so", "libhiprtc.so.7", "libhiprtc.so.6"],
    search: Search {
        noun: "ROCm",
        homes: &["ROCM_PATH"],
        roots: &[
            Root::Fixed("/opt/rocm"),
            Root::Versions {
                parent: "/opt",
                prefix: "rocm-",
            },
            Root::Versions {
                parent: "/opt/rocm",
                prefix: "core-",
            },
        ],
        subdirs: &["lib"],
        library: "libhiprtc.so.",
        builtins: "libhiprtc-builtins.so.",
    },
    install: "install ROCm",
    error: Error::Rocm,
    serial: None,
    lib: OnceLock::new(),
};
