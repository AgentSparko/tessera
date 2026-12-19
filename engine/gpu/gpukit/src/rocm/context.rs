//! The HIP runtime behind the shared context.

use std::ffi::{CStr, c_int};
use std::sync::OnceLock;

use super::hip::{self, Runtime};
use crate::api::{self, Api, Call, Handle, Kernel, Kind, LaunchSpec};
use crate::backend::Backend;
use crate::cache;
use crate::launch::{Interposer, KernelArgs, interposer};
use crate::platform::{Asked, Platform};
use crate::{Error, Limits};

pub use crate::api::ContextConfig;

/// A HIP device plus a cache of loaded modules.
pub type Context = api::Context<Runtime>;

/// The architecture, target ID, and platform once open.
pub struct Own {
    arch: String,
    target: String,
    platform: OnceLock<Platform>,
    interposer: Option<Box<dyn Interposer>>,
}

/// One `hipDeviceGetAttribute`.
fn device_attr(r: &Runtime, device: c_int, which: c_int) -> Result<i32, Error> {
    r.int("hipDeviceGetAttribute", |v| unsafe {
        (r.hip_device_get_attribute)(v, which, device)
    })
}

impl Context {
    /// Initialize the runtime and select one device.
    pub fn new(config: ContextConfig) -> Result<Self, Error> {
        let runtime = hip::runtime()?;
        runtime.check(unsafe { (runtime.hip_init)(0) }, "hipInit")?;
        let (count, ordinal) = (runtime.hip_get_device_count, config.device_ordinal);
        runtime.visible(count, "hipGetDeviceCount", ordinal, "HIP")?;
        let device = ordinal as c_int;
        let get_name = runtime.hip_device_get_name;
        let mut name = runtime.device_name(get_name, "hipDeviceGetName", device)?;
        // APU GPU agents often report an empty marketing name.
        if name.is_empty() {
            name = format!("HIP device {device}");
        }

        let major = device_attr(runtime, device, hip::ATTR_COMPUTE_CAPABILITY_MAJOR)?;
        let minor = device_attr(runtime, device, hip::ATTR_COMPUTE_CAPABILITY_MINOR)?;
        let (arch, target) = runtime.device_arch(device, major, minor)?;
        let own = Own {
            arch,
            target,
            platform: OnceLock::new(),
            interposer: interposer(Backend::Rocm),
        };
        let pci = runtime
            .device_name(
                runtime.hip_device_get_pci_bus_id,
                "hipDeviceGetPCIBusId",
                device,
            )
            .ok();
        let numa = pci.as_deref().and_then(crate::numa::device_node);
        let ctx = Self::made(runtime, own, device, name, numa);
        ctx.set_current()?;
        let platform = ctx.ask_platform()?;
        let _ = ctx.own().platform.set(platform);
        Ok(ctx)
    }

    /// One `hipDeviceGetAttribute`.
    fn attr(&self, which: c_int) -> Result<i32, Error> {
        device_attr(self.runtime(), self.device(), which)
    }

    /// Base GCN architecture name, read from `gcnArchName` at open.
    fn arch(&self) -> String {
        self.own().arch.clone()
    }

    /// Full GCN target ID, including target features when present.
    fn target(&self) -> &str {
        &self.own().target
    }

    /// The device as asked, with its row.
    pub fn platform(&self) -> Platform {
        self.own().platform.get().expect("set when opened").clone()
    }

    /// Reads every platform field. A failed read stops the open.
    fn ask_platform(&self) -> Result<Platform, Error> {
        let mut v: c_int = 0;
        let rc = unsafe { (self.runtime().hip_runtime_get_version)(&mut v) };
        self.runtime().check(rc, "hipRuntimeGetVersion")?;
        let mut total: usize = 0;
        let rc = unsafe { (self.runtime().hip_device_total_mem)(&mut total, self.device()) };
        self.runtime().check(rc, "hipDeviceTotalMem")?;
        let integrated = self.attr(hip::ATTR_INTEGRATED)? != 0;
        let lanes = lanes_checked(self.attr(hip::ATTR_WARP_SIZE))?;
        // RDNA reports two-CU workgroup processors.
        let raw_units = self.attr(hip::ATTR_MULTIPROCESSOR_COUNT)? as usize;
        let units = if lanes == 32 {
            raw_units * 2
        } else {
            raw_units
        };
        // Some runtimes lack clock or bus width.
        let bandwidth = match (
            self.attr(hip::ATTR_MEMORY_CLOCK_RATE),
            self.attr(hip::ATTR_MEMORY_BUS_WIDTH),
        ) {
            (Ok(clock), Ok(bus)) => rocm_bandwidth(clock, bus, lanes, integrated),
            (clock, bus) => {
                let why = clock.err().or(bus.err()).map(|e| e.to_string());
                eprintln!(
                    "tessera: rocm: memory bandwidth unknown: {}",
                    why.unwrap_or_default()
                );
                0.0
            }
        };
        Ok(Platform::new(Asked {
            backend: crate::backend::Backend::Rocm.name(),
            arch: self.arch(),
            name: self.name().to_string(),
            driver: format!("{}.{}", v / 10_000_000, (v / 100_000) % 100),
            limits: limits_for(lanes),
            units,
            bandwidth,
            integrated,
            memory: api::device_memory(total as u64, integrated),
        }))
    }

    pub fn runtime(&self) -> &'static Runtime {
        self.api()
    }
}

/// Scales HIP MCLK for RDNA GDDR6 and LPDDR5.
fn rocm_bandwidth(clock_khz: i32, bus_bits: i32, lanes: usize, integrated: bool) -> f64 {
    let base = api::bandwidth(clock_khz, bus_bits);
    match (lanes == 32 && clock_khz <= 3_000_000, integrated) {
        (true, true) => 4.0 * base,
        (true, false) => 8.0 * base,
        (false, _) => base,
    }
}

/// Lanes come from the device. The rest are AMD constants.
fn limits_for(lanes: usize) -> Limits {
    Limits {
        lanes,
        group_bytes: 64 * 1024,
        dynamic_group_bytes: 0,
        group_threads: 1024,
        compiler: true,
        pdl: false,
        msl_bfloat: false,
        tensor_ops: false,
        max_buffer_bytes: None,
    }
}

/// A failed or zero read is an error.
pub(super) fn lanes_checked(read: Result<i32, Error>) -> Result<usize, Error> {
    match read {
        Ok(0) => Err(Error::Rocm("warpSize read zero lanes".into())),
        Ok(lanes) if lanes < 0 => Err(Error::Rocm(format!("warpSize read {lanes} lanes"))),
        Ok(lanes) => Ok(lanes as usize),
        Err(e) => Err(Error::Rocm(format!("warpSize read failed: {e}"))),
    }
}

impl Api for Runtime {
    type Own = Own;

    const BACKEND: Backend = Backend::Rocm;

    api::shared_api! {
        context: Context,
        error: Error::Rocm,
        check: Runtime::check,
        synchronize: (hip_stream_synchronize, "hipStreamSynchronize"),
        begin_capture: (
            hip_stream_begin_capture, "hipStreamBeginCapture", hip::HIP_STREAM_CAPTURE_MODE_RELAXED
        ),
        end_capture: (hip_stream_end_capture, "hipStreamEndCapture"),
        replay: (hip_graph_launch, "hipGraphLaunch"),
        unload: (hip_module_unload, hip_graph_exec_destroy, hip_graph_destroy, hip_stream_destroy),
        events: (
            hip_event_create,
            hip_event_record,
            hip_stream_wait_event,
            hip_event_elapsed_time,
            hip_event_destroy
        ),
        global: hip_module_get_global,
        load: (hip_module_load_data, "hipModuleLoadData"),
        function: (hip_module_get_function, "hipModuleGetFunction"),
        alloc: (hip_malloc, "hipMalloc"),
        free: hip_free,
        free_memory: (hip_mem_get_info, "hipMemGetInfo"),
        host_alloc: (
            hip_host_malloc, "hipHostMalloc", hip::HOST_MALLOC_MAPPED,
            hip_host_get_device_pointer, "hipHostGetDevicePointer"
        ),
        host_free: hip_host_free,
        register: (
            hip_host_register, "hipHostRegister", hip::HOST_REGISTER_MAPPED, hip_host_unregister
        ),
        ipc: (
            hip_ipc_get_mem_handle, "hipIpcGetMemHandle",
            hip_ipc_open_mem_handle, "hipIpcOpenMemHandle",
            hip::IPC_LAZY_ENABLE_PEER,
            hip_ipc_close_mem_handle
        ),
        occupancy: (hip_occupancy, "hipModuleOccupancyMaxActiveBlocksPerMultiprocessor"),
        func_attr: (hip_func_get_attribute, "hipFuncGetAttribute"),
        zero: (hip_memset, "hipMemset"),
    }

    fn ticks(ctx: &Context) -> f64 {
        // `wall_clock64` counts at this rate, in kHz.
        ctx.attr(hip::ATTR_WALL_CLOCK_RATE)
            .map_or(1e8, |khz| khz as f64 * 1e3)
    }

    fn set_current(&self, _: &Own, device: c_int) -> Result<(), Error> {
        self.check(unsafe { (self.hip_set_device)(device) }, "hipSetDevice")
    }

    fn stream(&self) -> Result<Handle, Error> {
        let flags = hip::HIP_STREAM_NON_BLOCKING;
        self.out("hipStreamCreateWithFlags", |s| unsafe {
            (self.hip_stream_create)(s, flags)
        })
    }

    fn stream_high(&self) -> Result<Handle, Error> {
        let (mut least, mut greatest) = (0, 0);
        let rc = unsafe { (self.hip_stream_priority_range)(&mut least, &mut greatest) };
        if rc != 0 {
            return self.stream();
        }
        self.out("hipStreamCreateWithPriority", |s| unsafe {
            (self.hip_stream_create_priority)(s, hip::HIP_STREAM_NON_BLOCKING, greatest)
        })
    }

    fn instantiate(&self, graph: Handle) -> Result<Handle, Error> {
        let (none, nothing) = (std::ptr::null_mut(), std::ptr::null_mut());
        self.out("hipGraphInstantiate", |e| unsafe {
            (self.hip_graph_instantiate)(e, graph, none, nothing, 0)
        })
    }

    fn launch(&self, call: &Call) -> Result<(), Error> {
        let code = unsafe { api::plain(self.hip_module_launch_kernel, call) };
        self.check(code, "hipModuleLaunchKernel")
    }

    fn before_replay(&self, own: &Own) -> Result<(), Error> {
        match &own.interposer {
            Some(i) => i.before_replay(self),
            None => Ok(()),
        }
    }

    fn launch_with(
        &self,
        own: &Own,
        kernel: &Kernel<Self>,
        spec: LaunchSpec,
        args: &mut KernelArgs,
    ) -> Result<(), Error> {
        if let Some(i) = &own.interposer
            && i.launch(self, (kernel.name(), kernel.module_raw()), spec, args)?
        {
            return Ok(());
        }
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

    fn on_alloc(&self, own: &Own, ptr: u64, size: usize) {
        if let Some(i) = &own.interposer {
            i.on_alloc(ptr, size);
        }
    }

    fn free_ptr(&self, own: &Own, _device: c_int, ptr: u64) {
        if let Some(i) = &own.interposer {
            i.on_free(self, ptr);
        }
        self.free(ptr);
    }

    fn on_pin(&self, own: &Own, host: u64, dev: u64, size: usize) {
        if let Some(i) = &own.interposer {
            i.on_pin(host, dev, size);
        }
    }

    fn on_unpin(&self, own: &Own, host: u64) {
        if let Some(i) = &own.interposer {
            i.on_unpin(self, host);
        }
    }

    fn on_write(&self, own: &Own, ptr: u64, size: usize) {
        if let Some(i) = &own.interposer {
            i.on_write(self, ptr, size);
        }
    }

    fn close(&self, own: &Own) {
        if let Some(i) = &own.interposer {
            i.close(self);
        }
    }

    fn upload(&self, ptr: u64, bytes: &[u8]) -> Result<(), Error> {
        let (dst, src) = (ptr as *mut _, bytes.as_ptr().cast());
        let to = hip::MEMCPY_HOST_TO_DEVICE;
        let code = unsafe { (self.hip_memcpy)(dst, src, bytes.len(), to) };
        self.check(code, "hipMemcpy to device")
    }

    fn download(&self, ptr: u64, bytes: &mut [u8]) -> Result<(), Error> {
        let (dst, src) = (bytes.as_mut_ptr().cast(), ptr as *const _);
        let to = hip::MEMCPY_DEVICE_TO_HOST;
        let code = unsafe { (self.hip_memcpy)(dst, src, bytes.len(), to) };
        self.check(code, "hipMemcpy to host")
    }

    fn upload_async(&self, ptr: u64, bytes: &[u8], stream: Handle) -> Result<(), Error> {
        let (dst, src) = (ptr as *mut _, bytes.as_ptr().cast());
        let to = hip::MEMCPY_HOST_TO_DEVICE;
        let code = unsafe { (self.hip_memcpy_async)(dst, src, bytes.len(), to, stream) };
        self.check(code, "hipMemcpyAsync to device")
    }

    fn download_async(&self, ptr: u64, bytes: &mut [u8], stream: Handle) -> Result<(), Error> {
        let (dst, src) = (bytes.as_mut_ptr().cast(), ptr as *const _);
        let to = hip::MEMCPY_DEVICE_TO_HOST;
        let code = unsafe { (self.hip_memcpy_async)(dst, src, bytes.len(), to, stream) };
        self.check(code, "hipMemcpyAsync to host")
    }

    fn copy_d2d(&self, dst: u64, src: u64, size: usize, stream: Handle) -> Result<(), Error> {
        let (d, s) = (dst as *mut _, src as *const _);
        let kind = hip::MEMCPY_DEVICE_TO_DEVICE;
        let code = unsafe { (self.hip_memcpy_async)(d, s, size, kind, stream) };
        self.check(code, "hipMemcpyAsync")
    }

    fn compile_image(
        ctx: &Context,
        name: &str,
        source: &str,
        flags: &[&str],
        allow_pack: bool,
    ) -> Result<(Vec<u8>, bool), Error> {
        let local = with_key(ctx, name, source, flags, |key, _| {
            cache::current().load_local(key, "hsaco")
        });
        if let Some(bytes) = local {
            return Ok((bytes, false));
        }
        let arch = ctx.arch();
        if allow_pack
            && flags.is_empty()
            && let Some(bytes) =
                cache::current().load_pack("rocm", &arch, &ROCM_FLAGS, source, "hsaco")
        {
            return Ok((bytes, true));
        }
        ctx.set_current()?;
        let image = with_key(ctx, name, source, flags, |key, unit| {
            cache::current().load_or(key, "hsaco", |opts| hip::HIPRTC.compile(unit, source, opts))
        })?;
        Ok((image, false))
    }

    fn cached(ctx: &Context, name: &str, source: &str) -> bool {
        let local = with_key(ctx, name, source, &[], |key, _| {
            cache::current().has(key, "hsaco")
        });
        if local {
            return true;
        }
        let arch = ctx.arch();
        cache::current().has_pack("rocm", &arch, &ROCM_FLAGS, source, "hsaco")
    }
}

const ROCM_FLAGS: [&str; 1] = ["-std=c++17"];

fn with_key<T>(
    ctx: &Context,
    name: &str,
    source: &str,
    flags: &[&str],
    then: impl FnOnce(cache::CacheKey<'_>, &str) -> T,
) -> T {
    let arch = ctx.target();
    let compiler = hip::HIPRTC.version_tag();
    let unit = match name.is_empty() {
        true => "kernel.hip".into(),
        false if name.contains('.') => name.to_string(),
        false => format!("{name}.hip"),
    };
    let mut opts = Vec::with_capacity(ROCM_FLAGS.len() + flags.len());
    opts.extend_from_slice(&ROCM_FLAGS);
    opts.extend_from_slice(flags);
    // Without --offload-arch, hiprtc targets the current device.
    let key = cache::CacheKey {
        backend: "rocm",
        compiler: &compiler,
        arch,
        unit: &unit,
        base: &opts,
        source,
    };
    then(key, &unit)
}

impl crate::launch::Raw for Runtime {
    fn alloc(&self, size: usize) -> Result<u64, Error> {
        Api::alloc(self, size)
    }

    fn free(&self, ptr: u64) {
        Api::free(self, ptr);
    }

    fn stream(&self) -> Result<Handle, Error> {
        Api::stream(self)
    }

    fn destroy_stream(&self, stream: Handle) {
        self.destroy(Kind::Stream, stream);
    }

    fn wait(&self, stream: Handle) -> Result<(), Error> {
        Api::wait(self, stream)
    }

    fn download_async(&self, ptr: u64, out: &mut [u8], stream: Handle) -> Result<(), Error> {
        Api::download_async(self, ptr, out, stream)
    }

    fn mem_info(&self) -> Option<(u64, u64)> {
        let (mut free, mut total) = (0usize, 0usize);
        let code = unsafe { (self.hip_mem_get_info)(&mut free, &mut total) };
        (code == 0).then_some((free as u64, total as u64))
    }

    fn capturing(&self) -> bool {
        !<Runtime as Api>::capturing()
            .with(std::cell::Cell::get)
            .is_null()
    }

    fn function(&self, module: Handle, name: &CStr) -> Result<Handle, Error> {
        Api::function(self, module, name)
    }

    fn launch(&self, kernel: Handle, spec: LaunchSpec, args: &mut KernelArgs) -> Result<(), Error> {
        let mut params = args.pointers();
        Api::launch(
            self,
            &Call {
                kernel,
                grid: spec.grid,
                block: spec.block,
                shared_bytes: spec.shared_bytes,
                stream: spec.stream,
                params: params.as_mut_ptr(),
            },
        )
    }
}
