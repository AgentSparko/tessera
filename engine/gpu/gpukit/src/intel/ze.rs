//! The Level Zero core API used by the Intel backend.

use crate::Error;
use std::ffi::{c_char, c_void};
use std::ptr::null_mut;
use std::sync::OnceLock;

#[derive(Clone, Copy, Default, PartialEq, Eq)]
#[repr(transparent)]
pub(super) struct Handle(pub *mut c_void);

/// A context handle, so a driver handle cannot be passed.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(super) struct Ctx(pub Handle);

// Callers serialize list and kernel changes.
unsafe impl Send for Handle {}
unsafe impl Sync for Handle {}

macro_rules! descriptor {
    ($name:ident, $tag:literal, $($field:ident: $ty:ty),* $(,)?) => {
        #[repr(C)]
        pub(super) struct $name {
            pub kind: u32,
            pub next: *mut c_void,
            $(pub $field: $ty,)*
        }

        impl Default for $name {
            fn default() -> Self {
                Self { kind: $tag, next: null_mut(), $($field: Default::default(),)* }
            }
        }
    };
}

#[repr(transparent)]
pub(super) struct Name(pub [c_char; 256]);

impl Default for Name {
    fn default() -> Self {
        Self([0; 256])
    }
}

descriptor!(Properties, 0x0002_0006,
    device_type: u32, vendor: u32, device_id: u32, flags: u32,
    subdevice: u32, clock: u32, max_alloc: u64, contexts: u32,
    priority: u32, threads_per_eu: u32, simd: u32, eus: u32,
    subslices: u32, slices: u32, timer: u64, timestamp_bits: u32,
    kernel_timestamp_bits: u32, uuid: [u8; 16], name: Name,
);
descriptor!(Compute, 4, group_size: u32, group_dims: [u32; 3],
    grid_dims: [u32; 3], local_bytes: u32, subgroup_count: u32, subgroups: [u32; 8],
);
descriptor!(QueueGroup, 6, flags: u32, fill_pattern: usize, queues: u32);
descriptor!(Memory, 7, flags: u32, clock: u32, bus: u32, bytes: u64, name: Name);
descriptor!(Driver, 1, uuid: [u8; 16], version: u32);
descriptor!(ContextDesc, 0xd, flags: u32);
descriptor!(QueueDesc, 0xe, ordinal: u32, index: u32, flags: u32, mode: u32, priority: u32);
descriptor!(ListDesc, 0xf, ordinal: u32, flags: u32);
descriptor!(AllocDesc, 0x15, flags: u32, ordinal: u32);
descriptor!(HostDesc, 0x16, flags: u32);
descriptor!(ModuleDesc, 0x1b, format: u32, len: usize, image: *const u8,
    build_flags: *const c_char, constants: *const c_void,
);
descriptor!(KernelDesc, 0x1d, flags: u32, name: *const c_char);
descriptor!(KernelProps, 0x1e, args: u32, req_group: [u32; 3],
    req_subgroups: u32, req_subgroup: u32, max_subgroup: u32,
    max_subgroups: u32, local_bytes: u32, private_bytes: u32,
    spill_bytes: u32, uuid: [u8; 32],
);

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct IpcMemHandle(pub [u8; 64]);

impl Default for IpcMemHandle {
    fn default() -> Self {
        Self([0; 64])
    }
}

type ResultCode = u32;
type Destroy = unsafe extern "C" fn(Handle) -> ResultCode;
type WaitList = *const Handle;

tessera_dl::library! {
    pub(super) struct Api as "Level Zero" in ["libze_loader.so.1", "libze_loader.so"] {
        pub init: unsafe extern "C" fn(u32) -> ResultCode = "zeInit",
        pub drivers: unsafe extern "C" fn(*mut u32, *mut Handle) -> ResultCode = "zeDriverGet",
        pub devices: unsafe extern "C" fn(Handle, *mut u32, *mut Handle) -> ResultCode = "zeDeviceGet",
        pub driver_properties: unsafe extern "C" fn(Handle, *mut Driver) -> ResultCode = "zeDriverGetProperties",
        pub properties: unsafe extern "C" fn(Handle, *mut Properties) -> ResultCode = "zeDeviceGetProperties",
        pub compute: unsafe extern "C" fn(Handle, *mut Compute) -> ResultCode = "zeDeviceGetComputeProperties",
        pub memory: unsafe extern "C" fn(Handle, *mut u32, *mut Memory) -> ResultCode = "zeDeviceGetMemoryProperties",
        pub groups: unsafe extern "C" fn(Handle, *mut u32, *mut QueueGroup) -> ResultCode = "zeDeviceGetCommandQueueGroupProperties",
        pub context_create: unsafe extern "C" fn(Handle, *const ContextDesc, *mut Handle) -> ResultCode = "zeContextCreate",
        pub context_destroy: Destroy = "zeContextDestroy",
        pub list_create: unsafe extern "C" fn(Handle, Handle, *const QueueDesc, *mut Handle) -> ResultCode = "zeCommandListCreateImmediate",
        pub list_regular: unsafe extern "C" fn(Handle, Handle, *const ListDesc, *mut Handle) -> ResultCode = "zeCommandListCreate",
        pub list_close: unsafe extern "C" fn(Handle) -> ResultCode = "zeCommandListClose",
        pub list_destroy: Destroy = "zeCommandListDestroy",
        pub append_lists: unsafe extern "C" fn(Handle, u32, *const Handle, Handle, u32, WaitList) -> ResultCode = "zeCommandListImmediateAppendCommandListsExp",
        pub barrier: unsafe extern "C" fn(Handle, Handle, u32, WaitList) -> ResultCode = "zeCommandListAppendBarrier",
        pub write_stamp: unsafe extern "C" fn(Handle, *mut u64, Handle, u32, WaitList) -> ResultCode = "zeCommandListAppendWriteGlobalTimestamp",
        pub wait: unsafe extern "C" fn(Handle, u64) -> ResultCode = "zeCommandListHostSynchronize",
        pub alloc: unsafe extern "C" fn(Handle, *const AllocDesc, usize, usize, Handle, *mut *mut c_void) -> ResultCode = "zeMemAllocDevice",
        pub alloc_host: unsafe extern "C" fn(Handle, *const HostDesc, usize, usize, *mut *mut c_void) -> ResultCode = "zeMemAllocHost",
        pub free: unsafe extern "C" fn(Handle, *mut c_void) -> ResultCode = "zeMemFree",
        pub ipc_get: unsafe extern "C" fn(Handle, *const c_void, *mut IpcMemHandle) -> ResultCode = "zeMemGetIpcHandle",
        pub ipc_put: unsafe extern "C" fn(Handle, IpcMemHandle) -> ResultCode = "zeMemPutIpcHandle",
        pub ipc_open: unsafe extern "C" fn(Handle, Handle, IpcMemHandle, u32, *mut *mut c_void) -> ResultCode = "zeMemOpenIpcHandle",
        pub ipc_close: unsafe extern "C" fn(Handle, *const c_void) -> ResultCode = "zeMemCloseIpcHandle",
        pub make_resident: unsafe extern "C" fn(Handle, Handle, *mut c_void, usize) -> ResultCode = "zeContextMakeMemoryResident",
        pub evict: unsafe extern "C" fn(Handle, Handle, *mut c_void, usize) -> ResultCode = "zeContextEvictMemory",
        pub page_size: unsafe extern "C" fn(Ctx, Handle, usize, *mut usize) -> ResultCode = "zeVirtualMemQueryPageSize",
        pub copy: unsafe extern "C" fn(Handle, *mut c_void, *const c_void, usize, Handle, u32, WaitList) -> ResultCode = "zeCommandListAppendMemoryCopy",
        pub fill: unsafe extern "C" fn(Handle, *mut c_void, *const c_void, usize, usize, Handle, u32, WaitList) -> ResultCode = "zeCommandListAppendMemoryFill",
        pub module_create: unsafe extern "C" fn(Handle, Handle, *const ModuleDesc, *mut Handle, *mut Handle) -> ResultCode = "zeModuleCreate",
        pub module_destroy: Destroy = "zeModuleDestroy",
        pub log_string: unsafe extern "C" fn(Handle, *mut usize, *mut c_char) -> ResultCode = "zeModuleBuildLogGetString",
        pub log_destroy: Destroy = "zeModuleBuildLogDestroy",
        pub kernel_create: unsafe extern "C" fn(Handle, *const KernelDesc, *mut Handle) -> ResultCode = "zeKernelCreate",
        pub kernel_props: unsafe extern "C" fn(Handle, *mut KernelProps) -> ResultCode = "zeKernelGetProperties",
        pub indirect_access: unsafe extern "C" fn(Handle, u32) -> ResultCode = "zeKernelSetIndirectAccess",
        pub kernel_destroy: Destroy = "zeKernelDestroy",
        pub group_size: unsafe extern "C" fn(Handle, u32, u32, u32) -> ResultCode = "zeKernelSetGroupSize",
        pub argument: unsafe extern "C" fn(Handle, u32, usize, *const c_void) -> ResultCode = "zeKernelSetArgumentValue",
        pub launch: unsafe extern "C" fn(Handle, Handle, *const [u32; 3], Handle, u32, WaitList) -> ResultCode = "zeCommandListAppendLaunchKernel",
    }
}

pub(super) fn api() -> Result<&'static Api, Error> {
    static API: OnceLock<Result<Api, String>> = OnceLock::new();
    crate::dl::once(&API, || Api::open(&[]), |e| Error::Intel(e.into()))
}

pub(super) fn check(code: ResultCode, call: &str) -> Result<(), Error> {
    if code == 0 {
        return Ok(());
    }
    Err(Error::Intel(format!("{call} returned {code:#010x}")))
}

pub(super) fn enumerate<T: Default>(
    call: &str,
    query: impl Fn(*mut u32, *mut T) -> ResultCode,
) -> Result<Vec<T>, Error> {
    let mut count = 0;
    check(query(&mut count, null_mut()), call)?;
    if count == 0 {
        return Ok(Vec::new());
    }
    let mut items: Vec<_> = (0..count).map(|_| T::default()).collect();
    check(query(&mut count, items.as_mut_ptr()), call)?;
    items.truncate(count as usize);
    Ok(items)
}

pub(super) struct Owned {
    raw: Handle,
    destroy: Destroy,
}

impl Owned {
    pub fn new(raw: Handle, destroy: Destroy) -> Self {
        Self { raw, destroy }
    }

    pub fn create(
        name: &str,
        destroy: Destroy,
        call: impl FnOnce(*mut Handle) -> ResultCode,
    ) -> Result<Self, Error> {
        let mut handle = Handle::default();
        check(call(&mut handle), name)?;
        Ok(Self::new(handle, destroy))
    }

    pub fn raw(&self) -> Handle {
        self.raw
    }
}

impl Drop for Owned {
    fn drop(&mut self) {
        unsafe { (self.destroy)(self.raw) };
    }
}

#[cfg(target_os = "linux")]
mod ipc {
    use super::{Api, Handle, IpcMemHandle, Owned, check};
    use crate::Error;
    use crate::device::IpcHandle;
    use std::ffi::c_void;
    use std::mem::{size_of, zeroed};
    use std::ptr::null_mut;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::thread::{self, JoinHandle};

    const MAGIC: [u8; 4] = [b'T', b'Z', b'E', 1];
    static SEQ: AtomicU32 = AtomicU32::new(1);

    pub(in crate::intel) struct Export {
        pub ptr: u64,
        raw: IpcMemHandle,
        wake_wr: i32,
        thread: Option<JoinHandle<()>>,
        api: &'static Api,
        context: Arc<Owned>,
    }

    impl Drop for Export {
        fn drop(&mut self) {
            let byte = 1u8;
            unsafe {
                libc::write(self.wake_wr, (&byte as *const u8).cast(), 1);
                libc::close(self.wake_wr);
            }
            if let Some(handle) = self.thread.take() {
                let _ = handle.join();
            }
            unsafe { (self.api.ipc_put)(self.context.raw(), self.raw) };
        }
    }

    fn socket_addr(pid: u32, seq: u32) -> (libc::sockaddr_un, libc::socklen_t) {
        let name = format!("tessera-ze-{pid}-{seq}");
        let bytes = name.as_bytes();
        let mut addr: libc::sockaddr_un = unsafe { zeroed() };
        addr.sun_family = libc::AF_UNIX as libc::sa_family_t;
        addr.sun_path[0] = 0;
        for (dst, &src) in addr.sun_path[1..].iter_mut().zip(bytes) {
            *dst = src as libc::c_char;
        }
        let len = (std::mem::offset_of!(libc::sockaddr_un, sun_path) + 1 + bytes.len())
            as libc::socklen_t;
        (addr, len)
    }

    fn os_err(what: &str) -> Error {
        Error::Intel(format!("{what}: {}", std::io::Error::last_os_error()))
    }

    fn send_handle(conn: i32, raw: &[u8; 64], fd: i32) {
        let mut iov = libc::iovec {
            iov_base: raw.as_ptr() as *mut c_void,
            iov_len: raw.len(),
        };
        let mut cbuf = [0u8; 64];
        let mut msg: libc::msghdr = unsafe { zeroed() };
        msg.msg_iov = &mut iov;
        msg.msg_iovlen = 1;
        msg.msg_control = cbuf.as_mut_ptr().cast();
        msg.msg_controllen = unsafe { libc::CMSG_SPACE(size_of::<i32>() as u32) as usize };
        unsafe {
            let cmsg = libc::CMSG_FIRSTHDR(&msg);
            (*cmsg).cmsg_level = libc::SOL_SOCKET;
            (*cmsg).cmsg_type = libc::SCM_RIGHTS;
            (*cmsg).cmsg_len = libc::CMSG_LEN(size_of::<i32>() as u32) as usize;
            std::ptr::copy_nonoverlapping(
                fd.to_ne_bytes().as_ptr(),
                libc::CMSG_DATA(cmsg),
                size_of::<i32>(),
            );
            libc::sendmsg(conn, &msg, libc::MSG_NOSIGNAL);
        }
    }

    fn serve(listen_fd: i32, wake_rd: i32, raw: [u8; 64], fd: i32) {
        let mut fds = [
            libc::pollfd {
                fd: listen_fd,
                events: libc::POLLIN,
                revents: 0,
            },
            libc::pollfd {
                fd: wake_rd,
                events: libc::POLLIN,
                revents: 0,
            },
        ];
        loop {
            let rc = unsafe { libc::poll(fds.as_mut_ptr(), 2, -1) };
            if rc < 0 {
                if std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                break;
            }
            if fds[1].revents != 0 {
                break;
            }
            if fds[0].revents & libc::POLLIN != 0 {
                let conn =
                    unsafe { libc::accept4(listen_fd, null_mut(), null_mut(), libc::SOCK_CLOEXEC) };
                if conn >= 0 {
                    // Allow IPC only from peers of this user.
                    let mut cred: libc::ucred = unsafe { zeroed() };
                    let mut cred_len = size_of::<libc::ucred>() as libc::socklen_t;
                    let authenticated = unsafe {
                        libc::getsockopt(
                            conn,
                            libc::SOL_SOCKET,
                            libc::SO_PEERCRED,
                            (&mut cred as *mut libc::ucred).cast(),
                            &mut cred_len,
                        ) == 0
                            && cred_len as usize == size_of::<libc::ucred>()
                            && cred.uid == libc::geteuid()
                    };
                    if authenticated {
                        send_handle(conn, &raw, fd);
                    }
                    unsafe { libc::close(conn) };
                }
            }
        }
        unsafe {
            libc::close(listen_fd);
            libc::close(wake_rd);
        }
    }

    pub(in crate::intel) fn export(
        api: &'static Api,
        context: &Arc<Owned>,
        ptr: u64,
    ) -> Result<(IpcHandle, Export), Error> {
        let mut raw = IpcMemHandle::default();
        check(
            unsafe { (api.ipc_get)(context.raw(), ptr as *const c_void, &mut raw) },
            "zeMemGetIpcHandle",
        )?;
        let fd = i32::from_ne_bytes(raw.0[0..4].try_into().expect("4 bytes"));
        let pid = std::process::id();
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let listen_fd =
            unsafe { libc::socket(libc::AF_UNIX, libc::SOCK_STREAM | libc::SOCK_CLOEXEC, 0) };
        if listen_fd < 0 {
            unsafe { (api.ipc_put)(context.raw(), raw) };
            return Err(os_err("socket"));
        }
        let (addr, len) = socket_addr(pid, seq);
        let bound = unsafe {
            libc::bind(listen_fd, (&addr as *const libc::sockaddr_un).cast(), len) == 0
                && libc::listen(listen_fd, 16) == 0
        };
        if !bound {
            let err = os_err("bind/listen");
            unsafe {
                libc::close(listen_fd);
                (api.ipc_put)(context.raw(), raw);
            }
            return Err(err);
        }
        let mut pipes = [-1i32; 2];
        if unsafe { libc::pipe2(pipes.as_mut_ptr(), libc::O_CLOEXEC) } != 0 {
            let err = os_err("pipe2");
            unsafe {
                libc::close(listen_fd);
                (api.ipc_put)(context.raw(), raw);
            }
            return Err(err);
        }
        let raw_copy = raw.0;
        let wake_rd = pipes[0];
        let wake_wr = pipes[1];
        let thread = thread::spawn(move || serve(listen_fd, wake_rd, raw_copy, fd));
        let mut out = [0u8; 64];
        out[0..4].copy_from_slice(&MAGIC);
        out[4..8].copy_from_slice(&pid.to_le_bytes());
        out[8..12].copy_from_slice(&seq.to_le_bytes());
        Ok((
            IpcHandle(out),
            Export {
                ptr,
                raw,
                wake_wr,
                thread: Some(thread),
                api,
                context: context.clone(),
            },
        ))
    }

    pub(in crate::intel) fn open(
        api: &Api,
        context: Handle,
        device: Handle,
        handle: IpcHandle,
    ) -> Result<u64, Error> {
        if handle.0[0..4] != MAGIC {
            return Err(Error::Intel("invalid Intel IPC handle".into()));
        }
        let pid = u32::from_le_bytes(handle.0[4..8].try_into().expect("4 bytes"));
        let seq = u32::from_le_bytes(handle.0[8..12].try_into().expect("4 bytes"));
        let sock =
            unsafe { libc::socket(libc::AF_UNIX, libc::SOCK_STREAM | libc::SOCK_CLOEXEC, 0) };
        if sock < 0 {
            return Err(os_err("socket"));
        }
        let (addr, len) = socket_addr(pid, seq);
        if unsafe { libc::connect(sock, (&addr as *const libc::sockaddr_un).cast(), len) } != 0 {
            let err = os_err("connect");
            unsafe { libc::close(sock) };
            return Err(err);
        }
        let mut raw = [0u8; 64];
        let mut iov = libc::iovec {
            iov_base: raw.as_mut_ptr().cast(),
            iov_len: raw.len(),
        };
        let mut cbuf = [0u8; 64];
        let mut msg: libc::msghdr = unsafe { zeroed() };
        msg.msg_iov = &mut iov;
        msg.msg_iovlen = 1;
        msg.msg_control = cbuf.as_mut_ptr().cast();
        msg.msg_controllen = cbuf.len();
        let got = unsafe { libc::recvmsg(sock, &mut msg, libc::MSG_CMSG_CLOEXEC) };
        unsafe { libc::close(sock) };
        if got != 64 {
            return Err(Error::Intel(format!("short IPC recvmsg: {got}")));
        }
        let pfd = unsafe {
            let cmsg = libc::CMSG_FIRSTHDR(&msg);
            if cmsg.is_null()
                || (*cmsg).cmsg_level != libc::SOL_SOCKET
                || (*cmsg).cmsg_type != libc::SCM_RIGHTS
            {
                return Err(Error::Intel("IPC handle lacked DMA-BUF fd".into()));
            }
            let mut fd = -1i32;
            std::ptr::copy_nonoverlapping(
                libc::CMSG_DATA(cmsg),
                (&mut fd as *mut i32).cast(),
                size_of::<i32>(),
            );
            fd
        };
        raw[0..4].copy_from_slice(&pfd.to_ne_bytes());
        let mut ptr = null_mut();
        let opened = check(
            unsafe { (api.ipc_open)(context, device, IpcMemHandle(raw), 0, &mut ptr) },
            "zeMemOpenIpcHandle",
        );
        unsafe { libc::close(pfd) };
        opened?;
        Ok(ptr as u64)
    }
}

#[cfg(target_os = "linux")]
pub(super) use ipc::{Export, export as ipc_export, open as ipc_open};

#[cfg(not(target_os = "linux"))]
pub(super) struct Export {
    pub ptr: u64,
}

#[cfg(not(target_os = "linux"))]
pub(super) fn ipc_export(
    _api: &'static Api,
    _context: &std::sync::Arc<Owned>,
    _ptr: u64,
) -> Result<(crate::device::IpcHandle, Export), Error> {
    Err(Error::Intel("Intel IPC requires Linux".into()))
}

#[cfg(not(target_os = "linux"))]
pub(super) fn ipc_open(
    _api: &Api,
    _context: Handle,
    _device: Handle,
    _handle: crate::device::IpcHandle,
) -> Result<u64, Error> {
    Err(Error::Intel("Intel IPC requires Linux".into()))
}
