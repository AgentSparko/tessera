//! Batched Linux `io_uring` reader for host PLE spans.

use std::fs::File;
use std::io;

/// One positional read span into a disjoint destination slice.
#[derive(Clone, Copy)]
pub struct SpanIo {
    pub file: *const File,
    pub direct: Option<*const File>,
    pub at: u64,
    pub bytes: usize,
    pub dst: *mut u8,
}

// SAFETY: Shared across workers while buffers stay disjoint.
unsafe impl Send for SpanIo {}
// SAFETY: Each span writes a disjoint slice of its buffer.
unsafe impl Sync for SpanIo {}

/// Reads spans via thread-local `io_uring`, or returns `Ok(false)`.
#[cfg(all(
    target_os = "linux",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
pub(crate) fn try_read_batch(spans: &[SpanIo]) -> io::Result<bool> {
    linux::try_read_batch(spans)
}

/// Stub on platforms without Linux `io_uring`.
#[cfg(not(all(
    target_os = "linux",
    any(target_arch = "aarch64", target_arch = "x86_64")
)))]
pub(crate) fn try_read_batch(_spans: &[SpanIo]) -> io::Result<bool> {
    Ok(false)
}

#[cfg(all(
    target_os = "linux",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod linux {
    use super::SpanIo;
    use crate::file_at::{FileExt, read_direct_at};
    use std::cell::RefCell;
    use std::ffi::{c_int, c_long, c_uint, c_void};
    use std::io;
    use std::os::fd::AsRawFd;
    use std::ptr;
    use std::sync::atomic::{AtomicU32, Ordering};

    const SYS_IO_URING_SETUP: c_long = 425;
    const SYS_IO_URING_ENTER: c_long = 426;
    const IORING_OFF_SQ_RING: i64 = 0;
    const IORING_OFF_CQ_RING: i64 = 0x8000_0000;
    const IORING_OFF_SQES: i64 = 0x1000_0000;
    const IORING_ENTER_GETEVENTS: c_uint = 1;
    const IORING_FEAT_SINGLE_MMAP: u32 = 1;
    const IORING_OP_READ: u8 = 22;
    const PROT_RW: c_int = 3;
    const MAP_SHARED: c_int = 1;
    const EINTR: i32 = 4;
    const EAGAIN: i32 = 11;
    const RING_DEPTH: u32 = 256;
    const PAR_MIN_SPANS: usize = 2048;
    const MAX_WORKERS: usize = 8;
    const DIRECT_ALIGN: usize = 4096;
    const MAX_RING_SPAN: usize = 1 << 20;

    unsafe extern "C" {
        fn syscall(num: c_long, ...) -> c_long;
        fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            off: i64,
        ) -> *mut c_void;
        fn munmap(addr: *mut c_void, len: usize) -> c_int;
        fn close(fd: c_int) -> c_int;
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Sqe {
        opcode: u8,
        flags: u8,
        ioprio: u16,
        fd: i32,
        off: u64,
        addr: u64,
        len: u32,
        rw_flags: u32,
        user_data: u64,
        buf_index: u16,
        personality: u16,
        splice_fd_in: i32,
        pad: [u64; 2],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Cqe {
        user_data: u64,
        res: i32,
        flags: u32,
    }

    #[derive(Clone, Copy)]
    struct Plan {
        slab_off: usize,
        lead: usize,
        need: usize,
        direct: bool,
        in_ring: bool,
    }

    struct Slab {
        ptr: *mut u8,
        cap: usize,
    }

    impl Slab {
        fn new() -> Self {
            Self {
                ptr: ptr::null_mut(),
                cap: 0,
            }
        }

        fn ensure(&mut self, len: usize) -> *mut u8 {
            if len > self.cap {
                self.free();
                let cap = len.next_multiple_of(DIRECT_ALIGN).max(DIRECT_ALIGN * 16);
                let lay = std::alloc::Layout::from_size_align(cap, DIRECT_ALIGN).expect("layout");
                // SAFETY: `cap` is non-zero and 4096-aligned.
                let p = unsafe { std::alloc::alloc(lay) };
                assert!(!p.is_null(), "uring slab alloc failed");
                (self.ptr, self.cap) = (p, cap);
            }
            self.ptr
        }

        fn free(&mut self) {
            if !self.ptr.is_null() {
                let lay =
                    std::alloc::Layout::from_size_align(self.cap, DIRECT_ALIGN).expect("layout");
                // SAFETY: Matches `alloc` layout.
                unsafe { std::alloc::dealloc(self.ptr, lay) };
                (self.ptr, self.cap) = (ptr::null_mut(), 0);
            }
        }
    }

    impl Drop for Slab {
        fn drop(&mut self) {
            self.free();
        }
    }

    struct DirectRing {
        fd: c_int,
        sq_ptr: *mut u8,
        sq_len: usize,
        cq_ptr: *mut u8,
        cq_len: usize,
        sqes_ptr: *mut Sqe,
        sqes_len: usize,
        single_mmap: bool,
        sq_entries: usize,
        sq_head_off: usize,
        sq_tail_off: usize,
        sq_mask: u32,
        sq_array_off: usize,
        cq_head_off: usize,
        cq_tail_off: usize,
        cq_mask: u32,
        cq_cqes_off: usize,
        sq_head_seen: u32,
        sq_tail: u32,
        pending: u32,
        accepted: u32,
        slab: Slab,
        plans: Vec<Plan>,
        results: Vec<i32>,
    }

    struct DrainGuard<'a>(&'a mut DirectRing);

    impl Drop for DrainGuard<'_> {
        fn drop(&mut self) {
            if self.0.pending > 0 {
                self.0.discard_pending();
            }
            if self.0.accepted > 0 {
                self.0.drain_accepted();
            }
        }
    }

    impl DirectRing {
        fn map_fd(fd: c_int, len: usize, off: i64) -> Option<*mut u8> {
            // SAFETY: Valid `io_uring` fd and kernel-specified ring offset.
            let p = unsafe { mmap(ptr::null_mut(), len, PROT_RW, MAP_SHARED, fd, off) };
            (p as usize != usize::MAX).then_some(p.cast::<u8>())
        }

        fn try_new() -> Option<Self> {
            let mut params = [0u32; 30];
            // SAFETY: `params` matches Linux 120-byte `io_uring_params`.
            let fd = unsafe {
                syscall(
                    SYS_IO_URING_SETUP,
                    RING_DEPTH as c_uint,
                    params.as_mut_ptr(),
                )
            };
            if fd < 0 {
                return None;
            }
            let fd = fd as c_int;
            let sq_entries = params[0] as usize;
            let cq_entries = params[1] as usize;
            if !sq_entries.is_power_of_two() || !cq_entries.is_power_of_two() {
                // SAFETY: Closing freshly created descriptor on invalid ring.
                unsafe { close(fd) };
                return None;
            }
            let single = (params[5] & IORING_FEAT_SINGLE_MMAP) != 0;
            let (sq_head_off, sq_tail_off, sq_mask_off, sq_array_off) = (
                params[10] as usize,
                params[11] as usize,
                params[12] as usize,
                params[16] as usize,
            );
            let (cq_head_off, cq_tail_off, cq_mask_off, cq_cqes_off) = (
                params[20] as usize,
                params[21] as usize,
                params[22] as usize,
                params[25] as usize,
            );
            let sq_sz = sq_array_off + sq_entries * 4;
            let cq_sz = cq_cqes_off + cq_entries * std::mem::size_of::<Cqe>();
            let sq_len = if single { sq_sz.max(cq_sz) } else { sq_sz };
            let sqes_len = sq_entries * std::mem::size_of::<Sqe>();
            let Some(sq_ptr) = Self::map_fd(fd, sq_len, IORING_OFF_SQ_RING) else {
                // SAFETY: Closing freshly created descriptor on error.
                unsafe { close(fd) };
                return None;
            };
            let cq_ptr = if single {
                sq_ptr
            } else if let Some(p) = Self::map_fd(fd, cq_sz, IORING_OFF_CQ_RING) {
                p
            } else {
                // SAFETY: Cleaning up on mmap error.
                unsafe {
                    munmap(sq_ptr.cast(), sq_len);
                    close(fd);
                }
                return None;
            };
            let Some(sqes_u8) = Self::map_fd(fd, sqes_len, IORING_OFF_SQES) else {
                // SAFETY: Cleaning up on mmap error.
                unsafe {
                    if !single {
                        munmap(cq_ptr.cast(), cq_sz);
                    }
                    munmap(sq_ptr.cast(), sq_len);
                    close(fd);
                }
                return None;
            };
            // SAFETY: Mask offsets come from the kernel setup parameters.
            let (sq_mask, cq_mask) = unsafe {
                (
                    *sq_ptr.add(sq_mask_off).cast::<u32>(),
                    *cq_ptr.add(cq_mask_off).cast::<u32>(),
                )
            };
            Some(Self {
                fd,
                sq_ptr,
                sq_len,
                cq_ptr,
                cq_len: cq_sz,
                sqes_ptr: sqes_u8.cast::<Sqe>(),
                sqes_len,
                single_mmap: single,
                sq_entries,
                sq_head_off,
                sq_tail_off,
                sq_mask,
                sq_array_off,
                cq_head_off,
                cq_tail_off,
                cq_mask,
                cq_cqes_off,
                sq_head_seen: 0,
                sq_tail: 0,
                pending: 0,
                accepted: 0,
                slab: Slab::new(),
                plans: Vec::with_capacity(RING_DEPTH as usize),
                results: Vec::with_capacity(RING_DEPTH as usize),
            })
        }

        fn sq_head(&self) -> u32 {
            // SAFETY: Mapped SQ head stays live while `self` exists.
            unsafe {
                (*self.sq_ptr.add(self.sq_head_off).cast::<AtomicU32>()).load(Ordering::Acquire)
            }
        }

        fn set_sq_tail(&self, tail: u32) {
            // SAFETY: Mapped SQ tail stays live while `self` exists.
            unsafe {
                (*self.sq_ptr.add(self.sq_tail_off).cast::<AtomicU32>())
                    .store(tail, Ordering::Release);
            }
        }

        fn enter(&self, to_submit: u32, min_complete: u32) -> io::Result<u32> {
            let flags = if min_complete > 0 {
                IORING_ENTER_GETEVENTS
            } else {
                0
            };
            // SAFETY: Valid `io_uring` fd and null sigmask pointer.
            let ret = unsafe {
                syscall(
                    SYS_IO_URING_ENTER,
                    self.fd as c_uint,
                    to_submit as c_uint,
                    min_complete as c_uint,
                    flags as c_uint,
                    ptr::null::<c_void>(),
                    0usize,
                )
            };
            if ret < 0 {
                Err(io::Error::last_os_error())
            } else {
                Ok(ret as u32)
            }
        }

        fn sync_ring(&mut self, reap: Option<bool>) -> (u32, u32) {
            let head = self.sq_head();
            let consumed = head.wrapping_sub(self.sq_head_seen);
            self.sq_head_seen = head;
            self.accepted += consumed;
            self.pending = self.pending.saturating_sub(consumed);
            (consumed, reap.map_or(0, |record| self.reap_cqes(record)))
        }

        fn reap_cqes(&mut self, record: bool) -> u32 {
            // SAFETY: CQ ring pointers stay valid while `self` exists.
            let (cq_head, cq_tail, cqes) = unsafe {
                (
                    &*self.cq_ptr.add(self.cq_head_off).cast::<AtomicU32>(),
                    &*self.cq_ptr.add(self.cq_tail_off).cast::<AtomicU32>(),
                    self.cq_ptr.add(self.cq_cqes_off).cast::<Cqe>(),
                )
            };
            let mut head = cq_head.load(Ordering::Relaxed);
            let ct = cq_tail.load(Ordering::Acquire);
            let mut reaped = 0u32;
            while head != ct {
                let ci = (head & self.cq_mask) as usize;
                // SAFETY: `ci` is masked within `cq_entries`.
                let cqe = unsafe { *cqes.add(ci) };
                if record {
                    let idx = cqe.user_data as usize;
                    if idx < self.results.len() {
                        self.results[idx] = cqe.res;
                    }
                }
                head = head.wrapping_add(1);
                self.accepted = self.accepted.saturating_sub(1);
                reaped += 1;
            }
            if reaped > 0 {
                cq_head.store(head, Ordering::Release);
            }
            reaped
        }

        fn discard_pending(&mut self) {
            let _ = self.sync_ring(None);
            self.sq_tail = self.sq_head_seen;
            self.set_sq_tail(self.sq_head_seen);
            self.pending = 0;
        }

        fn drain_accepted(&mut self) {
            while self.accepted > 0 {
                self.reap_cqes(false);
                if self.accepted == 0 {
                    break;
                }
                if let Err(e) = self.enter(0, self.accepted)
                    && e.raw_os_error() != Some(EINTR)
                {
                    std::thread::yield_now();
                }
            }
        }

        fn read_chunk(&mut self, chunk: &[SpanIo]) -> io::Result<()> {
            self.plans.clear();
            self.results.clear();
            self.results.resize(chunk.len(), -1);
            let mut total_slab = 0usize;
            let mut queued = 0usize;
            let align = DIRECT_ALIGN as u64;
            for s in chunk {
                if s.bytes == 0 || s.bytes > MAX_RING_SPAN {
                    self.plans.push(Plan {
                        slab_off: 0,
                        lead: 0,
                        need: s.bytes,
                        direct: s.direct.is_some(),
                        in_ring: false,
                    });
                    continue;
                }
                if s.direct.is_some() {
                    let base = s.at & !(align - 1);
                    let lead = (s.at - base) as usize;
                    let need = lead + s.bytes;
                    let alen = need.next_multiple_of(DIRECT_ALIGN);
                    self.plans.push(Plan {
                        slab_off: total_slab,
                        lead,
                        need,
                        direct: true,
                        in_ring: true,
                    });
                    total_slab += alen;
                } else {
                    self.plans.push(Plan {
                        slab_off: 0,
                        lead: 0,
                        need: s.bytes,
                        direct: false,
                        in_ring: true,
                    });
                }
                queued += 1;
            }
            let slab_ptr = if total_slab > 0 {
                self.slab.ensure(total_slab)
            } else {
                ptr::null_mut()
            };
            if queued > 0 {
                let g = DrainGuard(self);
                g.0.sq_head_seen = g.0.sq_head();
                let mut tail = g.0.sq_head_seen;
                // SAFETY: Mapped SQ array stays live while `self` exists.
                let sq_arr = unsafe { g.0.sq_ptr.add(g.0.sq_array_off).cast::<u32>() };
                let (sq_mask, sqes_ptr) = (g.0.sq_mask, g.0.sqes_ptr);
                for (i, (s, pl)) in chunk.iter().zip(&g.0.plans).enumerate() {
                    if !pl.in_ring {
                        continue;
                    }
                    let idx = tail & sq_mask;
                    let (fd, off, addr, len) = if let Some(df) = s.direct {
                        let base = s.at & !(align - 1);
                        let alen = pl.need.next_multiple_of(DIRECT_ALIGN);
                        // SAFETY: Direct file handle and slab slice are valid.
                        unsafe {
                            (
                                (*df).as_raw_fd(),
                                base,
                                slab_ptr.add(pl.slab_off) as u64,
                                alen as u32,
                            )
                        }
                    } else {
                        // SAFETY: Buffered file handle and destination slice are valid.
                        unsafe { ((*s.file).as_raw_fd(), s.at, s.dst as u64, s.bytes as u32) }
                    };
                    let sqe = Sqe {
                        opcode: IORING_OP_READ,
                        flags: 0,
                        ioprio: 0,
                        fd,
                        off,
                        addr,
                        len,
                        rw_flags: 0,
                        user_data: i as u64,
                        buf_index: 0,
                        personality: 0,
                        splice_fd_in: 0,
                        pad: [0, 0],
                    };
                    // SAFETY: `idx` is masked to `0..sq_entries`.
                    unsafe {
                        *sqes_ptr.add(idx as usize) = sqe;
                        *sq_arr.add(idx as usize) = idx;
                    }
                    tail = tail.wrapping_add(1);
                }
                g.0.sq_tail = tail;
                g.0.pending = queued as u32;
                let mut eagain_spins = 0u32;
                let mut first_err: Option<io::Error> = None;
                while g.0.pending > 0 || g.0.accepted > 0 {
                    if let Some(err) = first_err {
                        g.0.discard_pending();
                        g.0.drain_accepted();
                        return Err(err);
                    }
                    let to_sub = g.0.pending;
                    if to_sub > 0 {
                        g.0.set_sq_tail(g.0.sq_tail);
                    }
                    let need_c = g.0.pending + g.0.accepted;
                    let res = g.0.enter(to_sub, need_c);
                    let (consumed, reaped) = g.0.sync_ring(Some(true));
                    match res {
                        Ok(submitted) => {
                            eagain_spins = 0;
                            if consumed == 0
                                && submitted == 0
                                && reaped == 0
                                && g.0.pending > 0
                                && g.0.accepted == 0
                            {
                                first_err = Some(io::Error::other("io_uring stalled"));
                            }
                        }
                        Err(e) if e.raw_os_error() == Some(EINTR) => {}
                        Err(e) if e.raw_os_error() == Some(EAGAIN) => {
                            if g.0.accepted > 0 {
                                eagain_spins = 0;
                                if reaped == 0 {
                                    let _ = g.0.enter(0, 1);
                                    let _ = g.0.reap_cqes(true);
                                }
                            } else if consumed > 0 || reaped > 0 {
                                eagain_spins = 0;
                            } else if eagain_spins < 64 {
                                eagain_spins += 1;
                                std::thread::yield_now();
                            } else {
                                first_err = Some(e);
                            }
                        }
                        Err(e) => first_err = Some(e),
                    }
                }
                if let Some(err) = first_err {
                    return Err(err);
                }
            }
            for (i, (s, pl)) in chunk.iter().zip(&self.plans).enumerate() {
                if s.bytes == 0 {
                    continue;
                }
                // SAFETY: Caller keeps destination slices valid and disjoint.
                let dst = unsafe { std::slice::from_raw_parts_mut(s.dst, s.bytes) };
                if pl.in_ring && self.results[i] >= pl.need as i32 {
                    if pl.direct {
                        // SAFETY: Slab holds at least `slab_off + lead + bytes`.
                        let src = unsafe {
                            std::slice::from_raw_parts(slab_ptr.add(pl.slab_off + pl.lead), s.bytes)
                        };
                        dst.copy_from_slice(src);
                    }
                    continue;
                }
                read_span_fallback(s)?;
            }
            Ok(())
        }

        fn read_all(&mut self, spans: &[SpanIo]) -> io::Result<()> {
            let step = self.sq_entries.min(RING_DEPTH as usize).max(1);
            for chunk in spans.chunks(step) {
                self.read_chunk(chunk)?;
            }
            Ok(())
        }
    }

    impl Drop for DirectRing {
        fn drop(&mut self) {
            // SAFETY: Matches the mmap regions and fd created in `try_new`.
            unsafe {
                munmap(self.sqes_ptr.cast(), self.sqes_len);
                if !self.single_mmap {
                    munmap(self.cq_ptr.cast(), self.cq_len);
                }
                munmap(self.sq_ptr.cast(), self.sq_len);
                close(self.fd);
            }
        }
    }

    thread_local! {
        static RING: RefCell<Option<Option<DirectRing>>> = const { RefCell::new(None) };
    }

    fn read_span_fallback(s: &SpanIo) -> io::Result<()> {
        if s.bytes == 0 {
            return Ok(());
        }
        // SAFETY: Caller keeps files alive and destination slices disjoint.
        let dst = unsafe { std::slice::from_raw_parts_mut(s.dst, s.bytes) };
        if let Some(df) = s.direct {
            // SAFETY: Direct file handle outlives batch read.
            read_direct_at(unsafe { &*df }, s.at, dst)
        } else {
            // SAFETY: Buffered file handle outlives batch read.
            unsafe { &*s.file }.read_exact_at(dst, s.at)
        }
    }

    pub(super) fn try_read_batch(spans: &[SpanIo]) -> io::Result<bool> {
        let workers = if spans.len() >= PAR_MIN_SPANS {
            std::thread::available_parallelism()
                .map_or(1, usize::from)
                .min(MAX_WORKERS)
                .min(spans.len() / 512)
                .max(1)
        } else {
            1
        };
        RING.with(|cell| {
            let mut slot = cell.borrow_mut();
            let Some(ring) = slot.get_or_insert_with(DirectRing::try_new).as_mut() else {
                return Ok(false);
            };
            if workers <= 1 {
                ring.read_all(spans)?;
                return Ok(true);
            }
            let mut chunks = spans.chunks(spans.len().div_ceil(workers));
            let first = chunks.next().unwrap_or(&[]);
            let mut first_err: Option<io::Error> = None;
            std::thread::scope(|scope| {
                let handles: Vec<_> = chunks
                    .map(|part| {
                        scope.spawn(move || match DirectRing::try_new() {
                            Some(mut r) => r.read_all(part),
                            None => part.iter().try_for_each(read_span_fallback),
                        })
                    })
                    .collect();
                if let Err(e) = ring.read_all(first) {
                    first_err = Some(e);
                }
                for h in handles {
                    match h.join() {
                        Ok(Ok(())) => {}
                        Ok(Err(e)) => {
                            first_err.get_or_insert(e);
                        }
                        Err(_) => {
                            first_err
                                .get_or_insert_with(|| io::Error::other("uring worker panicked"));
                        }
                    }
                }
            });
            match first_err {
                Some(e) => Err(e),
                None => Ok(true),
            }
        })
    }
}
