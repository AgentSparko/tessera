//! Batched Linux `io_uring` positional reader with cross-platform fallback.

use std::fs::File;

/// One positional read into a caller-owned buffer.
#[derive(Clone, Copy)]
pub struct ReadSpan {
    pub file: *const File,
    pub at: u64,
    pub bytes: usize,
    pub dst: *mut u8,
}

// SAFETY: Caller guarantees file lifetimes and disjoint buffers.
unsafe impl Send for ReadSpan {}
// SAFETY: Caller guarantees file lifetimes and disjoint buffers.
unsafe impl Sync for ReadSpan {}

/// Lazy per-owner `io_uring` reader slot caching probe failure.
pub struct BatchSlot(SlotState);

enum SlotState {
    Uninit,
    Ready(Box<BatchReader>),
    Unavailable,
}

impl Default for BatchSlot {
    fn default() -> Self {
        Self::new()
    }
}

impl BatchSlot {
    /// Creates an uninitialized reader slot.
    pub fn new() -> Self {
        Self(SlotState::Uninit)
    }

    /// Creates a disabled slot that forces fallback I/O.
    pub fn unavailable() -> Self {
        Self(SlotState::Unavailable)
    }

    /// Lazily initializes and returns the active reader.
    pub fn get_mut(&mut self) -> Option<&mut BatchReader> {
        if matches!(self.0, SlotState::Uninit) {
            self.0 = match BatchReader::open() {
                Some(ring) => SlotState::Ready(Box::new(ring)),
                None => SlotState::Unavailable,
            };
        }
        match &mut self.0 {
            SlotState::Ready(ring) => Some(ring),
            SlotState::Uninit | SlotState::Unavailable => None,
        }
    }
}

#[cfg(not(all(
    target_os = "linux",
    target_pointer_width = "64",
    any(target_arch = "x86_64", target_arch = "aarch64")
)))]
mod imp {
    use super::ReadSpan;
    use std::io;

    /// Stub batched reader on platforms without Linux `io_uring`.
    pub struct BatchReader;

    impl BatchReader {
        /// Always unavailable on non-Linux platforms.
        pub fn open() -> Option<Self> {
            None
        }

        /// # Safety
        /// Keep files and disjoint buffers live until return.
        pub unsafe fn read_spans(&mut self, _spans: &[ReadSpan]) -> io::Result<()> {
            Err(io::Error::from(io::ErrorKind::Unsupported))
        }
    }
}

#[cfg(all(
    target_os = "linux",
    target_pointer_width = "64",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub(crate) mod raw {
    use std::ffi::{c_int, c_long, c_uint, c_void};
    use std::io;
    use std::sync::atomic::{AtomicU32, Ordering};

    const SYS_IO_URING_SETUP: c_long = 425;
    const SYS_IO_URING_ENTER: c_long = 426;
    const SYS_IO_URING_REGISTER: c_long = 427;

    const IORING_OP_READ: u8 = 22;
    const IORING_ENTER_GETEVENTS: u32 = 1;
    const IORING_FEAT_SINGLE_MMAP: u32 = 1;
    const IORING_SETUP_COOP_TASKRUN: u32 = 1 << 8;
    const IORING_SETUP_SINGLE_ISSUER: u32 = 1 << 12;
    const IORING_SETUP_DEFER_TASKRUN: u32 = 1 << 13;
    const IORING_REGISTER_PROBE: u32 = 8;
    const IO_URING_OP_SUPPORTED: u16 = 1;

    const IORING_OFF_SQ_RING: i64 = 0;
    const IORING_OFF_CQ_RING: i64 = 0x0800_0000;
    const IORING_OFF_SQES: i64 = 0x1000_0000;

    const PROT_RW: c_int = 3;
    const MAP_SHARED: c_int = 1;
    pub(crate) const EINTR: i32 = 4;
    pub(crate) const EAGAIN: i32 = 11;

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
    #[derive(Default)]
    struct SqOff {
        head: u32,
        tail: u32,
        ring_mask: u32,
        ring_entries: u32,
        flags: u32,
        dropped: u32,
        array: u32,
        resv1: u32,
        user_addr: u64,
    }

    #[repr(C)]
    #[derive(Default)]
    struct CqOff {
        head: u32,
        tail: u32,
        ring_mask: u32,
        ring_entries: u32,
        overflow: u32,
        cqes: u32,
        flags: u32,
        resv1: u32,
        user_addr: u64,
    }

    #[repr(C)]
    #[derive(Default)]
    struct Params {
        sq_entries: u32,
        cq_entries: u32,
        flags: u32,
        sq_thread_cpu: u32,
        sq_thread_idle: u32,
        features: u32,
        wq_fd: u32,
        resv: [u32; 3],
        sq_off: SqOff,
        cq_off: CqOff,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct Sqe {
        opcode: u8,
        flags: u8,
        ioprio: u16,
        fd: i32,
        off: u64,
        addr: u64,
        len: u32,
        rw_flags: i32,
        user_data: u64,
        pad: [u64; 3],
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub(crate) struct Cqe {
        pub(crate) user_data: u64,
        pub(crate) res: i32,
        pub(crate) flags: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct ProbeOp {
        op: u8,
        resv: u8,
        flags: u16,
        resv2: u32,
    }

    #[repr(C)]
    struct Probe {
        last_op: u8,
        ops_len: u8,
        resv: u16,
        resv2: [u32; 3],
        ops: [ProbeOp; 32],
    }

    const _: () = assert!(
        size_of::<Sqe>() == 64
            && size_of::<Cqe>() == 16
            && size_of::<Params>() == 120
            && size_of::<Probe>() == 16 + 32 * 8
    );

    struct RingFd(c_int);

    impl Drop for RingFd {
        fn drop(&mut self) {
            // SAFETY: `self.0` is a valid owned ring descriptor.
            unsafe {
                close(self.0);
            }
        }
    }

    struct Mapping {
        ptr: *mut u8,
        len: usize,
    }

    impl Mapping {
        fn map(fd: c_int, len: usize, off: i64) -> Option<Self> {
            // SAFETY: Kernel `io_uring` fd supports ring mmaps at magic offsets.
            let p = unsafe { mmap(std::ptr::null_mut(), len, PROT_RW, MAP_SHARED, fd, off) };
            if p as isize == -1 {
                return None;
            }
            Some(Self {
                ptr: p.cast::<u8>(),
                len,
            })
        }
    }

    impl Drop for Mapping {
        fn drop(&mut self) {
            if self.len > 0 {
                // SAFETY: `ptr` and `len` came from a successful `mmap`.
                unsafe {
                    munmap(self.ptr.cast::<c_void>(), self.len);
                }
            }
        }
    }

    fn probe_read(fd: c_int) -> bool {
        let mut probe = Probe {
            last_op: 0,
            ops_len: 0,
            resv: 0,
            resv2: [0; 3],
            ops: [ProbeOp::default(); 32],
        };
        // SAFETY: `probe` holds 32 `ProbeOp` slots for kernel fill.
        let r = unsafe {
            syscall(
                SYS_IO_URING_REGISTER,
                fd as c_uint,
                IORING_REGISTER_PROBE as c_uint,
                (&raw mut probe).cast::<c_void>(),
                32 as c_uint,
            )
        };
        r == 0
            && usize::from(probe.ops_len) > usize::from(IORING_OP_READ)
            && (probe.ops[usize::from(IORING_OP_READ)].flags & IO_URING_OP_SUPPORTED) != 0
    }

    /// Low-level Linux `io_uring` ring handle shared across readers.
    pub(crate) struct RawRing {
        fd: RingFd,
        _sq_map: Mapping,
        _cq_map: Option<Mapping>,
        _sqes_map: Mapping,
        sq_head_ptr: *const AtomicU32,
        sq_tail_ptr: *const AtomicU32,
        sq_array: *mut u32,
        sqes: *mut Sqe,
        sq_mask: u32,
        sq_entries: u32,
        cq_head_ptr: *const AtomicU32,
        cq_tail_ptr: *const AtomicU32,
        cqes: *const Cqe,
        cq_mask: u32,
        cq_entries: u32,
        sq_head_seen: u32,
        sq_tail: u32,
        cq_head: u32,
        pending: u32,
        accepted: u32,
    }

    // SAFETY: Ring with `flags = 0` moves safely across threads.
    unsafe impl Send for RawRing {}

    /// Guard that discards pending SQEs and drains accepted CQEs.
    pub(crate) struct RawDrainGuard<'a>(pub(crate) &'a mut RawRing);

    impl Drop for RawDrainGuard<'_> {
        fn drop(&mut self) {
            if self.0.pending > 0 {
                self.0.discard_pending(|_| {});
            }
            if self.0.accepted > 0 {
                self.0.drain_accepted(|_| true);
            }
        }
    }

    impl RawRing {
        pub(crate) fn open(entries: u32, check_probe: bool) -> Option<Self> {
            Self::open_with_flags(entries, check_probe, 0)
        }

        /// Opens a single-issuer ring pinned to this thread.
        pub(crate) unsafe fn open_single_issuer(entries: u32, check_probe: bool) -> Option<Self> {
            const FLAGS: u32 =
                IORING_SETUP_COOP_TASKRUN | IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN;
            Self::open_with_flags(entries, check_probe, FLAGS)
                .or_else(|| Self::open_with_flags(entries, check_probe, 0))
        }

        fn open_with_flags(entries: u32, check_probe: bool, flags: u32) -> Option<Self> {
            let mut params = Params {
                flags,
                ..Params::default()
            };
            // SAFETY: Zero-initialized `Params` matches Linux `io_uring_params`.
            let raw_fd = unsafe {
                syscall(
                    SYS_IO_URING_SETUP,
                    entries as c_uint,
                    (&raw mut params).cast::<c_void>(),
                )
            };
            if raw_fd < 0 {
                return None;
            }
            let fd = RingFd(raw_fd as c_int);
            if !params.sq_entries.is_power_of_two()
                || !params.cq_entries.is_power_of_two()
                || (check_probe && !probe_read(fd.0))
            {
                return None;
            }
            let sq_sz = (params.sq_off.array as usize)
                .checked_add((params.sq_entries as usize).checked_mul(size_of::<u32>())?)?;
            let cq_sz = (params.cq_off.cqes as usize)
                .checked_add((params.cq_entries as usize).checked_mul(size_of::<Cqe>())?)?;
            let single = (params.features & IORING_FEAT_SINGLE_MMAP) != 0;
            let sq_map = Mapping::map(
                fd.0,
                if single { sq_sz.max(cq_sz) } else { sq_sz },
                IORING_OFF_SQ_RING,
            )?;
            let cq_map = if single {
                None
            } else {
                Some(Mapping::map(fd.0, cq_sz, IORING_OFF_CQ_RING)?)
            };
            let sqes_sz = (params.sq_entries as usize).checked_mul(size_of::<Sqe>())?;
            let sqes_map = Mapping::map(fd.0, sqes_sz, IORING_OFF_SQES)?;

            let sq_base = sq_map.ptr;
            let cq_base = cq_map.as_ref().map_or(sq_base, |m| m.ptr);
            // SAFETY: Kernel guarantees offset alignment within mapped rings.
            let (sq_head_ptr, sq_tail_ptr, sq_mask, sq_array) = unsafe {
                (
                    sq_base.add(params.sq_off.head as usize).cast::<AtomicU32>(),
                    sq_base.add(params.sq_off.tail as usize).cast::<AtomicU32>(),
                    *sq_base.add(params.sq_off.ring_mask as usize).cast::<u32>(),
                    sq_base.add(params.sq_off.array as usize).cast::<u32>(),
                )
            };
            // SAFETY: Kernel guarantees offset alignment within mapped CQ ring.
            let (cq_head_ptr, cq_tail_ptr, cq_mask, cqes) = unsafe {
                (
                    cq_base.add(params.cq_off.head as usize).cast::<AtomicU32>(),
                    cq_base.add(params.cq_off.tail as usize).cast::<AtomicU32>(),
                    *cq_base.add(params.cq_off.ring_mask as usize).cast::<u32>(),
                    cq_base.add(params.cq_off.cqes as usize).cast::<Cqe>(),
                )
            };
            if sq_mask + 1 != params.sq_entries || cq_mask + 1 != params.cq_entries {
                return None;
            }
            // SAFETY: Mapped ring pointers stay valid until `Mapping` drops.
            let (sq_head_seen, sq_tail, cq_head) = unsafe {
                (
                    (*sq_head_ptr).load(Ordering::Acquire),
                    (*sq_tail_ptr).load(Ordering::Relaxed),
                    (*cq_head_ptr).load(Ordering::Relaxed),
                )
            };
            let sqes = sqes_map.ptr.cast::<Sqe>();
            Some(Self {
                fd,
                _sq_map: sq_map,
                _cq_map: cq_map,
                _sqes_map: sqes_map,
                sq_head_ptr,
                sq_tail_ptr,
                sq_array,
                sqes,
                sq_mask,
                sq_entries: params.sq_entries,
                cq_head_ptr,
                cq_tail_ptr,
                cqes,
                cq_mask,
                cq_entries: params.cq_entries,
                sq_head_seen,
                sq_tail,
                cq_head,
                pending: 0,
                accepted: 0,
            })
        }

        pub(crate) fn sq_entries(&self) -> u32 {
            self.sq_entries
        }

        pub(crate) fn cq_entries(&self) -> u32 {
            self.cq_entries
        }

        pub(crate) fn pending(&self) -> u32 {
            self.pending
        }

        pub(crate) fn accepted(&self) -> u32 {
            self.accepted
        }

        pub(crate) fn live(&self) -> u32 {
            self.pending + self.accepted
        }

        fn sq_head(&self) -> u32 {
            // SAFETY: Mapped SQ ring stays live while `self` exists.
            unsafe { (*self.sq_head_ptr).load(Ordering::Acquire) }
        }

        fn set_sq_tail(&self, tail: u32) {
            // SAFETY: Mapped SQ ring stays live while `self` exists.
            unsafe { (*self.sq_tail_ptr).store(tail, Ordering::Release) };
        }

        fn cq_tail(&self) -> u32 {
            // SAFETY: Mapped CQ ring stays live while `self` exists.
            unsafe { (*self.cq_tail_ptr).load(Ordering::Acquire) }
        }

        fn set_cq_head(&self, head: u32) {
            // SAFETY: Mapped CQ ring stays live while `self` exists.
            unsafe { (*self.cq_head_ptr).store(head, Ordering::Release) };
        }

        pub(crate) fn sync_head(&mut self) {
            self.sq_head_seen = self.sq_head();
        }

        pub(crate) fn reset_tail(&mut self) {
            let head = self.sq_head();
            self.sq_head_seen = head;
            self.sq_tail = head;
        }

        pub(crate) fn stage_read(
            &mut self,
            fd: c_int,
            off: u64,
            addr: u64,
            len: u32,
            user_data: u64,
        ) {
            let sq_idx = self.sq_tail & self.sq_mask;
            let sqe = Sqe {
                opcode: IORING_OP_READ,
                flags: 0,
                ioprio: 0,
                fd,
                off,
                addr,
                len,
                rw_flags: 0,
                user_data,
                pad: [0; 3],
            };
            // SAFETY: `sq_idx` is unowned by kernel while `pending < sq_entries`.
            unsafe {
                self.sqes.add(sq_idx as usize).write(sqe);
                self.sq_array.add(sq_idx as usize).write(sq_idx);
            }
            self.sq_tail = self.sq_tail.wrapping_add(1);
            self.pending += 1;
        }

        fn enter(&self, to_submit: u32, min_complete: u32) -> io::Result<u32> {
            let flags = if min_complete > 0 {
                IORING_ENTER_GETEVENTS
            } else {
                0
            };
            // SAFETY: Valid `io_uring` fd with null sigmask pointer.
            let r = unsafe {
                syscall(
                    SYS_IO_URING_ENTER,
                    self.fd.0 as c_uint,
                    to_submit as c_uint,
                    min_complete as c_uint,
                    flags as c_uint,
                    std::ptr::null::<c_void>(),
                    0usize,
                )
            };
            if r < 0 {
                Err(io::Error::last_os_error())
            } else {
                Ok(r as u32)
            }
        }

        fn sync_submitted(&mut self) -> u32 {
            let head = self.sq_head();
            let consumed = head.wrapping_sub(self.sq_head_seen);
            self.accepted += consumed;
            self.pending = self.pending.saturating_sub(consumed);
            self.sq_head_seen = head;
            consumed
        }

        fn reap_cqes(&mut self, mut on_cqe: impl FnMut(Cqe) -> bool) -> u32 {
            let tail = self.cq_tail();
            let mut head = self.cq_head;
            let mut reaped = 0u32;
            while head != tail {
                let idx = (head & self.cq_mask) as usize;
                // SAFETY: `head != tail` after Acquire load guarantees valid CQE.
                let cqe = unsafe { self.cqes.add(idx).read() };
                head = head.wrapping_add(1);
                if on_cqe(cqe) {
                    reaped += 1;
                    self.accepted = self.accepted.saturating_sub(1);
                }
            }
            if head != self.cq_head {
                self.cq_head = head;
                self.set_cq_head(head);
            }
            reaped
        }

        pub(crate) fn discard_pending(&mut self, mut on_discard: impl FnMut(u64)) {
            self.sync_submitted();
            let head = self.sq_head_seen;
            for k in 0..self.pending {
                let sq_idx = (head.wrapping_add(k) & self.sq_mask) as usize;
                // SAFETY: Unsent SQEs belong exclusively to userspace.
                let ud = unsafe { (*self.sqes.add(sq_idx)).user_data };
                on_discard(ud);
            }
            self.sq_tail = head;
            self.set_sq_tail(head);
            self.pending = 0;
        }

        pub(crate) fn drain_accepted(&mut self, mut on_cqe: impl FnMut(Cqe) -> bool) {
            while self.accepted > 0 {
                self.reap_cqes(&mut on_cqe);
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

        pub(crate) fn submit_and_reap(
            &mut self,
            wait: u32,
            eagain_spins: &mut u32,
            first_err: &mut Option<io::Error>,
            mut on_cqe: impl FnMut(Cqe, &mut Option<io::Error>) -> bool,
        ) {
            let to_submit = self.pending;
            if to_submit > 0 {
                self.set_sq_tail(self.sq_tail);
            }
            let res = self.enter(to_submit, wait);
            let consumed = self.sync_submitted();
            let reaped = self.reap_cqes(|cqe| on_cqe(cqe, first_err));
            match res {
                Ok(submitted) => {
                    *eagain_spins = 0;
                    let progressed = consumed > 0 || submitted > 0 || reaped > 0;
                    if !progressed && self.pending > 0 && self.accepted == 0 && first_err.is_none()
                    {
                        *first_err = Some(io::Error::other("io_uring stalled"));
                    }
                }
                Err(e) if e.raw_os_error() == Some(EINTR) => {}
                Err(e) if e.raw_os_error() == Some(EAGAIN) => {
                    if self.accepted > 0 {
                        *eagain_spins = 0;
                        if reaped == 0 {
                            let _ = self.enter(0, 1);
                            let _ = self.reap_cqes(|cqe| on_cqe(cqe, first_err));
                        }
                    } else if consumed > 0 || reaped > 0 {
                        *eagain_spins = 0;
                    } else if *eagain_spins < 64 {
                        *eagain_spins += 1;
                        std::thread::yield_now();
                    } else if first_err.is_none() {
                        *first_err = Some(e);
                    }
                }
                Err(e) if first_err.is_none() => *first_err = Some(e),
                Err(_) => {}
            }
        }
    }
}

#[cfg(all(
    target_os = "linux",
    target_pointer_width = "64",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod imp {
    use super::ReadSpan;
    use super::raw::{Cqe, EAGAIN, EINTR, RawRing};
    use std::io::{self, ErrorKind};
    use std::os::fd::AsRawFd;

    const RING_ENTRIES: u32 = 256;
    const REAP_BATCH: u32 = 32;
    const MAX_READ_CHUNK: usize = 1 << 30;

    #[derive(Clone, Copy, Default)]
    struct Slot {
        span_idx: usize,
        done: usize,
        tag: u32,
        live: bool,
    }

    struct SlotTable {
        next_tag: u32,
        slots: Vec<Slot>,
        free_slots: Vec<u16>,
        retry: Vec<(usize, usize)>,
    }

    impl SlotTable {
        fn new(cap: usize) -> Self {
            Self {
                next_tag: 1,
                slots: vec![Slot::default(); cap],
                free_slots: (0..cap as u16).rev().collect(),
                retry: Vec::with_capacity(cap),
            }
        }

        fn alloc(&mut self, span_idx: usize, done: usize) -> io::Result<u64> {
            let Some(slot_id) = self.free_slots.pop() else {
                return Err(io::Error::from(ErrorKind::Other));
            };
            let tag = self.next_tag;
            self.next_tag = self.next_tag.wrapping_add(1).max(1);
            self.slots[slot_id as usize] = Slot {
                span_idx,
                done,
                tag,
                live: true,
            };
            Ok((u64::from(tag) << 32) | u64::from(slot_id))
        }

        fn release(&mut self, user_data: u64) -> Option<Slot> {
            let slot_id = (user_data & 0xffff) as usize;
            let tag = (user_data >> 32) as u32;
            let slot = self.slots.get_mut(slot_id)?;
            if !slot.live || slot.tag != tag {
                return None;
            }
            let copy = *slot;
            slot.live = false;
            self.free_slots.push(slot_id as u16);
            Some(copy)
        }

        fn handle_cqe(
            &mut self,
            cqe: Cqe,
            spans: &[ReadSpan],
            first_err: &mut Option<io::Error>,
        ) -> bool {
            let Some(slot) = self.release(cqe.user_data) else {
                return false;
            };
            if first_err.is_some() {
                return true;
            }
            if cqe.res > 0 {
                let done = slot.done + cqe.res as usize;
                if done < spans[slot.span_idx].bytes {
                    self.retry.push((slot.span_idx, done));
                }
            } else if cqe.res == 0 {
                *first_err = Some(io::Error::from(ErrorKind::UnexpectedEof));
            } else {
                let code = -cqe.res;
                if code == EINTR || code == EAGAIN {
                    self.retry.push((slot.span_idx, slot.done));
                } else {
                    *first_err = Some(io::Error::from_raw_os_error(code));
                }
            }
            true
        }
    }

    /// Thread-agile Linux `io_uring` batched positional reader.
    pub struct BatchReader {
        ring: RawRing,
        max_inflight: u32,
        table: SlotTable,
    }

    struct DrainGuard<'a>(&'a mut BatchReader);

    impl Drop for DrainGuard<'_> {
        fn drop(&mut self) {
            if self.0.ring.pending() > 0 {
                self.0.discard_pending();
            }
            if self.0.ring.accepted() > 0 {
                self.0.drain_accepted();
            }
        }
    }

    impl BatchReader {
        /// Opens and probes a Linux `io_uring` ring, or returns `None`.
        pub fn open() -> Option<Self> {
            let ring = RawRing::open(RING_ENTRIES, true)?;
            let max_inflight = ring
                .sq_entries()
                .min(ring.cq_entries())
                .min(RING_ENTRIES)
                .min(u16::MAX as u32);
            Some(Self {
                ring,
                max_inflight,
                table: SlotTable::new(max_inflight as usize),
            })
        }

        fn stage_span(&mut self, span: &ReadSpan, span_idx: usize, done: usize) -> io::Result<()> {
            let off = span
                .at
                .checked_add(done as u64)
                .and_then(|v| i64::try_from(v).ok())
                .ok_or_else(|| io::Error::from(ErrorKind::InvalidInput))?;
            let user_data = self.table.alloc(span_idx, done)?;
            let rem = (span.bytes - done).min(MAX_READ_CHUNK);
            // SAFETY: Caller keeps `span.file` and `span.dst` live until return.
            let (fd, addr) = unsafe { ((*span.file).as_raw_fd(), span.dst.add(done) as u64) };
            self.ring
                .stage_read(fd, off as u64, addr, rem as u32, user_data);
            Ok(())
        }

        fn discard_pending(&mut self) {
            let table = &mut self.table;
            self.ring.discard_pending(|ud| {
                let _ = table.release(ud);
            });
        }

        fn drain_accepted(&mut self) {
            let table = &mut self.table;
            self.ring
                .drain_accepted(|cqe| table.release(cqe.user_data).is_some());
        }

        /// # Safety
        /// Keep files and disjoint buffers live until return.
        pub unsafe fn read_spans(&mut self, spans: &[ReadSpan]) -> io::Result<()> {
            let mut next = 0usize;
            let mut eagain_spins = 0u32;
            let mut first_err: Option<io::Error> = None;
            let g = DrainGuard(self);
            g.0.table.retry.clear();
            g.0.ring.sync_head();

            loop {
                if first_err.is_none() && g.0.ring.pending() == 0 {
                    while g.0.ring.live() < g.0.max_inflight {
                        let item = if let Some(r) = g.0.table.retry.pop() {
                            Some(r)
                        } else {
                            while next < spans.len() && spans[next].bytes == 0 {
                                next += 1;
                            }
                            if next < spans.len() {
                                let i = next;
                                next += 1;
                                Some((i, 0))
                            } else {
                                None
                            }
                        };
                        let Some((idx, done)) = item else {
                            break;
                        };
                        if let Err(e) = g.0.stage_span(&spans[idx], idx, done) {
                            first_err = Some(e);
                            break;
                        }
                    }
                }
                if let Some(err) = first_err {
                    g.0.discard_pending();
                    g.0.drain_accepted();
                    return Err(err);
                }
                while next < spans.len() && spans[next].bytes == 0 {
                    next += 1;
                }
                let has_more = !g.0.table.retry.is_empty() || next < spans.len();
                let total = g.0.ring.live();
                if total == 0 {
                    if !has_more {
                        return Ok(());
                    }
                    continue;
                }
                let wait = if has_more {
                    REAP_BATCH.min(total)
                } else {
                    total
                };
                let r = &mut *g.0;
                r.ring
                    .submit_and_reap(wait, &mut eagain_spins, &mut first_err, |cqe, err| {
                        r.table.handle_cqe(cqe, spans, err)
                    });
            }
        }
    }
}

pub use imp::BatchReader;
