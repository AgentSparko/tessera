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
    target_pointer_width = "64",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
pub(crate) fn try_read_batch(spans: &[SpanIo]) -> io::Result<bool> {
    linux::try_read_batch(spans)
}

/// Stub on platforms without Linux `io_uring`.
#[cfg(not(all(
    target_os = "linux",
    target_pointer_width = "64",
    any(target_arch = "aarch64", target_arch = "x86_64")
)))]
pub(crate) fn try_read_batch(_spans: &[SpanIo]) -> io::Result<bool> {
    Ok(false)
}

#[cfg(all(
    target_os = "linux",
    target_pointer_width = "64",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
pub(crate) mod linux {
    use super::SpanIo;
    use crate::file_at::{FileExt, read_direct_at};
    use crate::uring::raw::{RawDrainGuard, RawRing};
    use std::cell::RefCell;
    use std::ffi::c_int;
    use std::io;
    use std::marker::PhantomData;
    use std::os::fd::AsRawFd;
    use std::ptr;
    use std::sync::{Mutex, OnceLock, mpsc};

    const EINVAL: i32 = -22;
    const RING_DEPTH: u32 = 256;
    const REAP_BATCH: u32 = 32;
    const PAR_MIN_SPANS: usize = 2048;
    const MAX_WORKERS: usize = 8;
    const SLAB_ALIGN: usize = 4096;
    const MIN_DIRECT_ALIGN: usize = 512;
    const PAD_BATCH: usize = 8;
    const MAX_RING_SPAN: usize = 1 << 20;

    #[derive(Clone, Copy, Default)]
    struct Slot {
        span_idx: usize,
        lead: usize,
        need: usize,
        direct: bool,
        active: bool,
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
                let cap = len.next_multiple_of(SLAB_ALIGN).max(SLAB_ALIGN * 16);
                let lay = std::alloc::Layout::from_size_align(cap, SLAB_ALIGN).expect("layout");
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
                    std::alloc::Layout::from_size_align(self.cap, SLAB_ALIGN).expect("layout");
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

    fn skip_non_ring(spans: &[SpanIo], next: &mut usize, fallbacks: &mut Vec<usize>) {
        while *next < spans.len() {
            let b = spans[*next].bytes;
            if b == 0 {
                *next += 1;
            } else if b > MAX_RING_SPAN {
                fallbacks.push(*next);
                *next += 1;
            } else {
                break;
            }
        }
    }

    pub(crate) struct DirectRing {
        ring: RawRing,
        slab: Slab,
        align: usize,
        slots: Vec<Slot>,
        free_slots: Vec<u16>,
        fallbacks: Vec<usize>,
        _not_send: PhantomData<*const ()>,
    }

    impl DirectRing {
        pub(crate) fn try_new() -> Option<Self> {
            // SAFETY: `DirectRing` is `!Send` and stays on its creating thread.
            let ring = unsafe { RawRing::open_single_issuer(RING_DEPTH, false) }?;
            let cap = (ring.sq_entries() as usize)
                .min(ring.cq_entries() as usize)
                .min(RING_DEPTH as usize)
                .max(1);
            Some(Self {
                ring,
                slab: Slab::new(),
                align: MIN_DIRECT_ALIGN,
                slots: Vec::with_capacity(cap),
                free_slots: Vec::with_capacity(cap),
                fallbacks: Vec::new(),
                _not_send: PhantomData,
            })
        }

        fn read_all(&mut self, spans: &[SpanIo]) -> io::Result<()> {
            if spans.is_empty() {
                return Ok(());
            }
            let sq_entries = self.ring.sq_entries() as usize;
            let cap = sq_entries
                .min(self.ring.cq_entries() as usize)
                .min(RING_DEPTH as usize)
                .max(1);
            let multi = spans.len() > cap;
            let stride_align = if multi { SLAB_ALIGN } else { self.align };
            let stride_mask = (stride_align - 1) as u64;
            let mut in_ring = 0usize;
            let mut slot_stride = 0usize;
            let mut pad_src: Option<(c_int, u64)> = None;
            for s in spans {
                if s.bytes == 0 || s.bytes > MAX_RING_SPAN {
                    continue;
                }
                in_ring += 1;
                if let Some(df) = s.direct {
                    let lead = (s.at & stride_mask) as usize;
                    let alen = (lead + s.bytes).next_multiple_of(stride_align);
                    slot_stride = slot_stride.max(alen);
                    if pad_src.is_none() {
                        // SAFETY: Direct file handle outlives this call.
                        pad_src = Some((unsafe { (*df).as_raw_fd() }, s.at));
                    }
                }
            }
            if in_ring == 0 {
                for s in spans {
                    read_span_fallback(s)?;
                }
                return Ok(());
            }
            let slot_count = in_ring.min(cap);
            let pad_count =
                if !multi && pad_src.is_some() && in_ring < PAD_BATCH && PAD_BATCH <= sq_entries {
                    PAD_BATCH - in_ring
                } else {
                    0
                };
            let pad_slab_off = slot_count * slot_stride;
            let pad_align = self.align;
            let total_slab = pad_slab_off + pad_count * pad_align;
            let slab_ptr = if total_slab > 0 {
                self.slab.ensure(total_slab)
            } else {
                ptr::null_mut()
            };
            self.slots.clear();
            self.slots.resize(slot_count, Slot::default());
            self.free_slots.clear();
            for id in (0..slot_count as u16).rev() {
                self.free_slots.push(id);
            }
            self.fallbacks.clear();

            let Self {
                ring,
                align,
                slots,
                free_slots,
                fallbacks,
                ..
            } = self;
            let mut next = 0usize;
            let mut padded = false;
            let mut eagain_spins = 0u32;
            let mut first_err: Option<io::Error> = None;
            {
                let g = RawDrainGuard(ring);
                g.0.reset_tail();
                loop {
                    if first_err.is_none() && g.0.pending() == 0 {
                        while let Some(slot_id) = free_slots.pop() {
                            skip_non_ring(spans, &mut next, fallbacks);
                            if next >= spans.len() {
                                free_slots.push(slot_id);
                                break;
                            }
                            let span_idx = next;
                            next += 1;
                            let s = &spans[span_idx];
                            let id = slot_id as usize;
                            let da = *align;
                            let (fd, off, addr, len, lead, need, direct) =
                                if let Some(df) = s.direct {
                                    let base = s.at & !((da - 1) as u64);
                                    let lead = (s.at - base) as usize;
                                    let need = lead + s.bytes;
                                    let alen = need.next_multiple_of(da);
                                    // SAFETY: Direct file handle and slab slot stay valid.
                                    unsafe {
                                        (
                                            (*df).as_raw_fd(),
                                            base,
                                            slab_ptr.add(id * slot_stride) as u64,
                                            alen as u32,
                                            lead,
                                            need,
                                            true,
                                        )
                                    }
                                } else {
                                    // SAFETY: Buffered handle and destination slice stay valid.
                                    unsafe {
                                        (
                                            (*s.file).as_raw_fd(),
                                            s.at,
                                            s.dst as u64,
                                            s.bytes as u32,
                                            0,
                                            s.bytes,
                                            false,
                                        )
                                    }
                                };
                            slots[id] = Slot {
                                span_idx,
                                lead,
                                need,
                                direct,
                                active: true,
                            };
                            g.0.stage_read(fd, off, addr, len, slot_id as u64);
                        }
                        if !padded && pad_count > 0 {
                            padded = true;
                            if let Some((pfd, max_at)) = pad_src {
                                for p in 0..pad_count {
                                    let cand = (p as u64) * (SLAB_ALIGN as u64);
                                    let off = if cand < max_at { cand } else { 0 };
                                    // SAFETY: Scratch tail holds `pad_count * pad_align` bytes.
                                    let addr = unsafe {
                                        slab_ptr.add(pad_slab_off + p * pad_align) as u64
                                    };
                                    g.0.stage_read(pfd, off, addr, pad_align as u32, u64::MAX);
                                }
                            }
                        }
                    }
                    if let Some(err) = first_err {
                        return Err(err);
                    }
                    skip_non_ring(spans, &mut next, fallbacks);
                    let total = g.0.live();
                    if total == 0 {
                        if next >= spans.len() {
                            break;
                        }
                        continue;
                    }
                    let wait = if next < spans.len() {
                        REAP_BATCH.min(total)
                    } else {
                        total
                    };
                    g.0.submit_and_reap(wait, &mut eagain_spins, &mut first_err, |cqe, _| {
                        let idx = cqe.user_data as usize;
                        if let Some(slot) = slots.get_mut(idx)
                            && slot.active
                        {
                            slot.active = false;
                            let s = &spans[slot.span_idx];
                            if cqe.res >= slot.need as i32 {
                                if slot.direct {
                                    // SAFETY: Slab slot holds at least `lead + bytes`.
                                    let src = unsafe {
                                        std::slice::from_raw_parts(
                                            slab_ptr.add(idx * slot_stride + slot.lead),
                                            s.bytes,
                                        )
                                    };
                                    // SAFETY: Caller keeps destination slices valid and disjoint.
                                    let dst =
                                        unsafe { std::slice::from_raw_parts_mut(s.dst, s.bytes) };
                                    dst.copy_from_slice(src);
                                }
                            } else {
                                if slot.direct && cqe.res == EINVAL && *align == MIN_DIRECT_ALIGN {
                                    *align = SLAB_ALIGN;
                                }
                                fallbacks.push(slot.span_idx);
                            }
                            free_slots.push(idx as u16);
                        }
                        true
                    });
                }
            }
            for &idx in &self.fallbacks {
                read_span_fallback(&spans[idx])?;
            }
            Ok(())
        }
    }

    struct SpanChunk {
        ptr: *const SpanIo,
        len: usize,
    }

    // SAFETY: Caller keeps slice live until helper reply returns.
    unsafe impl Send for SpanChunk {}

    pub(crate) struct Helper {
        tx: mpsc::SyncSender<SpanChunk>,
        rx: mpsc::Receiver<io::Result<()>>,
        #[cfg(test)]
        pub(crate) tid: std::thread::ThreadId,
    }

    pub(crate) struct UringPool {
        pub(crate) helpers: Vec<Helper>,
    }

    pub(crate) static POOL: OnceLock<Mutex<UringPool>> = OnceLock::new();

    pub(crate) fn spawn_helper_with<S>(
        init: impl FnOnce() -> S + Send + 'static,
        mut run: impl FnMut(&mut S, &[SpanIo]) -> io::Result<()> + Send + 'static,
    ) -> Option<Helper> {
        let (job_tx, job_rx) = mpsc::sync_channel::<SpanChunk>(1);
        let (res_tx, res_rx) = mpsc::sync_channel::<io::Result<()>>(1);
        let handle = std::thread::Builder::new()
            .name("uring-ple".into())
            .spawn(move || {
                let mut state = init();
                while let Ok(chunk) = job_rx.recv() {
                    // SAFETY: Caller keeps chunk slice live until reply returns.
                    let part = unsafe { std::slice::from_raw_parts(chunk.ptr, chunk.len) };
                    if res_tx.send(run(&mut state, part)).is_err() {
                        break;
                    }
                }
            })
            .ok()?;
        let _ = &handle;
        Some(Helper {
            tx: job_tx,
            rx: res_rx,
            #[cfg(test)]
            tid: handle.thread().id(),
        })
    }

    pub(crate) fn spawn_helper() -> Option<Helper> {
        spawn_helper_with(
            || -> Option<Option<DirectRing>> { None },
            |ring, part| match ring.get_or_insert_with(DirectRing::try_new) {
                Some(r) => r.read_all(part),
                None => part.iter().try_for_each(read_span_fallback),
            },
        )
    }

    struct JoinGuard<'a> {
        helpers: &'a mut Vec<Helper>,
        sent: [bool; MAX_WORKERS],
        dead: [bool; MAX_WORKERS],
        err: &'a mut Option<io::Error>,
    }

    impl Drop for JoinGuard<'_> {
        fn drop(&mut self) {
            for (i, h) in self.helpers.iter().enumerate() {
                if !self.sent[i] {
                    continue;
                }
                match h.rx.recv() {
                    Ok(Ok(())) => {}
                    Ok(Err(e)) => {
                        self.err.get_or_insert(e);
                    }
                    Err(_) => {
                        self.dead[i] = true;
                        self.err
                            .get_or_insert_with(|| io::Error::other("uring worker panicked"));
                    }
                }
            }
            let mut idx = 0usize;
            self.helpers.retain(|_| {
                let keep = !self.dead[idx];
                idx += 1;
                keep
            });
        }
    }

    impl UringPool {
        fn new() -> Self {
            let cap = std::thread::available_parallelism()
                .map_or(1, usize::from)
                .min(MAX_WORKERS)
                .saturating_sub(1);
            let mut helpers = Vec::with_capacity(cap);
            for _ in 0..cap {
                let Some(helper) = spawn_helper() else {
                    break;
                };
                helpers.push(helper);
            }
            Self { helpers }
        }

        pub(crate) fn dispatch(
            &mut self,
            ring: &mut DirectRing,
            spans: &[SpanIo],
            workers: usize,
        ) -> io::Result<()> {
            let use_helpers = (workers - 1).min(self.helpers.len());
            if use_helpers == 0 || spans.is_empty() {
                return ring.read_all(spans);
            }
            let mut chunks = spans.chunks(spans.len().div_ceil(1 + use_helpers));
            let first = chunks.next().unwrap_or(&[]);
            let mut worker_err: Option<io::Error> = None;
            let mut local_err: Option<io::Error> = None;
            {
                let mut guard = JoinGuard {
                    helpers: &mut self.helpers,
                    sent: [false; MAX_WORKERS],
                    dead: [false; MAX_WORKERS],
                    err: &mut worker_err,
                };
                let mut unqueued: Vec<&[SpanIo]> = Vec::new();
                for (i, part) in chunks.enumerate() {
                    let job = SpanChunk {
                        ptr: part.as_ptr(),
                        len: part.len(),
                    };
                    if guard.helpers[i].tx.send(job).is_ok() {
                        guard.sent[i] = true;
                    } else {
                        guard.dead[i] = true;
                        unqueued.push(part);
                    }
                }
                if let Err(e) = ring.read_all(first) {
                    local_err = Some(e);
                }
                for part in unqueued {
                    if let Err(e) = ring.read_all(part) {
                        local_err.get_or_insert(e);
                    }
                }
            }
            match local_err.or(worker_err) {
                Some(e) => Err(e),
                None => Ok(()),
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
            let pool = POOL.get_or_init(|| Mutex::new(UringPool::new()));
            let mut guard = pool.lock().unwrap_or_else(|e| e.into_inner());
            guard.dispatch(ring, spans, workers)?;
            Ok(true)
        })
    }
}
