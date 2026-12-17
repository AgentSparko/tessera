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
mod linux {
    use super::SpanIo;
    use crate::file_at::{FileExt, read_direct_at};
    use crate::uring::raw::{RawDrainGuard, RawRing};
    use std::cell::RefCell;
    use std::ffi::c_int;
    use std::io;
    use std::marker::PhantomData;
    use std::os::fd::AsRawFd;
    use std::ptr;

    const EINVAL: i32 = -22;
    const RING_DEPTH: u32 = 256;
    const PAR_MIN_SPANS: usize = 2048;
    const MAX_WORKERS: usize = 8;
    const SLAB_ALIGN: usize = 4096;
    const MIN_DIRECT_ALIGN: usize = 512;
    const PAD_BATCH: usize = 8;
    const MAX_RING_SPAN: usize = 1 << 20;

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

    struct DirectRing {
        ring: RawRing,
        slab: Slab,
        align: usize,
        plans: Vec<Plan>,
        results: Vec<i32>,
        _not_send: PhantomData<*const ()>,
    }

    impl DirectRing {
        fn try_new() -> Option<Self> {
            // SAFETY: `DirectRing` is `!Send` and stays on its creating thread.
            let ring = unsafe { RawRing::open_single_issuer(RING_DEPTH, false) }?;
            Some(Self {
                ring,
                slab: Slab::new(),
                align: MIN_DIRECT_ALIGN,
                plans: Vec::with_capacity(RING_DEPTH as usize),
                results: Vec::with_capacity(RING_DEPTH as usize),
                _not_send: PhantomData,
            })
        }

        fn read_chunk(&mut self, chunk: &[SpanIo]) -> io::Result<()> {
            self.plans.clear();
            self.results.clear();
            self.results.resize(chunk.len(), -1);
            let mut total_slab = 0usize;
            let mut queued = 0usize;
            let mut pad_src: Option<(c_int, u64)> = None;
            let da = self.align;
            let align = da as u64;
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
                if let Some(df) = s.direct {
                    let base = s.at & !(align - 1);
                    let lead = (s.at - base) as usize;
                    let need = lead + s.bytes;
                    let alen = need.next_multiple_of(da);
                    self.plans.push(Plan {
                        slab_off: total_slab,
                        lead,
                        need,
                        direct: true,
                        in_ring: true,
                    });
                    total_slab += alen;
                    if pad_src.is_none() {
                        // SAFETY: Direct file handle outlives this call.
                        pad_src = Some((unsafe { (*df).as_raw_fd() }, s.at));
                    }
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
            let sq_entries = self.ring.sq_entries() as usize;
            let pad_count =
                if pad_src.is_some() && queued > 0 && queued < PAD_BATCH && PAD_BATCH <= sq_entries
                {
                    PAD_BATCH - queued
                } else {
                    0
                };
            let pad_slab_off = total_slab;
            total_slab += pad_count * da;
            let slab_ptr = if total_slab > 0 {
                self.slab.ensure(total_slab)
            } else {
                ptr::null_mut()
            };
            if queued > 0 {
                let plans = &self.plans;
                let results = &mut self.results;
                let g = RawDrainGuard(&mut self.ring);
                g.0.reset_tail();
                for (i, (s, pl)) in chunk.iter().zip(plans).enumerate() {
                    if !pl.in_ring {
                        continue;
                    }
                    let (fd, off, addr, len) = if let Some(df) = s.direct {
                        let base = s.at & !(align - 1);
                        let alen = pl.need.next_multiple_of(da);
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
                    g.0.stage_read(fd, off, addr, len, i as u64);
                }
                if let Some((pfd, max_at)) = pad_src {
                    for p in 0..pad_count {
                        let cand = (p as u64) * (SLAB_ALIGN as u64);
                        let off = if cand < max_at { cand } else { 0 };
                        // SAFETY: Scratch tail holds `pad_count * da` bytes.
                        let addr = unsafe { slab_ptr.add(pad_slab_off + p * da) as u64 };
                        g.0.stage_read(pfd, off, addr, da as u32, u64::MAX);
                    }
                }
                let mut eagain_spins = 0u32;
                let mut first_err: Option<io::Error> = None;
                while g.0.live() > 0 {
                    if let Some(err) = first_err {
                        return Err(err);
                    }
                    let wait = g.0.live();
                    g.0.submit_and_reap(wait, &mut eagain_spins, &mut first_err, |cqe, _| {
                        let idx = cqe.user_data as usize;
                        if idx < results.len() {
                            results[idx] = cqe.res;
                        }
                        true
                    });
                }
                if let Some(err) = first_err {
                    return Err(err);
                }
            }
            if da == MIN_DIRECT_ALIGN {
                let bad = self
                    .plans
                    .iter()
                    .zip(&self.results)
                    .any(|(pl, &r)| pl.in_ring && pl.direct && r == EINVAL);
                if bad {
                    self.align = SLAB_ALIGN;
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
            let step = (self.ring.sq_entries() as usize)
                .min(RING_DEPTH as usize)
                .max(1);
            for chunk in spans.chunks(step) {
                self.read_chunk(chunk)?;
            }
            Ok(())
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
