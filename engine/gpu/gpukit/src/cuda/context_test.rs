use super::context::{L2PersistState, L2Window, compute_arch, sm_arch, with_pack_args};
use super::driver::{Fences, Granule, HostNuma, HostVmm, retry_stranded};
use super::{compile_ptx_with, nvrtc_version};
use crate::cache::portable_key;
use std::cell::{Cell, RefCell};
use std::ffi::c_int;

#[test]
fn normalizes_cuda_targets() {
    assert_eq!(compute_arch("sm_80").unwrap(), "compute_80");
    assert_eq!(compute_arch("sm_89").unwrap(), "compute_89");
    assert_eq!(compute_arch("sm_90a").unwrap(), "compute_90a");
    assert_eq!(compute_arch("sm_120").unwrap(), "compute_120a");
    assert_eq!(compute_arch("sm_121").unwrap(), "compute_121a");
    assert_eq!(compute_arch("compute_121a").unwrap(), "compute_121a");
    assert_eq!(compute_arch("12.1").unwrap(), "compute_121a");
    assert_eq!(sm_arch("sm_80").unwrap(), "sm_80");
    assert_eq!(sm_arch("sm_121").unwrap(), "sm_121a");
    assert_eq!(sm_arch("compute_121a").unwrap(), "sm_121a");
    assert!(compute_arch("").is_err());
    assert!(compute_arch("sm_bad").is_err());
    assert!(compute_arch("0.1").is_err());
    assert!(compute_arch("sm_12é").is_err());
    assert!(compute_arch("12é").is_err());
    assert!(compute_arch("sm_🚀").is_err());
}

#[test]
fn compiles_ptx_offline() {
    if nvrtc_version().is_none() {
        return;
    }
    let good = "extern \"C\" __global__ void ok_kernel(float* y) { y[0] = 1.0f; }\n";
    let ptx = compile_ptx_with("sm_121", "ok_kernel", good, &[]).unwrap();
    let text = String::from_utf8_lossy(&ptx);
    assert!(text.contains(".entry ok_kernel"), "{text}");
    let held = super::driver::NVRTC.serial.unwrap().lock().unwrap();
    let src = good.replace("ok_kernel", "held_kernel");
    let t = std::thread::spawn(move || compile_ptx_with("sm_121", "held_kernel", &src, &[]));
    std::thread::sleep(std::time::Duration::from_secs(1));
    assert!(!t.is_finished(), "NVRTC compiles one program at a time");
    drop(held);
    t.join().unwrap().unwrap();

    let bad = "extern \"C\" __global__ void bad_kernel(float* y) {\n    y[0] = missing_sym;\n}\n";
    let err = compile_ptx_with("sm_121", "bad_kernel", bad, &[])
        .unwrap_err()
        .to_string();
    assert!(err.contains("bad_kernel.cu"), "{err}");
    assert!(err.contains("(2)"), "{err}");
}

#[test]
fn portable_key_normalizes() {
    let src = "extern \"C\" __global__ void k() {}\n";
    let key = |t| with_pack_args(t, |arch, base| portable_key("cuda", arch, base, src));
    let a = key("sm_121").unwrap();
    let b = key("12.1").unwrap();
    let c = key("compute_121a").unwrap();
    assert_eq!(a, b);
    assert_eq!(a, c);
    assert_ne!(a, key("sm_89").unwrap());
    assert!(key("sm_bad").is_err());
}

#[test]
fn l2_persist_abi() {
    use super::driver::{
        AccessPolicyWindow, CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION, StreamAttrValue,
    };
    use std::mem::{align_of, offset_of, size_of};

    assert_eq!(CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION, 6);
    assert_eq!(size_of::<AccessPolicyWindow>(), 32);
    assert_eq!(align_of::<AccessPolicyWindow>(), 8);
    assert_eq!(offset_of!(AccessPolicyWindow, base_ptr), 0);
    assert_eq!(offset_of!(AccessPolicyWindow, num_bytes), 8);
    assert_eq!(offset_of!(AccessPolicyWindow, hit_ratio), 16);
    assert_eq!(offset_of!(AccessPolicyWindow, hit_prop), 20);
    assert_eq!(offset_of!(AccessPolicyWindow, miss_prop), 24);
    assert_eq!(size_of::<StreamAttrValue>(), 64);
    assert_eq!(align_of::<StreamAttrValue>(), 8);
    let (mut st, m) = (L2PersistState::default(), 4 << 20);
    let (a, b) = (L2Window::new(4096, m * 4, m), L2Window::new(8192, m * 4, m));
    let mut go = |w, want| {
        assert_eq!(st.transition(w), want);
        st.commit(w);
        assert!(st.unchanged(w));
    };
    go(a, (true, false));
    go(b, (false, false));
    go(a, (false, false));
    go(L2Window::default(), (true, true));
}

struct FakeVmm {
    gran: Granule,
    fail_at: u8,
    can_alloc: Cell<bool>,
    fail_sync: Cell<bool>,
    fail_unmap: Cell<bool>,
    fail_release: Cell<bool>,
    events_ready: Cell<bool>,
    reuse_va: Cell<u64>,
    next: RefCell<u64>,
    live_handles: RefCell<Vec<u64>>,
    live_vas: RefCell<Vec<(u64, usize)>>,
    live_events: RefCell<Vec<usize>>,
    mapped: RefCell<Vec<(u64, usize)>>,
}

impl FakeVmm {
    fn with(gran: Granule, fail_at: u8) -> Self {
        Self {
            gran,
            fail_at,
            can_alloc: Cell::new(true),
            fail_sync: Cell::new(false),
            fail_unmap: Cell::new(false),
            fail_release: Cell::new(false),
            events_ready: Cell::new(false),
            reuse_va: Cell::new(0),
            next: RefCell::new(0),
            live_handles: RefCell::new(Vec::new()),
            live_vas: RefCell::new(Vec::new()),
            live_events: RefCell::new(Vec::new()),
            mapped: RefCell::new(Vec::new()),
        }
    }

    fn push_event(&self) -> usize {
        let mut next = self.next.borrow_mut();
        *next += 1;
        let ev = *next as usize;
        self.live_events.borrow_mut().push(ev);
        ev
    }
}

impl HostVmm for FakeVmm {
    fn granularity(&self, _: c_int) -> Granule {
        self.gran
    }

    fn create(&self, _: usize, _: c_int) -> Option<u64> {
        if self.fail_at == 1 {
            return None;
        }
        let mut next = self.next.borrow_mut();
        *next += 1;
        let h = *next;
        self.live_handles.borrow_mut().push(h);
        Some(h)
    }

    fn reserve(&self, size: usize, _: usize) -> Option<u64> {
        if self.fail_at == 2 {
            return None;
        }
        let va = match self.reuse_va.replace(0) {
            0 => {
                let mut next = self.next.borrow_mut();
                *next += 1;
                *next << 21
            }
            va => va,
        };
        self.live_vas.borrow_mut().push((va, size));
        Some(va)
    }

    fn map(&self, va: u64, size: usize, _: u64) -> bool {
        if self.fail_at == 3 {
            return false;
        }
        self.mapped.borrow_mut().push((va, size));
        true
    }

    fn set_access(&self, _: u64, _: usize, _: c_int, _: c_int) -> bool {
        self.fail_at != 4
    }

    fn can_sync(&self) -> bool {
        self.can_alloc.get()
    }

    fn record_fences(&self) -> Fences {
        if !self.can_alloc.get() {
            return Fences::Unavailable;
        }
        match self.fail_sync.get() {
            false => Fences::Ready(Vec::new()),
            true => Fences::Ready(vec![self.push_event()]),
        }
    }

    fn poll_event(&self, ev: usize) -> bool {
        if !self.events_ready.get() {
            return false;
        }
        self.destroy_event(ev);
        true
    }

    fn destroy_event(&self, ev: usize) {
        self.live_events.borrow_mut().retain(|&e| e != ev);
    }

    fn poll_stream(&self, stream: usize) -> bool {
        if !self.events_ready.get() {
            return false;
        }
        self.destroy_stream(stream);
        true
    }

    fn destroy_stream(&self, stream: usize) {
        self.live_events.borrow_mut().retain(|&e| e != stream);
    }

    fn unmap(&self, va: u64, size: usize) -> bool {
        if self.fail_unmap.get() {
            return false;
        }
        self.mapped.borrow_mut().retain(|&x| x != (va, size));
        true
    }

    fn free_va(&self, va: u64, size: usize) -> bool {
        self.live_vas.borrow_mut().retain(|&x| x != (va, size));
        true
    }

    fn release(&self, handle: u64) -> bool {
        if self.fail_release.get() {
            return false;
        }
        self.live_handles.borrow_mut().retain(|&h| h != handle);
        true
    }
}

#[test]
fn host_numa_lifecycle() {
    const GRAN: usize = 2 << 20;
    let vmm = FakeVmm::with(Granule::Size(GRAN), 0);
    let mut off = HostNuma::new(false, 0);
    assert!(off.alloc(&vmm, 0, GRAN).is_none());

    let mut pool = HostNuma::new(true, 0);
    assert!(
        pool.alloc(&FakeVmm::with(Granule::Failed, 0), 0, GRAN)
            .is_none()
    );
    assert!(pool.alloc(&vmm, 0, 0).is_none());
    assert!(pool.alloc(&vmm, 0, 4096).is_none());
    assert!(pool.alloc(&vmm, 0, usize::MAX).is_none());

    let va1 = pool.alloc(&vmm, 0, 3 << 20).unwrap();
    let va2 = pool.alloc(&vmm, 0, GRAN).unwrap();
    assert_eq!(
        vmm.mapped.borrow().as_slice(),
        &[(va1, 4 << 20), (va2, GRAN)]
    );
    assert!(!pool.free(&vmm, 0xdead));

    // Busy stream defers unmap with a non-blocking fence event.
    vmm.fail_sync.set(true);
    assert!(pool.free(&vmm, va1));
    assert_eq!(vmm.mapped.borrow().len(), 2);
    assert_eq!(vmm.live_events.borrow().len(), 1);

    // During capture, alloc and free issue no VMM unmaps.
    vmm.can_alloc.set(false);
    vmm.events_ready.set(true);
    assert!(pool.alloc(&vmm, 0, GRAN).is_none());
    assert!(pool.free(&vmm, va2));
    assert_eq!(vmm.mapped.borrow().len(), 2);
    vmm.can_alloc.set(true);

    // Completed fence reclaims va1 and attaches fence to va2.
    vmm.fail_release.set(true);
    pool.poll_retired(&vmm);
    assert_eq!(vmm.mapped.borrow().len(), 1);
    assert_eq!(vmm.live_events.borrow().len(), 1);

    // Next poll reclaims fenced va2 even while streams stay busy.
    pool.poll_retired(&vmm);
    assert!(vmm.mapped.borrow().is_empty());
    assert!(vmm.live_events.borrow().is_empty());

    // Apart event blocks VMM alloc and unmap until complete.
    vmm.reuse_va.set(va1);
    vmm.fail_release.set(false);
    vmm.fail_sync.set(false);
    let va3 = pool.alloc(&vmm, 0, GRAN).unwrap();
    assert_eq!(va3, va1);
    vmm.events_ready.set(false);
    pool.track_apart(vmm.push_event());
    assert!(pool.alloc(&vmm, 0, GRAN).is_none());
    assert!(pool.free(&vmm, va3));
    assert_eq!(vmm.mapped.borrow().len(), 1);

    // Completed fence whose unmap transiently fails stays recoverable.
    vmm.events_ready.set(true);
    vmm.fail_unmap.set(true);
    pool.poll_retired(&vmm);
    assert_eq!(pool.apart_count(), 0);
    assert_eq!(vmm.mapped.borrow().len(), 1);
    let (mut stranded, pinned) = pool.take_stranded(false);
    assert_eq!(pinned, 0);
    assert_eq!(stranded.len(), 1);
    vmm.fail_unmap.set(false);
    retry_stranded(&vmm, &mut stranded);
    assert!(stranded.is_empty());
    assert!(vmm.live_handles.borrow().is_empty());
    assert!(vmm.live_vas.borrow().is_empty());
    assert!(vmm.mapped.borrow().is_empty());

    let mut fresh = HostNuma::new(true, 0);
    for step in 1..=4 {
        let bad = FakeVmm::with(Granule::Size(GRAN), step);
        assert!(fresh.alloc(&bad, 0, GRAN).is_none());
        assert_eq!(fresh.tracked(), 0);
        assert!(bad.live_handles.borrow().is_empty());
        assert!(bad.live_vas.borrow().is_empty());
        assert!(bad.mapped.borrow().is_empty());
    }

    // Untracked apart launch clears via wait or deferred stream poll.
    let va4 = fresh.alloc(&vmm, 0, GRAN).unwrap();
    let tok = fresh.mark_apart_untracked();
    assert!(fresh.alloc(&vmm, 0, GRAN).is_none());
    assert!(fresh.free(&vmm, va4));
    assert_eq!(vmm.mapped.borrow().len(), 1);
    fresh.clear_apart_untracked(tok);
    fresh.poll_retired(&vmm);
    assert!(vmm.mapped.borrow().is_empty());

    let va5 = fresh.alloc(&vmm, 0, GRAN).unwrap();
    let tok2 = fresh.mark_apart_untracked();
    let stream_tok = vmm.push_event();
    vmm.events_ready.set(false);
    fresh.defer_apart_stream(tok2, stream_tok);
    assert!(fresh.free(&vmm, va5));
    fresh.poll_retired(&vmm);
    assert_eq!(vmm.mapped.borrow().len(), 1);
    vmm.events_ready.set(true);
    fresh.poll_retired(&vmm);
    assert!(vmm.mapped.borrow().is_empty());
    assert!(vmm.live_events.borrow().is_empty());

    fresh.retire_host(0x1234);
    assert_eq!(fresh.retired_count(), 1);
    assert_eq!(fresh.take_retired_hosts(), vec![0x1234]);
}
