//! Metal backend: a device on the shared traits.

mod context;
#[cfg(test)]
mod context_test;
mod expand;
#[cfg(test)]
mod expand_test;
mod graph;
mod pipeline_cache;

pub use context::Context;
pub use graph::Graph;

use crate::Error;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLCommandBuffer, MTLCommandBufferStatus, MTLDevice, MTLGPUFamily};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::ffi::{c_char, c_void};
use std::ptr::null;

#[link(name = "IOKit", kind = "framework")]
unsafe extern "C" {
    fn IOServiceMatching(name: *const c_char) -> *mut c_void;
    fn IOServiceGetMatchingService(main_port: u32, matching: *mut c_void) -> u32;
    fn IORegistryEntryCreateCFProperty(
        entry: u32,
        key: *const c_void,
        allocator: *const c_void,
        options: u32,
    ) -> *const c_void;
    fn IOObjectRelease(object: u32) -> i32;
}

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    fn CFStringCreateWithCString(
        alloc: *const c_void,
        c_str: *const c_char,
        encoding: u32,
    ) -> *const c_void;
    fn CFGetTypeID(cf: *const c_void) -> usize;
    fn CFNumberGetTypeID() -> usize;
    fn CFNumberGetValue(number: *const c_void, the_type: isize, value_ptr: *mut c_void) -> u8;
    fn CFRelease(cf: *const c_void);
}

/// GPU core count from IOKit `AGXAccelerator`, when exposed.
fn gpu_cores() -> Option<usize> {
    const UTF8: u32 = 0x0800_0100;
    const SINT64: isize = 4;
    unsafe {
        let matching = IOServiceMatching(c"AGXAccelerator".as_ptr());
        if matching.is_null() {
            return None;
        }
        let service = IOServiceGetMatchingService(0, matching);
        if service == 0 {
            return None;
        }
        let key = CFStringCreateWithCString(null(), c"gpu-core-count".as_ptr(), UTF8);
        let mut count = None;
        if !key.is_null() {
            let prop = IORegistryEntryCreateCFProperty(service, key, null(), 0);
            if !prop.is_null() {
                let mut raw: i64 = 0;
                if CFGetTypeID(prop) == CFNumberGetTypeID()
                    && CFNumberGetValue(prop, SINT64, (&raw mut raw).cast()) != 0
                    && raw > 0
                {
                    count = usize::try_from(raw).ok();
                }
                CFRelease(prop);
            }
            CFRelease(key);
        }
        IOObjectRelease(service);
        count
    }
}

/// The chip's GPU, as `applegpu_g15p`, or its newest family.
pub(super) fn gpu_arch(device: &ProtocolObject<dyn MTLDevice>) -> String {
    let families = [
        (MTLGPUFamily::Apple9, "apple9"),
        (MTLGPUFamily::Apple8, "apple8"),
        (MTLGPUFamily::Apple7, "apple7"),
    ];
    let newest = families.iter().find(|(f, _)| device.supportsFamily(*f));
    match device.architecture().name().to_string() {
        name if name.starts_with("applegpu_") => name,
        _ => newest.map_or("apple", |(_, n)| n).into(),
    }
}

/// Core count and bandwidth for Apple Silicon, zero when unknown.
pub(super) fn apple_specs(arch: &str, name: &str) -> (usize, f64) {
    let cores = gpu_cores();
    match tessera_platform::chips::chip("metal", arch, name) {
        Some(chip) => {
            let units = match cores {
                Some(n) => n,
                None => chip.units.expect("chips.json: metal rows give units"),
            };
            (units, chip.bandwidth)
        }
        None => (cores.unwrap_or_default(), 0.0),
    }
}

thread_local! {
    static TICKETS: RefCell<BTreeMap<u64, (u64, u64, u64)>> = const { RefCell::new(BTreeMap::new()) };
}

pub(crate) fn note_ticket(id: u64) -> u64 {
    TICKETS.with(|t| {
        let mut m = t.borrow_mut();
        let e = m.entry(id).or_insert((0, 0, 0));
        e.0 = e.0.saturating_add(1);
        e.0
    })
}

pub(crate) fn target_ticket(id: u64) -> u64 {
    TICKETS.with(|t| t.borrow().get(&id).map_or(0, |v| v.0.min(u64::MAX - 1)))
}

pub(crate) fn finish_ticket(id: u64, target: u64) {
    TICKETS.with(|t| {
        if let Some(v) = t.borrow_mut().get_mut(&id)
            && target > v.2
        {
            v.1 = v.1.max(target);
        }
    });
}

pub(crate) fn fail_ticket(id: u64, target: u64) {
    TICKETS.with(|t| {
        let mut m = t.borrow_mut();
        let e = m.entry(id).or_insert((0, 0, 0));
        e.2 = e.2.max(target);
    });
}

pub(crate) fn read_ticket(id: u64) -> u64 {
    TICKETS.with(|t| t.borrow().get(&id).map_or(0, |v| v.1))
}

static DRAIN_FAILURES: std::sync::LazyLock<
    std::sync::Mutex<BTreeMap<u64, std::sync::Weak<std::sync::atomic::AtomicU64>>>,
> = std::sync::LazyLock::new(|| std::sync::Mutex::new(BTreeMap::new()));

pub(crate) fn register_drain_failures(
    owner: u64,
    counter: std::sync::Weak<std::sync::atomic::AtomicU64>,
) {
    let mut map = DRAIN_FAILURES.lock().unwrap_or_else(|p| p.into_inner());
    map.insert(owner, counter);
}

pub(crate) fn forget_drain_failures(owner: u64) {
    let mut map = DRAIN_FAILURES.lock().unwrap_or_else(|p| p.into_inner());
    map.remove(&owner);
}

pub(crate) fn note_drain_failure(owner: u64) {
    let map = DRAIN_FAILURES.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(c) = map.get(&owner).and_then(std::sync::Weak::upgrade) {
        c.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

pub(super) fn check_cmd(cmd: &ProtocolObject<dyn MTLCommandBuffer>) -> Result<(), Error> {
    let status = cmd.status();
    if status != MTLCommandBufferStatus::Completed {
        let detail = cmd
            .error()
            .map(|e| e.localizedDescription().to_string())
            .unwrap_or_else(|| format!("status {status:?}"));
        return Err(Error::Metal(format!("command buffer failed: {detail}")));
    }
    Ok(())
}
