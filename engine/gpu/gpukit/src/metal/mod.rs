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
    match tessera_platform::chips::chip("metal", arch, name) {
        Some(chip) => (
            chip.units.expect("chips.json: metal rows give units"),
            chip.bandwidth,
        ),
        None => (0, 0.0),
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
