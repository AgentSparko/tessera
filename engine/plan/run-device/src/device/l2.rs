//! Runtime replay chunking and CUDA L2 cache persistence policies.

use super::{Runner, device_buf};
use tessera_gpukit::backend::Backend;
use tessera_gpukit::device::Device;
use tessera_gpukit::launch::Launch;
use tessera_lower::Knobs;
use tessera_lower::module::Target;

const METAL_FIRST_CHUNK: usize = 64;
const METAL_NEXT_CHUNK: usize = 512;

tessera_kernel_registry::knob_table! {
    kernel "metal_replay" as ReplayKnobs;
    first_chunk = METAL_FIRST_CHUNK, knob 8..=256;
    next_chunk = METAL_NEXT_CHUNK, knob 32..=2048;
}

const GB10_L2_PERSIST_MIB: usize = 4;
const L2_PERSIST_MAX_ROWS: usize = 16;

tessera_kernel_registry::knob_table! {
    kernel "cuda_l2_persist" as L2PersistKnobs;
    mib, knob 0..=64, unset;
    max_rows = L2_PERSIST_MAX_ROWS, knob 0..=256;
}

/// Resolves per-runner Metal replay chunk limits for `(rows, chip)`.
pub(crate) fn replay_chunks_for(knobs: &Knobs, chip: &str, rows: u64) -> (usize, usize) {
    let tune = ReplayKnobs::at(knobs, Target { rows, chip });
    (tune.first_chunk(), tune.next_chunk())
}

/// Resolves CUDA L2 persistence budget in bytes for `(rows, chip)`.
pub(crate) fn l2_persist_bytes_for(knobs: &Knobs, chip: &str, rows: u64) -> usize {
    let tune = L2PersistKnobs::at(knobs, Target { rows, chip });
    if rows == 0 || rows > tune.max_rows() as u64 {
        return 0;
    }
    let default_mib = if chip.starts_with("sm_121") {
        GB10_L2_PERSIST_MIB
    } else {
        0
    };
    tune.mib()
        .unwrap_or(default_mib)
        .saturating_mul(1024 * 1024)
}

impl<D: Device + Launch<Kernel = <D as Device>::Kernel>> Runner<D> {
    /// Resolves `(ptr, window, persist)` bytes for `rows`.
    pub(super) fn resolve_l2_persist(&self, rows: u64) -> (u64, usize, usize) {
        if D::BACKEND != Backend::Cuda {
            return (0, 0, 0);
        }
        let persist = l2_persist_bytes_for(&self.knobs, &self.chip, rows);
        if persist == 0 {
            return (0, 0, 0);
        }
        match self.base.held.scratch_tail(&self.base.plan) {
            Some((buf, need)) if need > 0 => (
                device_buf::<D>(buf).device_ptr(),
                need.min(buf.bytes()),
                persist,
            ),
            _ => (0, 0, 0),
        }
    }
}
