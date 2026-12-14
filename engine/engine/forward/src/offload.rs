//! Stage-offload sizing for multi-folder diffusers repositories.

use std::path::{Path, PathBuf};
use tessera_lower::Settings;

/// Total weight bytes across diffusers stage subdirectories.
pub(crate) fn diffusers_bytes(dir: &Path) -> u64 {
    let mut total = 0u64;
    let mut stack: Vec<PathBuf> = ["text_encoder", "transformer", "vae"]
        .into_iter()
        .map(|sub| dir.join(sub))
        .collect();
    while let Some(folder) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&folder) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let Ok(meta) = std::fs::metadata(&path) else {
                continue;
            };
            if meta.is_dir() {
                stack.push(path);
            } else if path
                .extension()
                .is_some_and(|e| e == "safetensors" || e == "bin")
            {
                total = total.saturating_add(meta.len());
            }
        }
    }
    total
}

/// Whether `memory` is too tight to hold `bytes` together.
pub(crate) fn needs_offload(bytes: u64, memory: u64, integrated: bool) -> bool {
    let need = if integrated {
        bytes.saturating_mul(2)
    } else {
        bytes.saturating_add(bytes / 3)
    };
    bytes > 0 && memory > 0 && memory <= need
}

/// Whether stages load one at a time, and device memory.
pub fn diffusers_offload(dir: &Path, settings: &Settings) -> (bool, u64) {
    let platform = tessera_run::sizer::platform(settings);
    let bytes = diffusers_bytes(dir);
    (
        needs_offload(bytes, platform.memory, platform.integrated),
        platform.memory,
    )
}
