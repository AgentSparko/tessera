//! Unit counts and bandwidth that a driver does not report.

use crate::platform::fits;
use serde::Deserialize;
use std::sync::OnceLock;

const CHIPS_JSON: &str = include_str!("../chips.json");

/// Units and memory bandwidth for one chip.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Chip {
    /// Compute units, when the row gives them.
    pub units: Option<usize>,
    /// Bytes per second.
    pub bandwidth: f64,
}

#[derive(Deserialize)]
struct Spec {
    backend: String,
    /// Fits when the device name contains it.
    #[serde(default)]
    name: String,
    /// Fits the device arch. A trailing star takes any rest.
    #[serde(default)]
    arch: String,
    #[serde(default)]
    units: Option<usize>,
    bandwidth_gb: f64,
}

fn specs() -> &'static [Spec] {
    static SPECS: OnceLock<Vec<Spec>> = OnceLock::new();
    SPECS.get_or_init(|| serde_json::from_str(CHIPS_JSON).expect("chips.json must parse"))
}

/// The first row, in file order, that fits the device.
pub fn chip(backend: &str, arch: &str, name: &str) -> Option<Chip> {
    for spec in specs() {
        if spec.backend != backend {
            continue;
        }
        let by_name = !spec.name.is_empty() && name.contains(spec.name.as_str());
        let by_arch = !spec.arch.is_empty() && fits(&spec.arch, arch);
        if by_name || by_arch {
            return Some(Chip {
                units: spec.units,
                bandwidth: spec.bandwidth_gb * 1e9,
            });
        }
    }
    None
}

/// Whether a Metal arch runs `simdgroup_bfloat8x8` in hardware.
pub fn metal_native_bf16(arch: &str) -> bool {
    const EMULATED: [&str; 4] = ["apple7", "apple8", "applegpu_g13", "applegpu_g14"];
    !EMULATED.iter().any(|p| arch.starts_with(p))
}
