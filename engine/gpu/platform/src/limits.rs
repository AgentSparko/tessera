//! Limits for one group of threads on a device.

use serde::{Deserialize, Serialize};

/// The most thread groups down a launch grid.
pub const GRID_DOWN: usize = 65535;

/// The most thread groups across a launch grid.
pub const GRID_ACROSS: usize = (1 << 31) - 1;

/// The device's bounds on a kernel's schedule.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Limits {
    /// Threads that execute together and can exchange values.
    pub lanes: usize,
    /// The most group memory one group may use, in bytes.
    pub group_bytes: usize,
    /// Dynamic shared memory opt-in limit per group, in bytes.
    #[serde(default)]
    pub dynamic_group_bytes: usize,
    /// The most threads in one group.
    pub group_threads: usize,
    /// Whether hand-written kernel text can be compiled here.
    #[serde(default = "yes")]
    pub compiler: bool,
    /// Whether a launch may overlap the one before it.
    #[serde(default)]
    pub pdl: bool,
    /// Whether the compiler supports MSL 3.1 bfloat tiles.
    #[serde(default)]
    pub msl_bfloat: bool,
    /// Whether MSL 4.0 tensor ops (`matmul2d`) run on matrix units.
    #[serde(default)]
    pub tensor_ops: bool,
    /// Largest single allocation in bytes, if the backend caps it.
    #[serde(default)]
    pub max_buffer_bytes: Option<u64>,
}

fn yes() -> bool {
    true
}

impl Limits {
    /// The floor across supported devices, until one is asked.
    pub const fn assumed() -> Self {
        Self {
            lanes: 32,
            group_bytes: 32 * 1024,
            dynamic_group_bytes: 0,
            group_threads: 1024,
            compiler: true,
            pdl: false,
            msl_bfloat: false,
            tensor_ops: false,
            max_buffer_bytes: None,
        }
    }

    /// A host group's limits, `lanes` to a SIMD group.
    pub const fn host(lanes: usize) -> Self {
        Self {
            lanes,
            group_bytes: 64 * 1024,
            dynamic_group_bytes: 0,
            group_threads: 1024,
            compiler: false,
            pdl: false,
            msl_bfloat: false,
            tensor_ops: false,
            max_buffer_bytes: None,
        }
    }
}

impl Default for Limits {
    fn default() -> Self {
        Self::assumed()
    }
}
