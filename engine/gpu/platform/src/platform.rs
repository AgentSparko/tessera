//! The hardware as asked, plus a table for the rest.

use crate::limits::Limits;
use include_dir::{Dir, include_dir};
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;

/// One JSON file per architecture, matched by platform id.
pub(crate) static TABLE: Dir = include_dir!("$CARGO_MANIFEST_DIR/platforms");

/// Offline hardware preset table, embedded at build time.
const PRESETS_JSON: &str = include_str!("../presets.json");

#[derive(Deserialize)]
struct PresetSpec {
    backend: String,
    arch: String,
    name: String,
    #[serde(default)]
    driver: String,
    lanes: usize,
    group_kib: usize,
    #[serde(default)]
    dynamic_kib: usize,
    #[serde(default)]
    msl_bfloat: bool,
    units: usize,
    bandwidth_gb: f64,
    #[serde(default)]
    integrated: bool,
    memory_gib: u64,
}

fn preset_list() -> &'static [Platform] {
    static PRESETS: OnceLock<Vec<Platform>> = OnceLock::new();
    PRESETS.get_or_init(|| {
        let specs: Vec<PresetSpec> =
            serde_json::from_str(PRESETS_JSON).expect("presets.json must parse");
        let mut out = Vec::with_capacity(specs.len());
        for s in specs {
            let backend = match s.backend.as_str() {
                "cuda" => "cuda",
                "rocm" => "rocm",
                "metal" => "metal",
                "intel" => "intel",
                other => panic!("presets.json: unknown backend {other}"),
            };
            out.push(Platform::new(Asked {
                backend,
                arch: s.arch,
                name: s.name,
                driver: s.driver,
                limits: Limits {
                    lanes: s.lanes,
                    group_bytes: s.group_kib * 1024,
                    dynamic_group_bytes: s.dynamic_kib * 1024,
                    group_threads: 1024,
                    compiler: true,
                    pdl: false,
                    msl_bfloat: s.msl_bfloat,
                    tensor_ops: false,
                    max_buffer_bytes: None,
                },
                units: s.units,
                bandwidth: s.bandwidth_gb * 1e9,
                integrated: s.integrated,
                memory: s.memory_gib << 30,
            }));
        }
        out
    })
}

/// Architecture facts a driver cannot report.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Row {
    /// Ids this row covers. A trailing star takes any rest.
    pub matches: Vec<String>,
    /// The matrix unit's tile: rows, columns, depth. None: no unit.
    #[serde(default)]
    pub tile: Option<[usize; 3]>,
    /// The unit's fp16 tile with f32 sums, if any.
    #[serde(default)]
    pub fp16_tile: Option<[usize; 3]>,
    /// The unit's bf16 tile with f32 sums, if any.
    #[serde(default)]
    pub bf16_tile: Option<[usize; 3]>,
    /// The unit's block-scaled mxfp8 tile with f32 sums, if any.
    #[serde(default)]
    pub mxfp8_tile: Option<[usize; 3]>,
    /// Whether a launch may overlap the one before it.
    #[serde(default)]
    pub pdl: bool,
    /// Whether kernels read pinned host memory at full speed.
    #[serde(default)]
    pub pinned: bool,
    /// Compiler targets a toolkit check compiles the tile text for.
    #[serde(default)]
    pub check: Vec<String>,
    #[serde(default)]
    pub note: String,
}

/// Every row, in file order. Panics on a bad file.
pub fn rows() -> Vec<Row> {
    let mut files: Vec<_> = TABLE.files().collect();
    files.sort_by_key(|f| f.path().to_path_buf());
    let mut rows = Vec::new();
    for file in files {
        match serde_json::from_slice::<Row>(file.contents()) {
            Ok(row) => rows.push(row),
            Err(e) => panic!("platforms/{}: {e}", file.path().display()),
        }
    }
    rows
}

/// The backend a row's patterns name.
pub fn backend_of(row: &Row) -> &str {
    let first = row.matches.first().map_or("", String::as_str);
    first.split(' ').next().unwrap_or("")
}

/// Platform facts that can change what lowering emits.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LowerPlatform {
    pub backend: String,
    /// The driver's architecture name: sm_121, gfx1151, apple9.
    pub arch: String,
    pub name: String,
    pub limits: Limits,
    /// Streaming multiprocessors, or compute units.
    pub units: usize,
    /// Bytes a second from clock and bus, or zero.
    pub bandwidth: f64,
    /// Host RAM for CPU weight widening, zero on GPUs.
    #[serde(default, alias = "memory")]
    pub host_memory: u64,
    pub row: Option<Row>,
}

impl LowerPlatform {
    /// The host's backend name.
    pub const HOST: &str = Platform::HOST;

    /// The host, whose executor plays a small matrix unit.
    pub fn host(limits: Limits) -> Self {
        Platform::host(limits).into()
    }

    /// A device not asked yet, with `limits` and a unit.
    pub fn assumed(limits: Limits) -> Self {
        Platform::assumed(limits).into()
    }

    /// The backend and architecture, which rows and samples key on.
    pub fn id(&self) -> String {
        format!("{} {}", self.backend, self.arch)
    }

    /// The matrix unit's tile, if the table lists one.
    pub fn tile(&self) -> Option<[usize; 3]> {
        self.row.as_ref()?.tile
    }

    /// The fp16 tile, if the table lists one.
    pub fn fp16_tile(&self) -> Option<[usize; 3]> {
        self.row.as_ref()?.fp16_tile
    }

    /// The bf16 tile, if the table lists one.
    pub fn bf16_tile(&self) -> Option<[usize; 3]> {
        self.row.as_ref()?.bf16_tile
    }

    /// The block-scaled mxfp8 tile, if the table lists one.
    pub fn mxfp8_tile(&self) -> Option<[usize; 3]> {
        self.row.as_ref()?.mxfp8_tile
    }

    /// Whether this hardware executes bf16 activations natively.
    pub fn native_bf16(&self) -> bool {
        match self.backend.as_str() {
            Self::HOST => false,
            "metal" => self.limits.msl_bfloat,
            "rocm" => self.tile().is_some(),
            _ => self.bf16_tile().is_some(),
        }
    }
}

impl From<Platform> for LowerPlatform {
    fn from(p: Platform) -> Self {
        let host_memory = match p.backend == Platform::HOST {
            true => p.memory,
            false => 0,
        };
        Self {
            backend: p.backend,
            arch: p.arch,
            name: p.name,
            limits: p.limits,
            units: p.units,
            bandwidth: p.bandwidth,
            host_memory,
            row: p.row,
        }
    }
}

impl From<&Platform> for LowerPlatform {
    fn from(p: &Platform) -> Self {
        p.clone().into()
    }
}

/// A device as asked, plus its table row.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Platform {
    pub backend: String,
    /// The driver's architecture name: sm_121, gfx1151, apple9.
    pub arch: String,
    pub name: String,
    pub driver: String,
    pub limits: Limits,
    /// Streaming multiprocessors, or compute units.
    pub units: usize,
    /// Bytes a second from clock and bus, or zero.
    pub bandwidth: f64,
    pub integrated: bool,
    /// Bytes plans may hold here, or zero when unknown.
    #[serde(default)]
    pub memory: u64,
    pub row: Option<Row>,
}

/// Facts a backend asks its device, before the table.
pub struct Asked {
    pub backend: &'static str,
    pub arch: String,
    pub name: String,
    pub driver: String,
    pub limits: Limits,
    pub units: usize,
    pub bandwidth: f64,
    pub integrated: bool,
    pub memory: u64,
}

impl Platform {
    /// `asked`, with its row found and the row's facts applied.
    pub fn new(asked: Asked) -> Self {
        let id = format!("{} {}", asked.backend, asked.arch);
        let row = row_for(&id);
        let mut limits = asked.limits;
        limits.pdl = row.as_ref().is_some_and(|r| r.pdl);
        Self {
            backend: asked.backend.into(),
            arch: asked.arch,
            name: asked.name,
            driver: asked.driver,
            limits,
            units: asked.units,
            bandwidth: asked.bandwidth,
            integrated: asked.integrated,
            memory: asked.memory,
            row,
        }
    }

    /// The host's backend name.
    pub const HOST: &str = "host";

    /// The host, whose executor plays a small matrix unit.
    pub fn host(limits: Limits) -> Self {
        let mut host = Self {
            backend: Self::HOST.into(),
            arch: "cpu".into(),
            name: "CPU".into(),
            integrated: true,
            memory: host_memory(),
            ..Self::assumed(limits)
        };
        // The executor also reads fp16 and bf16 parts.
        if let Some(row) = host.row.as_mut() {
            row.fp16_tile = Some([16, 8, 16]);
            row.bf16_tile = Some([16, 8, 16]);
        }
        host
    }

    /// A device not asked yet, with `limits` and a unit.
    pub fn assumed(limits: Limits) -> Self {
        let row = Row {
            tile: Some([8, 8, 8]),
            note: "assumed, not asked".into(),
            ..Row::default()
        };
        Self {
            limits,
            row: Some(row),
            ..Self::default()
        }
    }

    /// Whether the table knows this architecture.
    pub fn tabled(&self) -> bool {
        self.row.is_some()
    }

    /// The fp16 tile, if the table lists one.
    pub fn fp16_tile(&self) -> Option<[usize; 3]> {
        self.row.as_ref()?.fp16_tile
    }

    /// The bf16 tile, if the table lists one.
    pub fn bf16_tile(&self) -> Option<[usize; 3]> {
        self.row.as_ref()?.bf16_tile
    }

    /// The block-scaled mxfp8 tile, if the table lists one.
    pub fn mxfp8_tile(&self) -> Option<[usize; 3]> {
        self.row.as_ref()?.mxfp8_tile
    }

    /// The subset of fields that can affect lowering.
    pub fn lower(&self) -> LowerPlatform {
        LowerPlatform::from(self)
    }

    /// Offline hardware preset for `(backend, arch)`, when known.
    pub fn preset(backend: &str, arch: &str) -> Option<Self> {
        preset_list()
            .iter()
            .find(|p| p.backend == backend && p.arch == arch)
            .cloned()
    }

    /// Every offline hardware preset, in table order.
    pub fn presets() -> Vec<Self> {
        preset_list().to_vec()
    }
}

/// The row whose pattern fits `id`, from the embedded table.
pub(crate) fn row_for(id: &str) -> Option<Row> {
    rows()
        .into_iter()
        .find(|row| row.matches.iter().any(|p| fits(p, id)))
}

/// Whether `id` fits `pattern`. A trailing star takes any rest.
pub(crate) fn fits(pattern: &str, id: &str) -> bool {
    match pattern.strip_suffix('*') {
        Some(head) => id.starts_with(head),
        None => id == pattern,
    }
}

/// One numeric sysctl, or `None` when unknown.
#[cfg(target_os = "macos")]
fn sysctl_opt(name: &std::ffi::CStr) -> Option<u64> {
    unsafe extern "C" {
        fn sysctlbyname(
            name: *const std::ffi::c_char,
            old: *mut std::ffi::c_void,
            len: *mut usize,
            new: *mut std::ffi::c_void,
            new_len: usize,
        ) -> std::ffi::c_int;
    }
    let mut value: u64 = 0;
    let mut len = size_of::<u64>();
    let out = (&raw mut value).cast();
    // SAFETY: writes at most `len` bytes, low bytes first.
    let failed = unsafe { sysctlbyname(name.as_ptr(), out, &mut len, std::ptr::null_mut(), 0) };
    (failed == 0).then_some(value)
}

/// One numeric sysctl, or zero when unknown.
#[cfg(target_os = "macos")]
pub(crate) fn sysctl(name: &std::ffi::CStr) -> u64 {
    sysctl_opt(name).unwrap_or(0)
}

/// Physical memory on this machine, or zero when unknown.
#[cfg(target_os = "macos")]
pub fn host_memory() -> u64 {
    sysctl(c"hw.memsize")
}

/// Host memory free without swapping, or zero when unknown.
#[cfg(target_os = "macos")]
pub fn host_available() -> u64 {
    host_headroom_opt().unwrap_or(0)
}

#[cfg(target_os = "macos")]
fn macos_pages() -> (Option<u64>, [Option<u64>; 4]) {
    (
        sysctl_opt(c"hw.pagesize"),
        [
            sysctl_opt(c"vm.page_free_count"),
            sysctl_opt(c"vm.page_speculative_count"),
            sysctl_opt(c"vm.page_purgeable_count"),
            sysctl_opt(c"vm.page_pageable_external_count"),
        ],
    )
}

#[cfg(not(target_os = "macos"))]
fn macos_pages() -> (Option<u64>, [Option<u64>; 4]) {
    (None, [None; 4])
}

/// Combines macOS page size and VM page counters.
pub(crate) fn macos_headroom(page: Option<u64>, counts: [Option<u64>; 4]) -> Option<u64> {
    let page = page.filter(|&p| p > 0)?;
    let mut total = 0u64;
    for count in counts {
        total = total.saturating_add(count?);
    }
    Some(total.saturating_mul(page))
}

/// One `/proc/meminfo` field in bytes, or `None` when unknown.
#[cfg(target_os = "linux")]
fn meminfo_opt(field: &str) -> Option<u64> {
    let info = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = info.lines().find_map(|l| l.strip_prefix(field))?;
    let kib = line
        .trim()
        .trim_end_matches("kB")
        .trim()
        .parse::<u64>()
        .ok()?;
    Some(kib * 1024)
}

/// One `/proc/meminfo` field in bytes, or zero when unknown.
#[cfg(target_os = "linux")]
pub(crate) fn meminfo(field: &str) -> u64 {
    meminfo_opt(field).unwrap_or(0)
}

/// Memory this process may use, or zero when unknown.
#[cfg(target_os = "linux")]
pub fn host_memory() -> u64 {
    let total = meminfo("MemTotal:");
    match cgroup_num("memory.max") {
        Some(max) if total == 0 => max,
        Some(max) => total.min(max),
        None => total,
    }
}

/// This process's cgroup v2 directory, if it has one.
#[cfg(target_os = "linux")]
fn cgroup_dir() -> Option<std::path::PathBuf> {
    let own = std::fs::read_to_string("/proc/self/cgroup").ok()?;
    let group = own.lines().find_map(|l| l.strip_prefix("0::"))?;
    Some(std::path::Path::new("/sys/fs/cgroup").join(group.trim_start_matches('/')))
}

/// A cgroup v2 file's text. `memory.max` reads `max` when unlimited.
#[cfg(target_os = "linux")]
fn cgroup_read(name: &str) -> Option<String> {
    std::fs::read_to_string(cgroup_dir()?.join(name)).ok()
}

#[cfg(target_os = "linux")]
fn cgroup_num(name: &str) -> Option<u64> {
    cgroup_read(name)?.trim().parse().ok()
}

/// Combines host-available bytes with an optional cgroup limit.
pub(crate) fn combine_headroom(free: Option<u64>, cgroup: Option<(u64, u64, u64)>) -> Option<u64> {
    let left = cgroup.map(|(max, used, cache)| max.saturating_sub(used.saturating_sub(cache)));
    match (free, left) {
        (Some(f), Some(l)) => Some(f.min(l)),
        (Some(f), None) => Some(f),
        (None, Some(l)) => Some(l),
        (None, None) => None,
    }
}

/// Host memory free without swapping, or zero when unknown.
#[cfg(target_os = "linux")]
pub fn host_available() -> u64 {
    meminfo("MemAvailable:")
}

#[cfg(target_os = "linux")]
fn linux_cgroup() -> Option<(u64, u64, u64)> {
    cgroup_num("memory.max")
        .zip(cgroup_num("memory.current"))
        .map(|(max, used)| {
            // Inactive page cache is reclaimable, as in `MemAvailable`.
            let stat = cgroup_read("memory.stat").unwrap_or_default();
            let cache = stat
                .lines()
                .find_map(|l| l.strip_prefix("inactive_file "))
                .and_then(|v| v.trim().parse::<u64>().ok())
                .unwrap_or(0);
            (max, used, cache)
        })
}

#[cfg(not(target_os = "linux"))]
fn linux_cgroup() -> Option<(u64, u64, u64)> {
    None
}

#[cfg(target_os = "linux")]
fn host_free_opt() -> Option<u64> {
    meminfo_opt("MemAvailable:")
}

#[cfg(windows)]
fn host_free_opt() -> Option<u64> {
    memory_status_opt().map(|s| s.1)
}

#[cfg(not(any(target_os = "linux", windows)))]
fn host_free_opt() -> Option<u64> {
    None
}

/// Free host memory under any cgroup v2 limit, if known.
pub fn host_headroom_opt() -> Option<u64> {
    let (page, counts) = macos_pages();
    let free = macos_headroom(page, counts).or_else(host_free_opt);
    combine_headroom(free, linux_cgroup())
}

/// Free host memory, under any cgroup v2 limit.
pub fn host_headroom() -> u64 {
    host_headroom_opt().unwrap_or(0)
}

/// `(total, available)` physical bytes, or `None` when unknown.
#[cfg(windows)]
fn memory_status_opt() -> Option<(u64, u64)> {
    #[repr(C)]
    #[allow(non_snake_case, dead_code)]
    struct MemoryStatusEx {
        dwLength: u32,
        dwMemoryLoad: u32,
        ullTotalPhys: u64,
        ullAvailPhys: u64,
        ullTotalPageFile: u64,
        ullAvailPageFile: u64,
        ullTotalVirtual: u64,
        ullAvailVirtual: u64,
        ullAvailExtendedVirtual: u64,
    }
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(status: *mut MemoryStatusEx) -> i32;
    }
    let mut status = MemoryStatusEx {
        dwLength: size_of::<MemoryStatusEx>() as u32,
        dwMemoryLoad: 0,
        ullTotalPhys: 0,
        ullAvailPhys: 0,
        ullTotalPageFile: 0,
        ullAvailPageFile: 0,
        ullTotalVirtual: 0,
        ullAvailVirtual: 0,
        ullAvailExtendedVirtual: 0,
    };
    // SAFETY: `status` is writable and its `dwLength` is set.
    if unsafe { GlobalMemoryStatusEx(&mut status) } == 0 {
        None
    } else {
        Some((status.ullTotalPhys, status.ullAvailPhys))
    }
}

/// Physical memory on this machine, or zero when unknown.
#[cfg(windows)]
pub fn host_memory() -> u64 {
    memory_status_opt().map_or(0, |s| s.0)
}

/// Host memory free without swapping, or zero when unknown.
#[cfg(windows)]
pub fn host_available() -> u64 {
    host_headroom_opt().unwrap_or(0)
}
