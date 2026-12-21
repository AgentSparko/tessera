//! Intel fused all-reduce consumers and the residency they lean on.

use super::{
    AddNorm, COLLECT_GRID_BYTES, DType, Device, Error, HcPostSum, KernelArgs, Launch, MAX_BYTES,
    P2p, SCHED_IO_BF16, SLOT_BYTES, Schedule, pick, resolved_grids, wire_bytes,
};
use tessera_gpukit::backend::Backend as Gpu;
use tessera_lower::Knobs;

const KERNEL: &str = include_str!("p2p.kernel");
const OPS: &str = include_str!("ops.kernel");
const OPS_U4: &str = include_str!("ops_u4.kernel");
const SCATTER: &str = include_str!("scatter.kernel");
const COLLECT: &str = include_str!("collect.kernel");
const INTEL: &str = include_str!("intel.kernel");
const ONESHOT: &str = include_str!("oneshot.kernel");
const NORM: &str = include_str!("norm.kernel");

/// Full P2P kernel source combining sum and collective kernels.
pub(crate) fn source() -> String {
    format!("{KERNEL}\n{OPS}\n{SCATTER}\n{COLLECT}")
}

/// Full Intel OpenCL P2P kernel source.
pub(crate) fn intel_source() -> String {
    format!("{INTEL}\n{OPS_U4}\n{OPS}\n{ONESHOT}\n{SCATTER}\n{COLLECT}\n{NORM}")
}

pub(crate) const SUM_NORM_ENTRY: &str = "tessera_p2p_sum_norm";
pub(crate) const SUM_NORM_BF16_ENTRY: &str = "tessera_p2p_sum_norm_bf16";
pub(crate) const HC_POST_ENTRY: &str = "tessera_p2p_hc_post";
pub(crate) const HC_POST_BF16_ENTRY: &str = "tessera_p2p_hc_post_bf16";

/// Rank-local launch knobs and group-wide schedule thresholds.
pub(crate) struct P2pKnobs {
    pub threads: u32,
    pub grid: Option<usize>,
    pub collect_grid: Option<usize>,
    pub min_blocks: Option<usize>,
    pub cross: [usize; 2],
    pub intel_spins: usize,
    pub one_shot_max: usize,
    pub resident: bool,
    pub sum_add_norm: bool,
    pub hc_post_sum: bool,
    pub fused_max_width: usize,
    pub lean_sum: bool,
    pub p2p_fast: bool,
    pub p2p_fast_sync: bool,
}

/// Chip-scoped knobs and one-shot cap. Protocols stay group-wide.
pub(crate) fn resolve_knobs(knobs: &Knobs, arch: &str) -> P2pKnobs {
    let scoped = crate::chip_knobs(knobs, arch);
    let local = super::Tune::of(&scoped);
    let group = super::Tune::of(knobs);
    P2pKnobs {
        threads: local.threads() as u32,
        grid: local.grid(),
        collect_grid: local.collect_grid(),
        min_blocks: local.min_blocks(),
        cross: [group.crossover(), group.scatter_crossover()],
        intel_spins: local.intel_spins(),
        one_shot_max: local.one_shot_max_bytes(),
        resident: local.resident() != 0,
        // Fusion changes the wire protocol, so it stays group-wide.
        sum_add_norm: group.sum_add_norm() != 0,
        hc_post_sum: group.hc_post_sum() != 0,
        fused_max_width: group.fused_max_width(),
        lean_sum: local.intel_lean_sum() != 0,
        p2p_fast: local.intel_p2p_fast() != 0,
        p2p_fast_sync: local.intel_p2p_fast_sync() != 0,
    }
}

/// Payload bytes where Intel Auto picks a one-shot push sum.
pub(crate) const ONE_SHOT_MAX: usize = 16 << 10;
/// 16 rows of 6144 f32 columns.
pub(crate) const VERIFY_ONE_SHOT_MAX: usize = 16 * 6144 * 4;

/// Bit flag in `sched` selecting the lean one-shot diet.
pub(crate) const SCHED_LEAN_SUM: u32 = 32;

/// Bit flag in `sched` selecting the fast one-shot path.
pub(crate) const SCHED_FAST_OS: u32 = 64;

/// Bit flag in `sched` selecting fast one-shot sync.
pub(crate) const SCHED_FAST_SYNC: u32 = 128;

/// Env kill switch for the lean one-shot fence diet.
pub(crate) const DISABLE_LEAN_SUM_ENV: &str = "TESSERA_DISABLE_P2P_LEAN_FENCE";

/// Env kill switch for the fast one-shot kernel path.
pub(crate) const DISABLE_P2P_FAST_ENV: &str = "TESSERA_DISABLE_P2P_FAST";

/// Env kill switch for fast one-shot sync.
pub(crate) const DISABLE_P2P_FAST_SYNC_ENV: &str = "TESSERA_DISABLE_P2P_FAST_SYNC";

/// Whether the kill switch leaves the lean one-shot diet on.
pub(crate) fn lean_sum_from(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("1" | "true" | "yes" | "on")
    )
}

/// Reads the lean one-shot kill switch at P2P context startup.
#[allow(
    clippy::disallowed_methods,
    reason = "runtime kill switch for the lean one-shot A/B"
)]
pub(crate) fn lean_sum_on() -> bool {
    lean_sum_from(std::env::var(DISABLE_LEAN_SUM_ENV).ok().as_deref())
}

/// Reads the fast one-shot kill switch at P2P context startup.
#[allow(
    clippy::disallowed_methods,
    reason = "runtime kill switch for fast one-shot A/B"
)]
pub(crate) fn p2p_fast_on() -> bool {
    lean_sum_from(std::env::var(DISABLE_P2P_FAST_ENV).ok().as_deref())
}

/// Reads the fast-sync kill switch at P2P context startup.
#[allow(
    clippy::disallowed_methods,
    reason = "runtime kill switch for fast-sync A/B"
)]
pub(crate) fn p2p_fast_sync_on() -> bool {
    lean_sum_from(std::env::var(DISABLE_P2P_FAST_SYNC_ENV).ok().as_deref())
}

/// Adds the lean bit to a single-CTA one-shot `sched` word.
pub(crate) const fn lean_sched(sched: u32, grid: u32, on: bool) -> u32 {
    if on && grid == 1 && sched & 7 == 4 {
        sched | SCHED_LEAN_SUM
    } else {
        sched
    }
}

/// Adds the fast bit to a four-rank one-shot `sched`.
pub(crate) const fn fast_sched(sched: u32, grid: u32, ranks: u32, on: bool) -> u32 {
    if on && grid == 1 && ranks == 4 && sched & 7 == 4 {
        sched | SCHED_FAST_OS
    } else {
        sched
    }
}

/// Adds the fast-sync bit when fast and lean both hold.
pub(crate) const fn fast_sync_sched(sched: u32, grid: u32, ranks: u32, on: bool) -> u32 {
    let both = SCHED_FAST_OS | SCHED_LEAN_SUM;
    if on && grid == 1 && ranks == 4 && sched & both == both {
        sched | SCHED_FAST_SYNC
    } else {
        sched
    }
}

/// Widest row the fused-norm path serves.
pub(crate) const FUSED_MAX_WIDTH: usize = 3072;

// Twice the one-shot cap covers every one-shot wire form.

/// Payload prefix made resident per peer slot at import.
pub(crate) const fn resident_payload(one_shot_max: usize) -> usize {
    2 * one_shot_max
}

/// Bytes in one rank's IPC area.
pub(crate) const fn area_bytes(ranks: u32) -> usize {
    ack_offset(ranks) + 4096
}

/// Ack array offset in one rank's IPC area.
pub(crate) const fn ack_offset(ranks: u32) -> usize {
    2 * ranks as usize * SLOT_BYTES
}

// Both parities cover each slot a peer writes.

// The tail flag page follows each payload.

// The ack block closes the area.

/// Touched byte ranges in one peer area, with lengths.
pub(crate) fn touched_ranges(nr: u32, bytes: usize) -> Vec<(usize, usize)> {
    let payload = bytes.min(MAX_BYTES);
    // Each entry is an (offset, bytes) span.
    let mut out = Vec::with_capacity(2 * nr as usize * 2 + 1);
    for par in 0..2usize {
        for src in 0..nr as usize {
            let base = (par * nr as usize + src) * SLOT_BYTES;
            out.push((base, payload));
            // Tail flag, size/ag words and the <=3 float remainder.
            out.push((base + MAX_BYTES, 4096));
        }
    }
    out.push((ack_offset(nr), 4096));
    out
}

// `zeContextMakeMemoryResident` rejects unaligned starts and sizes.

// Each range grows to the pages it spans.

// Ranges sharing a page merge into one.

/// `touched_ranges` widened to `page` multiples, then coalesced.
pub(crate) fn resident_ranges(nr: u32, bytes: usize, page: usize) -> Vec<(usize, usize)> {
    let page = page.max(1);
    // Allocation pads the area to this page, bounding all ranges.
    let limit = area_bytes(nr).next_multiple_of(page);
    let mut spans: Vec<(usize, usize)> = Vec::new();
    for (off, len) in touched_ranges(nr, bytes) {
        // A zero one-shot cap skips its payload prefix.
        if len == 0 {
            continue;
        }
        let start = off - off % page;
        let end = (off + len).next_multiple_of(page).min(limit);
        match spans.last_mut() {
            Some(last) if start <= last.1 => last.1 = last.1.max(end),
            _ => spans.push((start, end)),
        }
    }
    spans
        .into_iter()
        .map(|(start, end)| (start, end - start))
        .collect()
}

/// Rank 0 Auto sum plan, for host checks.
pub fn sum_plan(
    knobs: &Knobs,
    arch: &str,
    backend: Gpu,
    ranks: u32,
    len: usize,
    wire: DType,
    bf16: bool,
) -> (u32, u32) {
    let resolved = resolve_knobs(knobs, arch);
    let (large_grid, collect_grid) = resolved_grids(&resolved, ranks);
    let bytes = len * if bf16 { 2 } else { 4 };
    let wbytes = wire_bytes(len, wire);
    let grid_hint = if ranks >= 3 && ranks != 4 && wbytes >= COLLECT_GRID_BYTES {
        collect_grid
    } else {
        large_grid
    };
    let (mut sched, mut grid) = pick(bytes, wbytes, ranks, Schedule::Auto, resolved.cross);
    if backend == Gpu::Intel {
        (sched, grid) = intel_sched(true, sched, grid, ranks, bytes, resolved.one_shot_max);
    }
    if grid > 1 {
        grid = grid_hint;
    }
    (sched, grid)
}

/// Intel Auto picks one-shot for small sums, butterfly for large.
pub(crate) const fn intel_sched(
    auto: bool,
    sched: u32,
    grid: u32,
    ranks: u32,
    bytes: usize,
    cap: usize,
) -> (u32, u32) {
    if !auto || ranks < 4 || !ranks.is_power_of_two() {
        return (sched, grid);
    }
    if ranks == 4 && cap != 0 && bytes <= cap {
        return (4, 1);
    }
    if sched == 0 { (2, grid) } else { (sched, grid) }
}

/// Peer IPC mappings, closed on drop.
pub(crate) struct Peers<D: Device> {
    pub(super) ctx: D,
    pub(super) opened: Vec<u64>,
    /// `(ptr, len)` ranges made resident, evicted before closing.
    pub(super) resident: Vec<(u64, usize)>,
}

impl<D: Device> Drop for Peers<D> {
    fn drop(&mut self) {
        for (ptr, len) in self.resident.drain(..) {
            self.ctx.evict(ptr, len);
        }
        for ptr in self.opened.drain(..) {
            self.ctx.ipc_close(ptr);
        }
    }
}

/// Fused consumer ids for `report_fused`.
pub(super) const FUSED_ADD_NORM: u64 = 1;
pub(super) const FUSED_HC_POST: u64 = 2;

/// Wire id: 0 f32, 1 bf16, 2 f16, 3 fp8.
fn wire_code(wire: DType) -> usize {
    match wire {
        DType::Bf16 => 1,
        DType::F16 => 2,
        DType::Fp8 => 3,
        _ => 0,
    }
}

const WIRE_NAMES: [&str; 4] = ["f32", "bf16", "f16", "fp8"];

/// Human name for the sum schedule in `sched`.
fn path_name(sched: u32) -> &'static str {
    match sched & 7 {
        4 => "one_shot",
        3 => "scatter",
        2 => "butterfly",
        1 => "rounds",
        _ => "fanout",
    }
}

/// Wire name for the log line.
fn wire_name(wire: DType) -> &'static str {
    WIRE_NAMES[wire_code(wire)]
}

/// Marks report code `code`, true when new to this rank.
fn seen_once(seen: &mut u64, code: u64) -> bool {
    debug_assert!(code < 64, "report code {code} overflows seen_paths");
    let bit = 1u64 << code;
    if *seen & bit != 0 {
        return false;
    }
    *seen |= bit;
    true
}

/// Reports each sum path once per rank.
pub(super) fn report_path(
    seen: &mut u64,
    rank: u32,
    sched: u32,
    bf16: bool,
    wire: DType,
    grid: u32,
    n: u32,
) -> bool {
    let kind = match sched & 7 {
        1..=4 => u64::from(sched & 7),
        _ => 0,
    };
    let code = (kind << 3) | (u64::from(bf16) << 2) | (wire_code(wire) as u64);
    if !seen_once(seen, code) {
        return false;
    }
    let io = if bf16 { "bf16" } else { "f32" };
    eprintln!(
        "rank {}: all_reduce p2p_{} {} (wire {}, grid {}, elems {})",
        rank,
        io,
        path_name(sched),
        wire_name(wire),
        grid,
        n
    );
    true
}

/// Reports each fused consumer path once per rank.
pub(super) fn report_fused(
    seen: &mut u64,
    rank: u32,
    fused: u64,
    io_bf16: bool,
    wire: DType,
    n: u32,
) -> bool {
    let kind = if fused == FUSED_HC_POST { 6 } else { 5 };
    let code = (kind << 3) | (u64::from(io_bf16) << 2) | (wire_code(wire) as u64);
    if !seen_once(seen, code) {
        return false;
    }
    let io = if io_bf16 { "bf16" } else { "f32" };
    let name = if fused == FUSED_HC_POST {
        "hc_post"
    } else {
        "sum_add_norm"
    };
    eprintln!(
        "rank {}: all_reduce p2p_{} one_shot+{name} (wire {}, grid 1, elems {n})",
        rank,
        io,
        wire_name(wire)
    );
    true
}

// The wire form picks the entry.

// The io form rides the `SCHED_IO_BF16` sched bit instead.

/// The fused consumer kernel compiled for `wire`, when present.
pub(crate) fn fused_by_wire<'a, T>(
    f32_kernel: &'a Option<T>,
    bf16_kernel: &'a Option<T>,
    wire: DType,
) -> Option<&'a T> {
    match wire {
        DType::F32 => f32_kernel.as_ref(),
        DType::Bf16 => bf16_kernel.as_ref(),
        _ => None,
    }
}

// The one-shot push writes whole vec4 columns per row.

// Tail elements land as plain `f32` past the vec4 grid.

// `hc_post_body` reads peers scalar-wise for odd widths.

// Whole vec4 columns are where the two layouts agree.

// Other hidden widths decline, keeping the unfused post-mix.

// `check_hc_post` in the planner gates on the same test.

/// Whether the fused `hc_post` consumer can execute `a`.
pub(crate) fn hc_post_fusable(a: &HcPostSum) -> bool {
    let Some(len) = a.rows.checked_mul(a.hidden) else {
        return false;
    };
    let Some(hyper_len) = a
        .rows
        .checked_mul(a.hc)
        .and_then(|v| v.checked_mul(a.hidden))
    else {
        return false;
    };
    a.rows != 0
        && a.hc != 0
        && a.hidden != 0
        && a.hidden.is_multiple_of(4)
        && matches!(a.wire, DType::F32 | DType::Bf16)
        && len <= u32::MAX as usize
        && hyper_len <= u32::MAX as usize
}

/// Plans and launches a single-CTA fused all-reduce consumer.
#[allow(clippy::too_many_arguments)]
fn launch_fused_one<D>(
    p: &mut P2p<D>,
    kernel: Option<<D as Device>::Kernel>,
    fused_id: u64,
    len: usize,
    io_bf16: bool,
    wire: DType,
    push_args: impl FnOnce(&mut KernelArgs),
) -> Result<bool, Error>
where
    D: Device + Launch<Kernel = <D as Device>::Kernel>,
{
    let wbytes = super::wire_bytes(len, wire);
    if wbytes > super::wire_chunk(wire) {
        return Ok(false);
    }
    let Some(kernel) = kernel else {
        return Ok(false);
    };
    let bytes = len * if io_bf16 { 2 } else { 4 };
    let (sched, grid) = p.plan_launch(bytes, wbytes, Some(1))?;
    // The fused consumer is one CTA, so one-shot qualifies.
    if sched & 7 != 4 || grid != 1 {
        return Ok(false);
    }
    let sched = if io_bf16 {
        sched | SCHED_IO_BF16
    } else {
        sched
    };
    let mut args = KernelArgs::new();
    args.device_ptr(p.areas.device_ptr())
        .device_ptr(p.counters.device_ptr())
        .device_ptr(p.fault.device_ptr())
        .device_ptr(p.seq.device_ptr());
    push_args(&mut args);
    report_fused(
        &mut p.seen_paths,
        p.rank,
        fused_id,
        io_bf16,
        wire,
        len as u32,
    );
    p.finish_launch(&kernel, sched, 1, args)?;
    Ok(true)
}

/// Norm launch flags: bit 0 `w_bf16`, bit 1 `plus_one`.
pub(crate) fn norm_flags(w_bf16: bool, plus_one: bool) -> u32 {
    u32::from(w_bf16) | (u32::from(plus_one) << 1)
}

/// Queues fused all-reduce plus add and RMS norm, or declines.
pub(super) fn launch_sum_add_norm<D>(p: &mut P2p<D>, a: AddNorm) -> Result<bool, Error>
where
    D: Device + Launch<Kernel = <D as Device>::Kernel>,
{
    if !p.fused_norm
        || p.broken
        || a.weight == 0
        || a.ar_round_bf16
        || a.resid_bf16 != a.io_bf16
        || a.out_bf16 != a.io_bf16
        || a.save_bf16 != a.io_bf16
    {
        return Ok(false);
    }
    let Some(len) = a.rows.checked_mul(a.width) else {
        return Ok(false);
    };
    if a.rows == 0
        || a.width == 0
        || !matches!(a.wire, DType::F32 | DType::Bf16)
        || !a.width.is_multiple_of(4)
        || a.width > p.fused_max_width
    {
        return Ok(false);
    }
    let bytes = len * if a.io_bf16 { 2 } else { 4 };
    let overlaps = |ptr: u64| ptr < a.from + bytes as u64 && a.from < ptr + bytes as u64;
    if overlaps(a.out) || a.save.is_some_and(overlaps) {
        return Ok(false);
    }
    let kernel = fused_by_wire(&p.sum_norm_kernel, &p.sum_norm_bf16_kernel, a.wire).cloned();
    launch_fused_one(p, kernel, FUSED_ADD_NORM, len, a.io_bf16, a.wire, |args| {
        args.u64(a.from)
            .u64(a.resid)
            .u64(a.weight)
            .u64(a.out)
            .u64(a.save.unwrap_or(0))
            .u32(a.rows as u32)
            .u32(a.width as u32)
            .u32(a.eps.to_bits())
            .u32(norm_flags(a.w_bf16, a.plus_one));
    })
}

/// Queues the fused all-reduce + hyper-connection post-mix, or declines.
pub(super) fn launch_hc_post<D>(p: &mut P2p<D>, a: HcPostSum) -> Result<bool, Error>
where
    D: Device + Launch<Kernel = <D as Device>::Kernel>,
{
    if !p.fused_hc_post || p.broken || !hc_post_fusable(&a) {
        return Ok(false);
    }
    let Some(len) = a.rows.checked_mul(a.hidden) else {
        return Ok(false);
    };
    let kernel = fused_by_wire(&p.hc_post_kernel, &p.hc_post_bf16_kernel, a.wire).cloned();
    launch_fused_one(p, kernel, FUSED_HC_POST, len, a.io_bf16, a.wire, |args| {
        args.u64(a.from)
            .u64(a.hyper)
            .u64(a.inj)
            .u64(a.out)
            .u32(a.rows as u32)
            .u32(a.hc as u32)
            .u32(a.hidden as u32)
            .u32(u32::from(a.flags));
    })
}
