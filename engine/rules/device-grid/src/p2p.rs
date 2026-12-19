//! Direct GPU-to-GPU all-reduce over IPC and SM stores.

use std::time::{Duration, Instant};
use tessera_device::resident::{Error, Status, backend};
use tessera_device::{Options, flatten};
use tessera_engine_comm::{Error as CommError, Transport};
use tessera_gpukit::backend::{Backend as Gpu, OnGpu, dispatch};
use tessera_gpukit::device::{Device, DeviceBuffer, IpcHandle, cached_context};
use tessera_gpukit::launch::{KernelArgs, Launch};
use tessera_lower::Knobs;
use tessera_mem::DType;
use tessera_run::{AddNorm, HcPostSum, Sum};

mod fused;
#[cfg(test)]
mod fused_test;

pub use fused::sum_plan;
use fused::{FUSED_MAX_WIDTH, Peers};
pub(crate) use fused::{
    HC_POST_BF16_ENTRY, HC_POST_ENTRY, ONE_SHOT_MAX, SUM_NORM_BF16_ENTRY, SUM_NORM_ENTRY,
    VERIFY_ONE_SHOT_MAX, ack_offset, area_bytes, intel_sched, intel_source, resident_payload,
    resident_ranges, source,
};

const ENTRY: &str = "tessera_p2p_sum";
const GATHER_ENTRY: &str = "tessera_p2p_gather";
const GATHER_ROWS_ENTRY: &str = "tessera_p2p_gather_rows";
const GATHER_ROWS_BF16_ENTRY: &str = "tessera_p2p_gather_rows_bf16";
const GATHER_ROWS_FP16_ENTRY: &str = "tessera_p2p_gather_rows_fp16";
const GATHER_ROWS_FP8_ENTRY: &str = "tessera_p2p_gather_rows_fp8";
const BF16_ENTRY: &str = "tessera_p2p_sum_bf16";
const FP16_ENTRY: &str = "tessera_p2p_sum_fp16";
const FP8_ENTRY: &str = "tessera_p2p_sum_fp8";
const RS_ENTRY: &str = "tessera_p2p_rs";
const RS_BF16_ENTRY: &str = "tessera_p2p_rs_bf16";
const RS_FP16_ENTRY: &str = "tessera_p2p_rs_fp16";
const RS_FP8_ENTRY: &str = "tessera_p2p_rs_fp8";

/// Maximum ranks in one P2P group.
const MAX_RANKS: usize = 8;
/// Floats per chunk. Larger sums loop over chunks.
const MAX_FLOATS: usize = 4 << 20;
const H16_MAX_FLOATS: usize = (8 << 20) - 16;
const FP8_MAX_FLOATS: usize = 14 << 20;
pub(crate) const MAX_BYTES: usize = MAX_FLOATS * 4;

fn wire_chunk(wire: DType) -> usize {
    match wire {
        DType::Fp8 => FP8_MAX_FLOATS,
        DType::Bf16 | DType::F16 => H16_MAX_FLOATS,
        _ => MAX_FLOATS,
    }
}

/// Wire bytes sent per rank for `elems` in `wire`.
pub(crate) const fn wire_bytes(elems: usize, wire: DType) -> usize {
    match wire {
        DType::Fp8 => elems + elems.div_ceil(16) * 2,
        DType::Bf16 | DType::F16 => elems * 2,
        _ => elems * 4,
    }
}
/// Slot stride: max payload plus a fixed tail page.
pub(crate) const SLOT_BYTES: usize = MAX_BYTES + 4096;
/// Byte threshold switching from fan-out to pairwise rounds.
pub(crate) const CROSSOVER: usize = 24 << 10;
/// Byte threshold switching multi-rank sums to reduce-scatter and all-gather.
const SCATTER_CROSSOVER: usize = 256 << 10;

const BASE: u64 = 3;
const RING: usize = 4;
const CNT_STRIDE: usize = MAX_RANKS + 2;
const MAX_THREADS: u32 = 256;
/// Bit flag in `sched` selecting BF16 input and output buffers.
const SCHED_IO_BF16: u32 = 8;
/// Payload bytes where `Auto` leaves fan-out, then picks scatter.
pub(crate) const CROSS: [usize; 2] = [CROSSOVER, SCATTER_CROSSOVER];

tessera_lower::knob_table! {
    kernel "p2p_sum";
    threads = MAX_THREADS as usize, knob 32..=1024;
    grid, knob 1..=128, unset;
    collect_grid, knob 1..=128, unset;
    min_blocks, knob 1..=16, unset;
    crossover = CROSS[0], knob 0..=MAX_BYTES as u64;
    scatter_crossover = CROSS[1], knob 0..=MAX_BYTES as u64;
    intel_spins = INTEL_SPINS, knob 1..=usize::MAX as u64;
    one_shot_max_bytes = ONE_SHOT_MAX, knob 0..=MAX_BYTES as u64;
    one_shot_max_bytes = VERIFY_ONE_SHOT_MAX, chip "0xe223";
    resident = 1, knob 0..=1;
    sum_add_norm = 1, knob 0..=1;
    hc_post_sum = 1, knob 0..=1;
    fused_max_width = FUSED_MAX_WIDTH, knob 1..=MAX_BYTES as u64;
}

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
}

/// Chip-scoped knobs and one-shot cap. Protocols stay group-wide.
pub(crate) fn resolve_knobs(knobs: &Knobs, arch: &str) -> P2pKnobs {
    let scoped = crate::chip_knobs(knobs, arch);
    let local = Tune::of(&scoped);
    let group = Tune::of(knobs);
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
    }
}
pub(crate) fn resolved_grids(resolved: &P2pKnobs, units: u32) -> (u32, u32) {
    let units = units.max(1);
    let large_grid = resolved.grid.map_or(LARGE_GRID, |g| g as u32).min(units);
    let collect_grid = resolved
        .collect_grid
        .or(resolved.grid)
        .map_or((units / 2).clamp(LARGE_GRID, COLLECT_GRID_MAX), |g| {
            g as u32
        })
        .min(units);
    (large_grid, collect_grid)
}

pub(crate) const LARGE_GRID: u32 = 16;
const COLLECT_GRID_MAX: u32 = 64;
const COLLECT_GRID_BYTES: usize = 1 << 20;
/// Ranks may still load when the first sum starts.
const TIMEOUT: Duration = Duration::from_secs(120);
/// Default Intel spin budget per wait.
pub(crate) const INTEL_SPINS: usize = 5_000_000;

/// Kernel timeout units: Intel counts spins, others count timer ticks.
pub(crate) fn spin_limit(intel: bool, ticks: f64, spins: u64) -> u64 {
    if intel {
        spins
    } else {
        (TIMEOUT.as_secs_f64() * ticks) as u64
    }
}

/// Schedule choice for P2P transfers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Schedule {
    /// Fan-out, butterfly, or halving-doubling by payload size.
    #[default]
    Auto,
    /// Every rank writes all peers at once.
    Fanout,
    /// One peer per round: XOR for power-of-two ranks, shift otherwise.
    Rounds,
    /// Recursive doubling for power-of-two ranks, rounds otherwise.
    Butterfly,
    /// Reduce-scatter and all-gather for three or more ranks, fan-out otherwise.
    Scatter,
}

/// Picks `(sched_code, grid_blocks)` from payload and wire bytes.
pub(crate) const fn pick(
    bytes: usize,
    scatter_bytes: usize,
    ranks: u32,
    schedule: Schedule,
    cross: [usize; 2],
) -> (u32, u32) {
    let large = bytes >= cross[0];
    let huge = scatter_bytes >= cross[1];
    let pow2 = ranks.is_power_of_two();
    let sched = match schedule {
        Schedule::Fanout => 0,
        Schedule::Rounds => {
            if ranks > 2 {
                1
            } else {
                0
            }
        }
        Schedule::Butterfly => {
            if ranks >= 4 && pow2 {
                2
            } else if ranks > 2 {
                1
            } else {
                0
            }
        }
        Schedule::Scatter => {
            if ranks >= 3 {
                3
            } else {
                0
            }
        }
        Schedule::Auto => {
            if ranks >= 3 && (huge || (!pow2 && scatter_bytes >= cross[1] / 4)) {
                3
            } else if large && ranks >= 4 && pow2 {
                2
            } else if large && ranks > 2 {
                1
            } else {
                0
            }
        }
    };
    let grid = if large { LARGE_GRID } else { 1 };
    (sched, grid)
}

/// Direct P2P all-reduce over CUDA or HIP IPC.
pub struct P2p<D: Device> {
    ctx: D,
    kernel: D::Kernel,
    gather_kernel: D::Kernel,
    gather_rows_kernel: D::Kernel,
    gather_rows_bf16_kernel: D::Kernel,
    gather_rows_fp16_kernel: D::Kernel,
    gather_rows_fp8_kernel: D::Kernel,
    bf16_kernel: D::Kernel,
    fp16_kernel: D::Kernel,
    fp8_kernel: D::Kernel,
    rs_kernel: D::Kernel,
    rs_bf16_kernel: D::Kernel,
    rs_fp16_kernel: D::Kernel,
    rs_fp8_kernel: D::Kernel,
    /// Fused all-reduce consumers, absent when the backend lacks one.
    sum_norm_kernel: Option<D::Kernel>,
    sum_norm_bf16_kernel: Option<D::Kernel>,
    hc_post_kernel: Option<D::Kernel>,
    hc_post_bf16_kernel: Option<D::Kernel>,
    _peers: Peers<D>,
    _area: DeviceBuffer<D>,
    areas: DeviceBuffer<D>,
    counters: DeviceBuffer<D>,
    fault: DeviceBuffer<D>,
    seq: DeviceBuffer<D>,
    rank: u32,
    ranks: u32,
    threads: u32,
    large_grid: u32,
    collect_grid: u32,
    cross: [usize; 2],
    one_shot_max: usize,
    /// Whether the fused norm / hc-post consumers are enabled.
    fused_norm: bool,
    fused_hc_post: bool,
    /// Widest row the fused norm caches in registers.
    fused_max_width: usize,
    timeout_ticks: u64,
    schedule: Schedule,
    has_pdl: bool,
    pdl: bool,
    timed: bool,
    last: [u64; 2],
    /// Distinct sum paths already reported for this rank.
    seen_paths: u64,
    broken: bool,
}

/// How long drop waits for peers' final acks.
const DRAIN: Duration = Duration::from_secs(2);

impl<D: Device> Drop for P2p<D> {
    fn drop(&mut self) {
        let _ = self.ctx.finish();
        if self.broken {
            return;
        }
        let mut seq_raw = [0u8; 8];
        if self.seq.read_bytes(&mut seq_raw).is_err() {
            return;
        }
        let seq = u64::from_ne_bytes(seq_raw);
        if seq <= BASE {
            return;
        }
        let want = seq - 1;
        let stride = if D::BACKEND == Gpu::Intel { 8 } else { 1 };
        let ptr = self._area.device_ptr() + ack_offset(self.ranks) as u64;
        let mut raw = vec![0u8; self.ranks as usize * stride * 8];
        let start = Instant::now();
        while start.elapsed() < DRAIN {
            if self.ctx.download(ptr, &mut raw).is_err() {
                break;
            }
            let (chunks, _) = raw.as_chunks::<8>();
            let done = (0..self.ranks as usize)
                .all(|p| p == self.rank as usize || u64::from_ne_bytes(chunks[p * stride]) >= want);
            if done {
                break;
            }
            std::thread::sleep(Duration::from_micros(100));
        }
    }
}

fn bytes_of<T: Copy>(values: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), size_of_val(values)) }
}

impl<D> P2p<D>
where
    D: Device + Launch<Kernel = <D as Device>::Kernel>,
{
    /// Opens direct P2P on `ctx`, exchanging IPC handles over `boot`.
    pub fn on(ctx: &D, boot: &mut dyn Transport, knobs: &Knobs) -> Result<Self, Error> {
        let (rank, ranks) = (boot.rank(), boot.ranks());
        if ranks < 2 || ranks as usize > MAX_RANKS || rank >= ranks {
            let what = format!("p2p rank {rank} of {ranks} (supports 2..={MAX_RANKS})");
            return Err(Error::Comm(CommError::Fit(what)));
        }
        let resolved = resolve_knobs(knobs, &ctx.platform().arch);
        let limit = ctx.platform().limits.group_threads as u32;
        let threads = (limit.min(resolved.threads) & !31).max(32);
        let (large_grid, collect_grid) = resolved_grids(&resolved, ctx.platform().units as u32);
        let cross = resolved.cross;
        let (text, flags): (String, &[&str]) = if D::BACKEND == Gpu::Intel {
            (intel_source(), &["-cl-std=CL2.0"])
        } else {
            let options = Options::plain(backend::<D>()?);
            let min_blocks = resolved.min_blocks;
            let source = source();
            let flat = flatten("p2p.kernel", &source, &|_| None, &options)?.text;
            let text = match min_blocks {
                Some(mb) => {
                    format!("#define P2P_THREADS {threads}\n#define P2P_MIN_BLOCKS {mb}\n{flat}")
                }
                None => format!("#define P2P_THREADS {threads}\n{flat}"),
            };
            (text, &[])
        };
        let compile = |entry| {
            if flags.is_empty() {
                ctx.compile(&text, entry)
            } else {
                ctx.compile_with(&text, entry, flags)
            }
        };
        let kernel = compile(ENTRY)?;
        let gather_kernel = compile(GATHER_ENTRY)?;
        let gather_rows_kernel = compile(GATHER_ROWS_ENTRY)?;
        let gather_rows_bf16_kernel = compile(GATHER_ROWS_BF16_ENTRY)?;
        let gather_rows_fp16_kernel = compile(GATHER_ROWS_FP16_ENTRY)?;
        let gather_rows_fp8_kernel = compile(GATHER_ROWS_FP8_ENTRY)?;
        let bf16_kernel = compile(BF16_ENTRY)?;
        let fp16_kernel = compile(FP16_ENTRY)?;
        let fp8_kernel = compile(FP8_ENTRY)?;
        let rs_kernel = compile(RS_ENTRY)?;
        let rs_bf16_kernel = compile(RS_BF16_ENTRY)?;
        let rs_fp16_kernel = compile(RS_FP16_ENTRY)?;
        let rs_fp8_kernel = compile(RS_FP8_ENTRY)?;
        // Fused consumers are Intel-only and best effort.

        // A compile failure leaves the unfused path in place.
        let (sum_norm_kernel, sum_norm_bf16_kernel, hc_post_kernel, hc_post_bf16_kernel) =
            if D::BACKEND == Gpu::Intel {
                let best = |entry: &'static str| match compile(entry) {
                    Ok(kernel) => Some(kernel),
                    Err(e) => {
                        eprintln!("rank {rank}: p2p fused kernel {entry} unavailable: {e}");
                        None
                    }
                };
                (
                    best(SUM_NORM_ENTRY),
                    best(SUM_NORM_BF16_ENTRY),
                    best(HC_POST_ENTRY),
                    best(HC_POST_BF16_ENTRY),
                )
            } else {
                (None, None, None, None)
            };

        // Residency is Intel-only, like the fused consumers above.
        let resident = resolved.resident && D::BACKEND == Gpu::Intel;
        let page = ctx.resident_page(area_bytes(ranks));
        let payload = resident_payload(resolved.one_shot_max);
        // Page padding keeps every residency range aligned in bounds.
        let area = DeviceBuffer::alloc(ctx, area_bytes(ranks).next_multiple_of(page))?;
        area.zero()?;
        let ack_stride = if D::BACKEND == Gpu::Intel { 8 } else { 1 };
        let acks = vec![BASE - 1; ranks as usize * ack_stride];
        ctx.upload(
            area.device_ptr() + ack_offset(ranks) as u64,
            bytes_of(&acks),
        )?;
        ctx.finish()?;

        let exported = ctx.ipc_export(area.device_ptr());
        let mine: &[u8] = match &exported {
            Ok(h) => &h.0,
            Err(_) => &[],
        };
        let raw_handles = boot.exchange(mine)?;
        exported?;
        if raw_handles.len() != ranks as usize {
            return Err(Error::Comm(CommError::Fit("handle count mismatch".into())));
        }
        if let Some(p) = raw_handles.iter().position(|raw| raw.len() != 64) {
            return Err(Error::Comm(CommError::Fit(format!("rank {p} handle size"))));
        }
        let mut table = [0u64; MAX_RANKS];
        table[rank as usize] = area.device_ptr();
        let mut peers = Peers {
            ctx: ctx.clone(),
            opened: Vec::with_capacity(ranks as usize - 1),
            resident: Vec::new(),
        };
        let mut open_err: Option<Error> = None;
        let mut residency_err: Option<Error> = None;
        for (p, raw) in raw_handles.iter().enumerate() {
            if p == rank as usize {
                continue;
            }
            let bytes: [u8; 64] = raw.as_slice().try_into().expect("64-byte handle");
            match ctx.ipc_open(IpcHandle(bytes)) {
                Ok(ptr) => {
                    peers.opened.push(ptr);
                    table[p] = ptr;
                    // Best effort: residency must never fail the transport.
                    if resident && residency_err.is_none() {
                        for (off, len) in resident_ranges(ranks, payload, page) {
                            match ctx.make_resident(ptr + off as u64, len) {
                                Ok(()) => peers.resident.push((ptr + off as u64, len)),
                                Err(e) => {
                                    residency_err = Some(Error::Gpu(e));
                                    break;
                                }
                            }
                        }
                    }
                }
                Err(e) => {
                    open_err = Some(e.into());
                    break;
                }
            }
        }
        // Every rank reports open status so auto fallback stays synced.
        let verdicts = boot.exchange(&[u8::from(open_err.is_none())])?;
        if let Some(err) = open_err {
            return Err(err);
        }
        if verdicts.iter().any(|v| v.first().copied() != Some(1)) {
            return Err(Error::Comm(CommError::Fit("peer IPC open failed".into())));
        }
        if let Some(e) = residency_err {
            eprintln!("rank {rank}: peer residency unavailable, first-touch faults stay: {e}");
        }
        let areas = DeviceBuffer::alloc(ctx, size_of_val(&table))?;
        areas.write_bytes(bytes_of(&table))?;
        let counters_bytes =
            RING * CNT_STRIDE * size_of::<u32>() + RING * 2 * MAX_RANKS * size_of::<u64>();
        let counters = DeviceBuffer::alloc(ctx, counters_bytes)?;
        counters.zero()?;
        let fault = DeviceBuffer::alloc(ctx, size_of::<u32>())?;
        fault.zero()?;
        let seq = DeviceBuffer::alloc(ctx, size_of::<u64>() + crate::TIMING_BYTES)?;
        seq.zero()?;
        ctx.upload(seq.device_ptr(), &BASE.to_ne_bytes())?;
        let timeout_ticks = spin_limit(
            D::BACKEND == Gpu::Intel,
            ctx.ticks(),
            resolved.intel_spins as u64,
        );

        Ok(P2p {
            ctx: ctx.clone(),
            kernel,
            gather_kernel,
            gather_rows_kernel,
            gather_rows_bf16_kernel,
            gather_rows_fp16_kernel,
            gather_rows_fp8_kernel,
            bf16_kernel,
            fp16_kernel,
            fp8_kernel,
            rs_kernel,
            rs_bf16_kernel,
            rs_fp16_kernel,
            rs_fp8_kernel,
            sum_norm_kernel,
            sum_norm_bf16_kernel,
            hc_post_kernel,
            hc_post_bf16_kernel,
            _peers: peers,
            _area: area,
            areas,
            counters,
            fault,
            seq,
            rank,
            ranks,
            threads,
            large_grid,
            collect_grid,
            cross,
            one_shot_max: resolved.one_shot_max,
            fused_norm: resolved.sum_add_norm,
            fused_hc_post: resolved.hc_post_sum,
            fused_max_width: resolved.fused_max_width,
            timeout_ticks,
            schedule: Schedule::Auto,
            has_pdl: ctx.platform().limits.pdl,
            pdl: false,
            timed: false,
            last: [0; 2],
            seen_paths: 0,
            broken: false,
        })
    }

    /// Overrides the schedule for tests and benchmarks.
    #[cfg(any(feature = "cuda", feature = "rocm", feature = "intel"))]
    pub fn with_schedule(mut self, schedule: Schedule) -> Self {
        self.schedule = schedule;
        self
    }

    fn read_seq(&self) -> Result<u64, Error> {
        let mut raw = [0u8; 8];
        self.ctx.download(self.seq.device_ptr(), &mut raw)?;
        Ok(u64::from_ne_bytes(raw))
    }

    fn prepare(
        &self,
        bytes: usize,
        scatter_bytes: usize,
        from: u64,
        to: u64,
        large_grid: Option<u32>,
    ) -> Result<(u32, u32, KernelArgs), Error> {
        let (sched, grid) = self.plan_launch(bytes, scatter_bytes, large_grid)?;
        let mut args = KernelArgs::new();
        args.device_ptr(self.areas.device_ptr())
            .device_ptr(self.counters.device_ptr())
            .device_ptr(self.fault.device_ptr())
            .device_ptr(self.seq.device_ptr())
            .u64(from)
            .u64(to);
        Ok((sched, grid, args))
    }

    /// Picks `(sched, grid)` for one payload.
    fn plan_launch(
        &self,
        bytes: usize,
        scatter_bytes: usize,
        large_grid: Option<u32>,
    ) -> Result<(u32, u32), Error> {
        if self.broken {
            return Err(Error::Plan("an earlier p2p sum failed".into()));
        }
        let (mut sched, mut grid) =
            pick(bytes, scatter_bytes, self.ranks, self.schedule, self.cross);
        if D::BACKEND == Gpu::Intel {
            let auto = self.schedule == Schedule::Auto;
            (sched, grid) = intel_sched(auto, sched, grid, self.ranks, bytes, self.one_shot_max);
        }
        if grid > 1 {
            grid = large_grid.unwrap_or(grid);
            if self.ctx.active_lane() != 0 {
                let cap = (self.ctx.platform().units as u32 / 6).clamp(4, 16);
                grid = grid.min(cap);
            }
        }
        Ok((sched, grid))
    }

    fn finish_launch(
        &self,
        kernel: &<D as Device>::Kernel,
        sched: u32,
        grid: u32,
        mut args: KernelArgs,
    ) -> Result<(), Error> {
        args.u32(self.ranks)
            .u32(self.rank)
            .u32(sched)
            .u64(self.timeout_ticks);
        self.ctx.programmatic(self.pdl);
        Ok(self
            .ctx
            .launch(kernel, (grid, 1, 1), (self.threads, 1, 1), 0, &mut args)?)
    }

    fn launch_sum(
        &mut self,
        from: u64,
        to: u64,
        n: u32,
        wire: DType,
        bf16: bool,
    ) -> Result<(), Error> {
        let elems = n as usize;
        let elem_bytes = if bf16 { 2 } else { 4 };
        let wbytes = wire_bytes(elems, wire);
        let grid_hint = if self.ranks >= 3 && self.ranks != 4 && wbytes >= COLLECT_GRID_BYTES {
            self.collect_grid
        } else {
            self.large_grid
        };
        let (sched, grid, mut args) =
            self.prepare(elems * elem_bytes, wbytes, from, to, Some(grid_hint))?;
        let sched = if bf16 { sched | SCHED_IO_BF16 } else { sched };
        args.u32(n);
        fused::report_path(&mut self.seen_paths, self.rank, sched, bf16, wire, grid, n);
        let kernel = match wire {
            DType::Bf16 => &self.bf16_kernel,
            DType::F16 => &self.fp16_kernel,
            DType::Fp8 => &self.fp8_kernel,
            _ => &self.kernel,
        };
        self.finish_launch(kernel, sched, grid, args)
    }

    fn launch_gather(
        &mut self,
        from: u64,
        to: u64,
        shape: (u32, u32, u32, u32),
        bf16: bool,
    ) -> Result<(), Error> {
        let (part, total, rows, my_off) = shape;
        let elem_bytes = if bf16 { 2 } else { 4 };
        let part_bytes = part as usize * elem_bytes;
        let total_bytes = total as usize * elem_bytes;
        let grid_hint = if total_bytes >= COLLECT_GRID_BYTES {
            self.collect_grid
        } else {
            self.large_grid
        };
        let (sched, grid, mut args) =
            self.prepare(part_bytes, part_bytes, from, to, Some(grid_hint))?;
        let sched = if bf16 { sched | SCHED_IO_BF16 } else { sched };
        args.u32(part).u32(total).u32(rows).u32(my_off);
        self.finish_launch(&self.gather_kernel, sched, grid, args)
    }

    fn launch_rs(
        &mut self,
        from: u64,
        to: u64,
        slice: (u32, u32, u32),
        wire: DType,
        bf16: bool,
    ) -> Result<(), Error> {
        let (start, len, total) = slice;
        let even = len > 0
            && u64::from(start) == u64::from(self.rank) * u64::from(len)
            && u64::from(len) * u64::from(self.ranks) == u64::from(total);
        let elem_bytes = if bf16 { 2 } else { 4 };
        let bytes = if even { len as usize } else { total as usize } * elem_bytes;
        let grid_hint = if bytes >= COLLECT_GRID_BYTES {
            self.collect_grid
        } else {
            self.large_grid
        };
        let (sched, grid, mut args) = self.prepare(bytes, bytes, from, to, Some(grid_hint))?;
        let sched = if bf16 { sched | SCHED_IO_BF16 } else { sched };
        args.u32(start).u32(len).u32(total);
        let kernel = match wire {
            DType::Bf16 => &self.rs_bf16_kernel,
            DType::F16 => &self.rs_fp16_kernel,
            DType::Fp8 => &self.rs_fp8_kernel,
            _ => &self.rs_kernel,
        };
        self.finish_launch(kernel, sched, grid, args)
    }

    fn launch_gather_rows(
        &mut self,
        from: u64,
        to: u64,
        slice: (u32, u32, u32),
        bytes: usize,
        wire: DType,
        bf16: bool,
    ) -> Result<(), Error> {
        let (start, part, limit) = slice;
        let grid_hint = if bytes >= COLLECT_GRID_BYTES {
            self.collect_grid
        } else {
            self.large_grid
        };
        let (sched, grid, mut args) = self.prepare(bytes, bytes, from, to, Some(grid_hint))?;
        let sched = if bf16 { sched | SCHED_IO_BF16 } else { sched };
        args.u32(start).u32(part).u32(limit);
        let kernel = match wire {
            DType::Bf16 => &self.gather_rows_bf16_kernel,
            DType::F16 => &self.gather_rows_fp16_kernel,
            DType::Fp8 => &self.gather_rows_fp8_kernel,
            _ => &self.gather_rows_kernel,
        };
        self.finish_launch(kernel, sched, grid, args)
    }

    fn gather_typed(
        &mut self,
        from: u64,
        to: u64,
        shape: (usize, usize, usize, usize),
        bf16: bool,
    ) -> Result<bool, tessera_run::Error> {
        let (part, total, rows, my_off) = shape;
        self.check_alive()?;
        let max_cols = if bf16 { H16_MAX_FLOATS } else { MAX_FLOATS };
        let fits = rows > 0
            && part > 0
            && total > 0
            && part.is_multiple_of(rows)
            && total.is_multiple_of(rows)
            && total / rows <= max_cols
            && my_off <= total / rows - part / rows;
        if !fits {
            return Ok(false);
        }
        let (Ok(part), Ok(total), Ok(rows), Ok(my_off)) = (
            u32::try_from(part),
            u32::try_from(total),
            u32::try_from(rows),
            u32::try_from(my_off),
        ) else {
            return Ok(false);
        };
        self.launch_gather(from, to, (part, total, rows, my_off), bf16)
            .map_err(|e| tessera_run::Error::Sums(Box::new(e)))?;
        Ok(true)
    }

    fn check_alive(&self) -> Result<(), tessera_run::Error> {
        if self.broken {
            return Err(tessera_run::Error::Sums(Box::new(Error::Plan(
                "an earlier p2p sum failed".into(),
            ))));
        }
        Ok(())
    }

    fn check_wire(&self, wire: DType) -> Result<(), tessera_run::Error> {
        if !self.carries(wire) {
            return Err(tessera_run::Error::Wire(wire));
        }
        self.check_alive()
    }

    fn sum_typed(
        &mut self,
        from: u64,
        to: u64,
        len: usize,
        wire: DType,
        bf16: bool,
    ) -> Result<(), tessera_run::Error> {
        self.check_wire(wire)?;
        let n = u32::try_from(len).map_err(|_| tessera_run::Error::SumTooLong(len))?;
        if n == 0 {
            return Ok(());
        }
        self.launch_sum(from, to, n, wire, bf16)
            .map_err(|e| tessera_run::Error::Sums(Box::new(e)))
    }

    fn status(&mut self) -> Result<(), Error> {
        self.ctx.finish()?;
        let mut raw = [0u8; 4];
        self.fault.read_bytes(&mut raw)?;
        let code = u32::from_ne_bytes(raw);
        if code != 0 {
            self.broken = true;
            return Err(Error::Fault {
                code: Status(code),
                pool: 0,
                ordinal: self.read_seq().unwrap_or(BASE),
            });
        }
        Ok(())
    }
}

impl<D> Sum for P2p<D>
where
    D: Device + Launch<Kernel = <D as Device>::Kernel>,
{
    // Peer GPUs read each other over the host's PCIe.
    fn shares_bus(&self) -> bool {
        true
    }

    fn sum(
        &mut self,
        from: u64,
        to: u64,
        len: usize,
        wire: DType,
    ) -> Result<(), tessera_run::Error> {
        self.sum_typed(from, to, len, wire, false)
    }

    fn wire(&self) -> DType {
        DType::Bf16
    }

    fn sum_bf16(
        &mut self,
        from: u64,
        to: u64,
        len: usize,
        wire: DType,
    ) -> Result<bool, tessera_run::Error> {
        self.sum_typed(from, to, len, wire, true)?;
        Ok(true)
    }

    fn carries(&self, wire: DType) -> bool {
        matches!(wire, DType::F32 | DType::Bf16 | DType::F16 | DType::Fp8)
    }

    fn sum_add_norm(&mut self, args: AddNorm) -> Result<bool, tessera_run::Error> {
        if !self.carries(args.wire) {
            return Err(tessera_run::Error::Wire(args.wire));
        }
        fused::launch_sum_add_norm(self, args).map_err(|e| tessera_run::Error::Sums(Box::new(e)))
    }

    fn sum_hc_post(&mut self, args: HcPostSum) -> Result<bool, tessera_run::Error> {
        if !self.carries(args.wire) {
            return Err(tessera_run::Error::Wire(args.wire));
        }
        fused::launch_hc_post(self, args).map_err(|e| tessera_run::Error::Sums(Box::new(e)))
    }

    fn gather(
        &mut self,
        from: u64,
        to: u64,
        part: usize,
        total: usize,
        rows: usize,
    ) -> Result<bool, tessera_run::Error> {
        if rows == 0 || !part.is_multiple_of(rows) || part * self.ranks as usize != total {
            return Ok(false);
        }
        let my_off = self.rank as usize * (part / rows);
        self.gather_typed(from, to, (part, total, rows, my_off), false)
    }

    fn gather_parts(&mut self, op: tessera_run::GatherOp<'_>) -> Result<bool, tessera_run::Error> {
        let rank = self.rank as usize;
        if op.widths.len() != self.ranks as usize || op.widths[rank] * op.rows != op.part {
            return Ok(false);
        }
        let my_off: usize = op.widths[..rank].iter().sum();
        self.gather_typed(
            op.from,
            op.to,
            (op.part, op.total, op.rows, my_off),
            op.bf16,
        )
    }

    fn gather_bf16(
        &mut self,
        from: u64,
        to: u64,
        part: usize,
        total: usize,
        rows: usize,
    ) -> Result<bool, tessera_run::Error> {
        if rows == 0 || !part.is_multiple_of(rows) || part * self.ranks as usize != total {
            return Ok(false);
        }
        let my_off = self.rank as usize * (part / rows);
        self.gather_typed(from, to, (part, total, rows, my_off), true)
    }

    fn reduce_scatter(&mut self, op: tessera_run::SliceOp) -> Result<bool, tessera_run::Error> {
        self.check_wire(op.wire)?;
        if op.total == 0 {
            return Ok(true);
        }
        if op.start > op.total || op.len > op.total - op.start {
            return Ok(false);
        }
        let (Ok(start), Ok(len), Ok(total)) = (
            u32::try_from(op.start),
            u32::try_from(op.len),
            u32::try_from(op.total),
        ) else {
            return Ok(false);
        };
        self.launch_rs(op.from, op.to, (start, len, total), op.wire, op.bf16)
            .map_err(|e| tessera_run::Error::Sums(Box::new(e)))?;
        Ok(true)
    }

    fn gather_rows(&mut self, op: tessera_run::SliceOp) -> Result<bool, tessera_run::Error> {
        self.check_wire(op.wire)?;
        let (from, to, start, part, total, wire) =
            (op.from, op.to, op.start, op.len, op.total, op.wire);
        if total == 0 {
            return Ok(false);
        }
        let ranks = self.ranks as usize;
        let even = part > 0 && start == self.rank as usize * part && part * ranks == total;
        if !even && (total > wire_chunk(wire) || (part == 0 && start == 0)) {
            return Ok(false);
        }
        let limit = if even { part } else { 1 };
        let (Ok(start_u), Ok(part_u), Ok(limit_u)) = (
            u32::try_from(start),
            u32::try_from(part),
            u32::try_from(limit),
        ) else {
            return Ok(false);
        };
        let bytes = total * if op.bf16 { 2 } else { 4 };
        self.launch_gather_rows(from, to, (start_u, part_u, limit_u), bytes, wire, op.bf16)
            .map_err(|e| tessera_run::Error::Sums(Box::new(e)))?;
        Ok(true)
    }

    fn capturable(&self) -> bool {
        true
    }

    fn set_pdl(&mut self, on: bool) {
        self.pdl = on && self.has_pdl;
    }

    fn check(&mut self) -> Result<(), tessera_run::Error> {
        self.status()
            .map_err(|e| tessera_run::Error::Sums(Box::new(e)))
    }

    fn timing(&mut self, on: bool) {
        if self.timed != on {
            self.timed = on;
            crate::write_timed(&self.ctx, self.seq.device_ptr() + 8, on);
        }
    }

    fn spent(&mut self) -> Result<Option<[f64; 2]>, tessera_run::Error> {
        if !self.timed || D::BACKEND == Gpu::Intel {
            return Ok(None);
        }
        crate::read_ticks(&self.ctx, self.seq.device_ptr() + 16, &mut self.last)
            .map(Some)
            .map_err(|e| tessera_run::Error::Sums(Box::new(e)))
    }
}

struct Start<'a>(&'a mut dyn Transport, &'a Knobs);

impl OnGpu for Start<'_> {
    type Out = Result<Box<dyn Sum>, Error>;

    fn on<D: Device + Launch<Kernel = <D as Device>::Kernel>>(self) -> Self::Out {
        Ok(Box::new(P2p::on(cached_context::<D>()?, self.0, self.1)?))
    }
}

/// Direct P2P sums on the GPU `gpu` names.
pub fn open(
    gpu: Option<Gpu>,
    boot: &mut dyn Transport,
    knobs: &Knobs,
) -> Result<Box<dyn Sum>, Error> {
    let gpu = gpu.filter(|b| b.persistent() || *b == Gpu::Intel);
    dispatch(gpu, Start(boot, knobs))
        .unwrap_or_else(|_| Err(Error::Plan("p2p needs a CUDA, ROCm or Intel GPU".into())))
}
