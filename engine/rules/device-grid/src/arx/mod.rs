//! Dual-root RoCE all-reduce over pinned memory and a host proxy.

use std::time::Duration;
use tessera_device::resident::{Error, backend, persistent};
use tessera_device::{Options, flatten};
use tessera_engine_comm::{ArxLink, ArxMem};
use tessera_gpukit::backend::{Backend as Gpu, OnGpu};
use tessera_gpukit::device::{Device, DeviceBuffer, cached_context};
use tessera_gpukit::launch::{KernelArgs, Launch};
use tessera_lower::Knobs;
use tessera_mem::DType;
use tessera_run::{AddNorm, DirectStage, GatherOp, SliceOp, SplitSum, Sum};

mod split;
use split::{NormKernels, SplitKernels};

const KERNEL: &str = include_str!("arx.cu");
const SPLIT_KERNEL: &str = include_str!("arx_split.cu");
const SELF_COPY: &str = include_str!("self_copy.cuh");
const WIRE: &str = include_str!("arx_wire.cuh");
const SPLIT: &str = include_str!("split.cuh");

/// Returns the ARX kernel source and its included headers.
#[cfg(feature = "cuda")]
pub fn source() -> (&'static str, &'static str, &'static str, &'static str) {
    (KERNEL, SELF_COPY, WIRE, SPLIT)
}

/// Returns the split-phase ARX CUDA source.
#[cfg(feature = "cuda")]
pub fn split_source() -> &'static str {
    SPLIT_KERNEL
}
const THREADS: u32 = 256;
/// Byte threshold switching from one-shot to two-shot RS/AG.
pub(crate) const TWO_SHOT_BYTES: usize = 512 << 10;
/// Single-lane inline-tail threshold for small one-shot collectives.
pub(crate) const SINGLE_LANE_BYTES: usize = 128 << 10;
/// Multi-rail single-lane threshold when peers do not divide lanes evenly.
pub(crate) const MULTI_LANE_BYTES: usize = 16 << 10;
/// Two-rank multi-rail single-lane threshold.
pub(crate) const TWO_RANK_BYTES: usize = 32 << 10;
/// Single-CTA threshold for tiny one-shot sums.
pub(crate) const SINGLE_CTA_BYTES: usize = 32 << 10;
/// Maximum ranks supported by arx kernels.
const MAX_RANKS: usize = 8;
/// Flag bit in `lanes` arg selecting single-lane small-message send.
const LANES_SINGLE_BIT: u32 = 1 << 16;
/// Flag bit padding uneven gather sends for ring relay.
const LANES_RING_BIT: u32 = 1 << 17;
/// Wire-byte threshold switching gather_rows to 8-piece pipelining.
pub(crate) const PIPE_GATHER_BYTES: usize = 1 << 20;
/// Ranks may still load when the first sum starts.
const TIMEOUT: Duration = Duration::from_secs(300);

tessera_lower::knob_table! {
    kernel "arx_sum";
    max_grid, knob 1..=256, dynamic;
    gather_max_grid, knob 1..=256, dynamic;
    two_shot_bytes, knob 0..=128 << 20, dynamic;
    single_lane_bytes, knob 0..=128 << 20, dynamic;
    multi_lane_bytes = MULTI_LANE_BYTES, knob 0..=128 << 20;
    two_rank_bytes = TWO_RANK_BYTES, knob 0..=128 << 20;
    single_cta_bytes = SINGLE_CTA_BYTES, knob 0..=128 << 20;
    pipe_gather_bytes = PIPE_GATHER_BYTES, knob 0..=128 << 20;
    direct_stage, knob 0..=1, dynamic;
    split_phase = 1, knob 0..=1;
    min_blocks, knob 1..=16, unset;
}

/// Rank-local launch knobs and group-wide wire protocol thresholds.
pub(crate) struct ArxKnobs {
    pub min_blocks: Option<usize>,
    pub max_grid_cap: u32,
    pub gather_max_grid: u32,
    pub single_cta_bytes: usize,
    pub two_shot_bytes: usize,
    pub single_lane_bytes: usize,
    pub pipe_gather_bytes: usize,
    pub direct_stage: bool,
    pub split_phase: bool,
}

/// Default two-shot threshold scaled by cross-rank bandwidth savings.
pub(crate) fn default_two_shot(ranks: usize) -> usize {
    if ranks <= 4 {
        return TWO_SHOT_BYTES;
    }
    let num = TWO_SHOT_BYTES * 3 * ranks;
    let den = 2 * (ranks - 1) * (ranks - 2);
    (num / den) & !((64 << 10) - 1)
}

/// Default single-lane threshold accounting for multi-rail peer balance.
pub(crate) fn default_single_lane(
    ranks: usize,
    lanes: usize,
    (multi, two): (usize, usize),
) -> usize {
    if lanes <= 1 || ranks < 2 || (ranks - 1).is_multiple_of(lanes) {
        return SINGLE_LANE_BYTES;
    }
    if ranks == 2 { two } else { multi }
}

/// Resolves local launch knobs by `chip`, protocol thresholds group-wide.
pub(crate) fn resolve_knobs(
    knobs: &Knobs,
    arch: &str,
    default_grid: u32,
    ranks: usize,
    lanes: usize,
) -> ArxKnobs {
    let scoped = crate::chip_knobs(knobs, arch);
    let local = Tune::of(&scoped);
    let group = Tune::of(knobs);
    let sl = (group.multi_lane_bytes(), group.two_rank_bytes());
    ArxKnobs {
        min_blocks: local.min_blocks(),
        max_grid_cap: local.max_grid(|| default_grid as usize) as u32,
        gather_max_grid: local.gather_max_grid(|| default_grid as usize) as u32,
        single_cta_bytes: local.single_cta_bytes(),
        two_shot_bytes: group.two_shot_bytes(|| default_two_shot(ranks)),
        single_lane_bytes: group.single_lane_bytes(|| default_single_lane(ranks, lanes, sl)),
        pipe_gather_bytes: group.pipe_gather_bytes(),
        direct_stage: group.direct_stage(|| 0) != 0,
        split_phase: group.split_phase() != 0,
    }
}

/// Index of `wire` in a bf16, f32, fp8 kernel array.
fn slot(wire: DType) -> usize {
    match wire {
        DType::Bf16 => 0,
        DType::Fp8 => 2,
        _ => 1,
    }
}

/// Elements one pipelined block moves on `wire`.
fn pipe_step(wire: DType) -> u32 {
    if wire == DType::Fp8 {
        THREADS * 16
    } else {
        THREADS * 8
    }
}

/// Element alignment a pipelined part needs on `wire`.
fn pipe_align(wire: DType) -> usize {
    if wire == DType::Fp8 { 1024 } else { 8 }
}

/// Bytes `elems` floats take on `wire`.
fn wire_bytes(wire: DType, elems: usize) -> usize {
    match wire {
        DType::Fp8 => (elems / 1024) * 1152 + (elems % 1024) * 4,
        DType::Bf16 => elems * 2,
        _ => elems * 4,
    }
}

/// Whole floats that `bytes` hold on `wire`.
fn wire_elems(wire: DType, bytes: usize) -> usize {
    match wire {
        DType::Fp8 => (bytes / 1152) * 1024,
        DType::Bf16 => bytes / 2,
        _ => bytes / 4,
    }
}

/// Floats that fit one send buffer and `ranks` slots.
pub(super) fn send_fit(wire: DType, ranks: usize) -> usize {
    wire_elems(wire, ArxLink::SEND_BYTES).min(wire_elems(wire, ArxLink::SLOT_BYTES) * ranks)
}

/// True when `dst` overlaps ahead of `src`.
pub(crate) fn forward_overlap(src: u64, dst: u64, len: u64) -> bool {
    src < dst && dst - src < len
}

/// Whether `rem` elements prefer two-shot over one-shot.
pub(crate) fn prefers_two_shot(
    rem: usize,
    wire: DType,
    ranks: usize,
    two_shot_bytes: usize,
) -> bool {
    let align = match wire {
        DType::Fp8 => ranks * 1024,
        _ => ranks * 8,
    };
    let one_max = match wire {
        DType::Fp8 => wire_elems(wire, ArxLink::SLOT_BYTES - 4096),
        _ => wire_elems(wire, ArxLink::SLOT_BYTES),
    };
    let body = (rem / align) * align;
    if body == 0 {
        return false;
    }
    if rem > one_max {
        return true;
    }
    let cutoff = if rem.is_multiple_of(align) {
        two_shot_bytes
    } else {
        two_shot_bytes.saturating_mul(2)
    };
    wire_bytes(wire, body) > cutoff
}

/// Computes `(step_elems, use_two_shot)` for the next `launch_sum` chunk.
pub(crate) fn sum_chunk(
    rem: usize,
    wire: DType,
    ranks: usize,
    two_shot: bool,
    two_shot_bytes: usize,
) -> (usize, bool) {
    let align = match wire {
        DType::Fp8 => ranks * 1024,
        _ => ranks * 8,
    };
    let one_max = match wire {
        DType::Fp8 => wire_elems(wire, ArxLink::SLOT_BYTES - 4096),
        _ => wire_elems(wire, ArxLink::SLOT_BYTES),
    };
    if !two_shot {
        return (rem.min(one_max), false);
    }
    let two_max = (send_fit(wire, ranks) / align) * align;
    let span = rem.min(two_max);
    let body = (span / align) * align;
    let use_two = body > 0 && prefers_two_shot(span, wire, ranks, two_shot_bytes);
    let step = if use_two { body } else { rem.min(one_max) };
    (step, use_two)
}

/// Whether one-shot traffic uses the single-lane inline-tail path.
pub(crate) fn use_single_lane(bytes: usize, single_lane_bytes: usize) -> bool {
    let fits = bytes
        .checked_next_multiple_of(8)
        .and_then(|tail| tail.checked_add(8))
        .is_some_and(|total| total <= ArxLink::SLOT_BYTES);
    fits && bytes <= single_lane_bytes
}

/// Whether one-shot traffic fits in a single CTA.
pub(super) fn use_single_cta(bytes: usize, single_cta_bytes: usize) -> bool {
    bytes <= single_cta_bytes
}

/// Whether `gather_rows` switches to 8-piece pipelining for `elems` on `wire`.
pub(crate) fn use_pipe_gather(wire: DType, elems: usize, pipe_gather_bytes: usize) -> bool {
    wire_bytes(wire, elems) > pipe_gather_bytes
}

/// GPU-side arx kernels paired with a host RDMA proxy link.
pub struct Arx<D: Device> {
    ctx: D,
    link: ArxLink,
    mem: ArxMem,
    one: [D::Kernel; 3],
    one_bf16: [D::Kernel; 3],
    norm: NormKernels<D>,
    two: [D::Kernel; 3],
    two_bf16: [D::Kernel; 3],
    rs: [D::Kernel; 3],
    rs_bf16: [D::Kernel; 3],
    gr: [D::Kernel; 3],
    gr_bf16: [D::Kernel; 3],
    gr1: [D::Kernel; 3],
    gr1_bf16: [D::Kernel; 3],
    allgather: D::Kernel,
    allgather_bf16: D::Kernel,
    allgather_uneven: D::Kernel,
    allgather_uneven_bf16: D::Kernel,
    move_fwd: D::Kernel,
    split: Option<SplitKernels<D>>,
    state: DeviceBuffer<D>,
    blocks: DeviceBuffer<D>,
    max_grid_cap: u32,
    gather_max_grid: u32,
    two_shot_bytes: usize,
    single_lane_bytes: usize,
    single_cta_bytes: usize,
    pipe_gather_bytes: usize,
    direct_stage: bool,
    split_phase: bool,
    timeout_ticks: u64,
    has_pdl: bool,
    pdl: bool,
    timed: bool,
    last: [u64; 2],
    broken: bool,
}

impl<D: Device> Drop for Arx<D> {
    fn drop(&mut self) {
        let _ = self.ctx.finish();
    }
}

impl<D> Arx<D>
where
    D: Device + Launch<Kernel = <D as Device>::Kernel>,
{
    /// Compiles arx kernels on `ctx` over `link`.
    pub fn on(ctx: &D, link: ArxLink, knobs: &Knobs) -> Result<Self, Error> {
        let options = Options {
            backend: backend::<D>()?,
            remote_kv: false,
            marks: false,
        };
        let includes = |name: &str| match name {
            "self_copy.cuh" => Some(SELF_COPY.to_string()),
            "arx_wire.cuh" => Some(WIRE.to_string()),
            "split.cuh" => Some(SPLIT.to_string()),
            _ => None,
        };
        let mut text = flatten("arx.cu", KERNEL, &includes, &options)?.text;
        let mem = link.mem();
        let ring_rs = !mem.mesh && mem.ranks == 4;
        let default_grid = (ctx.platform().units as u32).clamp(16, 48);
        let resolved = resolve_knobs(
            knobs,
            &ctx.platform().arch,
            default_grid,
            mem.ranks as usize,
            mem.lanes as usize,
        );
        let mb_str = resolved.min_blocks.map(|v| v.to_string());
        let mut defs: Vec<(&str, &str)> = Vec::new();
        if let Some(v) = mb_str.as_deref() {
            defs.push(("ARX_MIN_BLOCKS", v));
        }
        if ring_rs {
            defs.push(("ARX_RING_RS", "1"));
        }
        let mut prefix = String::new();
        if !defs.is_empty() {
            prefix = tessera_lower::define_prefix(defs).expect("valid cuda define");
            text.insert_str(0, &prefix);
        }
        let direct_stage =
            resolved.direct_stage && (mem.ranks as usize).saturating_mul(mem.lanes as usize) <= 128;
        let wired = |base: &str| -> Result<[<D as Device>::Kernel; 3], Error> {
            let k = |w: &str| ctx.compile(&text, &format!("tessera_arx_{base}_{w}"));
            Ok([k("bf16")?, k("f32")?, k("fp8")?])
        };
        let one = wired("one")?;
        let one_bf16 = wired("one_bf16io")?;
        let norm = NormKernels::compile(ctx, &text)?;
        let two = wired("two")?;
        let two_bf16 = wired("two_bf16io")?;
        let rs = wired("rs")?;
        let rs_bf16 = wired("rs_bf16io")?;
        let gr = wired("gr")?;
        let gr_bf16 = wired("gr_bf16io")?;
        let gr1 = wired("gr1")?;
        let gr1_bf16 = wired("gr1_bf16io")?;
        let allgather = ctx.compile(&text, "tessera_arx_allgather")?;
        let allgather_bf16 = ctx.compile(&text, "tessera_arx_allgather_bf16io")?;
        let allgather_uneven = ctx.compile(&text, "tessera_arx_allgather_uneven")?;
        let allgather_uneven_bf16 = ctx.compile(&text, "tessera_arx_allgather_uneven_bf16io")?;
        let move_fwd = ctx.compile(&text, "tessera_arx_move_fwd")?;
        let split = if resolved.split_phase {
            let mut split_text = flatten("arx_split.cu", SPLIT_KERNEL, &includes, &options)?.text;
            if !prefix.is_empty() {
                split_text = format!("{prefix}{split_text}");
            }
            Some(SplitKernels::compile(ctx, &split_text)?)
        } else {
            None
        };
        let state = DeviceBuffer::alloc(ctx, 64 + crate::TIMING_BYTES)?;
        let blocks = DeviceBuffer::alloc(ctx, 256)?;
        state.zero()?;
        blocks.zero()?;
        ctx.finish()?;
        let timeout_ticks = (TIMEOUT.as_secs_f64() * ctx.ticks()) as u64;
        Ok(Self {
            ctx: ctx.clone(),
            link,
            mem,
            one,
            one_bf16,
            norm,
            two,
            two_bf16,
            rs,
            rs_bf16,
            gr,
            gr_bf16,
            gr1,
            gr1_bf16,
            allgather,
            allgather_bf16,
            allgather_uneven,
            allgather_uneven_bf16,
            move_fwd,
            split,
            state,
            blocks,
            max_grid_cap: resolved.max_grid_cap,
            gather_max_grid: resolved.gather_max_grid,
            two_shot_bytes: resolved.two_shot_bytes,
            single_lane_bytes: resolved.single_lane_bytes,
            single_cta_bytes: resolved.single_cta_bytes,
            pipe_gather_bytes: resolved.pipe_gather_bytes,
            direct_stage,
            split_phase: resolved.split_phase,
            timeout_ticks,
            has_pdl: ctx.platform().limits.pdl,
            pdl: false,
            timed: false,
            last: [0; 2],
            broken: false,
        })
    }

    fn base_args(&self) -> KernelArgs {
        let mut args = KernelArgs::new();
        args.u64(self.mem.send)
            .u64(self.mem.recv)
            .u64(self.mem.flag)
            .u64(self.mem.ctl)
            .device_ptr(self.state.device_ptr())
            .device_ptr(self.blocks.device_ptr());
        args
    }

    fn finish_args_with(&self, args: &mut KernelArgs, lanes: u32) {
        args.u32(self.mem.rank)
            .u32(self.mem.ranks)
            .u32(lanes)
            .u64(self.timeout_ticks);
    }

    fn grid(&self, blocks: u32, full: u32) -> u32 {
        let cap = if self.ctx.active_lane() != 0 {
            (self.ctx.platform().units as u32 / 6).clamp(4, 8)
        } else {
            full
        };
        blocks.clamp(1, cap)
    }

    pub(super) fn launch_sum_dispatch(
        &mut self,
        op: SplitSum,
        two: bool,
        wait_only: bool,
    ) -> Result<(), Error> {
        let n = u32::try_from(op.len).map_err(|_| Error::Plan("arx sum too long".into()))?;
        let mut args = self.base_args();
        args.u64(op.from).u64(op.to).u32(n);
        let wbytes = wire_bytes(op.wire, op.len);
        let single = !self.direct_stage && !two && use_single_lane(wbytes, self.single_lane_bytes);
        let lanes = if single {
            self.mem.lanes | LANES_SINGLE_BIT
        } else {
            self.mem.lanes
        };
        self.finish_args_with(&mut args, lanes);
        let units = (self.ctx.platform().units as u32).max(1);
        let cap = if wait_only {
            self.max_grid_cap.min(units)
        } else {
            self.max_grid_cap
        };
        let grid = if !two && use_single_cta(wbytes, self.single_cta_bytes) {
            1
        } else {
            self.grid(n.div_ceil(pipe_step(op.wire)), cap)
        };
        let kernel = match (wait_only, two, op.bf16) {
            (false, true, true) => &self.two_bf16[slot(op.wire)],
            (false, true, false) => &self.two[slot(op.wire)],
            (false, false, true) => &self.one_bf16[slot(op.wire)],
            (false, false, false) => &self.one[slot(op.wire)],
            (true, false, true) => {
                &self.split.as_ref().expect("split enabled").one_wait_bf16[slot(op.wire)]
            }
            (true, false, false) => {
                &self.split.as_ref().expect("split enabled").one_wait[slot(op.wire)]
            }
            (true, true, _) => return Err(Error::Plan("two-shot split wait unsupported".into())),
        };
        self.ctx.programmatic(self.pdl);
        Ok(self
            .ctx
            .launch(kernel, (grid, 1, 1), (THREADS, 1, 1), 0, &mut args)?)
    }

    fn launch_move_fwd(&mut self, src: u64, dst: u64, bytes: u64) -> Result<(), Error> {
        let mut args = KernelArgs::new();
        args.u64(src).u64(dst).u64(bytes);
        self.ctx.programmatic(self.pdl);
        Ok(self
            .ctx
            .launch(&self.move_fwd, (1, 1, 1), (THREADS, 1, 1), 0, &mut args)?)
    }

    fn launch_sum(
        &mut self,
        from: u64,
        to: u64,
        len: usize,
        wire: DType,
        bf16: bool,
    ) -> Result<(), Error> {
        let ranks = self.mem.ranks as usize;
        let two_shot = self.mem.mesh || ranks == 4;
        let elem_bytes = if bf16 { 2 } else { 4 };
        let total_bytes = len
            .checked_mul(elem_bytes)
            .ok_or_else(|| Error::Plan("arx sum byte size overflow".into()))?;
        let first = sum_chunk(len, wire, ranks, two_shot, self.two_shot_bytes);
        let src_base = if first.0 < len && forward_overlap(from, to, total_bytes as u64) {
            self.launch_move_fwd(from, to, total_bytes as u64)?;
            to
        } else {
            from
        };
        let mut off = 0usize;
        while off < len {
            let (step, use_two) = if off == 0 {
                first
            } else {
                sum_chunk(len - off, wire, ranks, two_shot, self.two_shot_bytes)
            };
            let off_b = (off * elem_bytes) as u64;
            let chunk = SplitSum {
                from: src_base + off_b,
                to: to + off_b,
                len: step,
                wire,
                bf16,
            };
            self.launch_sum_dispatch(chunk, use_two, false)?;
            off += step;
        }
        Ok(())
    }

    fn launch_gather(
        &mut self,
        from: u64,
        to: u64,
        part: usize,
        total: usize,
        rows: usize,
        bf16: bool,
    ) -> Result<bool, Error> {
        let ranks = self.mem.ranks as usize;
        if self.broken || rows == 0 || part == 0 || !part.is_multiple_of(rows) {
            return Ok(false);
        }
        if part * ranks != total {
            return Ok(false);
        }
        let width = part / rows;
        let cols = total / rows;
        let elem_bytes = if bf16 { 2 } else { 4 };
        if width * elem_bytes > ArxLink::SLOT_BYTES {
            return Ok(false);
        }
        let step_rows = (ArxLink::SLOT_BYTES / elem_bytes / width).max(1);
        let mut r0 = 0usize;
        while r0 < rows {
            let r_cnt = (rows - r0).min(step_rows);
            let f = from + (r0 * width * elem_bytes) as u64;
            let t = to + (r0 * cols * elem_bytes) as u64;
            let bytes = r_cnt * width * elem_bytes;
            let single = use_single_lane(bytes, self.single_lane_bytes);
            let lanes = if single {
                self.mem.lanes | LANES_SINGLE_BIT
            } else {
                self.mem.lanes
            };
            let mut args = self.base_args();
            args.u64(f).u64(t).u32(r_cnt as u32).u32(width as u32);
            self.finish_args_with(&mut args, lanes);
            let vec_w = if bf16 { 8 } else { 4 };
            let grid = if use_single_cta(bytes, self.single_cta_bytes) {
                1
            } else {
                self.grid(
                    (r_cnt * cols).div_ceil((THREADS * vec_w) as usize) as u32,
                    self.gather_max_grid,
                )
            };
            let kernel = if bf16 {
                &self.allgather_bf16
            } else {
                &self.allgather
            };
            self.ctx.programmatic(self.pdl);
            self.ctx
                .launch(kernel, (grid, 1, 1), (THREADS, 1, 1), 0, &mut args)?;
            r0 += r_cnt;
        }
        Ok(true)
    }

    fn launch_gather_parts(&mut self, op: GatherOp<'_>) -> Result<bool, Error> {
        let GatherOp {
            from,
            to,
            part,
            total,
            widths,
            rows,
            bf16,
        } = op;
        let ranks = self.mem.ranks as usize;
        let me = self.mem.rank as usize;
        if self.broken
            || rows == 0
            || widths.len() != ranks
            || !(2..=MAX_RANKS).contains(&ranks)
            || widths.iter().any(|&w| w == 0 || u32::try_from(w).is_err())
        {
            return Ok(false);
        }
        let my_width = widths[me];
        let Some(cols) = widths.iter().try_fold(0usize, |a, &w| a.checked_add(w)) else {
            return Ok(false);
        };
        if my_width.checked_mul(rows) != Some(part) || cols.checked_mul(rows) != Some(total) {
            return Ok(false);
        }
        if widths.iter().all(|&w| w == my_width) {
            return self.launch_gather(from, to, part, total, rows, bf16);
        }
        let max_width = *widths.iter().max().unwrap_or(&0);
        let elem_bytes = if bf16 { 2 } else { 4 };
        if max_width
            .checked_mul(elem_bytes)
            .is_none_or(|b| b > ArxLink::SLOT_BYTES)
        {
            return Ok(false);
        }
        let step_rows = (ArxLink::SLOT_BYTES / elem_bytes / max_width).max(1);
        let mut packed = [0u64; 4];
        for (r, &w) in widths.iter().enumerate() {
            packed[r / 2] |= (w as u64) << ((r % 2) * 32);
        }
        let ring_bit = if self.mem.mesh { 0 } else { LANES_RING_BIT };
        let (vec_w, mut rem) = (if bf16 { 8 } else { 4 }, rows);
        let kernel = if bf16 {
            &self.allgather_uneven_bf16
        } else {
            &self.allgather_uneven
        };
        while rem > 0 {
            let r_cnt = rem.min(step_rows);
            let r0 = rem - r_cnt;
            let f = from + (r0 * my_width * elem_bytes) as u64;
            let t = to + (r0 * cols * elem_bytes) as u64;
            let max_bytes = r_cnt * max_width * elem_bytes;
            // Ring uneven gathers pad sends beyond peer tail.
            let single = self.mem.mesh && use_single_lane(max_bytes, self.single_lane_bytes);
            let lanes = self.mem.lanes | ring_bit | if single { LANES_SINGLE_BIT } else { 0 };
            let mut args = self.base_args();
            args.u64(f).u64(t).u32(r_cnt as u32);
            for p in packed {
                args.u64(p);
            }
            self.finish_args_with(&mut args, lanes);
            let grid = if use_single_cta(max_bytes, self.single_cta_bytes) {
                1
            } else {
                self.grid(
                    (r_cnt * cols).div_ceil((THREADS * vec_w) as usize) as u32,
                    self.gather_max_grid,
                )
            };
            self.ctx.programmatic(self.pdl);
            self.ctx
                .launch(kernel, (grid, 1, 1), (THREADS, 1, 1), 0, &mut args)?;
            rem = r0;
        }
        Ok(true)
    }

    fn launch_rs(&mut self, op: SliceOp) -> Result<bool, Error> {
        let (from, to, start, len, total, wire, local_bf16) =
            (op.from, op.to, op.start, op.len, op.total, op.wire, op.bf16);
        let ranks = self.mem.ranks as usize;
        let part_align = pipe_align(wire);
        let aligned = (from & 15) == 0 && (to & 15) == 0;
        let fits = !self.broken
            && (self.mem.mesh || ranks == 4)
            && aligned
            && len > 0
            && start == self.mem.rank as usize * len
            && len * ranks == total
            && len.is_multiple_of(part_align);
        if !fits {
            return Ok(false);
        }
        let Ok(len_u32) = u32::try_from(len) else {
            return Ok(false);
        };
        let max_part = ((send_fit(wire, ranks) / ranks) / part_align) * part_align;
        let Ok(max_part_u32) = u32::try_from(max_part) else {
            return Ok(false);
        };
        if max_part == 0 {
            return Ok(false);
        }
        let mut args = self.base_args();
        args.u64(from).u64(to).u32(len_u32).u32(max_part_u32);
        self.finish_args_with(&mut args, self.mem.lanes);
        let elems = (len.min(max_part) * ranks) as u32;
        let grid = self.grid(elems.div_ceil(pipe_step(wire)), self.max_grid_cap);
        let kernel = if local_bf16 {
            &self.rs_bf16[slot(wire)]
        } else {
            &self.rs[slot(wire)]
        };
        self.ctx.programmatic(self.pdl);
        self.ctx
            .launch(kernel, (grid, 1, 1), (THREADS, 1, 1), 0, &mut args)?;
        Ok(true)
    }

    fn launch_gather_rows(&mut self, op: SliceOp) -> Result<bool, Error> {
        let (from, to, start, part, total, wire, local_bf16) =
            (op.from, op.to, op.start, op.len, op.total, op.wire, op.bf16);
        let ranks = self.mem.ranks as usize;
        if self.broken
            || part == 0
            || start != self.mem.rank as usize * part
            || part * ranks != total
        {
            return Ok(false);
        }
        let Ok(part_stride) = u32::try_from(part) else {
            return Ok(false);
        };
        let part_align = pipe_align(wire);
        let aligned = (from & 15) == 0 && (to & 15) == 0;
        let pipelined = (self.mem.mesh || ranks == 4)
            && aligned
            && part.is_multiple_of(part_align)
            && use_pipe_gather(wire, total, self.pipe_gather_bytes);
        let max_part = match (pipelined, wire) {
            (true, _) => (wire_elems(wire, ArxLink::SLOT_BYTES) / part_align) * part_align,
            (false, DType::Fp8) => wire_elems(wire, ArxLink::SLOT_BYTES - 4096),
            (false, _) => wire_elems(wire, ArxLink::SLOT_BYTES),
        };
        let elem_bytes = if local_bf16 { 2usize } else { 4usize };
        let mut off = 0usize;
        while off < part {
            let n = (part - off).min(max_part);
            let off_bytes = (off * elem_bytes) as u64;
            let use_pipe = pipelined
                && n.is_multiple_of(part_align)
                && use_pipe_gather(wire, n * ranks, self.pipe_gather_bytes);
            let wbytes = wire_bytes(wire, n);
            let single = !use_pipe && use_single_lane(wbytes, self.single_lane_bytes);
            let lanes = if single {
                self.mem.lanes | LANES_SINGLE_BIT
            } else {
                self.mem.lanes
            };
            let mut args = self.base_args();
            args.u64(from + off_bytes)
                .u64(to + off_bytes)
                .u32(part_stride)
                .u32(n as u32);
            self.finish_args_with(&mut args, lanes);
            let elems = (n * ranks) as u32;
            let grid = match (use_pipe, use_single_cta(wbytes, self.single_cta_bytes)) {
                (true, _) => self.grid(elems.div_ceil(pipe_step(wire)), self.max_grid_cap),
                (false, true) => 1,
                (false, false) => self.grid(elems.div_ceil(pipe_step(wire)), self.gather_max_grid),
            };
            let kernel = match (use_pipe, local_bf16) {
                (true, true) => &self.gr_bf16[slot(wire)],
                (true, false) => &self.gr[slot(wire)],
                (false, true) => &self.gr1_bf16[slot(wire)],
                (false, false) => &self.gr1[slot(wire)],
            };
            self.ctx.programmatic(self.pdl);
            self.ctx
                .launch(kernel, (grid, 1, 1), (THREADS, 1, 1), 0, &mut args)?;
            off += n;
        }
        Ok(true)
    }

    fn check_wire(&self, wire: DType) -> Result<(), tessera_run::Error> {
        self.carries(wire)
            .then_some(())
            .ok_or(tessera_run::Error::Wire(wire))
    }
}

impl<D> Sum for Arx<D>
where
    D: Device + Launch<Kernel = <D as Device>::Kernel>,
{
    fn capturable(&self) -> bool {
        true
    }

    fn wire(&self) -> DType {
        DType::Bf16
    }

    fn carries(&self, wire: DType) -> bool {
        matches!(wire, DType::F32 | DType::Bf16 | DType::Fp8)
    }

    fn check(&mut self) -> Result<(), tessera_run::Error> {
        if let Err(e) = self.link.check() {
            self.broken = true;
            return Err(tessera_run::Error::Sums(Box::new(Error::Comm(e))));
        }
        Ok(())
    }

    fn timing(&mut self, on: bool) {
        if self.timed != on {
            self.timed = on;
            crate::write_timed(&self.ctx, self.state.device_ptr() + 32, on);
        }
    }

    fn set_pdl(&mut self, on: bool) {
        self.pdl = on && self.has_pdl;
    }

    fn spent(&mut self) -> Result<Option<[f64; 2]>, tessera_run::Error> {
        if !self.timed {
            return Ok(None);
        }
        crate::read_ticks(&self.ctx, self.state.device_ptr() + 40, &mut self.last)
            .map(Some)
            .map_err(|e| tessera_run::Error::Sums(Box::new(e)))
    }

    fn sum(
        &mut self,
        from: u64,
        to: u64,
        len: usize,
        wire: DType,
    ) -> Result<(), tessera_run::Error> {
        self.check_wire(wire)?;
        if self.broken {
            return Err(tessera_run::Error::Sums(Box::new(Error::Plan(
                "an earlier arx sum failed".into(),
            ))));
        }
        if len == 0 {
            return Ok(());
        }
        arx_err(self.launch_sum(from, to, len, wire, false))
    }

    fn sum_bf16(
        &mut self,
        from: u64,
        to: u64,
        len: usize,
        wire: DType,
    ) -> Result<bool, tessera_run::Error> {
        self.check_wire(wire)?;
        if self.broken {
            return Err(tessera_run::Error::Sums(Box::new(Error::Plan(
                "an earlier arx sum failed".into(),
            ))));
        }
        if len == 0 {
            return Ok(true);
        }
        arx_err(self.launch_sum(from, to, len, wire, true))?;
        Ok(true)
    }

    fn gather(
        &mut self,
        from: u64,
        to: u64,
        part: usize,
        total: usize,
        rows: usize,
    ) -> Result<bool, tessera_run::Error> {
        arx_err(self.launch_gather(from, to, part, total, rows, false))
    }

    fn gather_rows(&mut self, op: SliceOp) -> Result<bool, tessera_run::Error> {
        self.check_wire(op.wire)?;
        arx_err(self.launch_gather_rows(op))
    }

    fn gather_bf16(
        &mut self,
        from: u64,
        to: u64,
        part: usize,
        total: usize,
        rows: usize,
    ) -> Result<bool, tessera_run::Error> {
        arx_err(self.launch_gather(from, to, part, total, rows, true))
    }

    fn gather_parts(&mut self, op: GatherOp<'_>) -> Result<bool, tessera_run::Error> {
        arx_err(self.launch_gather_parts(op))
    }

    fn reduce_scatter(&mut self, op: SliceOp) -> Result<bool, tessera_run::Error> {
        self.check_wire(op.wire)?;
        arx_err(self.launch_rs(op))
    }

    fn sum_add_norm(&mut self, args: AddNorm) -> Result<bool, tessera_run::Error> {
        self.check_wire(args.wire)?;
        arx_err(self.launch_add_norm_inner(args, false))
    }

    fn reduce_scatter_add_norm(&mut self, args: AddNorm) -> Result<bool, tessera_run::Error> {
        self.check_wire(args.wire)?;
        arx_err(self.launch_rs_add_norm(args))
    }

    fn supports_rs_add_norm(&self, rows: usize, width: usize, wire: DType) -> bool {
        self.supports_rs_norm(rows, width, wire)
    }

    fn prep_rs_scratch(&mut self, bytes: usize) -> Result<(), tessera_run::Error> {
        arx_err(self.prep_rs_scratch_inner(bytes))
    }
    fn rs_scratch(&self, bytes: usize) -> Option<u64> {
        self.rs_scratch_ptr(bytes)
    }
    fn reclaim_scratch(&mut self) -> Result<(), tessera_run::Error> {
        arx_err(self.reclaim_scratch_inner())
    }
    fn supports_split_sum(&self, len: usize, wire: DType, _bf16: bool) -> bool {
        self.supports_split(len, wire)
    }
    fn sum_send(&mut self, op: SplitSum) -> Result<bool, tessera_run::Error> {
        self.check_wire(op.wire)?;
        arx_err(self.launch_sum_send(op))
    }
    fn sum_wait(&mut self, op: SplitSum) -> Result<bool, tessera_run::Error> {
        self.check_wire(op.wire)?;
        arx_err(self.launch_sum_wait(op))
    }

    fn sum_wait_add_norm(&mut self, args: AddNorm) -> Result<bool, tessera_run::Error> {
        self.check_wire(args.wire)?;
        arx_err(self.launch_wait_norm(args))
    }

    fn direct_stage(&self, bytes: usize, wire: DType, bf16: bool) -> Option<DirectStage> {
        let identity = (bf16 && wire == DType::Bf16) || (!bf16 && wire == DType::F32);
        let max_bytes = self.two_shot_bytes.min(ArxLink::DIRECT_SLOT_BYTES);
        if !self.direct_stage || self.broken || !identity || bytes == 0 || bytes > max_bytes {
            return None;
        }
        Some(DirectStage {
            base: self.mem.send + (2 * ArxLink::SEND_BYTES) as u64,
            stride: ArxLink::DIRECT_SLOT_BYTES as u64,
            slots: ArxLink::DIRECT_SLOTS,
            max_bytes,
        })
    }
}

fn arx_err<T>(res: Result<T, Error>) -> Result<T, tessera_run::Error> {
    res.map_err(|e| tessera_run::Error::Sums(Box::new(e)))
}

struct Start<'a>(ArxLink, &'a Knobs);

impl OnGpu for Start<'_> {
    type Out = Result<Box<dyn Sum>, Error>;

    fn on<D: Device + Launch<Kernel = <D as Device>::Kernel>>(self) -> Self::Out {
        Ok(Box::new(Arx::on(cached_context::<D>()?, self.0, self.1)?))
    }
}

/// Opens arx sums over `link` on the GPU `gpu` names.
pub fn open(gpu: Option<Gpu>, link: ArxLink, knobs: &Knobs) -> Result<Box<dyn Sum>, Error> {
    persistent(gpu, Start(link, knobs))
}

#[cfg(test)]
mod mod_test;
#[cfg(test)]
mod split_test;
