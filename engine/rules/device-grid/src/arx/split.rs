//! Split-phase async one-shot ARX send and wait-reduce launchers.

use super::{
    Arx, LANES_SINGLE_BIT, THREADS, pipe_step, prefers_two_shot, send_fit, slot, sum_chunk,
    use_single_cta, use_single_lane, wire_bytes, wire_elems,
};
use tessera_device::resident::Error;
use tessera_engine_comm::ArxLink;
use tessera_gpukit::device::{Device, DeviceBuffer};
use tessera_gpukit::launch::{KernelArgs, Launch};
use tessera_mem::DType;
use tessera_run::{AddNorm, SplitSum, Sum};

const TWO_NORM_MAX_WIDTH: usize = 8192;
const ONE_PIECE_SLICE: usize = 256 << 10;
const TWO_NORM_PIECES: usize = 16;

fn compile_wired<D: Device>(ctx: &D, text: &str, base: &str) -> Result<[D::Kernel; 3], Error> {
    let k = |w: &str| ctx.compile(text, &format!("tessera_arx_{base}_{w}"));
    Ok([k("bf16")?, k("f32")?, k("fp8")?])
}

fn compile_pair<D: Device>(ctx: &D, text: &str, base: &str) -> Result<[[D::Kernel; 3]; 2], Error> {
    Ok([
        compile_wired(ctx, text, base)?,
        compile_wired(ctx, text, &format!("{base}_bf16io"))?,
    ])
}

/// Compiled one-shot, two-shot, and reduce-scatter fused add-norm ARX kernels.
pub(super) struct NormKernels<D: Device> {
    pub one: [[D::Kernel; 3]; 2],
    pub two: [[D::Kernel; 3]; 2],
    pub rs: [[D::Kernel; 3]; 2],
    pub scratch: Option<(DeviceBuffer<D>, usize)>,
    pub retired: Vec<DeviceBuffer<D>>,
}

impl<D: Device> NormKernels<D> {
    pub(super) fn compile(ctx: &D, text: &str) -> Result<Self, Error> {
        Ok(Self {
            one: compile_pair(ctx, text, "one_norm")?,
            two: compile_pair(ctx, text, "two_norm")?,
            rs: compile_pair(ctx, text, "rs_norm")?,
            scratch: None,
            retired: Vec::new(),
        })
    }
}

pub(crate) fn norm_flags(a: &AddNorm) -> u32 {
    u32::from(a.w_bf16)
        | (u32::from(a.resid_bf16) << 1)
        | (u32::from(a.out_bf16) << 2)
        | (u32::from(a.save_bf16) << 3)
        | (1 << 4)
        | (u32::from(a.ar_round_bf16) << 5)
        | (u32::from(a.plus_one) << 6)
}

/// True when `rows x width` fits two-shot add-norm.
pub(crate) fn can_two_norm(rows: usize, width: usize, wire: DType, ranks: usize) -> bool {
    let Some(len) = rows.checked_mul(width) else {
        return false;
    };
    if rows == 0
        || width == 0
        || width > TWO_NORM_MAX_WIDTH
        || !width.is_multiple_of(16)
        || !rows.is_multiple_of(ranks)
        || (wire == DType::Fp8 && !width.is_multiple_of(1024))
        || len > send_fit(wire, ranks)
    {
        return false;
    }
    let chunk_rows = rows / ranks;
    let slice = wire_bytes(wire, chunk_rows * width);
    slice <= ONE_PIECE_SLICE || chunk_rows.is_multiple_of(TWO_NORM_PIECES)
}

/// True when owned `rows x width` fits fused reduce-scatter add-norm.
pub(crate) fn can_rs_norm(rows: usize, width: usize, wire: DType, ranks: usize) -> bool {
    let Some(len) = rows.checked_mul(width) else {
        return false;
    };
    let Some(total) = len.checked_mul(ranks) else {
        return false;
    };
    if rows == 0
        || width == 0
        || ranks == 0
        || width > TWO_NORM_MAX_WIDTH
        || !width.is_multiple_of(16)
        || !matches!(wire, DType::F32 | DType::Bf16 | DType::Fp8)
        || total > send_fit(wire, ranks)
    {
        return false;
    }
    let slice = wire_bytes(wire, len);
    let single = slice <= ONE_PIECE_SLICE;
    let piece_rows = if single { rows } else { rows / TWO_NORM_PIECES };
    (single || rows.is_multiple_of(TWO_NORM_PIECES))
        && (wire != DType::Fp8 || (piece_rows * width).is_multiple_of(1024))
}

/// Compiled split-phase one-shot ARX send and wait-reduce kernels.
pub(super) struct SplitKernels<D: Device> {
    pub one_send: [D::Kernel; 3],
    pub one_send_bf16: [D::Kernel; 3],
    pub one_wait: [D::Kernel; 3],
    pub one_wait_bf16: [D::Kernel; 3],
    pub one_wait_norm: [D::Kernel; 3],
    pub one_wait_norm_bf16: [D::Kernel; 3],
}

impl<D: Device> SplitKernels<D> {
    pub(super) fn compile(ctx: &D, text: &str) -> Result<Self, Error> {
        let wired = |base: &str| -> Result<[D::Kernel; 3], Error> {
            let k = |w: &str| ctx.compile(text, &format!("tessera_arx_{base}_{w}"));
            Ok([k("bf16")?, k("f32")?, k("fp8")?])
        };
        Ok(Self {
            one_send: wired("one_send")?,
            one_send_bf16: wired("one_send_bf16io")?,
            one_wait: wired("one_wait")?,
            one_wait_bf16: wired("one_wait_bf16io")?,
            one_wait_norm: wired("one_wait_norm")?,
            one_wait_norm_bf16: wired("one_wait_norm_bf16io")?,
        })
    }
}

/// CTA grid size for one-shot fused add-norm.
pub(crate) fn one_norm_grid(wbytes: usize, single_cta_bytes: usize, rows: usize, cap: u32) -> u32 {
    if use_single_cta(wbytes, single_cta_bytes) {
        1
    } else {
        (rows as u32).clamp(1, cap)
    }
}

/// True when `len` on `wire` fits one-shot split sum.
pub(crate) fn can_split_sum(
    split_phase: bool,
    broken: bool,
    mesh: bool,
    ranks: usize,
    two_shot_bytes: usize,
    len: usize,
    wire: DType,
) -> bool {
    if !split_phase || broken || len == 0 || !matches!(wire, DType::F32 | DType::Bf16 | DType::Fp8)
    {
        return false;
    }
    let two_shot = mesh || ranks == 4;
    let (first, use_two) = sum_chunk(len, wire, ranks, two_shot, two_shot_bytes);
    !use_two && first == len && u32::try_from(len).is_ok()
}

impl<D> Arx<D>
where
    D: Device + Launch<Kernel = <D as Device>::Kernel>,
{
    fn is_direct_addr(&self, from: u64, bytes: usize, wire: DType, bf16: bool) -> bool {
        let identity = (bf16 && wire == DType::Bf16) || (!bf16 && wire == DType::F32);
        let db = self.mem.send + (2 * ArxLink::SEND_BYTES) as u64;
        let span = (ArxLink::DIRECT_SLOTS * ArxLink::DIRECT_SLOT_BYTES) as u64;
        let mask = (ArxLink::DIRECT_SLOT_BYTES - 1) as u64;
        self.direct_stage
            && identity
            && from >= db
            && from - db < span
            && ((from - db) & mask) == 0
            && bytes <= ArxLink::DIRECT_SLOT_BYTES
    }

    pub(super) fn supports_split(&self, len: usize, wire: DType) -> bool {
        self.split.is_some()
            && can_split_sum(
                self.split_phase,
                self.broken,
                self.mem.mesh,
                self.mem.ranks as usize,
                self.two_shot_bytes,
                len,
                wire,
            )
    }

    pub(super) fn launch_sum_send(&mut self, op: SplitSum) -> Result<bool, Error> {
        if !self.supports_split(op.len, op.wire) {
            return Ok(false);
        }
        let Some(sp) = self.split.as_ref() else {
            return Ok(false);
        };
        let elem_bytes = if op.bf16 { 2 } else { 4 };
        let total_bytes = op
            .len
            .checked_mul(elem_bytes)
            .ok_or_else(|| Error::Plan("arx split sum byte size overflow".into()))?;
        let n = u32::try_from(op.len).map_err(|_| Error::Plan("arx split sum too long".into()))?;
        let wbytes = wire_bytes(op.wire, op.len);
        let single = !self.direct_stage && use_single_lane(wbytes, self.single_lane_bytes);
        let lanes = if single {
            self.mem.lanes | LANES_SINGLE_BIT
        } else {
            self.mem.lanes
        };
        let direct = !single && self.is_direct_addr(op.from, total_bytes, op.wire, op.bf16);
        let cap = self
            .max_grid_cap
            .min((self.ctx.platform().units as u32).max(1));
        let grid = if direct || use_single_cta(wbytes, self.single_cta_bytes) {
            1
        } else {
            self.grid(n.div_ceil(pipe_step(op.wire)), cap)
        };
        let mut args = KernelArgs::new();
        args.u64(self.mem.send)
            .u64(self.mem.ctl)
            .device_ptr(self.state.device_ptr())
            .device_ptr(self.blocks.device_ptr())
            .u64(op.from)
            .u32(n)
            .u32(lanes);
        let kernel = if op.bf16 {
            &sp.one_send_bf16[slot(op.wire)]
        } else {
            &sp.one_send[slot(op.wire)]
        };
        self.ctx.programmatic(self.pdl);
        self.ctx
            .launch(kernel, (grid, 1, 1), (THREADS, 1, 1), 0, &mut args)?;
        Ok(true)
    }

    pub(super) fn launch_add_norm_inner(
        &mut self,
        a: AddNorm,
        wait_only: bool,
    ) -> Result<bool, Error> {
        let Some(len) = a.rows.checked_mul(a.width) else {
            return Ok(false);
        };
        let wbytes = wire_bytes(a.wire, len);
        let max_elems = match a.wire {
            DType::Fp8 => wire_elems(a.wire, ArxLink::SLOT_BYTES - 4096),
            _ => wire_elems(a.wire, ArxLink::SLOT_BYTES),
        };
        let ranks = self.mem.ranks as usize;
        let can_two = self.mem.mesh || ranks == 4;
        let want_two = can_two && prefers_two_shot(len, a.wire, ranks, self.two_shot_bytes);
        let use_two = want_two && !wait_only && can_two_norm(a.rows, a.width, a.wire, ranks);
        let fits = !self.broken
            && a.rows > 0
            && a.width > 0
            && a.width.is_multiple_of(16)
            && u32::try_from(len).is_ok()
            && (use_two || (!want_two && len <= max_elems));
        if !fits {
            return Ok(false);
        }
        let io = usize::from(a.io_bf16);
        let kernel = match (use_two, wait_only, a.io_bf16) {
            (true, _, _) => &self.norm.two[io][slot(a.wire)],
            (false, false, _) => &self.norm.one[io][slot(a.wire)],
            (false, true, true) => match self.split.as_ref() {
                Some(sp) => &sp.one_wait_norm_bf16[slot(a.wire)],
                None => return Ok(false),
            },
            (false, true, false) => match self.split.as_ref() {
                Some(sp) => &sp.one_wait_norm[slot(a.wire)],
                None => return Ok(false),
            },
        };
        let single =
            !use_two && !self.direct_stage && use_single_lane(wbytes, self.single_lane_bytes);
        let lanes = if single {
            self.mem.lanes | LANES_SINGLE_BIT
        } else {
            self.mem.lanes
        };
        let mut args = self.base_args();
        args.u64(a.from)
            .u64(a.resid)
            .u64(a.weight)
            .u64(a.out)
            .u64(a.save.unwrap_or(0))
            .u32(a.rows as u32)
            .u32(a.width as u32)
            .u32(a.eps.to_bits())
            .u32(norm_flags(&a));
        self.finish_args_with(&mut args, lanes);
        let grid = if use_two {
            self.grid((len as u32).div_ceil(pipe_step(a.wire)), self.max_grid_cap)
        } else {
            let cap = (self.ctx.platform().units as u32).max(1);
            let want = one_norm_grid(wbytes, self.single_cta_bytes, a.rows, cap);
            self.grid(want, cap)
        };
        self.ctx.programmatic(self.pdl);
        self.ctx
            .launch(kernel, (grid, 1, 1), (THREADS, 1, 1), 0, &mut args)?;
        Ok(true)
    }

    pub(super) fn launch_sum_wait(&mut self, op: SplitSum) -> Result<bool, Error> {
        if !self.supports_split(op.len, op.wire) {
            return Ok(false);
        }
        self.launch_sum_dispatch(op, false, true)?;
        Ok(true)
    }

    pub(super) fn prep_rs_scratch_inner(&mut self, bytes: usize) -> Result<(), Error> {
        if !self.mem.mesh || self.broken || bytes == 0 {
            return Ok(());
        }
        if self.norm.scratch.as_ref().is_some_and(|(_, n)| *n >= bytes) {
            return Ok(());
        }
        let buf = DeviceBuffer::alloc(&self.ctx, bytes)?;
        if let Some((old, _)) = self.norm.scratch.replace((buf, bytes)) {
            self.norm.retired.push(old);
        }
        Ok(())
    }

    pub(super) fn rs_scratch_ptr(&self, bytes: usize) -> Option<u64> {
        if !self.mem.mesh || self.broken || bytes == 0 {
            return None;
        }
        self.norm
            .scratch
            .as_ref()
            .filter(|(_, n)| *n >= bytes)
            .map(|(b, _)| b.device_ptr())
    }

    pub(super) fn reclaim_scratch_inner(&mut self) -> Result<(), Error> {
        if !self.norm.retired.is_empty() {
            self.ctx.finish()?;
            self.norm.retired.clear();
        }
        Ok(())
    }

    pub(super) fn supports_rs_norm(&self, rows: usize, width: usize, wire: DType) -> bool {
        !self.broken
            && self.mem.mesh
            && self.carries(wire)
            && rows
                .checked_mul(width)
                .is_some_and(|len| u32::try_from(len).is_ok())
            && can_rs_norm(rows, width, wire, self.mem.ranks as usize)
    }

    pub(super) fn launch_rs_add_norm(&mut self, a: AddNorm) -> Result<bool, Error> {
        if (a.from & 15) != 0 || !self.supports_rs_norm(a.rows, a.width, a.wire) {
            return Ok(false);
        }
        let kernel = &self.norm.rs[usize::from(a.io_bf16)][slot(a.wire)];
        let mut args = self.base_args();
        args.u64(a.from)
            .u64(a.resid)
            .u64(a.weight)
            .u64(a.out)
            .u64(a.save.unwrap_or(0))
            .u32(a.rows as u32)
            .u32(a.width as u32)
            .u32(a.eps.to_bits())
            .u32(norm_flags(&a));
        self.finish_args_with(&mut args, self.mem.lanes);
        let elems = (a.rows * a.width * self.mem.ranks as usize) as u32;
        let grid = self.grid(elems.div_ceil(pipe_step(a.wire)), self.max_grid_cap);
        self.ctx.programmatic(self.pdl);
        self.ctx
            .launch(kernel, (grid, 1, 1), (THREADS, 1, 1), 0, &mut args)?;
        Ok(true)
    }

    pub(super) fn launch_wait_norm(&mut self, a: AddNorm) -> Result<bool, Error> {
        if !self.split_phase || self.split.is_none() {
            return Ok(false);
        }
        self.launch_add_norm_inner(a, true)
    }
}
