//! On-device KV row shift, delta-RoPE, and batched compaction DMA.

use super::{Runner, device_buf};
use crate::{Grid, pause_grid};
use tessera_gpukit::device::{Device, DeviceBuffer, cached_source};
use tessera_gpukit::launch::{KernelArgs, Launch, launch_grid};
use tessera_gpukit::{Error as GpuError, backend::Backend};
use tessera_mem::{Backing, DType};
use tessera_run::{Error, KvBulkOp, KvShiftOp, held::Held};
const SOURCE: &str = include_str!("shift.cu");
const THREADS: u32 = 256;

/// Cached GPU shift kernels and reusable scratch buffers.
pub(super) struct KvShifter<D: Device> {
    gather: D::Kernel,
    scatter: D::Kernel,
    meta: Option<DeviceBuffer<D>>,
    scratch: Option<DeviceBuffer<D>>,
}

impl<D: Device + Launch<Kernel = <D as Device>::Kernel>> KvShifter<D> {
    fn open() -> Result<Self, GpuError> {
        Ok(Self {
            gather: cached_source::<D>(SOURCE, "kv_shift_gather")?,
            scatter: cached_source::<D>(SOURCE, "kv_shift_scatter")?,
            meta: None,
            scratch: None,
        })
    }

    fn ensure(
        ctx: &D,
        slot: &mut Option<DeviceBuffer<D>>,
        need: usize,
        sum: &mut Grid<'_>,
    ) -> Result<u64, Error> {
        if slot.as_ref().is_none_or(|b| b.size() < need.max(16)) {
            pause_grid(sum)?;
            ctx.finish()?;
            *slot = Some(DeviceBuffer::alloc(ctx, need.max(16).next_power_of_two())?);
        }
        Ok(slot.as_ref().expect("allocated").device_ptr())
    }

    fn run(
        &mut self,
        ctx: &D,
        held: &Held,
        ops: &[KvShiftOp<'_>],
        mut sum: Grid<'_>,
    ) -> Result<bool, Error> {
        let (mut meta, mut offs, mut max_sc) = (Vec::new(), Vec::with_capacity(ops.len()), 0usize);
        let push = |m: &mut Vec<u8>, s: &[u32]| {
            let at = m.len();
            s.iter().for_each(|x| m.extend_from_slice(&x.to_ne_bytes()));
            at
        };
        for &(slot, dtype, dims, sincos, src_rows, dst_rows) in ops {
            let [width, _, head_dim, _, rw, rt, _] = dims;
            let (n, rope, sc_n) = (src_rows.len(), rw > 0 && rt > 0, 2 * rt as usize);
            let Some(dt) = [DType::F32, DType::Bf16, DType::F16, DType::Fp8]
                .iter()
                .position(|&d| d == dtype)
                .map(|i| i as u32)
            else {
                return Ok(false);
            };
            let buf = device_buf::<D>(held.get(slot));
            let (rb, span) = (width as usize * dtype.bytes(), held.span(slot));
            let bad_row = |&r: &u32| (r as usize + 1).checked_mul(rb).is_none_or(|e| e > span);
            if n != dst_rows.len()
                || (rope && (head_dim == 0 || sincos.len() < sc_n))
                || src_rows.iter().chain(dst_rows).any(bad_row)
                || slot
                    .start()
                    .checked_add(span)
                    .is_none_or(|e| e > buf.bytes())
            {
                return Ok(false);
            }
            let (so, do_, co) = (
                push(&mut meta, src_rows),
                push(&mut meta, dst_rows),
                meta.len(),
            );
            if rope {
                sincos[..sc_n]
                    .iter()
                    .for_each(|v| meta.extend_from_slice(&v.to_ne_bytes()));
            }
            offs.push((buf.device_ptr() + slot.start() as u64, dt, rb, so, do_, co));
            max_sc = max_sc.max(n * rb);
        }
        if max_sc == 0 {
            return Ok(true);
        }
        let mp = Self::ensure(ctx, &mut self.meta, meta.len(), &mut sum)?;
        let sp = Self::ensure(ctx, &mut self.scratch, max_sc, &mut sum)?;
        self.meta.as_ref().expect("meta").write_bytes(&meta)?;
        for (&(_, _, dims, _, src_rows, _), (base, dt, rb, so, do_, co)) in ops.iter().zip(offs) {
            if src_rows.is_empty() {
                continue;
            }
            let [width, _, head_dim, ro, rw, rt, adj] = dims;
            let rb_u32 = u32::try_from(rb).map_err(|_| Error::Sizing)?;
            let mut ga = KernelArgs::new();
            ga.device_ptr(base)
                .device_ptr(sp)
                .device_ptr(mp + so as u64)
                .device_ptr(mp + co as u64);
            for v in [width, dt, head_dim, ro, rw, rt, adj] {
                ga.bytes(&v.to_ne_bytes());
            }
            launch_grid(ctx, &self.gather, src_rows.len(), 1, THREADS, 0, &mut ga)?;
            let mut sa = KernelArgs::new();
            sa.device_ptr(sp)
                .device_ptr(base)
                .device_ptr(mp + do_ as u64)
                .bytes(&rb_u32.to_ne_bytes());
            launch_grid(ctx, &self.scatter, src_rows.len(), 1, THREADS, 0, &mut sa)?;
        }
        Ok(true)
    }
}

impl<D: Device + Launch<Kernel = <D as Device>::Kernel>> Runner<D> {
    pub(crate) fn run_kv_bulk(
        &mut self,
        op: KvBulkOp<'_, '_>,
        mut sum: Grid<'_>,
    ) -> Result<bool, Error> {
        self.check_ready()?;
        let can = matches!(D::BACKEND, Backend::Cuda | Backend::Rocm) && !self.ctx.capturing();
        let (held, io) = (&mut self.base.held, &self.io_stage);
        match op {
            KvBulkOp::ProbeShift => Ok(can && !matches!(self.kv_shift, Some(None))),
            KvBulkOp::Download(s) => io.borrow_mut().download_spans(held, s, sum),
            KvBulkOp::Upload(s) => {
                let ok = io.borrow_mut().upload_spans(held, s, sum)?;
                if ok {
                    s.iter().for_each(|&(sl, _, _)| held.mark_slot_written(sl));
                    self.fence.mark(self.ctx, self.ctx.note_queued());
                }
                Ok(ok)
            }
            KvBulkOp::Shift([]) => Ok(true),
            KvBulkOp::Shift(_) if !can => Ok(false),
            KvBulkOp::Shift(ops) => {
                if io.borrow().has_pending() {
                    io.borrow_mut().drain()?;
                }
                if self.kv_shift.is_none() {
                    pause_grid(&mut sum)?;
                    self.kv_shift = Some(
                        KvShifter::open()
                            .inspect_err(|e| eprintln!("tessera: kv shift on host: {e}"))
                            .ok(),
                    );
                }
                let Some(sh) = self.kv_shift.as_mut().and_then(|s| s.as_mut()) else {
                    return Ok(false);
                };
                let ok = sh.run(self.ctx, held, ops, sum)?;
                if ok {
                    ops.iter().for_each(|o| held.mark_slot_written(o.0));
                    self.fence.mark(self.ctx, self.ctx.note_queued());
                }
                Ok(ok)
            }
        }
    }
}
