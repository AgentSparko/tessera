//! Exact screened device sampling and verify over split INT4 bounds.

use super::{DeviceSampler, Param};
use tessera_gpukit::Error;
use tessera_gpukit::backend::Backend;
use tessera_gpukit::device::{Device, DeviceBuffer, cached_source};
use tessera_gpukit::launch::{KernelArgs, Launch, launch_grid};
use tessera_mem::Backing;
use tessera_run::{Drawn, NO_DRAFT, SampleRow, VerifyRow};

const SOURCE: &str = include_str!("screened.cu");
const THREADS: u32 = 256;
const TILE: usize = 256;
const WARPS: usize = 8;
const CAP: usize = 65_536;
const MAX_REQ: usize = 32;
const SCR_PARAM: usize = 32;

/// Device pointers and geometry of one `cuda_dh_screen_ab` launch.
#[derive(Clone, Copy, Debug)]
pub struct ScreenedHead {
    pub w_bf16_ptr: u64,
    pub ab_ptr: u64,
    pub plan_rows: usize,
    pub vocab: usize,
    pub k: usize,
    pub tiles: usize,
}

/// Cached kernels and scratch buffers for exact screened sampling.
pub(super) struct Screened<D: Device> {
    seed: D::Kernel,
    rescore: D::Kernel,
    finish: D::Kernel,
    fallback: D::Kernel,
    params: DeviceBuffer<D>,
    modes: DeviceBuffer<D>,
    thresh: DeviceBuffer<D>,
    counts: DeviceBuffer<D>,
    overflow: DeviceBuffer<D>,
    cand_id: Option<DeviceBuffer<D>>,
    cand_val: Option<DeviceBuffer<D>>,
    tile_pairs: Option<DeviceBuffer<D>>,
    out: DeviceBuffer<D>,
    fb_logits: Option<DeviceBuffer<D>>,
}

impl<D: Device + Launch<Kernel = <D as Device>::Kernel>> Screened<D> {
    fn open(ctx: &D) -> Result<Self, Error> {
        let io = |n| DeviceSampler::<D>::alloc_io(ctx, n);
        Ok(Self {
            seed: cached_source::<D>(SOURCE, "screen_seed")?,
            rescore: cached_source::<D>(SOURCE, "screen_rescore")?,
            finish: cached_source::<D>(SOURCE, "screen_finish")?,
            fallback: cached_source::<D>(SOURCE, "screen_fallback_row")?,
            params: io(MAX_REQ * SCR_PARAM)?,
            modes: DeviceBuffer::alloc(ctx, MAX_REQ * 4)?,
            thresh: DeviceBuffer::alloc(ctx, MAX_REQ * 4)?,
            counts: DeviceBuffer::alloc(ctx, MAX_REQ * 4)?,
            overflow: io(MAX_REQ * 4)?,
            cand_id: None,
            cand_val: None,
            tile_pairs: None,
            out: io(MAX_REQ * size_of::<Drawn>())?,
            fb_logits: None,
        })
    }

    fn reserve(
        &mut self,
        ctx: &D,
        n_req: usize,
        vocab: usize,
        tiles: usize,
        with_fb: bool,
    ) -> Result<(), Error> {
        let cap = vocab.min(CAP);
        let cbytes = (n_req * cap * 4).max(4);
        let need_cand = self.cand_id.as_ref().is_none_or(|b| b.size() < cbytes)
            || self.cand_val.as_ref().is_none_or(|b| b.size() < cbytes);
        let new_id = if need_cand {
            Some(DeviceBuffer::alloc(ctx, cbytes)?)
        } else {
            None
        };
        let new_val = if need_cand {
            Some(DeviceBuffer::alloc(ctx, cbytes)?)
        } else {
            None
        };
        let tbytes = (n_req * tiles * 8).max(8);
        let new_tiles = if self.tile_pairs.as_ref().is_none_or(|b| b.size() < tbytes) {
            Some(DeviceBuffer::alloc(ctx, tbytes)?)
        } else {
            None
        };
        let fbytes = (vocab * 4).max(4);
        let new_fb = if with_fb && self.fb_logits.as_ref().is_none_or(|b| b.size() < fbytes) {
            Some(DeviceBuffer::alloc(ctx, fbytes)?)
        } else {
            None
        };
        if let (Some(id), Some(val)) = (new_id, new_val) {
            self.cand_id = Some(id);
            self.cand_val = Some(val);
        }
        if let Some(tp) = new_tiles {
            self.tile_pairs = Some(tp);
        }
        if let Some(fb) = new_fb {
            self.fb_logits = Some(fb);
        }
        Ok(())
    }

    fn ensure_fb(&mut self, ctx: &D, vocab: usize) -> Result<u64, Error> {
        let bytes = (vocab * 4).max(4);
        if self.fb_logits.as_ref().is_none_or(|b| b.size() < bytes) {
            self.fb_logits = Some(DeviceBuffer::alloc(ctx, bytes)?);
        }
        Ok(self.fb_logits.as_ref().expect("allocated").device_ptr())
    }
}

fn pack_params(rows: &[VerifyRow]) -> Vec<u8> {
    let mut out = Vec::with_capacity(rows.len() * SCR_PARAM);
    for r in rows {
        Param::of(&r.sample).put(&mut out);
        out.extend(r.draft.to_ne_bytes());
        out.extend(r.row.to_ne_bytes());
        out.extend(0u32.to_ne_bytes());
    }
    out
}

fn unpack_drawn(raw: &[u8]) -> Vec<Drawn> {
    let at = |c: &[u8], i: usize| u64::from_le_bytes(c[i..i + 8].try_into().expect("8 bytes"));
    raw.chunks(size_of::<Drawn>())
        .map(|c| {
            Drawn::new(
                u32::from_le_bytes([c[16], c[17], c[18], c[19]]),
                at(c, 0),
                at(c, 8),
            )
        })
        .collect()
}

fn write_io<D: Device>(buf: &mut DeviceBuffer<D>, bytes: &[u8]) -> Result<(), Error> {
    if let Some(m) = buf.mapped_mut() {
        m[..bytes.len()].copy_from_slice(bytes);
    } else {
        buf.write_bytes(bytes)?;
    }
    Ok(())
}

fn read_io<D: Device>(buf: &DeviceBuffer<D>, len: usize) -> Result<Vec<u8>, Error> {
    let mut raw = vec![0u8; len];
    if let Some(m) = buf.mapped() {
        raw.copy_from_slice(&m[..len]);
    } else {
        buf.read_bytes(&mut raw)?;
    }
    Ok(raw)
}

fn check_head(head: ScreenedHead, rows: &[VerifyRow]) -> Result<(), Error> {
    let ok_u32 = |v: Option<usize>| v.is_some_and(|x| u32::try_from(x).is_ok());
    let valid = head.plan_rows > 0
        && head.plan_rows <= MAX_REQ
        && head.vocab > 0
        && head.k > 0
        && head.k.is_multiple_of(256)
        && head.tiles > 0
        && head.tiles <= head.vocab
        && head.ab_ptr.is_multiple_of(16)
        && head.w_bf16_ptr.is_multiple_of(16)
        && ok_u32(head.plan_rows.checked_mul(head.vocab))
        && ok_u32(head.plan_rows.checked_mul(head.k))
        && ok_u32(
            head.plan_rows
                .checked_mul(head.tiles)
                .and_then(|t| t.checked_mul(2)),
        );
    if !valid {
        return Err(Error::Gpu("invalid screened head geometry"));
    }
    if rows.iter().any(|r| r.row as usize >= head.plan_rows) {
        return Err(Error::Gpu("screened request row exceeds plan rows"));
    }
    Ok(())
}

impl<D: Device + Launch<Kernel = <D as Device>::Kernel>> DeviceSampler<D> {
    /// Opens sampler and reserves screened scratch without caching failures.
    fn open_screened<'a>(
        slot: &'a mut Option<Option<Self>>,
        ctx: &D,
        rows: usize,
        vocab: usize,
        with_fb: bool,
    ) -> Result<&'a mut Self, Error> {
        if D::BACKEND != Backend::Cuda || !Self::supported(ctx) {
            return Err(Error::Gpu("screened slot cannot fall back to host logits"));
        }
        let (n_req, tiles) = (rows.clamp(1, MAX_REQ), vocab.div_ceil(TILE));
        match slot {
            Some(None) => Err(Error::Gpu("screened slot cannot fall back to host logits")),
            Some(Some(sampler)) => {
                if let Some(s) = sampler.screened.as_mut() {
                    s.reserve(ctx, n_req, vocab, tiles, with_fb)?;
                } else {
                    let mut s = Screened::open(ctx)?;
                    s.reserve(ctx, n_req, vocab, tiles, with_fb)?;
                    sampler.screened = Some(s);
                }
                Ok(sampler)
            }
            None => {
                let mut sampler = Self::open()?;
                let mut s = Screened::open(ctx)?;
                s.reserve(ctx, n_req, vocab, tiles, with_fb)?;
                sampler.screened = Some(s);
                *slot = Some(Some(sampler));
                Ok(slot.as_mut().expect("set").as_mut().expect("set"))
            }
        }
    }

    /// Eagerly opens kernels and reserves scratch for `(rows, vocab)`.
    pub fn ensure_screened(
        slot: &mut Option<Option<Self>>,
        ctx: &D,
        rows: usize,
        vocab: usize,
    ) -> bool {
        rows > 0 && vocab > 0 && Self::open_screened(slot, ctx, rows, vocab, true).is_ok()
    }

    /// Draws one token per row from a screened head.
    pub fn draw_screened_in(
        slot: &mut Option<Option<Self>>,
        ctx: &D,
        head: ScreenedHead,
        rows: &[SampleRow],
    ) -> Result<Option<Vec<u32>>, Error> {
        if rows.len() > head.plan_rows {
            return Err(Error::Gpu("screened draw rows exceed plan rows"));
        }
        let vrows: Vec<VerifyRow> = rows
            .iter()
            .enumerate()
            .map(|(i, &s)| VerifyRow::new(s, NO_DRAFT, i as u32))
            .collect();
        check_head(head, &vrows)?;
        if rows.iter().any(|r| !r.temp.is_finite()) {
            return Err(Error::Gpu("screened slot cannot fall back to host logits"));
        }
        let sampler = Self::open_screened(slot, ctx, vrows.len(), head.vocab, false)?;
        let mut out = Vec::with_capacity(vrows.len());
        for chunk in vrows.chunks(MAX_REQ) {
            out.extend(
                sampler
                    .run_screened(ctx, head, chunk)?
                    .into_iter()
                    .map(|d| d.id),
            );
        }
        Ok(Some(out))
    }

    /// Verifies rows from a screened head, returning exact `Drawn`.
    pub fn verify_screened_in(
        slot: &mut Option<Option<Self>>,
        ctx: &D,
        head: ScreenedHead,
        rows: &[VerifyRow],
    ) -> Result<Option<Vec<Drawn>>, Error> {
        check_head(head, rows)?;
        if rows.iter().any(|r| !r.sample.temp.is_finite()) {
            return Err(Error::Gpu("screened slot cannot fall back to host logits"));
        }
        let sampler = Self::open_screened(slot, ctx, rows.len(), head.vocab, false)?;
        let mut out = Vec::with_capacity(rows.len());
        for chunk in rows.chunks(MAX_REQ) {
            out.extend(sampler.run_screened(ctx, head, chunk)?);
        }
        Ok(Some(out))
    }

    fn run_screened(
        &mut self,
        ctx: &D,
        head: ScreenedHead,
        rows: &[VerifyRow],
    ) -> Result<Vec<Drawn>, Error> {
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        check_head(head, rows)?;
        let n_req = rows.len();
        let scr_tiles = head.vocab.div_ceil(TILE);
        if self.screened.is_none() {
            let mut s = Screened::open(ctx)?;
            s.reserve(ctx, n_req, head.vocab, scr_tiles, false)?;
            self.screened = Some(s);
        }
        let pslice = pack_params(rows);
        let (plan_rows, vocab, k) = (head.plan_rows as u32, head.vocab as u32, head.k as u32);
        let (tiles_u32, scr_tiles_u32, n_req_u32) =
            (head.tiles as u32, scr_tiles as u32, n_req as u32);

        let (overflow_raw, out_raw) = {
            let s = self.screened.as_mut().expect("opened above");
            s.reserve(ctx, n_req, head.vocab, scr_tiles, false)?;
            write_io(&mut s.params, &pslice)?;
            let cand_id = s.cand_id.as_ref().expect("allocated").device_ptr();
            let cand_val = s.cand_val.as_ref().expect("allocated").device_ptr();
            let tile_pairs = s.tile_pairs.as_ref().expect("allocated").device_ptr();

            let mut a1 = KernelArgs::new();
            a1.device_ptr(head.w_bf16_ptr)
                .device_ptr(head.ab_ptr)
                .device_ptr(s.params.device_ptr())
                .device_ptr(s.modes.device_ptr())
                .device_ptr(s.thresh.device_ptr())
                .device_ptr(s.counts.device_ptr())
                .device_ptr(s.overflow.device_ptr())
                .bytes(&plan_rows.to_ne_bytes())
                .bytes(&vocab.to_ne_bytes())
                .bytes(&k.to_ne_bytes())
                .bytes(&tiles_u32.to_ne_bytes());
            launch_grid(ctx, &s.seed, n_req, 1, THREADS, 0, &mut a1)?;

            let mut a2 = KernelArgs::new();
            a2.device_ptr(head.w_bf16_ptr)
                .device_ptr(head.ab_ptr)
                .device_ptr(s.params.device_ptr())
                .device_ptr(s.modes.device_ptr())
                .device_ptr(s.thresh.device_ptr())
                .device_ptr(s.counts.device_ptr())
                .device_ptr(s.overflow.device_ptr())
                .device_ptr(cand_id)
                .device_ptr(cand_val)
                .device_ptr(tile_pairs)
                .bytes(&n_req_u32.to_ne_bytes())
                .bytes(&plan_rows.to_ne_bytes())
                .bytes(&vocab.to_ne_bytes())
                .bytes(&k.to_ne_bytes());
            launch_grid(ctx, &s.rescore, scr_tiles, 1, THREADS, 0, &mut a2)?;

            let mut a3 = KernelArgs::new();
            a3.device_ptr(s.params.device_ptr())
                .device_ptr(s.modes.device_ptr())
                .device_ptr(s.counts.device_ptr())
                .device_ptr(s.overflow.device_ptr())
                .device_ptr(cand_id)
                .device_ptr(cand_val)
                .device_ptr(tile_pairs)
                .device_ptr(s.out.device_ptr())
                .bytes(&vocab.to_ne_bytes())
                .bytes(&scr_tiles_u32.to_ne_bytes());
            launch_grid(ctx, &s.finish, n_req, 1, THREADS, 0, &mut a3)?;

            ctx.finish()?;
            (
                read_io(&s.overflow, n_req * 4)?,
                read_io(&s.out, n_req * size_of::<Drawn>())?,
            )
        };

        let mut results = unpack_drawn(&out_raw);
        let ov_flags: Vec<u32> = overflow_raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect();

        for (q, &ov) in ov_flags.iter().enumerate() {
            if ov == 0 {
                continue;
            }
            let fb_ptr = {
                let s = self.screened.as_mut().expect("opened");
                let ptr = s.ensure_fb(ctx, head.vocab)?;
                let mut af = KernelArgs::new();
                af.device_ptr(head.w_bf16_ptr)
                    .device_ptr(head.ab_ptr)
                    .device_ptr(ptr)
                    .bytes(&rows[q].row.to_ne_bytes())
                    .bytes(&vocab.to_ne_bytes())
                    .bytes(&k.to_ne_bytes());
                let grid = head.vocab.div_ceil(WARPS);
                launch_grid(ctx, &s.fallback, grid, 1, THREADS, 0, &mut af)?;
                ptr
            };
            let single = VerifyRow::new(rows[q].sample, rows[q].draft, 0);
            results[q] = self.verify(ctx, (fb_ptr, head.vocab, false), &[single])?[0];
        }
        Ok(results)
    }
}
