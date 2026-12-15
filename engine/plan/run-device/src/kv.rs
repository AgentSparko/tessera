//! Device buffers for held state, and pinned KV page copies.

use crate::paged::bound;
use std::sync::Arc;
use tessera_gpukit::device::{Device, DeviceBuffer, QueueFence};
use tessera_lower::Plan;
use tessera_lower::form::Load;
use tessera_run::Error;
use tessera_run::held::{Held, Holds};

/// Allocates and zeroes a device buffer for `holds`.
pub(crate) fn alloc_buf<D: Device>(
    ctx: &D,
    unified: bool,
    bytes: usize,
    holds: Holds,
    fence: &Arc<QueueFence>,
) -> Result<DeviceBuffer<D>, Error> {
    let buffer = match holds {
        Holds::Weights | Holds::Control if unified => DeviceBuffer::pinned(ctx, bytes)?,
        Holds::Kept => DeviceBuffer::kept(ctx, bytes)?,
        _ => DeviceBuffer::alloc(ctx, bytes)?,
    }
    .with_fence(Arc::clone(fence));
    buffer.zero()?;
    Ok(buffer)
}

/// Default pinned host staging buffer size per rank (64 MiB).
const STAGE_BYTES: usize = 64 << 20;

/// Reusable pinned host buffer for batched KV DMA transfers.
pub(crate) struct KvStage<D: Device> {
    ctx: &'static D,
    host: u64,
    cap: usize,
}

impl<D: Device> KvStage<D> {
    fn open(ctx: &'static D, bytes: usize) -> Option<Self> {
        let (host, _) = ctx.pin(bytes).ok()?;
        Some(Self {
            ctx,
            host,
            cap: bytes,
        })
    }

    fn bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: `host` is a live `cap`-byte pinned allocation.
        unsafe { std::slice::from_raw_parts_mut(self.host as *mut u8, self.cap) }
    }

    fn bytes(&self) -> &[u8] {
        // SAFETY: `host` is a live `cap`-byte pinned allocation.
        unsafe { std::slice::from_raw_parts(self.host as *const u8, self.cap) }
    }
}

impl<D: Device> Drop for KvStage<D> {
    fn drop(&mut self) {
        self.ctx.unpin(self.host);
    }
}

struct KeptTensor {
    dev_base: u64,
    span: usize,
    form: &'static dyn Load,
    elems: usize,
    page_off: usize,
    len: usize,
    linear: bool,
}

fn kept_tensors<D: Device>(held: &Held, plan: &Plan, page: usize) -> (Vec<KeptTensor>, usize) {
    let (mut out, mut page_off) = (Vec::new(), 0usize);
    for (&(_, slot), info) in plan.kept.iter().zip(&plan.kept_info) {
        if info.context <= 1 || info.page_rows as usize != page {
            continue;
        }
        let elems = page * info.width as usize;
        let len = slot.form.bytes(elems);
        let linear = slot.form.offset(0) == 0 && slot.form.offset(elems) == len;
        let ptr = held
            .get(slot)
            .backing()
            .as_any()
            .downcast_ref::<DeviceBuffer<D>>()
            .expect("device runner holds device buffers")
            .device_ptr();
        out.push(KeptTensor {
            dev_base: ptr + slot.start() as u64,
            span: held.span(slot),
            form: slot.form,
            elems,
            page_off,
            len,
            linear,
        });
        page_off += len;
    }
    (out, page_off)
}

fn fits_all(tensors: &[KeptTensor], phys: &[u32]) -> bool {
    phys.iter().all(|&p| {
        tensors
            .iter()
            .all(|t| t.form.offset(p as usize * t.elems) + t.len <= t.span)
    })
}

fn page_runs(phys: &[u32]) -> Vec<(usize, u32, usize)> {
    let (mut out, mut i) = (Vec::new(), 0usize);
    while i < phys.len() {
        let (p0, mut len) = (phys[i], 1usize);
        while i + len < phys.len() && phys[i + len] == p0 + len as u32 {
            len += 1;
        }
        out.push((i, p0, len));
        i += len;
    }
    out
}

fn ensure_stage<'a, D: Device>(
    ctx: &'static D,
    stage: &'a mut Option<KvStage<D>>,
    page_bytes: usize,
) -> Option<&'a mut KvStage<D>> {
    if ctx.unified() {
        return None;
    }
    if stage.as_ref().is_none_or(|s| s.cap < page_bytes) {
        let want = STAGE_BYTES.max(page_bytes);
        *stage = KvStage::open(ctx, want).or_else(|| KvStage::open(ctx, page_bytes));
    }
    stage.as_mut()
}

/// Uploads `phys` pages packed in `src` over pinned async DMA.
pub(crate) fn upload_pages<D: Device>(
    held: &mut Held,
    ctx: &'static D,
    stage: &mut Option<KvStage<D>>,
    plan: &Plan,
    phys: &[u32],
    page: usize,
    src: &[u8],
) -> Result<bool, Error> {
    if phys.is_empty() {
        return Ok(true);
    }
    let (tensors, page_bytes) = kept_tensors::<D>(held, plan, page);
    if page_bytes == 0 || src.len() != phys.len() * page_bytes || !fits_all(&tensors, phys) {
        return Ok(false);
    }
    let Some(buf) = ensure_stage(ctx, stage, page_bytes) else {
        for (i, &p) in phys.iter().enumerate() {
            if !held.upload_page(plan, p, page, &src[i * page_bytes..(i + 1) * page_bytes])? {
                return Ok(false);
            }
        }
        return Ok(true);
    };
    let chunk = (buf.cap / page_bytes).max(1);
    for (ci, p_chunk) in phys.chunks(chunk).enumerate() {
        let base = ci * chunk * page_bytes;
        let src_chunk = &src[base..base + p_chunk.len() * page_bytes];
        let merged = page_runs(p_chunk);
        let one: Vec<_> = p_chunk
            .iter()
            .enumerate()
            .map(|(i, &p)| (i, p, 1))
            .collect();
        let (mut spans, mut rem) = (Vec::new(), buf.bytes_mut());
        for t in &tensors {
            for &(i0, p0, rlen) in if t.linear { &merged } else { &one } {
                let bytes = rlen.checked_mul(t.len).expect("kv upload size overflow");
                let (dst, tail) = rem.split_at_mut(bytes);
                rem = tail;
                for k in 0..rlen {
                    let at = (i0 + k) * page_bytes + t.page_off;
                    dst[k * t.len..(k + 1) * t.len].copy_from_slice(&src_chunk[at..at + t.len]);
                }
                let elem = (p0 as usize)
                    .checked_mul(t.elems)
                    .expect("kv upload elems overflow");
                let v_off = t.form.offset(elem);
                bound("kv upload", v_off, bytes, t.span);
                spans.push((t.dev_base + v_off as u64, &*dst));
            }
        }
        ctx.upload_batch(&spans)?;
    }
    Ok(true)
}

/// Downloads `phys` pages packed into `dst` over pinned async DMA.
pub(crate) fn download_pages<D: Device>(
    held: &Held,
    ctx: &'static D,
    stage: &mut Option<KvStage<D>>,
    plan: &Plan,
    phys: &[u32],
    page: usize,
    dst: &mut [u8],
) -> Result<bool, Error> {
    if phys.is_empty() {
        return Ok(true);
    }
    let (tensors, page_bytes) = kept_tensors::<D>(held, plan, page);
    if page_bytes == 0 || dst.len() != phys.len() * page_bytes || !fits_all(&tensors, phys) {
        return Ok(false);
    }
    let Some(buf) = ensure_stage(ctx, stage, page_bytes) else {
        for (i, &p) in phys.iter().enumerate() {
            let s = &mut dst[i * page_bytes..(i + 1) * page_bytes];
            if !held.download_page(plan, p, page, s)? {
                return Ok(false);
            }
        }
        return Ok(true);
    };
    let chunk = (buf.cap / page_bytes).max(1);
    for (ci, p_chunk) in phys.chunks(chunk).enumerate() {
        let base = ci * chunk * page_bytes;
        let dst_chunk = &mut dst[base..base + p_chunk.len() * page_bytes];
        let merged = page_runs(p_chunk);
        let one: Vec<_> = p_chunk
            .iter()
            .enumerate()
            .map(|(i, &p)| (i, p, 1))
            .collect();
        {
            let (mut spans, mut rem) = (Vec::new(), buf.bytes_mut());
            for t in &tensors {
                for &(_, p0, rlen) in if t.linear { &merged } else { &one } {
                    let (slot, tail) = rem.split_at_mut(rlen * t.len);
                    rem = tail;
                    let dev = t.dev_base + t.form.offset(p0 as usize * t.elems) as u64;
                    spans.push((dev, slot));
                }
            }
            ctx.download_batch(&mut spans)?;
        }
        let (raw, mut cursor) = (buf.bytes(), 0usize);
        for t in &tensors {
            for &(i0, _, rlen) in if t.linear { &merged } else { &one } {
                let bytes = rlen * t.len;
                let src = &raw[cursor..cursor + bytes];
                cursor += bytes;
                for k in 0..rlen {
                    let at = (i0 + k) * page_bytes + t.page_off;
                    dst_chunk[at..at + t.len].copy_from_slice(&src[k * t.len..(k + 1) * t.len]);
                }
            }
        }
    }
    Ok(true)
}

pub(crate) enum HostSnap<D: Device> {
    Bytes(Vec<u8>),
    Unified(DeviceBuffer<D>),
}

impl<D: Device> HostSnap<D> {
    fn len(&self) -> usize {
        match self {
            Self::Bytes(v) => v.len(),
            Self::Unified(b) => b.size(),
        }
    }
}

pub(crate) struct StateSnaps<D: Device> {
    pub(crate) device: Vec<[Option<DeviceBuffer<D>>; tessera_run::run::STATE_SNAPS]>,
    pub(crate) host: std::collections::HashMap<(u32, u32), HostSnap<D>>,
    /// One slot's state, staged for single host snapshot copies.
    pub(crate) stage: Option<DeviceBuffer<D>>,
}

/// A snapshot with the expected size.
enum SnapHeld<'a, D: Device> {
    Device(&'a DeviceBuffer<D>),
    Host(&'a HostSnap<D>),
}

impl<D: Device> StateSnaps<D> {
    /// Snapshot `snap` of slot `src`, if it holds `total` bytes.
    fn held(&self, src: u32, snap: u32, total: usize) -> Option<SnapHeld<'_, D>> {
        let s_idx = snap as usize;
        if s_idx < tessera_run::run::STATE_SNAPS {
            let buf = self
                .device
                .get(src as usize)
                .and_then(|v| v[s_idx].as_ref());
            return buf.filter(|b| b.size() == total).map(SnapHeld::Device);
        }
        let entry = self.host.get(&(src, snap));
        entry.filter(|b| b.len() == total).map(SnapHeld::Host)
    }

    pub(crate) fn has_device_bufs(&self) -> bool {
        self.stage.is_some()
            || self.device.iter().flatten().any(Option::is_some)
            || self
                .host
                .values()
                .any(|s| matches!(s, HostSnap::Unified(_)))
    }
}

impl<D: Device> Default for StateSnaps<D> {
    fn default() -> Self {
        Self {
            device: Vec::new(),
            host: std::collections::HashMap::new(),
            stage: None,
        }
    }
}

fn download_host_snap<D: Device>(
    ctx: &D,
    slices: &[(tessera_lower::Slot, usize, usize)],
    buf: &mut [u8],
    buf_of: impl Fn(tessera_lower::Slot) -> u64,
) -> Result<(), Error> {
    let mut at = 0usize;
    for &(s, off, len) in slices {
        bound("host snap slot", off, len, s.bytes());
        bound("host snap buf", at, len, buf.len());
        let live = buf_of(s) + (s.at(0) + off) as u64;
        ctx.download(live, &mut buf[at..at + len])?;
        at += len;
    }
    Ok(())
}

pub(crate) fn save_host_snap<D: Device>(
    ctx: &D,
    slices: &[(tessera_lower::Slot, usize, usize)],
    total: usize,
    buf_of: impl Fn(tessera_lower::Slot) -> u64,
) -> Result<Vec<u8>, Error> {
    let mut buf = vec![0u8; total];
    download_host_snap(ctx, slices, &mut buf, buf_of)?;
    Ok(buf)
}

pub(crate) fn load_host_snap<D: Device>(
    ctx: &D,
    slices: &[(tessera_lower::Slot, usize, usize)],
    buf: &[u8],
    buf_of: impl Fn(tessera_lower::Slot) -> u64,
) -> Result<(), Error> {
    let mut at = 0usize;
    for &(s, off, len) in slices {
        bound("host snap slot", off, len, s.bytes());
        bound("host snap buf", at, len, buf.len());
        let live = buf_of(s) + (s.at(0) + off) as u64;
        ctx.upload(live, &buf[at..at + len])?;
        at += len;
    }
    Ok(())
}

/// Snap start `at` past `base`, panicking on overflow.
pub(crate) fn snap_at(base: u64, at: usize, len: usize) -> u64 {
    base.checked_add(at as u64)
        .filter(|start| start.checked_add(len as u64).is_some())
        .expect("dev snap past snap")
}

pub(crate) fn copy_dev_snap<D: Device>(
    ctx: &D,
    slices: &[(tessera_lower::Slot, usize, usize)],
    snap_base: u64,
    save: bool,
    buf_of: impl Fn(tessera_lower::Slot) -> u64,
) -> Result<(), Error> {
    let mut at = 0usize;
    for &(s, off, len) in slices {
        bound("dev snap", off, len, s.bytes());
        let live = buf_of(s) + (s.at(0) + off) as u64;
        let head = snap_at(snap_base, at, len);
        let (dst, src) = if save { (head, live) } else { (live, head) };
        ctx.copy_d2d(dst, src, len)?;
        at = at.checked_add(len).expect("dev snap past snap");
    }
    Ok(())
}

fn retire_dev_bufs<D: Device>(ctx: &D, bufs: Vec<DeviceBuffer<D>>) {
    if !bufs.is_empty() && ctx.finish().is_err() {
        std::mem::forget(bufs);
    }
}

pub(crate) fn save_dev_state<D: Device>(
    ctx: &D,
    plan: &tessera_lower::Plan,
    slot: u32,
    snap: u32,
    snaps: &mut StateSnaps<D>,
    buf_of: impl Fn(tessera_lower::Slot) -> u64,
) -> Result<bool, Error> {
    if snap == u32::MAX {
        return Ok(false);
    }
    let (slices, total) = tessera_run::run::recurrent_slices(plan, slot);
    if total == 0 {
        return Ok(true);
    }
    let s_idx = snap as usize;
    if s_idx >= tessera_run::run::STATE_SNAPS {
        if ctx.unified() {
            let reuse = matches!(
                snaps.host.get(&(slot, snap)),
                Some(HostSnap::Unified(b)) if b.size() == total
            );
            if !reuse {
                if let Some(HostSnap::Unified(old)) = snaps.host.remove(&(slot, snap)) {
                    retire_dev_bufs(ctx, vec![old]);
                }
                let buf = DeviceBuffer::alloc(ctx, total)?;
                snaps.host.insert((slot, snap), HostSnap::Unified(buf));
            }
            let Some(HostSnap::Unified(buf)) = snaps.host.get(&(slot, snap)) else {
                unreachable!("unified snap inserted");
            };
            copy_dev_snap(ctx, &slices, buf.device_ptr(), true, buf_of)?;
            return Ok(true);
        }
        let reuse = matches!(
            snaps.host.get(&(slot, snap)),
            Some(HostSnap::Bytes(b)) if b.len() == total
        );
        if reuse {
            let Some(HostSnap::Bytes(bytes)) = snaps.host.get_mut(&(slot, snap)) else {
                unreachable!("host bytes snap checked");
            };
            match snaps.stage.as_ref().filter(|b| b.size() >= total) {
                Some(stage) => {
                    copy_dev_snap(ctx, &slices, stage.device_ptr(), true, buf_of)?;
                    stage.read_bytes(bytes)?;
                }
                None => download_host_snap(ctx, &slices, bytes, buf_of)?,
            }
            return Ok(true);
        }
        let bytes = match snaps.stage.as_ref().filter(|b| b.size() >= total) {
            Some(stage) => {
                copy_dev_snap(ctx, &slices, stage.device_ptr(), true, buf_of)?;
                // A nonzero fill faults the pages in before the copy.
                let mut bytes = vec![1u8; total];
                stage.read_bytes(&mut bytes)?;
                bytes
            }
            None => save_host_snap(ctx, &slices, total, buf_of)?,
        };
        if let Some(HostSnap::Unified(old)) =
            snaps.host.insert((slot, snap), HostSnap::Bytes(bytes))
        {
            retire_dev_bufs(ctx, vec![old]);
        }
        return Ok(true);
    }
    let idx = slot as usize;
    if snaps.device.len() <= idx {
        snaps
            .device
            .resize_with(idx + 1, || std::array::from_fn(|_| None));
    }
    if snaps.device[idx][s_idx]
        .as_ref()
        .is_none_or(|b| b.size() != total)
    {
        if let Some(old) = snaps.device[idx][s_idx].take() {
            retire_dev_bufs(ctx, vec![old]);
        }
        snaps.device[idx][s_idx] = Some(DeviceBuffer::alloc(ctx, total)?);
    }
    let base = snaps.device[idx][s_idx]
        .as_ref()
        .expect("allocated")
        .device_ptr();
    copy_dev_snap(ctx, &slices, base, true, buf_of)?;
    Ok(true)
}

pub(crate) fn restore_dev_state<D: Device>(
    ctx: &D,
    plan: &tessera_lower::Plan,
    dst: u32,
    src: u32,
    snap: u32,
    snaps: &StateSnaps<D>,
    buf_of: impl Fn(tessera_lower::Slot) -> u64,
) -> Result<bool, Error> {
    if snap == u32::MAX {
        return Ok(false);
    }
    let (slices, total) = tessera_run::run::recurrent_slices(plan, dst);
    if total == 0 {
        return Ok(true);
    }
    let Some(held) = snaps.held(src, snap, total) else {
        return Ok(false);
    };
    match held {
        SnapHeld::Device(buf) | SnapHeld::Host(HostSnap::Unified(buf)) => {
            copy_dev_snap(ctx, &slices, buf.device_ptr(), false, buf_of)?
        }
        SnapHeld::Host(HostSnap::Bytes(buf)) => {
            match snaps.stage.as_ref().filter(|b| b.size() >= total) {
                Some(stage) => {
                    stage.write_bytes(buf)?;
                    copy_dev_snap(ctx, &slices, stage.device_ptr(), false, buf_of)?;
                }
                None => load_host_snap(ctx, &slices, buf, buf_of)?,
            }
        }
    }
    Ok(true)
}

pub(crate) fn clear_dev_snaps<D: Device>(
    ctx: &D,
    slot: u32,
    keep: &[u32],
    snaps: &mut StateSnaps<D>,
) {
    let mut drop_dev = Vec::new();
    snaps.host.retain(|&(s, id), v| {
        if s != slot || keep.contains(&id) {
            return true;
        }
        if let HostSnap::Unified(buf) = std::mem::replace(v, HostSnap::Bytes(Vec::new())) {
            drop_dev.push(buf);
        }
        false
    });
    retire_dev_bufs(ctx, drop_dev);
}

pub(crate) fn has_dev_snap<D: Device>(
    plan: &tessera_lower::Plan,
    dst: u32,
    src: u32,
    snap: u32,
    snaps: &StateSnaps<D>,
) -> bool {
    let total = tessera_run::run::recurrent_slices(plan, dst).1;
    if snap == u32::MAX || total == 0 {
        return snap != u32::MAX;
    }
    snaps.held(src, snap, total).is_some()
}
