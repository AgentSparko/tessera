//! The device sampler and rows it shares with the host.

use tessera_gpukit::Error as GpuError;
use tessera_gpukit::device::{Device, DeviceBuffer, cached_source};
use tessera_gpukit::launch::{KernelArgs, Launch, launch_grid};
use tessera_mem::Backing;

const SOURCE: &str = include_str!("sample.cu");
const ENTRIES: [&str; 4] = ["sample_f32", "verify_f32", "sample_bf16", "verify_bf16"];
const THREADS: u32 = 256;

fn entry_idx(verify: bool, bf16: bool) -> usize {
    usize::from(verify) | (usize::from(bf16) << 1)
}

/// Per-row sampling settings for the device sampler.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SampleRow {
    pub temp: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub unit: f32,
    pub top_k: u32,
}

impl SampleRow {
    pub const fn new(temp: f32, top_p: f32, min_p: f32, unit: f32, top_k: u32) -> Self {
        Self {
            temp,
            top_p,
            min_p,
            unit,
            top_k,
        }
    }

    /// Appends the sampler kernel's bytes of this row.
    pub fn put(&self, out: &mut Vec<u8>) {
        Param::of(self).put(out);
    }
}

/// A verify row: settings, draw unit, draft and logits row.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VerifyRow {
    pub sample: SampleRow,
    /// The draft the redraw leaves out, or `NO_DRAFT`.
    pub draft: u32,
    pub row: u32,
}

impl VerifyRow {
    pub const fn new(sample: SampleRow, draft: u32, row: u32) -> Self {
        Self { sample, draft, row }
    }
}

/// The draft of a row past the last draft.
pub const NO_DRAFT: u32 = u32::MAX;

/// One verify row's redraw, kept total and draft weight.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Drawn {
    pub total: u64,
    pub held: u64,
    pub id: u32,
    pad: u32,
}

impl Drawn {
    pub const fn new(id: u32, total: u64, held: u64) -> Self {
        Self {
            total,
            held,
            id,
            pad: 0,
        }
    }
}

const _: () = assert!(std::mem::size_of::<Drawn>() == 24);

/// The kernel's row: `min_p` as the host's logarithm.
#[repr(C)]
#[derive(Clone, Copy)]
struct Param {
    temp: f32,
    top_p: f32,
    min_p_ln: f32,
    unit: f32,
    top_k: u32,
}

const _: () = assert!(std::mem::size_of::<Param>() == PARAM);

/// Bytes of the kernel's row, and of its verify row.
const PARAM: usize = 20;
const VERIFY_PARAM: usize = PARAM + 8;

impl Param {
    fn of(r: &SampleRow) -> Self {
        let min_p_ln = match r.min_p > 0.0 {
            true => r.min_p.ln(),
            false => f32::NEG_INFINITY,
        };
        Self {
            temp: r.temp,
            top_p: r.top_p,
            min_p_ln,
            unit: r.unit,
            top_k: r.top_k,
        }
    }

    /// The kernel's bytes of this row, as its `#[repr(C)]` layout.
    fn put(&self, out: &mut Vec<u8>) {
        for v in [self.temp, self.top_p, self.min_p_ln, self.unit] {
            out.extend(v.to_ne_bytes());
        }
        out.extend(self.top_k.to_ne_bytes());
    }
}

/// Cached sampling kernels and reusable parameter/output buffers.
pub struct DeviceSampler<D: Device> {
    kernels: [Option<D::Kernel>; 4],
    params: Option<DeviceBuffer<D>>,
    out: Option<DeviceBuffer<D>>,
}

impl<D: Device + Launch<Kernel = <D as Device>::Kernel>> DeviceSampler<D> {
    /// Whether the kernel's reductions and float steps hold here.
    pub fn supported(ctx: &D) -> bool {
        // Extra flags may flush or fuse the host's float steps.
        ctx.platform().limits.lanes == 32 && !tessera_gpukit::cache::flagged()
    }

    pub fn open() -> Result<Self, GpuError> {
        // A flagged kernel would stay in the shared cache.
        if tessera_gpukit::cache::flagged() {
            return Err(GpuError::Gpu("the sampler needs plain compiler flags"));
        }
        Ok(Self {
            kernels: [
                Some(cached_source::<D>(SOURCE, ENTRIES[0])?),
                None,
                None,
                None,
            ],
            params: None,
            out: None,
        })
    }

    /// A pinned buffer of at least `bytes`, else device memory.
    pub fn alloc_io(ctx: &D, bytes: usize) -> Result<DeviceBuffer<D>, GpuError> {
        let size = bytes.max(4);
        DeviceBuffer::pinned(ctx, size).or_else(|_| DeviceBuffer::alloc(ctx, size))
    }

    /// Draws with `slot`'s sampler, or `None` for the host.
    pub fn draw_in(
        slot: &mut Option<Option<Self>>,
        ctx: &D,
        logits: (u64, usize, bool),
        rows: &[SampleRow],
    ) -> Result<Option<Vec<u32>>, GpuError> {
        match Self::opened(slot, ctx, rows.iter()) {
            Some(sampler) => sampler.launch(ctx, logits, rows).map(Some),
            None => Ok(None),
        }
    }

    /// Queues draws into device pointer `dst_ptr` without host sync.
    pub fn draw_into_in(
        slot: &mut Option<Option<Self>>,
        ctx: &D,
        logits: (u64, usize, bool),
        rows: &[SampleRow],
        dst_ptr: u64,
        param_slot: (usize, usize),
    ) -> Result<bool, GpuError> {
        match Self::opened(slot, ctx, rows.iter()) {
            Some(sampler) => {
                sampler.launch_into(ctx, logits, rows, dst_ptr, param_slot)?;
                Ok(true)
            }
            None => Ok(false),
        }
    }

    /// Verifies with `slot`'s sampler, or `None` for the host.
    pub fn verify_in(
        slot: &mut Option<Option<Self>>,
        ctx: &D,
        logits: (u64, usize, bool),
        rows: &[VerifyRow],
    ) -> Result<Option<Vec<Drawn>>, GpuError> {
        match Self::opened(slot, ctx, rows.iter().map(|r| &r.sample)) {
            Some(sampler) => sampler.verify(ctx, logits, rows).map(Some),
            None => Ok(None),
        }
    }

    /// `slot`'s sampler, if it opens and suits `rows`.
    fn opened<'a>(
        slot: &'a mut Option<Option<Self>>,
        ctx: &D,
        mut rows: impl Iterator<Item = &'a SampleRow>,
    ) -> Option<&'a mut Self> {
        // Infinite temperatures keep the host's meaning.
        if !Self::supported(ctx) || rows.any(|r| !r.temp.is_finite()) {
            return None;
        }
        let opened = slot.get_or_insert_with(|| {
            Self::open()
                .inspect_err(|e| eprintln!("tessera: sampling on the host: {e}"))
                .ok()
        });
        opened.as_mut()
    }

    /// Each row's redraw from device `(ptr, vocab, bf16)` logits.
    pub fn verify(
        &mut self,
        ctx: &D,
        logits: (u64, usize, bool),
        rows: &[VerifyRow],
    ) -> Result<Vec<Drawn>, GpuError> {
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        Self::check(ctx, rows.iter().map(|r| &r.sample))?;
        let mut params = Vec::with_capacity(rows.len() * VERIFY_PARAM);
        for r in rows {
            Param::of(&r.sample).put(&mut params);
            params.extend([r.draft.to_ne_bytes(), r.row.to_ne_bytes()].concat());
        }
        let raw = self.run(ctx, true, logits, &params, size_of::<Drawn>())?;
        Ok(unpack_drawn(&raw))
    }

    /// Draws one token per row from device logits.
    pub fn draw(
        &mut self,
        ctx: &D,
        logits: (u64, usize, bool),
        rows: &[SampleRow],
    ) -> Result<Vec<u32>, GpuError> {
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        Self::check(ctx, rows.iter())?;
        self.launch(ctx, logits, rows)
    }

    /// Fails unless this device and `rows` suit the kernel.
    fn check<'a>(ctx: &D, mut rows: impl Iterator<Item = &'a SampleRow>) -> Result<(), GpuError> {
        if !Self::supported(ctx) {
            return Err(GpuError::Gpu(
                "the sampler needs 32-lane waves and plain flags",
            ));
        }
        if rows.any(|r| !r.temp.is_finite()) {
            return Err(GpuError::Gpu("the sampler needs finite temperatures"));
        }
        Ok(())
    }

    fn ensure_kernel(&mut self, idx: usize) -> Result<(), GpuError> {
        if self.kernels[idx].is_none() {
            self.kernels[idx] = Some(cached_source::<D>(SOURCE, ENTRIES[idx])?);
        }
        Ok(())
    }

    /// `draw`, once the rows are known to suit the kernel.
    fn launch(
        &mut self,
        ctx: &D,
        logits: (u64, usize, bool),
        rows: &[SampleRow],
    ) -> Result<Vec<u32>, GpuError> {
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        let params = row_params(rows);
        Ok(words(&self.run(ctx, false, logits, &params, 4)?))
    }

    /// Queues `sample_f32` or `sample_bf16` into `dst_ptr` using parameter slot `param_slot`.
    fn launch_into(
        &mut self,
        ctx: &D,
        (logits_ptr, vocab, bf16): (u64, usize, bool),
        rows: &[SampleRow],
        dst_ptr: u64,
        (slot_idx, total_slots): (usize, usize),
    ) -> Result<(), GpuError> {
        if rows.is_empty() {
            return Ok(());
        }
        let idx = entry_idx(false, bf16);
        self.ensure_kernel(idx)?;
        let params = row_params(rows);
        let pbytes = params.len();
        let total = total_slots.max(slot_idx + 1);
        let need = total * pbytes;
        if self.params.as_ref().is_none_or(|b| b.size() < need) {
            ctx.finish()?;
            self.params = Some(Self::alloc_io(ctx, need.next_power_of_two())?);
        }
        let off = slot_idx * pbytes;
        let pbuf = self.params.as_mut().expect("allocated above");
        if let Some(mapped) = pbuf.mapped_mut() {
            mapped[off..off + pbytes].copy_from_slice(&params);
        } else {
            pbuf.upload(off, &params)
                .map_err(|_| GpuError::Gpu("sampler params upload failed"))?;
        }
        let mut args = sample_args(logits_ptr, pbuf.device_ptr() + off as u64, dst_ptr, vocab);
        let kernel = self.kernels[idx].as_ref().expect("compiled above");
        launch_grid(ctx, kernel, rows.len(), 1, THREADS, 0, &mut args)
    }

    /// Launches a block per `pslice` row, reading `each` bytes each.
    fn run(
        &mut self,
        ctx: &D,
        verify: bool,
        (logits_ptr, vocab, bf16): (u64, usize, bool),
        pslice: &[u8],
        each: usize,
    ) -> Result<Vec<u8>, GpuError> {
        let idx = entry_idx(verify, bf16);
        self.ensure_kernel(idx)?;
        let rows = pslice.len() / if verify { VERIFY_PARAM } else { PARAM };
        let (pbytes, obytes) = (pslice.len(), rows * each);
        if self.params.as_ref().is_none_or(|b| b.size() < pbytes) {
            self.params = Some(Self::alloc_io(ctx, pbytes.next_power_of_two())?);
        }
        if self.out.as_ref().is_none_or(|b| b.size() < obytes) {
            self.out = Some(Self::alloc_io(ctx, obytes.next_power_of_two())?);
        }
        let pbuf = self.params.as_mut().expect("allocated above");
        let obuf = self.out.as_ref().expect("allocated above");
        write_io(pbuf, pslice)?;
        let mut args = sample_args(logits_ptr, pbuf.device_ptr(), obuf.device_ptr(), vocab);
        let kernel = self.kernels[idx].as_ref().expect("compiled above");
        launch_grid(ctx, kernel, rows, 1, THREADS, 0, &mut args)?;
        ctx.finish()?;
        read_io(obuf, obytes)
    }
}

fn row_params(rows: &[SampleRow]) -> Vec<u8> {
    let mut params = Vec::with_capacity(rows.len() * PARAM);
    rows.iter().for_each(|r| Param::of(r).put(&mut params));
    params
}

/// Arguments of the `sample_*` and `verify_*` kernels.
fn sample_args(logits: u64, params: u64, out: u64, vocab: usize) -> KernelArgs {
    let vocab_u32 = u32::try_from(vocab).expect("vocab fits in u32");
    let mut args = KernelArgs::new();
    args.device_ptr(logits)
        .device_ptr(params)
        .device_ptr(out)
        .bytes(&vocab_u32.to_ne_bytes());
    args
}

/// Each little-endian `u32` of `raw`.
pub fn words(raw: &[u8]) -> Vec<u32> {
    raw.as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect()
}

/// Each `Drawn` of the kernel's output bytes.
pub fn unpack_drawn(raw: &[u8]) -> Vec<Drawn> {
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

/// Writes `bytes` to the start of `buf`, mapped or not.
pub fn write_io<D: Device>(buf: &mut DeviceBuffer<D>, bytes: &[u8]) -> Result<(), GpuError> {
    if let Some(m) = buf.mapped_mut() {
        m[..bytes.len()].copy_from_slice(bytes);
    } else {
        buf.write_bytes(bytes)?;
    }
    Ok(())
}

/// The first `len` bytes of `buf`, mapped or not.
pub fn read_io<D: Device>(buf: &DeviceBuffer<D>, len: usize) -> Result<Vec<u8>, GpuError> {
    let mut raw = vec![0u8; len];
    if let Some(m) = buf.mapped() {
        raw.copy_from_slice(&m[..len]);
    } else {
        buf.read_bytes(&mut raw)?;
    }
    Ok(raw)
}
