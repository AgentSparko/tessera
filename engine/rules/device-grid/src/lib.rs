//! Persistent-grid collectives and the resident whole-step decoder.

tessera_automod::dir!("src");

use tessera_device::resident;
use tessera_lower::Knobs;

/// Binds device `chip` with no row scope for resident collectives.
pub(crate) fn chip_knobs(knobs: &Knobs, chip: &str) -> Knobs {
    knobs.for_plan(None, chip)
}

/// Bytes of `prim::Timing` (`enabled`, `waited`, `moved`, `t0`, `t1`).
pub(crate) const TIMING_BYTES: usize = 40;

pub(crate) fn write_timed<D: tessera_gpukit::device::Device>(ctx: &D, ptr: u64, on: bool) {
    let _ = ctx.upload(ptr, &u64::from(on).to_ne_bytes());
}

/// Reads `[waited, moved]` ticks at `ptr`, returning seconds since `last`.
pub(crate) fn read_ticks<D: tessera_gpukit::device::Device>(
    ctx: &D,
    ptr: u64,
    last: &mut [u64; 2],
) -> Result<[f64; 2], resident::Error> {
    ctx.finish()?;
    let mut raw = [0u8; 16];
    ctx.download(ptr, &mut raw)?;
    let words = raw.as_chunks::<8>().0;
    let now = [u64::from_ne_bytes(words[0]), u64::from_ne_bytes(words[1])];
    let ticks = ctx.ticks();
    let spent = [0, 1].map(|i| now[i].wrapping_sub(last[i]) as f64 / ticks);
    *last = now;
    Ok(spent)
}

/// Moves overlapping forward source into destination before chunked writes.
pub(crate) fn stage_forward_overlap<D>(
    ctx: &D,
    kernel: &<D as tessera_gpukit::device::Device>::Kernel,
    (threads, pdl, chunked): (u32, bool, bool),
    (from, to, bytes): (u64, u64, u64),
) -> Result<u64, tessera_device::resident::Error>
where
    D: tessera_gpukit::device::Device
        + tessera_gpukit::launch::Launch<Kernel = <D as tessera_gpukit::device::Device>::Kernel>,
{
    if !chunked || !arx::forward_overlap(from, to, bytes) {
        return Ok(from);
    }
    let mut args = tessera_gpukit::launch::KernelArgs::new();
    args.u64(from).u64(to).u64(bytes);
    ctx.programmatic(pdl);
    ctx.launch(kernel, (1, 1, 1), (threads, 1, 1), 0, &mut args)?;
    Ok(to)
}
