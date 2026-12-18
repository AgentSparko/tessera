//! Parallel packing helpers for exlr8 block and fp8-row matrices.

use crate::format::coded;
use crate::overlay::View;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use tessera_checkpoint::{Error, File, Shards};
use tessera_checkpoint::{Offer, e4m3_lut, for_row_strips, narrow};
use tessera_engine::{Reads, trellis};

/// Packs rows `first..first + count` of block scales and codes.
pub(crate) fn pack_blocks(
    scales: &[u8],
    codes: &[u8],
    out_total: usize,
    groups: usize,
    [scale_bytes, code_bytes]: [usize; 2],
    entry: Option<usize>,
    (first, count): (usize, usize),
) -> Vec<u8> {
    let blk = scale_bytes + code_bytes;
    let row_bytes = groups * blk;
    let mut out = vec![0u8; count * row_bytes];
    let max_t = if count * groups >= 4_096 { count } else { 1 };
    for_row_strips(&mut out, row_bytes, count, max_t, |row_off, dst| {
        for (ri, dst_row) in dst.chunks_exact_mut(row_bytes).enumerate() {
            let o = first + row_off + ri;
            for (g, slot) in dst_row.chunks_exact_mut(blk).enumerate() {
                let at = match entry {
                    Some(e) => (g / e * out_total + o) * e + g % e,
                    None => o * groups + g,
                };
                let (s_dst, c_dst) = slot.split_at_mut(scale_bytes);
                s_dst.copy_from_slice(&scales[at * scale_bytes..(at + 1) * scale_bytes]);
                c_dst.copy_from_slice(&codes[at * code_bytes..(at + 1) * code_bytes]);
            }
        }
    });
    out
}

/// Converts fp8-row rows in parallel.
fn fp8_row_map(
    f: View<'_>,
    name: &str,
    out_total: usize,
    inp: usize,
    (first, count): (usize, usize),
    row_bytes: usize,
    convert: impl Fn(&[u8], &[u8], &mut [u8]) + Sync,
) -> Result<Vec<u8>, Error> {
    if first + count > out_total {
        return Err(Error::DType(format!("{name}: {count} rows of {out_total}")));
    }
    if count == 0 || inp == 0 {
        return Ok(Vec::new());
    }
    let codes = f.bytes_at(
        &format!("{name}.fp8"),
        (first * inp) as u64,
        Some((count * inp) as u64),
    )?;
    let scales = f.bytes_at(
        &format!("{name}.scale"),
        (first * 4) as u64,
        Some((count * 4) as u64),
    )?;
    let mut out = vec![0u8; count * row_bytes];
    let max_t = if count * inp >= 65_536 { count } else { 1 };
    for_row_strips(&mut out, row_bytes, count, max_t, |start, dst| {
        let take = dst.len() / row_bytes;
        let c_head = &codes[start * inp..(start + take) * inp];
        let s_head = &scales[start * 4..(start + take) * 4];
        convert(c_head, s_head, dst);
    });
    Ok(out)
}

/// Rows `first..first + count` of an fp8-row matrix, as bf16.
pub(crate) fn fp8_row_bf16(
    f: View<'_>,
    name: &str,
    out_total: usize,
    inp: usize,
    rows: (usize, usize),
) -> Result<Vec<u8>, Error> {
    let lut = e4m3_lut();
    fp8_row_map(f, name, out_total, inp, rows, inp * 2, |c, s, dst| {
        let row_iter = c.chunks_exact(inp);
        let scs = s.as_chunks::<4>().0;
        for ((row, sc), dst_row) in row_iter.zip(scs).zip(dst.chunks_exact_mut(inp * 2)) {
            let scale = f32::from_le_bytes(*sc);
            for (&b, slot) in row.iter().zip(dst_row.as_chunks_mut::<2>().0) {
                *slot = narrow(&(lut[b as usize] * scale));
            }
        }
    })
}

/// Rows `first..first + count` of an fp8-row matrix, as fp8_g128.
pub(crate) fn fp8_row_g128(
    f: View<'_>,
    name: &str,
    out_total: usize,
    inp: usize,
    rows: (usize, usize),
) -> Result<Vec<u8>, Error> {
    let row_bytes = (inp / 128) * 132;
    fp8_row_map(f, name, out_total, inp, rows, row_bytes, |c, s, dst| {
        let row_iter = c.chunks_exact(inp);
        let scs = s.as_chunks::<4>().0;
        for ((row, sc), dst_row) in row_iter.zip(scs).zip(dst.chunks_exact_mut(row_bytes)) {
            for (src_blk, dst_blk) in row
                .as_chunks::<128>()
                .0
                .iter()
                .zip(dst_row.as_chunks_mut::<132>().0)
            {
                dst_blk[..4].copy_from_slice(sc);
                dst_blk[4..].copy_from_slice(src_blk);
            }
        }
    })
}

/// Packs a rotated trellis matrix in one allocation.
pub(crate) fn pack_turned(
    f: View<'_>,
    name: &str,
    out_total: usize,
    inp: usize,
    k4: u32,
    side: i64,
    rows: Option<(usize, usize)>,
) -> Result<Vec<u8>, Error> {
    let tensor = coded(f, &format!("{name}.trellis"))?.0;
    let suh_name = format!("{name}.suh");
    let svh_name = format!("{name}.svh");
    let suh_len = f.byte_len(&suh_name)? as usize;
    let (at, take, out_rows, svh_at, svh_len) = match rows {
        None => (
            0u64,
            f.byte_len(&tensor)? as usize,
            out_total,
            0u64,
            f.byte_len(&svh_name)? as usize,
        ),
        Some((first, count)) => {
            let entry = inp * 128 * k4 as usize / 32;
            if side == trellis::INPUT_SIDE as i64 || first % 128 != 0 || count % 128 != 0 {
                return Err(Error::DType(format!(
                    "{name}: rows {first}.. are not whole entries"
                )));
            }
            (
                (first / 128 * entry) as u64,
                count / 128 * entry,
                count,
                (2 * first) as u64,
                2 * count,
            )
        }
    };
    let mut out = trellis::alloc_packed(inp, out_rows, side as u32, take + suh_len + svh_len);
    let codes_end = trellis::HEAD + take;
    let suh_end = codes_end + suh_len;
    f.read_into(&tensor, at, &mut out[trellis::HEAD..codes_end])?;
    f.read_into(&suh_name, 0, &mut out[codes_end..suh_end])?;
    f.read_into(&svh_name, svh_at, &mut out[suh_end..])?;
    Ok(out)
}

/// Opens local safetensors shards with bounded worker threads.
pub(crate) fn open_local(dir: &Path, missing: &[&str], reads: Reads) -> Vec<(String, Arc<File>)> {
    if missing.is_empty() {
        return Vec::new();
    }
    let workers = tessera_pagecache::dir_max_readers(dir).min(missing.len());
    let next = AtomicUsize::new(0);
    let out = Mutex::new(Vec::with_capacity(missing.len()));
    let run_worker = || {
        let mut local = Vec::new();
        loop {
            let idx = next.fetch_add(1, Ordering::Relaxed);
            let Some(&file) = missing.get(idx) else {
                break;
            };
            let path = dir.join(format!("{file}.safetensors"));
            if let Ok(f) = File::open_with(&path, reads) {
                local.push((file.into(), Arc::new(f)));
            }
        }
        if !local.is_empty() {
            out.lock().expect("open_local").extend(local);
        }
    };
    if workers <= 1 {
        run_worker();
    } else {
        std::thread::scope(|scope| {
            for _ in 1..workers {
                let _ = std::thread::Builder::new().spawn_scoped(scope, run_worker);
            }
            run_worker();
        });
    }
    out.into_inner().expect("open_local")
}

/// Wraps standalone `exlr8-mtp.safetensors` through `Quant` for fused 3D experts.
fn wrap_exlr8_mtp(
    dir: &Path,
    overrides: &[String],
    base: Box<dyn Offer>,
    reads: Reads,
) -> Result<Box<dyn Offer>, Error> {
    let needs_quant_split = base.slices().iter().any(|s| {
        s.name.starts_with("mtp.")
            && (s.name.ends_with(".gate_up_proj")
                || s.name.ends_with(".gate_up_proj.weight")
                || (s.shape.len() == 3
                    && !s.name.ends_with(".weight")
                    && s.name.ends_with("_proj")))
    });
    if !needs_quant_split {
        return Ok(base);
    }
    let stem = crate::shard::resolve_dense_in(overrides, "dense/exlr8-mtp", |f| {
        dir.join(format!("{f}.safetensors")).is_file()
    });
    let mtp_path = [
        format!("{stem}.safetensors"),
        "exlr8-mtp.safetensors".into(),
    ]
    .into_iter()
    .map(|rel| dir.join(rel))
    .find(|p| p.is_file());
    let Some(mtp_path) = mtp_path else {
        return Ok(base);
    };
    let file = File::open_with(&mtp_path, reads)?;
    let mtp = tessera_checkpoint::wrap_quant(dir, Shards::from_files(vec![file]))?;
    Ok(Box::new(tessera_checkpoint::OfferOverlay::with_filter(
        mtp,
        base,
        |name, mtp_names| {
            name.starts_with("mtp.")
                && (name.ends_with(".gate_up_proj")
                    || name.ends_with(".gate_up_proj.weight")
                    || mtp_names.contains(&format!("{name}.weight")))
        },
    )))
}

/// Opens weights, replacing an exlr8 vocabulary shard.
pub fn open_with_vocab(
    path: &Path,
    manifest: Option<&str>,
    vocab: Option<&Path>,
) -> Result<Box<dyn Offer>, Error> {
    let Some(vocab) = vocab else {
        return tessera_checkpoint::open(path, manifest);
    };
    if !crate::is_release(path) {
        return Err(Error::Format(format!(
            "{}: target vocab override ({}) requires an exlr8 target checkpoint",
            path.display(),
            vocab.display()
        )));
    }
    let reads = tessera_frontend_settings::current_reads();
    let release = crate::release::open_with_vocab(path, manifest, Some(vocab), reads)?;
    wrap_release(path, release, reads)
}

/// Opens release `path` with routed experts at width `width`.
pub fn open_width(
    path: &Path,
    manifest: Option<&str>,
    width: u32,
    vocab: Option<&Path>,
) -> Result<Box<dyn Offer>, Error> {
    let reads = tessera_frontend_settings::current_reads();
    let release = crate::release::open_with_vocab(path, manifest, vocab, reads)?;
    wrap_release(path, release.width(width), reads)
}

fn wrap_release(
    path: &Path,
    release: crate::Release,
    reads: Reads,
) -> Result<Box<dyn Offer>, Error> {
    let overrides = release.dense_overrides().to_vec();
    wrap_exlr8_mtp(path, &overrides, Box::new(release), reads)
}

fn open_exlr8(path: &Path, manifest: Option<&str>, reads: Reads) -> tessera_checkpoint::Opened {
    (!path.is_file() && crate::is_release(path))
        .then(|| wrap_release(path, crate::open_with(path, manifest, reads)?, reads))
}

tessera_checkpoint::loader!(tessera_checkpoint::SPECIFIC, open_exlr8);
