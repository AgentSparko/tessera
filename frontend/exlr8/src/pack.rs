//! Parallel packing helpers for exlr8 block and fp8-row matrices.

use crate::format::coded;
use crate::overlay::View;
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use tessera_checkpoint::{Error, File, Offer, OfferOverlay, Shards, Slice, Stored};
use tessera_checkpoint::{e4m3_lut, for_row_strips, narrow};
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

const RAW_SUF: [&str; 5] = [".weight", ".weight_packed", "_blocks", ".qs", ".q8"];
const SC_A: [&str; 4] = [".scale", ".scales", "_scale", "_scales"];
const SC_B: [&str; 3] = ["_scale_inv", "_scale_2", ".sc"];

fn needs_quant(s: &Slice) -> bool {
    let n = s.name.as_str();
    (n.starts_with("mtp.")
        && (n.ends_with(".gate_up_proj")
            || n.ends_with(".gate_up_proj.weight")
            || (s.shape.len() == 3 && !n.ends_with(".weight") && n.ends_with("_proj"))))
        || (s.stored == Stored::Other && RAW_SUF.iter().any(|suf| n.ends_with(suf)))
}

/// Whether a shard holds quantizable weights or companion scale tensors.
fn quant_shard(prefix: &str, f: &File) -> bool {
    f.slices().into_iter().any(|mut s| {
        if !prefix.is_empty() {
            s.name = format!("{prefix}{}", s.name);
        }
        needs_quant(&s) || SC_A.iter().chain(&SC_B).any(|suf| s.name.ends_with(suf))
    })
}

/// Wraps raw quantized or fused-3D EXLR8 shards through `Quant`.
fn wrap_exlr8_quant(dir: &Path, release: crate::Release) -> Result<Box<dyn Offer>, Error> {
    if !release.slices().iter().any(needs_quant) {
        return Ok(Box::new(release));
    }
    let (mut files, mut overrides) = (Vec::new(), HashMap::new());
    {
        let (shards, opened) = (release.shards(), release.files.lock().expect("exlr8 files"));
        for s in shards.into_iter().filter(|s| s.renames.is_empty()) {
            let Some(f) = opened.get(&s.file).filter(|f| quant_shard(&s.prefix, f)) else {
                continue;
            };
            if let Some(ov) = &release.overlay {
                ov.shard_overrides(&s.file, &s.prefix, f, &mut overrides)?;
            }
            files.push((s.prefix, Arc::clone(f)));
        }
    }
    let shards = Shards::from_prefixed(files, overrides);
    let Some((q, hidden)) = tessera_checkpoint::quant_overlay(dir, shards) else {
        return Ok(Box::new(release));
    };
    let drop = move |n: &str, _: &HashSet<String>| hidden.contains(n);
    Ok(Box::new(OfferOverlay::with_filter(
        q,
        Box::new(release),
        drop,
    )))
}

/// Native non-exlr8 `.safetensors` shards sitting directly in `dir`.
fn native_shard_paths(dir: &Path) -> Vec<std::path::PathBuf> {
    let mut paths: Vec<_> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.extension().is_some_and(|x| x == "safetensors")
                && p.file_name().and_then(|n| n.to_str()).is_some_and(|name| {
                    !name.starts_with("exlr8-") && name != "model-nonexperts.safetensors"
                })
        })
        .collect();
    paths.sort();
    paths
}

/// Plain tensor span from native shards sitting directly in `dir`.
pub(crate) fn native_raw_span(
    dir: &Path,
    name: &str,
    reads: Reads,
) -> Result<Option<tessera_checkpoint::RawSpan>, Error> {
    let paths = native_shard_paths(dir);
    if paths.is_empty() {
        return Ok(None);
    }
    let files = paths
        .iter()
        .map(|p| File::open_with(p, reads))
        .collect::<Result<Vec<_>, _>>()?;
    let shards = Shards::from_files(files);
    Offer::raw_span(&shards, name)
}

/// Overlays exlr8 tensors on native shards in `dir`.
fn overlay_native_shards(
    dir: &Path,
    top: Box<dyn Offer>,
    reads: Reads,
) -> Result<Box<dyn Offer>, Error> {
    let paths = native_shard_paths(dir);
    if paths.is_empty() {
        return Ok(top);
    }
    let files = paths
        .iter()
        .map(|p| File::open_with(p, reads))
        .collect::<Result<Vec<_>, _>>()?;
    let base = tessera_checkpoint::quant_wrap(dir, Shards::from_files(files))?;
    Ok(Box::new(OfferOverlay::new(top, base)))
}

fn is_layer_tensor(name: &str) -> bool {
    name.match_indices("layers.")
        .any(|(at, stem)| name[at + stem.len()..].starts_with(|c: char| c.is_ascii_digit()))
}

/// Overlays an external exlr8 `dense/` directory on top of `base`.
pub fn overlay_dense(
    base: Box<dyn Offer>,
    overlay: &Path,
    manifest: Option<&str>,
) -> Result<Box<dyn Offer>, Error> {
    if overlay.is_file() || !crate::is_release(overlay) {
        return Err(Error::Format(format!(
            "{}: dense overlay must be an exlr8 directory with dense/ shards",
            overlay.display()
        )));
    }
    let reads = tessera_frontend_settings::current_reads();
    let release = crate::open_with(overlay, manifest, reads)?;
    let has_vocab = overlay.join("exlr8-vocab.safetensors").is_file()
        || overlay.join("dense/exlr8-vocab.safetensors").is_file()
        || release.dense_overrides().iter().any(|opt| {
            overlay
                .join(format!("dense/{opt}/exlr8-vocab.safetensors"))
                .is_file()
        });
    if has_vocab {
        return Err(Error::Format(format!(
            "{}: dense overlay must not contain exlr8-vocab.safetensors",
            overlay.display()
        )));
    }
    let top = wrap_exlr8_quant(overlay, release)?;
    let slices = top.slices();
    if let Some(bad) = slices.iter().find(|s| !is_layer_tensor(&s.name)) {
        return Err(Error::Format(format!(
            "{}: dense overlay must contain body layers only (found {})",
            overlay.display(),
            bad.name
        )));
    }
    if slices.is_empty() {
        return Err(Error::Format(format!(
            "{}: dense overlay needs at least one dense layer tensor",
            overlay.display()
        )));
    }
    Ok(Box::new(OfferOverlay::new(top, base)))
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
    let top = wrap_exlr8_quant(path, release)?;
    overlay_native_shards(path, top, reads)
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
    let top = wrap_exlr8_quant(path, release.width(width))?;
    overlay_native_shards(path, top, reads)
}

fn open_exlr8(path: &Path, manifest: Option<&str>, reads: Reads) -> tessera_checkpoint::Opened {
    (!path.is_file() && crate::is_release(path)).then(|| {
        let top = wrap_exlr8_quant(path, crate::open_with(path, manifest, reads)?)?;
        overlay_native_shards(path, top, reads)
    })
}

tessera_checkpoint::loader!(tessera_checkpoint::SPECIFIC, open_exlr8);

const SCALE_BLOCK: usize = 128;

/// Whether `local` names a routed expert scale table.
pub(crate) fn is_routed_scale(local: &str) -> bool {
    matches!(
        local,
        "experts.gate.su"
            | "experts.gate.sv"
            | "experts.up.su"
            | "experts.up.sv"
            | "experts.down.su"
            | "experts.down.sv"
    )
}

/// Index key, logical width, and block size for a scale.
fn scale_meta(
    local: &str,
    s: crate::experts::Sizes,
    k2: u32,
) -> Result<(String, usize, usize), Error> {
    let tag = crate::experts::width_tag(k2);
    match local {
        "experts.gate.su" | "experts.up.su" => {
            let p = &local["experts.".len()..local.len() - 3];
            Ok((format!("{tag}.{p}.su_block"), s.hidden, SCALE_BLOCK))
        }
        "experts.gate.sv" | "experts.up.sv" => {
            let p = &local["experts.".len()..local.len() - 3];
            Ok((format!("{tag}.{p}.svh"), s.ffn, 1))
        }
        "experts.down.su" => Ok((format!("{tag}.down.suh"), s.ffn, 1)),
        "experts.down.sv" => Ok((format!("{tag}.down.sv_block"), s.hidden, SCALE_BLOCK)),
        _ => Err(Error::Missing(local.into())),
    }
}

/// Reads an index scale tensor as raw f16 bytes.
fn read_f16_bytes(idx: crate::overlay::View<'_>, key: &str) -> Result<Vec<u8>, Error> {
    match idx.dtype(key) {
        Some("F16") => idx.bytes(key),
        Some(other) => Err(Error::DType(format!(
            "{key}: expected F16 scale, got {other}"
        ))),
        None => Err(Error::Missing(key.into())),
    }
}

/// Compact f16 or block-128 f16 routed scale bytes, optionally sliced.
pub(crate) fn routed_scale(
    idx: crate::overlay::View<'_>,
    local: &str,
    s: crate::experts::Sizes,
    k2: u32,
    mix: Option<&[u32]>,
    cut: crate::experts::Cut,
) -> Result<Vec<u8>, Error> {
    if let Some(widths) = mix
        && widths.len() != s.experts
    {
        return Err(Error::Format(format!(
            "{local}: {} widths for {} experts",
            widths.len(),
            s.experts
        )));
    }
    let (_, cols, block) = scale_meta(local, s, mix.map_or(k2, |w| w[0]))?;
    let stored_cols = cols / block;
    let row_bytes = stored_cols * 2;
    let (e_first, e_count) = cut.experts.unwrap_or((0, s.experts));
    let (c_first, c_count) = match cut.inner {
        Some((1, f, c)) if f.is_multiple_of(block) && c.is_multiple_of(block) => {
            (f / block, c / block)
        }
        _ => (0, stored_cols),
    };
    if e_first.saturating_add(e_count) > s.experts || c_first.saturating_add(c_count) > stored_cols
    {
        return Err(Error::Format(format!("{local}: scale slice out of bounds")));
    }
    let take = c_count * 2;
    let Some(widths) = mix else {
        let (key, _, _) = scale_meta(local, s, k2)?;
        let raw = read_f16_bytes(idx, &key)?;
        if raw.len() != s.experts * row_bytes {
            return Err(Error::Format(format!(
                "{local}: expected {} scale bytes, got {}",
                s.experts * row_bytes,
                raw.len()
            )));
        }
        if c_first == 0 && c_count == stored_cols {
            let from = e_first * row_bytes;
            return Ok(raw[from..from + e_count * row_bytes].to_vec());
        }
        let mut out = Vec::with_capacity(e_count * take);
        for e in e_first..e_first + e_count {
            let from = e * row_bytes + c_first * 2;
            out.extend_from_slice(&raw[from..from + take]);
        }
        return Ok(out);
    };
    let mut out = vec![0u8; e_count * take];
    let kept = &widths[e_first..e_first + e_count];
    for k in crate::experts::distinct(kept) {
        let (key, _, _) = scale_meta(local, s, k)?;
        let raw = read_f16_bytes(idx, &key)?;
        if raw.len() != s.experts * row_bytes {
            return Err(Error::Format(format!(
                "{local}: expected {} scale bytes, got {}",
                s.experts * row_bytes,
                raw.len()
            )));
        }
        for (i, &w) in kept.iter().enumerate() {
            if w != k {
                continue;
            }
            let src = (e_first + i) * row_bytes + c_first * 2;
            out[i * take..(i + 1) * take].copy_from_slice(&raw[src..src + take]);
        }
    }
    Ok(out)
}
