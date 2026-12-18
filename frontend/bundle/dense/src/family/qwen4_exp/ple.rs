//! Host PLE table loading for Qwen4 checkpoints.

use super::{LM, PLAIN, find_host_embed, parse_config};
use serde::Deserialize;
use std::collections::HashMap;
use std::error::Error;
use std::path::{Path, PathBuf};
use tessera_bundle_core::Weights;
use tessera_bundle_core::arch::Ask;
use tessera_checkpoint::{Error as CpError, Offer, Shards};
use tessera_engine::qwen4_exp::Ple;
use tessera_engine::{PleConfig, PleRowFormat, PleShard, PleTable};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

#[derive(Deserialize)]
struct PleMeta {
    dim: usize,
    dtype: Option<String>,
    row_bytes: Option<usize>,
    scale: Option<f32>,
}

fn ple_format(meta: &PleMeta) -> Result<(PleRowFormat, usize)> {
    let dim = meta.dim;
    if dim == 0 {
        return Err("PLE dim must be positive".into());
    }
    let check_fixed = |min: usize, label: &str| -> Result<()> {
        if let Some(rb) = meta.row_bytes
            && rb != min
        {
            return Err(format!("PLE {label} row_bytes {rb} != {min}").into());
        }
        Ok(())
    };
    let check_stride = |min: usize, label: &str| -> Result<usize> {
        let stride = meta.row_bytes.unwrap_or(min);
        if stride < min {
            return Err(format!("PLE {label} row_bytes {stride} < {min}").into());
        }
        Ok(stride)
    };
    let fmt = match meta.dtype.as_deref().unwrap_or("bf16") {
        "bf16" => {
            check_fixed(dim * 2, "bf16")?;
            PleRowFormat::Bf16
        }
        "fp8" => {
            check_fixed(dim, "fp8")?;
            let sc = meta
                .scale
                .filter(|s| s.is_finite() && *s > 0.0)
                .ok_or("PLE fp8 requires finite positive scale")?;
            PleRowFormat::Fp8(sc)
        }
        "fp8_row" => PleRowFormat::Fp8RowScale {
            stride: check_stride(dim + 2, "fp8_row")?,
        },
        "nf4_row" => {
            if !dim.is_multiple_of(2) {
                return Err(format!("PLE nf4_row dim {dim} must be even").into());
            }
            PleRowFormat::Nf4RowScale {
                stride: check_stride(dim / 2 + 2, "nf4_row")?,
            }
        }
        other => return Err(format!("unknown PLE dtype {other}").into()),
    };
    Ok((fmt, dim))
}

fn splitmix64(mut v: u64) -> u64 {
    v = v.wrapping_add(0x9E37_79B9_7F4A_7C15);
    v = (v ^ (v >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    v = (v ^ (v >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    v ^ (v >> 31)
}

fn ple_multipliers(layer_idx: usize, seed: u64, ngram_size: usize, vocab_size: u64) -> Vec<i64> {
    let half = ((i64::MAX as u64 / vocab_size.max(1)) / 2).max(1);
    let base = seed.wrapping_add(10_007u64.wrapping_mul(layer_idx as u64));
    (0..ngram_size)
        .map(|i| {
            let val = base.wrapping_add(0x9E37_79B9_7F4A_7C15u64.wrapping_mul((i + 1) as u64));
            (2 * (splitmix64(val) % half) + 1) as i64
        })
        .collect()
}

fn mod_pow(base: u64, mut exp: u64, modulus: u64) -> u64 {
    let (mut acc, mut b, m) = (1u128, u128::from(base % modulus), u128::from(modulus));
    while exp > 0 {
        if exp & 1 == 1 {
            acc = (acc * b) % m;
        }
        (b, exp) = ((b * b) % m, exp >> 1);
    }
    acc as u64
}

fn is_prime(n: u64) -> bool {
    const W: [u64; 12] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];
    if n < 2 || W.iter().any(|&p| n != p && n.is_multiple_of(p)) {
        return false;
    }
    if W.contains(&n) {
        return true;
    }
    let s = (n - 1).trailing_zeros();
    let d = (n - 1) >> s;
    'next: for a in W {
        let mut x = mod_pow(a, d, n);
        if x == 1 || x == n - 1 {
            continue;
        }
        for _ in 1..s {
            x = ((u128::from(x) * u128::from(x)) % u128::from(n)) as u64;
            if x == n - 1 {
                continue 'next;
            }
        }
        return false;
    }
    true
}

fn nth_prime_after(start: u64, n: usize) -> u64 {
    (start.saturating_add(1)..)
        .filter(|&c| is_prime(c))
        .nth(n - 1)
        .expect("prime search overflow")
}

fn ple_vocab_sizes(layer_idx: usize, heads: usize, base: u64) -> Vec<i64> {
    let mut prime = base.saturating_sub(1);
    (0..heads)
        .map(|h| {
            prime = nth_prime_after(prime, if h == 0 { layer_idx * heads + 1 } else { 1 });
            prime as i64
        })
        .collect()
}

fn prefix_sums(sizes: &[i64]) -> Vec<i64> {
    sizes
        .iter()
        .scan(0i64, |total, &s| {
            let p = *total;
            *total += s;
            Some(p)
        })
        .collect()
}

fn missing_tensor(err: &(dyn Error + Send + Sync + 'static)) -> bool {
    match err.downcast_ref::<CpError>() {
        Some(CpError::Missing(_)) | None => true,
        Some(CpError::Io(io)) => io.kind() == std::io::ErrorKind::NotFound,
        Some(_) => false,
    }
}

pub(super) fn split_ngram_parts(json: &str) -> Result<Option<usize>> {
    let v: serde_json::Value = serde_json::from_str(json)?;
    let raw = v
        .pointer("/text_config/split_ngram_parts")
        .or_else(|| v.get("split_ngram_parts"));
    match raw {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(val) => Ok(Some(
            val.as_u64()
                .filter(|&n| n > 0)
                .ok_or_else(|| format!("invalid split_ngram_parts: {val}"))? as usize,
        )),
    }
}

fn read_scale(shards: &Shards, stem: &str) -> Result<Option<f32>> {
    for suffix in ["weight_scale", "weight_scale_inv"] {
        let name = format!("{stem}.{suffix}");
        if shards.shape(&name).is_some() {
            let vals = shards.floats(&name)?;
            let &[s] = vals.as_slice() else {
                return Err(format!("non-scalar FP8 scale {name}").into());
            };
            if !s.is_finite() {
                return Err(format!("non-finite FP8 scale {name}").into());
            }
            return Ok(Some(s));
        }
    }
    Ok(None)
}

fn u8_row_format(shards: &Shards, name: &str) -> Result<(PleRowFormat, usize)> {
    let fmt = shards
        .meta(name, "ple_row_format")
        .ok_or_else(|| format!("missing ple_row_format metadata for {name}"))?;
    let raw_dim = shards
        .meta(name, "ple_row_dim")
        .ok_or_else(|| format!("missing ple_row_dim metadata for {name}"))?;
    let row_dim = raw_dim
        .parse::<usize>()
        .ok()
        .filter(|&d| d > 0)
        .ok_or_else(|| format!("invalid ple_row_dim {raw_dim:?} for {name}"))?;
    let row_fmt = match fmt {
        "fp8_row" => PleRowFormat::Fp8RowScale {
            stride: row_dim
                .checked_add(2)
                .ok_or_else(|| format!("PLE fp8_row dim {row_dim} overflow for {name}"))?,
        },
        "nf4_row" => {
            if !row_dim.is_multiple_of(2) {
                return Err(format!("PLE nf4_row dim {row_dim} must be even for {name}").into());
            }
            PleRowFormat::Nf4RowScale {
                stride: row_dim / 2 + 2,
            }
        }
        other => return Err(format!("unsupported ple_row_format {other:?} for {name}").into()),
    };
    Ok((row_fmt, row_dim))
}

fn load_ple_shards(
    shards: &Shards,
    base: &str,
    entries: &[(Option<usize>, String)],
) -> Result<(Vec<PleShard>, PleRowFormat, usize)> {
    let dt0 = shards.dtype(&entries[0].1).unwrap_or("");
    let parent_sc = match dt0 == "F8_E4M3" {
        true => read_scale(shards, &format!("{base}.ngram_embedding"))?,
        false => None,
    };
    let u8_spec = match dt0 == "U8" {
        true => Some(u8_row_format(shards, &entries[0].1)?),
        false => None,
    };
    let mut format = match dt0 {
        "F32" => PleRowFormat::F32,
        "BF16" => PleRowFormat::Bf16,
        "F8_E4M3" => PleRowFormat::Fp8(parent_sc.unwrap_or(0.0)),
        "U8" => u8_spec.expect("u8_spec").0,
        other => return Err(format!("unsupported PLE dtype {other} for {}", entries[0].1).into()),
    };
    let (mut out, mut row_dim) = (Vec::with_capacity(entries.len()), 0usize);
    for (idx, name) in entries {
        let Some(&[rows, dim]) = shards.shape(name) else {
            return Err(format!("missing or non-2D {name}").into());
        };
        if rows == 0 || dim == 0 {
            return Err(format!("empty PLE shard {name}").into());
        }
        if shards.dtype(name).unwrap_or("") != dt0 {
            return Err(format!("PLE shard {name} dtype mismatch ({dt0})").into());
        }
        if let Some((want_fmt, want_dim)) = u8_spec {
            let (sh_fmt, sh_dim) = u8_row_format(shards, name)?;
            if sh_fmt != want_fmt || sh_dim != want_dim {
                return Err(format!("PLE shard {name} metadata mismatch").into());
            }
            let want_stride = want_fmt.disk_bytes(want_dim);
            if dim != want_stride {
                return Err(format!("PLE shard {name} stride {dim} != {want_stride}").into());
            }
            row_dim = want_dim;
        } else {
            if row_dim != 0 && dim != row_dim {
                return Err(format!("PLE shard {name} width {dim} != {row_dim}").into());
            }
            row_dim = dim;
        }
        let (path, offset, byte_len) = shards
            .location(name)
            .ok_or_else(|| format!("missing location for {name}"))?;
        if u8_spec.is_some() && rows.checked_mul(dim).map(|n| n as u64) != Some(byte_len) {
            return Err(format!("PLE shard {name} byte length mismatch").into());
        }
        let mut shard = PleShard::new(path.to_path_buf(), offset, rows as u64);
        if dt0 == "F8_E4M3" && parent_sc.is_none() {
            let i = idx.ok_or_else(|| format!("missing FP8 scale for {name}"))?;
            let sc = read_scale(shards, &format!("{base}.ngram_embedding.shard_{i}"))?
                .ok_or_else(|| format!("missing FP8 scale for {name}"))?;
            if i == 0 {
                format = PleRowFormat::Fp8(sc);
            }
            shard = shard.with_fp8_scale(sc);
        }
        out.push(shard);
    }
    Ok((out, format, row_dim))
}

fn find_sharded(
    names: &[String],
    base: &str,
    split_parts: Option<usize>,
) -> Result<Vec<(Option<usize>, String)>> {
    let prefix = format!("{base}.ngram_embedding.shard_");
    let mut found: Vec<(usize, String)> = Vec::new();
    for name in names {
        if let Some(mid) = name
            .strip_prefix(&prefix)
            .and_then(|s| s.strip_suffix(".weight"))
        {
            let ok = mid.bytes().all(|b| b.is_ascii_digit());
            let idx = ok
                .then(|| mid.parse::<usize>().ok())
                .flatten()
                .ok_or_else(|| format!("invalid PLE shard index in {name}"))?;
            found.push((idx, name.clone()));
        }
    }
    found.sort_by_key(|(idx, _)| *idx);
    if let Some((want, (_, name))) = found.iter().enumerate().find(|(w, (i, _))| i != w) {
        return Err(format!("non-contiguous PLE shard {name} (want {want})").into());
    }
    if let Some(w) = split_parts.filter(|&w| !found.is_empty() && found.len() != w) {
        let n = found.len();
        return Err(format!("found {n} PLE shards for {base}, want {w}").into());
    }
    Ok(found.into_iter().map(|(i, n)| (Some(i), n)).collect())
}

/// Cached per-directory safetensors handles for PLE table lookup.
#[derive(Default)]
pub(super) struct PleCache(HashMap<PathBuf, Option<(Shards, Vec<String>)>>);

impl PleCache {
    fn open(&mut self, dir: &Path) -> Result<Option<&(Shards, Vec<String>)>> {
        if !self.0.contains_key(dir) {
            let entry = match Shards::open(dir) {
                Ok(s) => {
                    let names = s.slices().into_iter().map(|sl| sl.name).collect();
                    Some((s, names))
                }
                Err(CpError::Missing(_)) => None,
                Err(CpError::Io(io)) if io.kind() == std::io::ErrorKind::NotFound => None,
                Err(e) => return Err(e.into()),
            };
            self.0.insert(dir.to_path_buf(), entry);
        }
        Ok(self.0.get(dir).and_then(Option::as_ref))
    }
}

pub(super) fn check_ple_opts(dir: &Path, opts: &[String]) -> Result<()> {
    for opt in opts {
        let sub = dir.join("ple").join(opt);
        if !sub.is_dir() {
            return Err(format!("missing PLE override directory ple/{opt}").into());
        }
        let has_data = std::fs::read_dir(&sub)?
            .flatten()
            .map(|e| e.path())
            .any(|p| {
                p.is_file()
                    && p.extension()
                        .is_some_and(|x| x == "safetensors" || x == "bin")
            });
        if !has_data {
            return Err(format!("empty PLE override directory ple/{opt}").into());
        }
    }
    Ok(())
}

fn load_bin(stem: &Path, ple: &Ple) -> Result<Option<(Vec<PleShard>, PleRowFormat, usize)>> {
    let bin = stem.with_extension("bin");
    if !bin.is_file() {
        return Ok(None);
    }
    let meta = stem.with_extension("json");
    let md = meta.display();
    let (format, row_dim) = match std::fs::read_to_string(&meta) {
        Ok(t) => {
            let parsed = serde_json::from_str::<PleMeta>(&t).map_err(|e| format!("{md}: {e}"))?;
            ple_format(&parsed).map_err(|e| format!("{md}: {e}"))?
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => (
            PleRowFormat::Bf16,
            ple.dim as usize / (ple.heads as usize).max(1),
        ),
        Err(e) => return Err(format!("{md}: {e}").into()),
    };
    let sh = PleShard::from_file(bin, 0, format.disk_bytes(row_dim))?;
    Ok(Some((vec![sh], format, row_dim)))
}

fn load_dir(
    cache: &mut PleCache,
    dir: &Path,
    bases: [&str; 2],
    split_parts: Option<usize>,
) -> Result<Option<(Vec<PleShard>, PleRowFormat, usize)>> {
    let Some((shards, names)) = cache.open(dir)? else {
        return Ok(None);
    };
    for base in bases {
        let single = format!("{base}.ngram_embedding.weight");
        if shards.location(&single).is_some() {
            return Ok(Some(load_ple_shards(shards, base, &[(None, single)])?));
        }
        let list = find_sharded(names, base, split_parts)?;
        if !list.is_empty() {
            return Ok(Some(load_ple_shards(shards, base, &list)?));
        }
    }
    Ok(None)
}

/// Locates one PLE table across option, `ple/` and root dirs.
pub(super) fn ple_table(
    dir: &Path,
    cache: &mut PleCache,
    opts: &[String],
    layer: u64,
    ple: &Ple,
    bases: [&str; 2],
    split_parts: Option<usize>,
) -> Result<(Vec<PleShard>, PleRowFormat, usize)> {
    let file = format!("exlr8-ple-L{layer:03}");
    for opt in opts.iter().rev() {
        let sub = dir.join("ple").join(opt);
        if let Some(found) = load_bin(&sub.join(&file), ple)? {
            return Ok(found);
        }
        if let Some(found) = load_dir(cache, &sub, bases, split_parts)? {
            return Ok(found);
        }
    }
    let ple_dir = dir.join("ple");
    if let Some(found) = load_bin(&ple_dir.join(&file), ple)? {
        return Ok(found);
    }
    if let Some(found) = load_dir(cache, &ple_dir, bases, split_parts)? {
        return Ok(found);
    }
    if let Some(found) = load_dir(cache, dir, bases, split_parts)? {
        return Ok(found);
    }
    let (bd, b0) = (ple_dir.join(format!("{file}.bin")), bases[0]);
    Err(format!(
        "missing PLE table {} and {b0}.ngram_embedding",
        bd.display()
    )
    .into())
}

/// Host PLE tables and optional host token embeddings.
pub(crate) fn ple(ask: &Ask, weights: &Weights) -> Result<Option<PleConfig>> {
    let cfg = parse_config(ask.json, ask.sizes)?;
    let embed_cfg = find_host_embed(ask.dir, ask.manifest, ask.user, ask.overrides, &cfg)?;
    let Some(ple) = &cfg.ple else {
        return Ok(embed_cfg);
    };
    let Weights::Streamed(release) = weights else {
        return Err("PLE hash parameters need the open release".into());
    };
    let opts = tessera_exlr8::manifest_ple(ask.dir, ask.manifest)?;
    check_ple_opts(ask.dir, &opts)?;
    let (split_parts, heads, dil) = (
        split_ngram_parts(ask.json)?,
        ple.heads as usize,
        ple.dilation as usize,
    );
    let (mut cache, mut tables) = (
        PleCache::default(),
        Vec::with_capacity(ple.layers.len() + usize::from(embed_cfg.is_some())),
    );
    for (ple_idx, &layer) in ple.layers.iter().enumerate() {
        let tail = format!("layers.{layer}.ple.ple_embedding");
        let (lm_base, plain_base) = (format!("{LM}.{tail}"), format!("{PLAIN}.{tail}"));
        let bases = [lm_base.as_str(), plain_base.as_str()];
        let (shards, format, row_dim) = if let Some(found) = bases
            .iter()
            .find_map(|b| tessera_fitq::ple_tables(ask.dir, b).transpose())
            .transpose()?
        {
            found
        } else {
            ple_table(ask.dir, &mut cache, &opts, layer, ple, bases, split_parts)?
        };
        if row_dim.checked_mul(heads) != Some(ple.dim as usize) {
            let dim = ple.dim;
            return Err(
                format!("PLE rows of {row_dim} over {heads} heads do not make {dim}").into(),
            );
        }
        let read_opt = |field: &str, want: usize| -> Result<Option<Vec<i64>>> {
            for base in bases {
                match release.i64s(&format!("{base}.{field}")) {
                    Ok(v) if v.len() == want => return Ok(Some(v)),
                    Ok(v) => {
                        return Err(format!("{field} has {} values, want {want}", v.len()).into());
                    }
                    Err(e) if missing_tensor(&*e) => continue,
                    Err(e) => return Err(e),
                }
            }
            Ok(None)
        };
        let multipliers = read_opt("layer_multipliers", dil)?
            .unwrap_or_else(|| ple_multipliers(ple_idx, ple.seed, dil, cfg.stack.vocab));
        let vocab_sizes = read_opt("ngram_heads_vocab_sizes", heads)?
            .unwrap_or_else(|| ple_vocab_sizes(ple_idx, heads, ple.ngram_vocab_size_base));
        let offsets =
            read_opt("ngram_heads_offsets", heads)?.unwrap_or_else(|| prefix_sums(&vocab_sizes));
        tables.push(PleTable {
            shards,
            format,
            multipliers,
            offsets,
            vocab_sizes,
            token_map: None,
            row_dim: None,
            cache_rows: None,
            trellis: None,
        });
    }
    if let Some(mut emb) = embed_cfg {
        let mut table = emb.tables.remove(0);
        table.row_dim = Some(emb.row_dim);
        table.cache_rows = Some(emb.cache_rows);
        tables.push(table);
    }
    let row_dim = ple.dim as usize / heads.max(1);
    Ok(Some(PleConfig {
        tables,
        pad_token: cfg.eos_token,
        stop_at_eos: true,
        row_dim,
        cache_rows: PleConfig::DEFAULT_CACHE_ROWS,
    }))
}
