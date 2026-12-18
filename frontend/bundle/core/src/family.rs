//! Vision and host-embed helpers that model families share.

use crate::Overrides;
use crate::names::Rule;
use std::error::Error;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tessera_checkpoint::{Offer, Shards};
use tessera_engine::{PleConfig, PleRowFormat, TrellisScales};

pub type VisionOffer = (Option<PathBuf>, Box<dyn Offer>);

/// Locates vision weights from `--vision-path`, `sidecars`, or `dir`.
pub fn vision_offer(
    dir: &Path,
    manifest: Option<&str>,
    overrides: &Overrides,
    sidecars: &[&str],
    sentinel: &str,
) -> Result<Option<VisionOffer>, Box<dyn Error + Send + Sync>> {
    let has = |o: &dyn Offer| o.slices().iter().any(|s| s.name == sentinel);
    if let Some(path) = overrides.vision_path()
        && path != Path::new("auto")
        && !path.as_os_str().is_empty()
    {
        if path == Path::new("off") || path == Path::new("none") {
            return Ok(None);
        }
        let offer = tessera_checkpoint::open(path, None)?;
        if !has(offer.as_ref()) {
            return Err(format!("{}: missing {sentinel}", path.display()).into());
        }
        return Ok(Some((Some(path.to_path_buf()), offer)));
    }
    for rel in sidecars {
        let sidecar = dir.join(rel);
        if sidecar.is_file()
            && let Ok(offer) = tessera_checkpoint::open(&sidecar, None)
            && has(offer.as_ref())
        {
            return Ok(Some((Some(sidecar), offer)));
        }
    }
    if let Ok(offer) = tessera_checkpoint::open(dir, manifest)
        && has(offer.as_ref())
    {
        return Ok(Some((None, offer)));
    }
    Ok(None)
}

/// Loads vision tower weights and pins from a `DecoderVision` descriptor.
pub fn pull_vision(
    vis: &crate::DecoderVision,
    sidecars: &[&str],
    sentinel: &str,
    graph: tessera_engine::Graph,
    depth: u64,
    rules: &[crate::names::Rule],
) -> Result<(crate::LoadedVision, Box<dyn Offer>), Box<dyn Error + Send + Sync>> {
    let mut ov = Overrides::default();
    if let Some(p) = &vis.vision_path {
        ov.set_vision_path(p.clone());
    }
    let m = vis.manifest.as_deref();
    let (_, offer) = vision_offer(&vis.dir, m, &ov, sidecars, sentinel)?
        .ok_or("missing vision weights in checkpoint")?;
    let (raw, pins) = crate::pull_raw(&graph, offer.as_ref(), depth, &[rules], &|_| None)?;
    let weights = raw.into_iter().map(crate::Loaded::into_weight).collect();
    let loaded = crate::LoadedVision {
        graph,
        weights,
        pins,
        newline: None,
        pos_embed: None,
    };
    Ok((loaded, offer))
}

/// Where a decoder's vision tower lives and its prompt defaults.
pub struct Tower<'a> {
    pub kind: &'static str,
    pub sidecars: &'a [&'a str],
    pub sentinel: &'a str,
    pub pixels: (usize, usize),
}

/// Describes a vision tower with `factor`-pixel merged blocks, if present.
pub fn vision_desc(
    ask: &crate::arch::Ask,
    t: &Tower,
    factor: usize,
    [pos_grid, image_token]: [usize; 2],
) -> Result<Option<crate::DecoderVision>, Box<dyn Error + Send + Sync>> {
    let (min_pixels, max_pixels) = pixel_bounds(ask.dir, t.pixels);
    let found = vision_offer(ask.dir, ask.manifest, ask.overrides, t.sidecars, t.sentinel)?;
    let Some((vision_path, _)) = found else {
        return Ok(None);
    };
    Ok(Some(crate::DecoderVision {
        kind: t.kind,
        dir: ask.dir.to_path_buf(),
        vision_path,
        manifest: ask.manifest.map(str::to_string),
        json: ask.json.to_string(),
        pos_grid,
        min_pixels,
        max_pixels,
        image_token: image_token as u32,
        max_merged: (max_pixels / (factor * factor).max(1)).max(1),
        max_hw: None,
    }))
}

/// Reads image pixel bounds from `preprocessor_config.json`, if present.
pub fn pixel_bounds(dir: &Path, defaults: (usize, usize)) -> (usize, usize) {
    let Ok(text) = std::fs::read_to_string(dir.join("preprocessor_config.json")) else {
        return defaults;
    };
    let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) else {
        return defaults;
    };
    let min_px = v["min_pixels"]
        .as_u64()
        .or_else(|| v["size"]["shortest_edge"].as_u64())
        .map(|n| n as usize)
        .unwrap_or(defaults.0);
    let max_px = v["max_pixels"]
        .as_u64()
        .or_else(|| v["size"]["longest_edge"].as_u64())
        .map(|n| n as usize)
        .unwrap_or(defaults.1);
    (min_px, max_px)
}

/// Host cache capacity in rows for token embeddings.
pub const EMBED_CACHE_ROWS: usize = 8192;

fn direct_format(dtype: &str) -> Option<(PleRowFormat, u64)> {
    match dtype {
        "BF16" => Some((PleRowFormat::Bf16, 2)),
        "F32" => Some((PleRowFormat::F32, 4)),
        _ => None,
    }
}

pub fn host_embed_named(
    dir: &Path,
    manifest: Option<&str>,
    user: &[Rule],
    stems: &[&str],
    want: Option<[usize; 2]>,
) -> Result<Option<PleConfig>, Box<dyn Error + Send + Sync>> {
    host_embed_named_vocab(dir, manifest, None, user, stems, want)
}

pub fn host_embed_named_vocab(
    dir: &Path,
    manifest: Option<&str>,
    vocab: Option<&Path>,
    user: &[Rule],
    stems: &[&str],
    want: Option<[usize; 2]>,
) -> Result<Option<PleConfig>, Box<dyn Error + Send + Sync>> {
    if !user.is_empty() || dir.is_file() {
        return Ok(None);
    }
    let span_ok = |s: &[usize], bytes: u64, elem: u64| {
        s.len() == 2
            && want.is_none_or(|w| s == w)
            && (s[0] as u64)
                .checked_mul(s[1] as u64)
                .and_then(|n| n.checked_mul(elem))
                == Some(bytes)
    };
    let direct = |sp: tessera_checkpoint::RawSpan, fmt| {
        let mut cfg = PleConfig::direct(
            sp.path,
            sp.offset,
            fmt,
            sp.shape[0],
            sp.shape[1],
            EMBED_CACHE_ROWS,
        );
        cfg.tables[0].shards[0].file = sp.file;
        cfg
    };
    if tessera_fitq::is_release(dir) {
        return Ok(tessera_fitq::host_embed(dir, want)?);
    }
    if tessera_exlr8::is_release(dir) {
        let release = tessera_exlr8::open_manifest_vocab(dir, manifest, vocab)?;
        for stem in stems {
            let name = format!("{stem}.weight");
            if let Some(sp) = release.raw_location(&name)?
                && let Some((fmt, elem)) = direct_format(&sp.dtype)
                && span_ok(&sp.shape, sp.bytes, elem)
            {
                return Ok(Some(direct(sp, fmt)));
            }
            if let Some(rt) = release.row_trellis(&name)?
                && want.is_none_or(|w| [rt.svh.len(), rt.suh.len()] == w)
            {
                let scales = Arc::new(TrellisScales {
                    suh: rt.suh,
                    svh: rt.svh,
                });
                let mut cfg = PleConfig::row_trellis(
                    rt.span.path,
                    rt.span.offset,
                    rt.k,
                    rt.codebook,
                    scales,
                    EMBED_CACHE_ROWS,
                );
                cfg.tables[0].shards[0].file = rt.span.file;
                return Ok(Some(cfg));
            }
        }
        return Ok(None);
    }
    let shards = Shards::open(dir)?;
    for stem in stems {
        let name = format!("{stem}.weight");
        if let Some(sp) = Offer::raw_span(&shards, &name)?
            && let Some((fmt, elem)) = direct_format(&sp.dtype)
            && span_ok(&sp.shape, sp.bytes, elem)
        {
            return Ok(Some(direct(sp, fmt)));
        }
    }
    Ok(None)
}

const KFLY_MELD_SIDECARS: [&str; 2] = ["dense/kfly-meld.safetensors", "kfly-meld.safetensors"];

/// Parsed KFly target-tap melding sidecar (`kfly-meld.safetensors`).
pub struct KflySidecar {
    pub mode: String,
    pub tap_layers: Vec<u64>,
    pub head_lock: bool,
    pub next_mix: bool,
    pub offer: Box<dyn tessera_checkpoint::Offer>,
}

pub fn read_kfly_sidecar(
    dir: &Path,
    default_taps: &str,
) -> Result<Option<KflySidecar>, Box<dyn Error + Send + Sync>> {
    for rel in KFLY_MELD_SIDECARS {
        let p = dir.join(rel);
        if !p.is_file() {
            continue;
        }
        let file = tessera_checkpoint::File::open(&p)?;
        let mode = file
            .meta("mode")
            .ok_or("kfly-meld missing mode")?
            .to_string();
        let mut tap_layers = Vec::new();
        for tap in file.meta("tap_layers").unwrap_or(default_taps).split(',') {
            let tap = tap.trim();
            tap_layers.push(tap.parse().map_err(|_| format!("kfly-meld tap {tap:?}"))?);
        }
        let head_lock = file.meta("head_lock") == Some("true");
        let next_mix = file.meta("tap_source") == Some("post_next_hc_mix");
        let offer = tessera_checkpoint::open(&p, None)?;
        return Ok(Some(KflySidecar {
            mode,
            tap_layers,
            head_lock,
            next_mix,
            offer,
        }));
    }
    Ok(None)
}
