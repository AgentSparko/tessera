//! Host embedding lookup and weight streaming for DFlash.

use crate::dflash::Overlay;
use std::borrow::Cow;
use std::error::Error;
use std::path::Path;
use tessera_bundle_core::family::read_kfly_sidecar;
use tessera_bundle_core::names::{Rule, embed_slice};
use tessera_bundle_core::repack;
use tessera_bundle_core::{Overrides, Stream};
use tessera_bundle_dense::family::qwen4_exp;
use tessera_checkpoint::{Error as CheckpointError, Offer, Slice, Stored};
use tessera_engine::dflash::{Config, TargetSpec};
use tessera_engine::hf::{HIDDEN, LAYERS, TIED, VOCAB};
use tessera_engine::keys::At;
use tessera_engine::{Graph, PathSeg, Pins, PleConfig, PleRowFormat, Weight};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

/// Target output head gathered by `d2t` row indices.
pub(crate) struct D2tHead<'a> {
    name: String,
    orig_rows: usize,
    ids: &'a [u32],
}

fn gather_d2t_rows<T: Copy>(
    all: &[T],
    orig_rows: usize,
    ids: &[u32],
    name: &str,
) -> std::result::Result<Vec<T>, CheckpointError> {
    if orig_rows == 0 || !all.len().is_multiple_of(orig_rows) {
        return Err(CheckpointError::Format(format!(
            "{name}: d2t head row stride mismatch"
        )));
    }
    let row_len = all.len() / orig_rows;
    let mut out = Vec::with_capacity(ids.len() * row_len);
    for &id in ids {
        let r = id as usize;
        if r >= orig_rows {
            return Err(CheckpointError::Format(format!(
                "{name}: d2t id {r} past {orig_rows} rows"
            )));
        }
        out.extend_from_slice(&all[r * row_len..(r + 1) * row_len]);
    }
    Ok(out)
}

fn d2t_row_slice<'a>(
    ids: &'a [u32],
    (r0, rcnt): (usize, usize),
    name: &str,
) -> std::result::Result<&'a [u32], CheckpointError> {
    let end = r0
        .checked_add(rcnt)
        .filter(|&e| e <= ids.len())
        .ok_or_else(|| {
            CheckpointError::Format(format!(
                "{name}: d2t row range {r0}..+{rcnt} past {}",
                ids.len()
            ))
        })?;
    Ok(&ids[r0..end])
}

impl<'a> D2tHead<'a> {
    pub(crate) fn new(name: String, orig_rows: usize, ids: &'a [u32]) -> Self {
        Self {
            name,
            orig_rows,
            ids,
        }
    }

    pub(crate) fn matches(&self, name: &str) -> bool {
        self.name == name
    }

    pub(crate) fn share_align(&self, src: &dyn Offer) -> Option<[usize; 2]> {
        src.share_align(&self.name)
            .and_then(|[_, in_a]| (in_a != 1).then_some([1, in_a]))
    }

    pub(crate) fn floats(&self, src: &dyn Offer) -> std::result::Result<Vec<f32>, CheckpointError> {
        gather_d2t_rows(
            &src.floats(&self.name)?,
            self.orig_rows,
            self.ids,
            &self.name,
        )
    }

    pub(crate) fn float_rows(
        &self,
        src: &dyn Offer,
        rows: (usize, usize),
    ) -> std::result::Result<Vec<f32>, CheckpointError> {
        let sub = d2t_row_slice(self.ids, rows, &self.name)?;
        gather_d2t_rows(&src.floats(&self.name)?, self.orig_rows, sub, &self.name)
    }

    pub(crate) fn packed(&self, src: &dyn Offer) -> std::result::Result<Vec<u8>, CheckpointError> {
        gather_d2t_rows(
            &src.packed(&self.name)?,
            self.orig_rows,
            self.ids,
            &self.name,
        )
    }

    pub(crate) fn packed_rows(
        &self,
        src: &dyn Offer,
        rows: (usize, usize),
    ) -> std::result::Result<Vec<u8>, CheckpointError> {
        let sub = d2t_row_slice(self.ids, rows, &self.name)?;
        gather_d2t_rows(&src.packed(&self.name)?, self.orig_rows, sub, &self.name)
    }

    pub(crate) fn packed_axis(
        &self,
        src: &dyn Offer,
        axis: u32,
        range: (usize, usize),
    ) -> std::result::Result<Vec<u8>, CheckpointError> {
        match axis {
            0 => self.packed_rows(src, range),
            1 => gather_d2t_rows(
                &src.packed_axis(&self.name, 1, range)?,
                self.orig_rows,
                self.ids,
                &self.name,
            ),
            _ => self.packed(src),
        }
    }

    pub(crate) fn packed_axes(
        &self,
        src: &dyn Offer,
        axis0: (usize, usize),
        (inner_axis, start, count): (u32, usize, usize),
    ) -> std::result::Result<Vec<u8>, CheckpointError> {
        let sub = d2t_row_slice(self.ids, axis0, &self.name)?;
        let raw = match inner_axis {
            1 => src.packed_axis(&self.name, 1, (start, count))?,
            _ => src.packed(&self.name)?,
        };
        gather_d2t_rows(&raw, self.orig_rows, sub, &self.name)
    }
}

/// Streamed drafter weights, cut per rank on load.
pub(crate) struct DraftWeights {
    pub(crate) graph: Graph,
    pub(crate) draft: Box<dyn Offer>,
    pub(crate) target: Box<dyn Offer>,
    pub(crate) rules: Vec<Rule>,
    pub(crate) pins: Pins,
    pub(crate) map: Option<fn(&[PathSeg], Weight) -> Weight>,
    pub(crate) d2t: Option<Vec<u32>>,
}

impl Stream for DraftWeights {
    fn stream(
        &self,
        shares: &dyn Fn(u32) -> Option<tessera_engine::WeightShare>,
        take: &mut dyn FnMut(u32, Weight) -> Result<()>,
    ) -> Result<()> {
        let combined = Overlay::with_d2t(
            self.draft.as_ref(),
            self.target.as_ref(),
            self.d2t.as_deref(),
        );
        repack::stream(
            &self.graph,
            &combined,
            &self.rules,
            &self.pins,
            shares,
            &mut |at, w| {
                let w = match self.map {
                    Some(f) => f(&self.graph.weights[at as usize].path, w),
                    None => w,
                };
                take(at, w)
            },
        )
    }
}

/// Whether the drafter checkpoint carries per-head Q/K norms.
pub(crate) fn has_norms(slices: &[Slice]) -> bool {
    slices
        .iter()
        .any(|s| s.name.contains("q_norm") || s.name.contains("q.norm"))
}

/// Drafter KV capacity for sliding-window models.
pub(crate) fn draft_context(context: u64, sliding_window: Option<u64>) -> u64 {
    sliding_window.map_or(context, |w| {
        context.min(w.saturating_add(32_768).next_power_of_two())
    })
}

/// Host cache capacity in rows for DFlash token embeddings.
const DRAFT_EMBED_CACHE_ROWS: usize = 2048;

/// Resolves a direct `PleConfig` for `embed`, if eligible.
pub(crate) fn host_embed(
    config: &Config,
    overrides: &Overrides,
    user: &[Rule],
    offer: &dyn Offer,
    rules: &[Rule],
) -> Result<Option<PleConfig>> {
    if overrides.uses_device_embed()
        || !user.is_empty()
        || config.tied
        || (config.tiered_head.is_some() && config.bridge.is_some())
    {
        return Ok(None);
    }
    let want = [config.stack.vocab as usize, config.stack.hidden as usize];
    let slices = offer.slices();
    let Some(slice) = embed_slice(&slices, &[rules], want) else {
        return Ok(None);
    };
    let (want_dt, fmt, elem) = if slice.stored == Stored::BF16 {
        ("BF16", PleRowFormat::Bf16, 2u64)
    } else if slice.stored == Stored::F32 {
        ("F32", PleRowFormat::F32, 4u64)
    } else {
        return Ok(None);
    };
    let Some(sp) = offer.raw_span(&slice.name)? else {
        return Ok(None);
    };
    let need = (want[0] as u64)
        .checked_mul(want[1] as u64)
        .and_then(|n| n.checked_mul(elem));
    if sp.dtype != want_dt || sp.shape != want || need != Some(sp.bytes) {
        return Ok(None);
    }
    let mut cfg = PleConfig::direct(
        sp.path,
        sp.offset,
        fmt,
        want[0],
        want[1],
        DRAFT_EMBED_CACHE_ROWS,
    );
    cfg.tables[0].shards[0].file = sp.file;
    Ok(Some(cfg))
}

pub(crate) fn is_stacked_bridge(s: &Slice) -> bool {
    s.shape.len() == 3
        && (s.name.ends_with("early_read_weights") || s.name.ends_with("feature_write_weights"))
}

pub(crate) fn take_part<T: Copy>(data: &[T], index: usize, count: usize) -> Vec<T> {
    let chunk = data.len() / count;
    data[index * chunk..(index + 1) * chunk].to_vec()
}

fn has_index(name: &str) -> bool {
    name.split(['.', '_', '-'])
        .any(|p| p.parse::<usize>().is_ok())
}

pub(crate) fn is_embed_norm(name: &str) -> bool {
    let stem = name.strip_suffix(".weight").unwrap_or(name);
    (stem == "embed_norm" || stem.ends_with(".embed_norm")) && !has_index(name)
}

pub(crate) fn is_head(name: &str) -> bool {
    let stem = name.strip_suffix(".weight").unwrap_or(name);
    (name.contains("lm_head")
        || name.starts_with("output.")
        || stem == "unembed"
        || stem.ends_with(".unembed"))
        && !has_index(name)
}

pub(crate) fn is_embed(name: &str) -> bool {
    !is_head(name)
        && !is_embed_norm(name)
        && !name.contains("visual")
        && !name.contains("vision")
        && (name.contains("embed") || name.contains("embd") || name.contains("wte"))
        && !has_index(name)
}

/// Verifies a drafter's `target_vocab` override against `target_dir` and `draft_dir`.
pub(crate) fn resolve_target_vocab(
    target_dir: &std::path::Path,
    draft_dir: &std::path::Path,
    raw_draft_dir: &std::path::Path,
    tv: &tessera_engine::dflash::TargetVocab,
) -> Result<std::path::PathBuf> {
    let hint = "refusing to load drafter against mismatched target vocab (drop --draft to serve the target model alone)";
    let Some((rel, base_path)) = tessera_exlr8::vocab_file(target_dir) else {
        return Err(format!(
            "target_vocab: target {} has no exlr8 vocabulary shard ({hint})",
            target_dir.display()
        )
        .into());
    };
    // Header-only snapshots skip content hashes.
    if !tessera_exlr8::is_headers(target_dir) {
        let sidecar = target_dir.join("hashes").join(format!("{rel}.sha256"));
        tessera_exlr8::verify_sha256(&base_path, &tv.base_sha256, Some(&sidecar))
            .map_err(|e| format!("target_vocab base check failed: {e} ({hint})"))?;
    }
    let root_path = (raw_draft_dir != draft_dir && raw_draft_dir != target_dir)
        .then(|| raw_draft_dir.join(&tv.file));
    let override_path = draft_dir.join(&tv.file);
    if tessera_exlr8::is_headers(draft_dir) {
        if let Some(root) = root_path.filter(|p| p.is_file()) {
            return Ok(root);
        }
        if override_path.is_file() {
            return Ok(override_path);
        }
        return Err(format!(
            "target_vocab override check failed: {}: file not found ({hint})",
            override_path.display()
        )
        .into());
    }
    let mut root_err = None;
    if let Some(root) = root_path.filter(|p| p.is_file()) {
        match tessera_exlr8::verify_sha256(&root, &tv.sha256, None) {
            Ok(()) => return Ok(root),
            Err(e) => root_err = Some(e),
        }
    }
    match tessera_exlr8::verify_sha256(&override_path, &tv.sha256, None) {
        Ok(()) => Ok(override_path),
        Err(e) => {
            let e = root_err.unwrap_or(e);
            Err(format!("target_vocab override check failed: {e} ({hint})").into())
        }
    }
}

const D2T_NAMES: [&str; 4] = ["d2t", "model.d2t", "d2t.weight", "model.d2t.weight"];
const D2T_FILES: [&str; 4] = [
    "d2t.safetensors",
    "dense/d2t.safetensors",
    "dense/exlr8-vocab.safetensors",
    "model.safetensors",
];

fn decode_d2t_bytes(
    dtype: &str,
    raw: &[u8],
    draft_vocab: usize,
    target_vocab: u64,
    origin: &str,
) -> Result<Vec<u32>> {
    let mut out = Vec::with_capacity(draft_vocab);
    match dtype {
        "U32" => {
            if raw.len() != draft_vocab * 4 {
                return Err(format!("{origin}: d2t byte length mismatch").into());
            }
            for &c in raw.as_chunks::<4>().0 {
                out.push(u32::from_le_bytes(c));
            }
        }
        "I32" => {
            if raw.len() != draft_vocab * 4 {
                return Err(format!("{origin}: d2t byte length mismatch").into());
            }
            for &c in raw.as_chunks::<4>().0 {
                let v = i32::from_le_bytes(c);
                let u =
                    u32::try_from(v).map_err(|_| format!("{origin}: negative d2t token id {v}"))?;
                out.push(u);
            }
        }
        "I64" => {
            if raw.len() != draft_vocab * 8 {
                return Err(format!("{origin}: d2t byte length mismatch").into());
            }
            for &c in raw.as_chunks::<8>().0 {
                let v = i64::from_le_bytes(c);
                let u = u32::try_from(v)
                    .map_err(|_| format!("{origin}: d2t token id {v} out of u32 range"))?;
                out.push(u);
            }
        }
        other => {
            return Err(format!("{origin}: unsupported d2t dtype {other:?}").into());
        }
    }
    if let Some(&bad) = out.iter().find(|&&id| id as u64 >= target_vocab) {
        return Err(
            format!("{origin}: d2t token id {bad} out of target vocab 0..{target_vocab}").into(),
        );
    }
    Ok(out)
}

/// Loads and validates a focused-vocab `d2t` remap table (`[draft_vocab]`).
pub(crate) fn read_d2t(
    draft_dir: &std::path::Path,
    offer: &dyn Offer,
    draft_vocab: u64,
    target_vocab: u64,
) -> Result<Vec<u32>> {
    let want = draft_vocab as usize;
    for rel in D2T_FILES {
        let p = draft_dir.join(rel);
        if !p.is_file() {
            continue;
        }
        let file = tessera_checkpoint::File::open(&p)?;
        for name in D2T_NAMES {
            let Some(shape) = file.shape(name) else {
                continue;
            };
            if shape != [want] {
                return Err(format!("{}: {name} shape {shape:?} != [{want}]", p.display()).into());
            }
            let dtype = file
                .dtype(name)
                .ok_or_else(|| format!("{}: {name} missing dtype", p.display()))?;
            let raw = file.bytes(name)?;
            return decode_d2t_bytes(dtype, &raw, want, target_vocab, &p.display().to_string());
        }
    }
    for name in D2T_NAMES {
        if let Some(sp) = offer.raw_span(name)? {
            if sp.shape != [want] {
                return Err(format!("{name}: shape {:?} != [{want}]", sp.shape).into());
            }
            let file = tessera_checkpoint::File::open(&sp.path)?;
            let raw = file.bytes(name)?;
            return decode_d2t_bytes(
                &sp.dtype,
                &raw,
                want,
                target_vocab,
                &sp.path.display().to_string(),
            );
        }
    }
    Err(format!(
        "draft_vocab_size={draft_vocab} requires a d2t remap tensor in {}",
        draft_dir.display()
    )
    .into())
}

/// Weight-name rules for target-shared embed, head, and embed_norm slices.
pub(crate) fn shared_rules(slices: &[Slice]) -> Vec<Rule> {
    let mut rules = Vec::new();
    let (mut embed, mut head, mut enorm) = (false, false, false);
    for s in slices {
        let stem = s.name.strip_suffix(".weight").unwrap_or(&s.name);
        if !head
            && is_head(&s.name)
            && (stem == "unembed" || stem.ends_with(".unembed") || stem == "output")
        {
            rules.push(("head".into(), stem.into()));
            head = true;
        } else if !embed
            && is_embed(&s.name)
            && (stem.ends_with(".embed")
                || stem == "tok_embeddings"
                || stem.ends_with(".tok_embeddings")
                || stem.ends_with("word_embeddings"))
        {
            rules.push(("embed".into(), stem.into()));
            embed = true;
        } else if !enorm && is_embed_norm(&s.name) {
            rules.push(("embed_norm".into(), stem.into()));
            enorm = true;
        }
    }
    rules
}

/// Reads the target's shared dimensions from `dir/config.json` or `params.json`.
pub(crate) fn target_spec(dir: &Path, overrides: &Overrides) -> Result<TargetSpec> {
    if let Ok((json, arch)) = tessera_bundle_core::arch::read(dir, overrides)
        && arch.name == "mistral5"
    {
        let cfg = tessera_bundle_moe::family::mistral5::parse_config(&json, [1, 1])?;
        return Ok(TargetSpec {
            vocab: cfg.stack.vocab,
            hidden: cfg.stack.hidden,
            layers: cfg.stack.layers,
            tied: false,
        });
    }
    let at = At::top_or_text();
    overrides.config(dir, |k| TargetSpec {
        vocab: k.read(&at, VOCAB),
        hidden: k.read(&at, HIDDEN),
        layers: k.read(&at, LAYERS),
        tied: k.read_or(&at, TIED, false),
    })
}

/// Whether the target exports next-layer mix taps, as Qwen4 does.
pub(crate) fn target_mixes(dir: &Path, overrides: &Overrides) -> Result<bool> {
    Ok(matches!(
        tessera_bundle_core::arch::read(dir, overrides).map(|(_, a)| a.name),
        Ok("qwen4_exp")
    ))
}

/// Whether a Qwen4 target's KFly sidecar melds any of `layers`.
pub(crate) fn target_melds(dir: &Path, layers: &[u64], depth: u64) -> Result<bool> {
    let sidecar = read_kfly_sidecar(dir, qwen4_exp::KFLY_MELD_TAPS)?;
    let melds = |t: &u64| *t < depth && layers.contains(t);
    Ok(sidecar.is_some_and(|sc| sc.tap_layers.iter().any(melds)))
}

/// Resolves a nested `drafter/` subdirectory.
pub(crate) fn resolve_baked_dir<'a>(target: &Path, draft: &'a Path) -> Cow<'a, Path> {
    let b = draft.join("drafter");
    let has_sub = tessera_exlr8::is_release(&b) || b.join("config.json").is_file();
    match has_sub && (draft == target || !draft.join("config.json").is_file()) {
        true => Cow::Owned(b),
        false => Cow::Borrowed(draft),
    }
}

/// Drops stale `markov_rank` if markov tensors are absent.
pub(crate) fn strip_stale_markov(
    over: &mut tessera_bundle_core::Overrides,
    plain: Option<&dyn Offer>,
) {
    if let Some(o) = plain
        && !o.slices().iter().any(|s| s.name.contains("markov_head."))
    {
        over.set("config.json", "markov_rank", 0.into());
    }
}

/// Applies explicit `draft_quant` overrides from config overrides.
pub(crate) fn apply_quant_override(
    over: &tessera_bundle_core::Overrides,
    quant: &mut tessera_engine::dflash::DraftQuant,
) -> Result<()> {
    if let Ok(Some(q)) = over.read("config.json", None, |k| {
        k.prefer::<Option<String>>(&["draft_quant", "dflash_config.quant"], None)
    }) {
        *quant = tessera_engine::dflash::DraftQuant::parse(&q)
            .ok_or_else(|| format!("unknown draft quant `{q}`"))?;
    }
    Ok(())
}
