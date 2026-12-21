//! How an exlr8 file's names become HF names.

use crate::experts;
use crate::format::{self, ROWS, coded, dense_stored, record};
use crate::overlay::View;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;
use std::sync::{Arc, LazyLock};
use tessera_checkpoint::{Error, File};
use tessera_checkpoint::{Offer, Slice, Stored};
use tessera_checkpoint::{StTensor, write_to};
use tessera_engine::trellis;

/// `name` past `stem`, where `stem` is a whole first part.
pub(crate) fn past<'a>(name: &'a str, stem: &str) -> Option<&'a str> {
    let end = name.strip_prefix(stem)?;
    (end.is_empty() || end.starts_with('.')).then_some(end)
}

/// The text before a layer index in `f`'s names.
pub(crate) fn layer_prefix(f: &File) -> Option<String> {
    if let Some(prefix) = f.meta("tensor_prefix") {
        return Some(prefix.into());
    }
    // Else the most common `layers.` stem before a number.
    let slices = f.slices();
    let mut counts: HashMap<&str, usize> = HashMap::new();
    for s in &slices {
        for (at, stem) in s.name.match_indices("layers.") {
            let end = at + stem.len();
            if s.name[end..].starts_with(|c: char| c.is_ascii_digit()) {
                *counts.entry(&s.name[..end]).or_default() += 1;
                break;
            }
        }
    }
    let most = counts.into_iter().max_by_key(|&(stem, n)| (n, stem));
    most.map(|(stem, _)| stem.into())
}

/// One file, and how its names become HF names.
pub(crate) struct Shard {
    pub(crate) file: String,
    pub(crate) prefix: String,
    /// Stems that take other HF names.
    pub(crate) renames: Vec<(String, String)>,
    /// Widths of matrices stored at several, by stem.
    pub(crate) picked: Vec<(String, u32)>,
    /// Whether every tensor is whole, under its own name.
    pub(crate) plain: bool,
}

impl Shard {
    pub(crate) fn new(file: String, prefix: String) -> Self {
        Self {
            file,
            prefix,
            renames: Vec::new(),
            picked: Vec::new(),
            plain: false,
        }
    }

    pub(crate) fn name(&self, local: &str) -> String {
        for (stem, hf) in &self.renames {
            if let Some(end) = past(local, stem) {
                return format!("{hf}{end}");
            }
        }
        format!("{}{local}", self.prefix)
    }

    /// A stem's matrix, or `None` for an unpicked width.
    pub(crate) fn matrix<'a>(&self, stem: &'a str) -> Option<&'a str> {
        let Some((matrix, width)) = stem.rsplit_once(".k") else {
            return Some(stem);
        };
        let Ok(k) = width.parse::<u32>() else {
            return Some(stem);
        };
        self.picked
            .iter()
            .any(|(m, w)| m == matrix && *w == k)
            .then_some(matrix)
    }
}

/// Names in the `dense/` layout.
#[derive(Default)]
pub(crate) struct Dense {
    /// Before a layer's index, from the files' `tensor_prefix`.
    pub(crate) prefix: String,
    /// Whether per-layer dense shards store full HF names (already prefixed).
    pub(crate) dense_full_names: bool,
    /// Prefix added to unrenamed tensors in `VOCAB`.
    pub(crate) vocab_prefix: String,
    /// Vocabulary file stems and their HF names.
    pub(crate) vocab: Vec<(String, String)>,
    /// Single dense file when layers are not split per file.
    pub(crate) single: Option<String>,
    /// Files that hold whole HF names.
    pub(crate) extras: Vec<String>,
    /// Whether the extras hold plain tensors only.
    pub(crate) plain: bool,
    /// The manifest's width for each `(layer, matrix)` stored at several.
    pub(crate) widths: HashMap<(usize, String), u32>,
    /// Ordered `dense/<OPTION>/` override subdirectories (later wins).
    pub(crate) overrides: Vec<String>,
    /// The manifest's expert widths, by layer and projection.
    pub(crate) experts: experts::Widths,
}

/// Parses validated, unique override directory names.
fn parse_override_list(raw: &serde_json::Value, kind: &str) -> Result<Vec<String>, String> {
    let arr = raw
        .as_array()
        .ok_or_else(|| format!("{kind} overrides must be an array"))?;
    let (mut out, mut seen) = (Vec::with_capacity(arr.len()), HashSet::new());
    for item in arr {
        let name = item
            .as_str()
            .ok_or_else(|| format!("{kind} override must be a string"))?;
        let mut b = name.bytes();
        let ok = b.next().is_some_and(|c| c.is_ascii_alphanumeric())
            && b.all(|c| c.is_ascii_alphanumeric() || matches!(c, b'.' | b'_' | b'-'));
        if !ok {
            return Err(format!("invalid {kind} override {name:?}"));
        }
        if !seen.insert(name) {
            return Err(format!("duplicate {kind} override {name:?}"));
        }
        out.push(name.into());
    }
    Ok(out)
}

/// Parses manifest `ple` override directory name or list.
pub(crate) fn parse_ple_field(raw: &serde_json::Value) -> Result<Vec<String>, String> {
    match raw {
        serde_json::Value::Null => Ok(Vec::new()),
        serde_json::Value::String(_) => {
            parse_override_list(&serde_json::Value::Array(vec![raw.clone()]), "ple")
        }
        serde_json::Value::Array(_) => parse_override_list(raw, "ple"),
        _ => Err("ple must be a string or array".into()),
    }
}

/// Per-layer, per-matrix dense width selections.
pub(crate) type DenseWidths = BTreeMap<usize, BTreeMap<String, u32>>;

/// Parses manifest `dense` overrides and per-layer width map.
pub(crate) fn parse_dense_field(
    raw: &serde_json::Value,
) -> Result<(Vec<String>, DenseWidths), String> {
    let (mut overrides, mut widths) = (Vec::new(), DenseWidths::new());
    match raw {
        serde_json::Value::Null => {}
        serde_json::Value::Array(_) => overrides = parse_override_list(raw, "dense")?,
        serde_json::Value::Object(map) => {
            for (key, value) in map {
                if key == "overrides" {
                    overrides = parse_override_list(value, "dense")?;
                    continue;
                }
                let layer: usize = key.parse().map_err(|_| format!("layer {key}"))?;
                let Some(matrices) = value.as_object() else {
                    continue;
                };
                let entry = widths.entry(layer).or_default();
                for (m, k) in matrices {
                    let k = k.as_u64().ok_or_else(|| format!("{layer}.{m} width"))?;
                    entry.insert(m.clone(), k as u32);
                }
            }
        }
        _ => return Err("dense must be an array or layer map".into()),
    }
    Ok((overrides, widths))
}

/// Resolves `base_file` through ordered `overrides` (later wins).
pub(crate) fn resolve_dense_in(
    overrides: &[String],
    base_file: &str,
    exists: impl Fn(&str) -> bool,
) -> String {
    if let Some(stem) = base_file
        .strip_prefix("dense/")
        .filter(|s| !s.contains('/'))
        && let Some(c) = overrides
            .iter()
            .rev()
            .map(|o| format!("dense/{o}/{stem}"))
            .find(|c| exists(c))
    {
        return c;
    }
    base_file.into()
}

/// Validates local `dense/<opt>/` directories exist and hold shards.
pub(crate) fn check_local_dense_overrides(
    dir: &Path,
    overrides: &[String],
    src: &str,
) -> Result<(), Error> {
    for opt in overrides {
        if !dir.join("dense").join(opt).is_dir() {
            return Err(Error::Format(format!("{src}: missing dense/{opt}")));
        }
        if dir_stems(dir, &format!("dense/{opt}/")).is_empty() {
            return Err(Error::Format(format!("{src}: empty dense/{opt}")));
        }
    }
    Ok(())
}

/// Layer `layer`'s stored name for `local`, at its picked width.
fn stored_width(widths: &HashMap<(usize, String), u32>, layer: usize, local: &str) -> String {
    let Some((matrix, part)) = local.rsplit_once('.') else {
        return local.into();
    };
    if part == "bias" {
        return local.into();
    }
    match widths.get(&(layer, matrix.to_string())) {
        Some(k) => format!("{matrix}.k{k}.{part}"),
        None => local.into(),
    }
}

/// Base `subdir` followed by active `dense/<opt>/` override directories.
fn dense_dirs(subdir: &str, overrides: &[String]) -> Vec<String> {
    let mut dirs = vec![subdir.into()];
    if subdir == "dense/" {
        dirs.extend(overrides.iter().map(|o| format!("dense/{o}/")));
    }
    dirs
}

/// Sorted layer indices of `exlr8-dense-NNN.safetensors` across `dense/` and overrides.
pub(crate) fn dense_layers(dir: &Path, overrides: &[String]) -> Vec<usize> {
    let mut out = Vec::new();
    for sub in dense_dirs("dense/", overrides) {
        for s in dir_stems(dir, &sub) {
            if let Some(n) = s.strip_prefix("exlr8-dense-")
                && !n.contains('-')
                && let Ok(idx) = n.parse::<usize>()
            {
                out.push(idx);
            }
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// Lists `.safetensors` stems directly in `dir/subdir`.
fn dir_stems(dir: &Path, subdir: &str) -> Vec<String> {
    std::fs::read_dir(dir.join(subdir))
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| {
            e.file_name()
                .to_str()?
                .strip_suffix(".safetensors")
                .map(Into::into)
        })
        .collect()
}

/// Scans `subdir` and active `dense/` overrides for extra shards.
pub(crate) fn scan_extras(dir: &Path, subdir: &str, overrides: &[String]) -> Vec<String> {
    let mut by_stem = BTreeMap::new();
    for sub in dense_dirs(subdir, overrides) {
        for s in dir_stems(dir, &sub) {
            if s.starts_with("exlr8-extra-") || s == "exlr8-mtp" {
                by_stem.insert(s.clone(), format!("{sub}{s}"));
            }
        }
    }
    let mut extras: Vec<String> = by_stem.into_values().collect();
    extras.sort();
    extras
}

/// Appends sorted unique extra shards, replacing matching basenames.
pub(crate) fn merge_extras(dst: &mut Vec<String>, added: &[String]) {
    for extra in added {
        let stem = extra.rsplit('/').next().unwrap_or(extra);
        dst.retain(|prev| prev.rsplit('/').next().unwrap_or(prev) != stem);
        dst.push(extra.clone());
    }
    dst.sort();
}

/// Expert layer indices present under `dir/experts`.
pub(crate) fn expert_layers(dir: &Path) -> Vec<usize> {
    dir_stems(dir, "experts/")
        .into_iter()
        .filter_map(|s| experts::index_layer(&format!("experts/{s}")))
        .collect()
}

fn parse_hf_names(f: &File, label: &str) -> Result<Option<Vec<(String, String)>>, Error> {
    let Some(json) = f.meta("hf_names") else {
        return Ok(None);
    };
    let map: HashMap<String, String> =
        serde_json::from_str(json).map_err(|e| Error::DType(format!("{label} hf_names: {e}")))?;
    Ok(Some(map.into_iter().collect()))
}

impl Dense {
    /// Builds `Dense` metadata from resolved vocab and layer-0 shards.
    pub(crate) fn from_files(
        vocab_file: &File,
        vocab_label: &str,
        single: Option<(String, Option<String>)>,
        first: Option<(Option<String>, bool)>,
        mut extras: Vec<String>,
        overrides: Vec<String>,
    ) -> Result<Self, Error> {
        let full_names = vocab_file.slices().iter().any(|s| {
            s.name.starts_with("model.")
                || s.name.starts_with("llm.")
                || s.name.starts_with("language_model.")
                || s.name.starts_with("tok_embeddings.")
                || s.name.starts_with("mm_embeddings.")
                || s.name.starts_with("wide_residual_readout.")
                || s.name.starts_with("output.")
                || s.name == "lm_head.weight"
        });
        let vocab = match parse_hf_names(vocab_file, vocab_label)? {
            Some(v) => v,
            None if full_names => Vec::new(),
            None => [
                ("embed_tokens", "model.embed_tokens"),
                ("norm", "model.norm"),
                ("lm_head", "lm_head"),
            ]
            .into_iter()
            .map(|(a, b)| (a.into(), b.into()))
            .collect(),
        };
        let (single_path, single_prefix) = single.map_or((None, None), |(p, f)| (Some(p), f));
        extras.extend(single_path.clone());
        extras.sort();
        Ok(Self {
            prefix: single_prefix
                .or_else(|| first.as_ref().and_then(|x| x.0.clone()))
                .unwrap_or_else(|| "model.layers.".into()),
            dense_full_names: single_path.is_none() && first.as_ref().is_some_and(|x| x.1),
            vocab_prefix: if full_names { "" } else { "model." }.into(),
            vocab,
            single: single_path,
            extras,
            overrides,
            ..Self::default()
        })
    }

    /// Builds `Dense` metadata when `exlr8-vocab` is absent (dense-only overlay).
    pub(crate) fn without_vocab(
        single: Option<(String, Option<String>)>,
        first: Option<(Option<String>, bool)>,
        mut extras: Vec<String>,
        overrides: Vec<String>,
    ) -> Self {
        let (single_path, single_prefix) = single.map_or((None, None), |(p, f)| (Some(p), f));
        extras.extend(single_path.clone());
        extras.sort();
        Self {
            prefix: single_prefix
                .or_else(|| first.as_ref().and_then(|x| x.0.clone()))
                .unwrap_or_else(|| "model.layers.".into()),
            dense_full_names: single_path.is_none() && first.as_ref().is_some_and(|x| x.1),
            vocab_prefix: String::new(),
            vocab: Vec::new(),
            single: single_path,
            extras,
            overrides,
            ..Self::default()
        }
    }

    /// Empty dense metadata for multi-group manifests.
    pub(crate) fn empty(prefix: &str) -> Self {
        Self {
            prefix: prefix.into(),
            ..Self::default()
        }
    }

    /// Prefixes `local` when per-layer dense shards store full HF names.
    pub(crate) fn layer_key(&self, layer: usize, local: &str) -> String {
        let head = format!("{}{layer}.", self.prefix);
        if self.dense_full_names && !local.starts_with(&head) {
            format!("{head}{local}")
        } else {
            local.into()
        }
    }

    /// Layer `layer`'s stored name for `local`, at its picked width.
    pub(crate) fn stored(&self, layer: usize, local: &str) -> String {
        self.layer_key(layer, &stored_width(&self.widths, layer, local))
    }

    /// Every shard in this layout, probed by `exists`.
    pub(crate) fn shards(&self, dir: Option<&Path>, exists: impl Fn(&str) -> bool) -> Vec<Shard> {
        let resolve = |base: &str| resolve_dense_in(&self.overrides, base, &exists);
        let vocab_file = resolve("dense/exlr8-vocab");
        let mut out = Vec::new();
        if exists(&vocab_file) {
            out.push(Shard {
                renames: self.vocab.clone(),
                ..Shard::new(vocab_file, self.vocab_prefix.clone())
            });
        }
        for extra in &self.extras {
            out.push(Shard {
                plain: self.plain,
                ..Shard::new(extra.clone(), String::new())
            });
        }
        let layers = match dir {
            Some(dir) => dense_layers(dir, &self.overrides),
            None => {
                let mut found = Vec::new();
                for layer in 0.. {
                    if !exists(&resolve(&format!("dense/exlr8-dense-{layer:03}"))) {
                        break;
                    }
                    found.push(layer);
                }
                for &(layer, _) in self.widths.keys() {
                    let f = resolve(&format!("dense/exlr8-dense-{layer:03}"));
                    if !found.contains(&layer) && exists(&f) {
                        found.push(layer);
                    }
                }
                found.sort_unstable();
                found.dedup();
                found
            }
        };
        for layer in layers {
            let file = resolve(&format!("dense/exlr8-dense-{layer:03}"));
            let mut shard = Shard::new(
                file,
                if self.dense_full_names {
                    String::new()
                } else {
                    format!("{}{layer}.", self.prefix)
                },
            );
            for ((at, matrix), k) in &self.widths {
                if *at == layer {
                    shard.picked.push((self.layer_key(layer, matrix), *k));
                }
            }
            out.push(shard);
        }
        out
    }
}

/// One `model_profile` row of the multi-group layout table.
#[derive(serde::Deserialize)]
struct Profile<'a> {
    #[serde(borrow)]
    names: Vec<&'a str>,
    /// Vocab shard prefix when names are short.
    prefix: &'a str,
    renames: Vec<(&'a str, &'a str)>,
    /// Group name and HF layer prefix.
    groups: Vec<(&'a str, &'a str)>,
}

static PROFILES: LazyLock<Vec<Profile<'static>>> = LazyLock::new(|| {
    serde_json::from_str(include_str!("profiles.json")).expect("exlr8 profiles.json")
});

/// The table row for `name`.
fn profile(name: &str) -> Option<&'static Profile<'static>> {
    PROFILES.iter().find(|p| p.names.contains(&name))
}

/// Whether `group` holds text backbone layers.
fn is_text(group: &str) -> bool {
    matches!(group, "text" | "gdn" | "attn")
}

/// Multi-group dense layout: vocab, global, and per-group layer files.
#[derive(Default)]
pub(crate) struct Groups {
    dir: String,
    groups: &'static [(&'static str, &'static str)],
    vocab_prefix: String,
    vocab: Vec<(String, String)>,
    pub(crate) extras: Vec<String>,
    /// Local layer indices discovered per group, sorted.
    layers: HashMap<&'static str, Vec<usize>>,
    /// Manifest width for each text `(layer, matrix)`.
    pub(crate) widths: HashMap<(usize, String), u32>,
    /// Ordered `dense/<OPTION>/` override subdirectories (later wins).
    pub(crate) overrides: Vec<String>,
    /// Manifest expert widths, by layer and projection.
    pub(crate) experts: experts::Widths,
}

impl Groups {
    /// Default root layout when opening lazily before reading files.
    pub(crate) fn fallback() -> Self {
        let eg2 = profile("embedding_gemma2").expect("embedding_gemma2 profile");
        Self {
            groups: &eg2.groups,
            vocab_prefix: eg2.prefix.into(),
            ..Self::default()
        }
    }

    /// Reads a multi-group layout from its vocab shard metadata.
    pub(crate) fn read(f: &File, dir: &str) -> Result<Option<Self>, Error> {
        let name = match f.meta("model_profile").unwrap_or("") {
            "" if dir.is_empty() => "embedding_gemma2",
            name => name,
        };
        let Some(p) = profile(name) else {
            return Ok(None);
        };
        let slices = f.slices();
        let has_short = slices.iter().any(|s| {
            !s.name.starts_with("model.")
                && !s.name.starts_with("lm_head.")
                && !s.name.starts_with("__pad")
        });
        let full = slices.iter().any(|s| s.name.starts_with("model."))
            || (!has_short && slices.iter().any(|s| s.name == "lm_head.weight"));
        let (vocab, vocab_prefix) = match parse_hf_names(f, "exlr8-vocab")? {
            Some(v) => (v, String::new()),
            None if full => (Vec::new(), String::new()),
            None => (
                p.renames
                    .iter()
                    .map(|(a, b)| ((*a).into(), (*b).into()))
                    .collect(),
                p.prefix.into(),
            ),
        };
        Ok(Some(Self {
            dir: dir.into(),
            groups: &p.groups,
            vocab_prefix,
            vocab,
            ..Self::default()
        }))
    }

    /// Scans local shards for extras and per-group layer indices.
    pub(crate) fn scan_dir(&mut self, root: &Path) {
        self.extras = scan_extras(root, &self.dir, &self.overrides);
        self.layers.clear();
        for sub in dense_dirs(&self.dir, &self.overrides) {
            for stem in dir_stems(root, &sub) {
                if let Some((grp, n)) = stem
                    .strip_prefix("exlr8-dense-")
                    .and_then(|r| r.rsplit_once('-'))
                    && let Ok(idx) = n.parse()
                    && let Some(&(g, _)) = self.groups.iter().find(|&&(g, _)| g == grp)
                {
                    self.layers.entry(g).or_default().push(idx);
                }
            }
        }
        self.layers.values_mut().for_each(|v| {
            v.sort_unstable();
            v.dedup();
        });
    }

    /// Resolves `base` through active dense override subdirectories.
    fn resolve(&self, base: &str, exists: impl Fn(&str) -> bool) -> String {
        resolve_dense_in(&self.overrides, base, exists)
    }

    fn layer_file(&self, group: &str, layer: usize, exists: &impl Fn(&str) -> bool) -> String {
        let base = format!("{}exlr8-dense-{group}-{layer:03}", self.dir);
        self.resolve(&base, exists)
    }

    /// Stem of the vocabulary shard file.
    pub(crate) fn vocab_file(&self, exists: impl Fn(&str) -> bool) -> String {
        self.resolve(&format!("{}exlr8-vocab", self.dir), exists)
    }

    /// Prefix of the text tower's layers.
    pub(crate) fn text_prefix(&self) -> Option<&'static str> {
        self.groups
            .iter()
            .find_map(|&(g, p)| is_text(g).then_some(p))
    }

    /// Whether a text backbone layer shard exists.
    pub(crate) fn has_text(&self, layer: usize, has: impl Fn(&str) -> bool) -> bool {
        self.groups
            .iter()
            .any(|&(g, _)| is_text(g) && has(&self.layer_file(g, layer, &has)))
    }

    /// Rejects manifest tensor overrides targeting single-group dense shards.
    pub(crate) fn check_overrides<'a>(
        &self,
        names: impl IntoIterator<Item = &'a str>,
        source: &str,
    ) -> Result<(), Error> {
        let in_dense = self.dir == "dense/";
        let unsupported = names.into_iter().any(|n| {
            n.starts_with("dense.")
                || (!in_dense && (n.starts_with("vocab.") || n.starts_with("extra.")))
        });
        if unsupported {
            return Err(Error::Format(format!(
                "{source}: manifest overrides targeting dense/ shards are unsupported for multi-group layouts"
            )));
        }
        Ok(())
    }

    /// File holding `name`, and its stored name inside it.
    pub(crate) fn place(
        &self,
        name: &str,
        exists: impl Fn(&str) -> bool,
        has_tensor: impl Fn(&str, &str) -> bool,
    ) -> (String, String) {
        let mut fallback = None;
        for &(group, prefix) in self.groups {
            if let Some(rest) = name.strip_prefix(prefix)
                && let Some((layer, local)) = rest.split_once('.')
                && let Ok(layer) = layer.parse::<usize>()
            {
                let file = self.layer_file(group, layer, &exists);
                let stored = match group {
                    "text" | "gdn" | "attn" => stored_width(&self.widths, layer, local),
                    _ => local.into(),
                };
                if has_tensor(&file, &stored) {
                    return (file, stored);
                }
                fallback.get_or_insert((file, stored));
            }
        }
        if let Some(pair) = fallback {
            // Layer-prefixed tensors shipped whole sit in extras shards.
            let shipped = self.extras.iter().find(|e| has_tensor(e, name));
            return shipped.map_or(pair, |e| (e.clone(), name.into()));
        }
        let vocab = self.vocab_file(&exists);
        for (stem, hf) in &self.vocab {
            if let Some(end) = past(name, hf) {
                return (vocab, format!("{stem}{end}"));
            }
        }
        if let Some(local) = name.strip_prefix(&self.vocab_prefix)
            && has_tensor(&vocab, local)
        {
            return (vocab, local.into());
        }
        for extra in &self.extras {
            if has_tensor(extra, name) {
                return (extra.clone(), name.into());
            }
        }
        let global = format!("{}exlr8-dense-global-000", self.dir);
        (self.resolve(&global, &exists), name.into())
    }

    /// Every shard in this layout, probed by `exists`.
    pub(crate) fn shards(&self, exists: impl Fn(&str) -> bool) -> Vec<Shard> {
        let mut out = vec![Shard {
            renames: self.vocab.clone(),
            ..Shard::new(self.vocab_file(&exists), self.vocab_prefix.clone())
        }];
        for idx in 0.. {
            let file = self.resolve(&format!("{}exlr8-dense-global-{idx:03}", self.dir), &exists);
            if !exists(&file) {
                break;
            }
            out.push(Shard::new(file, String::new()));
        }
        for extra in &self.extras {
            out.push(Shard::new(extra.clone(), String::new()));
        }
        for &(group, prefix) in self.groups {
            let push = |layer: usize| {
                let file = self.layer_file(group, layer, &exists);
                let mut shard = Shard::new(file, format!("{prefix}{layer}."));
                if is_text(group) {
                    shard.picked.extend(
                        self.widths
                            .iter()
                            .filter(|&(&(at, _), _)| at == layer)
                            .map(|((_, m), &k)| (m.clone(), k)),
                    );
                }
                out.push(shard);
            };
            match self.layers.get(group) {
                Some(found) => found.iter().copied().for_each(push),
                None => (0..)
                    .take_while(|&l| exists(&self.layer_file(group, l, &exists)))
                    .for_each(push),
            }
        }
        out
    }
}

/// A shard's slices, keeping each matrix in its compact form.
pub(crate) fn offered(f: &File, shard: &Shard) -> Result<Vec<Slice>, Error> {
    let raw = f.slices();
    let mut out = Vec::new();
    for s in &raw {
        let Some(stem) = s.name.strip_suffix(".record") else {
            continue;
        };
        let Some(matrix) = shard.matrix(stem) else {
            continue;
        };
        let name = |part: &str| shard.name(&format!("{matrix}.{part}"));
        let plain = View::plain(f);
        let r = record(plain, stem);
        let rows = r.as_ref().is_ok_and(|r| r.format == ROWS);
        let side = |s: &str| f.shape(&format!("{stem}.{s}")).filter(|_| !rows);
        let (Some(suh), Some(svh)) = (side("suh"), side("svh")) else {
            // Other formats decode to the HF weight.
            if let Ok(r) = r {
                let whole = Slice::new(name("weight"), vec![r.out, r.inp], dense_stored(&r));
                out.push(whole);
            }
            continue;
        };
        let bad = |why: String| Error::Format(format!("{stem}: {why}"));
        let (&[inp], &[outp]) = (suh, svh) else {
            return Err(bad(format!("suh {suh:?} and svh {svh:?} are not vectors")));
        };
        let Ok((tensor, book)) = coded(plain, &format!("{stem}.trellis")) else {
            continue;
        };
        let Some(entries) = f.shape(&tensor) else {
            continue;
        };
        let bits = match entries {
            &[rows, cols] => rows.checked_mul(cols).and_then(|n| n.checked_mul(32)),
            _ => None,
        };
        let k4 = bits
            .zip(inp.checked_mul(outp).filter(|&n| n > 0))
            .and_then(|(b, n)| u32::try_from(b / n).ok());
        let Some(k4) = k4 else {
            let why = format!("{tensor} {entries:?} does not fit a [{outp}, {inp}] matrix");
            return Err(bad(why));
        };
        let Some(form) = trellis::form_for_quarter(k4, book) else {
            continue;
        };
        // Keep the matrix packed, its rotations beside the codes.
        let whole = trellis::turned_for_quarter(k4, book).map_or(Stored::F32, Stored::Form);
        let parts = [
            ("weight", vec![outp, inp], whole),
            ("codes", vec![outp, inp], Stored::Form(form)),
            ("suh", vec![inp], Stored::F16),
            ("svh", vec![outp], Stored::F16),
        ];
        for (part, shape, stored) in parts {
            out.push(Slice::new(name(part), shape, stored));
        }
    }
    // Each matrix's stored parts, then codebook-named codes.
    let parts = [
        "record", "checksum", "trellis", "rows", "suh", "svh", "fp8", "scale", "q8", "s8", "q4",
        "s4", "q2", "s2", "e8m0", "bf16", "fp32",
    ];
    let part = |n: &str| {
        n.rsplit_once('.').is_some_and(|(stem, end)| {
            parts.contains(&end) && f.shape(&format!("{stem}.record")).is_some()
        }) || n.contains(".trellis.")
            || n.contains(".rows.")
            || n.starts_with("__pad")
    };
    for s in raw {
        let kept = shard.plain && !s.name.starts_with("__pad");
        if kept || !part(&s.name) {
            out.push(Slice {
                name: shard.name(&s.name),
                ..s
            });
        }
    }
    Ok(out)
}

/// Validates or composes `vocab` against manifest overlays on `shard`.
pub(crate) fn compose_vocab(
    shard: &str,
    pairs: &[(&str, &str)],
    (ov_file, base, vocab, vocab_path): (&File, &File, &File, &Path),
    headers: bool,
    mut ensure_finite: impl FnMut(&str) -> Result<(), Error>,
) -> Result<Option<Arc<File>>, Error> {
    let vp = vocab_path.display();
    let mut conflicts = Vec::new();
    for &(stored, full) in pairs {
        let err = |m| Error::Format(format!("overlay {full}: {m} target vocab override {vp}"));
        let (v_dt, v_sh) = (vocab.dtype(stored), vocab.shape(stored));
        if v_dt.is_none() || v_sh.is_none() {
            return Err(err("absent from"));
        }
        if v_dt != base.dtype(stored) || v_sh != base.shape(stored) {
            return Err(err("shape or dtype mismatch in"));
        }
        if headers {
            continue;
        }
        let data_diff = base.bytes(stored)? != vocab.bytes(stored)?;
        let mut cksum_diff = false;
        if let Some((stem, _)) = stored.rsplit_once('.') {
            let ck = format!("{stem}.checksum");
            cksum_diff = base.shape(&ck) != vocab.shape(&ck)
                || base.dtype(&ck) != vocab.dtype(&ck)
                || (base.shape(&ck).is_some() && base.bytes(&ck)? != vocab.bytes(&ck)?);
        }
        if data_diff || cksum_diff {
            conflicts.push((stored, full, data_diff));
        }
    }
    if conflicts.is_empty() {
        return Ok(None);
    }
    let bad = || {
        let (s, full, dd) = conflicts[0];
        let stem = s.rsplit_once('.').map_or(s, |p| p.0);
        let (k, n) = if dd { ("tensor", s) } else { ("matrix", stem) };
        Error::Format(format!(
            "conflict on {shard}.safetensors {k} '{n}': both manifest ({full}) and target vocab override ({vp}) modify it"
        ))
    };
    let ok_c = |&(s, _, d): &(&str, &str, bool)| s == "norm.weight" || (s == "lm_head.scale" && !d);
    let need_fp8 = conflicts.iter().any(|&(s, _, _)| s == "lm_head.scale");
    if !conflicts.iter().all(ok_c) {
        return Err(bad());
    }
    let Some(signs) = sign_mask(base, vocab, need_fp8)? else {
        return Err(bad());
    };
    let Some(&(_, full, _)) = conflicts.iter().find(|&&(s, _, _)| s == "norm.weight") else {
        return Ok(None);
    };
    ensure_finite(full)?;
    let (Some(dt), Some(sh)) = (ov_file.dtype(full), ov_file.shape(full)) else {
        return Err(Error::Missing(full.into()));
    };
    let (mut bytes, elem) = (ov_file.bytes(full)?, if dt == "F32" { 4 } else { 2 });
    if base.dtype("norm.weight") != Some(dt) || signs.len().checked_mul(elem) != Some(bytes.len()) {
        return Err(bad());
    }
    for (c, &f) in bytes.chunks_exact_mut(elem).zip(&signs) {
        c[elem - 1] ^= u8::from(f) << 7;
    }
    let st = [StTensor::new("norm.weight", dt, sh.to_vec(), &bytes)];
    let mut buf = Vec::new();
    write_to(&mut buf, &BTreeMap::new(), &st)?;
    Ok(Some(Arc::new(File::from_memory(buf)?)))
}

/// Sign mask if `vocab` only flips `norm.weight` and `lm_head`.
fn sign_mask(base: &File, vocab: &File, need_fp8: bool) -> Result<Option<Vec<bool>>, Error> {
    let same = |k: &str, dts: &[&str], w: &[usize]| {
        let ok_dt = |x| vocab.dtype(k) == Some(x) && dts.contains(&x);
        base.shape(k) == Some(w) && vocab.shape(k) == Some(w) && base.dtype(k).is_some_and(ok_dt)
    };
    let (Some(dt), Some(&[h])) = (base.dtype("norm.weight"), base.shape("norm.weight")) else {
        return Ok(None);
    };
    let elem = match dt {
        "BF16" | "F16" => 2,
        "F32" => 4,
        _ => return Ok(None),
    };
    if h == 0 || !same("norm.weight", &[dt], &[h]) {
        return Ok(None);
    }
    let (bn, vn) = (base.bytes("norm.weight")?, vocab.bytes("norm.weight")?);
    if bn.len() != h * elem || vn.len() != h * elem {
        return Ok(None);
    }
    let mut signs = Vec::with_capacity(h);
    for (a, b) in bn.chunks_exact(elem).zip(vn.chunks_exact(elem)) {
        let diff = a[elem - 1] ^ b[elem - 1];
        if a[..elem - 1] != b[..elem - 1] || (diff != 0x00 && diff != 0x80) {
            return Ok(None);
        }
        signs.push(diff == 0x80);
    }
    let rec = |f: &File| match record(View::plain(f), "lm_head") {
        Err(Error::Missing(_)) => Ok(None),
        r => r.map(Some),
    };
    let (Some(br), Some(vr)) = (rec(base)?, rec(vocab)?) else {
        return Ok(None);
    };
    let bad_h = br != vr || br.out == 0 || br.inp != h;
    if bad_h || !signs.iter().any(|&s| s) || (need_fp8 && br.format != format::FP8_ROW) {
        return Ok(None);
    }
    let out = br.out;
    let fp8 = same("lm_head.scale", &["F32"], &[out])
        && same("lm_head.fp8", &["U8", "F8_E4M3"], &[out, h]);
    let (tensor, mel) = match br.format {
        format::FP8_ROW
            if fp8 && base.bytes("lm_head.scale")? == vocab.bytes("lm_head.scale")? =>
        {
            ("lm_head.fp8", 1usize)
        }
        format::BF16 if same("lm_head.bf16", &["BF16"], &[out, h]) => ("lm_head.bf16", 2),
        format::FP32 if same("lm_head.fp32", &["F32"], &[out, h]) => ("lm_head.fp32", 4),
        _ => return Ok(None),
    };
    let rb = h.checked_mul(mel);
    let total = rb.and_then(|r| (out as u64).checked_mul(r as u64));
    if total != Some(base.byte_len(tensor)?) || total != Some(vocab.byte_len(tensor)?) {
        return Ok(None);
    }
    let (rb, mut mask) = (h * mel, vec![0u8; h * mel]);
    for (j, &f) in signs.iter().enumerate() {
        mask[j * mel + mel - 1] = u8::from(f) << 7;
    }
    let chunk = ((8usize << 20) / rb).clamp(1, out);
    let (mut bb, mut vb) = (vec![0u8; chunk * rb], vec![0u8; chunk * rb]);
    let ((mw, mt), u) = (mask.as_chunks::<8>(), u64::from_ne_bytes);
    for row in (0..out).step_by(chunk) {
        let (n, off) = (chunk.min(out - row) * rb, (row as u64) * (rb as u64));
        base.read_into(tensor, off, &mut bb[..n])?;
        vocab.read_into(tensor, off, &mut vb[..n])?;
        for (br, vr) in bb[..n].chunks_exact(rb).zip(vb[..n].chunks_exact(rb)) {
            let ((bw, bt), (vw, vt)) = (br.as_chunks::<8>(), vr.as_chunks::<8>());
            let diff_w = |((&a, &b), &m)| (u(a) ^ u(b)) != u(m);
            let diff_t = |((&a, &b), &m)| (a ^ b) != m;
            if bw.iter().zip(vw).zip(mw).any(diff_w) || bt.iter().zip(vt).zip(mt).any(diff_t) {
                return Ok(None);
            }
        }
    }
    Ok(Some(signs))
}
