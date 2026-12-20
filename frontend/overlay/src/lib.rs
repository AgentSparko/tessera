//! Generic weight overlays: LoRA, spectral edits, deltas and replacements.

mod graph;
#[cfg(test)]
mod graph_test;
mod keys;
pub mod merge;
mod offer;
#[cfg(test)]
mod overlay_test;
mod spec;

pub use graph::{GraphOverlay, apply_overlays};
pub use keys::{KEY_MAPPERS, KeyMapper, mapped_targets, scatter};
pub use offer::{LoraOffer, OverlayOffer};
pub use spec::{Apply, LoraSpec, Mode, OverlayConfig, OverlaySpec, glob_match};

use merge::{LoadedTerm, LowRankData, Side, SliceOp, source_row, transpose_2d};
use std::collections::HashMap;
use std::error::Error;
use std::path::Path;
use std::sync::Arc;
use tessera_checkpoint::{Error as CpError, File, Offer, Slice, Torch};
use tessera_engine::form::F32_FORM;
use tessera_engine::{Graph, PathSeg, Pins};

pub(crate) type Failure = Box<dyn Error + Send + Sync>;

enum Source {
    Safetensors(File),
    Torch(Torch),
}

impl Source {
    fn open(path: &Path) -> Result<Self, Failure> {
        let ext = path.extension().and_then(|e| e.to_str());
        if matches!(ext, Some("pt" | "pth" | "bin")) {
            Ok(Self::Torch(Torch::open(path)?))
        } else {
            Ok(Self::Safetensors(File::open(path)?))
        }
    }

    fn slices(&self) -> Vec<Slice> {
        match self {
            Self::Safetensors(f) => f.slices(),
            Self::Torch(t) => t.slices(),
        }
    }

    fn shape(&self, name: &str) -> Option<&[usize]> {
        match self {
            Self::Safetensors(f) => f.shape(name),
            Self::Torch(t) => t.shape(name),
        }
    }

    fn floats(&self, name: &str) -> Result<Vec<f32>, CpError> {
        match self {
            Self::Safetensors(f) => f.floats(name),
            Self::Torch(t) => t.floats(name),
        }
    }

    fn i64s(&self, name: &str) -> Result<Vec<i64>, CpError> {
        match self {
            Self::Safetensors(f) => f.i64s(name),
            Self::Torch(t) => t.i64s(name),
        }
    }

    fn scalar(&self, name: &str) -> Option<f64> {
        match self {
            Self::Safetensors(_) => None,
            Self::Torch(t) => t.scalar(name),
        }
    }

    fn meta(&self, key: &str) -> Option<&str> {
        match self {
            Self::Safetensors(f) => f.meta(key),
            Self::Torch(_) => None,
        }
    }
}

/// One parsed operation inside an overlay file.
#[derive(Clone, Debug)]
pub enum EntryKind {
    LowRank {
        a: String,
        b: String,
        rank: usize,
        in_dim: usize,
        out_dim: usize,
        scale: f32,
    },
    Spectral {
        q: String,
        dim: usize,
        rank: usize,
        alpha: f32,
    },
    Diff {
        name: String,
        shape: Vec<usize>,
        scale: f32,
    },
    Replace {
        name: String,
        shape: Vec<usize>,
    },
}

/// One overlay entry targeting a named model stem.
#[derive(Clone, Debug)]
pub struct OverlayEntry {
    pub stem: String,
    pub kind: EntryKind,
}

/// An opened overlay file with parsed entries and tensor reader.
pub struct OverlayFile {
    src: Source,
    entries: Vec<OverlayEntry>,
}

impl OverlayFile {
    /// Opens `spec` and parses all overlay entries.
    pub fn open(spec: &OverlaySpec) -> Result<Self, Failure> {
        let path = spec.resolve()?;
        let src = Source::open(&path)?;
        let meta = MetaAlpha::read(&src, &path);
        let entries = parse_entries(&src, &meta, spec)?;
        Ok(Self { src, entries })
    }

    /// Parsed entries in deterministic key order.
    pub fn entries(&self) -> &[OverlayEntry] {
        &self.entries
    }

    /// Reads tensor `name` widened to f32.
    pub fn floats(&self, name: &str) -> Result<Vec<f32>, CpError> {
        self.src.floats(name)
    }
}

/// Validated low-rank term targeting one base weight.
#[derive(Clone, Debug)]
pub struct LowRankTerm {
    pub file: usize,
    pub a: String,
    pub b: String,
    pub rank: usize,
    pub in_dim: usize,
    pub out_rows: usize,
    pub scale: f32,
    pub op: SliceOp,
}

/// Validated spectral term targeting one base weight.
#[derive(Clone, Debug)]
pub struct SpectralTerm {
    pub file: usize,
    pub q: String,
    pub dim: usize,
    pub rank: usize,
    pub alpha: f32,
    pub side: Side,
}

/// Validated term targeting one base weight tensor.
#[derive(Clone, Debug)]
pub enum Term {
    LowRank(LowRankTerm),
    Spectral(SpectralTerm),
    Diff {
        file: usize,
        name: String,
        scale: f32,
    },
    Replace {
        file: usize,
        name: String,
    },
}

/// Appended graph-level overlay weight source.
#[derive(Clone, Debug)]
pub enum ExtraWeight {
    Direct {
        file: usize,
        name: String,
        shape: Vec<usize>,
    },
    Sliced {
        file: usize,
        name: String,
        rank: usize,
        out_rows: usize,
        op: SliceOp,
    },
    Transposed {
        file: usize,
        name: String,
        dim: usize,
        rank: usize,
    },
}

impl ExtraWeight {
    /// Reads this appended overlay weight as row-major f32 values.
    pub fn load(&self, files: &[OverlayFile]) -> Result<(Vec<usize>, Vec<f32>), CpError> {
        match self {
            Self::Direct { file, name, shape } => Ok((shape.clone(), files[*file].floats(name)?)),
            Self::Transposed {
                file,
                name,
                dim,
                rank,
            } => {
                let q = files[*file].floats(name)?;
                Ok((vec![*rank, *dim], transpose_2d(&q, *dim, *rank)))
            }
            Self::Sliced {
                file,
                name,
                rank,
                out_rows,
                op,
            } => {
                let b = files[*file].floats(name)?;
                let mut out = vec![0.0f32; out_rows * rank];
                for r in 0..*out_rows {
                    let sr = source_row(*op, r, *out_rows);
                    out[r * rank..(r + 1) * rank].copy_from_slice(&b[sr * rank..(sr + 1) * rank]);
                }
                Ok((vec![*out_rows, *rank], out))
            }
        }
    }
}

/// Planned float merges, replacements and quantized graph overlays.
pub struct Plan {
    pub files: Arc<Vec<OverlayFile>>,
    pub shapes: Vec<Vec<usize>>,
    pub float_terms: HashMap<usize, Vec<Term>>,
    pub replaces: HashMap<usize, (usize, String)>,
    pub graph_ops: Vec<GraphOverlay>,
    pub extra: Vec<ExtraWeight>,
    pub pins: Pins,
}

/// Drops a stale calibrated input scale for `path`.
fn drop_scale(pins: &mut Pins, path: &str) {
    if pins.input_scales.contains_key(path) {
        Arc::make_mut(&mut pins.input_scales).remove(path);
    }
}

/// Drops earlier graph overlays targeting `weight` before a replacement.
fn clear_graph_weight(
    weight: u32,
    graph_ops: &mut Vec<GraphOverlay>,
    extra: &mut Vec<ExtraWeight>,
) {
    let mut kept_ops = Vec::with_capacity(graph_ops.len());
    let mut kept_extra = Vec::with_capacity(extra.len());
    for (i, op) in graph_ops.drain(..).enumerate() {
        let w = match op {
            GraphOverlay::LowRank { weight, .. } | GraphOverlay::Spectral { weight, .. } => weight,
        };
        if w != weight {
            kept_ops.push(op);
            kept_extra.push(extra[2 * i].clone());
            kept_extra.push(extra[2 * i + 1].clone());
        }
    }
    *graph_ops = kept_ops;
    *extra = kept_extra;
}

/// Plans overlays against `graph` using `resolve` for stem matching.
pub fn plan(
    graph: &Graph,
    mut pins: Pins,
    specs: &[OverlaySpec],
    resolve: impl Fn(&str) -> Vec<(usize, SliceOp)>,
) -> Result<Plan, Failure> {
    let files = Arc::new(
        specs
            .iter()
            .map(OverlayFile::open)
            .collect::<Result<Vec<_>, _>>()?,
    );
    let matmul_ok = graph.direct_matmul_weights();
    let shapes: Vec<Vec<usize>> = graph
        .weights
        .iter()
        .map(|w| {
            w.ty.shape
                .0
                .iter()
                .map(|d| d.value(&graph.dims, &|_| None).map(|n| n as usize))
                .collect::<Option<Vec<_>>>()
                .unwrap_or_default()
        })
        .collect();
    let (mut float_terms, mut replaces) = (HashMap::<usize, Vec<Term>>::new(), HashMap::new());
    let (mut graph_ops, mut extra) = (Vec::new(), Vec::new());

    for (file_idx, (file, spec)) in files.iter().zip(specs).enumerate() {
        let mut matched = false;
        let single_explicit =
            file.entries().len() == 1 && spec.tensor.as_deref().is_some_and(|t| !t.contains('*'));
        for entry in file.entries() {
            let mut targets = resolve(&entry.stem);
            if let Some(pat) = spec.tensor.as_deref() {
                targets
                    .retain(|(at, _)| glob_match(pat, &PathSeg::dotted(&graph.weights[*at].path)));
                if targets.is_empty() && single_explicit {
                    targets = resolve(pat);
                }
                if targets.is_empty() {
                    continue;
                }
            } else if targets.is_empty() {
                return Err(
                    format!("overlay `{}` did not match a graph weight", entry.stem).into(),
                );
            }
            for (at, op) in targets {
                matched = true;
                let w_path = PathSeg::dotted(&graph.weights[at].path);
                let term = fit_term(file_idx, entry, &w_path, &shapes[at], op, spec.side)?;
                let form = pins.form(&graph.weights[at].path).name();
                let is_float = matches!(form, "f32" | "bf16" | "f16");
                if let Term::Replace { file, name } = term {
                    if spec.apply == Apply::Graph {
                        return Err(format!("replace `{w_path}` cannot use apply=graph").into());
                    }
                    drop_scale(&mut pins, &w_path);
                    clear_graph_weight(at as u32, &mut graph_ops, &mut extra);
                    float_terms.remove(&at);
                    if is_float {
                        float_terms
                            .entry(at)
                            .or_default()
                            .push(Term::Replace { file, name });
                    } else {
                        replaces.insert(at, (file, name));
                        pins = pins.pin(&w_path, F32_FORM);
                    }
                    continue;
                }
                let use_graph = match spec.apply {
                    Apply::Graph => true,
                    Apply::Merge => {
                        if !is_float {
                            return Err(format!(
                                "apply=merge on `{w_path}` needs F32/BF16/F16, got {form}"
                            )
                            .into());
                        }
                        false
                    }
                    Apply::Auto => !is_float,
                };
                if !use_graph {
                    drop_scale(&mut pins, &w_path);
                    float_terms.entry(at).or_default().push(term);
                } else if let Some((g_op, [w1, w2])) = graph_term(at as u32, &term) {
                    if !matmul_ok[at] {
                        return Err(format!("graph overlay `{w_path}` is not a matmul").into());
                    }
                    if matches!(g_op, GraphOverlay::Spectral { right: true, .. }) {
                        drop_scale(&mut pins, &w_path);
                    }
                    graph_ops.push(g_op);
                    extra.extend([w1, w2]);
                } else {
                    return Err(format!(
                        "diff overlay on `{w_path}` ({form}) requires float merge"
                    )
                    .into());
                }
            }
        }
        if !matched {
            return Err("no matching model weights in overlay file".into());
        }
    }
    if !graph_ops.is_empty() {
        pins = pins.pin("*.overlay.*", F32_FORM);
    }
    Ok(Plan {
        files,
        shapes,
        float_terms,
        replaces,
        graph_ops,
        extra,
        pins,
    })
}

/// Converts a low-rank or spectral `Term` into a graph overlay.
fn graph_term(weight: u32, term: &Term) -> Option<(GraphOverlay, [ExtraWeight; 2])> {
    match term {
        Term::LowRank(lr) => Some((
            GraphOverlay::LowRank {
                weight,
                rank: lr.rank as u32,
                scale: lr.scale,
            },
            [
                ExtraWeight::Direct {
                    file: lr.file,
                    name: lr.a.clone(),
                    shape: vec![lr.rank, lr.in_dim],
                },
                ExtraWeight::Sliced {
                    file: lr.file,
                    name: lr.b.clone(),
                    rank: lr.rank,
                    out_rows: lr.out_rows,
                    op: lr.op,
                },
            ],
        )),
        Term::Spectral(sp) => Some((
            GraphOverlay::Spectral {
                weight,
                rank: sp.rank as u32,
                alpha: sp.alpha,
                right: sp.side == Side::Right,
            },
            [
                ExtraWeight::Transposed {
                    file: sp.file,
                    name: sp.q.clone(),
                    dim: sp.dim,
                    rank: sp.rank,
                },
                ExtraWeight::Direct {
                    file: sp.file,
                    name: sp.q.clone(),
                    shape: vec![sp.dim, sp.rank],
                },
            ],
        )),
        Term::Diff { .. } | Term::Replace { .. } => None,
    }
}

/// Validates `entry` against `base_shape` and returns one `Term`.
pub(crate) fn fit_term(
    file: usize,
    entry: &OverlayEntry,
    target: &str,
    base_shape: &[usize],
    op: SliceOp,
    forced_side: Option<Side>,
) -> Result<Term, Failure> {
    match &entry.kind {
        EntryKind::Diff { name, shape, scale } => {
            if op != SliceOp::Full || shape.as_slice() != base_shape {
                return Err(format!(
                    "overlay diff `{name}` shape {shape:?} != `{target}` {base_shape:?}"
                )
                .into());
            }
            Ok(Term::Diff {
                file,
                name: name.clone(),
                scale: *scale,
            })
        }
        EntryKind::Replace { name, shape } => {
            if op != SliceOp::Full || shape.as_slice() != base_shape {
                return Err(format!(
                    "overlay replace `{name}` shape {shape:?} != `{target}` {base_shape:?}"
                )
                .into());
            }
            Ok(Term::Replace {
                file,
                name: name.clone(),
            })
        }
        EntryKind::Spectral {
            q,
            dim,
            rank,
            alpha,
        } => {
            if op != SliceOp::Full || base_shape.len() != 2 {
                return Err(format!("spectral `{q}` targets non-2D `{target}`").into());
            }
            let side = match forced_side {
                Some(Side::Left) if *dim == base_shape[0] => Side::Left,
                Some(Side::Right) if *dim == base_shape[1] => Side::Right,
                Some(side) => {
                    return Err(format!(
                        "spectral `{q}` dim {dim} mismatches `{target}` {base_shape:?} for {side:?}"
                    )
                    .into());
                }
                None if *dim == base_shape[0] => Side::Left,
                None if *dim == base_shape[1] => Side::Right,
                None => {
                    return Err(format!(
                        "spectral `{q}` dim {dim} mismatches `{target}` {base_shape:?}"
                    )
                    .into());
                }
            };
            Ok(Term::Spectral(SpectralTerm {
                file,
                q: q.clone(),
                dim: *dim,
                rank: *rank,
                alpha: *alpha,
                side,
            }))
        }
        EntryKind::LowRank {
            a,
            b,
            rank,
            in_dim,
            out_dim,
            scale,
        } => {
            if base_shape.len() != 2 || base_shape[1] != *in_dim {
                return Err(format!(
                    "overlay `{}` in_dim {in_dim} mismatches `{target}` {base_shape:?}",
                    entry.stem
                )
                .into());
            }
            let out_rows = base_shape[0];
            let ok = match op {
                SliceOp::Full => *out_dim == out_rows,
                SliceOp::Third(_) => *out_dim == out_rows * 3,
                SliceOp::SwapHalves => *out_dim == out_rows && out_rows.is_multiple_of(2),
            };
            if !ok {
                return Err(format!(
                    "overlay `{}` out_dim {out_dim} mismatches `{target}` {base_shape:?}",
                    entry.stem
                )
                .into());
            }
            Ok(Term::LowRank(LowRankTerm {
                file,
                a: a.clone(),
                b: b.clone(),
                rank: *rank,
                in_dim: *in_dim,
                out_rows,
                scale: *scale,
                op,
            }))
        }
    }
}

/// Loads all `terms` from `files` into mergeable f32 buffers.
pub(crate) fn load_terms(
    files: &[OverlayFile],
    terms: &[Term],
) -> Result<Vec<LoadedTerm>, CpError> {
    let mut out = Vec::with_capacity(terms.len());
    for term in terms {
        match term {
            Term::LowRank(lr) => {
                let f = &files[lr.file];
                out.push(LoadedTerm::LowRank(LowRankData {
                    a: f.floats(&lr.a)?,
                    b: f.floats(&lr.b)?,
                    rank: lr.rank,
                    scale: lr.scale,
                    op: lr.op,
                }));
            }
            Term::Spectral(sp) => out.push(LoadedTerm::Spectral {
                q: files[sp.file].floats(&sp.q)?,
                rank: sp.rank,
                alpha: sp.alpha,
                side: sp.side,
            }),
            Term::Diff { file, name, scale } => out.push(LoadedTerm::Diff {
                values: files[*file].floats(name)?,
                scale: *scale,
            }),
            Term::Replace { file, name } => out.push(LoadedTerm::Replace {
                values: files[*file].floats(name)?,
            }),
        }
    }
    Ok(out)
}

enum Part {
    Down,
    Up,
    Alpha,
    Diff,
    SpectralQ,
    SpectralS,
    Replace,
}

#[derive(Default)]
struct RawEntry {
    down: Option<String>,
    up: Option<String>,
    alpha: Option<String>,
    diff: Option<String>,
    spec_q: Option<String>,
    spec_s: Option<String>,
    replace: Option<String>,
}

struct MetaAlpha {
    default: Option<f32>,
    patterns: HashMap<String, f32>,
    rslora: bool,
}

impl MetaAlpha {
    fn read(src: &Source, path: &Path) -> Self {
        let mut out = Self {
            default: None,
            patterns: HashMap::new(),
            rslora: false,
        };
        if let Some(raw) = src.meta("lora_adapter_metadata")
            && let Ok(val) = serde_json::from_str::<serde_json::Value>(raw)
        {
            out.apply_json(&val);
        }
        if out.default.is_none()
            && let Some(raw) = src.meta("ss_network_alpha")
            && let Ok(a) = raw.parse::<f32>()
        {
            out.default = Some(a);
        }
        if out.default.is_none()
            && let Some(dir) = path.parent()
            && let Ok(raw) = std::fs::read_to_string(dir.join("adapter_config.json"))
            && let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw)
        {
            out.apply_json(&val);
        }
        out
    }

    fn apply_json(&mut self, val: &serde_json::Value) {
        self.default = val
            .get("transformer.lora_alpha")
            .or_else(|| val.get("lora_alpha"))
            .and_then(serde_json::Value::as_f64)
            .map(|v| v as f32);
        self.rslora = val
            .get("transformer.use_rslora")
            .or_else(|| val.get("use_rslora"))
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(self.rslora);
        let pats = val
            .get("transformer.alpha_pattern")
            .or_else(|| val.get("alpha_pattern"))
            .and_then(serde_json::Value::as_object);
        if let Some(map) = pats {
            for (k, v) in map {
                if let Some(a) = v.as_f64() {
                    self.patterns.insert(k.clone(), a as f32);
                }
            }
        }
    }

    fn alpha_for(&self, stem: &str) -> Option<f32> {
        for (pat, &val) in &self.patterns {
            if stem == pat || stem.ends_with(&format!(".{pat}")) {
                return Some(val);
            }
        }
        self.default
    }
}

fn strip_prefix(mut name: &str) -> &str {
    loop {
        if let Some(r) = name.strip_prefix("base_model.model.") {
            name = r;
        } else if let Some(r) = name.strip_prefix("transformer.") {
            name = r;
        } else if let Some(r) = name.strip_prefix("diffusion_model.") {
            name = r;
        } else {
            return name;
        }
    }
}

/// Parses PEFT adapter-named keys like `<stem>.lora_A.<adapter>.weight`.
fn peft_adapter_key(name: &str) -> Option<(&str, Part)> {
    let head = name.strip_suffix(".weight")?;
    let (prefix, _adapter) = head.rsplit_once('.')?;
    if let Some(stem) = prefix.strip_suffix(".lora_A") {
        return Some((stem, Part::Down));
    }
    if let Some(stem) = prefix.strip_suffix(".lora_B") {
        return Some((stem, Part::Up));
    }
    None
}

fn parse_suffix(name: &str, mode: Mode) -> Result<(&str, Part), Failure> {
    let unsupported = [
        ".dora_scale",
        ".lokr_",
        ".hada_",
        ".lora_B.bias",
        ".lora_up.bias",
        ".diff_b",
    ];
    for bad in unsupported {
        if name.contains(bad) {
            return Err(format!("unsupported overlay tensor `{name}`").into());
        }
    }
    let pairs = [
        (".lora_A.weight", Part::Down),
        (".lora_B.weight", Part::Up),
        (".lora_down.weight", Part::Down),
        (".lora_up.weight", Part::Up),
        (".lora.down.weight", Part::Down),
        (".lora.up.weight", Part::Up),
        (".alpha", Part::Alpha),
        (".diff", Part::Diff),
        (".Q", Part::SpectralQ),
        (".s", Part::SpectralS),
    ];
    for (suffix, part) in pairs {
        if let Some(stem) = name.strip_suffix(suffix) {
            return Ok((stem, part));
        }
    }
    if let Some(found) = peft_adapter_key(name) {
        return Ok(found);
    }
    if name == "Q" {
        return Ok(("", Part::SpectralQ));
    }
    if name == "s" {
        return Ok(("", Part::SpectralS));
    }
    if name.contains(".lora") {
        return Err(format!("unrecognized LoRA tensor key `{name}`").into());
    }
    if mode == Mode::Diff {
        return Ok((name.strip_suffix(".weight").unwrap_or(name), Part::Diff));
    }
    if let Some(stem) = name.strip_suffix(".weight") {
        return Ok((stem, Part::Replace));
    }
    if name.ends_with(".bias") || mode == Mode::Replace {
        return Ok((name, Part::Replace));
    }
    Err(format!("unrecognized overlay tensor key `{name}`").into())
}

fn scalar_tensor(src: &Source, name: &str) -> Result<f32, Failure> {
    if let Ok(v) = src.floats(name) {
        if v.len() == 1 {
            return Ok(v[0]);
        }
        return Err(format!("scalar tensor `{name}` has {} elements", v.len()).into());
    }
    let v = src.i64s(name)?;
    if v.len() == 1 {
        return Ok(v[0] as f32);
    }
    Err(format!("scalar tensor `{name}` has {} elements", v.len()).into())
}

fn check_mode(mode: Mode, kind: &EntryKind, stem: &str, scale: f32) -> Result<(), Failure> {
    let ok = matches!(
        (mode, kind),
        (Mode::Auto, _)
            | (
                Mode::Lora,
                EntryKind::LowRank { .. } | EntryKind::Diff { .. }
            )
            | (Mode::Spectral, EntryKind::Spectral { .. })
            | (Mode::Diff, EntryKind::Diff { .. })
            | (Mode::Replace, EntryKind::Replace { .. })
    );
    if !ok {
        return Err(format!("entry `{stem}` does not match mode={}", mode.as_str()).into());
    }
    if matches!(kind, EntryKind::Replace { .. }) && (scale - 1.0).abs() > f32::EPSILON {
        return Err(format!("replace `{stem}` does not take scale={scale}").into());
    }
    Ok(())
}

fn parse_entries(
    src: &Source,
    meta: &MetaAlpha,
    spec: &OverlaySpec,
) -> Result<Vec<OverlayEntry>, Failure> {
    let mut raw: HashMap<String, RawEntry> = HashMap::new();
    for slice in src.slices() {
        let (stem, part) = parse_suffix(strip_prefix(&slice.name), spec.mode)?;
        let stem = stem.strip_suffix(".weight").unwrap_or(stem);
        let e = raw.entry(stem.to_string()).or_default();
        match part {
            Part::Down => e.down = Some(slice.name),
            Part::Up => e.up = Some(slice.name),
            Part::Alpha => e.alpha = Some(slice.name),
            Part::Diff => e.diff = Some(slice.name),
            Part::SpectralQ => e.spec_q = Some(slice.name),
            Part::SpectralS => e.spec_s = Some(slice.name),
            Part::Replace => e.replace = Some(slice.name),
        }
    }
    let mut keys: Vec<String> = raw.keys().cloned().collect();
    keys.sort();
    let mut out = Vec::new();
    let (mut has_replace, mut has_other) = (false, false);
    for stem in keys {
        let e = &raw[&stem];
        let kinds = usize::from(e.spec_q.is_some())
            + usize::from(e.diff.is_some())
            + usize::from(e.down.is_some() || e.up.is_some())
            + usize::from(e.replace.is_some());
        if kinds > 1 {
            return Err(format!("ambiguous overlay tensors for `{stem}`").into());
        }
        let kind = if let Some(q_name) = &e.spec_q {
            let q_shape = src.shape(q_name).unwrap_or_default();
            if q_shape.len() != 2 || q_shape[0] == 0 || q_shape[1] == 0 {
                return Err(format!("invalid spectral Q shape for `{stem}`: {q_shape:?}").into());
            }
            let s_val = if let Some(s_name) = &e.spec_s {
                scalar_tensor(src, s_name)?
            } else {
                let s_key = if q_name == "Q" {
                    "s".to_string()
                } else {
                    format!("{}.s", q_name.strip_suffix(".Q").unwrap_or(q_name))
                };
                src.scalar(&s_key)
                    .ok_or_else(|| format!("spectral `{q_name}` missing scalar `{s_key}`"))?
                    as f32
            };
            if !s_val.is_finite() {
                return Err(format!("non-finite spectral scale for `{stem}`: {s_val}").into());
            }
            has_other = true;
            EntryKind::Spectral {
                q: q_name.clone(),
                dim: q_shape[0],
                rank: q_shape[1],
                alpha: spec.scale * (s_val - 1.0),
            }
        } else if let Some(diff_name) = &e.diff {
            let shape = src.shape(diff_name).ok_or("missing diff shape")?.to_vec();
            has_other = true;
            EntryKind::Diff {
                name: diff_name.clone(),
                shape,
                scale: spec.scale,
            }
        } else if e.down.is_some() || e.up.is_some() {
            let (Some(a), Some(b)) = (&e.down, &e.up) else {
                return Err(format!("unpaired LoRA tensors for `{stem}`").into());
            };
            let a_sh = src.shape(a).unwrap_or_default();
            let b_sh = src.shape(b).unwrap_or_default();
            if a_sh.len() != 2 || b_sh.len() != 2 || a_sh[0] == 0 || a_sh[0] != b_sh[1] {
                return Err(
                    format!("invalid LoRA shapes for `{stem}`: A={a_sh:?}, B={b_sh:?}").into(),
                );
            }
            let rank = a_sh[0];
            let alpha = match e.alpha.as_deref() {
                Some(name) => scalar_tensor(src, name)?,
                None => meta.alpha_for(&stem).unwrap_or(rank as f32),
            };
            let denom = if meta.rslora {
                (rank as f32).sqrt()
            } else {
                rank as f32
            };
            has_other = true;
            EntryKind::LowRank {
                a: a.clone(),
                b: b.clone(),
                rank,
                in_dim: a_sh[1],
                out_dim: b_sh[0],
                scale: spec.scale * alpha / denom,
            }
        } else if let Some(rep) = &e.replace {
            let shape = src.shape(rep).ok_or("missing replace shape")?.to_vec();
            has_replace = true;
            EntryKind::Replace {
                name: rep.clone(),
                shape,
            }
        } else {
            continue;
        };
        check_mode(spec.mode, &kind, &stem, spec.scale)?;
        out.push(OverlayEntry { stem, kind });
    }
    if spec.mode == Mode::Auto && has_replace && has_other {
        return Err("mixed replace and adapter tensors: set mode= explicitly".into());
    }
    Ok(out)
}
