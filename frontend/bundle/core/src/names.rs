//! Pairs the graph's weights with the slices a checkpoint offers.

use std::collections::BTreeMap;
use tessera_checkpoint::{Offer, Slice};
use tessera_engine::form::{F32_FORM, Load};
use tessera_engine::keys::Unresolved;
use tessera_engine::{Graph, PathSeg, Pins};

/// A weight path to a slice stem, `*` the layer index.
pub type Rule = (String, String);

/// A slice claimed for a weight, whole or by rows.
#[derive(Clone, Debug, PartialEq)]
pub struct Claim {
    pub name: String,
    /// `(first, count)` rows of a slice stacked over the layers.
    pub rows: Option<(usize, usize)>,
    /// Slices stacked on the first axis, one per matrix.
    pub parts: Vec<String>,
}

/// Name parts that say nothing about a weight's role.
const NOISE: &[&str] = &[
    "model",
    "layers",
    "blk",
    "self",
    "proj",
    "mlp",
    "h",
    "transformer",
    "language",
];

/// Endings that name one piece of a matrix.
const ENDINGS: &[&str] = &["weight", "codes", "suh", "svh"];

/// Fields holding one part of a matrix.
const PARTS: &[&str] = &["w", "suh", "svh"];

/// Spellings of each field's role, as word sets.
const ROLES: &[(&str, &[&[&str]])] = &[
    (
        "q",
        &[&["q"], &["attn", "q"], &["attention", "wq"], &["wq"]],
    ),
    (
        "k",
        &[&["k"], &["attn", "k"], &["attention", "wk"], &["wk"]],
    ),
    (
        "v",
        &[&["v"], &["attn", "v"], &["attention", "wv"], &["wv"]],
    ),
    ("q_bias", &[&["q", "bias"], &["attn", "q", "bias"]]),
    ("k_bias", &[&["k", "bias"], &["attn", "k", "bias"]]),
    ("v_bias", &[&["v", "bias"], &["attn", "v", "bias"]]),
    (
        "o",
        &[
            &["o"],
            &["attn", "o"],
            &["attn", "output"],
            &["attention", "wo"],
            &["wo"],
        ],
    ),
    (
        "gate",
        &[
            &["gate"],
            &["ffn", "gate"],
            &["feed", "forward", "w1"],
            &["w1"],
        ],
    ),
    (
        "up",
        &[&["up"], &["ffn", "up"], &["feed", "forward", "w3"], &["w3"]],
    ),
    (
        "down",
        &[
            &["down"],
            &["ffn", "down"],
            &["feed", "forward", "w2"],
            &["w2"],
        ],
    ),
    ("router", &[&["block", "sparse", "moe", "router", "layer"]]),
    ("input", &[&["block", "sparse", "moe", "input", "linear"]]),
    ("output", &[&["block", "sparse", "moe", "output", "linear"]]),
    (
        "ln1",
        &[&["input", "layernorm"], &["attn", "norm"], &["ln1"]],
    ),
    (
        "ln2",
        &[
            &["post", "attention", "layernorm"],
            &["ffn", "norm"],
            &["ln2"],
        ],
    ),
    ("q_norm", &[&["attn", "q", "norm"], &["q", "norm"]]),
    ("k_norm", &[&["attn", "k", "norm"], &["k", "norm"]]),
    ("hidden_norm", &[&["hidden", "norm"]]),
    (
        "embed",
        &[
            &["embed", "tokens"],
            &["token", "embd"],
            &["llm", "embed"],
            &["embed"],
            &["wte"],
        ],
    ),
    (
        "head",
        &[
            &["lm", "head"],
            &["llm", "unembed"],
            &["unembed"],
            &["output"],
        ],
    ),
    (
        "norm",
        &[
            &["norm"],
            &["output", "norm"],
            &["final", "layernorm"],
            &["ln", "f"],
        ],
    ),
];

/// A slice name taken apart: layer index, telling words, ending.
struct Words<'a> {
    index: Option<usize>,
    words: Vec<&'a str>,
    ending: Option<&'a str>,
}

fn words(name: &str) -> Words<'_> {
    let (stem, ending) = match name.rsplit_once('.') {
        Some((stem, last)) if ENDINGS.contains(&last) => (stem, Some(last)),
        _ => (name, None),
    };
    let mut index = None;
    let mut words = Vec::new();
    for part in stem.split(['.', '_', '-']) {
        if let Ok(n) = part.parse::<usize>() {
            index = index.or(Some(n));
        } else if !part.is_empty() && !NOISE.contains(&part) {
            words.push(part);
        }
    }
    Words {
        index,
        words,
        ending,
    }
}

/// A weight path taken apart: index, role field, matrix part.
struct Role<'a> {
    text: String,
    index: Option<usize>,
    field: &'a str,
    part: Option<&'a str>,
}

fn role(path: &[PathSeg]) -> Role<'_> {
    let index = path.iter().find_map(|p| match p {
        PathSeg::Index(i) => Some(*i as usize),
        PathSeg::Field(_) => None,
    });
    let mut fields = path.iter().rev().filter_map(|p| match p {
        PathSeg::Field(f) => Some(f.as_str()),
        PathSeg::Index(_) => None,
    });
    let last = fields.next().unwrap_or("");
    let (field, part, rest) = match PARTS.contains(&last) {
        true => (
            fields.next().unwrap_or(""),
            Some(last),
            &path[..path.len() - 1],
        ),
        false => (last, None, path),
    };
    let text = PathSeg::dotted(rest);
    Role {
        text,
        index,
        field,
        part,
    }
}

/// A matrix part prefers stored codes to their decoded view.
fn preferred<'a>(part: Option<&str>, mut found: Vec<&'a Slice>) -> Vec<&'a Slice> {
    let codes = |s: &&Slice| s.name.ends_with(".codes");
    if part == Some("w") && found.iter().any(codes) {
        found.retain(codes);
    }
    found
}

/// Whether `ending` holds `part`, or a whole tensor.
fn holds(ending: Option<&str>, part: Option<&str>) -> bool {
    match part {
        None => matches!(ending, None | Some("weight")),
        Some("w") => matches!(ending, Some("weight" | "codes")),
        Some(p) => ending == Some(p),
    }
}

/// The weight's shape, where every axis is a constant.
fn wanted(g: &Graph, shape: &tessera_engine::Shape) -> Option<Vec<usize>> {
    let axis = |e: &tessera_engine::DimExpr| e.value(&g.dims, &|_| None).map(|n| n as usize);
    shape.0.iter().map(axis).collect()
}

/// Axes of more than one element.
fn wide(shape: &[usize]) -> Vec<usize> {
    shape.iter().copied().filter(|n| *n > 1).collect()
}

/// Whether `slice` has the shape, any when unknown.
fn shaped(want: Option<&Vec<usize>>, slice: &Slice) -> bool {
    want.is_none_or(|w| {
        if wide(w) == wide(&slice.shape) {
            return true;
        }
        // Flat linear weights may come from multi-axis conv kernels.
        w.len() == 2
            && slice.shape.len() > 2
            && w[0] == slice.shape[0]
            && w[1] == slice.shape[1..].iter().product::<usize>()
    })
}

/// The claim on a slice, by rows when stacked.
fn stacked(want: Option<&Vec<usize>>, slice: &Slice, index: Option<usize>) -> Option<Claim> {
    let name = slice.name.clone();
    if shaped(want, slice) {
        return Some(Claim {
            name,
            rows: None,
            parts: Vec::new(),
        });
    }
    let (want, index) = (want?, index?);
    let (first, rest) = want.split_first()?;
    let (rows, tail) = slice.shape.split_first()?;
    let fits = rows % first == 0 && (index + 1) * first <= *rows && wide(rest) == wide(tail);
    fits.then(|| Claim {
        name,
        rows: Some((index * first, *first)),
        parts: Vec::new(),
    })
}

/// One slice per matrix of a set, each one matrix.
fn parts<'a>(
    want: Option<&Vec<usize>>,
    stem: &str,
    named: impl Fn(&str) -> Vec<&'a Slice>,
) -> Option<Claim> {
    let (count, one) = want?.split_first()?;
    let mut parts = Vec::with_capacity(*count);
    for e in 0..*count {
        let slice = *named(&stem.replace("{}", &e.to_string())).first()?;
        if wide(one) != wide(&slice.shape) {
            return None;
        }
        parts.push(slice.name.clone());
    }
    Some(Claim {
        name: parts.first()?.clone(),
        rows: None,
        parts,
    })
}

/// Whether `pattern` names `path`, `*` taking the index.
fn fits(pattern: &str, path: &str, index: Option<usize>) -> bool {
    match index {
        Some(i) => pattern.replace('*', &i.to_string()) == path,
        None => pattern == path,
    }
}

/// The claim on a slice, stepping through rows with `cursor`.
fn chunked(want: Option<&Vec<usize>>, slice: &Slice, cursor: &mut usize) -> Option<Claim> {
    let want = want?;
    let (first, rest) = want.split_first()?;
    let (rows, tail) = slice.shape.split_first()?;
    let fits = *cursor + *first <= *rows && wide(rest) == wide(tail);
    fits.then(|| {
        let at = *cursor;
        *cursor += *first;
        Claim {
            name: slice.name.clone(),
            rows: Some((at, *first)),
            parts: Vec::new(),
        }
    })
}

/// The matches of one `resolve` call, for coverage reports.
#[derive(Clone, Debug)]
pub struct Probe {
    pub weights: Vec<String>,
    /// Each weight's shape, where every axis is a constant.
    pub shapes: Vec<Option<Vec<usize>>>,
    /// Each weight's claim, or none when it did not resolve.
    pub claims: Vec<Option<Claim>>,
    /// Slices the matched weights use.
    pub used: Vec<String>,
    pub missing: Vec<String>,
    pub misfit: Vec<(String, String)>,
    pub ambiguous: Vec<(String, Vec<String>)>,
}

/// One entry per `resolve` call while `PROBING` is set.
pub static PROBES: std::sync::Mutex<Vec<Probe>> = std::sync::Mutex::new(Vec::new());

/// Turns on recording into `PROBES`.
pub static PROBING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn probe(g: &Graph, claims: &[Claim], marks: &[usize], failed: &Unresolved) {
    if !PROBING.load(std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    let mut used = Vec::new();
    for c in claims {
        match c.parts.is_empty() {
            true => used.push(c.name.clone()),
            false => used.extend(c.parts.iter().cloned()),
        }
    }
    let weights = g.weights.iter().map(|w| PathSeg::dotted(&w.path)).collect();
    let shapes = g.weights.iter().map(|w| wanted(g, &w.ty.shape)).collect();
    PROBES.lock().expect("no probe panics").push(Probe {
        weights,
        shapes,
        claims: (0..marks.len())
            .map(|i| {
                let end = marks.get(i + 1).copied().unwrap_or(claims.len());
                (end > marks[i]).then(|| claims[marks[i]].clone())
            })
            .collect(),
        used,
        missing: failed.missing.clone(),
        misfit: failed.misfit.clone(),
        ambiguous: failed.ambiguous.clone(),
    });
}

/// The slice for every weight, in the graph's order.
pub fn resolve(g: &Graph, slices: &[Slice], rules: &[&[Rule]]) -> Result<Vec<Claim>, Unresolved> {
    let roles: BTreeMap<&str, &[&[&str]]> = ROLES.iter().copied().collect();
    let parsed: Vec<Words> = slices.iter().map(|s| words(&s.name)).collect();
    let mut out = Vec::with_capacity(g.weights.len());
    let mut failed = Unresolved::new("slice");
    let mut cursors: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut marks = Vec::with_capacity(g.weights.len());
    for w in &g.weights {
        marks.push(out.len());
        let r = role(&w.path);
        let want = wanted(g, &w.ty.shape);
        // The last rule naming the path decides.
        let ruled = (rules.iter().flat_map(|r| r.iter()))
            .rev()
            .find(|(pattern, _)| fits(pattern, &r.text, r.index));
        if let Some((_, stem)) = ruled {
            let (stem, mode) = if let Some(s) = stem.strip_suffix("[*]") {
                (s.to_string(), 1u8)
            } else if let Some(s) = stem.strip_suffix("[+]") {
                (s.to_string(), 2u8)
            } else {
                (stem.clone(), 0u8)
            };
            let stem = match r.index {
                Some(i) => stem.replace('*', &i.to_string()),
                None => stem,
            };
            let named = |stem: &str| -> Vec<&Slice> {
                let found = (slices.iter().zip(&parsed))
                    .filter(|(s, w)| holds(w.ending, r.part) && stem_of(&s.name, w.ending) == stem)
                    .map(|(s, _)| s);
                preferred(r.part, found.collect())
            };
            // `{}` names a matrix set or one stacked tensor.
            if stem.contains("{}") {
                let claim = parts(want.as_ref(), &stem, named).or_else(|| {
                    let flat = stem
                        .strip_suffix(".{}")
                        .map(str::to_string)
                        .unwrap_or_else(|| stem.replace(".{}.", "."));
                    let s = *named(&flat).first()?;
                    shaped(want.as_ref(), s).then(|| Claim {
                        name: s.name.clone(),
                        rows: None,
                        parts: Vec::new(),
                    })
                });
                match claim {
                    Some(c) => out.push(c),
                    None => failed.missing_as(r.text, expected_name(&stem, r.part)),
                }
                continue;
            }
            let named = named(&stem);
            let claim = named.first().and_then(|s| match mode {
                1 => stacked(want.as_ref(), s, r.index),
                2 => {
                    let total = s.shape.first().copied().unwrap_or(0);
                    let entry = cursors.entry(s.name.clone()).or_insert((0, total));
                    chunked(want.as_ref(), s, &mut entry.0)
                }
                _ => shaped(want.as_ref(), s).then(|| Claim {
                    name: s.name.clone(),
                    rows: None,
                    parts: Vec::new(),
                }),
            });
            match (claim, named.first()) {
                (Some(c), _) => out.push(c),
                (None, Some(s)) => {
                    (failed.misfit).push((r.text, format!("{} has another shape", s.name)))
                }
                (None, None) => failed.missing_as(r.text, expected_name(&stem, r.part)),
            }
            continue;
        }
        let own = [r.field];
        let fallback = [own.as_slice()];
        let spellings = roles.get(r.field).copied().unwrap_or(&fallback);
        let found: Vec<&Slice> = (slices.iter().zip(&parsed))
            .filter(|(_, w)| w.index == r.index && holds(w.ending, r.part))
            .filter(|(s, w)| spellings.contains(&w.words.as_slice()) && shaped(want.as_ref(), s))
            .map(|(s, _)| s)
            .collect();
        let found: Vec<&str> = preferred(r.part, found)
            .iter()
            .map(|s| s.name.as_str())
            .collect();
        match found.as_slice() {
            [one] => out.push(Claim {
                name: (*one).into(),
                rows: None,
                parts: Vec::new(),
            }),
            [] => failed.missing.push(r.text),
            many => failed
                .ambiguous
                .push((r.text, many.iter().map(|s| (*s).into()).collect())),
        }
    }
    for (name, (used, total)) in cursors {
        if used != total {
            failed
                .misfit
                .push((name.clone(), format!("{name} used {used} of {total} rows")));
        }
    }
    probe(g, &out, &marks, &failed);
    match failed.is_empty() {
        true => Ok(out),
        false => Err(failed),
    }
}

/// Expected tensor stem for a missing ruled weight.
fn expected_name(stem: &str, part: Option<&str>) -> String {
    match part {
        Some("w") | None => stem.into(),
        Some(p) => format!("{stem}.{p}"),
    }
}

/// Resolves weights against `offer`, adding source and notes on failure.
pub(crate) fn resolve_offer(
    g: &Graph,
    offer: &dyn Offer,
    slices: &[Slice],
    rules: &[&[Rule]],
) -> Result<Vec<Claim>, Unresolved> {
    resolve(g, slices, rules).map_err(|mut err| {
        if let Some(origin) = offer.origin() {
            err.set_context(format!("in {origin}"));
        }
        err.extend_notes(offer.notes());
        err
    })
}

/// Attaches component `label` and optional `hint` to a load error.
pub fn context(err: crate::Failure, label: &str, hint: Option<&str>) -> crate::Failure {
    match err.downcast::<Unresolved>() {
        Ok(mut u) => {
            let next = match u.context() {
                Some(loc) if loc.starts_with("in ") => format!("{label} ({loc})"),
                Some(prev) => format!("{label} {prev}"),
                None => label.into(),
            };
            u.set_context(next);
            if let Some(hint) = hint {
                u.push_note(format!("hint: {hint}"));
            }
            u
        }
        Err(e) => match hint {
            Some(hint) => format!("{label}: {e}\nhint: {hint}").into(),
            None => format!("{label}: {e}").into(),
        },
    }
}

/// `name` without its ending.
fn stem_of<'a>(name: &'a str, ending: Option<&str>) -> &'a str {
    match ending {
        Some(e) => &name[..name.len() - e.len() - 1],
        None => name,
    }
}

/// Rules from a JSON object: path pattern to slice stem.
pub fn rules(json: &str) -> Result<Vec<Rule>, serde_json::Error> {
    let map: BTreeMap<String, String> = serde_json::from_str(json)?;
    Ok(map.into_iter().collect())
}

/// The repository's rules for a model, where it needs any.
pub fn repo(model: &str) -> Option<Vec<Rule>> {
    let arch = crate::arch::find(model)?;
    arch.rules.is_some().then(|| arch.rules())
}

/// Whether overlay `stem` targets the root `embed` weight.
pub(crate) fn is_embed_stem(stem: &str) -> bool {
    let clean = stem.strip_suffix(".weight").unwrap_or(stem);
    if clean == "embed" {
        return true;
    }
    let parsed = words(stem);
    parsed.index.is_none()
        && holds(parsed.ending, None)
        && ROLES
            .iter()
            .find(|(k, _)| *k == "embed")
            .is_some_and(|(_, s)| s.contains(&parsed.words.as_slice()))
}

/// Uniquely resolved root `embed` slice matching `want` shape.
pub fn embed_slice<'a>(
    slices: &'a [Slice],
    rules: &[&[Rule]],
    want: [usize; 2],
) -> Option<&'a Slice> {
    let parsed: Vec<Words> = slices.iter().map(|s| words(&s.name)).collect();
    if let Some((_, stem)) = rules
        .iter()
        .flat_map(|r| r.iter())
        .rev()
        .find(|(p, _)| p == "embed")
    {
        if stem.contains("{}") || stem.ends_with("[*]") || stem.ends_with("[+]") {
            return None;
        }
        let mut found = slices
            .iter()
            .zip(&parsed)
            .filter(|(s, w)| holds(w.ending, None) && stem_of(&s.name, w.ending) == stem)
            .map(|(s, _)| s);
        let (Some(one), None) = (found.next(), found.next()) else {
            return None;
        };
        return (one.shape == want).then_some(one);
    }
    let want_vec = want.to_vec();
    let spellings = ROLES.iter().find(|(k, _)| *k == "embed")?.1;
    let mut found = slices
        .iter()
        .zip(&parsed)
        .filter(|(s, w)| {
            w.index.is_none()
                && holds(w.ending, None)
                && spellings.contains(&w.words.as_slice())
                && shaped(Some(&want_vec), s)
        })
        .map(|(s, _)| s);
    let (Some(one), None) = (found.next(), found.next()) else {
        return None;
    };
    (one.shape == want).then_some(one)
}

/// Finds the graph weight index matching overlay `stem`.
pub(crate) fn match_weight(g: &Graph, stem: &str) -> Option<usize> {
    let clean = stem.strip_suffix(".weight").unwrap_or(stem);
    for (idx, w) in g.weights.iter().enumerate() {
        let dotted = PathSeg::dotted(&w.path);
        if dotted == clean || dotted.strip_suffix(".w") == Some(clean) {
            return Some(idx);
        }
    }
    let parsed = words(stem);
    let roles: BTreeMap<&str, &[&[&str]]> = ROLES.iter().copied().collect();
    let mut matched = None;
    for (idx, w) in g.weights.iter().enumerate() {
        let r = role(&w.path);
        if r.index != parsed.index || !holds(parsed.ending, r.part) {
            continue;
        }
        let own = [r.field];
        let fallback = [own.as_slice()];
        let spellings = roles.get(r.field).copied().unwrap_or(&fallback);
        if spellings.contains(&parsed.words.as_slice()) {
            if matched.is_some() {
                return None;
            }
            matched = Some(idx);
        }
    }
    matched
}

/// Whether offered slices carry rotated MoE expert signs.
pub fn has_rotated_experts(slices: &[Slice]) -> bool {
    slices
        .iter()
        .any(|s| s.name.ends_with(".mlp.experts.signs_in"))
}

pub fn pins(graph: &Graph, forms: &[&'static dyn Load], layers: u64) -> Pins {
    let mut counts = BTreeMap::new();
    for f in forms {
        *counts.entry(f.name()).or_insert(0) += 1;
    }
    let base = counts
        .into_iter()
        .max_by_key(|(_, n)| *n)
        .and_then(|(name, _)| tessera_engine::form::named(name))
        .unwrap_or(F32_FORM);
    let mut pins = Pins::all(base);
    let mut fields: BTreeMap<String, Vec<(u64, &'static dyn Load)>> = BTreeMap::new();
    for (w, &f) in graph.weights.iter().zip(forms) {
        if let [PathSeg::Field(root), PathSeg::Index(i), rest @ ..] = w.path.as_slice()
            && root == "layers"
        {
            let field = PathSeg::dotted(rest);
            fields.entry(field).or_default().push((*i as u64, f));
        }
    }
    for (field, mut values) in fields {
        values.sort_by_key(|(i, _)| *i);
        let f = values[0].1;
        let uniform = values.len() as u64 == layers
            && values
                .iter()
                .enumerate()
                .all(|(at, (i, other))| *i == at as u64 && other.name() == f.name());
        if uniform && f.name() != base.name() {
            pins = pins.pin(&format!("layers.*.{field}"), f);
        }
    }
    for (w, &f) in graph.weights.iter().zip(forms) {
        if pins.form(&w.path).name() != f.name() {
            pins = pins.pin(&PathSeg::dotted(&w.path), f);
        }
    }
    for (w, &f) in graph.weights.iter().zip(forms) {
        debug_assert_eq!(pins.form(&w.path), f);
    }
    pins
}

/// Combines two `[out, in]` alignments with checked lcm.
pub(crate) fn combine_align(a: [usize; 2], b: [usize; 2]) -> [usize; 2] {
    let one = |x: usize, y: usize| {
        if x == 0 || y == 0 {
            return 0;
        }
        let mut g = (x, y);
        while g.1 != 0 {
            g = (g.1, g.0 % g.1);
        }
        (x / g.0).checked_mul(y).unwrap_or(0)
    };
    [one(a[0], b[0]), one(a[1], b[1])]
}

/// Adds scales, widths, and share alignment to `pins`.
pub(crate) fn attach_mixed(
    mut pins: Pins,
    graph: &Graph,
    offer: &dyn Offer,
    claims: &[Claim],
) -> Pins {
    for (at, c) in claims.iter().enumerate() {
        let key = || PathSeg::dotted(&graph.weights[at].path);
        let scale = if c.parts.is_empty() {
            offer.input_scale(&c.name)
        } else {
            let mut it = c.parts.iter().map(|p| offer.input_scale(p));
            match it.next() {
                Some(Some(v)) if it.all(|x| x.is_some_and(|y| y.to_bits() == v.to_bits())) => {
                    Some(v)
                }
                _ => None,
            }
        };
        if let Some(v) = scale {
            std::sync::Arc::make_mut(&mut pins.input_scales).insert(key(), v);
        }
        if let Some(widths) = offer.mixed_widths(&c.name) {
            pins.mixed.insert(key(), widths);
        }
        let align = if c.parts.is_empty() {
            offer.share_align(&c.name)
        } else {
            let mut out = [1usize; 2];
            for p in &c.parts {
                if let Some(a) = offer.share_align(p) {
                    out = combine_align(out, a);
                }
            }
            (out != [1, 1]).then_some(out)
        };
        if let Some(a) = align.filter(|&a| a != [1, 1]) {
            std::sync::Arc::make_mut(&mut pins.share_align).insert(key(), a);
        }
    }
    pins
}

/// Graph weights decoded from quantized checkpoint slices.
pub fn decoded_float(graph: &Graph, offer: &dyn Offer, rules: &[&[Rule]]) -> Vec<bool> {
    let slices = offer.slices();
    let Ok(claims) = resolve_offer(graph, offer, &slices, rules) else {
        return Vec::new();
    };
    claims
        .iter()
        .map(|c| {
            if c.parts.is_empty() {
                offer.is_decoded_float(&c.name)
            } else {
                c.parts.iter().all(|p| offer.is_decoded_float(p))
            }
        })
        .collect()
}
