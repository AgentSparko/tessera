//! Recipe TOML parsing and BOS helpers for `kv_bench`.

use std::path::Path;
use tessera_engine::{Compute, Recipe, form};

pub(crate) type Failure = Box<dyn std::error::Error + Send + Sync>;

#[derive(Default)]
pub(crate) struct TomlRecipe {
    pub(crate) manifest: Option<String>,
    pub(crate) kv_dtype: Option<String>,
    pub(crate) head_dtype: Option<String>,
    pub(crate) weight_dtype: Option<String>,
    pub(crate) compute: Option<Compute>,
    pub(crate) favor: Option<String>,
    pub(crate) barred: Vec<String>,
    pub(crate) kept_layout: Option<String>,
    pub(crate) activations: Option<String>,
    pub(crate) outputs: Option<String>,
    pub(crate) shapes: Vec<(String, u64)>,
}

pub(crate) fn detect_bos(
    model: &Path,
    tok: &tessera_tokenize::hf::Hf,
    no_bos: bool,
) -> Option<u32> {
    if no_bos {
        return None;
    }
    let raw = std::fs::read_to_string(model.join("tokenizer_config.json")).ok()?;
    let doc: serde_json::Value = serde_json::from_str(&raw).ok()?;
    let bos = doc.get("bos_token")?;
    let text = bos
        .as_str()
        .or_else(|| bos.get("content").and_then(|v| v.as_str()))?;
    tok.id(text)
}

pub(crate) fn prepend_bos(mut ids: Vec<u32>, bos: Option<u32>) -> Vec<u32> {
    if let Some(id) = bos
        && ids.first().copied() != Some(id)
    {
        ids.insert(0, id);
    }
    ids
}

fn strip_comment(line: &str) -> &str {
    let mut quote = None;
    for (i, c) in line.char_indices() {
        match quote {
            Some(q) if c == q => quote = None,
            None if c == '"' || c == '\'' => quote = Some(c),
            None if c == '#' => return &line[..i],
            _ => {}
        }
    }
    line
}

fn unquote(s: &str) -> String {
    let t = s.trim();
    if t.len() >= 2
        && ((t.starts_with('"') && t.ends_with('"')) || (t.starts_with('\'') && t.ends_with('\'')))
    {
        t[1..t.len() - 1].to_string()
    } else {
        t.to_string()
    }
}

pub(crate) fn parse_recipe_toml(path: &Path) -> Result<TomlRecipe, Failure> {
    let text = std::fs::read_to_string(path)?;
    let (mut out, mut sec, mut in_shape) = (TomlRecipe::default(), String::new(), false);
    for raw in text.lines() {
        let line = strip_comment(raw).trim();
        if line.is_empty() {
            continue;
        }
        if in_shape {
            if line == "]" {
                in_shape = false;
                continue;
            }
            let body = line.trim_end_matches(',').trim();
            if let Some(inner) = body.strip_prefix('[').and_then(|s| s.strip_suffix(']'))
                && let Some((k, v)) = inner.rsplit_once(',')
                && let Ok(n) = v.trim().replace('_', "").parse::<u64>()
            {
                out.shapes.push((unquote(k), n));
            }
            continue;
        }
        if let Some(s) = line.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
            sec = s.trim().to_string();
            continue;
        }
        let Some((k_raw, v_raw)) = line.split_once('=') else {
            continue;
        };
        let (key, val) = (unquote(k_raw), v_raw.trim());
        match (sec.as_str(), key.as_str()) {
            ("serve", "manifest") => out.manifest = Some(unquote(val)),
            ("serve", "kv_dtype") | ("lower.pins", "kept") => out.kv_dtype = Some(unquote(val)),
            ("serve", "head_dtype") => out.head_dtype = Some(unquote(val)),
            ("serve", "weight_dtype") => out.weight_dtype = Some(unquote(val)),
            ("lower", "compute") => {
                out.compute = Some(match unquote(val).as_str() {
                    "bf16" => Compute::Bf16,
                    "exact" => Compute::Exact,
                    other => return Err(format!("unknown compute `{other}`").into()),
                });
            }
            ("lower", "favor") => out.favor = Some(unquote(val)),
            ("lower", "kept") => out.kept_layout = Some(unquote(val)),
            ("lower", "shape") if val.starts_with('[') => in_shape = !val.ends_with(']'),
            ("lower", "barred") => {
                let inner = val.trim_start_matches('[').trim_end_matches(']');
                out.barred
                    .extend(inner.split(',').map(unquote).filter(|s| !s.is_empty()));
            }
            ("lower.pins", "activations") => out.activations = Some(unquote(val)),
            ("lower.pins", "outputs") => out.outputs = Some(unquote(val)),
            ("lower.shape", _) => {
                if let Ok(n) = val.replace('_', "").parse::<u64>() {
                    out.shapes.push((key, n));
                }
            }
            _ => {}
        }
    }
    Ok(out)
}

pub(crate) fn apply_toml(recipe: &mut Recipe, tr: &TomlRecipe) -> Result<(), Failure> {
    if let Some(c) = tr.compute {
        recipe.compute = c;
    }
    if let Some(f) = &tr.favor {
        recipe.favor = Some(f.clone());
    }
    recipe.barred.extend(tr.barred.iter().cloned());
    if let Some(act) = tr.activations.as_deref() {
        let f = form::named(act).ok_or_else(|| format!("unknown activations `{act}`"))?;
        recipe.pins = recipe.pins.clone().activations(f);
    }
    if let Some(out) = tr.outputs.as_deref() {
        let f = form::named(out).ok_or_else(|| format!("unknown outputs `{out}`"))?;
        recipe.pins = recipe.pins.clone().outputs(f);
    }
    if let Some(lay) = tr.kept_layout.as_deref()
        && let Some(l) = tessera_engine::LAYOUTS
            .iter()
            .copied()
            .find(|l| l.name() == lay)
    {
        recipe.kept = l;
    }
    for (k, v) in &tr.shapes {
        if let Err(e) = recipe.shape.set(k, *v) {
            eprintln!("kv_bench: note: skipping knob {k}={v}: {e}");
        }
    }
    Ok(())
}
