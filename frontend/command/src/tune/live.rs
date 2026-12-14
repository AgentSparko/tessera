//! Interactive `/tune/*` tools for `tesserax mcp`.

use super::{Backend, MEASURE_TIMEOUT, RemoteBackend, apply_and_wait};
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, BTreeSet};

/// Top logprobs per token. `/v1/completions` takes at most 20.
const TOP: usize = 20;

/// The tools, as MCP tool entries.
pub(crate) fn tools() -> Vec<Value> {
    let ask =
        json!({"type": "object", "description": "A /tune/apply body, as {\"recipe\": {...}}"});
    let at = |props: Value, need: &[&str], about: &str, name: &str| {
        let mut props = props;
        props["url"] =
            json!({"type": "string", "description": "Base URL of a serve --tune server"});
        props["handle"] = json!({"type": "string", "description": "A handle that serve returned"});
        json!({"name": name, "description": about,
            "inputSchema": {"type": "object", "properties": props, "required": need}})
    };
    let measure = json!({"type": "object", "description": "A /tune/measure body"});
    let target = json!({"type": "string", "enum": ["decode", "prefill"]});
    vec![
        at(
            json!({}),
            &[],
            "Knobs, bounds and reload mode of a tuned server.",
            "tune_schema",
        ),
        at(
            json!({}),
            &[],
            "The live recipe and reload state.",
            "tune_recipe",
        ),
        at(
            json!({"ask": ask}),
            &["ask"],
            "Lowered rules and knob spots for a patch.",
            "tune_explain",
        ),
        at(
            json!({"ask": ask}),
            &["ask"],
            "Applies a patch and waits for the reload.",
            "tune_apply",
        ),
        at(
            json!({"measure": measure, "target": target, "compare": ask}),
            &["measure", "target"],
            "Measures, or runs paired ABBA against `compare` with kernel deltas.",
            "tune_measure",
        ),
        at(
            json!({"ask": ask, "prompts": {"type": "array", "items": {"type": "string"}},
                "tokens": {"type": "integer", "minimum": 1},
                "max_mean_kl": {"type": "number"}, "max_kl": {"type": "number"}}),
            &["ask", "prompts", "tokens", "max_mean_kl"],
            "Greedy top-20 KL of a patch against the live recipe.",
            "tune_quality_gate",
        ),
    ]
}

/// True when `name` is one of these tools.
pub(crate) fn owns(name: &str) -> bool {
    name.starts_with("tune_")
}

/// Runs tool `name` against the server at `url`.
pub(crate) fn call(name: &str, url: &str, args: &Map<String, Value>) -> Result<Value, String> {
    let backend = RemoteBackend::new(url);
    let need = |key: &str| args.get(key).cloned().ok_or(format!("`{key}` is required"));
    match name {
        "tune_schema" => backend.schema(),
        "tune_recipe" => backend.recipe(),
        "tune_explain" => {
            let mut ask = need("ask")?;
            if ask.get("spots").is_none() {
                ask["spots"] = json!(false);
            }
            backend.explain(&ask)
        }
        "tune_apply" => settled(&backend, &need("ask")?),
        "tune_measure" => {
            let target = need("target")?;
            let target = target.as_str().ok_or("`target` must be a string")?;
            match args.get("compare") {
                Some(compare) => abba(&backend, &need("measure")?, target, compare),
                None => one(&backend, &need("measure")?, target),
            }
        }
        "tune_quality_gate" => gate(&backend, url, args),
        _ => Err(format!("unknown tool {name}")),
    }
}

/// Applies `ask` and fails when the reload failed.
fn settled(backend: &RemoteBackend, ask: &Value) -> Result<Value, String> {
    let out = apply_and_wait(backend, ask)?;
    match out.get("error") {
        Some(Value::Null) | None => Ok(out),
        Some(error) => Err(format!("reload failed: {error}")),
    }
}

/// The patch that puts back the fields `ask` changes.
fn revert_of(backend: &RemoteBackend, ask: &Value) -> Result<Value, String> {
    if ask.get("draft").is_some() {
        return Err("`draft` patches cannot be compared: restart instead".into());
    }
    let patch = ask["recipe"]
        .as_object()
        .ok_or("the patch needs a `recipe` object")?;
    let now = backend.recipe()?;
    let defaults = serde_json::to_value(tessera_engine::Recipe::default())
        .map_err(|e| format!("default recipe: {e}"))?;
    let mut back = Map::new();
    for key in patch.keys() {
        let old = now["recipe"]
            .get(key)
            .cloned()
            .or_else(|| match key.as_str() {
                "shape" | "dtype" | "scoped" | "barred" => Some(json!([])),
                _ => defaults.get(key).cloned(),
            });
        let value = old.ok_or_else(|| format!("cannot revert unknown recipe field `{key}`"))?;
        back.insert(key.clone(), value);
    }
    Ok(json!({"recipe": back}))
}

/// Runs `body` with `ask` applied, then restores the old fields.
fn with_patch<T>(
    backend: &RemoteBackend,
    ask: &Value,
    body: impl FnOnce() -> Result<T, String>,
) -> Result<T, String> {
    let back = revert_of(backend, ask)?;
    settled(backend, ask)?;
    let out = body();
    settled(backend, &back)?;
    out
}

/// Speed and kernel times from one `/tune/measure` reply.
#[derive(Debug, Default)]
pub(crate) struct Speed {
    pub decode: f64,
    pub prefill: f64,
    pub ttft_ms: f64,
    pub cached: u64,
    /// Kernel key to seconds, slowest rank.
    pub spent: BTreeMap<String, f64>,
}

impl Speed {
    pub(crate) fn of(m: &Value) -> Result<Self, String> {
        let num = |v: &Value, key: &str| v[key].as_f64();
        let mut out = Speed::default();
        let (mut tokens, mut secs, mut first, mut firsts) = (0.0, 0.0, 0.0, 0.0);
        let streams = m["streams"].as_array().ok_or("measure has no `streams`")?;
        for s in streams {
            out.cached += s["cached"].as_u64().unwrap_or(0);
            let Some(f) = num(s, "first") else { continue };
            first += f;
            firsts += 1.0;
            if let (Some(n), Some(l)) = (num(s, "tokens"), num(s, "last"))
                && n > 1.0
                && l > f
            {
                tokens += n - 1.0;
                secs += l - f;
            }
        }
        let seconds = num(m, "seconds").ok_or("measure has no `seconds`")?;
        if !(seconds.is_finite() && seconds > 0.0) {
            return Err("measure `seconds` must be positive".into());
        }
        out.decode = match secs > 0.0 {
            true => tokens / secs,
            false => num(m, "tokens").unwrap_or(0.0) / seconds,
        };
        if firsts > 0.0 {
            out.ttft_ms = first / firsts * 1000.0;
            if out.ttft_ms > 0.0 {
                out.prefill = num(m, "prompt_tokens").unwrap_or(0.0) / (out.ttft_ms / 1000.0);
            }
        }
        for (key, row) in m["spent"].as_object().into_iter().flatten() {
            out.spent
                .insert(key.clone(), row["seconds"].as_f64().unwrap_or(0.0));
        }
        Ok(out)
    }

    fn score(&self, target: &str) -> Result<f64, String> {
        match target {
            "decode" => Ok(self.decode),
            "prefill" => Ok(self.prefill),
            _ => Err(format!("`target` takes decode or prefill, not {target}")),
        }
    }
}

fn measured(backend: &RemoteBackend, body: &Value) -> Result<Speed, String> {
    Speed::of(&backend.measure(body)?)
}

fn one(backend: &RemoteBackend, body: &Value, target: &str) -> Result<Value, String> {
    let s = measured(backend, body)?;
    let mut kernels: Vec<(&String, &f64)> = s.spent.iter().collect();
    kernels.sort_by(|a, b| b.1.total_cmp(a.1));
    let kernels: Vec<Value> = kernels.iter().map(|(k, v)| json!([k, *v * 1e6])).collect();
    Ok(json!({
        "score": s.score(target)?, "decode_tps": s.decode, "prefill_tps": s.prefill,
        "ttft_ms": s.ttft_ms, "cached_tokens": s.cached, "kernels_us": kernels,
    }))
}

/// Paired ABBA runs of `compare` against the live recipe.
fn abba(
    backend: &RemoteBackend,
    body: &Value,
    target: &str,
    compare: &Value,
) -> Result<Value, String> {
    let a1 = measured(backend, body)?;
    let (b1, b2) = with_patch(backend, compare, || {
        Ok((measured(backend, body)?, measured(backend, body)?))
    })?;
    let a2 = measured(backend, body)?;
    paired([a1, a2], [b1, b2], target)
}

/// The ABBA summary, with kernel deltas, largest regression first.
pub(crate) fn paired(a: [Speed; 2], b: [Speed; 2], target: &str) -> Result<Value, String> {
    let sa = [a[0].score(target)?, a[1].score(target)?];
    let sb = [b[0].score(target)?, b[1].score(target)?];
    let (ma, mb) = ((sa[0] + sa[1]) / 2.0, (sb[0] + sb[1]) / 2.0);
    let gain = match ma > 0.0 {
        true => (mb - ma) / ma * 100.0,
        false => 0.0,
    };
    let split = sb[0].min(sb[1]) > sa[0].max(sa[1]) || sb[0].max(sb[1]) < sa[0].min(sa[1]);
    let keys: BTreeSet<&String> = a.iter().chain(&b).flat_map(|s| s.spent.keys()).collect();
    let mean = |pair: &[Speed; 2], key: &String| {
        pair.iter()
            .map(|s| s.spent.get(key).copied().unwrap_or(0.0))
            .sum::<f64>()
            / 2.0
            * 1e6
    };
    let mut kernels = Vec::new();
    for key in keys {
        let (ua, ub) = (mean(&a, key), mean(&b, key));
        kernels.push((key.clone(), ua, ub, ub - ua));
    }
    kernels.sort_by(|x, y| y.3.total_cmp(&x.3));
    let kernels: Vec<Value> = kernels
        .into_iter()
        .map(|(k, ua, ub, d)| json!({"kernel": k, "a_us": ua, "b_us": ub, "delta_us": d}))
        .collect();
    Ok(json!({
        "target": target, "a": sa, "b": sb, "gain_pct": gain, "split": split,
        "cached_tokens": a.iter().chain(&b).map(|s| s.cached).sum::<u64>(),
        "kernels": kernels,
    }))
}

/// One greedy answer: tokens and each step's top logprobs.
pub(crate) struct Answer {
    pub tokens: Vec<String>,
    pub top: Vec<BTreeMap<String, f64>>,
    pub cached: u64,
}

impl Answer {
    pub(crate) fn of(reply: &Value) -> Result<Self, String> {
        let lp = &reply["choices"][0]["logprobs"];
        let bad = || format!("answer has no logprobs: {reply}");
        let tokens = lp["tokens"].as_array().ok_or_else(bad)?;
        let tokens = tokens
            .iter()
            .map(|t| t.as_str().unwrap_or_default().to_string())
            .collect();
        let mut top = Vec::new();
        for step in lp["top_logprobs"].as_array().ok_or_else(bad)? {
            let mut row = BTreeMap::new();
            for (tok, v) in step.as_object().ok_or_else(bad)? {
                row.insert(tok.clone(), v.as_f64().ok_or_else(bad)?);
            }
            if row.is_empty() {
                return Err(bad());
            }
            top.push(row);
        }
        if top.is_empty() {
            return Err(bad());
        }
        let cached = reply["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64();
        Ok(Self {
            tokens,
            top,
            cached: cached.unwrap_or(0),
        })
    }
}

/// Top-token KL of `a` against `b`, floored.
pub(crate) fn top_kl(a: &BTreeMap<String, f64>, b: &BTreeMap<String, f64>) -> f64 {
    let Some(floor) = b.values().copied().reduce(f64::min) else {
        return 0.0;
    };
    let mut kl = 0.0;
    for (tok, la) in a {
        let lb = b.get(tok).copied().unwrap_or(floor);
        kl += la.exp() * (la - lb);
    }
    kl.max(0.0)
}

/// Per-step KL while both answers share a context.
pub(crate) fn shared_kl(a: &Answer, b: &Answer) -> (Vec<f64>, Option<usize>) {
    let mut out = Vec::new();
    let steps = a.top.len().min(b.top.len());
    for at in 0..steps {
        out.push(top_kl(&a.top[at], &b.top[at]));
        if a.tokens.get(at) != b.tokens.get(at) {
            return (out, Some(at));
        }
    }
    (out, None)
}

fn answers(
    backend: &RemoteBackend,
    prompts: &[String],
    tokens: u64,
) -> Result<Vec<Answer>, String> {
    let mut out = Vec::new();
    for prompt in prompts {
        let body =
            json!({"prompt": prompt, "max_tokens": tokens, "temperature": 0.0, "logprobs": TOP});
        out.push(Answer::of(&backend.post(
            "/v1/completions",
            &body,
            MEASURE_TIMEOUT,
        )?)?);
    }
    Ok(out)
}

/// Greedy top-k KL of `ask` against the live recipe.
fn gate(backend: &RemoteBackend, url: &str, args: &Map<String, Value>) -> Result<Value, String> {
    let ask = args.get("ask").ok_or("`ask` is required")?;
    let raw_prompts = args.get("prompts").ok_or("`prompts` is required")?;
    let prompts: Vec<String> = serde_json::from_value(raw_prompts.clone())
        .map_err(|_| "`prompts` must be an array of strings")?;
    if prompts.is_empty() {
        return Err("`prompts` must be non-empty".into());
    }
    let tokens = args
        .get("tokens")
        .and_then(Value::as_u64)
        .filter(|&n| n > 0)
        .ok_or("`tokens` must be a positive integer")?;
    let max_mean = args
        .get("max_mean_kl")
        .and_then(Value::as_f64)
        .filter(|v| v.is_finite() && *v >= 0.0)
        .ok_or("`max_mean_kl` must be a non-negative number")?;
    let max_kl = match args.get("max_kl") {
        Some(v) => Some(
            v.as_f64()
                .filter(|n| n.is_finite() && *n >= 0.0)
                .ok_or("`max_kl` must be a non-negative number")?,
        ),
        None => None,
    };
    let base = answers(backend, &prompts, tokens)?;
    let cand = with_patch(backend, ask, || answers(backend, &prompts, tokens))?;
    let mut all = Vec::new();
    let mut each = Vec::new();
    for (a, b) in base.iter().zip(&cand) {
        let (kl, split) = shared_kl(a, b);
        let peak = kl.iter().copied().fold(0.0, f64::max);
        each.push(
            json!({"steps": kl.len(), "diverged_at": split, "max_kl": peak,
            "cached_base": a.cached, "cached_cand": b.cached}),
        );
        all.extend(kl);
    }
    if all.is_empty() {
        return Err("no token steps to compare".into());
    }
    let mean = all.iter().sum::<f64>() / all.len() as f64;
    let peak = all.iter().copied().fold(0.0, f64::max);
    let cached: u64 = cand.iter().map(|b| b.cached).sum();
    let mut fails = Vec::new();
    if mean > max_mean {
        fails.push(format!("mean KL {mean:.5} > {max_mean}"));
    }
    if let Some(max) = max_kl
        && peak > max
    {
        fails.push(format!("max KL {peak:.5} > {max}"));
    }
    if cached > 0 {
        fails.push(format!(
            "{cached} candidate prompt tokens came from the prefix cache"
        ));
    }
    Ok(json!({
        "url": url, "pass": fails.is_empty(), "fails": fails, "mean_kl": mean, "max_kl": peak,
        "steps": all.len(), "prompts": each,
    }))
}
