//! Explains, applies and measures recipes on a running generator.

use crate::task::intake::Waker;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Mutex, MutexGuard};
use std::time::Instant;
use tessera_engine::{Asks, Engine, Graph, Launch, Op, PathSeg, Plan, Probe, Profile, Ranks};
use tessera_engine::{
    BASES, KNOB_TABLES, KnobEntry, KnobRead, KnobTable, Knobs, LAYOUTS, MODULES, Recipe, Report,
    SITES, Target,
};
use tessera_engine::{form, labels, layers};
use tessera_tasks::api::{Generator, Params, Step, Tokens, Tune};

/// The body of an explain or apply request.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Ask {
    /// Recipe fields to replace in the running recipe.
    recipe: serde_json::Map<String, Value>,
    /// Decode rows to lower. One by default.
    rows: Option<Rows>,
    /// Prefill rows to lower. One step's chunk by default.
    prefill_rows: Option<usize>,
}

/// Decode row counts: one number or a list.
#[derive(Deserialize)]
#[serde(untagged)]
enum Rows {
    One(usize),
    Each(Vec<usize>),
}

/// The text a measure repeats when the request gives none.
const SENTENCE: &str = "The quick brown fox jumps over the lazy dog. ";

/// The body of a measure request.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Measure {
    /// Prompt tokens, so prefill runs at this many rows.
    prompt_tokens: Option<usize>,
    /// Tokens to decode after the prompt.
    tokens: usize,
    /// Answers that run at once. One by default.
    streams: Option<usize>,
    /// Text each stream cycles through. Periodic text can repeat prompts.
    text: Option<String>,
    /// Explicit prompts, one per stream.
    prompts: Option<Vec<String>>,
}

/// One prompt per stream. See `marked` and `cycled`.
pub(super) fn prompts(tokens: &dyn Tokens, ask: &Measure) -> Result<Vec<Vec<u32>>, String> {
    let encode = |text: &str| tokens.encode(text).map_err(|e| e.to_string());
    if let Some(list) = &ask.prompts {
        if ask.text.is_some() || ask.prompt_tokens.is_some() || ask.streams.is_some() {
            return Err("`prompts` conflicts with `prompt_tokens`, `streams`, or `text`".into());
        }
        let ids: Vec<_> = list.iter().map(|p| encode(p)).collect::<Result<_, _>>()?;
        if ids.iter().any(Vec::is_empty) {
            return Err("`prompts` entry has no tokens".into());
        }
        return Ok(ids);
    }
    let Some(prompt_tokens) = ask.prompt_tokens else {
        return Err("give `prompt_tokens` or `prompts`".into());
    };
    let streams = ask.streams.unwrap_or(1);
    let Some(text) = &ask.text else {
        let body = encode(&SENTENCE.repeat(prompt_tokens))?;
        let mut out = Vec::with_capacity(streams);
        for i in 0..streams {
            let mut prompt = encode(&marked(i, streams))?;
            prompt.extend_from_slice(&body);
            prompt.truncate(prompt_tokens.max(1));
            out.push(prompt);
        }
        return Ok(out);
    };
    let once = encode(text)?;
    if once.is_empty() {
        return Err("`text` has no tokens".into());
    }
    Ok(cycled(&once, streams, prompt_tokens))
}

/// Stream `i`'s lead character and number. None for one stream.
fn marked(i: usize, streams: usize) -> String {
    if streams == 1 {
        return String::new();
    }
    // Best effort: tokenizers may still share a first token.
    let leads = usize::from(b'~' - b'!') + 1;
    let lead = char::from(b'!' + (i % leads) as u8);
    format!("{lead} {i}\n")
}

/// Stream `i` starts `i / streams` into `once`, cycling.
fn cycled(once: &[u32], streams: usize, prompt_tokens: usize) -> Vec<Vec<u32>> {
    let mut out = Vec::with_capacity(streams);
    for i in 0..streams {
        let cycled = once.iter().cycle().skip(i * once.len() / streams);
        out.push(cycled.take(prompt_tokens.max(1)).copied().collect());
    }
    out
}

/// One stream's answer, with seconds from the measure's start.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub(super) struct Ran {
    pub(super) prompt_tokens: usize,
    pub(super) tokens: usize,
    /// Prompt tokens that kept rows covered.
    pub(super) cached: usize,
    /// Seconds to the first token. None without tokens.
    pub(super) first: Option<f64>,
    /// Seconds to the last token. None without tokens.
    pub(super) last: Option<f64>,
    /// Seconds to the answer's end.
    pub(super) seconds: f64,
    /// Generated token ids, for parity checks.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(super) token_ids: Vec<u32>,
    /// Speculative decoding stats for this stream, if active.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) spec: Option<tessera_engine::SpecStats>,
}

/// Answers every prompt at once through `generator`.
pub(super) fn run(
    prompts: Vec<Vec<u32>>,
    tokens: usize,
    generator: &dyn Generator,
) -> Result<Vec<Ran>, String> {
    let start = Instant::now();
    let (done, finished) = channel();
    let count = prompts.len();
    for (at, prompt) in prompts.into_iter().enumerate() {
        let (done, prompt_tokens) = (done.clone(), prompt.len());
        let (mut first, mut last, mut seen, mut spec) = (None, None, 0, None);
        let mut token_ids = Vec::with_capacity(tokens);
        let sink = move |step| {
            let now = start.elapsed().as_secs_f64();
            // A cut stop's last token shows only in `Done`.
            let count = match &step {
                Step::Logprob(_) => seen,
                Step::Spec(s) => {
                    spec = Some(s.clone());
                    seen
                }
                Step::Token { id, .. } => {
                    token_ids.push(*id);
                    seen + 1
                }
                Step::Text { token, .. } => *token,
                Step::Done { tokens, .. } => *tokens,
            };
            if count > seen {
                seen = count;
                first.get_or_insert(now);
                last = Some(now);
            }
            let Step::Done { tokens, cached, .. } = step else {
                return true;
            };
            let ran = Ran {
                prompt_tokens,
                tokens,
                cached,
                first,
                last,
                seconds: now,
                token_ids: std::mem::take(&mut token_ids),
                spec: spec.take(),
            };
            let _ = done.send((at, ran));
            false
        };
        let params = Params {
            max_tokens: tokens,
            ..Params::default()
        };
        generator
            .generate(prompt, params, Box::new(sink))
            .map_err(|e| e.to_string())?;
    }
    drop(done);
    let mut out = vec![Ran::default(); count];
    for _ in 0..count {
        let (at, ran) = finished.recv().map_err(|e| e.to_string())?;
        out[at] = ran;
    }
    Ok(out)
}

/// Where an apply is.
#[derive(Debug, Default)]
enum Stage {
    /// The engine runs the current recipe.
    #[default]
    Running,
    /// An apply waits for the generator loop.
    Asked(Box<Asked>),
    /// The generator loop reloads the engine.
    Loading,
}

/// An apply's recipe, with the ask each rank lowers.
#[derive(Debug)]
pub(crate) struct Asked {
    pub(crate) recipe: Recipe,
    /// The request body, sent on to the other ranks.
    pub(crate) ask: Vec<u8>,
    /// True when only live speculation knobs changed.
    pub(crate) live: bool,
}

/// Which reload paths a tuner accepts on `/tune/apply`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum ReloadMode {
    #[default]
    Full,
    SpecFull,
    Retune,
}

/// The apply stage and the last reload, under one lock.
#[derive(Debug, Default)]
pub(super) struct Reload {
    stage: Stage,
    loads: u32,
    seconds: f64,
    error: Option<String>,
}

impl Reload {
    /// Running to asked. Refused while an apply is under way.
    pub(super) fn ask(&mut self, asked: Asked) -> Result<(), String> {
        match self.stage {
            Stage::Running => {
                self.stage = Stage::Asked(Box::new(asked));
                Ok(())
            }
            _ => Err("a reload is already running".into()),
        }
    }

    /// Asked to loading. Gives the recipe to load.
    pub(super) fn take(&mut self) -> Option<Asked> {
        match std::mem::take(&mut self.stage) {
            Stage::Asked(asked) => {
                self.stage = Stage::Loading;
                Some(*asked)
            }
            stage => {
                self.stage = stage;
                None
            }
        }
    }

    /// Loading to running, with the reload's time and error.
    pub(super) fn done(&mut self, seconds: f64, error: Option<String>) {
        self.stage = Stage::Running;
        self.loads += 1;
        self.seconds = seconds;
        self.error = error;
    }

    pub(super) fn applying(&self) -> bool {
        !matches!(self.stage, Stage::Running)
    }
}

/// Shared by the HTTP routes and the generator loop.
pub(crate) struct Tuner {
    model: String,
    /// Prefill rows per step, for the prefill report.
    chunk: usize,
    /// Locked while it lowers: its device caches costs in place.
    probe: Mutex<Probe>,
    /// Each layer's blocks and weights, from the built graph.
    layers: Value,
    recipe: Mutex<Recipe>,
    reload: Mutex<Reload>,
    asker: Waker,
    /// Held while a measure runs, so the engine profiles.
    asks: Asks,
    /// Profiles the engine finishes, with their launch counts.
    profiles: (Mutex<Receiver<Ranks>>, Sender<Ranks>),
    /// Other ranks follow this one and reload with it.
    ranked: bool,
    /// Answers the engine runs at once.
    slots: usize,
    /// Reload mode for `/tune/apply`.
    mode: ReloadMode,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// The text of a caught panic.
fn panicked(e: Box<dyn std::any::Any + Send>) -> String {
    match (e.downcast_ref::<&str>(), e.downcast_ref::<String>()) {
        (Some(s), _) => s.to_string(),
        (_, Some(s)) => s.clone(),
        _ => "lowering panicked".into(),
    }
}

impl Tuner {
    pub(in crate::task) fn new(
        model: &str,
        engine: &Engine,
        graph: &Graph,
        chunk: usize,
        recipe: &Recipe,
        (asker, asks): (Waker, Option<Asks>),
    ) -> Self {
        let (sender, profiles) = channel();
        Self {
            model: model.into(),
            chunk,
            probe: Mutex::new(engine.probe()),
            layers: layer_shapes(graph),
            recipe: Mutex::new(recipe.clone()),
            reload: Mutex::new(Reload::default()),
            asker,
            asks: asks.unwrap_or_default(),
            profiles: (Mutex::new(profiles), sender),
            ranked: false,
            slots: 1,
            mode: ReloadMode::Full,
        }
    }

    /// Sets which reload paths `/tune/apply` accepts.
    pub(crate) fn reload_mode(mut self, mode: ReloadMode) -> Self {
        self.mode = mode;
        self
    }

    /// The same tuner, leading the ranks that follow.
    pub(crate) fn ranked(mut self, ranked: bool) -> Self {
        self.ranked = ranked;
        self
    }

    /// The same tuner, measuring up to `slots` answers at once.
    pub(crate) fn slots(mut self, slots: usize) -> Self {
        self.slots = slots;
        self
    }

    /// Has `engine` hand its profiles here.
    pub(crate) fn attach(&self, engine: &mut Engine) {
        let sender = self.profiles.1.clone();
        let sink = move |ranks| {
            let _ = sender.send(ranks);
        };
        engine.profile_into(self.asks.clone(), Box::new(sink));
    }

    /// Whether an apply waits for the loop.
    pub(crate) fn asked(&self) -> bool {
        lock(&self.reload).applying()
    }

    /// The recipe an apply waits with, if any.
    pub(crate) fn take(&self) -> Option<Asked> {
        lock(&self.reload).take()
    }

    /// Records a reload. `engine` runs `recipe` now.
    pub(crate) fn loaded(
        &self,
        engine: &Engine,
        recipe: &Recipe,
        seconds: f64,
        error: Option<String>,
    ) {
        *lock(&self.probe) = engine.probe();
        *lock(&self.recipe) = recipe.clone();
        lock(&self.reload).done(seconds, error);
    }

    /// Records a fast-path live knob swap.
    pub(crate) fn loaded_live(&self, recipe: &Recipe, seconds: f64) {
        *lock(&self.recipe) = recipe.clone();
        lock(&self.reload).done(seconds, None);
    }

    /// The running recipe with the asked fields replaced.
    fn read(&self, ask: &[u8]) -> Result<(Recipe, Lowers), String> {
        merged(&lock(&self.recipe), ask, self.chunk)
    }

    /// Decode and prefill reports for `recipe`.
    fn lowered(&self, recipe: &Recipe, lowers: &Lowers) -> Result<Value, String> {
        lower(&lock(&self.probe), recipe, lowers)
    }
}

/// `now` with the asked fields replaced, and rows to lower.
fn merged(now: &Recipe, ask: &[u8], chunk: usize) -> Result<(Recipe, Lowers), String> {
    let ask: Ask = serde_json::from_slice(ask).map_err(|e| e.to_string())?;
    let mut fields = serde_json::to_value(now).map_err(|e| e.to_string())?;
    for (key, value) in ask.recipe {
        fields[key] = value;
    }
    let mut recipe: Recipe = serde_json::from_value(fields).map_err(|e| e.to_string())?;
    recipe.settle();
    recipe.pins.mixed = now.pins.mixed.clone();
    recipe.rules = now.rules.clone();
    recipe.config = now.config.clone();
    let lowers = Lowers {
        rows: ask.rows.unwrap_or(Rows::One(1)),
        prefill: ask.prefill_rows.unwrap_or(chunk),
    };
    Ok((recipe, lowers))
}

/// Each step's `[key, estimate µs, bound µs]`, in step order.
pub(super) fn step_us(steps: impl Iterator<Item = (String, (f64, f64))>) -> Value {
    Value::Array(
        steps
            .map(|(k, (e, b))| json!([k, e * 1e6, b * 1e6]))
            .collect(),
    )
}

/// One report for `launch` under `recipe`.
fn report(probe: &Probe, recipe: &Recipe, launch: Launch) -> Result<Value, String> {
    let tried = catch_unwind(AssertUnwindSafe(|| probe.explain(recipe, launch)));
    let lowered = tried.map_err(panicked)?.map_err(|e| e.to_string())?;
    let (plan, report) = (&lowered.plan, &lowered.report);
    let mut out = summary(report, plan);
    out["spots"] = spots(probe.graph_of(&lowered), plan, report);
    let cost = probe.cost.clone().with(recipe);
    // The estimate is timed when available.
    let steps = plan.steps.iter().map(|s| {
        let est = cost.step_seconds(plan, s).map_or(f64::NAN, |s| s.0);
        (
            Profile::key(s),
            (est, cost.bound(&*s.kernel, s.write.len).unwrap_or(f64::NAN)),
        )
    });
    out["step_us"] = step_us(steps);
    let rows = match launch {
        Launch::Decode(rows) | Launch::Prefill(rows) => rows as u64,
    };
    let (backend, chip) = probe.chip();
    let rules = plan.steps.iter().map(|s| s.rule).collect();
    let mut vals = values(&rules, backend, &Target { rows, chip }, &recipe.shape);
    if let Value::Array(list) = &mut vals {
        list.extend(plain_values(&report.knobs));
    }
    out["values"] = vals;
    out["target"] = json!({"rows": rows, "chip": chip});
    Ok(out)
}

/// Decode and prefill reports for `recipe` on `probe`.
fn lower(probe: &Probe, recipe: &Recipe, lowers: &Lowers) -> Result<Value, String> {
    let decode = |rows| report(probe, recipe, Launch::Decode(rows));
    let decode = match &lowers.rows {
        Rows::One(rows) => decode(*rows)?,
        Rows::Each(each) => {
            let mut reports = Vec::new();
            for &rows in each {
                reports.push(decode(rows)?);
            }
            Value::Array(reports)
        }
    };
    let prefill = report(probe, recipe, Launch::Prefill(lowers.prefill))?;
    Ok(json!({"decode": decode, "prefill": prefill}))
}

/// The recipe `ask` makes of `now`, if `engine` lowers it.
pub(crate) fn prepare(
    engine: &Engine,
    now: &Recipe,
    ask: &[u8],
    chunk: usize,
) -> Result<Recipe, String> {
    let (recipe, lowers) = merged(now, ask, chunk)?;
    lower(&engine.probe(), &recipe, &lowers)?;
    Ok(recipe)
}

/// The row counts an explain lowers.
struct Lowers {
    rows: Rows,
    prefill: usize,
}

/// Each knob value the files of `rules` read at `target`.
pub(super) fn values(
    rules: &BTreeSet<&str>,
    backend: &str,
    target: &Target,
    knobs: &Knobs,
) -> Value {
    let mut out = Vec::new();
    for m in MODULES.iter() {
        let on = m.backend().is_some_and(|b| b.name() == backend);
        if !on || !rules.contains(m.rule) {
            continue;
        }
        for d in m.defines.iter().filter(|d| d.knob.is_some()) {
            let Some((value, set)) = m.value(d, knobs, target) else {
                continue;
            };
            let from = match (set, value == d.base) {
                (true, _) => "recipe",
                (false, false) => "entry",
                (false, true) if d.unset => "unset",
                (false, true) => "base",
            };
            out.push(json!({
                "kernel": m.kernel(), "file": m.file, "rule": m.rule, "name": d.name,
                "define": d.define, "value": value, "from": from,
            }));
        }
    }
    Value::Array(out)
}

/// Each plain knob read recorded while explaining a plan.
pub(super) fn plain_values(reads: &[KnobRead]) -> Vec<Value> {
    let mut out = Vec::with_capacity(reads.len());
    for r in reads {
        out.push(json!({
            "kind": "plain", "rule": r.rule, "kernel": r.kernel, "name": r.name,
            "value": r.value, "default": r.default, "from": r.from, "chosen": r.chosen,
        }));
    }
    out
}

/// Entries of `name` as JSON.
fn entries_of(entries: &[KnobEntry], name: &str) -> Vec<Value> {
    let mut out = Vec::new();
    for e in entries.iter().filter(|e| e.name == name) {
        out.push(json!({"value": e.value, "rows": e.rows, "chip": e.chip}));
    }
    out
}

/// Plain knob override entries from `tables` as JSON.
pub(super) fn plain_entries(tables: &[KnobTable], kernel: &str, name: &str) -> Vec<Value> {
    tables
        .iter()
        .filter(|t| t.kernel == kernel)
        .flat_map(|t| entries_of(t.entries, name))
        .collect()
}

/// A knob as JSON, with any kernel base values.
fn knob_row(
    kernel: &str,
    name: &str,
    range: (u64, u64),
    default: Option<u64>,
    legacy_env: Option<&str>,
) -> Value {
    let live = kernel == "spec" && tessera_engine::is_live_spec(name);
    let mut row = json!({
        "kernel": kernel, "name": name, "least": range.0, "most": range.1, "live": live,
    });
    if let Some(env) = legacy_env {
        row["legacy_env"] = json!(env);
    }
    let held = BASES.iter().find_map(|b| {
        let d = b.defines.iter().find(|d| d.name == name)?;
        (b.kernel() == kernel).then_some((b, d))
    });
    let Some((base, d)) = held else {
        row["kind"] = json!("plain");
        row["default"] = json!(default);
        let entries = plain_entries(&KNOB_TABLES, kernel, name);
        if !entries.is_empty() {
            row["entries"] = json!(entries);
        }
        return row;
    };
    let mut files = Vec::new();
    for m in MODULES.iter().filter(|m| m.key() == base.key()) {
        files.push(json!({
            "backend": m.backend().map(|b| b.name()), "file": m.file,
            "reads": m.uses(d.define), "entries": entries_of(m.entries[1], name),
        }));
    }
    row["kind"] = json!("base");
    row["base"] = json!(d.base);
    row["define"] = json!(d.define);
    row["unset"] = json!(d.unset);
    row["entries"] = json!(entries_of(base.entries, name));
    row["files"] = json!(files);
    row
}

/// One report and plan as JSON.
fn summary(report: &Report, plan: &Plan) -> Value {
    let mut kernels: BTreeMap<(&str, String), usize> = BTreeMap::new();
    for step in &plan.steps {
        *kernels
            .entry((step.rule, step.kernel.name().to_string()))
            .or_default() += 1;
    }
    let mut counted = Vec::new();
    for ((rule, kernel), count) in kernels {
        counted.push(json!({"rule": rule, "kernel": kernel, "count": count}));
    }
    let mut findings = Vec::new();
    for f in &report.findings {
        let mut rejections = Vec::new();
        for r in &f.rejections {
            rejections.push(json!({"rule": r.rule, "reason": r.reason}));
        }
        findings.push(json!({
            "site": f.site, "rule": f.rule, "kernel": f.kernel, "count": f.count,
            "ms": f.ms, "region": f.region, "rejections": rejections,
        }));
    }
    json!({
        "label": report.label,
        "ops": report.total_ops,
        "ms": report.total_ms,
        "unused_favor": report.unused_favor,
        "weight_widens": report.weight_widens,
        "fallbacks": report.has_fallbacks(),
        "findings": findings,
        "kernels": counted,
        "bytes": bytes(plan),
        "fingerprint": format!("{:016x}", plan.fingerprint()),
    })
}

/// Kernels, proposing rules and written forms, by label.
fn spots(g: &Graph, plan: &Plan, report: &Report) -> Value {
    #[derive(Default)]
    struct Spot<'a> {
        kernels: BTreeMap<&'a str, usize>,
        rules: BTreeSet<&'a str>,
        forms: BTreeMap<&'a str, usize>,
        keys: BTreeMap<String, usize>,
        variants: Vec<Value>,
        steps: Vec<Value>,
    }
    let labels = labels(g);
    let mut out: BTreeMap<&str, Spot> = BTreeMap::new();
    for (at, rules) in &report.offered {
        let known = tessera_engine::rules();
        let named = rules.iter().filter(|r| known.iter().any(|k| k.name == **r));
        let spot = out.entry(labels[at.0 as usize].as_str()).or_default();
        spot.rules.extend(named);
    }
    for v in &report.variants {
        let mut ways = Vec::new();
        for (rule, kernels, ms, ops) in &v.ways {
            ways.push(json!({"rule": rule, "kernels": kernels, "ms": ms, "ops": ops}));
        }
        let spot = out.entry(labels[v.node.0 as usize].as_str()).or_default();
        let variant = json!({"site": v.site, "chosen": v.chosen, "ways": ways});
        spot.variants.push(variant);
    }
    for step in &plan.steps {
        let Some(at) = step.covers.first() else {
            continue;
        };
        let spot = out.entry(labels[at.0 as usize].as_str()).or_default();
        *spot.kernels.entry(step.kernel.name()).or_default() += 1;
        *spot.forms.entry(step.write.form.name()).or_default() += 1;
        *spot.keys.entry(Profile::key(step)).or_default() += 1;
        let mut ops = Vec::new();
        let mut wire = None;
        for &c in &step.covers {
            let n = g.node(c);
            ops.push(op_name(&n.op));
            wire = wire.or(n.numerics.and_then(|m| m.wire));
        }
        spot.steps.push(json!({
            "key": Profile::key(step), "rule": step.rule, "lane": step.lane,
            "ops": ops, "wire": wire.map(|w| format!("{w:?}")),
        }));
    }
    let mut json = serde_json::Map::new();
    for (label, s) in out {
        let spot = json!({
            "kernels": s.kernels, "rules": s.rules, "forms": s.forms, "variants": s.variants, "keys": s.keys, "steps": s.steps,
        });
        json.insert(label.into(), spot);
    }
    Value::Object(json)
}

/// A short name for `op`, or a row's stages.
fn op_name(op: &Op) -> String {
    let head = |text: String| text.split(['(', ' ', '{']).next().unwrap_or("").to_string();
    match op {
        Op::Row(row) => row
            .0
            .iter()
            .map(|s| head(format!("{s:?}")))
            .collect::<Vec<_>>()
            .join("+"),
        op => head(format!("{op:?}")),
    }
}

/// Each layer of `g` by number: its blocks and weights.
fn layer_shapes(g: &Graph) -> Value {
    let mut by: BTreeMap<u32, Value> = BTreeMap::new();
    for (k, i) in layers(g) {
        let layer = &g.regions[i];
        let mut blocks = Vec::new();
        for r in &g.regions {
            if layer.start <= r.start && r.end <= layer.end && r != layer {
                blocks.push(format!("{:?}", r.kind).to_lowercase());
            }
        }
        let mut weights = Vec::new();
        for n in &g.nodes[layer.start.0 as usize..layer.end.0 as usize] {
            for a in &n.args {
                if let Op::Weight(w) = g.node(*a).op {
                    weights.push(PathSeg::dotted(&g.weights[w as usize].path));
                }
            }
        }
        by.entry(k)
            .or_insert_with(|| json!({"index": k, "blocks": blocks, "weights": weights}));
    }
    json!(by.into_values().collect::<Vec<_>>())
}

/// Device bytes by use: weights, kept rows and the rest.
fn bytes(plan: &Plan) -> Value {
    let mut used = vec![0u8; plan.buffers.len()];
    for w in &plan.weights {
        used[w.slot.buffer as usize] = 1;
    }
    for (_, slot) in &plan.kept {
        used[slot.buffer as usize] = 2;
    }
    let mut sums = [0usize; 3];
    for (at, size) in plan.buffers.iter().enumerate() {
        sums[used[at] as usize] += size;
    }
    json!({"scratch": sums[0], "weights": sums[1], "kept": sums[2]})
}

/// Per-rank kernel times, and each key's slowest time.
fn slowest(ranks: &Ranks) -> (Value, Vec<Value>) {
    let mut spent = serde_json::Map::new();
    let mut each = Vec::new();
    for profile in ranks.profiles.iter().flatten() {
        let mut mine = serde_json::Map::new();
        for (key, s) in &profile.spent {
            let attrs = s.attrs.map(|a| {
                json!({
                    "regs": a.regs, "local": a.local_bytes, "shared": a.shared_bytes,
                    "ctas": a.ctas_per_sm,
                })
            });
            let row = json!({"seconds": s.seconds, "count": s.count, "attrs": attrs});
            mine.insert(key.clone(), row.clone());
            let slower = spent
                .get(key)
                .is_none_or(|was| was["seconds"].as_f64() < Some(s.seconds));
            if slower {
                spent.insert(key.clone(), row);
            }
        }
        each.push(Value::Object(mine));
    }
    (Value::Object(spent), each)
}

impl Tune for Tuner {
    fn schema(&self) -> Value {
        let probe = lock(&self.probe);
        let pins = lock(&self.recipe).pins.clone();
        let mut forms = Vec::new();
        for f in form::LOADS.iter() {
            forms.push(json!({
                "name": f.name(), "dtype": format!("{:?}", f.dtype()),
                "stores": f.stores() && f.dtype().is_float(), "packs": f.packs(),
            }));
        }
        let mut knobs = Vec::new();
        for k in tessera_engine::knobs() {
            knobs.push(knob_row(
                k.kernel,
                k.name,
                (k.least, k.most),
                k.default,
                k.legacy_env,
            ));
        }
        let mut weights = Vec::new();
        for w in &probe.graph().weights {
            weights.push(json!({
                "path": PathSeg::dotted(&w.path),
                "shape": w.ty.shape.to_string(),
                "form": pins.form(&w.path).name(),
            }));
        }
        let mut rules: Vec<&str> = tessera_engine::rules().iter().map(|r| r.name).collect();
        rules.sort_unstable();
        rules.dedup();
        let layouts: Vec<&str> = LAYOUTS.iter().map(|l| l.name()).collect();
        let sites: Vec<&str> = SITES.iter().map(|(name, _)| *name).collect();
        json!({
            "model": self.model,
            "device": probe.device(),
            "forms": forms,
            "sites": sites,
            "knobs": knobs,
            "rules": rules,
            "layouts": layouts,
            "weights": weights,
            "prefill_rows": self.chunk,
            "slots": self.slots,
            "ranked": self.ranked,
            "layers": self.layers,
        })
    }

    fn recipe(&self) -> Value {
        let recipe = lock(&self.recipe).clone();
        let reload = lock(&self.reload);
        json!({
            "recipe": recipe,
            "applying": reload.applying(),
            "loads": reload.loads,
            "seconds": reload.seconds,
            "error": reload.error,
        })
    }

    fn explain(&self, ask: &[u8]) -> Result<Value, String> {
        let (recipe, lowers) = self.read(ask)?;
        self.lowered(&recipe, &lowers)
    }

    fn measure(
        &self,
        ask: &[u8],
        tokens: &dyn Tokens,
        generator: &dyn Generator,
    ) -> Result<Value, String> {
        let ask: Measure = serde_json::from_slice(ask).map_err(|e| e.to_string())?;
        if ask.prompts.is_none() && !(1..=self.slots).contains(&ask.streams.unwrap_or(1)) {
            return Err(format!("`streams` takes 1 to {}", self.slots));
        }
        let prompts = prompts(tokens, &ask)?;
        if !(1..=self.slots).contains(&prompts.len()) {
            return Err(format!("`prompts` takes 1 to {}", self.slots));
        }
        let profiles = lock(&self.profiles.0);
        while profiles.try_recv().is_ok() {}
        let ticket = self.asks.hold();
        // Process-global counter delta. `/tune/measure` assumes exclusive traffic.
        let spec_win = tessera_engine::SpecStats::metrics_window();
        let start = Instant::now();
        let streams = run(prompts, ask.tokens, generator)?;
        let seconds = start.elapsed().as_secs_f64();
        let spec_metrics = spec_win.finish();
        // Profiling stops at the engine's next step: wake it.
        drop(ticket);
        self.asker.asked();
        let ranks = profiles.recv().map_err(|e| e.to_string())?;
        let (spent, each) = slowest(&ranks);
        let prompt_tokens: usize = streams.iter().map(|s| s.prompt_tokens).sum();
        let made: usize = streams.iter().map(|s| s.tokens).sum();
        Ok(json!({
            "launches": ranks.launches, "prompt_tokens": prompt_tokens, "tokens": made,
            "seconds": seconds, "spent": spent, "ranks": each, "streams": streams,
            "spec_metrics": spec_metrics,
        }))
    }

    fn apply(&self, ask: &[u8]) -> Result<Value, String> {
        let current = lock(&self.recipe).clone();
        let (recipe, lowers) = merged(&current, ask, self.chunk)?;
        let live = self.mode != ReloadMode::Full && only_live_spec(&current, &recipe);
        if !live && self.mode == ReloadMode::Retune && boot_spec_changed(&current, &recipe) {
            return Err("boot-only spec knobs cannot reload: restart with the recipe".into());
        }
        // A recipe that does not lower never reaches the engine.
        let lowered = (!live)
            .then(|| self.lowered(&recipe, &lowers))
            .transpose()?;
        let ask = ask.to_vec();
        lock(&self.reload).ask(Asked { recipe, ask, live })?;
        self.asker.asked();
        let mut out = json!({"applying": true, "live": live});
        if let Some(lowered) = lowered {
            out["lowered"] = lowered;
        }
        Ok(out)
    }
}

fn spec_knob(spot: &str) -> Option<&str> {
    let (kernel, rest) = spot.split_once(':')?;
    (kernel == "spec").then(|| rest.split_once(',').map_or(rest, |(n, _)| n))
}

/// Whether `now` and `next` agree on the knobs `keep` picks.
fn same_knobs(now: &Recipe, next: &Recipe, keep: impl Fn(&str) -> bool) -> bool {
    let entries = |r: &Recipe| Vec::<(String, u64)>::from(r.shape.clone());
    let (na, nb) = (entries(now), entries(next));
    na.iter()
        .filter(|e| keep(e.0.as_str()))
        .eq(nb.iter().filter(|e| keep(e.0.as_str())))
}

/// Whether `now` and `next` differ on any non-live `spec` knob.
fn boot_spec_changed(now: &Recipe, next: &Recipe) -> bool {
    let boot = |s: &str| spec_knob(s).is_some_and(|n| !tessera_engine::is_live_spec(n));
    !same_knobs(now, next, boot)
}

/// Whether `now` and `next` differ only on live `spec` knobs.
pub(super) fn only_live_spec(now: &Recipe, next: &Recipe) -> bool {
    let (mut a, mut b) = (now.clone(), next.clone());
    (a.shape, b.shape) = (Knobs::default(), Knobs::default());
    let live = |s: &str| spec_knob(s).is_some_and(tessera_engine::is_live_spec);
    a == b && same_knobs(now, next, |s| !live(s))
}

/// Opens under `recipe`, else under `current`. Gives the one used.
pub(crate) fn reopen<T>(
    current: &Recipe,
    recipe: Recipe,
    mut open: impl FnMut(&Recipe) -> Result<T, String>,
) -> Result<(T, Recipe, Option<String>), String> {
    let tried = catch_unwind(AssertUnwindSafe(|| open(&recipe)));
    let failed = match tried.map_err(panicked) {
        Ok(Ok(engine)) => return Ok((engine, recipe, None)),
        Ok(Err(e)) | Err(e) => e,
    };
    eprintln!("tune: reload failed, keeping the last recipe: {failed}");
    let engine = open(current)?;
    Ok((engine, current.clone(), Some(failed)))
}
