//! Pure explain, schema and recipe-merge helpers for `Tune`.

#[cfg(test)]
mod lower_test;

use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Condvar, Mutex};
use tessera_engine::{
    BASES, Graph, KNOB_TABLES, KnobEntry, KnobRead, KnobTable, Knobs, LAYOUTS, Launch, MODULES, Op,
    PathSeg, Pins, Plan, Probe, Profile, Ranks, Recipe, Report, SITES, Target, form, labels,
    layers,
};

/// Decode row counts: one number or a list.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(untagged)]
pub(crate) enum Rows {
    One(usize),
    Each(Vec<usize>),
}

/// Which reports an explain lowers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Phase {
    #[default]
    Both,
    Decode,
    Prefill,
}

/// The row counts, detail level and phase an explain lowers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Lowers {
    pub rows: Rows,
    pub prefill: usize,
    pub spots: bool,
    pub phase: Phase,
}

/// The text of a caught panic.
pub(crate) fn panicked(e: Box<dyn std::any::Any + Send>) -> String {
    match (e.downcast_ref::<&str>(), e.downcast_ref::<String>()) {
        (Some(s), _) => s.to_string(),
        (_, Some(s)) => s.clone(),
        _ => "lowering panicked".into(),
    }
}

/// Replaces `patch` keys on `now`, keeping hidden runtime fields.
pub(crate) fn merge_recipe(
    now: &Recipe,
    patch: serde_json::Map<String, Value>,
) -> Result<Recipe, String> {
    let mut fields = serde_json::to_value(now).map_err(|e| e.to_string())?;
    for (key, value) in patch {
        fields[key] = value;
    }
    let mut recipe: Recipe = serde_json::from_value(fields).map_err(|e| e.to_string())?;
    recipe.settle();
    recipe.pins.input_scales = now.pins.input_scales.clone();
    recipe.pins.mixed = now.pins.mixed.clone();
    recipe.pins.share_align = now.pins.share_align.clone();
    recipe.rules = now.rules.clone();
    recipe.config = now.config.clone();
    Ok(recipe)
}

/// Each step's `[key, estimate µs, bound µs]`, in step order.
fn step_us(steps: impl Iterator<Item = (String, (f64, f64))>) -> Value {
    Value::Array(
        steps
            .map(|(k, (e, b))| json!([k, e * 1e6, b * 1e6]))
            .collect(),
    )
}

/// One report for `launch` under `recipe`.
fn report(
    probe: &Probe,
    recipe: &Recipe,
    launch: Launch,
    with_spots: bool,
) -> Result<Value, String> {
    let tried = catch_unwind(AssertUnwindSafe(|| probe.explain(recipe, launch)));
    let lowered = tried.map_err(panicked)?.map_err(|e| e.to_string())?;
    let (plan, report) = (&lowered.plan, &lowered.report);
    let mut out = summary(report, plan);
    if with_spots {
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
    }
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
pub(crate) fn lower(probe: &Probe, recipe: &Recipe, lowers: &Lowers) -> Result<Value, String> {
    let decode = |rows| report(probe, recipe, Launch::Decode(rows), lowers.spots);
    let decode_all = || match &lowers.rows {
        Rows::One(rows) => decode(*rows),
        Rows::Each(each) => each.iter().map(|&r| decode(r)).collect(),
    };
    let prefill = || report(probe, recipe, Launch::Prefill(lowers.prefill), lowers.spots);
    if lowers.phase != Phase::Prefill {
        check_rows(&lowers.rows)?;
    }
    if lowers.phase != Phase::Decode && lowers.prefill == 0 {
        return Err("`prefill_rows` must be at least 1".into());
    }
    match lowers.phase {
        Phase::Both => Ok(json!({"decode": decode_all()?, "prefill": prefill()?})),
        Phase::Decode => Ok(json!({"decode": decode_all()?})),
        Phase::Prefill => Ok(json!({"prefill": prefill()?})),
    }
}

/// Rejects empty or zero decode rows.
fn check_rows(rows: &Rows) -> Result<(), String> {
    match rows {
        Rows::Each(each) if each.is_empty() => Err("`rows` must not be empty".into()),
        Rows::One(0) => Err("`rows` must be at least 1".into()),
        Rows::Each(each) if each.contains(&0) => Err("`rows` must be at least 1".into()),
        _ => Ok(()),
    }
}

/// Each knob value the files of `rules` read at `target`.
fn values(rules: &BTreeSet<&str>, backend: &str, target: &Target, knobs: &Knobs) -> Value {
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
fn plain_values(reads: &[KnobRead]) -> Vec<Value> {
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
fn plain_entries<'a>(
    tables: impl IntoIterator<Item = &'a KnobTable>,
    kernel: &str,
    name: &str,
) -> Vec<Value> {
    tables
        .into_iter()
        .filter(|t| t.kernel == kernel)
        .flat_map(|t| entries_of(t.entries, name))
        .collect()
}

/// Whether `name` trades precision or determinism for speed.
pub fn is_lossy_knob(name: &str) -> bool {
    Knobs::is_lossy_knob(name)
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
    let lossy = is_lossy_knob(name);
    let mut row = json!({
        "kernel": kernel, "name": name, "least": range.0, "most": range.1, "live": live, "lossy": lossy,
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
        let entries = plain_entries(KNOB_TABLES.iter().map(|t| &t.value), kernel, name);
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
pub(crate) fn layer_shapes(g: &Graph) -> Value {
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

/// Weight paths, shapes and active forms for schema output.
pub(crate) fn schema_weights(g: &Graph, pins: &Pins) -> Vec<Value> {
    g.weights
        .iter()
        .map(|w| {
            json!({
                "path": PathSeg::dotted(&w.path),
                "shape": w.ty.shape.to_string(),
                "form": pins.form(&w.path).name(),
            })
        })
        .collect()
}

/// Builds the `/tune/schema` JSON payload for a target probe.
pub(crate) fn schema_body(
    (model, build): (&str, &str),
    probe: &Probe,
    pins: &Pins,
    layers: &Value,
    (chunk, slots, ranked, world_size): (usize, usize, bool, usize),
) -> Value {
    let forms: Vec<_> = form::LOADS
        .iter()
        .map(|f| {
            json!({
                "name": f.name(), "dtype": format!("{:?}", f.dtype()),
                "stores": f.stores() && f.dtype().is_float(), "packs": f.packs(),
            })
        })
        .collect();
    let knobs: Vec<_> = tessera_engine::knobs()
        .iter()
        .map(|k| knob_row(k.kernel, k.name, (k.least, k.most), k.default, k.legacy_env))
        .collect();
    let mut rules: Vec<&str> = tessera_engine::rules().iter().map(|r| r.name).collect();
    rules.sort_unstable();
    rules.dedup();
    let layouts: Vec<&str> = LAYOUTS.iter().map(|l| l.name()).collect();
    let sites: Vec<&str> = SITES.iter().map(|(name, _)| *name).collect();
    let (backend, chip) = probe.chip();
    let tesserax_version = env!("CARGO_PKG_VERSION");
    let weights = schema_weights(probe.graph(), pins);
    let schema_hash = fnv1a_hex(
        &json!([
            &knobs, &rules, &sites, &layouts, &forms, chunk, slots, layers,
        ])
        .to_string(),
    );
    json!({
        "model": model,
        "device": probe.device(),
        "backend": backend,
        "chip": chip,
        "vram_bytes": probe.memory(),
        "tesserax_version": tesserax_version,
        "base_hash": Value::Null,
        "schema_hash": schema_hash,
        "forms": forms,
        "sites": sites,
        "knobs": knobs,
        "rules": rules,
        "layouts": layouts,
        "weights": weights,
        "prefill_rows": chunk,
        "slots": slots,
        "ranked": ranked,
        "world_size": world_size,
        "build": build,
        "layers": layers,
    })
}

/// FNV-1a 32-bit hex digest matching `search.js`'s `hashOf`.
fn fnv1a_hex(text: &str) -> String {
    let mut h: u32 = 0x811c9dc5;
    for b in text.as_bytes() {
        h = (h ^ u32::from(*b)).wrapping_mul(0x01000193);
    }
    format!("{h:x}")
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
pub(crate) fn slowest(ranks: &Ranks) -> (Value, Vec<Value>) {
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

/// Each knob's spot and value.
fn entries(shape: &Knobs) -> Vec<(String, u64)> {
    shape.clone().into()
}

fn spec_knob(spot: &str) -> Option<&str> {
    let (kernel, rest) = spot.split_once(':')?;
    (kernel == "spec").then(|| rest.split_once(',').map_or(rest, |(n, _)| n))
}

fn is_live_entry(spot: &str) -> bool {
    spec_knob(spot).is_some_and(tessera_engine::is_live_spec)
}

fn is_boot_spec(spot: &str) -> bool {
    spec_knob(spot).is_some_and(|n| !tessera_engine::is_live_spec(n))
}

/// Rejects `spec:*` knobs inside a drafter recipe.
pub(crate) fn check_draft_spec(shape: &Knobs) -> Result<(), String> {
    for (spot, _) in entries(shape) {
        if spec_knob(&spot).is_some() {
            return Err(format!(
                "draft recipe cannot set spec:* knob `{spot}`: set it on target recipe"
            ));
        }
    }
    Ok(())
}

/// Returns `shape` with all `spec:*` entries removed.
pub(crate) fn without_spec(shape: &Knobs) -> Knobs {
    let mut kept = entries(shape);
    kept.retain(|(spot, _)| spec_knob(spot).is_none());
    Knobs::try_from(kept).expect("subset of validated knobs")
}

/// Slow-path reload action for a speculative `/tune/apply`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReloadPlan {
    /// Only target retune or reload runs.
    TargetOnly,
    /// Only the drafter reopens while target stays untouched.
    DraftOnly,
    /// Reopen drafter first, then apply live target knobs.
    DraftThenLive,
    /// Reopen target and drafter together.
    Both,
}

/// Chooses the slow-path reload plan for target and draft changes.
pub(crate) fn reload_plan(target_changed: bool, target_live: bool, has_draft: bool) -> ReloadPlan {
    match (target_changed, target_live, has_draft) {
        (_, _, false) => ReloadPlan::TargetOnly,
        (false, _, true) => ReloadPlan::DraftOnly,
        (true, true, true) => ReloadPlan::DraftThenLive,
        (true, false, true) => ReloadPlan::Both,
    }
}

/// Whether `now` and `next` differ on any non-live `spec` knob.
pub(crate) fn boot_spec_changed(now: &Recipe, next: &Recipe) -> bool {
    let keep = |e: &(String, u64)| is_boot_spec(&e.0);
    let (na, nb) = (entries(&now.shape), entries(&next.shape));
    !na.into_iter().filter(keep).eq(nb.into_iter().filter(keep))
}

/// Whether `now` and `next` differ only on live `spec` knobs.
pub(crate) fn only_live_spec(now: &Recipe, next: &Recipe) -> bool {
    let (mut a, mut b) = (now.clone(), next.clone());
    (a.shape, b.shape) = (Knobs::default(), Knobs::default());
    let keep = |e: &(String, u64)| !is_live_entry(&e.0);
    let (na, nb) = (entries(&now.shape), entries(&next.shape));
    a == b && na.into_iter().filter(keep).eq(nb.into_iter().filter(keep))
}

#[derive(Default)]
struct ProfileState {
    ready: Option<Ranks>,
    waiting: bool,
    attached: usize,
    aborted: Option<String>,
}

impl ProfileState {
    /// Fails when the worker stopped or aborted.
    fn alive(&self) -> Result<(), String> {
        if let Some(err) = &self.aborted {
            return Err(err.clone());
        }
        if self.attached == 0 {
            return Err("model stopped before returning a profile".into());
        }
        Ok(())
    }
}

/// Profile delivery channel waking waiters on worker stop or error.
#[derive(Default)]
pub(crate) struct ProfileBus(Mutex<ProfileState>, Condvar);

/// Armed wait for one profile, clearing wait state on drop.
pub(crate) struct ProfileWait<'a>(&'a ProfileBus);

impl Drop for ProfileWait<'_> {
    fn drop(&mut self) {
        let mut s = self.0.0.lock().unwrap_or_else(|e| e.into_inner());
        s.waiting = false;
        s.ready = None;
    }
}

impl ProfileWait<'_> {
    /// Waits for one profile, or fails if the worker stopped.
    pub(crate) fn recv(self) -> Result<Ranks, String> {
        let mut s = self.0.0.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(ranks) = s.ready.take() {
                return Ok(ranks);
            }
            s.alive()?;
            s = self.0.1.wait(s).unwrap_or_else(|e| e.into_inner());
        }
    }
}

struct Attached(Arc<ProfileBus>);

impl Drop for Attached {
    fn drop(&mut self) {
        let mut s = self.0.0.lock().unwrap_or_else(|e| e.into_inner());
        s.attached = s.attached.saturating_sub(1);
        if s.attached == 0 {
            self.0.1.notify_all();
        }
    }
}

impl ProfileBus {
    /// Creates an engine sink tracked until dropped.
    pub(crate) fn attach_sink(self: &Arc<Self>) -> Box<dyn FnMut(Ranks) + Send> {
        let guard = Attached(self.clone());
        {
            let mut s = self.0.lock().unwrap_or_else(|e| e.into_inner());
            s.attached += 1;
            s.aborted = None;
        }
        let bus = self.clone();
        Box::new(move |ranks| {
            let _keep = &guard;
            let mut s = bus.0.lock().unwrap_or_else(|e| e.into_inner());
            if s.waiting && s.ready.is_none() {
                s.ready = Some(ranks);
                bus.1.notify_all();
            }
        })
    }

    /// Wakes a waiting measure on worker loop error.
    pub(crate) fn abort(&self, error: &str) {
        let mut s = self.0.lock().unwrap_or_else(|e| e.into_inner());
        s.aborted = Some(error.into());
        self.1.notify_all();
    }

    /// Rejects dead or aborted workers before a measure runs.
    pub(crate) fn check(&self) -> Result<(), String> {
        let s = self.0.lock().unwrap_or_else(|e| e.into_inner());
        s.alive()
    }

    /// Arms delivery for the profile flushed after the current hold.
    pub(crate) fn arm(&self) -> Result<ProfileWait<'_>, String> {
        let mut s = self.0.lock().unwrap_or_else(|e| e.into_inner());
        s.alive()?;
        s.ready = None;
        s.waiting = true;
        Ok(ProfileWait(self))
    }
}
