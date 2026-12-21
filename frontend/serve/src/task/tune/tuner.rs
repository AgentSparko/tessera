//! Explains, applies and measures recipes on a running generator.

use crate::lower::{
    Lowers, Phase, ProfileBus, Rows, boot_spec_changed, check_draft_spec, layer_shapes, lower,
    merge_recipe, only_live_spec, panicked, schema_body, schema_weights, slowest, without_spec,
};
use crate::task::intake::Waker;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::VecDeque;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::channel;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Instant;
use tessera_engine::{Asks, Engine, Graph, Probe, Recipe};
use tessera_tasks::api::{Generator, Params, Step, Tokens, Tune};

fn yes() -> bool {
    true
}

/// The body of an explain or apply request.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Ask {
    /// Recipe fields to replace in the running target recipe.
    #[serde(default)]
    recipe: serde_json::Map<String, Value>,
    /// Recipe fields to replace in the running drafter recipe.
    #[serde(default)]
    draft: Option<serde_json::Map<String, Value>>,
    /// Decode rows to lower. One by default.
    rows: Option<Rows>,
    /// Prefill rows to lower. One step's chunk by default.
    prefill_rows: Option<usize>,
    /// Include per-label spots and step estimates.
    #[serde(default = "yes")]
    spots: bool,
    /// Reports to lower on explain. Apply takes only `both`.
    #[serde(default)]
    phase: Phase,
    /// Reload on apply even when the recipe is unchanged.
    #[serde(default)]
    force: bool,
    /// Reset an MTP drafter to inherit the target recipe.
    #[serde(default)]
    draft_reset: bool,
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
    if prompt_tokens == 0 {
        return Err("`prompt_tokens` must be at least 1".into());
    }
    let streams = ask.streams.unwrap_or(1);
    let Some(text) = &ask.text else {
        let body = encode(&SENTENCE.repeat(prompt_tokens))?;
        let mut out = Vec::with_capacity(streams);
        for i in 0..streams {
            let mut prompt = encode(&marked(i, streams))?;
            prompt.extend_from_slice(&body);
            prompt.truncate(prompt_tokens);
            if prompt.is_empty() {
                return Err("prompt has no tokens".into());
            }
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
        out.push(cycled.take(prompt_tokens).copied().collect());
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
        let mut token_ids = Vec::with_capacity(tokens.min(4096));
        let sink = move |step| {
            let now = start.elapsed().as_secs_f64();
            // A cut stop's last token shows only in `Done`.
            let count = match &step {
                Step::Logprob(_) | Step::PromptLogprobs(_) => seen,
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
                Step::Error { .. } => return false,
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
    /// Updated drafter recipe when `/tune/apply` changed `draft`.
    pub(crate) draft: Option<Recipe>,
    /// The request body, sent on to the other ranks.
    pub(crate) ask: Vec<u8>,
    /// True when only live speculation knobs changed.
    pub(crate) live: bool,
    /// The drafter goes back to inheriting the target.
    pub(crate) draft_reset: bool,
    /// Forces a full reload instead of live updates.
    pub(crate) force: bool,
}

/// Which reload paths a tuner accepts on `/tune/apply`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum ReloadMode {
    #[default]
    Full,
    SpecFull,
    Retune,
    LiveOnly,
}

/// The apply stage and the last reload, under one lock.
#[derive(Debug, Default)]
pub(super) struct Reload {
    stage: Stage,
    /// Last finished reload id.
    loads: u64,
    /// Bumped on every finished reload.
    pub(super) generation: u64,
    seconds: f64,
    error: Option<String>,
    /// The worker left, so applies are refused.
    closed: bool,
    /// True once a reload failed without clean fallback.
    unrecovered: bool,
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
        self.loads = self.loads.saturating_add(1);
        self.generation += 1;
        self.seconds = seconds;
        self.error = error;
        self.unrecovered = self.closed;
    }

    /// Fails any pending reload with `error` and refuses later applies.
    pub(super) fn close(&mut self, error: String) {
        let was = self.closed;
        self.closed = true;
        self.unrecovered = true;
        if self.applying() {
            self.done(0.0, Some(error));
        } else if !was {
            self.generation += 1;
        }
    }

    pub(super) fn applying(&self) -> bool {
        !matches!(self.stage, Stage::Running)
    }

    /// Asks `asked` unless a reload ran since `generation`.
    pub(super) fn fenced(&mut self, generation: u64, asked: Option<Asked>) -> Result<u64, String> {
        if self.closed {
            return Err("tuner worker stopped".into());
        }
        if self.applying() {
            return Err("a reload is already running".into());
        }
        if self.generation != generation {
            return Err("recipe changed during apply; retry".into());
        }
        let id = self.loads.checked_add(1).ok_or("load ids exhausted")?;
        if let Some(asked) = asked {
            self.ask(asked)?;
        }
        Ok(id)
    }
}

/// Fails a pending apply when its worker leaves.
pub(crate) struct Abort<'a>(&'a Tuner);

impl Drop for Abort<'_> {
    fn drop(&mut self) {
        self.0.close("reload aborted".into());
    }
}

/// Attached drafter probe and recipe state.
struct DraftTune {
    probe: Mutex<Probe>,
    layers: Value,
    recipe: Mutex<Recipe>,
    block: usize,
    draft_k: AtomicUsize,
    /// False while the drafter inherits the target's spec.
    custom: AtomicBool,
    /// Set by MTP: the drafter can inherit the target.
    inherits: AtomicBool,
}

/// Shared by the HTTP routes and the generator loop.
pub(crate) struct Tuner {
    model: String,
    /// Prefill rows per step, for the prefill report.
    chunk: usize,
    /// Maximum prompt length the target engine accepts.
    context: usize,
    /// Locked while it lowers: its device caches costs in place.
    probe: Mutex<Probe>,
    /// Each layer's blocks and weights, from the built graph.
    layers: Value,
    recipe: Mutex<Recipe>,
    draft: Option<DraftTune>,
    reload: Mutex<Reload>,
    asker: Waker,
    /// Held while a measure runs, so the engine profiles.
    asks: Asks,
    /// Serializes concurrent `/tune/measure` calls.
    measuring: Mutex<()>,
    /// Profiles the engine finishes, with live attachment tracking.
    profiles: Arc<ProfileBus>,
    /// Other ranks follow this one and reload with it.
    ranked: bool,
    /// Ranks in this run.
    world_size: usize,
    /// Answers the engine runs at once.
    slots: usize,
    /// The version and commit `/tune/schema` reports.
    build: String,
    /// Cross-rank sum transport flag (`--sums`), if given.
    sums: Option<String>,
    /// Reload mode for `/tune/apply`.
    mode: ReloadMode,
    /// Recent explains, oldest first. A matching apply skips lowering.
    explained: Mutex<VecDeque<Explained>>,
}

/// A lowered recipe, its settings and its reports.
pub(super) type Explained = (Recipe, Lowers, Value);

/// Explains the tuner keeps.
const EXPLAINED: usize = 16;

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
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
        Self {
            model: model.into(),
            chunk,
            context: engine.context(),
            probe: Mutex::new(engine.probe()),
            layers: layer_shapes(graph),
            recipe: Mutex::new(recipe.clone()),
            draft: None,
            reload: Mutex::new(Reload::default()),
            asker,
            asks: asks.unwrap_or_default(),
            measuring: Mutex::new(()),
            profiles: Arc::new(ProfileBus::default()),
            ranked: false,
            world_size: 1,
            slots: 1,
            build: env!("CARGO_PKG_VERSION").into(),
            sums: None,
            mode: ReloadMode::Full,
            explained: Mutex::new(VecDeque::new()),
        }
    }

    /// Attaches a drafter probe and recipe for `/tune/*`.
    pub(crate) fn with_draft(mut self, probe: Probe, recipe: &Recipe) -> Self {
        let layers = layer_shapes(probe.graph());
        let block = probe.draft_block().unwrap_or(1);
        self.draft = Some(DraftTune {
            probe: Mutex::new(probe),
            layers,
            recipe: Mutex::new(recipe.clone()),
            block,
            draft_k: AtomicUsize::new(block),
            custom: AtomicBool::new(true),
            inherits: AtomicBool::new(false),
        });
        self
    }

    /// Marks whether the drafter recipe is explicit.
    pub(crate) fn mark_draft(&self, custom: bool) {
        if let Some(d) = &self.draft {
            d.custom.store(custom, Ordering::Relaxed);
            d.inherits.store(true, Ordering::Relaxed);
        }
    }

    /// Sets effective draft token cap for `/tune/schema`.
    pub(crate) fn set_draft_k(&self, k: usize) {
        if let Some(d) = &self.draft {
            d.draft_k.store(k, Ordering::Relaxed);
        }
    }

    /// Fails any pending apply and refuses later ones.
    pub(crate) fn close(&self, error: String) {
        lock(&self.reload).close(error);
        self.asker.asked();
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

    /// The same tuner, across `n` ranks.
    pub(crate) fn world_size(mut self, n: usize) -> Self {
        self.world_size = n.max(1);
        self
    }

    /// The same tuner, measuring up to `slots` answers at once.
    pub(crate) fn slots(mut self, slots: usize) -> Self {
        self.slots = slots;
        self
    }

    /// The same tuner, reporting `build` as its version.
    pub(crate) fn build(mut self, build: &str) -> Self {
        self.build = build.into();
        self
    }

    /// Records the `--sums` transport flag for `/tune/schema`.
    pub(crate) fn sums(mut self, sums: Option<&str>) -> Self {
        self.sums = sums.map(str::to_string);
        self
    }

    /// Has `engine` hand its profiles here.
    pub(crate) fn attach(&self, engine: &mut Engine) {
        engine.profile_into(self.asks.clone(), self.profiles.attach_sink());
    }

    /// Wakes a waiting measure on worker loop error.
    pub(crate) fn track<T>(tuner: Option<&Self>, res: Result<T, String>) -> Result<T, String> {
        if let Err(e) = &res
            && let Some(t) = tuner
        {
            t.profiles.abort(e);
        }
        res
    }

    /// Whether an apply waits for the loop.
    pub(crate) fn asked(&self) -> bool {
        lock(&self.reload).applying()
    }

    /// The recipe an apply waits with, if any.
    pub(crate) fn take(&self) -> Option<Asked> {
        lock(&self.reload).take()
    }

    /// Hold while the worker runs. See `Abort`.
    pub(crate) fn guard(&self) -> Abort<'_> {
        Abort(self)
    }

    /// Target and drafter recipes, with the reload generation.
    fn snapshot(&self) -> (Recipe, Option<Recipe>, u64) {
        let reload = lock(&self.reload);
        let draft = self.draft.as_ref().map(|d| lock(&d.recipe).clone());
        (lock(&self.recipe).clone(), draft, reload.generation)
    }

    /// Records a target reload. `engine` runs `recipe` now.
    pub(crate) fn loaded(
        &self,
        engine: &Engine,
        recipe: &Recipe,
        seconds: f64,
        error: Option<String>,
    ) {
        self.loaded_pair(Some((engine, recipe)), None, seconds, error);
    }

    /// Records target and/or drafter reloads under one reload counter tick.
    pub(crate) fn loaded_pair(
        &self,
        target: Option<(&Engine, &Recipe)>,
        draft: Option<(Probe, &Recipe)>,
        seconds: f64,
        error: Option<String>,
    ) {
        let mut reload = lock(&self.reload);
        if let Some((engine, recipe)) = target {
            let mut probe = lock(&self.probe);
            *probe = engine.probe();
            lock(&self.explained).clear();
            *lock(&self.recipe) = recipe.clone();
        }
        if let (Some((probe, recipe)), Some(d)) = (draft, &self.draft) {
            *lock(&d.probe) = probe;
            *lock(&d.recipe) = recipe.clone();
        }
        reload.done(seconds, error);
        drop(reload);
        self.asker.asked();
    }

    /// Records a fast-path live knob swap.
    pub(crate) fn loaded_live(&self, recipe: &Recipe, seconds: f64) {
        {
            let mut reload = lock(&self.reload);
            let _probe = lock(&self.probe);
            lock(&self.explained).clear();
            *lock(&self.recipe) = recipe.clone();
            reload.done(seconds, None);
        }
        self.asker.asked();
    }

    /// Decode and prefill reports for `recipe`.
    fn lowered(&self, recipe: &Recipe, lowers: &Lowers) -> Result<Value, String> {
        lower(&lock(&self.probe), recipe, lowers)
    }

    /// Reports for `recipe`, reusing a matching explain.
    fn lowered_once(&self, recipe: &Recipe, lowers: &Lowers) -> Result<Value, String> {
        match self.cached(recipe, lowers) {
            Some(out) => Ok(out),
            None => self.lowered(recipe, lowers),
        }
    }

    /// Lowers and keeps a miss. Holds the probe until kept.
    fn explain_target(&self, recipe: Recipe, lowers: Lowers) -> Result<Value, String> {
        if let Some(out) = self.cached(&recipe, &lowers) {
            return Ok(out);
        }
        let probe = lock(&self.probe);
        let out = lower(&probe, &recipe, &lowers)?;
        self.remember((recipe, lowers, out.clone()));
        Ok(out)
    }

    /// A kept explain's reports, marked most recent.
    pub(super) fn cached(&self, recipe: &Recipe, lowers: &Lowers) -> Option<Value> {
        let mut kept = lock(&self.explained);
        let at = kept
            .iter()
            .position(|(r, l, _)| r == recipe && l == lowers)?;
        let hit = kept.remove(at)?;
        let out = hit.2.clone();
        kept.push_back(hit);
        Some(out)
    }

    /// Keeps an explain, dropping the oldest past `EXPLAINED`.
    pub(super) fn remember(&self, entry: Explained) {
        let mut kept = lock(&self.explained);
        kept.retain(|(r, l, _)| (r, l) != (&entry.0, &entry.1));
        while kept.len() >= EXPLAINED {
            kept.pop_front();
        }
        kept.push_back(entry);
    }

    /// Merges an optional `draft` patch onto the active drafter recipe.
    fn merge_draft(
        patch: Option<serde_json::Map<String, Value>>,
        cur: Option<Recipe>,
    ) -> Result<Option<(Recipe, bool)>, String> {
        let Some(patch) = patch else {
            return Ok(None);
        };
        let cur = cur.ok_or("no drafter is attached")?;
        let next = merge_recipe(&cur, patch)?;
        check_draft_spec(&next.shape)?;
        let changed = next != cur;
        Ok(Some((next, changed)))
    }

    /// Lowers a drafter recipe on the attached drafter probe.
    fn lowered_draft(&self, recipe: &Recipe, ask: &Ask) -> Result<Value, String> {
        let d = self.draft.as_ref().ok_or("no drafter is attached")?;
        lower(&lock(&d.probe), recipe, &ask_lowers(ask, d.block, d.block)?)
    }
}

/// Lowers settings for `ask`, defaulting decode and prefill rows.
fn ask_lowers(ask: &Ask, rows: usize, prefill: usize) -> Result<Lowers, String> {
    match ask.phase {
        Phase::Decode if ask.prefill_rows.is_some() => {
            return Err("`prefill_rows` conflicts with `phase: decode`".into());
        }
        Phase::Prefill if ask.rows.is_some() => {
            return Err("`rows` conflicts with `phase: prefill`".into());
        }
        _ => {}
    }
    Ok(Lowers {
        rows: ask.rows.clone().unwrap_or(Rows::One(rows)),
        prefill: ask.prefill_rows.unwrap_or(prefill),
        spots: ask.spots,
        phase: ask.phase,
    })
}

/// `now` with the asked fields replaced, and rows to lower.
fn merged(now: &Recipe, ask: &[u8], chunk: usize) -> Result<(Recipe, Lowers), String> {
    let ask: Ask = serde_json::from_slice(ask).map_err(|e| e.to_string())?;
    let lowers = ask_lowers(&ask, 1, chunk)?;
    let recipe = merge_recipe(now, ask.recipe)?;
    Ok((recipe, lowers))
}

/// The recipe `ask` makes of `now`, if `engine` lowers it.
pub(crate) fn prepare(
    engine: &Engine,
    now: &Recipe,
    ask: &[u8],
    chunk: usize,
) -> Result<Recipe, String> {
    let (recipe, mut lowers) = merged(now, ask, chunk)?;
    lowers.spots = false;
    lower(&engine.probe(), &recipe, &lowers)?;
    Ok(recipe)
}

impl Tune for Tuner {
    fn schema(&self) -> Value {
        let probe = lock(&self.probe);
        let pins = lock(&self.recipe).pins.clone();
        let mut out = schema_body(
            (&self.model, &self.build),
            &probe,
            &pins,
            &self.layers,
            (self.chunk, self.slots, self.ranked, self.world_size),
        );
        out["can_reload"] = json!(true);
        out["draft_reload"] = json!(!self.ranked);
        out["explain_spots"] = json!(true);
        out["explain_phase"] = json!(true);
        out["apply_force"] = json!(self.mode != ReloadMode::LiveOnly);
        if let Some(sums) = &self.sums {
            out["sums"] = json!(sums);
        }
        out["reload_mode"] = json!(match self.mode {
            ReloadMode::Full => "full",
            ReloadMode::SpecFull => "spec_full",
            ReloadMode::Retune => "retune",
            ReloadMode::LiveOnly => "live_only",
        });
        if let Some(d) = &self.draft {
            let dp = lock(&d.probe);
            let dpins = lock(&d.recipe).pins.clone();
            out["draft"] = json!({
                "device": dp.device(),
                "weights": schema_weights(dp.graph(), &dpins),
                "layers": d.layers,
                "block": d.block,
                "draft_k": d.draft_k.load(Ordering::Relaxed),
            });
        }
        out
    }

    fn recipe(&self) -> Value {
        let reload = lock(&self.reload);
        let mut out = json!({
            "recipe": lock(&self.recipe).clone(),
            "applying": reload.applying(),
            "loads": reload.loads,
            "load_id": reload.loads,
            "closed": reload.closed,
            "recovered": !reload.closed && !reload.unrecovered,
            "seconds": reload.seconds,
            "error": reload.error,
        });
        if let Some(d) = &self.draft {
            out["draft"] = json!(lock(&d.recipe).clone());
            out["draft_custom"] = json!(d.custom.load(Ordering::Relaxed));
        }
        out
    }

    fn explain(&self, ask: &[u8]) -> Result<Value, String> {
        let mut parsed: Ask = serde_json::from_slice(ask).map_err(|e| e.to_string())?;
        let (current, draft_cur, _) = self.snapshot();
        let draft = Self::merge_draft(parsed.draft.take(), draft_cur)?;
        let recipe = merge_recipe(&current, std::mem::take(&mut parsed.recipe))?;
        let lowers = ask_lowers(&parsed, 1, self.chunk)?;
        let mut out = self.explain_target(recipe, lowers)?;
        if let Some((draft_recipe, _)) = draft {
            out["draft"] = self.lowered_draft(&draft_recipe, &parsed)?;
        }
        Ok(out)
    }

    fn measure(
        &self,
        ask: &[u8],
        tokens: &dyn Tokens,
        generator: &dyn Generator,
    ) -> Result<Value, String> {
        let ask: Measure = serde_json::from_slice(ask).map_err(|e| e.to_string())?;
        if ask.tokens == 0 {
            return Err("`tokens` must be at least 1".into());
        }
        let ctx = self.context;
        if ask.tokens > ctx {
            return Err(format!("`tokens` exceeds context ({ctx})"));
        }
        if ask.prompts.is_none() {
            if !(1..=self.slots).contains(&ask.streams.unwrap_or(1)) {
                return Err(format!("`streams` takes 1 to {}", self.slots));
            }
            if ask.prompt_tokens.is_some_and(|n| n > ctx) {
                return Err(format!("`prompt_tokens` exceeds context ({ctx})"));
            }
        }
        let prompts = prompts(tokens, &ask)?;
        if !(1..=self.slots).contains(&prompts.len()) {
            return Err(format!("`prompts` takes 1 to {}", self.slots));
        }
        if prompts.iter().any(|p| p.len() > ctx) {
            return Err(format!("`prompts` entry exceeds context ({ctx})"));
        }
        let _measuring = lock(&self.measuring);
        self.profiles.check()?;
        let ticket = self.asks.hold();
        // Process-global counter delta. `/tune/measure` assumes exclusive traffic.
        let spec_win = tessera_engine::SpecStats::metrics_window();
        let start = Instant::now();
        let streams = run(prompts, ask.tokens, generator);
        let seconds = start.elapsed().as_secs_f64();
        let spec_metrics = spec_win.finish();
        // Arm before releasing `ticket` so prior flushes are ignored.
        let wait = streams.is_ok().then(|| self.profiles.arm());
        drop(ticket);
        self.asker.asked();
        let streams = streams?;
        let ranks = wait.expect("ok")?.recv()?;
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
        let mut parsed: Ask = serde_json::from_slice(ask).map_err(|e| e.to_string())?;
        if parsed.phase != Phase::Both {
            return Err("`phase` is explain-only: apply lowers both phases".into());
        }
        let (current, draft_cur, generation) = self.snapshot();
        let reset = parsed.draft_reset;
        if reset && parsed.draft.is_some() {
            return Err("`draft_reset` conflicts with `draft`".into());
        }
        let inherits = self
            .draft
            .as_ref()
            .is_some_and(|d| d.inherits.load(Ordering::Relaxed));
        if reset && !inherits {
            return Err("draft_reset is only supported for inherited MTP drafters".into());
        }
        let draft_custom = self
            .draft
            .as_ref()
            .is_some_and(|d| d.custom.load(Ordering::Relaxed));
        let recipe = merge_recipe(&current, std::mem::take(&mut parsed.recipe))?;
        let draft = match reset {
            true => draft_cur.map(|mut d| {
                d.shape = without_spec(&recipe.shape);
                (d, true)
            }),
            false => {
                // Pinning an inherited drafter is a mode transition.
                let pin = parsed.draft.is_some() && !draft_custom;
                Self::merge_draft(parsed.draft.take(), draft_cur)?.map(|(d, c)| (d, c || pin))
            }
        };
        let target_changed = recipe != current;
        let target_live = only_live_spec(&current, &recipe);
        let draft_changed = draft.as_ref().is_some_and(|(_, c)| *c);
        if draft_changed && self.ranked {
            return Err("drafter reload requires a single rank: restart with the recipe".into());
        }
        if draft_changed && target_changed && !target_live && self.mode == ReloadMode::Retune {
            return Err(
                "cannot combine target retune and drafter reload: apply target and draft separately"
                    .into(),
            );
        }
        if !target_changed && !draft_changed && !parsed.force {
            lock(&self.reload).fenced(generation, None)?;
            return Ok(json!({"applying": false, "live": false, "unchanged": true}));
        }
        let live_ok = !parsed.force && self.mode != ReloadMode::Full;
        if !draft_changed && live_ok && target_live {
            let asked = Asked {
                recipe,
                draft: None,
                ask: ask.to_vec(),
                live: true,
                draft_reset: false,
                force: false,
            };
            let load_id = lock(&self.reload).fenced(generation, Some(asked))?;
            self.asker.asked();
            return Ok(json!({"applying": true, "live": true, "load_id": load_id}));
        }
        if self.mode == ReloadMode::LiveOnly {
            return Err(crate::task::tune::FIXED_REFUSAL.into());
        }
        let target_slow = parsed.force || !draft_changed || (target_changed && !target_live);
        if target_slow && self.mode == ReloadMode::Retune && boot_spec_changed(&current, &recipe) {
            return Err("boot-only spec knobs cannot reload: restart with the recipe".into());
        }
        // Any recipe that does not lower never reaches the engine.
        let lowered = target_slow
            .then(|| self.lowered_once(&recipe, &ask_lowers(&parsed, 1, self.chunk)?))
            .transpose()?;
        let draft_lowered = if let Some((ref dr, true)) = draft {
            Some(self.lowered_draft(dr, &parsed)?)
        } else {
            None
        };
        let asked = Asked {
            recipe,
            draft: draft.and_then(|(dr, c)| c.then_some(dr)),
            ask: ask.to_vec(),
            live: false,
            draft_reset: reset,
            force: parsed.force,
        };
        let load_id = lock(&self.reload).fenced(generation, Some(asked))?;
        self.asker.asked();
        let mut res = json!({"applying": true, "live": false, "load_id": load_id});
        if let Some(l) = lowered {
            res["lowered"] = l;
        }
        if let Some(dl) = draft_lowered {
            res["draft_lowered"] = dl;
        }
        Ok(res)
    }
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
