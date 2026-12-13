//! Explains, applies and measures recipes on a running generator.

use crate::task::intake::Waker;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::mpsc::channel;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Instant;
use tessera_engine::{Asks, Engine, Graph, Probe, Recipe};
use tessera_tasks::api::{Generator, Params, Step, Tokens, Tune};
use tessera_tasks::tune::{
    Lowers, ProfileBus, Rows, boot_spec_changed, check_draft_spec, layer_shapes, lower,
    merge_recipe, only_live_spec, panicked, schema_body, schema_weights, slowest,
};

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
    /// Updated drafter recipe when `/tune/apply` changed `draft`.
    pub(crate) draft: Option<Recipe>,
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

/// Attached drafter probe and recipe state.
struct DraftTune {
    probe: Mutex<Probe>,
    layers: Value,
    recipe: Mutex<Recipe>,
    block: usize,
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
    /// Answers the engine runs at once.
    slots: usize,
    /// Reload mode for `/tune/apply`.
    mode: ReloadMode,
    /// Last explained recipe. A matching apply skips lowering.
    explained: Mutex<Option<Explained>>,
}

/// A lowered recipe, its row counts and its reports.
type Explained = (Recipe, Vec<usize>, usize, Value);

/// The row counts in `lowers`, as plain numbers.
fn rows_key(lowers: &Lowers) -> (Vec<usize>, usize) {
    let rows = match &lowers.rows {
        Rows::One(n) => vec![*n],
        Rows::Each(each) => each.clone(),
    };
    (rows, lowers.prefill)
}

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
            slots: 1,
            mode: ReloadMode::Full,
            explained: Mutex::new(None),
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
        });
        self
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
        if let Some((engine, recipe)) = target {
            *lock(&self.probe) = engine.probe();
            *lock(&self.recipe) = recipe.clone();
        }
        if let (Some((probe, recipe)), Some(d)) = (draft, &self.draft) {
            *lock(&d.probe) = probe;
            *lock(&d.recipe) = recipe.clone();
        }
        lock(&self.reload).done(seconds, error);
        self.asker.asked();
    }

    /// Records a fast-path live knob swap.
    pub(crate) fn loaded_live(&self, recipe: &Recipe, seconds: f64) {
        *lock(&self.recipe) = recipe.clone();
        lock(&self.reload).done(seconds, None);
        self.asker.asked();
    }

    /// Decode and prefill reports for `recipe`.
    fn lowered(&self, recipe: &Recipe, lowers: &Lowers) -> Result<Value, String> {
        lower(&lock(&self.probe), recipe, lowers)
    }

    /// Reports for `recipe`, reusing the last explain if it matches.
    fn lowered_once(&self, recipe: &Recipe, lowers: &Lowers) -> Result<Value, String> {
        let (rows, prefill) = rows_key(lowers);
        if let Some((r, rs, p, out)) = lock(&self.explained).take()
            && &r == recipe
            && rs == rows
            && p == prefill
        {
            return Ok(out);
        }
        self.lowered(recipe, lowers)
    }

    /// Merges an optional `draft` patch onto the active drafter recipe.
    fn merge_draft(
        &self,
        patch: Option<serde_json::Map<String, Value>>,
    ) -> Result<Option<(Recipe, bool)>, String> {
        let Some(patch) = patch else {
            return Ok(None);
        };
        let Some(d) = &self.draft else {
            return Err("no drafter is attached".into());
        };
        let cur = lock(&d.recipe).clone();
        let next = merge_recipe(&cur, patch)?;
        check_draft_spec(&next.shape)?;
        let changed = next != cur;
        Ok(Some((next, changed)))
    }

    /// Lowers a drafter recipe on the attached drafter probe.
    fn lowered_draft(&self, recipe: &Recipe, ask: &Ask) -> Result<Value, String> {
        let d = self.draft.as_ref().ok_or("no drafter is attached")?;
        lower(&lock(&d.probe), recipe, &ask_lowers(ask, d.block, d.block))
    }
}

/// Lowers settings for `ask`, defaulting decode and prefill rows.
fn ask_lowers(ask: &Ask, rows: usize, prefill: usize) -> Lowers {
    Lowers {
        rows: ask.rows.clone().unwrap_or(Rows::One(rows)),
        prefill: ask.prefill_rows.unwrap_or(prefill),
    }
}

/// `now` with the asked fields replaced, and rows to lower.
fn merged(now: &Recipe, ask: &[u8], chunk: usize) -> Result<(Recipe, Lowers), String> {
    let ask: Ask = serde_json::from_slice(ask).map_err(|e| e.to_string())?;
    let lowers = ask_lowers(&ask, 1, chunk);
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
    let (recipe, lowers) = merged(now, ask, chunk)?;
    lower(&engine.probe(), &recipe, &lowers)?;
    Ok(recipe)
}

impl Tune for Tuner {
    fn schema(&self) -> Value {
        let probe = lock(&self.probe);
        let pins = lock(&self.recipe).pins.clone();
        let mut out = schema_body(
            &self.model,
            &probe,
            &pins,
            &self.layers,
            (self.chunk, self.slots, self.ranked),
        );
        if let Some(d) = &self.draft {
            let dp = lock(&d.probe);
            let dpins = lock(&d.recipe).pins.clone();
            out["draft"] = json!({
                "device": dp.device(),
                "weights": schema_weights(dp.graph(), &dpins),
                "layers": d.layers,
                "block": d.block,
            });
        }
        out
    }

    fn recipe(&self) -> Value {
        let recipe = lock(&self.recipe).clone();
        let reload = lock(&self.reload);
        let mut out = json!({
            "recipe": recipe,
            "applying": reload.applying(),
            "loads": reload.loads,
            "seconds": reload.seconds,
            "error": reload.error,
        });
        if let Some(d) = &self.draft {
            out["draft"] = json!(lock(&d.recipe).clone());
        }
        out
    }

    fn explain(&self, ask: &[u8]) -> Result<Value, String> {
        let mut parsed: Ask = serde_json::from_slice(ask).map_err(|e| e.to_string())?;
        let draft = self.merge_draft(parsed.draft.take())?;
        let current = lock(&self.recipe).clone();
        let recipe = merge_recipe(&current, std::mem::take(&mut parsed.recipe))?;
        let lowers = ask_lowers(&parsed, 1, self.chunk);
        let mut out = self.lowered(&recipe, &lowers)?;
        let (rows, prefill) = rows_key(&lowers);
        *lock(&self.explained) = Some((recipe, rows, prefill, out.clone()));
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
        let draft = self.merge_draft(parsed.draft.take())?;
        let current = lock(&self.recipe).clone();
        let recipe = merge_recipe(&current, std::mem::take(&mut parsed.recipe))?;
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
        if !draft_changed && self.mode != ReloadMode::Full && target_live {
            let asked = Asked {
                recipe,
                draft: None,
                ask: ask.to_vec(),
                live: true,
            };
            lock(&self.reload).ask(asked)?;
            self.asker.asked();
            return Ok(json!({"applying": true, "live": true}));
        }
        let target_slow = !draft_changed || (target_changed && !target_live);
        if target_slow && self.mode == ReloadMode::Retune && boot_spec_changed(&current, &recipe) {
            return Err("boot-only spec knobs cannot reload: restart with the recipe".into());
        }
        // Any recipe that does not lower never reaches the engine.
        let lowered = target_slow
            .then(|| self.lowered_once(&recipe, &ask_lowers(&parsed, 1, self.chunk)))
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
        };
        lock(&self.reload).ask(asked)?;
        self.asker.asked();
        let mut res = json!({"applying": true, "live": false});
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
