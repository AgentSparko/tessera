//! The `--tune` routes: explain, apply and measure recipes.

mod tuner;
#[cfg(test)]
mod tuner_test;

use crate::task::Load;
use crate::task::generate::seated;
use crate::task::intake::{Feed, Wake, Waker};
use serde_json::Value;
use std::sync::Arc;
use tessera_engine::settings::FAST_MAX_ROWS;
use tessera_engine::{Engine, Graph, Probe, Recipe};
use tessera_routes::{Slot, bad, endpoint, refuse, reply};
use tessera_tasks::api::{Generator, Model, Recall, Tokens, Tune};
use tessera_tasks::{Generate, Job};
pub(in crate::task) use tuner::{Asked, prepare, reopen};
pub(crate) use tuner::{ReloadMode, Tuner};

/// Profiles answers on the model, as `body` asks.
fn measure(m: &Model, tune: &dyn Tune, body: &[u8]) -> Result<Value, String> {
    let generator = m
        .generator
        .as_deref()
        .ok_or("the model does not generate")?;
    tune.measure(body, m.tokens.as_ref(), generator)
}

endpoint!(prefix "/tune/", system => |ctx| Some(route(ctx.slot, &ctx.request.method, &ctx.request.path, &ctx.request.body)));

/// Answers `path` with the model's tuner, or 404 without `--tune`.
pub(crate) fn route(slot: &Slot, method: &str, path: &str, body: &[u8]) -> tessera_http::Response {
    reply(slot, |m| {
        let tune: &dyn Tune = m
            .tune
            .as_deref()
            .ok_or_else(|| refuse(404, "start the server with --tune", None))?;
        let failed = |e: String| bad(e, "recipe");
        match (method, path) {
            ("GET", "/tune/schema") => Ok(tune.schema()),
            ("GET", "/tune/recipe") => Ok(tune.recipe()),
            ("POST", "/tune/explain") => tune.explain(body).map_err(failed),
            ("POST", "/tune/apply") => tune.apply(body).map_err(failed),
            ("POST", "/tune/measure") => measure(m, tune, body).map_err(failed),
            _ => Err(refuse(404, "no such route", None)),
        }
    })
}

/// Refusal returned when reload is disabled.
pub(super) const FIXED_REFUSAL: &str =
    "a speculative server cannot reload: restart it with the recipe";

/// A tuner on a model that cannot reload. Applies fail.
pub(super) struct Fixed(pub(super) Arc<Tuner>);

impl Tune for Fixed {
    fn schema(&self) -> Value {
        let mut out = self.0.schema();
        out["can_reload"] = serde_json::json!(false);
        out["draft_reload"] = serde_json::json!(false);
        out["reload_refusal"] = serde_json::json!(FIXED_REFUSAL);
        out["apply_force"] = serde_json::json!(false);
        out["reload_mode"] = serde_json::json!("fixed");
        out
    }

    fn recipe(&self) -> Value {
        self.0.recipe()
    }

    fn explain(&self, ask: &[u8]) -> Result<Value, String> {
        self.0.explain(ask)
    }

    fn apply(&self, _ask: &[u8]) -> Result<Value, String> {
        Err(FIXED_REFUSAL.into())
    }

    fn measure(
        &self,
        ask: &[u8],
        tokens: &dyn Tokens,
        generator: &dyn Generator,
    ) -> Result<Value, String> {
        self.0.measure(ask, tokens, generator)
    }
}

/// A speculative loop's generator, and its `--tune` tuner.
pub(crate) struct Served {
    pub generate: Generate,
    wake: Wake,
    pub tune: Option<Arc<dyn Tune>>,
    tuner: Option<Arc<Tuner>>,
    recall: Option<Arc<dyn Recall>>,
}

/// Drafter probe and initial recipe for `--tune`.
pub(crate) type DraftInit<'a> = (Probe, &'a Recipe);

/// Builds a speculative loop's tuner on `wake`.
fn build_tuner(
    load: &Load,
    engine: &mut Engine,
    (graph, recipe): (&Graph, &Recipe),
    draft: Option<DraftInit<'_>>,
    wake: &Wake,
    batched: bool,
) -> Tuner {
    let o = load.options;
    // Single-slot loops skip `batch:rows` and serve one slot.
    let (chunk, slots) = match batched {
        true => (engine.chunk(o.max_batch_rows), o.slots),
        false => (o.max_batch_rows.unwrap_or(FAST_MAX_ROWS), 1),
    };
    let waker = (Waker::Feed(wake.clone()), load.asks.clone());
    let mut tuner = Tuner::new(&load.info.name, engine, graph, chunk, recipe, waker)
        .ranked(!o.ranks.alone())
        .world_size(o.ranks.count())
        .slots(slots)
        .build(&o.build)
        .sums(load.given("--sums"));
    if let Some((probe, dr)) = draft {
        tuner = tuner.with_draft(probe, dr);
    }
    tuner.attach(engine);
    tuner
}

impl Served {
    /// Tunes `engine` at `at`, with optional drafter probe.
    pub(crate) fn new(
        load: &Load,
        generate: Generate,
        engine: &mut Engine,
        at: Option<(&Graph, &Recipe)>,
        draft: Option<DraftInit<'_>>,
        batched: bool,
        mode: Option<ReloadMode>,
    ) -> (Self, Option<Arc<Tuner>>) {
        let wake = Wake::default();
        let (tune, live, tuner) = match at {
            Some(at) => {
                let tuner = build_tuner(load, engine, at, draft, &wake, batched);
                let active = match (mode, load.options.ranks.alone()) {
                    (Some(mode), true) => Some(mode),
                    (Some(ReloadMode::Retune), false) => Some(ReloadMode::Retune),
                    (Some(ReloadMode::SpecFull), false) if batched => Some(ReloadMode::LiveOnly),
                    _ => None,
                };
                match active {
                    Some(mode) => {
                        let tuner = Arc::new(tuner.reload_mode(mode));
                        (
                            Some(tuner.clone() as Arc<dyn Tune>),
                            Some(tuner.clone()),
                            Some(tuner),
                        )
                    }
                    None => {
                        let tuner = Arc::new(tuner);
                        (
                            Some(Arc::new(Fixed(tuner.clone())) as Arc<dyn Tune>),
                            None,
                            Some(tuner),
                        )
                    }
                }
            }
            None => (None, None, None),
        };
        let served = Self {
            generate,
            wake,
            tune,
            tuner,
            recall: None,
        };
        (served, live)
    }

    /// Attaches disk-backed recall to this speculative loop.
    pub(in crate::task) fn with_recall(mut self, recall: Option<Arc<dyn Recall>>) -> Self {
        self.recall = recall;
        self
    }

    /// Underlying tuner handle, even when reload is disabled.
    pub(in crate::task) fn tuner(&self) -> Option<Arc<Tuner>> {
        self.tuner.clone()
    }

    /// The job queue. A measure wakes the loop through it.
    pub(in crate::task) fn queue(self, load: &Load) -> Feed<Job> {
        seated(
            load,
            self.generate,
            false,
            Waker::Feed(self.wake),
            self.tune,
            self.recall,
        )
    }
}

/// Runs rank-coordinated `retune`, check, and shared rollback.
pub(crate) fn sync_retune(
    engine: &mut Engine,
    current: &mut Recipe,
    recipe: Recipe,
    check: impl FnOnce(&mut Engine, &Recipe) -> Result<(), String>,
) -> Result<(Option<String>, Option<String>), String> {
    match engine.retune(&recipe) {
        Ok(true) => {}
        Ok(false) => {
            let msg = "recipe requires a full reload: restart with the recipe".into();
            return Ok((Some(msg), None));
        }
        Err(e) => return Ok((Some(e.to_string()), Some(e.to_string()))),
    }
    let mine = check(engine, &recipe);
    let agreed = engine.agree(mine).map_err(|e| e.to_string())?;
    if agreed.is_ok() {
        *current = recipe;
        return Ok((None, None));
    }
    let err = agreed.unwrap_err();
    // Roll back together so collectives stay synced.
    let fatal = match engine.retune(current) {
        Ok(true) => None,
        Ok(false) => Some(format!("{err}: rollback needs a full reload")),
        Err(r) => Some(format!("{err}: rollback failed: {r}")),
    };
    let my_fatal = fatal.as_ref().map_or(Ok(()), |e| Err(e.clone()));
    let fatal = match engine.agree(my_fatal).map_err(|e| e.to_string())? {
        Ok(()) => fatal,
        Err(e) => fatal.or(Some(e)),
    };
    Ok((Some(err), fatal))
}

/// Follows a ranked retune loop until `heed()` ends.
pub(crate) fn follow_retune(
    engine: &mut Engine,
    current: &mut Recipe,
    max_rows: Option<usize>,
    mut follow_once: impl FnMut(&mut Engine) -> Result<(), String>,
    mut check: impl FnMut(&mut Engine, &Recipe) -> Result<(), String>,
) -> Result<(), String> {
    loop {
        follow_once(engine)?;
        let Some(ask) = engine.heed().map_err(|e| e.to_string())? else {
            return Ok(());
        };
        let chunk = engine.chunk(max_rows);
        let tried = prepare(engine, current, &ask, chunk);
        let mine = tried.as_ref().map(drop).map_err(String::clone);
        let agreed = engine.agree(mine).map_err(|e| e.to_string())?;
        let (Ok(recipe), Ok(())) = (tried, agreed) else {
            continue;
        };
        let (_, fatal) = sync_retune(engine, current, recipe, &mut check)?;
        if let Some(f) = fatal {
            return Err(f);
        }
    }
}

use super::generate::{check_lowering, warm_spec_cap};
use crate::start::Options;
use tessera_engine::Settings;

pub(in crate::task) fn check_retune(
    (o, settings): (&Options, &Settings),
    engine: &mut Engine,
    recipe: &Recipe,
    (draft_k, tree_budget): (usize, usize),
) -> Result<(), String> {
    let own = super::draft::own_rows(recipe, settings);
    let max_rows = warm_spec_cap(o, engine, draft_k, own).max(tree_budget.min(own));
    check_lowering(o, engine, Some(max_rows))
}

pub(in crate::task) fn retune_step(
    (o, settings): (&Options, &Settings),
    (engine, current): (&mut Engine, &mut Recipe),
    recipe: Recipe,
    caps: (usize, usize),
) -> (Option<String>, Option<String>) {
    match engine.retune(&recipe) {
        Ok(true) => {
            let Err(e) = check_retune((o, settings), engine, &recipe, caps) else {
                *current = recipe;
                return (None, None);
            };
            // Roll back, so the engine never serves the failed recipe.
            let fatal = match engine.retune(current) {
                Ok(true) => None,
                Ok(false) => Some(format!("{e}: rollback needs a full reload")),
                Err(r) => Some(format!("{e}: rollback failed: {r}")),
            };
            (Some(e), fatal)
        }
        Ok(false) => (
            Some("recipe requires a full reload: restart with the recipe".into()),
            None,
        ),
        Err(e) => (Some(e.to_string()), Some(e.to_string())),
    }
}

