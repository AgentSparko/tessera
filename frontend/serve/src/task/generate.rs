//! Text generation, batched over slots and ranks.

use super::intake::{Arrival, Feed, Wake, Waker};
use super::priority::Gates;
pub(super) use super::repack_target;
use super::tune::{Asked, Tuner, prepare, reopen};
use super::{Flag, Load, phase, warm_rows_with};
use crate::ranks::Links;
use crate::start::Options;
use std::sync::{Arc, Mutex, mpsc};
use std::time::Instant;
use tessera_bundle::{Pager, Weights};
use tessera_engine::kv::KvConfig;
use tessera_engine::note;
use tessera_engine::progress::{Progress, Unit};
use tessera_engine::turns::{Seated, Turn};
use tessera_engine::{
    Batch, BoundedKvConfig, DEFAULT_RAM_CAP, Engine, Error, Fair, Graph, Parked, Pins, PleConfig,
    PleStore, Recipe, SavedKv, Settings, Steps,
};
use tessera_tasks::api::{Diarize, Recall, Score, Tune};
use tessera_tasks::{AudioTower, Generate, Guides, Job, Queued, Steer, VisionTower};
use tessera_tokenize::hf::Hf;

/// Explicit sidecar vision checkpoint path.
pub(super) const VISION_PATH: Flag = Flag::text("--vision-path", "<path>");

/// A recall limit flag, which must be above zero.
const fn recall_limit(name: &'static str, value: &'static str) -> Flag {
    let check = |v: &str| v.parse::<usize>().is_ok_and(|n| n > 0);
    Flag {
        check,
        ..Flag::text(name, value)
    }
}

super::serve_entry!("generate" {
    flags: &[
        Flag::switch("--guided"),
        super::bounded::MODE,
        Flag::count("--bounded-kv-prefix", "<tokens>"),
        Flag::text("--bounded-kv-bias-scale", "<scale>"),
        super::bounded::POOL,
        Flag::switch("--reuse-prefix"),
        Flag::count("--prefix-marks", "<MiB>"),
        Flag::switch("--tune"),
        Flag::text("--manifest", "<name>"),
        Flag::text("--weight-dtype", "<form>"),
        VISION_PATH,
        Flag::text("--recall-store", "<dir|memory>"),
        crate::recall::TIER,
        Flag::count("--recall-lru-mb", "<MiB>"),
        Flag::text("--recall-embed", "<dir>"),
        recall_limit("--recall-top-k", "<n>"),
        recall_limit("--recall-max-chars", "<n>"),
    ],
    open,
});

/// Whether KV store settings require the paged KV layout.
pub(super) fn wants_paged(o: &Options, settings: &Settings) -> bool {
    if !o.kv_stores.is_empty() {
        return KvConfig::parse_all(&o.kv_stores, o.kv_keep)
            .is_ok_and(|c| !c.disabled && !c.tiers.is_empty());
    }
    super::mtp::prefix_marks(o) == 0
        && settings.gpu().is_some()
        && !tessera_engine::sizer::platform(settings).integrated
}

/// Whether sparse MLA models should enable the host tier.
pub(super) fn wants_host_tier(o: &Options, settings: &Settings, multi_plain: bool) -> bool {
    if multi_plain || o.kv_cache_tokens.is_none() || settings.gpu().is_none() {
        return false;
    }
    if tessera_engine::sizer::platform(settings).integrated {
        return false;
    }
    o.kv_stores.is_empty() || explicit_ram_bytes(o).is_some()
}

/// Explicit single-tier RAM capacity from `--kv-store`, if given.
fn explicit_ram_bytes(o: &Options) -> Option<u64> {
    if o.kv_stores.is_empty() {
        return None;
    }
    let cfg = KvConfig::parse_all(&o.kv_stores, o.kv_keep).ok()?;
    if cfg.disabled || cfg.tiers.len() != 1 {
        return None;
    }
    match cfg.tiers[0].store {
        tessera_engine::kv::StoreKind::Ram { bytes } => Some(bytes),
        _ => None,
    }
}

/// Splits KV and index VRAM using graph row widths.
pub(super) fn apply_host_tier(
    o: &Options,
    settings: &Settings,
    graph: &Graph,
    recipe: &mut Recipe,
    multi_plain: bool,
) {
    if !wants_host_tier(o, settings, multi_plain) {
        return;
    }
    let Some(tokens) = o.kv_cache_tokens else {
        return;
    };
    let dims = (o.slots, o.max_model_len, tokens, o.max_batch_rows);
    tessera_engine::host_tier_split(settings, graph, recipe, dims, explicit_ram_bytes(o));
}

/// Resolves explicit `--kv-store` flags or default discrete-GPU RAM tier.
pub(super) fn resolve_kv(
    o: &Options,
    s: &Settings,
    e: &Engine,
) -> Result<Option<KvConfig>, String> {
    let mut cfg = if !o.kv_stores.is_empty() {
        let cfg = KvConfig::parse_all(&o.kv_stores, o.kv_keep)?;
        if cfg.disabled || cfg.tiers.is_empty() {
            return Ok(None);
        }
        cfg
    } else {
        if super::mtp::prefix_marks(o) > 0 || s.gpu().is_none() || e.integrated() {
            return Ok(None);
        }
        let [total, avail] = tessera_engine::sizer::host();
        let floor = (8u64 << 30).min(total / 4);
        let ranks = e.rank_count().max(1) as u64;
        let bytes = (avail.saturating_sub(floor) / (2 * ranks)).min(DEFAULT_RAM_CAP);
        if bytes < (256u64 << 20) {
            return Ok(None);
        }
        let mut cfg = KvConfig::default_ram(bytes);
        if let Some(keep) = o.kv_keep {
            (cfg.keep, cfg.tiers[0].keep) = (keep, Some(keep));
        }
        cfg
    };
    if let Some(n) = o.kv_system_after {
        cfg.system_after = n;
    }
    Ok(Some(cfg))
}

/// Attaches `cfg` to `eng`. Returns whether active.
fn attach(o: &Options, cfg: Option<&KvConfig>, eng: &mut Engine) -> Result<bool, String> {
    let explicit = !o.kv_stores.is_empty();
    let Some(cfg) = cfg else {
        return Ok(false);
    };
    match eng.set_kv_store(cfg) {
        Ok(()) => {
            if !o.ranks.follows() {
                if let Some((vram, host, cap)) = eng.host_tier_info() {
                    note!(
                        o.progress,
                        "kv host tier: {vram} vram + {host} pinned host ({cap} active tokens)"
                    );
                } else {
                    note!(o.progress, "kv store: {}", cfg.describe());
                }
            }
            Ok(true)
        }
        Err(Error::Stateful) if !explicit => Ok(false),
        Err(e) => Err(format!("kv store: {e}")),
    }
}

/// Builds a drafter recipe, keeping model-pinned BF16 KV.
pub(super) fn draft_recipe(o: &Options, pins: Pins, base: Recipe) -> Recipe {
    let dtypes = o.draft_dtypes();
    o.apply_act(tessera_engine::draft_recipe(
        base,
        pins,
        o.kv_dtype.as_deref(),
        &dtypes,
        o.draft_knobs(),
    ))
}

/// The lowering choices, with the model's pins by default.
pub(crate) fn lowering(o: &Options, pins: Option<Pins>) -> Recipe {
    o.apply_act(tessera_engine::lower_recipe(
        o.lower.as_ref(),
        pins,
        o.lower_kept,
        o.kv_dtype.as_deref(),
        o.kv_cache_tokens,
        o.require_favored,
        &o.dtypes,
        o.knobs(),
    ))
}

/// Loads optional user weight-name rules from `settings`.
pub(super) fn user_rules(settings: &Settings) -> Result<Vec<tessera_bundle::names::Rule>, String> {
    match &settings.names {
        Some(path) => std::fs::read_to_string(path)
            .map_err(|e| e.to_string())
            .and_then(|text| tessera_bundle::names::rules(&text).map_err(|e| e.to_string())),
        None => Ok(Vec::new()),
    }
}

/// Distinct prefill row buckets to warm at boot, largest first.
pub(crate) fn warm_prefill_rows(chunk: usize, fine: bool) -> Vec<usize> {
    if chunk <= 1 {
        return Vec::new();
    }
    let mut rows = vec![chunk];
    for r in [
        12288usize, 8192, 6144, 4096, 3072, 2048, 1920, 1792, 1664, 1536, 1408, 1280, 1152, 1024,
        896, 768, 640, 512, 384, 256, 224, 192, 160, 128, 96, 64, 56, 48, 40, 32, 24, 16,
    ] {
        let fine_only = (384..=1920).contains(&r) && !r.is_multiple_of(256);
        if r < chunk && (fine || !fine_only) && !rows.contains(&r) {
            rows.push(r);
        }
    }
    rows
}

/// Fails offline checks and mandatory OOM buckets, else warns.
pub(super) fn warm_bucket(
    (checking, show, mandatory): (bool, bool, bool),
    (phase, rows, context): (&str, usize, usize),
    res: Result<(), tessera_engine::Error>,
) -> Result<(), String> {
    let (tag, e) = match res {
        Ok(()) => return Ok(()),
        Err(e) if checking => ("offline", e),
        Err(e) if mandatory && e.is_oom() => ("startup", e),
        Err(e) => {
            if show {
                eprintln!("warning: {phase} warm ({rows}) failed: {e}");
            }
            return Ok(());
        }
    };
    Err(format!(
        "{tag} warm failed (phase={phase}, rows={rows}, context={context}): {e}"
    ))
}

/// Waits for every rank to finish loading, if ranked.
pub(super) fn ready_ranks(o: &Options, engine: &mut Engine, p: &Progress) -> Result<(), String> {
    if o.ranks.alone() {
        return engine.ready().map_err(|e| e.to_string());
    }
    phase(p, "sync ranks", |_| {
        engine.ready().map_err(|e| e.to_string())
    })
}

/// An engine, and whether its KV store attached.
pub(super) type Opened = (Engine, bool);

/// Exchanges each rank's verdict, returning the first error.
pub(super) fn agree_verdict<T>(e: &mut Engine, r: &Result<T, String>) -> Result<(), String> {
    let mine = r.as_ref().map(drop).map_err(String::clone);
    e.agree(mine).map_err(|err| err.to_string())?
}

/// Attaches any KV store, then syncs ranks. Gives whether attached.
pub(super) fn kv_ready(
    o: &Options,
    s: &Settings,
    e: &mut Engine,
    p: &Progress,
) -> Result<bool, String> {
    kv_ready_with((o, p), resolve_kv(o, s, e), e).map(|cfg| cfg.is_some())
}

/// Agrees on `resolved`, attaches any KV store, and syncs ranks.
pub(super) fn kv_ready_with(
    (o, p): (&Options, &Progress),
    resolved: Result<Option<KvConfig>, String>,
    e: &mut Engine,
) -> Result<Option<KvConfig>, String> {
    agree_verdict(e, &resolved)?;
    let cfg = kv_agreed(o, resolved?, e)?;
    let attached = attach(o, cfg.as_ref(), e);
    // Each rank hears every verdict before the sync.
    agree_verdict(e, &attached)?;
    ready_ranks(o, e, p)?;
    Ok(attached?.then_some(cfg).flatten())
}

/// `c` if ranks attach alike. Else none, or an error.
fn kv_agreed(o: &Options, c: Option<KvConfig>, e: &mut Engine) -> Result<Option<KvConfig>, String> {
    // Kinds: 0 none, 1 store, 2 host pool.
    let kind = c
        .as_ref()
        .map_or(0, |c| 1 + u8::from(e.pool_pages(c).is_some()));
    let said = e.exchange(&[kind, u8::from(!o.kv_stores.is_empty())]);
    let said = said.map_err(|err| err.to_string())?;
    let kinds: Vec<u8> = said
        .iter()
        .map(|m| m.first().copied().unwrap_or(0))
        .collect();
    if kinds.iter().all(|&k| k == kind) {
        return Ok(c);
    }
    if said.iter().any(|m| m.get(1) == Some(&1)) {
        return Err(format!("kv store: ranks differ, kinds {kinds:?}"));
    }
    if !o.ranks.follows() {
        note!(
            o.progress,
            "kv store: ranks differ, kinds {kinds:?}: attaching none"
        );
    }
    Ok(None)
}

/// Upper decode row count warmed for speculative and suffix verify.
pub(crate) fn spec_warm_rows(
    slots: usize,
    draft_k: usize,
    own: usize,
    suffix_max: usize,
    suffix_cap: usize,
) -> usize {
    let k1 = draft_k.saturating_add(1);
    let base = slots.saturating_mul(k1).min(own.max(suffix_cap));
    let high = usize::from(suffix_max > 0) * suffix_max.saturating_add(1).min(suffix_cap);
    base.max(high)
}

/// Speculative decode warm cap accounting for `spec.suffix_max`.
pub(super) fn warm_spec_cap(o: &Options, engine: &Engine, draft_k: usize, own: usize) -> usize {
    let knob = engine.knob_reader();
    let suf = usize::from(knob("spec", "suffix_min").unwrap_or(4) > 0)
        * knob("spec", "suffix_max").unwrap_or(15);
    let cap = engine
        .chunk(o.max_batch_rows)
        .min(engine.context().min(256));
    spec_warm_rows(o.slots, draft_k, own, suf, cap)
}

/// Reports lowering on rank 0 and warms plans.
pub(super) fn check_lowering(
    o: &Options,
    engine: &mut Engine,
    extra_rows: Option<usize>,
) -> Result<(), String> {
    let show = !o.ranks.follows();
    let checking = tessera_engine::check::active();
    if !(o.warm || checking || o.explain_lowering || o.require_fast_path) {
        return Ok(());
    }
    let chunk = engine.chunk(o.max_batch_rows);
    engine.set_prefill_chunk(o.max_batch_rows);
    let lowered = if show {
        let res = phase(&o.progress, "check lowering", |_| {
            let mut fell = false;
            let mut check = |name, rows, res: Result<tessera_engine::Report, Error>| match res {
                Ok(report) => {
                    fell |= report.has_fallbacks();
                    if let Some(text) = report.notice(o.explain_lowering, "--explain-lowering") {
                        o.progress.note(&text);
                    }
                    Ok(())
                }
                Err(e) if checking => Err(format!(
                    "offline lowering failed (phase={name}, rows={rows}, context={rows}): {e}"
                )),
                Err(e) => {
                    note!(o.progress, "warning: {name} lowering report failed: {e}");
                    Ok(())
                }
            };
            check("decode", 1, engine.lowering_report(1))?;
            if o.explain_lowering
                && let Some(rows) = extra_rows
                && rows > 1
                && let Ok(report) = engine.lowering_report(rows)
            {
                o.progress.note(&report.format(12));
            }
            // A prefill step off the fast path runs far slower.
            match engine.prefill_report(chunk) {
                Ok(_) if chunk == 1 => {}
                res => check("prefill", chunk, res)?,
            }
            Ok(fell)
        });
        match res {
            Ok(true) if o.require_fast_path => {
                Err("lowering fell off fast path and --require-fast-path is set".into())
            }
            Ok(_) => Ok(()),
            Err(e) => Err(e),
        }
    } else {
        Ok(())
    };
    agree_verdict(engine, &lowered)?;
    if !checking {
        let mut minimal = vec![("decode", 1, false, 1)];
        if chunk >= 2 {
            minimal.push(("prefill", 2, true, 2));
        }
        for (kind, rows, prefill, context) in minimal {
            let w = engine.warm_minimal(rows, prefill);
            let r = warm_bucket((false, show, true), (kind, rows, context), w);
            agree_verdict(engine, &r)?;
        }
    }
    let decode = warm_rows_with(o.slots, extra_rows, |r| engine.launch_bucket(r));
    let mut buckets: Vec<_> = warm_prefill_rows(chunk, engine.fine_prompt_rows())
        .into_iter()
        .map(|r| ("prefill", r, true, r))
        .chain(decode.iter().map(|&r| ("decode", r, false, 1)))
        .collect();
    if checking {
        let deep = engine.context().min(chunk.saturating_mul(2).max(4096));
        if deep > chunk {
            buckets.push(("prefill", chunk, true, deep));
            buckets.extend(decode.iter().map(|&r| ("decode", r, false, deep)));
        }
    }
    let warming = (o.progress).step("warm plans", Unit::Items, Some(buckets.len() as u64));
    let inner = warming.progress();
    engine.building(inner.clone());
    let built = match engine.prebuild(buckets.iter().map(|&(_, r, p, c)| (r, p, c))) {
        Err(e) if checking => Err(format!("offline kernel build failed: {e}")),
        Err(e) => {
            if show {
                note!(o.progress, "warning: kernel build failed: {e}");
            }
            Ok(())
        }
        Ok(()) => Ok(()),
    };
    if checking && let Err(e) = agree_verdict(engine, &built) {
        engine.building(o.progress.root());
        return Err(e);
    }
    for (kind, rows, prefill, context) in buckets {
        let r = phase(&inner, format!("warm {kind} {rows}"), |at| {
            engine.building(at.clone());
            let w = engine.warm_at(rows, prefill, context);
            warm_bucket((checking, show, false), (kind, rows, context), w)
        });
        if checking && let Err(e) = agree_verdict(engine, &r) {
            engine.building(o.progress.root());
            return Err(e);
        }
        warming.advance(1);
    }
    warming.finish();
    engine.building(o.progress.root());
    Ok(())
}

/// Guides under `--guided`, sized by the engine's mask port.
pub(super) fn guides(
    load: &Load,
    engine: &Engine,
    tokenizer: &Hf,
    stop: &[u32],
) -> Result<Option<Arc<dyn Guides>>, String> {
    match (load.on("--guided"), engine.words()) {
        (false, _) => Ok(None),
        (true, None) => Err("the model has no mask port".into()),
        (true, Some(words)) => phase(&load.options.progress, "guides", |_| {
            tessera_tasks::guides(tokenizer, stop, words)
                .map(Some)
                .map_err(|e| e.to_string())
        }),
    }
}

/// Notifies `Wake` when dropped so closing the queue wakes `pull`.
struct WakeGuard(Wake);

impl Drop for WakeGuard {
    fn drop(&mut self) {
        self.0.notify();
    }
}

/// Whether this worker keeps live sequences.
fn serves_live(o: &Options) -> bool {
    o.task == "live" && o.ranks.alone()
}

/// Fills the slot, giving the job queue. Jobs tell `waker`.
pub(super) fn seated(
    load: &Load,
    generate: Generate,
    score: bool,
    waker: Waker,
    tune: Option<Arc<dyn Tune>>,
    recall: Option<Arc<dyn Recall>>,
) -> Feed<Job> {
    let live = serves_live(load.options) && matches!(waker, Waker::Seat(_));
    let generate = Arc::new(generate);
    let (queue, jobs) = mpsc::channel::<Job>();
    let (sent, feed) = match waker {
        Waker::Seat(s) => {
            if let Some(asks) = &load.asks {
                let nudge = s.clone();
                asks.on_empty(move || nudge.nudge());
            }
            let sent = Some(Arc::new(move || s.asked()) as Arc<dyn Fn() + Send + Sync>);
            (sent, Feed::new(jobs, Box::new(Arrival::default())))
        }
        Waker::Feed(wake) => {
            if let Some(asks) = &load.asks {
                let flush = wake.clone();
                asks.on_empty(move || flush.notify());
            }
            let guard = WakeGuard(wake.clone());
            let sent = Some(Arc::new(move || guard.0.notify()) as Arc<dyn Fn() + Send + Sync>);
            (
                sent,
                Feed::with_wake(jobs, Box::new(Arrival::default()), wake),
            )
        }
    };
    let queued = Arc::new(Queued {
        generate: generate.clone(),
        jobs: Mutex::new(queue),
        sent,
        live: live.then(|| load.count("--live-tts-ahead-ms", 300) as u64),
        speech_start: if let Some(gates) = &load.priority {
            let gate = gates.output.clone();
            Some(Box::new(move || Box::new(gate.hold())))
        } else {
            None
        },
    });
    load.fill(generate.clone(), |m| {
        m.chat = Some(generate);
        m.generator = Some(queued.clone());
        m.diarize = queued
            .diarizer_model()
            .map(|_| queued.clone() as Arc<dyn Diarize>);
        m.score = score.then_some(queued as Arc<dyn Score>);
        m.tune = tune;
        m.recall = recall;
    });
    feed
}

/// A model's graph and weights, kept for each reload.
struct Source<'a> {
    o: &'a Options,
    graph: Graph,
    weights: &'a Weights,
    recipe: Recipe,
    settings: Settings,
    ple: Option<PleConfig>,
    bounded: Option<BoundedKvConfig>,
}

impl Source<'_> {
    /// Opens under `recipe`. Checks `--prefix-marks`, so retunes roll back.
    fn engine_as(
        &self,
        recipe: &Recipe,
        links: Option<Links>,
        progress: &Progress,
        lazy: bool,
        saved: &mut Option<SavedKv>,
    ) -> Result<Opened, String> {
        let o = self.o;
        let at = (recipe, &self.settings);
        let count = self.graph.weights.len() as u32;
        let mut engine = phase(progress, "compile", |_| {
            o.ranks
                .open_bounded(links, self.graph.clone(), o.max_model_len, at, self.bounded)
        })?;
        engine.building(progress.root());
        let sizing = engine.device().contains("sizing");
        if !lazy {
            if !o.ranks.alone() && !sizing {
                engine.ready().map_err(|e| e.to_string())?;
            }
            self.weights
                .load_engine(&mut engine, progress, count)
                .map_err(|e| e.to_string())?;
        }
        if let Some(ple) = self.ple.clone() {
            let mut store = PleStore::open(ple).map_err(|e| format!("ple store: {e}"))?;
            let _ = (!sizing).then(|| store.prewarm_direct());
            engine.set_ple(store);
        }
        // Any rank's KV failure fails every rank's sync.
        let kv_on = if let Some(cfg) = self.bounded {
            super::bounded::ready(o, progress, &mut engine, cfg, sizing)?;
            false
        } else {
            engine.with_host_kv(saved, |e| kv_ready(o, &self.settings, e, progress))?
        };
        if lazy && o.ranks.follows() {
            self.weights
                .load_engine(&mut engine, progress, count)
                .map_err(|e| e.to_string())?;
            ready_ranks(o, &mut engine, progress)?;
        }
        let reuse = o.given.contains_key("--reuse-prefix") || kv_on;
        if super::mtp::prefix_marks(o) > 0 && !(reuse && engine.marks_fit()) {
            *saved = engine.take_host_kv();
            return Err("--prefix-marks needs --reuse-prefix and dense one-rank state".into());
        }
        Ok((engine, kv_on))
    }

    /// Opens under `recipe` over fresh links, else under the last.
    fn reload(
        &self,
        mut recipe: Recipe,
        mut saved: Option<SavedKv>,
    ) -> Result<(Opened, Recipe, Option<String>), String> {
        if self.bounded.is_some() {
            recipe.kept = Recipe::default().kept;
        }
        let o = self.o;
        // A rank that fails drops its links, failing every rank.
        let open = |r: &Recipe| {
            let links = o.ranks.rejoin(&self.settings, r)?;
            self.engine_as(r, links, &Progress::default(), false, &mut saved)
        };
        reopen(&self.recipe, recipe, open)
    }

    /// Waits for room, loads, and tells the seat the cost.
    fn enter(
        &self,
        seat: &Seated,
        links: Option<Links>,
        p: &Progress,
        lazy: bool,
    ) -> Result<Opened, String> {
        while seat.next() != Turn::Load {}
        for warning in tessera_engine::pressure(&self.settings).warnings() {
            p.note(&warning);
        }
        let start = Instant::now();
        let (engine, kv_on) = self.engine_as(&self.recipe, links, p, lazy, &mut None)?;
        let seconds = start.elapsed().as_secs_f64();
        seat.loaded(engine.bytes(), seconds, engine.memory());
        let name = self.o.name.as_deref().unwrap_or("model");
        let tail = if lazy && !self.o.ranks.follows() {
            "paging weights in background"
        } else {
            "ready"
        };
        note!(
            p,
            "{name} on {}: {tail} in {seconds:.1} s (activations {}, kv {})",
            engine.device(),
            engine.activations(),
            engine.kept()
        );
        Ok((engine, kv_on))
    }
}

/// Why `serve` stopped stepping.
enum Stopped {
    /// The model must leave the device.
    Left(Parked),
    /// An apply asked for this recipe.
    Retune(Parked, Box<Asked>),
}

/// Drains jobs, yields before compute, and steps once.
pub(super) fn step_serve(
    batch: &mut Batch<'_>,
    jobs: &mut Feed<Job>,
    pager: &mut Option<Pager<'_>>,
    ranked: bool,
    gates: Option<&Gates>,
) -> Result<bool, String> {
    let ready = jobs.ready(batch.busy());
    if pager.is_none() && !ready.is_empty() {
        batch.settle().map_err(|e| e.to_string())?;
    }
    let mut deferred = Vec::new();
    for mut job in ready {
        if !job.live_compute
            && let Some(run) = job.live.take()
        {
            run(batch);
            continue;
        }
        deferred.push(job);
    }
    for mut job in deferred {
        if let Some(run) = job.live.take() {
            if let Some(gates) = gates {
                gates.output.yield_to();
                gates.input.yield_to();
            }
            run(batch);
            continue;
        }
        let (request, sink) = job.into_parts();
        batch.submit(request, sink);
    }
    if Pager::advance(pager, batch, ranked).map_err(|e| e.to_string())? {
        return Ok(true);
    }
    if batch.busy()
        && let Some(gates) = gates
    {
        gates.output.yield_to();
        gates.input.yield_to();
    }
    batch.step().map_err(|e| e.to_string())?;
    Ok(batch.busy())
}

/// Steps `batch` until the model must leave or reload.
fn serve(
    mut batch: Batch,
    jobs: &mut Feed<Job>,
    seat: &Seated,
    tuner: Option<&Tuner>,
    pager: &mut Option<Pager<'_>>,
    ranked: bool,
    gates: Option<&Gates>,
) -> Result<Stopped, String> {
    let park = |b: Batch| b.park().map_err(|e| e.to_string());
    let step = || -> Result<Stopped, String> {
        loop {
            match seat.next() {
                Turn::Step { admit } => batch.admitting(admit),
                Turn::Leave => return Ok(Stopped::Left(park(batch)?)),
                Turn::Load => continue,
            }
            if let Some(recipe) = tuner.and_then(Tuner::take) {
                seat.stepped((false, batch.running()), batch.bytes());
                return Ok(Stopped::Retune(park(batch)?, Box::new(recipe)));
            }
            let busy = step_serve(&mut batch, jobs, pager, ranked, gates)?;
            seat.stepped((busy, batch.running()), batch.bytes());
        }
    };
    Tuner::track(tuner, step())
}

/// Model overrides with vision path and embed-overlay fallback.
pub(crate) fn config_with_vision(o: &Options, s: &Settings) -> tessera_bundle::Overrides {
    let mut cfg = o.config.clone();
    let v = o.given.get("--vision-path").and_then(|v| v.last());
    let p = v.map(Into::into).or_else(|| s.vision_path.clone());
    p.into_iter().for_each(|p| cfg.set_vision_path(p));
    let hit = |c: tessera_bundle::OverlayConfig| tessera_bundle::overlays_touch_embed(&c.overlays);
    if o.overlay_config().is_ok_and(hit) {
        cfg.device_embed();
    }
    cfg
}

/// Opens a multimodal tower on rank 0 when present.
fn open_tower<T, D>(
    o: &Options,
    desc: Option<D>,
    label: &str,
    open: impl FnOnce(D, Settings) -> Result<T, tessera_tasks::Error>,
    settings: &Settings,
) -> Result<Option<Arc<T>>, String> {
    if o.ranks.follows() {
        return Ok(None);
    }
    let Some(d) = desc else { return Ok(None) };
    let t = phase(&o.progress, label, |_| {
        open(d, settings.clone()).map_err(|e| e.to_string())
    })?;
    Ok(Some(Arc::new(t)))
}

pub(crate) type Towers = (Option<Arc<VisionTower>>, Option<Arc<AudioTower>>);

pub(crate) fn open_towers(
    o: &Options,
    v: Option<tessera_bundle::DecoderVision>,
    a: Option<tessera_bundle::DecoderAudio>,
    s: &Settings,
) -> Result<Towers, String> {
    Ok((
        open_tower(o, v, "vision tower", VisionTower::open, s)?,
        open_tower(o, a, "audio encoder", AudioTower::open, s)?,
    ))
}

/// Loads the generator, fills the slot, then steps jobs.
pub(super) fn open(load: &Load, settings: Settings) -> Result<(), String> {
    let o = load.options;
    let bounded = super::bounded::config(o)?;
    let recall = crate::recall::open(load, &settings)?;
    let guided = load.on("--guided");
    let links = o.ranks.join(&settings, &o.knobs(), &o.progress)?;
    let rules = user_rules(&settings)?;
    let (slots, context) = (o.slots as u64, o.max_model_len as u64);
    // Ranks keep one entry, as they did before scoring.
    let steps = match (guided, o.ranks.alone()) {
        (true, _) => Steps::Masked,
        (false, true) => Steps::Scored,
        (false, false) => Steps::Plain,
    };
    let at = [slots, context];
    let manifest = load.given("--manifest");
    let mut config = config_with_vision(o, &settings);
    super::bounded::dense_frame_override(&o.model, bounded, &mut config, &o.progress);
    let module = o.module.as_deref();
    let loaded = phase(&o.progress, "read model", |_| {
        let built =
            module.map(|m| tessera_bundle::load_module(&o.model, at, &rules, &config, manifest, m));
        match built.transpose().map_err(|e| e.to_string())?.flatten() {
            Some(bundle) => Ok(bundle),
            None => tessera_bundle::load_named(&o.model, at, &rules, steps, &config, manifest)
                .map_err(|e| e.to_string()),
        }
    })?;
    let loaded = repack_target(load, loaded)?;
    let scores = loaded.graph.entries.len() > 1;
    let mut recipe = super::draft::target_recipe(o, &settings, &loaded, !o.ranks.alone());
    if bounded.is_some() {
        recipe.kept = Recipe::default().kept;
    }
    let live = serves_live(o);
    if live && load.on("--tune") {
        return Err("--task live cannot combine with --tune".into());
    }
    let lazy = !live && Pager::eligible(settings.reads, &loaded.weights, load.on("--tune"));
    let weights = loaded.weights;
    let mut source = Source {
        o,
        graph: loaded.graph,
        weights: &weights,
        recipe,
        settings: settings.clone(),
        ple: loaded.ple,
        bounded,
    };
    let seat = load.seat();
    let (mut engine, mut kv_on) = source.enter(&seat, links, &o.progress, lazy)?;
    check_lowering(o, &mut engine, (o.slots > 1).then(|| o.slots.min(4)))?;
    if o.ranks.follows() {
        load.ready();
        return follow(&mut source, engine);
    }
    let chat = tessera_tasks::open_chat(
        loaded.chat.as_ref(),
        o.default_effort.as_deref(),
        o.default_thinking_budget,
        &loaded.tokenizer,
    )?;
    let (vision, audio) = open_towers(o, loaded.vision, loaded.audio, &settings)?;
    let mut generate = Generate {
        steer: Steer::Guided(guides(load, &engine, &loaded.tokenizer, &loaded.stop)?),
        tokenizer: loaded.tokenizer,
        template: chat.template,
        response: chat.response,
        stop: loaded.stop,
        sampling: true,
        vision,
        audio,
        loop_guard: tessera_loopguard::Spec::parse_all(&o.loop_guards)?,
    };
    let config = loaded.config.as_deref();
    generate.mark_data(config).map_err(|e| e.to_string())?;
    let tuner = load.on("--tune").then(|| {
        let (name, chunk) = (&load.info.name, engine.chunk(o.max_batch_rows));
        let asker = (Waker::Seat(seat.asker()), load.asks.clone());
        let tuner = Tuner::new(name, &engine, &source.graph, chunk, &source.recipe, asker)
            .ranked(!o.ranks.alone())
            .world_size(o.ranks.count())
            .slots(o.slots)
            .build(&o.build)
            .sums(load.given("--sums"));
        tuner.attach(&mut engine);
        Arc::new(tuner)
    });
    let tune = tuner.clone().map(|t| t as Arc<dyn Tune>);
    let _abort = tuner.as_deref().map(Tuner::guard);
    let marks = load.count("--prefix-marks", 0).saturating_mul(1 << 20);
    let waker = Waker::Seat(seat.asker());
    let mut jobs = seated(load, generate, scores, waker, tune, recall);
    let mut parked = Parked::default();
    let (mut pending, ranked) = (lazy, !o.ranks.alone());
    loop {
        let count = source.graph.weights.len() as u32;
        let stopped = std::thread::scope(|scope| {
            let mut pager = Pager::spawn_for(scope, pending, &weights, &engine, &o.progress, count);
            let mut batch = Batch::resumed(&mut engine, Box::new(Fair), parked);
            if let Some(rows) = o.max_batch_rows {
                batch.budget(rows);
            }
            if load.on("--reuse-prefix") || kv_on {
                batch.reuse();
            }
            if marks > 0 {
                batch.mark_prefixes(marks);
            }
            let res = serve(
                batch,
                &mut jobs,
                &seat,
                tuner.as_deref(),
                &mut pager,
                ranked,
                load.priority.as_ref(),
            );
            pending = pager.is_some();
            res
        })?;
        let start = Instant::now();
        let stopped = match (stopped, &tuner) {
            (Stopped::Retune(held, asked), Some(tuner)) => match agreed(&mut engine, &asked)? {
                Ok(()) if retune_ok(&mut engine, &asked.recipe, o.ranks.alone())? => {
                    let s = start.elapsed().as_secs_f64();
                    tuner.loaded(&engine, &asked.recipe, s, None);
                    seat.loaded(engine.bytes(), s, engine.memory());
                    (source.recipe, parked) = (asked.recipe, held);
                    continue;
                }
                Ok(()) => Stopped::Retune(held, asked),
                Err(e) => {
                    let s = start.elapsed().as_secs_f64();
                    tuner.loaded(&engine, &source.recipe, s, Some(e));
                    parked = held;
                    continue;
                }
            },
            (stopped, _) => stopped,
        };
        let saved = matches!(&stopped, Stopped::Retune(..))
            .then(|| engine.take_host_kv())
            .flatten();
        drop(engine);
        (engine, kv_on) = match (stopped, &tuner) {
            (Stopped::Retune(held, asked), Some(tuner)) => {
                (parked, pending) = (held, false);
                let (opened, now, failed) = source.reload(asked.recipe, saved)?;
                let (s, e) = (start.elapsed().as_secs_f64(), &opened.0);
                tuner.loaded(e, &now, s, failed);
                seat.loaded(e.bytes(), s, e.memory());
                source.recipe = now;
                opened
            }
            (Stopped::Left(held) | Stopped::Retune(held, _), _) => {
                (parked, pending) = (held, lazy);
                seat.left();
                source.enter(&seat, None, &Progress::default(), lazy)?
            }
        };
        if let Some(tuner) = &tuner {
            tuner.attach(&mut engine);
        }
    }
}

fn retune_ok(e: &mut Engine, r: &Recipe, alone: bool) -> Result<bool, String> {
    if !alone {
        return e.retune(r).map_err(|e| e.to_string());
    }
    let run = std::panic::AssertUnwindSafe(|| e.retune(r));
    Ok(matches!(std::panic::catch_unwind(run), Ok(Ok(true))))
}

/// Hands `asked` to the other ranks for their verdict.
fn agreed(engine: &mut Engine, asked: &Asked) -> Result<Result<(), String>, String> {
    engine.tune_ranks(&asked.ask).map_err(|e| e.to_string())?;
    engine.agree(Ok(())).map_err(|e| e.to_string())
}

/// Runs rank 0's launches. Reloads with it on each tune.
fn follow(source: &mut Source, mut engine: Engine) -> Result<(), String> {
    while let Some(ask) = engine.heed().map_err(|e| e.to_string())? {
        let chunk = engine.chunk(source.o.max_batch_rows);
        let tried = prepare(&engine, &source.recipe, &ask, chunk);
        let mine = tried.as_ref().map(drop).map_err(String::clone);
        let agreed = engine.agree(mine).map_err(|e| e.to_string())?;
        // Any rank's refusal keeps every rank on its recipe.
        let (Ok(recipe), Ok(())) = (tried, agreed) else {
            continue;
        };
        if engine.retune(&recipe).map_err(|e| e.to_string())? {
            source.recipe = recipe;
            continue;
        }
        let saved = engine.take_host_kv();
        drop(engine);
        let ((opened, _), now, _) = source.reload(recipe, saved)?;
        (engine, source.recipe) = (opened, now);
    }
    Ok(())
}
