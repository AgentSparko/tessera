//! Generation with a DFlash drafter, when `--draft` is given.

use super::generate::{
    VISION_PATH, apply_host_tier, check_lowering, config_with_vision, guides, kv_ready, lowering,
    open_towers, ready_ranks, repack_target, user_rules, wants_paged, warm_spec_cap,
};
use super::intake::Feed;
use super::tune::{Asked, DraftInit, ReloadMode, Served, Tuner};
use super::{Flag, Load, phase};
use crate::lower::{ReloadPlan, only_live_spec, reload_plan};
use crate::ranks::{Grids, Links};
use crate::start::Options;
use std::time::Instant;
use tessera_bundle::dflash::DFlash;
use tessera_bundle::{Bundle, Weights};
use tessera_engine::comm::Transport;
use tessera_engine::note;
use tessera_engine::sums::Sum;
use tessera_engine::{
    BatchDFlash, BoundedKvConfig, CostModel, DraftAllowance, Drafter, Engine, Event, Graph, Knobs,
    ModeTokens, Pins, Place, PleConfig, PleStore, Probe, Recipe, Request, Settings, Sink, SpecLen,
    SpecStats, Speculate, Steps,
};
use tessera_tasks::{Generate, Job, Steer};

super::serve_entry!("generate" given ["--draft"] {
    flags: &[
        Flag::text("--draft", "<path>"),
        super::mtp::DRAFT_QUANT,
        ADAPTIVE,
        SPEC_LEN,
        Flag::switch("--reuse-prefix"),
        VISION_PATH,
    ],
    open,
});

/// Picks the draft length from measured acceptance.
pub(super) const ADAPTIVE: Flag = Flag::switch("--spec-adaptive");

/// A fixed or largest draft length.
pub(super) const SPEC_LEN: Flag = Flag {
    name: "--spec-len",
    value: "<k>",
    check: |v| v.parse::<usize>().is_ok_and(|k| k > 0),
    repeat: false,
};

/// Default adaptive spec length for multi-slot sparse MoE.
pub(super) fn auto_batch_adaptive(
    slots: usize,
    explicit: bool,
    moe: Option<(usize, usize)>,
) -> bool {
    slots > 1 && auto_sparse_adaptive(explicit, moe)
}

/// Adaptive spec length for DFlash on sparse MoE.
pub(super) fn auto_sparse_adaptive(explicit: bool, moe: Option<(usize, usize)>) -> bool {
    // Full fixed blocks verify more rows than tokens repay.
    !explicit && moe.is_some_and(|(e, k)| k > 0 && k < e)
}

/// Default adaptive spec length for DFlash and confidence-head drafters.
pub(super) fn auto_dflash_adaptive(
    slots: usize,
    explicit: bool,
    moe: Option<(usize, usize)>,
    has_conf: bool,
) -> bool {
    (!explicit && has_conf) || auto_batch_adaptive(slots, explicit, moe)
}

/// The draft-length policy, at most `limit` tokens.
pub(super) fn spec_len(
    load: &Load,
    limit: usize,
    cost: CostModel,
    mtp: bool,
    auto: bool,
) -> SpecLen {
    let cap = load.count("--spec-len", limit).min(limit);
    SpecLen::configured(cap, cost, load.on("--spec-adaptive") || auto, mtp)
}

/// Opens a ranked target engine and loads its sharded weights.
pub(super) fn open_target(
    load: &Load,
    links: Option<Links>,
    target: Bundle,
    settings: &Settings,
    spec_defaults: &Knobs,
    (verify, held, attic, peak): (usize, u64, u64, impl FnOnce(Option<usize>) -> u64),
    bounded: Option<BoundedKvConfig>,
) -> Result<(Engine, Bundle, Recipe, DraftAllowance), String> {
    let (o, target) = (load.options, repack_target(load, target)?);
    let mut recipe = target_recipe(o, settings, &target, false);
    let d = tessera_engine::draft_knobs(o.max_batch_rows, verify);
    let base = spec_defaults.then(&d);
    if !base.is_empty() {
        recipe.shape = tessera_engine::layer_knobs(&base, &recipe.shape);
    }
    let parts = (&target.graph, &target.weights, target.ple.as_ref());
    let (engine, reserved) = tessera_engine::open_target_with_reserve(
        settings,
        o.max_batch_rows,
        peak,
        held,
        attic,
        |tset| open_engine(o, links, parts, &recipe, tset, bounded),
    )?;
    Ok((engine, target, recipe, reserved))
}

/// The recipe a target opens with.
pub(super) fn target_recipe(o: &Options, s: &Settings, target: &Bundle, multi: bool) -> Recipe {
    let mut recipe = lowering(o, target.pins.clone());
    if wants_paged(o, s) && recipe.kept.page().is_none() {
        recipe.kept = Engine::paged_layout();
    }
    apply_host_tier(o, s, &target.graph, &mut recipe, multi);
    if recipe.config.is_none() {
        recipe.config = target.config.clone();
    }
    recipe
}

/// A target's graph, weights and host PLE table.
pub(super) type Parts<'a> = (&'a Graph, &'a Weights, Option<&'a PleConfig>);

/// Streams `weights` into `target` using its per-weight shares.
macro_rules! load_weights {
    ($target:expr, $weights:expr, $progress:expr, $count:expr, $label:expr) => {{
        let shares: Vec<_> = (0..$count).map(|at| $target.share(at)).collect();
        $weights
            .each_counted(
                $progress,
                $count,
                |at| shares[at as usize],
                |at, w| $target.load_weight(at, w),
            )
            .map_err(|e| format!("{}: {e}", $label))
    }};
}
pub(super) use load_weights;

/// Opens and optionally prewarms a host PLE table.
pub(super) fn open_ple(ple: Option<&PleConfig>, device: &str) -> Result<Option<PleStore>, String> {
    let Some(ple) = ple.cloned() else {
        return Ok(None);
    };
    let mut store = PleStore::open(ple).map_err(|e| format!("ple store: {e}"))?;
    if !device.contains("sizing") && !device.contains("offline") {
        store
            .prewarm_direct()
            .map_err(|e| format!("ple prewarm: {e}"))?;
    }
    Ok(Some(store))
}

/// Opens a target's graph under `recipe` and loads its weights.
pub(super) fn open_engine(
    o: &Options,
    links: Option<Links>,
    (graph, weights, ple): Parts<'_>,
    recipe: &Recipe,
    settings: &Settings,
    bounded: Option<BoundedKvConfig>,
) -> Result<Engine, String> {
    let (n, max) = (graph.weights.len() as u32, o.max_model_len);
    let mut engine = phase(&o.progress, "target", |progress| {
        let mut e = phase(progress, "compile", |_| {
            o.ranks
                .open_bounded(links, graph.clone(), max, (recipe, settings), bounded)
        })?;
        if !o.ranks.alone() && !e.device().contains("sizing") {
            e.ready().map_err(|err| err.to_string())?;
        }
        load_weights!(e, weights, progress, n, "target weights")?;
        if let Some(store) = open_ple(ple, &e.device())? {
            e.set_ple(store);
        }
        Ok(e)
    })?;
    ready_ranks(o, &mut engine, &o.progress)?;
    Ok(engine)
}

/// The timer, links and rules a speculative entry starts with.
pub(super) struct Begin<'a> {
    pub start: Instant,
    pub links: Option<Links>,
    pub rules: Vec<tessera_bundle::names::Rule>,
    pub manifest: Option<&'a str>,
    /// The serving mode that refuses guides, if any.
    pub mode: Option<&'static str>,
    pub steps: Steps,
}

/// Resolves guided mode and graph steps for speculative serving.
pub(super) fn guided_steps(
    refuse_guided: bool,
    guided: bool,
) -> Result<(Option<&'static str>, Steps), String> {
    let mode = refuse_guided.then_some("batched speculative decoding");
    if let Some(mode) = mode
        && guided
    {
        return Err(format!("{mode} cannot combine with --guided"));
    }
    let steps = if guided { Steps::Masked } else { Steps::Plain };
    Ok((mode, steps))
}

/// Refuses flags speculation cannot honor, then joins the ranks.
pub(super) fn begin<'a>(
    load: &'a Load,
    settings: &Settings,
    flags: (bool, bool, bool),
) -> Result<Begin<'a>, String> {
    if super::bounded::config(load.options)?.is_some() {
        return Err("--bounded-kv does not combine with --mtp".into());
    }
    begin_inner(load, settings, flags)
}

fn begin_inner<'a>(
    load: &'a Load,
    settings: &Settings,
    (refuse_guided, dual_arx, allow_marks): (bool, bool, bool),
) -> Result<Begin<'a>, String> {
    if !allow_marks && super::mtp::prefix_marks(load.options) > 0 {
        return Err("--prefix-marks only combines with native --mtp, not --draft".into());
    }
    let (mode, steps) = guided_steps(refuse_guided, load.on("--guided"))?;
    let start = Instant::now();
    let o = load.options;
    let links = o
        .ranks
        .joined(settings, &o.knobs(), &o.progress, None, dual_arx)?;
    Ok(Begin {
        start,
        links,
        rules: user_rules(settings)?,
        manifest: load.given("--manifest"),
        mode,
        steps,
    })
}

/// The front for `target`, with guides on rank 0.
pub(super) fn front(
    load: &Load,
    mode: Option<&'static str>,
    engine: &Engine,
    target: Bundle,
    settings: &Settings,
) -> Result<Generate, String> {
    let steer = match mode {
        Some(mode) => Steer::Unguided(mode),
        None if load.options.ranks.follows() => Steer::Guided(None),
        None => Steer::Guided(guides(load, engine, &target.tokenizer, &target.stop)?),
    };
    let o = load.options;
    let effort = o.default_effort.as_deref();
    let chat = tessera_tasks::open_chat(
        target.chat.as_ref(),
        effort,
        o.default_thinking_budget,
        &target.tokenizer,
    )?;
    let (vision, audio) = open_towers(o, target.vision, target.audio, settings)?;
    let mut g = Generate {
        tokenizer: target.tokenizer,
        template: chat.template,
        response: chat.response,
        stop: target.stop,
        steer,
        sampling: true,
        vision,
        audio,
        loop_guard: tessera_loopguard::Spec::parse_all(&o.loop_guards)?,
    };
    if !o.ranks.follows() {
        g.mark_data(target.config.as_deref())
            .map_err(|e| e.to_string())?;
    }
    Ok(g)
}

/// As `front`. Under `--tune`, rank 0 tunes `engine` at `recipe`.
pub(super) fn serving(
    load: &Load,
    mode: Option<&'static str>,
    engine: &mut Engine,
    (target, recipe): (Bundle, &Recipe),
    draft: Option<DraftInit<'_>>,
    s: &Settings,
    (batched, reload): (bool, Option<ReloadMode>),
) -> Result<(Served, Option<std::sync::Arc<Tuner>>), String> {
    let graph = (load.on("--tune") && !load.options.ranks.follows()).then(|| target.graph.clone());
    let generate = front(load, mode, engine, target, s)?;
    let at = graph.as_ref().map(|g| (g, recipe));
    let recall = crate::recall::open(load, s)?;
    let (served, live) = Served::new(load, generate, engine, at, draft, batched, reload);
    Ok((served.with_recall(recall), live))
}

/// Transport, optional sum grid, and link speed for a drafter.
pub(super) type DraftLinks = (
    Box<dyn Transport>,
    Option<Box<dyn Sum>>,
    tessera_frontend_comm::LinkInfo,
);

/// Shares `links`'s sums and grid across target and drafter.
pub(super) fn split_links(links: Option<Links>) -> (Option<Links>, Option<DraftLinks>) {
    let Some(([sums, control], grids, link)) = links else {
        return (None, None);
    };
    let [target_sums, draft_sums] = Drafter::share_transport(sums);
    let (mut target_grids, mut draft_grid) = (grids, None);
    if let Grids::DualSums(t, d) = target_grids {
        (target_grids, draft_grid) = (Grids::Sums(t), Some(d));
    } else if let Grids::Sums(grid) = target_grids {
        let [g0, g1] = Drafter::share_sum(grid);
        (target_grids, draft_grid) = (Grids::Sums(g0), Some(g1));
    }
    (
        Some(([target_sums, control], target_grids, link)),
        Some((draft_sums, draft_grid, link)),
    )
}

/// Warms DFlash drafter plans across solo and batched row buckets.
pub(super) fn warm_drafter(
    o: &Options,
    engine: &Engine,
    drafter: &mut Drafter,
) -> Result<(), String> {
    if !(o.warm || tessera_engine::check::active()) {
        return Ok(());
    }
    phase(&o.progress, "warm drafter", |_| {
        drafter
            .warm(engine.chunk(o.max_batch_rows))
            .map_err(|e| e.to_string())?;
        if o.knobs().get("spec", "draft_chain").unwrap_or(1) > 1 {
            let refill = o.knobs().get("spec", "chain_refill").unwrap_or(0) != 0;
            drafter
                .warm_chain(o.slots, refill)
                .map_err(|e| e.to_string())?;
        }
        Ok(())
    })
}

/// DFlash drafter bundle fields held apart from the target.
struct DraftBundle {
    graph: Graph,
    weights: Weights,
    pins: Pins,
    ple: Option<PleConfig>,
    context: usize,
    block: usize,
    mask_token: u32,
    causal: bool,
    d2t: Option<Vec<u32>>,
}

impl DraftBundle {
    fn from_dflash(pair: DFlash) -> (Self, Bundle, Knobs) {
        let bundle = Self {
            graph: pair.graph,
            weights: pair.weights,
            pins: pair.pins,
            ple: pair.ple,
            context: pair.context,
            block: pair.block,
            mask_token: pair.mask_token,
            causal: pair.causal,
            d2t: pair.d2t,
        };
        (bundle, pair.target, pair.spec_defaults)
    }
}

/// Builds the initial DFlash drafter recipe from CLI/recipe options.
pub(super) fn initial_draft_recipe(o: &Options, pins: Pins) -> Recipe {
    let base = match &o.draft_lower {
        Some(dl) => {
            let mut r = dl.clone();
            if r.sums == Default::default()
                && let Some(lower) = &o.lower
            {
                r.sums = lower.sums.clone();
            }
            r
        }
        None => Recipe {
            sums: o.lower.as_ref().map(|r| r.sums.clone()).unwrap_or_default(),
            ..Recipe::default()
        },
    };
    super::headed_draft_recipe(o, pins, base)
}

/// Opens a DFlash drafter under an explicit `recipe`.
fn open_drafter_at(
    o: &Options,
    links: Option<DraftLinks>,
    pair: &DraftBundle,
    recipe: &Recipe,
    settings: &Settings,
) -> Result<Drafter, String> {
    phase(&o.progress, "dflash", |progress| {
        let mut drafter = phase(progress, "compile", |_| {
            let (ctx, blk, mask) = (pair.context, pair.block, pair.mask_token);
            let g = pair.graph.clone();
            match links {
                Some((sums, grid, link)) => {
                    let parts = o.ranks.parts().to_vec();
                    let gpu = settings.gpu().is_some();
                    let place = Place::mesh(sums.ranks() as usize, parts, gpu)
                        .with_link(link.latency, link.rate, link.tag)
                        .with_wire(o.ranks.sum_wire());
                    Drafter::open_ranked(g, ctx, blk, mask, (recipe, settings), place, sums, grid)
                }
                None => Drafter::open(g, ctx, blk, mask, recipe, settings),
            }
            .map_err(|e| e.to_string())
        })?;
        drafter.set_causal(pair.causal);
        if let Some(d2t) = &pair.d2t {
            drafter.set_d2t(d2t.clone()).map_err(|e| e.to_string())?;
        }
        let n = drafter.weight_count();
        load_weights!(drafter, pair.weights, progress, n, "DFlash drafter weights")?;
        if let Some(store) = open_ple(pair.ple.as_ref(), &drafter.device())? {
            drafter.set_ple(store).map_err(|e| e.to_string())?;
        }
        Ok(drafter)
    })
}

/// Opens a single-rank or TP-sharded drafter from a `DFlash` bundle.
pub(super) fn open_drafter(
    o: &Options,
    links: Option<DraftLinks>,
    pair: DFlash,
    settings: &Settings,
) -> Result<(Drafter, usize, Vec<u64>, Knobs), String> {
    let (taps, block) = (pair.taps.clone(), pair.block);
    let (bundle, _, spec_defaults) = DraftBundle::from_dflash(pair);
    let recipe = initial_draft_recipe(o, bundle.pins.clone());
    let d = open_drafter_at(o, links, &bundle, &recipe, settings)?;
    Ok((d, block, taps, spec_defaults))
}

/// Drives a single-slot speculative decoder loop.
pub(super) trait SpecRun {
    fn generate(&mut self, r: Request, s: &mut Sink) -> Result<SpecStats, tessera_engine::Error>;
    fn settle(&mut self) -> Result<(), tessera_engine::Error>;
    fn follow(&mut self) -> Result<(), tessera_engine::Error>;
}

macro_rules! impl_spec_run {
    ($($ty:ty),+ $(,)?) => {$(
        impl $crate::task::draft::SpecRun for $ty {
            fn generate(&mut self, r: tessera_engine::Request, s: &mut tessera_engine::Sink) -> Result<tessera_engine::SpecStats, tessera_engine::Error> { self.generate(r, s) }
            fn settle(&mut self) -> Result<(), tessera_engine::Error> { self.settle() }
            fn follow(&mut self) -> Result<(), tessera_engine::Error> { self.follow() }
        }
    )+};
}
pub(super) use impl_spec_run;

impl_spec_run!(Speculate<'_>);

/// Drives a continuous-batching speculative decoder loop.
pub(crate) trait SpecBatch {
    fn busy(&self) -> bool;
    fn submit(&mut self, request: Request, sink: Sink);
    fn settle(&mut self) -> Result<(), tessera_engine::Error>;
    fn step(&mut self) -> Result<bool, tessera_engine::Error>;
    fn follow(&mut self) -> Result<(), tessera_engine::Error>;
}

macro_rules! impl_spec_batch {
    ($($ty:ty),+ $(,)?) => {$(
        impl $crate::task::draft::SpecBatch for $ty {
            fn busy(&self) -> bool { self.busy() }
            fn submit(&mut self, r: tessera_engine::Request, s: tessera_engine::Sink) { self.submit(r, s); }
            fn settle(&mut self) -> Result<(), tessera_engine::Error> { self.settle() }
            fn step(&mut self) -> Result<bool, tessera_engine::Error> { self.step() }
            fn follow(&mut self) -> Result<(), tessera_engine::Error> { self.follow() }
        }
    )+};
}
pub(super) use impl_spec_batch;

impl_spec_batch!(BatchDFlash<'_>);

/// Runs `batch` on any rank.
pub(crate) fn drive_batch(
    load: &Load,
    batch: &mut impl SpecBatch,
    served: Served,
) -> Result<(), String> {
    if load.options.ranks.follows() {
        load.ready();
        return batch.follow().map_err(|e| e.to_string());
    }
    let tuner = served.tuner();
    Tuner::track(
        tuner.as_deref(),
        drive_tuned(batch, &mut served.queue(load), None).map(drop),
    )
}

/// Steps `batch` until the queue closes or an apply waits.
// A waiting apply pauses intake until running answers finish.
pub(crate) fn drive_tuned(
    batch: &mut impl SpecBatch,
    jobs: &mut Feed<Job>,
    tuner: Option<&Tuner>,
) -> Result<Option<Asked>, String> {
    let mut step = || -> Result<Option<Asked>, String> {
        loop {
            if let Some(tuner) = tuner.filter(|t| t.asked()) {
                if !batch.busy() {
                    batch.settle().map_err(|e| e.to_string())?;
                    return Ok(tuner.take());
                }
            } else {
                let Some(started) = jobs.pull(batch.busy()) else {
                    batch.settle().map_err(|e| e.to_string())?;
                    return Ok(None);
                };
                let woke = started.is_empty();
                if !started.is_empty() {
                    batch.settle().map_err(|e| e.to_string())?;
                }
                for job in started {
                    let (request, sink) = job.into_parts();
                    batch.submit(request, sink);
                }
                if woke && !batch.busy() && tuner.is_some_and(Tuner::asked) {
                    continue;
                }
            }
            batch.step().map_err(|e| e.to_string())?;
        }
    };
    Tuner::track(tuner, step())
}

/// Enables adaptive levels, confidence priors, and zero-draft fallback.
pub(super) fn fine_conf(sl: SpecLen) -> SpecLen {
    if !sl.is_adaptive() {
        return sl;
    }
    sl.with_fine_levels().with_conf_prior().with_allow_zero()
}

/// Resolves `--draft`, mapping `"auto"` to the model directory.
pub(super) fn draft_path<'a>(
    given: Option<&'a str>,
    model: &'a std::path::Path,
) -> &'a std::path::Path {
    match given {
        Some("auto") => model,
        other => std::path::Path::new(other.unwrap_or_default()),
    }
}

/// Loads a target and DFlash drafter, then answers requests.
fn open(load: &Load, settings: Settings) -> Result<(), String> {
    let draft_dir = draft_path(load.given("--draft"), &load.options.model);
    open_dflash(load, settings, draft_dir, None)
}

/// Loads a target and DFlash or built-in DS4.1 DSpark drafter.
pub(super) fn open_dflash(
    load: &Load,
    settings: Settings,
    draft_dir: &std::path::Path,
    mtp_cap: Option<usize>,
) -> Result<(), String> {
    let o = load.options;
    let raw_tree = o.knobs().get("spec", "tree_budget").unwrap_or(0).min(64);
    let tree_budget = if raw_tree > 1 { tessera_engine::row_bucket(raw_tree) } else { raw_tree };
    let dual_arx = o.slots == 1
        && tree_budget <= 1
        && o.knobs().get("spec", "dflash_overlap").unwrap_or(1) != 0;
    let bounded = super::bounded::draft_config(load, tree_budget)?;
    let b = begin_inner(load, &settings, (false, dual_arx, false))?;
    let dedicated_sum = matches!(&b.links, Some((_, Grids::DualSums(..), _)));
    let (target_links, draft_links) = split_links(b.links);
    let (start, rules, manifest) = (b.start, b.rules, b.manifest);
    let at = [o.slots as u64, o.max_model_len as u64];
    let mut config = config_with_vision(o, &settings);
    super::bounded::dense_frame_override(&o.model, bounded, &mut config, &o.progress);
    if let Some(q) = load.given("--draft-quant") {
        config.set("draft/config.json", "draft_quant", q.into());
    }
    if tree_budget > 1 {
        config.enable_tree_verify();
    }
    let tuned_solo = load.on("--tune") && o.ranks.alone();
    let (mut drafter, draft_recipe, draft_kept, target, block, draft_k, spec_defaults) = {
        let p = [&o.model, draft_dir];
        let pair = phase(&o.progress, "read model", |_| {
            let builtin = tessera_bundle::ds41_dspark::is_dspark(draft_dir, &config, manifest)
                .map_err(|e| e.to_string())?;
            if builtin {
                tessera_bundle::ds41_dspark::load(p, (at, b.steps), &rules, &config, manifest)
            } else {
                tessera_bundle::dflash::load(p, (at, b.steps), &rules, &config, manifest)
            }
            .map_err(|e| e.to_string())
        })?;
        let (bundle, target, spec_defaults) = DraftBundle::from_dflash(pair);
        let d_recipe = initial_draft_recipe(o, bundle.pins.clone());
        let mut d = open_drafter_at(o, draft_links, &bundle, &d_recipe, &settings)?;
        d.set_dedicated_sum(dedicated_sum);
        let chain = if d.has_cached() {
            o.knobs()
                .get("spec", "draft_chain")
                .unwrap_or(1)
                .clamp(1, 3)
        } else {
            1
        };
        let (blk, max_k) = (
            bundle.block,
            d.max_draft_k(o.slots > 1)
                .max((d.draft_k() * chain).min(15)),
        );
        let kept = tuned_solo.then_some(bundle);
        (d, d_recipe, kept, target, blk, max_k, spec_defaults)
    };
    tessera_engine::trim_heap();
    let max_k = mtp_cap.map_or(draft_k, |k| k.min(draft_k));
    let v = (o.slots * (load.count("--spec-len", max_k).min(max_k) + 1)).max(tree_budget);
    let peak = |p| drafter.peak_bytes(p);
    let res = (v, drafter.held_bytes(), drafter.attic_bytes(), peak);
    let (mut engine, mut target, recipe, reserved) = open_target(
        load,
        target_links,
        target,
        &settings,
        &spec_defaults,
        res,
        bounded,
    )?;
    target.weights = Weights::Held(Vec::new());
    tessera_engine::trim_heap();
    let (sec, dev, slt) = (start.elapsed().as_secs_f64(), engine.device(), o.slots);
    note!(
        o.progress,
        "{dev}: loaded target + dflash (block {block}, slots {slt}) in {sec:.1} s"
    );
    let kv_on = if let Some(cfg) = bounded {
        let sizing = engine.device().contains("sizing");
        super::bounded::ready(o, &o.progress, &mut engine, cfg, sizing)?;
        false
    } else {
        kv_ready(o, &settings, &mut engine, &o.progress)?
    };
    let own = own_rows(&recipe, &settings);
    let max_rows = warm_spec_cap(o, &engine, max_k, own).max(tree_budget.min(own));
    check_lowering(o, &mut engine, Some(max_rows))?;
    warm_drafter(o, &engine, &mut drafter)?;
    let (batched, s) = (o.slots > 1, &settings);
    let tuned = load.on("--tune") && !o.ranks.follows();
    let draft_init = tuned.then(|| (Probe::for_draft(drafter.probe_parts()), &draft_recipe));
    let (served, tuner) = serving(
        load,
        b.mode,
        &mut engine,
        (target, &recipe),
        draft_init,
        s,
        (batched, Some(ReloadMode::Retune)),
    )?;
    let (exp, cost) = (
        load.given("--spec-len").is_some() || mtp_cap.is_some(),
        CostModel::dual_dflash(),
    );
    let auto = auto_sparse_adaptive(exp, engine.moe_shape()) || (!exp && drafter.has_conf());
    let sl = fine_conf(spec_len(load, max_k, cost, false, auto));
    let reuse = load.on("--reuse-prefix") || kv_on;
    serve_dflash(
        (load, s),
        (&mut engine, drafter),
        (served, tuner.as_deref()),
        (recipe, draft_recipe, draft_kept, dedicated_sum),
        (sl, reuse, (max_k, tree_budget), reserved),
    )?;
    let _ = engine.dismiss();
    Ok(())
}

fn drain_live<T>(
    target: &mut T,
    (tuner, current): (Option<&Tuner>, &mut Recipe),
    mut next: impl FnMut(&mut T) -> Result<Option<Asked>, String>,
    mut apply: impl FnMut(&mut T, &Recipe),
) -> Result<Option<Asked>, String> {
    while let Some(asked) = next(target)? {
        if !asked.live {
            return Ok(Some(asked));
        }
        apply_live(tuner, &asked.recipe, || apply(target, &asked.recipe));
        *current = asked.recipe;
    }
    Ok(None)
}

type DFlashKeep = (Recipe, Recipe, Option<DraftBundle>, bool);

fn serve_dflash(
    (load, settings): (&Load, &Settings),
    (engine, mut drafter): (&mut Engine, Drafter),
    (served, tuner): (Served, Option<&Tuner>),
    (mut current, mut draft_recipe, draft_kept, dedicated_sum): DFlashKeep,
    (sl, reuse, caps, reserved): (SpecLen, bool, (usize, usize), DraftAllowance),
) -> Result<(), String> {
    let (o, batched) = (load.options, load.options.slots > 1);
    let modes = (batched && sl.is_adaptive()).then(|| super::mtp::mode_tokens(&served.generate));
    if o.ranks.follows() {
        load.ready();
        return if batched {
            dflash_batch(o, (engine, &mut drafter), &sl, modes.as_ref(), reuse)?.follow()
        } else {
            dflash_solo(o, (engine, &mut drafter), &sl)?.follow()
        }
        .map_err(|e| e.to_string());
    }
    let _abort = tuner.map(Tuner::guard);
    let mut jobs = served.queue(load);
    loop {
        let slow = if batched {
            let mut b = dflash_batch(o, (engine, &mut drafter), &sl, modes.as_ref(), reuse)?;
            let apply =
                |b: &mut BatchDFlash<'_>, r: &Recipe| b.apply_knobs(&r.shape, o.max_batch_rows);
            drain_live(
                &mut b,
                (tuner, &mut current),
                |b| drive_tuned(b, &mut jobs, tuner),
                apply,
            )?
        } else {
            let mut s = dflash_solo(o, (engine, &mut drafter), &sl)?;
            if reuse && !s.reuse() && load.on("--reuse-prefix") {
                eprintln!("warning: prefix reuse is off for one slot on this target");
            }
            let tag = ("dflash", o.ranks.alone());
            let next = |s: &mut Speculate<'_>| serve_tuned(settings, &mut jobs, tuner, tag, s);
            drain_live(&mut s, (tuner, &mut current), next, |s, r| {
                s.apply_knobs(&r.shape)
            })?
        };
        let (Some(asked), Some(tuner)) = (slow, tuner) else {
            break;
        };
        drafter = apply_slow_dflash(
            (o, settings, tuner),
            (engine, drafter),
            (&mut current, &mut draft_recipe, draft_kept.as_ref()),
            (asked, dedicated_sum, caps, reserved),
        )?;
    }
    Ok(())
}

/// Applies a non-live target retune and/or targeted drafter reopen.
fn apply_slow_dflash(
    (o, settings, tuner): (&Options, &Settings, &Tuner),
    (engine, mut drafter): (&mut Engine, Drafter),
    (current, draft_recipe, bundle): (&mut Recipe, &mut Recipe, Option<&DraftBundle>),
    (asked, dedicated_sum, caps, reserved): (Asked, bool, (usize, usize), DraftAllowance),
) -> Result<Drafter, String> {
    let start = Instant::now();
    let plan = reload_plan(
        asked.recipe != *current,
        only_live_spec(current, &asked.recipe),
        asked.draft.is_some(),
    );
    let (mut fatal, mut target_done, mut draft_done) = (None, false, false);
    let err = match plan {
        ReloadPlan::TargetOnly => {
            let (te, tf) = retune_step((o, settings), (engine, current), asked.recipe, caps);
            (fatal, target_done) = (tf, true);
            te
        }
        ReloadPlan::Both => Some(
            "cannot combine target retune and drafter reload: apply target and draft separately"
                .into(),
        ),
        ReloadPlan::DraftOnly | ReloadPlan::DraftThenLive => {
            let de = if let (Some(next_draft), Some(bundle)) = (asked.draft, bundle) {
                let got = super::swap_dflash_draft(
                    drafter,
                    (draft_recipe, next_draft),
                    (settings, o.max_batch_rows, reserved),
                    |r| {
                        let mut d = open_drafter_at(o, None, bundle, r, settings)?;
                        d.set_dedicated_sum(dedicated_sum);
                        Ok(d)
                    },
                    (Drafter::attic_bytes, Drafter::peak_bytes),
                    |d| warm_drafter(o, engine, d),
                );
                let (d, now, swapped, de) = got.map_err(|f| (tuner.close(f.clone()), f).1)?;
                (drafter, *draft_recipe, draft_done) = (d, now, swapped);
                de
            } else {
                Some("drafter reload requires a single rank: restart with the recipe".into())
            };
            if de.is_none() && plan == ReloadPlan::DraftThenLive {
                engine.set_knobs(&asked.recipe.shape);
                *current = asked.recipe;
                target_done = true;
            }
            de
        }
    };
    settle(tuner, fatal, |t| {
        let target_arg = target_done.then_some((&*engine, &*current));
        let draft_arg =
            draft_done.then(|| (Probe::for_draft(drafter.probe_parts()), &*draft_recipe));
        t.loaded_pair(target_arg, draft_arg, start.elapsed().as_secs_f64(), err);
    })?;
    Ok(drafter)
}

/// Closes `tuner` on a failed rollback, else runs `record`.
pub(in crate::task) fn settle(
    tuner: &Tuner,
    fatal: Option<String>,
    record: impl FnOnce(&Tuner),
) -> Result<(), String> {
    match fatal {
        Some(f) => {
            tuner.close(f.clone());
            Err(f)
        }
        None => {
            record(tuner);
            Ok(())
        }
    }
}

fn dflash_batch<'a>(
    o: &Options,
    (engine, drafter): (&'a mut Engine, &'a mut Drafter),
    sl: &SpecLen,
    modes: Option<&ModeTokens>,
    reuse: bool,
) -> Result<BatchDFlash<'a>, String> {
    let knob = engine.knob_reader();
    let mut b = BatchDFlash::new(engine, drafter).map_err(|e| e.to_string())?;
    b = b.with_spec_len(sl.clone()).with_knobs(knob);
    if let Some(m) = modes {
        b = b.with_mode_tokens(m.clone());
    }
    if let Some(rows) = o.max_batch_rows {
        b = b.with_prefill_chunk(rows);
    }
    if reuse {
        b.reuse();
    }
    Ok(b)
}

fn dflash_solo<'a>(
    o: &Options,
    (engine, drafter): (&'a mut Engine, &'a mut Drafter),
    sl: &SpecLen,
) -> Result<Speculate<'a>, String> {
    let knob = engine.knob_reader();
    let mut s = Speculate::new(engine, drafter).map_err(|e| e.to_string())?;
    s = s.with_spec_len(sl.clone()).with_knobs(knob);
    if let Some(rows) = o.max_batch_rows {
        s = s.with_prefill_chunk(rows);
    }
    Ok(s)
}

pub(in crate::task) fn retune_step(
    (o, settings): (&Options, &Settings),
    (engine, current): (&mut Engine, &mut Recipe),
    recipe: Recipe,
    (draft_k, tree_budget): (usize, usize),
) -> (Option<String>, Option<String>) {
    match engine.retune(&recipe) {
        Ok(true) => {
            let own = own_rows(&recipe, settings);
            let max_rows = warm_spec_cap(o, engine, draft_k, own).max(tree_budget.min(own));
            let Err(e) = check_lowering(o, engine, Some(max_rows)) else {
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

/// Rows the target runs on one rank under `recipe`.
pub(super) fn own_rows(recipe: &Recipe, settings: &Settings) -> usize {
    let shape = recipe.shape.with_legacy(&settings.legacy_knobs);
    shape.rank_thresholds().0
}

fn apply_live(tuner: Option<&Tuner>, recipe: &Recipe, apply: impl FnOnce()) {
    let t0 = Instant::now();
    apply();
    if let Some(t) = tuner {
        t.loaded_live(recipe, t0.elapsed().as_secs_f64());
    }
}

/// Serves speculative decode jobs over one target and drafter.
pub(super) fn serve(
    load: &Load,
    settings: &Settings,
    served: Served,
    label: &str,
    spec: &mut impl SpecRun,
) -> Result<(), String> {
    if load.options.ranks.follows() {
        load.ready();
        return spec.follow().map_err(|e| e.to_string());
    }
    let (tuner, tag) = (served.tuner(), (label, load.options.ranks.alone()));
    let out = serve_tuned(settings, &mut served.queue(load), None, tag, spec).map(drop);
    Tuner::track(tuner.as_deref(), out)
}

/// As `serve`, until an apply waits. Gives its recipe.
pub(super) fn serve_tuned(
    settings: &Settings,
    jobs: &mut Feed<Job>,
    tuner: Option<&Tuner>,
    (label, alone): (&str, bool),
    spec: &mut impl SpecRun,
) -> Result<Option<Asked>, String> {
    let mut step = || -> Result<Option<Asked>, String> {
        loop {
            if let Some(t) = tuner.filter(|t| t.asked()) {
                return spec.settle().map(|()| t.take()).map_err(|e| e.to_string());
            }
            let started = match jobs.pull(false) {
                Some(s) if !s.is_empty() => s,
                None => return spec.settle().map(|()| None).map_err(|e| e.to_string()),
                Some(_) => {
                    spec.settle().map_err(|e| e.to_string())?;
                    continue;
                }
            };
            for job in started {
                let (t0, (request, mut sink)) = (Instant::now(), job.into_parts());
                let s = match spec.generate(request, &mut sink) {
                    Ok(s) => s,
                    Err(e) => match alone.then(|| Event::over_budget(&e, false)).flatten() {
                        Some(ev) => {
                            let _ = sink(ev);
                            continue;
                        }
                        None => return Err(e.to_string()),
                    },
                };
                if settings.profile.is_some() && s.steps > 0 {
                    let (ms, mean) = (t0.elapsed().as_secs_f64() * 1e3, s.mean_step());
                    let (em, st, df, mt, sw) =
                        (s.emitted, s.steps, s.dflash_steps, s.mtp_steps, s.switches);
                    let per = ms / st as f64;
                    eprintln!(
                        "{label}: {em} tok in {st} steps ({mean:.2} tok/step, {per:.1} ms/step, {ms:.1} ms, dflash {df}, mtp {mt}, sw {sw})"
                    );
                }
            }
        }
    };
    Tuner::track(tuner, step())
}
