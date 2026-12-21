//! MTP drafting, given `--mtp`. DFlash joins when `--draft` is given.

use super::draft::{
    ADAPTIVE, DraftLinks, SPEC_LEN, auto_batch_adaptive, auto_dflash_adaptive, begin, drive_batch,
    drive_tuned, fine_conf, front, impl_spec_batch, impl_spec_run, load_weights, open_drafter,
    open_engine, open_target, own_rows, serve, serve_tuned, serving, spec_len, split_links,
};
use super::generate::{
    VISION_PATH, agree_verdict, check_lowering, config_with_vision, kv_ready_with, ready_ranks,
    resolve_kv, warm_spec_cap,
};
use super::tune::{ReloadMode, Served, Tuner};
use super::{DraftSwap, Flag, Load, phase, rebudget_pair, try_draft_swap};
use crate::lower::{ReloadPlan, only_live_spec, reload_plan};
use crate::ranks::{Grids, Links};
use crate::start::Options;
use std::sync::Arc;
use std::time::Instant;
use tessera_bundle::mtp::Mtp;
use tessera_bundle::{Bundle, Weights};
use tessera_engine::kv::KvConfig;
use tessera_engine::note;
use tessera_engine::progress::Progress;
use tessera_engine::{
    BatchDfly, BatchMtp, CostModel, DflyDrafter, DflySpeculate, DraftAllowance, Drafter,
    DualSelector, DualSpeculate, Engine, Graph, Knobs, ModeTokens, MtpDrafter, MtpSpeculate, Pins,
    Place, PleConfig, Probe, Recipe, Settings, SpecLen,
};
use tessera_tasks::Generate;

/// Overrides the on-load draft weight quantization policy.
pub(super) const DRAFT_QUANT: Flag = Flag {
    name: "--draft-quant",
    value: "<mxfp8|mxfp8_all|int4|int4_all|bf16>",
    check: |v| tessera_engine::dflash::DraftQuant::parse(v).is_some(),
    repeat: false,
};

super::serve_entry!("generate" given ["--mtp"] {
    flags: &[
        Flag {
            name: "--mtp",
            value: "<k|auto>",
            check: |v| v == "auto" || v.parse::<usize>().is_ok_and(|depth| depth > 0),
            repeat: false,
        },
        ADAPTIVE,
        SPEC_LEN,
        Flag::switch("--reuse-prefix"),
        VISION_PATH,
    ],
    open,
});

/// A drafter shipped inside the target checkpoint.
struct BuiltIn {
    name: &'static str,
    /// Whether `--mtp auto` is supported without an explicit depth.
    auto_ok: bool,
    /// Whether the target checkpoint holds this drafter.
    found: fn(&Options) -> Result<bool, String>,
    /// Serves the target with this drafter at the `--mtp` depth.
    open: fn(&Load, Settings, Option<usize>) -> Result<(), String>,
}

tessera_frontend_registry::registry! {
    /// Every built-in drafter linked into this server.
    static BUILT_IN: Detect<BuiltIn>;
}

tessera_frontend_registry::register! {
    [BUILT_IN]: Detect<BuiltIn>,
    "DFly" => BuiltIn {
        name: "DFly",
        auto_ok: false,
        found: |o| {
            tessera_bundle::hy4_dfly::is_dfly(&o.model, &o.config, o.manifest())
                .map_err(|e| e.to_string())
        },
        open: |load, settings, depth| open_hy4_dfly(load, settings, depth.unwrap_or(1)),
    }
}

tessera_frontend_registry::register! {
    [BUILT_IN]: Detect<BuiltIn>,
    "DSpark" => BuiltIn {
        name: "DSpark",
        auto_ok: true,
        found: |o| {
            tessera_bundle::ds41_dspark::is_dspark(&o.model, &o.config, o.manifest())
                .map_err(|e| e.to_string())
        },
        open: |load, settings, cap| super::draft::open_dflash(load, settings, &load.options.model, cap),
    }
}

/// Collects backtick and tool-call marker tokens for adaptive mode tracking.
pub(super) fn mode_tokens(generate: &Generate) -> ModeTokens {
    let tok = &generate.tokenizer;
    let backticks = tok
        .matching(|t| t.contains('`'))
        .into_iter()
        .map(|id| (id, tok.decode(&[id])))
        .collect();
    let ids = |list: &[&str]| {
        let mut v: Vec<_> = list.iter().filter_map(|s| tok.id(s.trim())).collect();
        v.sort_unstable();
        v.dedup();
        v
    };
    let (tool_open, tool_close) = match &generate.response {
        Some(r) => (ids(&r.markers().call_open), ids(&r.markers().call_close)),
        None => (Vec::new(), Vec::new()),
    };
    ModeTokens {
        backticks,
        tool_open,
        tool_close,
    }
}

/// The target's built-in drafter. None means native MTP.
fn built_in(o: &Options) -> Result<Option<&'static BuiltIn>, String> {
    let mut held: Vec<&'static BuiltIn> = Vec::new();
    for b in BUILT_IN.iter() {
        if (b.found)(o)? {
            held.push(&b.value);
        }
    }
    match held.as_slice() {
        [] => Ok(None),
        [b] => Ok(Some(*b)),
        many => {
            let names: Vec<&str> = many.iter().map(|b| b.name).collect();
            Err(format!(
                "{} holds several built-in drafters: {}",
                o.model.display(),
                names.join(", ")
            ))
        }
    }
}

pub(super) fn draft_recipe(
    (o, s): (&Options, &Settings),
    pins: Pins,
    config: &Option<String>,
    share_kept: bool,
) -> Recipe {
    let mut r = match &o.draft_lower {
        Some(dl) => dl.clone(),
        None => {
            let mut r = o.lower.clone().unwrap_or_default();
            r.pins = Pins::default();
            r
        }
    };
    if share_kept && let Some(tokens) = o.kv_cache_tokens {
        r.share_kept(tokens);
    }
    if super::generate::wants_paged(o, s) && r.kept.page().is_none() {
        r.kept = Engine::paged_layout();
    }
    let mut r = if share_kept {
        super::generate::draft_recipe(o, pins, r)
    } else {
        super::headed_draft_recipe(o, pins, r)
    };
    r.require_favored |= o.require_favored;
    r.config = r.config.or_else(|| config.clone());
    r
}

fn draft_place(
    o: &Options,
    settings: &Settings,
    ranks: usize,
    grid: Option<Box<dyn tessera_engine::sums::Sum>>,
    link: tessera_frontend_comm::LinkInfo,
) -> Place {
    Place::mesh(ranks, o.ranks.parts().to_vec(), settings.gpu().is_some())
        .with_link(link.latency, link.rate, link.tag)
        .with_grid(grid)
        .with_moe(o.ranks.moe())
        .with_wire(o.ranks.sum_wire())
}

/// An MTP layer without its target.
pub(super) struct Layer {
    graph: Graph,
    weights: Weights,
    pins: Pins,
    layer: u64,
    /// The target's model config.
    config: Option<String>,
}

impl Layer {
    /// Splits `pair` into its layer and its target.
    pub(super) fn split(pair: Mtp) -> (Self, Bundle) {
        let config = pair.target.config.clone();
        let layer = Self {
            graph: pair.graph,
            weights: pair.weights,
            pins: pair.pins,
            layer: pair.layer,
            config,
        };
        (layer, pair.target)
    }
}

/// Opens an MTP drafter under an explicit `recipe`.
fn open_mtp_at(
    o: &Options,
    links: Option<DraftLinks>,
    pair: &Layer,
    recipe: &Recipe,
    settings: &Settings,
) -> Result<MtpDrafter, String> {
    phase(&o.progress, "mtp", |progress| {
        let mut drafter = phase(progress, "compile", |_| {
            let (g, len) = (pair.graph.clone(), o.max_model_len);
            match links {
                Some((sums, grid, link)) => {
                    let place = draft_place(o, settings, sums.ranks() as usize, grid, link);
                    MtpDrafter::open_ranked(g, len, (recipe, settings), place, sums)
                }
                None => MtpDrafter::open(g, len, recipe, settings),
            }
            .map_err(|e| e.to_string())
        })?;
        let count = drafter.weight_count();
        let label = format!("MTP layer {} weights", pair.layer);
        load_weights!(drafter, pair.weights, progress, count, label)?;
        Ok(drafter)
    })
}

/// Opens an MTP drafter from the CLI/recipe defaults.
pub(super) fn open_mtp(
    o: &Options,
    links: Option<DraftLinks>,
    pair: &Layer,
    settings: &Settings,
) -> Result<(MtpDrafter, Recipe), String> {
    let recipe = draft_recipe((o, settings), pair.pins.clone(), &pair.config, true);
    Ok((open_mtp_at(o, links, pair, &recipe, settings)?, recipe))
}

impl_spec_run!(DflySpeculate<'_>, MtpSpeculate<'_>, DualSpeculate<'_>);
impl_spec_batch!(BatchMtp<'_>, BatchDfly<'_>);

fn open_hy4_dfly(load: &Load, settings: Settings, depth: usize) -> Result<(), String> {
    let o = load.options;
    let b = begin(load, &settings, (o.slots > 1, false))?;
    let (target_links, draft_links) = split_links(b.links);
    let at = [o.slots as u64, o.max_model_len as u64];
    let config = config_with_vision(o, &settings);
    let (rules, mf) = (&b.rules, b.manifest);
    let pair = phase(&o.progress, "read model", |_| {
        tessera_bundle::hy4_dfly::load(&o.model, (at, b.steps), depth, rules, &config, mf)
            .map_err(|e| e.to_string())
    })?;
    let recipe = draft_recipe((o, &settings), pair.pins, &pair.target.config, false);
    let mut drafter = phase(&o.progress, "dfly", |progress| {
        let mut d = phase(progress, "compile", |_| {
            let (g, len, mask) = (pair.graph.clone(), o.max_model_len, pair.mask_token);
            match draft_links {
                Some((sums, grid, link)) => {
                    let place = draft_place(o, &settings, sums.ranks() as usize, grid, link);
                    DflyDrafter::open_ranked(g, len, mask, (&recipe, &settings), place, sums)
                }
                None => DflyDrafter::open(g, len, mask, &recipe, &settings),
            }
            .map_err(|e| e.to_string())
        })?;
        let count = d.weight_count();
        load_weights!(d, pair.weights, progress, count, "DFly2 weights")?;
        Ok(d)
    })?;
    let (o, s) = (load.options, &settings);
    let res = (
        o.slots * (pair.draft_k + 1),
        drafter.held_bytes(),
        drafter.attic_bytes(),
        |p| drafter.peak_bytes(p),
    );
    let (mut engine, target, recipe, _) = open_target(
        load,
        target_links,
        pair.target,
        s,
        &Knobs::default(),
        res,
        None,
    )?;
    let (secs, dev, dk, slots) = (
        b.start.elapsed().as_secs_f64(),
        engine.device(),
        pair.draft_k,
        o.slots,
    );
    note!(
        o.progress,
        "{dev}: loaded target + dfly (k={dk}, slots {slots}) in {secs:.1} s"
    );
    let own = own_rows(&recipe, s);
    check_lowering(o, &mut engine, Some((slots * (depth + 1)).min(own)))?;
    let (served, _) = serving(
        load,
        b.mode,
        &mut engine,
        (target, &recipe),
        None,
        s,
        (false, None),
    )?;
    let adp = auto_batch_adaptive(slots, load.on("--spec-len"), engine.moe_shape());
    let sl = spec_len(load, dk, CostModel::mtp(), false, adp);
    let err = |e: tessera_engine::Error| e.to_string();
    if slots > 1 {
        let mut batch = BatchDfly::new(&mut engine, &mut drafter)
            .map_err(err)?
            .with_spec_len(sl)
            .with_mode_tokens(mode_tokens(&served.generate));
        if let Some(rows) = o.max_batch_rows {
            batch = batch.with_prefill_chunk(rows);
        }
        if load.on("--reuse-prefix") && !batch.reuse() {
            eprintln!("warning: prefix reuse is off for the dfly drafter");
        }
        drive_batch(load, &mut batch, served)?;
    } else {
        let mut spec = DflySpeculate::new(&mut engine, &mut drafter)
            .map_err(err)?
            .with_spec_len(sl);
        if let Some(rows) = o.max_batch_rows {
            spec = spec.with_prefill_chunk(rows);
        }
        if o.ranks.follows() {
            load.ready();
            return spec.follow().map_err(err);
        }
        serve(load, &settings, served, "dfly", &mut spec)?;
    }
    let _ = engine.dismiss();
    Ok(())
}

/// Prefix mark host budget in bytes, or zero when unset.
pub(super) fn prefix_marks(o: &Options) -> usize {
    o.given
        .get("--prefix-marks")
        .and_then(|v| v.last())
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(0)
        .saturating_mul(1 << 20)
}

/// Checks that `--prefix-marks` has reuse and dense one-rank state.
pub(super) fn check_mtp_marks(
    o: &Options,
    engine: &mut Engine,
    drafter: &mut MtpDrafter,
) -> Result<(), String> {
    let reuse = o.given.contains_key("--reuse-prefix");
    if prefix_marks(o) > 0 && !(reuse && engine.marks_fit() && drafter.marks_fit()) {
        return Err("--prefix-marks needs --reuse-prefix and dense one-rank state".into());
    }
    Ok(())
}

fn batch_options<'a>(load: &Load, mut batch: BatchMtp<'a>) -> BatchMtp<'a> {
    if let Some(rows) = load.options.max_batch_rows {
        batch = batch.with_prefill_chunk(rows);
    }
    if load.on("--reuse-prefix") {
        batch.reuse();
    }
    let marks = prefix_marks(load.options);
    if marks > 0 {
        batch.mark_prefixes(marks);
    }
    batch
}

struct Kept<'a> {
    graph: Graph,
    weights: Weights,
    ple: Option<PleConfig>,
    recipe: Recipe,
    draft_recipe: Recipe,
    draft_custom: bool,
    mtp_kv: Option<KvConfig>,
    reserved: DraftAllowance,
    layer: &'a Layer,
}

fn mtp_batch<'a>(
    load: &Load,
    engine: &'a mut Engine,
    drafter: &'a mut MtpDrafter,
    cap: usize,
    sl: &SpecLen,
) -> Result<BatchMtp<'a>, String> {
    let knob = engine.knob_reader();
    let batch = BatchMtp::new(engine, drafter, cap)
        .map_err(|e| e.to_string())?
        .with_spec_len(sl.clone())
        .with_knobs(knob);
    Ok(batch_options(load, batch))
}

fn mtp_solo<'a>(
    o: &Options,
    engine: &'a mut Engine,
    drafter: &'a mut MtpDrafter,
    depth: usize,
    sl: &SpecLen,
) -> Result<MtpSpeculate<'a>, String> {
    let knob = engine.knob_reader();
    let mut spec = MtpSpeculate::new(engine, drafter, depth)
        .map_err(|e| e.to_string())?
        .with_spec_len(sl.clone())
        .with_knobs(knob);
    if let Some(rows) = o.max_batch_rows {
        spec = spec.with_prefill_chunk(rows);
    }
    Ok(spec)
}

fn serve_mtp(
    load: &Load,
    settings: &Settings,
    (mut engine, mut drafter): (Engine, MtpDrafter),
    (served, tuner): (Served, Option<Arc<Tuner>>),
    (depth, max_mtp): (usize, usize),
    mut kept: Option<Kept<'_>>,
) -> Result<(), String> {
    let (o, batched) = (
        load.options,
        load.options.slots > 1 || prefix_marks(load.options) > 0,
    );
    let cap = if batched {
        load.count("--spec-len", depth).min(depth)
    } else {
        depth
    };
    let cost = if engine.device().contains("metal") {
        CostModel::mtp_metal()
    } else {
        CostModel::mtp()
    };
    // Batched rounds pick depth from round times instead.
    let sl = fine_conf(spec_len(
        load,
        cap,
        cost,
        true,
        o.slots == 1 && mtp_auto(load),
    ));
    if o.ranks.follows() {
        load.ready();
        let followed = match batched {
            true => mtp_batch(load, &mut engine, &mut drafter, cap, &sl)?.follow(),
            false => mtp_solo(o, &mut engine, &mut drafter, depth, &sl)?.follow(),
        };
        return followed.map_err(|e| e.to_string());
    }
    let _abort = tuner.as_deref().map(Tuner::guard);
    let mut jobs = served.queue(load);
    loop {
        let asked = match batched {
            true => {
                let mut b = mtp_batch(load, &mut engine, &mut drafter, cap, &sl)?;
                drive_tuned(&mut b, &mut jobs, tuner.as_deref())?
            }
            false => {
                let mut s = mtp_solo(o, &mut engine, &mut drafter, depth, &sl)?;
                serve_tuned(
                    settings,
                    &mut jobs,
                    tuner.as_deref(),
                    ("mtp", o.ranks.alone()),
                    &mut s,
                )?
            }
        };
        let (Some(asked), Some(tuner), Some(kept)) = (asked, &tuner, &mut kept) else {
            break;
        };
        let (start, reset) = (Instant::now(), asked.draft_reset);
        if asked.live {
            engine.set_knobs(&asked.recipe.shape);
            tuner.loaded_live(&asked.recipe, start.elapsed().as_secs_f64());
            kept.recipe = asked.recipe;
            continue;
        }
        let plan = reload_plan(
            asked.recipe != kept.recipe,
            only_live_spec(&kept.recipe, &asked.recipe),
            asked.draft.is_some(),
        );
        let (mut opt_drafter, mut rollback_err) = (Some(drafter), None);
        if !asked.force
            && matches!(plan, ReloadPlan::DraftOnly | ReloadPlan::DraftThenLive)
            && let Some(next_draft) = &asked.draft
        {
            drop(opt_drafter.take());
            let swap = try_draft_swap(
                (&kept.draft_recipe, next_draft),
                (settings, o.max_batch_rows, kept.reserved),
                |r| {
                    let d = open_mtp_at(o, None, kept.layer, r, settings)?;
                    if prefix_marks(o) > 0 && !d.marks_fit() {
                        return Err("--prefix-marks needs dense one-rank state".into());
                    }
                    Ok(d)
                },
                (MtpDrafter::attic_bytes, |d: &MtpDrafter, pre| {
                    d.peak_bytes(depth, pre)
                }),
                |d| {
                    if let Some(cfg) = &kept.mtp_kv {
                        attach_mtp_kv(&engine, d, cfg)?;
                    }
                    warm_mtp(o, d, max_mtp)
                },
            )?;
            match swap {
                DraftSwap::Kept(d, d_now, err) => {
                    (drafter, kept.draft_recipe) = (d, *d_now);
                    if err.is_none() {
                        kept.draft_custom = !reset;
                    }
                    tuner.mark_draft(kept.draft_custom);
                    let applied_target = err.is_none() && plan == ReloadPlan::DraftThenLive;
                    if applied_target {
                        engine.set_knobs(&asked.recipe.shape);
                        kept.recipe = asked.recipe;
                    }
                    let target_arg = applied_target.then_some((&engine, &kept.recipe));
                    let draft_arg =
                        Some((Probe::for_draft(drafter.probe_parts()), &kept.draft_recipe));
                    tuner.loaded_pair(target_arg, draft_arg, start.elapsed().as_secs_f64(), err);
                    continue;
                }
                DraftSwap::Rebudget(orig_err) => rollback_err = orig_err,
            }
        }
        let parked_profile: Option<tessera_engine::ParkedProfile> =
            engine.park_profile().map_err(|e| e.to_string())?;
        let mut saved = engine.take_host_kv();
        drop((engine, opt_drafter));
        let explicit_draft = asked.draft.as_ref();
        let rebuilt = rebudget_pair(
            (&kept.recipe, asked.recipe),
            (&kept.draft_recipe, explicit_draft, kept.draft_custom),
            rollback_err,
            |r, dr| {
                let parts = (&kept.graph, &kept.weights, kept.ple.as_ref());
                let mut drafter = open_mtp_at(o, None, kept.layer, dr, settings)?;
                let (mut engine, reserved) = tessera_engine::open_target_with_reserve(
                    settings,
                    o.max_batch_rows,
                    |pre| drafter.peak_bytes(depth, pre),
                    drafter.held_bytes(),
                    drafter.attic_bytes(),
                    |tset| open_engine(o, None, parts, r, tset, None),
                )?;
                let mtp_kv = engine.with_host_kv(&mut saved, |e| {
                    ready_mtp_kv(o, settings, e, &mut drafter, &Progress::default())
                })?;
                check_mtp_marks(o, &mut engine, &mut drafter)?;
                warm_mtp(o, &mut drafter, max_mtp)?;
                Ok((engine, drafter, mtp_kv, reserved))
            },
        )?;
        let (now, dr, mtp_kv, reserved, err);
        (engine, drafter, mtp_kv, now, dr, reserved, err) = (
            rebuilt.engine,
            rebuilt.drafter,
            rebuilt.extra,
            rebuilt.recipe,
            rebuilt.draft_recipe,
            rebuilt.reserved,
            rebuilt.err,
        );
        (kept.recipe, kept.draft_recipe, kept.mtp_kv, kept.reserved) = (now, dr, mtp_kv, reserved);
        if err.is_none() && explicit_draft.is_some() {
            kept.draft_custom = !reset;
        }
        tuner.mark_draft(kept.draft_custom);
        let draft_arg = Some((Probe::for_draft(drafter.probe_parts()), &kept.draft_recipe));
        tuner.loaded_pair(
            Some((&engine, &kept.recipe)),
            draft_arg,
            start.elapsed().as_secs_f64(),
            err,
        );
        tuner.attach(&mut engine);
        if let Some(parked) = parked_profile {
            engine.resume_profile(parked);
        }
    }
    let _ = engine.dismiss();
    Ok(())
}

/// Warms MTP drafter plans up to `max_rows` at startup.
fn warm_mtp(o: &Options, mtp: &mut MtpDrafter, max_rows: usize) -> Result<(), String> {
    if o.warm || tessera_engine::check::active() {
        phase(&o.progress, "warm mtp", |_| {
            mtp.warm(max_rows).map_err(|e| e.to_string())
        })?;
    }
    Ok(())
}

/// Attaches agreed target and companion MTP KV stores across ranks.
pub(super) fn ready_mtp_kv(
    o: &Options,
    settings: &Settings,
    engine: &mut Engine,
    drafter: &mut MtpDrafter,
    p: &Progress,
) -> Result<Option<KvConfig>, String> {
    let cfg = kv_ready_with((o, p), resolve_kv(o, settings, engine), engine)?;
    ready_mtp_peer(o, engine, drafter, cfg, p)
}

/// Attaches companion MTP KV and agrees on the verdict.
pub(super) fn ready_mtp_peer(
    o: &Options,
    engine: &mut Engine,
    drafter: &mut MtpDrafter,
    cfg: Option<KvConfig>,
    p: &Progress,
) -> Result<Option<KvConfig>, String> {
    let mtp_cfg = cfg.filter(|_| o.slots > 1 && engine.host_tier_info().is_none());
    let want = u8::from(mtp_cfg.is_some());
    let said = engine.exchange(&[want]).map_err(|e| e.to_string())?;
    let wants: Vec<u8> = said
        .iter()
        .map(|m| m.first().copied().unwrap_or(0))
        .collect();
    if !wants.iter().all(|&w| w == want) {
        return Err(format!("mtp kv store: ranks differ, active {wants:?}"));
    }
    if let Some(cfg) = &mtp_cfg {
        let attached = attach_mtp_kv(engine, drafter, cfg);
        agree_verdict(engine, &attached)?;
        ready_ranks(o, engine, p)?;
        attached?;
    }
    Ok(mtp_cfg)
}

/// Attaches a companion KV store to the MTP drafter.
fn attach_mtp_kv(engine: &Engine, drafter: &mut MtpDrafter, cfg: &KvConfig) -> Result<(), String> {
    use tessera_engine::kv::StoreKind::{Ram, Remote, Ssd};
    if engine.host_tier_info().is_some() {
        return Ok(());
    }
    let mut cfg = cfg.clone();
    for tier in &mut cfg.tiers {
        match &mut tier.store {
            Ssd { path, bytes, .. } => {
                path.push("mtp");
                *bytes = (*bytes / 16).max(256 << 20);
            }
            Ram { bytes } => *bytes = (*bytes / 16).max(64 << 20),
            Remote { .. } => {}
        }
    }
    drafter
        .set_kv_store(&cfg)
        .map_err(|e| format!("mtp kv store: {e}"))
}

/// Whether `--mtp auto` is given.
fn mtp_auto(load: &Load) -> bool {
    load.given("--mtp") == Some("auto")
}

/// The `--mtp` depth cap. `auto` uses the draft limit.
fn mtp_depth(load: &Load) -> usize {
    match mtp_auto(load) {
        true => SpecLen::MAX_K,
        false => load.count("--mtp", 1),
    }
}

pub(super) fn open(load: &Load, settings: Settings) -> Result<(), String> {
    let (o, depth) = (load.options, mtp_depth(load));
    if let Some(b) = built_in(o)? {
        if mtp_auto(load) && !b.auto_ok {
            return Err(format!(
                "--mtp auto needs a native MTP layer. Give a depth for {}.",
                b.name
            ));
        }
        let cap = (!mtp_auto(load)).then_some(depth);
        return (b.open)(load, settings, cap);
    }
    super::reject_draft_head(o, "native MTP drafter is headless")?;
    let b = begin(load, &settings, (false, true))?;
    let (target_links, draft_links) = split_links(b.links);
    let at = [o.slots as u64, o.max_model_len as u64];
    let config = config_with_vision(o, &settings);
    let pair = phase(&o.progress, "read model", |_| {
        tessera_bundle::mtp::load(&o.model, (at, b.steps), &b.rules, &config, b.manifest)
            .map_err(|e| e.to_string())
    })?;
    let (layer, target) = Layer::split(pair);
    let (mut drafter, draft_recipe) = open_mtp(o, draft_links, &layer, &settings)?;
    let s = &settings;
    let (v, held) = (o.slots.saturating_mul(depth + 1), drafter.held_bytes());
    let res = (v, held, drafter.attic_bytes(), |pre| {
        drafter.peak_bytes(depth, pre)
    });
    let (mut engine, mut target, recipe, reserved) =
        open_target(load, target_links, target, s, &Knobs::default(), res, None)?;
    let mtp_kv = ready_mtp_kv(o, &settings, &mut engine, &mut drafter, &o.progress)?;
    check_mtp_marks(o, &mut engine, &mut drafter)?;
    let secs = b.start.elapsed().as_secs_f64();
    let (dev, lyr, slots) = (engine.device(), layer.layer, o.slots);
    note!(
        o.progress,
        "{dev}: loaded target + mtp (layer {lyr}, depth {depth}, slots {slots}) in {secs:.1} s"
    );
    let own = own_rows(&recipe, &settings);
    let max_mtp = (slots * (depth + 1)).min(own);
    let max_decode = warm_spec_cap(o, &engine, depth, own);
    check_lowering(o, &mut engine, Some(max_decode))?;
    warm_mtp(o, &mut drafter, max_mtp)?;
    let (batched, tuned) = (
        slots > 1 || prefix_marks(o) > 0,
        load.on("--tune") && !o.ranks.follows(),
    );
    let graph = tuned.then(|| target.graph.clone());
    let draft_init = tuned.then(|| (Probe::for_draft(drafter.probe_parts()), &draft_recipe));
    let draft_custom = o.draft_lower.is_some() || !o.draft_shapes.is_empty();
    let kept = (tuned && o.ranks.alone()).then(|| Kept {
        graph: target.graph.clone(),
        weights: std::mem::replace(&mut target.weights, Weights::Held(Vec::new())),
        ple: target.ple.clone(),
        recipe: recipe.clone(),
        draft_recipe: draft_recipe.clone(),
        draft_custom,
        mtp_kv,
        reserved,
        layer: &layer,
    });
    let generate = front(load, b.mode, &engine, target, &settings)?;
    let at = graph.as_ref().map(|g| (g, &recipe));
    let reload = Some(ReloadMode::SpecFull);
    let recall = crate::recall::open(load, &settings)?;
    let (served, live) = Served::new(load, generate, &mut engine, at, draft_init, batched, reload);
    let served = (served.with_recall(recall), live);
    if let Some(t) = served.0.tuner() {
        t.mark_draft(draft_custom);
        t.set_draft_k(load.count("--spec-len", depth).min(depth));
    }
    serve_mtp(load, s, (engine, drafter), served, (depth, max_mtp), kept)
}

super::serve_entry!("generate" given ["--draft", "--mtp"] {
    flags: &[],
    open: open_dual,
});

/// Shares `links`'s sums and grid across target and both drafters.
fn split_dual(links: Option<Links>) -> (Option<Links>, Option<DraftLinks>, Option<DraftLinks>) {
    let Some(([sums, control], grids, link)) = links else {
        return (None, None, None);
    };
    let [target_sums, dflash_sums, mtp_sums] = Drafter::share_transports(sums);
    let (target_grids, dflash_grid, mtp_grid) = match grids {
        Grids::Sums(grid) => {
            let [g0, g1, g2] = Drafter::share_sums(grid);
            (Grids::Sums(g0), Some(g1), Some(g2))
        }
        other => (other, None, None),
    };
    (
        Some(([target_sums, control], target_grids, link)),
        Some((dflash_sums, dflash_grid, link)),
        Some((mtp_sums, mtp_grid, link)),
    )
}

fn open_dual(load: &Load, settings: Settings) -> Result<(), String> {
    let (o, depth) = (load.options, mtp_depth(load));
    let draft_dir = super::draft::draft_path(load.given("--draft"), &o.model);
    let b = begin(load, &settings, (o.slots > 1, false))?;
    let (target_links, dflash_links, mtp_links) = split_dual(b.links);
    let at_batch = [o.slots as u64, o.max_model_len as u64];
    let mut config = config_with_vision(o, &settings);
    if let Some(q) = load.given("--draft-quant") {
        config.set("draft/config.json", "draft_quant", q.into());
    }
    let (mut drafter, dflash_block, mut taps, spec_defaults) = {
        let p = [&o.model, draft_dir];
        let pair = phase(&o.progress, "read dflash", |_| {
            tessera_bundle::dflash::load(p, (at_batch, b.steps), &b.rules, &config, b.manifest)
                .map_err(|e| e.to_string())
        })?;
        if let Some(vocab) = pair.target_vocab.clone() {
            config.set_target_vocab(vocab);
        }
        open_drafter(o, dflash_links, pair, &settings)?
    };
    let (mut mtp, mtp_layer) = {
        let pair = phase(&o.progress, "read mtp", |_| {
            tessera_bundle::mtp::load(&o.model, (at_batch, b.steps), &b.rules, &config, b.manifest)
                .map_err(|e| e.to_string())
        })?;
        let (layer, _) = Layer::split(pair);
        (open_mtp(o, mtp_links, &layer, &settings)?.0, layer.layer)
    };
    taps.push(mtp_layer + 1);
    let combined = phase(&o.progress, "read model", |_| {
        let a = (at_batch, &b.rules, b.steps, &config, b.manifest);
        tessera_bundle::load_tapped(&o.model, a.0, a.1, a.2, a.3, a.4, &taps)
            .map_err(|e| e.to_string())
    })?;
    let dk = drafter.draft_k();
    let max_k = load.count("--spec-len", dk).min(dk).max(depth);
    let (v, solo) = (
        o.slots * (max_k + 1),
        (o.slots == 1).then_some(o.max_model_len),
    );
    let held = drafter.held_bytes().saturating_add(mtp.held_bytes());
    let attic = drafter.attic_bytes().saturating_add(mtp.attic_bytes());
    let peak = |pre| {
        let cap = solo.or(pre);
        drafter
            .peak_bytes(cap.map(|c| c.max(v)))
            .saturating_add(mtp.peak_bytes(max_k, cap))
    };
    let (mut engine, target, recipe, _) = open_target(
        load,
        target_links,
        combined,
        &settings,
        &spec_defaults,
        (v, held, attic, peak),
        None,
    )?;
    let _ = ready_mtp_kv(o, &settings, &mut engine, &mut mtp, &o.progress)?;
    let seconds = b.start.elapsed().as_secs_f64();
    note!(
        o.progress,
        "{}: loaded target + dflash (block {dflash_block}) + mtp (layer {mtp_layer}, depth {depth}, slots {}) in {seconds:.1} s",
        engine.device(),
        o.slots,
    );
    let own = own_rows(&recipe, &settings);
    let max_mtp = (o.slots * (drafter.draft_k() + 1)).min(own);
    let max_decode = warm_spec_cap(o, &engine, drafter.draft_k(), own);
    check_lowering(o, &mut engine, Some(max_decode))?;
    super::draft::warm_drafter(o, &engine, &mut drafter)?;
    warm_mtp(o, &mut mtp, max_mtp)?;
    let batched = o.slots > 1;
    let (served, _) = serving(
        load,
        b.mode,
        &mut engine,
        (target, &recipe),
        None,
        &settings,
        (batched, None),
    )?;
    let exp = load.on("--spec-len");
    let batch_auto = auto_batch_adaptive(o.slots, exp, engine.moe_shape());
    let d_auto = auto_dflash_adaptive(o.slots, exp, engine.moe_shape(), drafter.has_conf());
    let d_k = drafter.draft_k();
    let d_sl = fine_conf(spec_len(load, d_k, CostModel::dual_dflash(), false, d_auto));
    let m_auto = batch_auto || mtp_auto(load);
    let m_sl = fine_conf(spec_len(load, depth, CostModel::dual_mtp(), true, m_auto));
    let selector = DualSelector::new(d_sl, m_sl)
        .with_mode_tokens(mode_tokens(&served.generate))
        .with_knobs(engine.knob_reader());
    if batched {
        let knob = engine.knob_reader();
        let batch = BatchMtp::new_dual(&mut engine, &mut drafter, &mut mtp, depth, selector)
            .map_err(|e| e.to_string())?
            .with_knobs(knob);
        let mut batch = batch_options(load, batch);
        drive_batch(load, &mut batch, served)?;
    } else {
        let mut spec = DualSpeculate::new(&mut engine, &mut drafter, &mut mtp, depth)
            .map_err(|e| e.to_string())?
            .with_selector(selector);
        if let Some(rows) = o.max_batch_rows {
            spec = spec.with_prefill_chunk(rows);
        }
        serve(load, &settings, served, "dual", &mut spec)?;
    }
    let _ = engine.dismiss();
    Ok(())
}
