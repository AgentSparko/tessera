//! Tasks and pipelines the server loads, one file each.

use crate::start::Options;
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tessera_engine::Settings;
use tessera_engine::progress::{Progress, Step, Unit};
use tessera_engine::turns::{Seated, Turns};
use tessera_routes::{Model, Slot};
use tessera_tasks::api::{GenerateImage, Info, SamplingDefaults, Speech, StreamAsr, Tokens};

mod bounded;
pub(crate) mod clef;
pub(crate) mod diarize;
pub(crate) mod draft;
pub(crate) mod embed;
pub(crate) mod generate;
pub(crate) mod klein;
pub(crate) mod live;
pub(crate) mod mtp;
pub(crate) mod priority;
pub(crate) mod speech;
pub(crate) mod sprite;
pub(crate) mod transcribe;
pub(crate) mod tune;
pub(crate) mod video;

#[cfg(test)]
mod draft_test;
#[cfg(test)]
mod generate_test;
pub(crate) mod intake;
#[cfg(test)]
mod intake_test;
#[cfg(test)]
mod priority_test;
#[cfg(test)]
mod reserve_test;

tessera_frontend_registry::registry! {
    /// Every serve task entry, by task and pick.
    pub static SERVE_ENTRIES: ByName<Entry>;
}

/// Source of default sampling parameters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SamplingSource {
    #[default]
    Auto,
    Model,
    Greedy,
}

impl SamplingSource {
    /// Load default sampling values for a checkpoint.
    pub fn read(
        self,
        model: &std::path::Path,
        config: &tessera_bundle::Overrides,
        warn: impl FnOnce(&str),
    ) -> Result<SamplingDefaults, String> {
        const FILE: &str = "generation_config.json";
        if self == Self::Greedy {
            return Ok(SamplingDefaults::default());
        }
        let path = if model.is_file() {
            model.with_file_name(FILE)
        } else {
            model.join(FILE)
        };
        let read = || {
            let Some(file) = config.object(FILE, &path).map_err(|e| e.to_string())? else {
                return match self {
                    Self::Model => Err(format!("missing: write it or set [config.\"{FILE}\"]")),
                    _ => Ok(SamplingDefaults::default()),
                };
            };
            let auto = self == Self::Auto;
            let sample = match (auto, file.get("do_sample")) {
                (true, Some(v)) if !v.is_null() => {
                    Some(v.as_bool().ok_or("do_sample must be a boolean")?)
                }
                _ => None,
            };
            let mut values: SamplingDefaults =
                serde_json::from_value(file).map_err(|e| e.to_string())?;
            values
                .resolve(None, None, None, None, None, None)
                .map_err(|(why, _)| why)?;
            if sample == Some(false) {
                values.temperature = Some(0.0);
                values.think_temperature = None;
            } else if !auto || sample == Some(true) || values != SamplingDefaults::default() {
                values.temperature.get_or_insert(1.0);
            }
            Ok(values)
        };
        match read() {
            Err(e) if self == Self::Auto => {
                warn(&format!(
                    "{}: {e}; using greedy sampling defaults",
                    path.display()
                ));
                Ok(SamplingDefaults::default())
            }
            result => result.map_err(|e| format!("{}: {e}", path.display())),
        }
    }
}

/// Registers a serve task entry by its task and pick.
macro_rules! serve_entry {
    ($task:literal { $($body:tt)* }) => {
        $crate::task::serve_entry!(@entry $task, $task, Plain, $($body)*);
    };
    ($task:literal given [$($flag:literal),+] { $($body:tt)* }) => {
        $crate::task::serve_entry!(
            @entry concat!($task $(, " ", $flag)+), $task, Given(&[$($flag),+]), $($body)*
        );
    };
    ($task:literal class $class:literal { $($body:tt)* }) => {
        $crate::task::serve_entry!(
            @entry concat!($task, " class ", $class), $task, Class($class), $($body)*
        );
    };
    (@entry $key:expr, $task:literal, $pick:ident $(($($arg:tt)*))?, $($body:tt)*) => {
        tessera_frontend_registry::register! {
            [$crate::task::SERVE_ENTRIES]: ByName<$crate::task::Entry>,
            $key => $crate::task::Entry {
                task: $task,
                pick: $crate::task::Pick::$pick $(($($arg)*))?,
                $($body)*
            }
        }
    };
}
pub(crate) use serve_entry;

/// One flag an entry owns.
pub struct Flag {
    pub name: &'static str,
    /// The value's placeholder. Empty for a switch.
    pub value: &'static str,
    /// Whether a value is good.
    pub check: fn(&str) -> bool,
    /// Whether repeating the flag appends values.
    pub repeat: bool,
}

impl Flag {
    /// A flag with no value.
    pub const fn switch(name: &'static str) -> Flag {
        Flag::text(name, "")
    }

    /// A flag with any text as its value.
    pub const fn text(name: &'static str, value: &'static str) -> Flag {
        let check = |_: &str| true;
        Flag {
            name,
            value,
            check,
            repeat: false,
        }
    }

    /// A flag whose value is a count.
    pub const fn count(name: &'static str, value: &'static str) -> Flag {
        let check = |v: &str| v.parse::<usize>().is_ok();
        Flag {
            check,
            ..Flag::text(name, value)
        }
    }

    /// The usage text for this flag.
    pub fn usage(&self) -> String {
        let base = match self.value {
            "" => format!("[{}]", self.name),
            value => format!("[{} {value}]", self.name),
        };
        if self.repeat {
            format!("{base}...")
        } else {
            base
        }
    }
}

/// When an entry runs among those of its task.
#[derive(Clone, Copy)]
pub enum Pick {
    /// Unless a `Given` entry runs.
    Plain,
    /// When all its flags are given. Most flags wins.
    Given(&'static [&'static str]),
    /// When the model's `_class_name` is this.
    Class(&'static str),
}

/// A task, or one way to run it.
pub struct Entry {
    /// The `--task` value.
    pub task: &'static str,
    pub pick: Pick,
    pub flags: &'static [Flag],
    /// Fills the slot, then serves until the process ends.
    pub open: fn(&Load, Settings) -> Result<(), String>,
}

/// The options, model name and slot an entry loads into.
pub struct Load<'a> {
    pub options: &'a Options,
    pub info: Info,
    pub slot: &'a Slot,
    /// When the load began.
    pub started: Instant,
    /// The load's step, done when the slot fills.
    pub step: Mutex<Option<Step>>,
    /// Counts requests that ask for a profile, under `TESSERA_PROFILE=dynamic`.
    pub asks: Option<tessera_engine::Asks>,
    /// Where models take turns on the device.
    pub turns: &'a Arc<Turns>,
    /// Values for sampling knobs a request leaves unset.
    pub sampling: SamplingDefaults,
    /// Input, then speech, then text.
    pub priority: Option<priority::Gates>,
    /// Models that `fill` adds to the filled model.
    pub beside: Mutex<Beside>,
}

/// Models a task loads first, for `fill` to attach.
#[derive(Default)]
pub struct Beside {
    pub asr: Option<Arc<dyn StreamAsr>>,
    pub speech: Option<Arc<dyn Speech>>,
}

/// Runs `f` inside one progress step and finishes on `Ok`.
pub(super) fn phase<T>(
    progress: &Progress,
    name: impl Into<Arc<str>>,
    f: impl FnOnce(&Progress) -> Result<T, String>,
) -> Result<T, String> {
    let step = progress.step(name, Unit::Items, None);
    let out = f(&step.progress())?;
    step.finish();
    Ok(out)
}

/// Formats the stderr ready line for one loaded model.
pub(crate) fn ready_line(name: &str, follower: Option<u32>, seconds: f64) -> String {
    match follower {
        Some(rank) => format!("rank {rank}: ready {name} in {seconds:.1} s"),
        None => format!("ready: {name} in {seconds:.1} s"),
    }
}

impl<'a> Load<'a> {
    /// Builds a `Load` starting the boot timer now.
    pub fn new(
        options: &'a Options,
        info: Info,
        slot: &'a Slot,
        step: Step,
        asks: Option<tessera_engine::Asks>,
        turns: &'a Arc<Turns>,
    ) -> Self {
        Self {
            options,
            info,
            slot,
            started: Instant::now(),
            step: Mutex::new(Some(step)),
            asks,
            turns,
            sampling: SamplingDefaults::default(),
            beside: Mutex::default(),
            priority: options
                .given
                .contains_key("--asr-priority")
                .then(Default::default),
        }
    }

    /// The value of a flag an entry owns.
    pub fn given(&self, flag: &str) -> Option<&str> {
        self.options
            .given
            .get(flag)
            .and_then(|v| v.last())
            .map(String::as_str)
    }

    /// Whether a switch is given.
    pub fn on(&self, flag: &str) -> bool {
        self.given(flag).is_some()
    }

    /// A count flag's value, else `default`.
    pub fn count(&self, flag: &str, default: usize) -> usize {
        let value = self.given(flag).and_then(|v| v.parse().ok());
        value.unwrap_or(default)
    }

    /// A seat for this model, sized by its files.
    pub fn seat(&self) -> Seated {
        let bytes = match std::fs::metadata(&self.options.model) {
            Ok(m) if m.is_file() => m.len(),
            _ => {
                let files = std::fs::read_dir(&self.options.model).into_iter().flatten();
                let sizes = files.filter_map(|f| f.ok()?.metadata().ok());
                sizes.filter(|m| m.is_file()).map(|m| m.len()).sum()
            }
        };
        (self.turns).seat(&self.info.name, self.options.priority, bytes)
    }

    /// Finishes the load step and logs total boot time.
    pub fn ready(&self) {
        if let Some(step) = self.step.lock().ok().and_then(|mut s| s.take()) {
            step.finish();
            if !tessera_engine::sizer::counting() {
                let follower = self
                    .options
                    .ranks
                    .follows()
                    .then(|| self.options.ranks.rank());
                if follower.is_some() {
                    self.options.ranks.mark_serving();
                }
                let seconds = self.started.elapsed().as_secs_f64();
                tessera_tasks::api::watch::ready(&self.info.name, seconds);
                let line = ready_line(&self.info.name, follower, seconds);
                self.options.progress.note(&line);
            }
        }
    }

    /// Fills the slot. Traits `with` leaves empty answer 404.
    pub fn fill(&self, tokens: Arc<dyn Tokens>, with: impl FnOnce(&mut Model)) {
        let beside = std::mem::take(&mut *self.beside.lock().expect("the beside lock"));
        let mut model = Model {
            default_effort: self.options.default_effort.clone(),
            default_thinking_budget: self.options.default_thinking_budget,
            default_sampling: self.sampling,
            slots: Some(self.options.slots),
            kv_cache_tokens: self.options.kv_cache_tokens,
            speech: beside.speech,
            stream_asr: beside.asr,
            strict: self.options.strict,
            asks: self.asks.clone(),
            knobs: self.options.knobs(),
            ..Model::new(self.info.clone(), tokens)
        };
        with(&mut model);
        if let Some(gates) = &self.priority {
            let asr = model.stream_asr.take();
            model.stream_asr = asr.map(|asr| priority::Prioritized::wrap(asr, gates.input.clone()));
        }
        let _ = self.slot.set(model);
        self.ready();
    }

    /// Fills the slot with one image model.
    pub fn picture<P: GenerateImage + Tokens + 'static>(&self, p: P) {
        let p = Arc::new(p);
        self.fill(p.clone(), |m| m.image = Some(p));
    }
}

/// Registered entries in deterministic usage order.
pub fn sorted() -> Vec<&'static Entry> {
    let mut out: Vec<&'static Entry> = SERVE_ENTRIES.iter().map(|e| &e.value).collect();
    out.sort_by_key(|e| {
        let pick = match e.pick {
            Pick::Plain => (0, ""),
            Pick::Given(flags) => (1, flags.first().copied().unwrap_or("")),
            Pick::Class(class) => (2, class),
        };
        (e.task != "generate", e.task, pick)
    });
    out
}

/// Appends unique items by key while preserving order.
fn unique<T>(items: impl IntoIterator<Item = T>, key: impl Fn(&T) -> &'static str) -> Vec<T> {
    let mut out = Vec::new();
    for item in items {
        if !out.iter().any(|x| key(x) == key(&item)) {
            out.push(item);
        }
    }
    out
}

/// The task names, in order, once each.
pub fn names() -> Vec<&'static str> {
    unique(sorted().into_iter().map(|e| e.task), |t| t)
}

/// The flag `name` that some entry owns.
pub fn owned(name: &str) -> Option<&'static Flag> {
    sorted()
        .into_iter()
        .flat_map(|e| e.flags)
        .find(|f| f.name == name)
}

/// The flags of `task`'s entries.
pub fn flags_of(task: &str) -> Vec<&'static Flag> {
    let flags = sorted()
        .into_iter()
        .filter(|e| e.task == task)
        .flat_map(|e| e.flags);
    unique(flags, |f| f.name)
}

/// Usage text for `--task` and every owned flag.
pub(crate) fn usage() -> String {
    let mut out = format!("[--task {}]", names().join("|"));
    for flag in unique(sorted().into_iter().flat_map(|e| e.flags), |f| f.name) {
        out += " ";
        out += &flag.usage();
    }
    out
}

/// Registered `/v1/` routes for `task`.
fn endpoints_of(task: &str) -> Vec<&'static str> {
    let workload = match task {
        "generate" => "llm",
        other => other,
    };
    let mut paths: Vec<&'static str> = tessera_routes::ROUTES
        .iter()
        .filter(|r| {
            r.workload == Some(workload) && r.path.starts_with("/v1/") && !r.path.ends_with('/')
        })
        .map(|r| r.path)
        .collect();
    paths.sort_unstable();
    paths.dedup();
    paths
}

/// Appends `items` wrapped at 88 columns with `indent`.
fn wrap_items(out: &mut String, indent: &str, items: &[String]) {
    let mut line = String::new();
    for item in items {
        if !line.is_empty() && indent.len() + line.len() + 1 + item.len() > 88 {
            out.push_str(indent);
            out.push_str(&line);
            out.push('\n');
            line.clear();
        }
        if !line.is_empty() {
            line.push(' ');
        }
        line.push_str(item);
    }
    if !line.is_empty() {
        out.push_str(indent);
        out.push_str(&line);
        out.push('\n');
    }
}

/// Grouped help text for `serve`, organized by endpoint.
pub(crate) fn help() -> String {
    use crate::start::{ENGINE_FLAGS, GENERATE_FLAGS, SERVER_FLAGS};
    let mut out = String::from(
        "usage: serve [flags]\n\nStart or run a model as an OpenAI-compatible server.\n",
    );
    let mut server: Vec<String> = SERVER_FLAGS.iter().map(|s| (*s).into()).collect();
    server.push(format!("[--task {}]", names().join("|")));
    out.push_str("\nserver:\n");
    wrap_items(&mut out, "  ", &server);

    let engine: Vec<String> = ENGINE_FLAGS.iter().map(|s| (*s).into()).collect();
    out.push_str("\nmodel & engine:\n");
    wrap_items(&mut out, "  ", &engine);

    out.push_str("\ndistributed:\n  ");
    out.push_str(crate::ranks::FLAGS);
    out.push('\n');

    out.push_str("\nendpoint flags:\n");
    for task in names() {
        let mut items: Vec<String> = Vec::new();
        if task == "generate" {
            items.extend(GENERATE_FLAGS.iter().map(|s| (*s).into()));
        }
        for flag in flags_of(task) {
            items.push(flag.usage());
        }
        if items.is_empty() {
            continue;
        }
        let routes = endpoints_of(task);
        if routes.is_empty() {
            out.push_str(&format!("\n  --task {task}:\n"));
        } else {
            out.push_str(&format!("\n  {} (--task {task}):\n", routes.join(", ")));
        }
        wrap_items(&mut out, "    ", &items);
    }
    out.push_str("\nserve reads model sampling defaults when available; use --sampling-defaults greedy for deterministic evaluation.\n");
    out
}

/// The pipeline class: the recipe's, else the model index's.
fn class(options: &Options) -> Result<String, String> {
    let files = ["model_index.json", "modular_model_index.json"];
    let held = |file: &&str| options.model.join(file).is_file();
    let file = files.into_iter().find(held).unwrap_or(files[0]);
    let path = options.model.join(file);
    let path = path.is_file().then_some(path.as_path());
    let class = (options.config).read(file, path, |k| k.need::<String>(&["_class_name"]));
    let task = options.task;
    class.map_err(|e| format!("--task {task} needs a class in {file} or the recipe:\n{e}"))
}

/// The entry the options pick.
pub(crate) fn pick(options: &Options) -> Result<&'static Entry, String> {
    let mut plain = None;
    let mut given: Option<(&[&str], &'static Entry)> = None;
    let mut tie = None;
    let mut classes = Vec::new();
    for entry in sorted().into_iter().filter(|e| e.task == options.task) {
        match (entry.pick, given) {
            (Pick::Given(flags), _) if !flags.iter().all(|f| options.given.contains_key(f)) => {}
            (Pick::Given(flags), Some((best, _))) if best.len() > flags.len() => {}
            (Pick::Given(flags), Some((best, _))) if best.len() == flags.len() => {
                tie = Some((best[0], flags[0]));
            }
            (Pick::Given(flags), _) => {
                given = Some((flags, entry));
                tie = None;
            }
            (Pick::Plain, _) => plain = Some(entry),
            (Pick::Class(class), _) => classes.push((class, entry)),
        }
    }
    if let Some((first, flag)) = tie {
        return Err(format!("{flag} cannot combine with {first}"));
    }
    if let Some((_, entry)) = given {
        return Ok(entry);
    }
    if let Some(entry) = plain {
        return Ok(entry);
    }
    let class = class(options)?;
    if let Some((_, entry)) = classes.iter().find(|(c, _)| *c == class) {
        return Ok(entry);
    }
    let runs: Vec<&str> = classes.iter().map(|(c, _)| *c).collect();
    let task = options.task;
    let runs = runs.join(", ");
    Err(format!(
        "{class} is not a --task {task} pipeline. This server runs: {runs}"
    ))
}

pub(crate) use generate::lowering;
#[cfg(test)]
pub(crate) use generate::{spec_warm_rows, warm_prefill_rows};

/// Distinct decode row buckets to warm at boot.
#[cfg(test)]
pub(crate) fn warm_rows(slots: usize, extra_rows: Option<usize>) -> Vec<usize> {
    warm_rows_with(slots, extra_rows, tessera_engine::row_bucket)
}

pub(super) fn warm_rows_with(
    slots: usize,
    extra: Option<usize>,
    f: impl Fn(usize) -> usize,
) -> Vec<usize> {
    let mut rows = vec![1];
    let mut push = |b| {
        if !rows.contains(&b) {
            rows.push(b);
        }
    };
    let mut n = 2usize;
    while n < slots {
        push(f(n));
        n = n.saturating_mul(2);
    }
    if slots > 1 {
        push(f(slots));
    }
    if let Some(cap) = extra.filter(|&r| r > 1).map(&f) {
        let mut r = 2usize;
        while r <= cap {
            let b = f(r);
            push(b);
            r = b.saturating_add(1);
        }
    }
    rows
}

/// Lowering choices and diagnostics for forward-only tasks.
pub(super) fn forward_lower(load: &Load) -> tessera_images::flow::Lower {
    let o = load.options;
    tessera_images::flow::Lower {
        recipe: o.lowering(Some(tessera_engine::Pins::default())),
        manifest: o.manifest().map(str::to_string),
        explain: o.explain_lowering,
        require_fast: o.require_fast_path,
    }
}

/// Validates task-specific flag rules before opening an entry.
pub(crate) fn hooks(options: &Options, entry: &Entry) -> Result<(), String> {
    let takes = entry.flags.iter().any(|f| f.name == "--script");
    if options.given.contains_key("--script") && !takes {
        return Err(format!(
            "this {} pipeline runs no step scripts: remove --script or the recipe's script key",
            entry.task
        ));
    }
    let has_drafter = matches!(
        entry.pick,
        Pick::Given(flags) if flags.contains(&"--draft") || flags.contains(&"--mtp")
    );
    if !has_drafter {
        reject_draft_head(options, "requires a headed drafter (`--draft` or `--mtp`)")?;
    }
    Ok(())
}

/// Refuses non-native `--draft-head-dtype` without a headed drafter.
pub(super) fn reject_draft_head(options: &Options, why: &str) -> Result<(), String> {
    if let Some(form) = options.config.draft_head().filter(|&f| f != "native") {
        return Err(format!("--draft-head-dtype `{form}` unsupported: {why}"));
    }
    Ok(())
}

/// Builds a drafter recipe, preserving explicit draft head pins.
pub(super) fn headed_draft_recipe(
    o: &Options,
    pins: tessera_engine::Pins,
    base: tessera_engine::Recipe,
) -> tessera_engine::Recipe {
    let head = [tessera_engine::PathSeg::Field("head".into())];
    let want = pins.form(&head);
    let mut recipe = generate::draft_recipe(o, pins, base);
    if o.config.draft_head().is_some() && recipe.pins.form(&head).name() != want.name() {
        recipe.pins = recipe.pins.pin("head", want);
    }
    recipe
}

/// Applies overlays, then repacks target weights for dtype overrides.
pub(super) fn repack_target(
    load: &Load,
    bundle: tessera_bundle::Bundle,
) -> Result<tessera_bundle::Bundle, String> {
    let cfg = load.options.overlay_config()?;
    if !cfg.overlays.is_empty() && !load.options.ranks.follows() {
        tessera_engine::note!(load.options.progress, "overlays: {}", cfg.describe());
    }
    let r = &load.options.ranks;
    let parts = match (r.alone(), r.parts()) {
        (true, _) => tessera_engine::Parts::even(1),
        (false, []) => tessera_engine::Parts::even(r.count()),
        (false, p) => tessera_engine::Parts(p.to_vec()),
    };
    let (wd, hd) = (
        load.given("--weight-dtype"),
        load.options.head_dtype.as_deref(),
    );
    tessera_bundle::prepare_bundle(bundle, cfg.overlays, wd, hd, &parts, r.moe())
        .map_err(|e| e.to_string())
}

/// Appends active serve memory limits to GPU budget errors.
pub(crate) fn enrich_memory_error(options: &Options, err: String) -> String {
    if !err.starts_with("not enough GPU memory") {
        return err;
    }
    let kv_dtype = options.kv_dtype.as_deref().unwrap_or("default");
    let kv_tokens = options.kv_cache_tokens.unwrap_or(options.max_model_len);
    let mut out = format!(
        "{err}\nactive limits: max_model_len={}, kv_cache_tokens={kv_tokens}, \
         kv_dtype={kv_dtype}, slots={} (default budget is ~90% of free VRAM)",
        options.max_model_len, options.slots
    );
    if let Some(kv) = options.kv_cache_tokens
        && kv < options.max_model_len
    {
        out.push_str(&format!(
            "\nnote: --kv-cache-tokens ({kv}) is below --max-model-len ({}), \
             so KV cache stays at {}; lower both to reduce KV memory",
            options.max_model_len, options.max_model_len
        ));
    }
    out
}

/// Result of attempting a draft-only swap before full pair reload.
pub(super) enum DraftSwap<D> {
    Kept(D, Box<tessera_engine::Recipe>, Option<String>),
    Rebudget(Option<String>),
}

/// Reopened target/drafter pair and its installed reserve allowance.
pub(super) struct RebuiltPair<E, D, K> {
    pub(super) engine: E,
    pub(super) drafter: D,
    pub(super) extra: K,
    pub(super) recipe: tessera_engine::Recipe,
    pub(super) draft_recipe: tessera_engine::Recipe,
    pub(super) reserved: tessera_engine::DraftAllowance,
    pub(super) err: Option<String>,
}

/// Reopens a replacement drafter, checking budget before warming it.
pub(super) fn reopen_draft_checked<D>(
    (current, next): (&tessera_engine::Recipe, tessera_engine::Recipe),
    (settings, max_rows, allowance): (&Settings, Option<usize>, tessera_engine::DraftAllowance),
    mut open: impl FnMut(&tessera_engine::Recipe) -> Result<D, String>,
    (attic, peak): (impl Fn(&D) -> u64, impl Fn(&D, Option<usize>) -> u64),
    mut warm: impl FnMut(&mut D) -> Result<(), String>,
) -> Result<(D, tessera_engine::Recipe, Option<String>), String> {
    tune::reopen(current, next, |r| {
        let mut d = open(r)?;
        tessera_engine::check_draft_peak(settings, max_rows, allowance, attic(&d), |p| {
            peak(&d, p)
        })?;
        warm(&mut d)?;
        Ok(d)
    })
}

/// Swaps a DFlash drafter, rejecting before drop if credited.
pub(super) fn swap_dflash_draft<D>(
    drafter: D,
    (current, next): (&tessera_engine::Recipe, tessera_engine::Recipe),
    (settings, max_rows, allowance): (&Settings, Option<usize>, tessera_engine::DraftAllowance),
    open: impl FnMut(&tessera_engine::Recipe) -> Result<D, String>,
    measure: (impl Fn(&D) -> u64, impl Fn(&D, Option<usize>) -> u64),
    warm: impl FnMut(&mut D) -> Result<(), String>,
) -> Result<(D, tessera_engine::Recipe, bool, Option<String>), String> {
    if settings.memory == tessera_engine::Memory::Device && allowance.charge < allowance.peak {
        let msg = "drafter reload requires full restart when target relies on draft attic credit";
        return Ok((drafter, current.clone(), false, Some(msg.into())));
    }
    drop(drafter);
    let (d, now, err) = reopen_draft_checked(
        (current, next),
        (settings, max_rows, allowance),
        open,
        measure,
        warm,
    )?;
    Ok((d, now, true, err))
}

/// Tries a draft-only swap, signaling rebudget if backing is lost.
pub(super) fn try_draft_swap<D>(
    (current, next): (&tessera_engine::Recipe, &tessera_engine::Recipe),
    (settings, max_rows, allowance): (&Settings, Option<usize>, tessera_engine::DraftAllowance),
    mut open: impl FnMut(&tessera_engine::Recipe) -> Result<D, String>,
    (attic, peak): (impl Fn(&D) -> u64, impl Fn(&D, Option<usize>) -> u64),
    mut finish: impl FnMut(&mut D) -> Result<(), String>,
) -> Result<DraftSwap<D>, String> {
    enum TryErr {
        Reserve,
        Other(String),
    }
    let mut attempt = |r: &tessera_engine::Recipe| -> Result<D, TryErr> {
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut d = open(r).map_err(TryErr::Other)?;
            tessera_engine::check_draft_peak(settings, max_rows, allowance, attic(&d), |p| {
                peak(&d, p)
            })
            .map_err(|_| TryErr::Reserve)?;
            finish(&mut d).map_err(TryErr::Other)?;
            Ok(d)
        }));
        match res {
            Ok(inner) => inner,
            Err(p) => Err(TryErr::Other(
                p.downcast_ref::<&str>()
                    .map(|s| (*s).to_string())
                    .or_else(|| p.downcast_ref::<String>().cloned())
                    .unwrap_or_else(|| "panic".into()),
            )),
        }
    };
    match attempt(next) {
        Ok(d) => Ok(DraftSwap::Kept(d, Box::new(next.clone()), None)),
        Err(TryErr::Reserve) => Ok(DraftSwap::Rebudget(None)),
        Err(TryErr::Other(why)) => match attempt(current) {
            Ok(d) => Ok(DraftSwap::Kept(d, Box::new(current.clone()), Some(why))),
            Err(TryErr::Reserve) => Ok(DraftSwap::Rebudget(Some(why))),
            Err(TryErr::Other(rb)) => Err(rb),
        },
    }
}

/// Reopens a target/drafter pair, falling back on error.
pub(super) fn rebudget_pair<E, D, K>(
    (current, next): (&tessera_engine::Recipe, tessera_engine::Recipe),
    (draft_cur, explicit, custom): (
        &tessera_engine::Recipe,
        Option<&tessera_engine::Recipe>,
        bool,
    ),
    rollback_err: Option<String>,
    mut open_pair: impl FnMut(
        &tessera_engine::Recipe,
        &tessera_engine::Recipe,
    ) -> Result<(E, D, K, tessera_engine::DraftAllowance), String>,
) -> Result<RebuiltPair<E, D, K>, String> {
    let mut fallback = rollback_err.is_some();
    let mut open = |r: &tessera_engine::Recipe| {
        let dr = if std::mem::replace(&mut fallback, true) {
            draft_cur.clone()
        } else if let Some(dr) = explicit {
            dr.clone()
        } else if !custom {
            let mut inherited = draft_cur.clone();
            inherited.shape = crate::lower::without_spec(&r.shape);
            inherited
        } else {
            draft_cur.clone()
        };
        let (e, d, k, reserved) = open_pair(r, &dr)?;
        Ok((e, d, dr, k, reserved))
    };
    let ((engine, drafter, draft_recipe, extra, reserved), recipe, err) =
        if let Some(orig) = rollback_err {
            (open(current)?, current.clone(), Some(orig))
        } else {
            tune::reopen(current, next, open)?
        };
    Ok(RebuiltPair {
        engine,
        drafter,
        extra,
        recipe,
        draft_recipe,
        reserved,
        err,
    })
}
