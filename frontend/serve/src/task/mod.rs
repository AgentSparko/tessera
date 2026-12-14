//! Tasks and pipelines the server loads, one file each.

use crate::start::Options;
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tessera_engine::Settings;
use tessera_engine::progress::{Progress, Step, Unit};
use tessera_engine::turns::{Seated, Turns};
use tessera_routes::{Model, Slot};
use tessera_tasks::api::{GenerateImage, Info, SamplingDefaults, Tokens};

pub(crate) mod clef;
pub(crate) mod diarize;
pub(crate) mod draft;
pub(crate) mod embed;
pub(crate) mod generate;
pub(crate) mod klein;
pub(crate) mod mtp;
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

crate::gather! {
    /// Every task entry linked into this server.
    #[gather]
    pub static ENTRIES: scattered_collect::ScatteredSlice<Entry>;
}

/// Registers a serve task entry.
macro_rules! entry {
    ($entry:expr) => {
        const _: () = {
            $crate::scatter! {
                #[scatter($crate::task::ENTRIES)]
                static ENTRY: $crate::task::Entry = $entry;
            }
        };
    };
}
pub(crate) use entry;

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
        let mut model = Model {
            info: self.info.clone(),
            tokens,
            chat: None,
            default_effort: self.options.default_effort.clone(),
            default_thinking_budget: self.options.default_thinking_budget,
            default_sampling: self.sampling,
            generator: None,
            embed: None,
            image: None,
            video: None,
            score: None,
            decide: None,
            diarize: None,
            speech: None,
            stream_asr: None,
            detect: None,
            strict: self.options.strict,
            asks: self.asks.clone(),
            tune: None,
            recall: None,
        };
        with(&mut model);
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
    let mut out: Vec<&'static Entry> = ENTRIES.iter().collect();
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

/// Refuses `--script` unless `entry` owns that flag.
pub(crate) fn hooks(options: &Options, entry: &Entry) -> Result<(), String> {
    let takes = entry.flags.iter().any(|f| f.name == "--script");
    if options.given.contains_key("--script") && !takes {
        return Err(format!(
            "this {} pipeline runs no step scripts: remove --script or the recipe's script key",
            entry.task
        ));
    }
    Ok(())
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

/// Distinct prefill row buckets to warm at boot, largest first.
pub(crate) fn warm_prefill_rows(chunk: usize) -> Vec<usize> {
    if chunk <= 1 {
        return Vec::new();
    }
    let mut rows = vec![chunk];
    for r in [1024, 512, 256, 128, 64, 48, 32] {
        if r < chunk && !rows.contains(&r) {
            rows.push(r);
        }
    }
    rows
}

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

/// Propagates warm errors during offline checks, else warns.
pub(super) fn warm_bucket(
    (checking, show): (bool, bool),
    (phase, rows, context): (&str, usize, usize),
    res: Result<(), tessera_engine::Error>,
) -> Result<(), String> {
    let Err(e) = res else {
        return Ok(());
    };
    if checking {
        return Err(format!(
            "offline warm failed (phase={phase}, rows={rows}, context={context}): {e}"
        ));
    }
    if show {
        match phase {
            "prefill" => eprintln!("warning: prefill warm failed: {e}"),
            _ => eprintln!("warning: decode warm ({rows}) failed: {e}"),
        }
    }
    Ok(())
}

/// Upper decode row count warmed for speculative and suffix verify.
pub(crate) fn spec_warm_rows(
    slots: usize,
    draft_k: usize,
    own: usize,
    suffix_max: usize,
    suffix_cap: usize,
) -> usize {
    let base = slots.saturating_mul(draft_k.saturating_add(1)).min(own);
    let high = if suffix_max > 0 {
        suffix_max.saturating_add(1).min(suffix_cap)
    } else {
        0
    };
    base.max(high)
}

/// Speculative decode warm cap accounting for `spec.suffix_max`.
pub(super) fn warm_spec_cap(
    o: &Options,
    engine: &tessera_engine::Engine,
    draft_k: usize,
    own: usize,
) -> usize {
    let knob = engine.knob_reader();
    let suf_max = if knob("spec", "suffix_min").unwrap_or(4) > 0 {
        knob("spec", "suffix_max").unwrap_or(15)
    } else {
        0
    };
    let suffix_cap = engine
        .chunk(o.max_batch_rows)
        .min(engine.context())
        .min(256);
    spec_warm_rows(o.slots, draft_k, own, suf_max, suffix_cap)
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
