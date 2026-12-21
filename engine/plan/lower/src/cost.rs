//! Launch costs on one device, from timed samples.

use crate::form::{BF16_FORM, Load, Pins};
use crate::kernel_identity;
use crate::recipe::{Compute, Knobs, Recipe, Scoped};
use crate::rule::{Rule, rules_with};
use crate::{Crossing, Kernel, KernelRef, Ring};
use crate::{Plan, Step};
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::collections::HashMap;
use std::io::{Error, ErrorKind};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Once};
use tessera_codegen::kept::Layout;
use tessera_engine_settings::{Backend, Pick, Settings};
use tessera_graph::{DimName, Graph, Parts};
use tessera_platform::{limits::Limits, platform::LowerPlatform};
use tessera_sim::{Chip, Cluster, Cost, FIXED, Fit, Sample, Timings, ZoneKind, generic, known};

/// Bumped whenever a stored device changes meaning.
const VERSION: u32 = 1;

/// Estimated seconds. No default, so missing is never zero.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
pub struct Secs(pub f64);

/// One device's timed launches, by kernel name.
#[derive(Serialize, Deserialize, Clone, Debug, derive_more::PartialEq)]
pub struct Device {
    /// The hardware that ran the samples.
    pub name: String,
    /// The chip's constants, fitted from probes.
    pub fit: Option<Fit>,
    /// A known chip's table, else the fitted model.
    #[serde(skip)]
    #[partial_eq(skip)]
    model: Option<Arc<dyn Chip>>,
    /// The zones plans may span. Zone 0 is this GPU.
    #[serde(default)]
    pub cluster: Cluster,
    /// Zones that each run the plan. Empty means one.
    #[serde(default)]
    pub ranks: Vec<u32>,
    /// Each rank's weight of split axes. Empty means equal.
    #[serde(default)]
    pub parts: Vec<u32>,
    /// The rank this device lowers for.
    #[serde(default)]
    pub rank: u32,
    /// The hardware facts that can affect lowering.
    #[serde(default)]
    pub platform: LowerPlatform,
    timed: Timings,
    /// Timed launches on a host zone, by kernel name.
    #[serde(default)]
    host: Timings,
    /// A rule to pick wherever it applies, whatever it costs.
    #[serde(skip)]
    favor: Option<String>,
    /// Fail lowering unless `favor` covers at least one step.
    #[serde(skip)]
    require_favored: bool,
    /// Kernels never to choose.
    #[serde(skip)]
    barred: Vec<String>,
    /// Choices for the nodes of some regions.
    #[serde(skip)]
    pub(crate) scoped: Vec<Scoped>,
    /// Rules made at run time, beside the linked ones.
    #[serde(skip)]
    made: Vec<&'static Rule>,
    /// The form each weight, activation and kept row uses.
    #[serde(skip)]
    pub pins: Pins,
    /// Operand precision for matrix-unit kernels.
    #[serde(skip)]
    pub compute: Compute,
    /// Kernel shape values the recipe set.
    #[serde(skip)]
    pub knobs: Knobs,
    /// Legacy env knob values applied beneath recipe shape.
    #[serde(skip)]
    legacy: Vec<(String, u64)>,
    /// Where kept rows lie.
    #[serde(skip, default = "dense")]
    pub kept: &'static dyn Layout,
    /// Shared paged KV row capacity across all slots.
    #[serde(skip)]
    pub kept_rows: Option<usize>,
    /// Current physical paged KV rows when growing dynamically.
    #[serde(skip)]
    pub kept_alloc_rows: Option<usize>,
    /// Split `(kv_vram_rows, index_vram_rows)` for sparse MLA models.
    #[serde(skip)]
    pub index_rows: Option<(usize, usize)>,
    /// Model config JSON for runtime rules.
    #[serde(skip)]
    pub config: Option<String>,
    /// Fresh after every change that could alter a plan.
    #[serde(skip)]
    #[partial_eq(skip)]
    generation: u64,
    /// Estimates already made, by kernel and sizes.
    #[serde(skip)]
    #[partial_eq(skip)]
    memo: RefCell<Memo>,
    /// Unmeasured chip-model estimates, without source hashing.
    #[serde(skip)]
    #[partial_eq(skip)]
    model_memo: RefCell<ModelMemo>,
}

/// Seconds per unit of work for an unmeasured kernel.
pub const UNPROVEN: f64 = 1e-9;

/// A timed launch of `step`.
fn sample(step: &Step, seconds: f64) -> Sample {
    let (sizes, work) = (step.kernel.sizes(), step.kernel.work(step.write.len));
    let kernel = format!("{:?}", step.kernel);
    let (_, source) = step.kernel.identity();
    Sample::new(kernel, source, sizes, work, seconds)
}

/// Seconds by zone, kernel, sizes, work, and coldness.
type MemoKey = (ZoneKind, &'static str, Arc<str>, u64, Vec<usize>, u64, bool);
type Memo = HashMap<MemoKey, f64>;

/// Unmeasured chip-model estimates and kernel print hashes, by key.
type ModelMemo = HashMap<(ZoneKind, &'static str, u64, usize, u64), (Option<f64>, u64)>;

/// The kernel's debug print hash, zero in release builds.
fn printed(k: &dyn Kernel) -> u64 {
    if !cfg!(debug_assertions) {
        return 0;
    }
    let mut hash = std::hash::DefaultHasher::new();
    std::hash::Hash::hash(&format!("{k:?}"), &mut hash);
    std::hash::Hasher::finish(&hash)
}

/// Each generation is handed out once per process.
static GENERATIONS: AtomicU64 = AtomicU64::new(1);

fn fresh() -> u64 {
    GENERATIONS.fetch_add(1, Ordering::Relaxed)
}

/// The table for `name`, `fit`, or a scaled model.
fn model(name: &str, fit: Option<Fit>, platform: &LowerPlatform) -> Option<Arc<dyn Chip>> {
    if let Some(table) = known(name) {
        return Some(Arc::from(table));
    }
    if let Some(fit) = fit {
        return Some(Arc::new(fit.pool("fitted")) as Arc<dyn Chip>);
    }
    let gb = platform
        .limits
        .dynamic_group_bytes
        .max(platform.limits.group_bytes);
    generic(
        &platform.backend,
        &platform.arch,
        name,
        platform.units,
        platform.bandwidth,
        gb,
    )
    .map(Arc::from)
}

fn dense() -> &'static dyn Layout {
    tessera_codegen::kept::DENSE
}

impl Default for Device {
    fn default() -> Self {
        Self {
            name: String::new(),
            fit: None,
            model: None,
            cluster: Cluster::default(),
            ranks: Vec::new(),
            parts: Vec::new(),
            rank: 0,
            platform: LowerPlatform::default(),
            timed: Timings::default(),
            host: Timings::default(),
            favor: None,
            require_favored: false,
            barred: Vec::new(),
            scoped: Vec::new(),
            made: Vec::new(),
            pins: Pins::default(),
            compute: Compute::default(),
            knobs: Knobs::default(),
            legacy: Vec::new(),
            kept: dense(),
            kept_rows: None,
            kept_alloc_rows: None,
            index_rows: None,
            config: None,
            generation: 0,
            memo: RefCell::default(),
            model_memo: RefCell::default(),
        }
    }
}

/// The platform of the GPU `settings` picks, if it opens.
pub type Ask = fn(&Settings) -> Option<LowerPlatform>;

tessera_registry::registry! {
    /// Each linked runtime may answer for its GPU.
    pub static ASKERS: Detect<Ask>;
}

/// The GPU platform a linked runtime reports, if any.
fn asked(settings: &Settings, backend: Backend) -> Option<LowerPlatform> {
    if let Some(asked) = ASKERS.iter().find_map(|ask| (ask.value)(settings)) {
        return Some(asked);
    }
    static WARNED: Once = Once::new();
    WARNED.call_once(|| {
        eprintln!(
            "tessera: no {} platform to plan for, so rules that need a matrix unit stay off. \
             Link tessera-run, or use Device::stored(runner.platform(), settings)",
            backend.name()
        )
    });
    None
}

impl Device {
    /// The device `open` picks under `settings`, before any samples.
    pub fn guess(settings: &Settings) -> Self {
        // Native kernels run where the zone is a CPU.
        let cluster = match settings.backend {
            Pick::Cpu => Cluster::cpu("cpu"),
            _ => Cluster::default(),
        };
        let legacy = settings.legacy_knobs.clone();
        let knobs = Knobs::default().with_legacy(&legacy);
        let device = |platform| Self {
            platform,
            cluster,
            knobs: knobs.clone(),
            legacy: legacy.clone(),
            ..Self::default()
        };
        let Some(b) = settings.gpu() else {
            return device(LowerPlatform::host(Limits::host(settings.host_lanes)));
        };
        if let Some(platform) = asked(settings, b) {
            return device(LowerPlatform::default()).on(platform);
        }
        // The backend name picks which kernel texts fit.
        device(LowerPlatform {
            backend: b.name().into(),
            ..LowerPlatform::assumed(Limits::assumed())
        })
    }

    /// Where this machine keeps the samples for `platform`.
    pub fn path(settings: &Settings, platform: &LowerPlatform) -> Option<PathBuf> {
        let plain = |c: char| if c.is_ascii_alphanumeric() { c } else { '-' };
        let file: String = platform.id().chars().map(plain).collect();
        Some(settings.costs.as_ref()?.join(format!("{file}.json")))
    }

    /// The samples stored for `platform`, or a guess.
    pub fn stored(platform: impl Into<LowerPlatform>, settings: &Settings) -> Result<Self, Error> {
        let platform = platform.into();
        let loaded = Self::path(settings, &platform).map(|p| Self::load(&p));
        let mut device = match loaded {
            Some(Err(e)) if e.kind() == ErrorKind::NotFound => Self::guess(settings),
            Some(loaded) => loaded?,
            None => Self::guess(settings),
        };
        // A runner runs one zone.
        device.cluster.zones.truncate(1);
        device.cluster.links.clear();
        Ok(device.on(platform))
    }

    /// The same device, choosing as `recipe` says.
    pub fn with(mut self, recipe: &Recipe) -> Self {
        self.pins = recipe.pins.clone();
        self.compute = recipe.compute;
        self.knobs = recipe.shape.with_legacy(&self.legacy);
        self.favor = recipe.favor.clone();
        self.require_favored = recipe.require_favored;
        self.barred = recipe.barred.clone();
        self.scoped = recipe.scoped.clone();
        self.made = recipe.rules.clone();
        self.kept = recipe.kept;
        self.kept_rows = recipe.kept_rows;
        self.index_rows = recipe.index_rows;
        self.config = recipe.config.clone();
        self.changed()
    }

    /// Replaces runtime knobs, preserving legacy environment overrides.
    pub fn set_knobs(&mut self, knobs: &Knobs) {
        self.knobs = knobs.with_legacy(&self.legacy);
    }

    /// Active lowering recipe captured by this device.
    pub fn recipe(&self) -> Recipe {
        Recipe {
            pins: self.pins.clone(),
            sums: Default::default(),
            compute: self.compute,
            dtype: Vec::new(),
            shape: self.knobs.clone(),
            favor: self.favor.clone(),
            require_favored: self.require_favored,
            barred: self.barred.clone(),
            scoped: self.scoped.clone(),
            launch: Default::default(),
            kept: self.kept,
            kept_rows: self.kept_rows,
            index_rows: self.index_rows,
            rules: self.made.clone(),
            config: self.config.clone(),
        }
    }

    /// The same device, allocating `rows` physical paged KV rows.
    pub fn with_kept_alloc(mut self, rows: Option<usize>) -> Self {
        self.kept_alloc_rows = rows;
        self.changed()
    }

    /// The same device, passing `config` JSON to runtime rules.
    pub fn configured(mut self, config: impl Into<String>) -> Self {
        self.config = Some(config.into());
        self.changed()
    }

    /// The same device, on this hardware.
    pub fn on(mut self, platform: impl Into<LowerPlatform>) -> Self {
        let platform = platform.into();
        // Without stored samples, the hardware names the device.
        if self.name.is_empty() && !platform.name.is_empty() {
            self.name = format!("{} {}", platform.backend, platform.name);
        }
        self.platform = platform;
        self.model = model(&self.name, self.fit, &self.platform);
        self.changed()
    }

    /// The same device, with a chip model for unmeasured kernels.
    pub fn fitted(mut self, fit: Fit) -> Self {
        self.fit = Some(fit);
        self.model = model(&self.name, self.fit, &self.platform);
        self.changed()
    }

    fn changed(mut self) -> Self {
        self.generation = fresh();
        self.memo.get_mut().clear();
        self.model_memo.get_mut().clear();
        self
    }

    /// Changes with anything that could alter a plan.
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Heavy host weights become bf16 in plans when they fit.
    pub fn stored_pins(&self, g: &Graph, sizes: &[(DimName, u64)]) -> Pins {
        if self.platform.backend != LowerPlatform::HOST {
            return self.pins.clone();
        }
        let mut wide = self.pins.clone();
        // Keep `pmul1x-f16` trellis native for fused CPU A8 GEMM.
        let native_cpu = |f: &dyn Load| {
            let base = f.name().strip_suffix("_rot").unwrap_or(f.name());
            tessera_mem::trellis::parse_form_half(base).is_some_and(|(_, book)| book == 3)
        };
        let widen = |f: &mut &'static dyn Load| {
            if f.heavy() && !native_cpu(*f) {
                *f = BF16_FORM;
            }
        };
        widen(&mut wide.weights);
        wide.named.iter_mut().for_each(|(_, f)| widen(f));
        let size = |n| sizes.iter().find(|(d, _)| *d == n).map(|(_, v)| *v);
        let mut bytes = 0;
        for w in &g.weights {
            let mut elements = 1;
            for e in &w.ty.shape.0 {
                elements *= e.value(&g.dims, &size).unwrap_or(1) as usize;
            }
            bytes += wide.form(&w.path).bytes(elements) as u64;
        }
        match bytes <= self.platform.host_memory {
            true => wide,
            false => self.pins.clone(),
        }
    }

    /// The same device, with storage forms as `pins` say.
    pub fn pinned(mut self, pins: Pins) -> Self {
        self.pins = pins;
        self.changed()
    }

    /// The same device, using `compute` matrix-unit precision.
    pub fn with_compute(mut self, compute: Compute) -> Self {
        self.compute = compute;
        self.changed()
    }

    /// The same device, over these zones and links.
    pub fn zoned(mut self, cluster: Cluster) -> Self {
        self.cluster = cluster;
        self.changed()
    }

    pub fn zones(&self) -> u32 {
        self.cluster.zones.len() as u32
    }

    /// The same device, the plan copied into each zone.
    pub fn ranked(mut self, zones: Vec<u32>) -> Self {
        self.ranks = zones;
        self.changed()
    }

    /// Copies of the plan that run together.
    pub fn ranks(&self) -> usize {
        self.ranks.len().max(1)
    }

    /// The same device, ranks weighted unevenly.
    pub fn uneven(mut self, parts: Vec<u32>) -> Self {
        self.parts = parts;
        self.changed()
    }

    /// The same device, lowering for rank `rank`.
    pub fn as_rank(mut self, rank: u32) -> Self {
        self.rank = rank;
        self.changed()
    }

    /// How split axes divide among the ranks.
    pub fn division(&self) -> Parts {
        match self.parts.len() == self.ranks() {
            true => Parts(self.parts.clone()),
            false => Parts::even(self.ranks()),
        }
    }

    /// Seconds for `k` to cross the ranks, if they link.
    pub fn crossing(
        &self,
        k: &dyn Kernel,
        c: Crossing,
        stored: impl FnOnce(usize) -> usize,
    ) -> Option<Secs> {
        let bytes = k
            .wire()
            .map_or_else(|| stored(c.len), |w| w.bytes() * c.len) as f64;
        let zones: Vec<usize> = self.ranks.iter().map(|z| *z as usize).collect();
        let secs = match c.ring {
            Ring::Full => self.cluster.all_reduce(&zones, bytes),
            Ring::Half => self.cluster.half_ring(&zones, bytes),
        };
        secs.map(Secs)
    }

    /// Seconds for one launch, crossing ranks or not.
    pub(crate) fn launch_secs(
        &self,
        zone: u32,
        k: &KernelRef,
        len: usize,
        stored: impl FnOnce(usize) -> usize,
        streamed: &[usize],
    ) -> Option<Secs> {
        match k.crossing() {
            Some(c) => self.crossing(&**k, c, stored),
            None if !streamed.is_empty() => {
                Some(Secs(self.seconds_streaming(zone, k, len, streamed)))
            }
            None => Some(Secs(self.seconds_ref(zone, k, len, false))),
        }
    }

    /// Seconds to move `bytes` between zones, if linked.
    pub fn transfer(&self, from: u32, to: u32, bytes: usize) -> Option<f64> {
        self.cluster
            .transfer(from as usize, to as usize, bytes as f64)
    }

    /// The same device, never choosing `kernel`.
    pub fn without(mut self, kernel: impl Into<String>) -> Self {
        self.barred.push(kernel.into());
        self.changed()
    }

    /// The same device, always choosing `rule` where it applies.
    pub fn favoring(mut self, rule: impl Into<String>) -> Self {
        self.favor = Some(rule.into());
        self.changed()
    }

    /// Fail lowering unless the favored rule covers a step.
    pub fn requiring_favored(mut self, on: bool) -> Self {
        self.require_favored = on;
        self.changed()
    }

    /// The same device, also asking `rule`.
    pub fn adding(mut self, rule: &'static Rule) -> Self {
        self.made.push(rule);
        self.changed()
    }

    /// Linked and made rules, by name.
    pub fn rules(&self) -> Vec<&'static Rule> {
        rules_with(&self.made)
    }

    /// Whether `rule` is a linked built-in rule.
    pub(crate) fn is_builtin_rule(&self, rule: &Rule) -> bool {
        self.made.is_empty() || crate::rule::RULES.iter().any(|r| std::ptr::eq(&r.value, rule))
    }

    /// The spot precision for nodes labelled `label`.
    pub(crate) fn compute_at(&self, label: &str) -> Option<Compute> {
        let fits = |s: &&Scoped| s.compute.is_some() && crate::form::in_scope(&s.at, label);
        self.scoped.iter().rev().find(fits).and_then(|s| s.compute)
    }

    /// Whether the recipe scopes choices to regions.
    pub(crate) fn scoped(&self) -> bool {
        !self.scoped.is_empty()
    }

    pub fn favors(&self, rule: &str) -> bool {
        self.favor.as_deref() == Some(rule)
    }

    /// Kernels never to choose.
    pub(crate) fn barred(&self) -> &[String] {
        &self.barred
    }

    /// The favored rule name, if one is set.
    pub fn favored(&self) -> Option<&str> {
        self.favor.as_deref()
    }

    /// The favored rule when lowering requires it to cover steps.
    pub fn required_favor(&self) -> Option<&str> {
        self.require_favored
            .then_some(self.favor.as_deref())
            .flatten()
    }

    /// Seconds for one launch in `zone`. Cold ones stream weights.
    pub fn seconds_in(&self, zone: u32, k: &dyn Kernel, len: usize, cold: bool) -> f64 {
        self.estimate_with(zone, k, || kernel_identity(k), len, (cold, &[]))
    }

    /// Seconds for one launch using a kernel's cached identity.
    pub(crate) fn seconds_ref(&self, zone: u32, k: &KernelRef, len: usize, cold: bool) -> f64 {
        self.estimate_with(zone, &**k, || k.identity(), len, (cold, &[]))
    }

    /// Seconds for one cold launch that reads `weights` from memory.
    pub(crate) fn seconds_streaming(&self, z: u32, k: &KernelRef, len: usize, w: &[usize]) -> f64 {
        let w: Vec<f64> = w.iter().map(|&b| b as f64).collect();
        self.estimate_with(z, &**k, || k.identity(), len, (true, &w))
    }

    /// Estimated seconds for one warm launch writing `len` elements.
    pub fn seconds(&self, k: &dyn Kernel, len: usize) -> f64 {
        self.seconds_in(0, k, len, false)
    }

    /// Bytes the last cache holds between launches, if known.
    pub fn cache(&self) -> Option<f64> {
        let c = self.model.as_ref()?.constants();
        c.iter().find(|(n, _)| *n == "cache").map(|(_, c)| c.value)
    }

    /// Whether `weights` bytes are too many for the cache.
    pub fn streams(&self, weights: usize) -> bool {
        self.cache().is_some_and(|cache| weights as f64 > cache)
    }

    /// Seconds from the samples of zones of `zone`'s kind.
    fn estimate_with(
        &self,
        zone: u32,
        k: &dyn Kernel,
        identity: impl FnOnce() -> (Arc<str>, u64),
        len: usize,
        (cold, streamed): (bool, &[f64]),
    ) -> f64 {
        let kind = self.cluster.kind(zone as usize);
        // A host zone beside a GPU has its own samples.
        let own = kind == self.cluster.kind(0);
        if !own && kind != ZoneKind::Cpu {
            return FIXED + k.guess() * k.work(len);
        }
        if !self.barred.is_empty() && self.barred.iter().any(|b| b == k.name()) {
            return f64::INFINITY;
        }
        let timed = if own { &self.timed } else { &self.host };
        let chip = self.model.as_ref().filter(|_| own);
        // Only a matching sample prices under the timed key.
        if timed.has(k.name()) {
            let (work, (entry, source)) = (k.work(len), identity());
            let key = (
                kind,
                k.name(),
                entry,
                source,
                k.sizes(),
                work.to_bits(),
                cold,
            );
            if let Some(seconds) = self.memo.borrow().get(&key) {
                return *seconds;
            }
            if let Some(s) = timed.estimate(k.name(), Some(source), &key.4, work, cold) {
                self.memo.borrow_mut().insert(key, s);
                return s;
            }
        }
        // Otherwise, cache chip-model estimates only for keyed kernels.
        let Some(chip) = chip else {
            return FIXED + k.guess() * k.work(len);
        };
        let priced = |l: &tessera_work::Load| {
            if streamed.is_empty() {
                chip.estimate(l)
            } else {
                chip.estimate_streamed(l, streamed)
            }
            .seconds
        };
        let sh = streamed
            .iter()
            .fold(0, |h: u64, w| h.rotate_left(7) ^ w.to_bits());
        let est = if let Some(load_key) = k.load_key() {
            let (key, fresh, print) = (
                (kind, k.name(), load_key, len, sh),
                || k.load(len).map(|l| priced(&l)),
                printed(k),
            );
            let hit = self.model_memo.borrow().get(&key).copied();
            if let Some((est, seen)) = hit {
                // Another kernel under this key must load alike.
                if cfg!(debug_assertions) && seen != print {
                    assert_eq!(
                        est.map(f64::to_bits),
                        fresh().map(f64::to_bits),
                        "{}: load_key misses a field",
                        k.name()
                    );
                    self.model_memo.borrow_mut().insert(key, (est, print));
                }
                est
            } else {
                let est = fresh();
                self.model_memo.borrow_mut().insert(key, (est, print));
                est
            }
        } else {
            k.load(len).map(|l| priced(&l))
        };
        est.unwrap_or_else(|| FIXED + k.guess() * k.work(len))
    }

    /// The least seconds the chip needs for this launch's work.
    pub fn bound(&self, k: &dyn Kernel, len: usize) -> Option<f64> {
        Some(self.model.as_ref()?.bound(&k.load(len)?))
    }

    /// Seconds for one step of `plan`, if its zones link.
    pub fn step_seconds(&self, plan: &Plan, step: &Step) -> Option<Secs> {
        // A read in another zone makes the step a move.
        let from = step.reads.first().map(|r| plan.zone(r.buffer));
        if let Some(from) = from.filter(|z| *z != step.zone) {
            return self.transfer(from, step.zone, step.write.bytes()).map(Secs);
        }
        let ws = if self.streams(plan.weight_bytes()) {
            plan.weight_reads(step)
        } else {
            Vec::new()
        };
        self.launch_secs(
            step.zone,
            &step.kernel,
            step.write.len,
            |n| step.write.form.bytes(n),
            &ws,
        )
    }

    /// The plan's estimated use of each resource.
    pub fn cost(&self, plan: &Plan) -> Cost {
        let mut total = Cost::default();
        for step in &plan.steps {
            total.seconds += self.step_seconds(plan, step).map_or(f64::INFINITY, |s| s.0);
            total.bytes += step.bytes() as u64;
            total.launches += step.launches().len();
        }
        total
    }

    /// Whether this launch was timed with its current source.
    pub fn known(&self, step: &Step) -> bool {
        self.timed.known(step.kernel.name(), &sample(step, 0.0))
    }

    /// Whether this launch has a cold time from its source.
    pub fn known_cold(&self, step: &Step) -> bool {
        self.timed
            .known_cold(step.kernel.name(), &sample(step, 0.0))
    }

    pub fn samples(&self) -> usize {
        self.timed.len()
    }

    /// The same device, with `host`'s samples for its host zone.
    pub fn hosted(mut self, host: &Device) -> Self {
        self.host = host.timed.clone();
        self.changed()
    }

    pub fn host_samples(&self) -> usize {
        self.host.len()
    }

    /// Adds timed launches. A launch timed before is replaced.
    pub fn fit<'a>(&mut self, samples: impl IntoIterator<Item = (&'a Step, f64)>) {
        self.generation = fresh();
        self.memo.get_mut().clear();
        self.model_memo.get_mut().clear();
        let timed = samples
            .into_iter()
            .map(|(s, seconds)| (s.kernel.name(), sample(s, seconds)));
        self.timed.record(timed);
    }

    /// Adds cold times for launches already sampled warm.
    pub fn fit_cold<'a>(&mut self, samples: impl IntoIterator<Item = (&'a Step, f64)>) {
        self.generation = fresh();
        self.memo.get_mut().clear();
        self.model_memo.get_mut().clear();
        let timed = samples
            .into_iter()
            .map(|(s, seconds)| (s.kernel.name(), sample(s, seconds)));
        self.timed.record_cold(timed);
    }

    /// Per kernel: cold samples, and the middle cold over warm.
    pub fn colder(&self) -> Vec<(&str, usize, f64)> {
        self.timed.colder()
    }

    /// The share of sampled seconds whose spread passes `above`.
    pub fn noisy(&self, above: f64) -> f64 {
        self.timed.noisy(above)
    }

    pub fn save(&self, path: &Path) -> Result<(), Error> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        std::fs::write(path, serde_json::to_string(&(VERSION, self))?)
    }

    /// A stored device. Another version's file is invalid data.
    pub fn load(path: &Path) -> Result<Self, Error> {
        let text = std::fs::read_to_string(path)?;
        let (version, _): (u32, serde::de::IgnoredAny) = serde_json::from_str(&text)?;
        if version != VERSION {
            let found = format!("device version {version}");
            return Err(Error::new(ErrorKind::InvalidData, found));
        }
        let (_, mut device): (u32, Device) = serde_json::from_str(&text)?;
        device.timed.restore();
        device.host.restore();
        // Files from before residency take the table's constants.
        device.fit = device.fit.map(|fit| fit.filled(&device.name));
        device.model = model(&device.name, device.fit, &device.platform);
        device.generation = fresh();
        Ok(device)
    }
}
