//! Loads each model on a thread and serves HTTP.

use crate::task::SamplingSource;
use crate::task::{self, Load};
use std::any::Any;
use std::collections::BTreeMap;
use std::net::TcpListener;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::sync::{Arc, OnceLock};
use std::time::Duration;
use tessera_bundle::{OverlayConfig, Overrides};
use tessera_engine::hf::LAYERS;
use tessera_engine::note;
use tessera_engine::progress::{Open, Progress, Unit};
use tessera_engine::turns::{Rules, Turns};
use tessera_engine::wasm::Module;
use tessera_engine::{Memory, Recipe};
use tessera_frontend_comm::mentat::ClusterSession;
use tessera_loopguard::Spec as LoopGuard;
use tessera_routes::{Fault, Models, Slot};
use tessera_tasks::api::Info;

pub(crate) const SERVER_FLAGS: &[&str] = &[
    "[--host <addr>]",
    "[--port <n>]",
    "[--port-file <path>]",
    "[--max-connections <n>]",
    "[--api-key <key>]",
    "[--api-key-file <path>]",
    "[--cors-origin <origin>]",
    "[--reject-unknown-fields]",
    "[--served-model-name <name>]",
    "[--priority <n>]",
    "[--swap-quantum <x>]",
    "[--also <model and its flags>]...",
];

pub(crate) const ENGINE_FLAGS: &[&str] = &[
    "[--max-model-len <tokens>]",
    "[--slots <n>]",
    "[--max-batch-rows <n>]",
    "[--layers <n>]",
    "[--dtype <spot>=<dtype>]...",
    "[--shape <kernel>:<knob>=<n>[,rows=<first>..<last>][,chip=<arch>]]...",
    "[--overlay <spec>]...",
    "[--dense-overlay <dir>]",
    "[--lora <spec>]...",
    "[--require-favored]",
    "[--explain-lowering]",
    "[--require-fast-path]",
    "[--allow-weight-streaming]",
    "[--stage-weights]",
    "[--reads <cached|direct|mmap>]",
    "[--read-threads <n>]",
    "[--no-host-embed]",
    "[--attic]",
    "[--kernel-cache <dir|off>]",
];

pub(crate) const GENERATE_FLAGS: &[&str] = &[
    "[--kv-dtype <f32|bf16|fp8|int4|nvfp4>]",
    "[--act-dtype <auto|fp16|fp8|int8|fp4|moe=...,dense=...>]",
    "[--kv-cache-tokens <tokens>]",
    "[--kv-store <spec>]...",
    "[--kv-keep <system|sessions|all>]",
    "[--kv-system-after <n>]",
    "[--head-dtype <form>]",
    "[--draft-head-dtype <form>]",
    "[--draft-shape <kernel>:<knob>=<n>[,rows=<first>..<last>][,chip=<arch>]]...",
    "[--loop-guard <spec>]...",
    "[--default-reasoning-effort <effort>]",
    "[--default-thinking-budget <tokens>]",
    "[--sampling-defaults <model|greedy>]",
    "[--trust-chat-template]",
];

/// The flags for `Options::flag` and `Options::switch`.
pub fn flags() -> String {
    format!(
        "{} {} {} {}",
        SERVER_FLAGS.join(" "),
        ENGINE_FLAGS.join(" "),
        GENERATE_FLAGS.join(" "),
        task::usage(),
    )
}

/// Grouped help text for `serve`, organized by endpoint.
pub fn help() -> String {
    task::help()
}

pub struct Options {
    pub model: PathBuf,
    pub host: String,
    pub port: u16,
    /// Gets the bound port once the server listens.
    pub port_file: Option<PathBuf>,
    /// Tokens one answer holds, prompt included.
    pub max_model_len: usize,
    /// Whether `--max-model-len` was set explicitly.
    pub max_model_len_explicit: bool,
    /// Answers in flight at once.
    pub slots: usize,
    /// Optional row cap per batched step.
    pub max_batch_rows: Option<usize>,
    /// Optional KV cache form: f32, bf16, fp8, int4 or nvfp4.
    pub kv_dtype: Option<String>,
    /// Optional quantized matmul activation dtype (global or moe=/dense=).
    pub act_dtype: Option<tessera_engine::form::ActDtypes>,
    /// Optional lm_head weight form override (for example int4_g32, mxfp8, q8_0).
    pub head_dtype: Option<String>,
    /// Dtype overrides by spot, after the recipe's.
    pub dtypes: Vec<tessera_engine::Dtype>,
    /// Kernel shape values, after the recipe's.
    pub shapes: tessera_engine::Knobs,
    /// Drafter kernel shape values, after `[draft.lower]`.
    pub draft_shapes: tessera_engine::Knobs,
    /// Repeatable `--overlay` / `--lora` specs, or `off`/`none`.
    pub overlays: Vec<String>,
    /// Optional shared paged KV row pool across all slots.
    pub kv_cache_tokens: Option<usize>,
    /// Repeatable `--kv-store` tier specs, or `off`/`none`.
    pub kv_stores: Vec<String>,
    /// Default retention policy for tiers omitting `keep=`.
    pub kv_keep: Option<tessera_engine::kv::Keep>,
    /// Conversations before `keep=system` stores a prefix.
    pub kv_system_after: Option<u32>,
    /// Repeatable `--loop-guard` specs, or `off`/`none`.
    pub loop_guards: Vec<String>,
    /// The `--default-reasoning-effort` value.
    pub default_effort: Option<String>,
    /// The `--default-thinking-budget` value.
    pub default_thinking_budget: Option<u32>,
    /// Auto reads model defaults when available.
    pub sampling_source: SamplingSource,
    pub name: Option<String>,
    /// The `--task` value, one the registry lists.
    pub(crate) task: &'static str,
    /// Values of the flags task entries own. Switches hold "".
    pub(crate) given: BTreeMap<&'static str, Vec<String>>,
    /// Unknown request fields refuse the request.
    pub strict: bool,
    /// Fail lowering unless the favored rule covers a step.
    pub require_favored: bool,
    /// Print top slow or unfused lowering sites on boot.
    pub explain_lowering: bool,
    /// Refuse to boot when lowering falls off the fast path.
    pub require_fast_path: bool,
    /// Warm plans and report lowering at load.
    pub warm: bool,
    /// Weights may page from the host or load by stage.
    pub allow_weight_streaming: bool,
    /// Copy paged weights to VRAM ahead of their reader.
    pub stage_weights: bool,
    /// Weight file read mode: cached, direct or mmap.
    pub reads: Option<tessera_engine::Reads>,
    /// Reader threads per weight file, overriding mount defaults.
    pub read_threads: Option<usize>,
    /// Borrow GB10 display carveout from `atticd` or `dispramd`.
    pub attic: bool,
    /// Compiled kernel image cache directory, or `off`.
    pub kernel_cache: Option<String>,
    pub max_connections: usize,
    /// Optional API key required on non-health routes.
    pub api_key: Option<String>,
    /// `api_key` came from `--api-key-file`.
    pub key_from_file: bool,
    /// Optional `Access-Control-Allow-Origin` response header value.
    pub cors_origin: Option<String>,
    /// A recipe module that may build the model's graph.
    pub module: Option<Arc<Module>>,
    /// Lowering choices. Empty pins take the model's own.
    pub lower: Option<Recipe>,
    /// Drafter lowering choices from `[draft.lower]`. `None` inherits target defaults.
    pub draft_lower: Option<Recipe>,
    /// The kept form `lower` names. `None` takes the model's own.
    pub lower_kept: Option<&'static dyn tessera_engine::form::Load>,
    /// Weight-name rules, ahead of `TESSERA_NAMES`.
    pub names: Option<PathBuf>,
    /// This rank and its peers. Empty serves alone.
    pub ranks: crate::ranks::Ranks,
    /// Config values the recipe sets, by file.
    pub config: Overrides,
    /// Where the load reports its steps.
    pub progress: Progress,
    /// A higher number steps first and takes memory first.
    pub priority: u32,
    /// Resident seconds a busy model keeps per load second.
    pub quantum: f64,
    /// More models to serve beside this one.
    pub also: Vec<Options>,
    /// Optional pluggable store for `/v1/responses`.
    pub response_store: Option<Arc<dyn tessera_routes::responses::ResponseStore>>,
    /// The version and commit `/tune/schema` reports.
    pub build: String,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            model: PathBuf::new(),
            host: "127.0.0.1".into(),
            port: 8080,
            port_file: None,
            max_model_len: 4096,
            max_model_len_explicit: false,
            slots: 4,
            max_batch_rows: None,
            kv_dtype: None,
            act_dtype: None,
            head_dtype: None,
            dtypes: Vec::new(),
            shapes: Default::default(),
            draft_shapes: Default::default(),
            overlays: Vec::new(),
            kv_cache_tokens: None,
            kv_stores: Vec::new(),
            kv_keep: None,
            kv_system_after: None,
            loop_guards: Vec::new(),
            default_effort: None,
            default_thinking_budget: None,
            sampling_source: SamplingSource::Auto,
            name: None,
            task: "generate",
            given: BTreeMap::new(),
            strict: false,
            require_favored: false,
            explain_lowering: false,
            require_fast_path: false,
            warm: true,
            allow_weight_streaming: false,
            stage_weights: false,
            reads: None,
            read_threads: None,
            attic: false,
            kernel_cache: None,
            max_connections: 64,
            api_key: None,
            key_from_file: false,
            cors_origin: None,
            module: None,
            lower: None,
            draft_lower: None,
            lower_kept: None,
            names: None,
            ranks: Default::default(),
            config: Overrides::default(),
            progress: Progress::default(),
            priority: 0,
            quantum: 4.0,
            also: Vec::new(),
            response_store: None,
            build: env!("CARGO_PKG_VERSION").into(),
        }
    }
}

impl Options {
    /// The recipe's kernel shape values, then the flags'.
    pub fn knobs(&self) -> tessera_engine::Knobs {
        let filed = self.lower.as_ref().map(|r| r.shape.clone());
        let mut knobs = filed.unwrap_or_default().then(&self.shapes);
        if let Some(rows) = self.max_batch_rows {
            let _ = knobs.set("batch:rows", rows as u64);
        }
        knobs
    }

    /// Drafter shape values: `[draft.lower.shape]` when set, else target's, then `--draft-shape`.
    pub fn draft_knobs(&self) -> tessera_engine::Knobs {
        let base = match &self.draft_lower {
            Some(dl) => dl.shape.clone(),
            None => self.knobs(),
        };
        base.then(&self.draft_shapes)
    }

    /// Drafter dtype rules: `[draft.lower.dtype]` when set, else target's and `--dtype`.
    pub fn draft_dtypes(&self) -> Vec<tessera_engine::Dtype> {
        match &self.draft_lower {
            Some(dl) => dl.dtype.clone(),
            None => self
                .lower
                .iter()
                .flat_map(|r| r.dtype.iter())
                .chain(&self.dtypes)
                .cloned()
                .collect(),
        }
    }

    /// Lowering choices from recipe, flags and model `pins`.
    pub fn lowering(&self, pins: Option<tessera_engine::Pins>) -> Recipe {
        crate::task::lowering(self, pins)
    }

    /// Parsed `--overlay` and `--lora` specifications.
    pub fn overlay_config(&self) -> Result<OverlayConfig, String> {
        OverlayConfig::parse_all(&self.overlays)
    }

    /// Whether the task keeps several models resident together.
    pub fn live(&self) -> bool {
        self.task == "live"
    }

    /// Optional `--manifest` value from recipe or flags.
    pub fn manifest(&self) -> Option<&str> {
        self.given
            .get("--manifest")
            .and_then(|v| v.last())
            .map(String::as_str)
    }

    /// Takes a flag with no value. `false` if unknown.
    pub fn switch(&mut self, flag: &str) -> bool {
        match flag {
            "--reject-unknown-fields" => self.strict = true,
            "--require-favored" => self.require_favored = true,
            "--explain-lowering" => self.explain_lowering = true,
            "--require-fast-path" => self.require_fast_path = true,
            "--allow-weight-streaming" => self.allow_weight_streaming = true,
            "--stage-weights" => self.stage_weights = true,
            "--no-host-embed" => self.config.device_embed(),
            "--trust-chat-template" => self.config.trust_template(),
            "--attic" => self.attic = true,
            _ => match task::owned(flag) {
                Some(owned) if owned.value.is_empty() => {
                    self.given.insert(owned.name, vec![String::new()]);
                }
                _ => return false,
            },
        }
        true
    }

    pub(crate) fn apply_act(&self, mut r: tessera_engine::Recipe) -> tessera_engine::Recipe {
        if let Some(act) = self.act_dtype {
            r.pins = r.pins.with_act_dtypes(act);
        }
        r
    }

    /// Takes `flag value`. `None` if either is bad.
    pub fn flag(&mut self, flag: &str, value: String) -> Option<()> {
        match flag {
            "--host" => self.host = value,
            "--port" => self.port = value.parse().ok()?,
            "--port-file" => self.port_file = Some(value.into()),
            "--max-model-len" => {
                (self.max_model_len, self.max_model_len_explicit) = (value.parse().ok()?, true);
            }
            "--slots" => self.slots = value.parse().ok()?,
            "--max-batch-rows" => {
                self.max_batch_rows = Some(value.parse().ok().filter(|&n| n > 0)?)
            }
            "--kv-dtype" => {
                self.kv_dtype = Some(form_name(&value, tessera_engine::form::kept_writable)?)
            }
            "--act-dtype" => {
                self.act_dtype = Some(tessera_engine::form::ActDtypes::parse(&value).ok()?)
            }
            "--head-dtype" => self.head_dtype = Some(form_name(&value, head_form)?),
            "--draft-head-dtype" => {
                self.config.set_draft_head(form_name(&value, head_form)?);
            }
            "--shape" => self.shapes.parse(&value).ok()?,
            "--draft-shape" => {
                let (kernel, _, _) = tessera_engine::Knobs::split_flag(&value).ok()?;
                if kernel == "spec" {
                    return None;
                }
                self.draft_shapes.parse(&value).ok()?;
            }
            "--dtype" => self.dtypes.push(tessera_engine::Dtype::parse(&value).ok()?),
            "--overlay" => {
                let mut trial = self.overlays.clone();
                trial.push(value.clone());
                OverlayConfig::parse_all(&trial).ok()?;
                self.overlays.push(value);
            }
            "--dense-overlay" => {
                if value.is_empty() {
                    return None;
                }
                self.config.set_dense_overlay(value.into());
            }
            "--lora" => {
                let parsed = OverlayConfig::parse_loras(&[value]).ok()?;
                let mut trial = self.overlays.clone();
                let next = parsed.describe();
                trial.push(next.clone());
                OverlayConfig::parse_all(&trial).ok()?;
                self.overlays.push(next);
            }
            "--kv-cache-tokens" => {
                self.kv_cache_tokens = Some(value.parse().ok().filter(|&n| n > 0)?)
            }
            "--kv-store" => {
                let mut trial = self.kv_stores.clone();
                trial.push(value.clone());
                tessera_engine::kv::KvConfig::parse_all(&trial, self.kv_keep).ok()?;
                self.kv_stores.push(value);
            }
            "--kv-keep" => {
                self.kv_keep = Some(tessera_engine::kv::Keep::parse(&value).ok()?);
            }
            "--kv-system-after" => {
                self.kv_system_after = Some(value.parse().ok().filter(|&n| n > 0)?)
            }
            "--loop-guard" => LoopGuard::add(&mut self.loop_guards, value)?,
            "--max-connections" => self.max_connections = value.parse().ok()?,
            "--api-key" if !self.key_from_file => {
                self.api_key = Some((!value.is_empty()).then_some(value)?)
            }
            "--api-key-file" if self.api_key.is_none() => {
                let key = std::fs::read_to_string(value).ok()?;
                self.api_key = Some((!key.trim().is_empty()).then(|| key.trim().to_owned())?);
                self.key_from_file = true;
            }
            "--cors-origin" => {
                let ok = !value.is_empty() && !value.contains(['\r', '\n']);
                self.cors_origin = Some(ok.then_some(value)?);
            }
            "--reads" => self.reads = Some(tessera_frontend_settings::parse_reads(&value)?),
            "--read-threads" => self.read_threads = Some(value.parse().ok().filter(|&n| n > 0)?),
            "--kernel-cache" => self.kernel_cache = Some((!value.is_empty()).then_some(value)?),
            // Keeps the first n layers, for quick kernel timing.
            "--layers" => {
                let n: u64 = value.parse().ok().filter(|n| *n > 0)?;
                self.config.set("config.json", LAYERS.name, n.into());
            }
            "--served-model-name" => self.name = Some(value),
            "--default-reasoning-effort" => {
                self.default_effort = Some((!value.is_empty()).then_some(value)?);
            }
            "--default-thinking-budget" => self.default_thinking_budget = Some(value.parse().ok()?),
            "--sampling-defaults" => {
                self.sampling_source = match value.as_str() {
                    "model" => SamplingSource::Model,
                    "greedy" => SamplingSource::Greedy,
                    _ => return None,
                }
            }
            "--priority" => self.priority = value.parse().ok()?,
            "--swap-quantum" => self.quantum = value.parse().ok().filter(|q| *q >= 0.0)?,
            "--task" => self.task = task::names().into_iter().find(|t| *t == value)?,
            _ => match task::owned(flag) {
                Some(owned) if !owned.value.is_empty() && (owned.check)(&value) => {
                    if owned.repeat {
                        self.given.entry(owned.name).or_default().push(value);
                    } else {
                        self.given.insert(owned.name, vec![value]);
                    }
                }
                Some(_) => return None,
                None => return self.ranks.flag(flag, &value),
            },
        }
        Some(())
    }
}

impl Options {
    /// The name requests give for this model.
    fn served(&self) -> String {
        let path = || self.model.display().to_string();
        self.name.clone().unwrap_or_else(path)
    }

    /// The table's rules, from these options and `TESSERA_MEMORY`.
    fn seating(&self) -> Rules {
        let memory = tessera_frontend_settings::read().memory;
        Rules {
            budget: match memory {
                Memory::Bytes(bytes) => Some(bytes),
                Memory::Device | Memory::Off => None,
            },
            learn: memory == Memory::Device,
            quantum: self.quantum,
        }
    }
}

/// Loads the model on a thread and waits for it.
pub fn open(options: Options) -> Result<Slot, String> {
    let (models, failed) = spawn_all(options, SamplingSource::Greedy)?;
    let slot = models.named[0].1.clone();
    loop {
        match failed.recv_timeout(Duration::from_millis(20)) {
            Ok(e) => return Err(e),
            Err(RecvTimeoutError::Timeout) if slot.get().is_none() => {}
            Err(_) => break,
        }
    }
    slot.get()
        .is_some()
        .then_some(slot)
        .ok_or("no model".into())
}

/// Thread name for a model worker, fitting OS limits.
pub(crate) fn worker_name(index: usize, count: usize, ranks: &crate::ranks::Ranks) -> String {
    if !ranks.alone() {
        format!("serve-engine-r{}", ranks.rank())
    } else if count > 1 {
        format!("serve-engine-{index}")
    } else {
        "serve-engine".into()
    }
}

/// Extracts text from a panic payload.
pub(crate) fn panic_message(payload: &(dyn Any + Send)) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|s| (*s).to_string())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "unknown panic".into())
}

/// Records `err` on `fault` and sends it to `failures`.
fn report_fault(fault: &Fault, failures: &Sender<String>, err: String) {
    let _ = fault.set(err.clone());
    if failures.send(err.clone()).is_err() {
        eprintln!("tessera-serve: {err}");
    }
}

/// Runs one worker, catching panics and recording failure.
pub(crate) fn run_worker<F>(
    name: &str,
    model: &str,
    fault: &Fault,
    failures: &Sender<String>,
    work: F,
) where
    F: FnOnce() -> Result<(), String>,
{
    let err = match catch_unwind(AssertUnwindSafe(work)) {
        Ok(Ok(())) => return,
        Ok(Err(e)) => e,
        Err(payload) => {
            let msg = panic_message(payload.as_ref());
            format!("worker {name} ({model}) panicked: {msg}")
        }
    };
    report_fault(fault, failures, err);
}

/// Spawns one named worker thread and reports failures.
pub(crate) fn spawn_worker<F>(
    name: String,
    model: String,
    fault: Fault,
    failures: Sender<String>,
    work: F,
) where
    F: FnOnce() -> Result<(), String> + Send + 'static,
{
    // Match the main thread stack for native GPU compilers.
    let spawned = std::thread::Builder::new()
        .name(name.clone())
        .stack_size(8 << 20)
        .spawn({
            let (name, fault, failures) = (name.clone(), fault.clone(), failures.clone());
            move || run_worker(&name, &model, &fault, &failures, work)
        });
    if let Err(e) = spawned {
        report_fault(&fault, &failures, format!("spawn {name}: {e}"));
    }
}

/// Loads each model on a thread and sends back failures.
fn spawn_all(
    mut options: Options,
    default_source: SamplingSource,
) -> Result<(Models, Receiver<String>), String> {
    task::live::unshared(&options)?;
    let turns = Turns::new(options.seating());
    let responses = options
        .response_store
        .take()
        .unwrap_or_else(|| Arc::new(tessera_routes::responses::MemoryStore::default()));
    let also = std::mem::take(&mut options.also);
    let count = 1 + also.len();
    let (failures, failed) = channel();
    let fault = Fault::default();
    let mut named = Vec::new();
    let check = tessera_engine::check::current_scope();
    let sizer = tessera_engine::sizer::current_scope();
    if check.is_none() && sizer.is_none() {
        let backend = tessera_frontend_settings::read().backend;
        note!(options.progress, "backend: {}", backend.name());
        if let Some(note) = tessera_frontend_settings::no_gpu() {
            note!(options.progress, "warning: {note}");
        }
    }
    for (index, mut options) in std::iter::once(options).chain(also).enumerate() {
        if options.sampling_source == SamplingSource::Auto {
            options.sampling_source = default_source;
        }
        let slot = Slot::default();
        let served = options.served();
        let name = worker_name(index, count, &options.ranks);
        named.push((served.clone(), slot.clone()));
        let (turns, check, sizer) = (turns.clone(), check.clone(), sizer.clone());
        spawn_worker(name, served, fault.clone(), failures.clone(), move || {
            let run = || load(options, slot, &turns);
            let run = || match sizer {
                Some(scope) => scope.run(run),
                None => run(),
            };
            match check {
                Some(scope) => scope.run(run),
                None => run(),
            }
        });
    }
    Ok((
        Models {
            named,
            fault,
            turns,
            responses,
        },
        failed,
    ))
}

/// Stops the active mentat session when `run` exits.
struct SessionGuard(Option<Arc<ClusterSession>>);

impl Drop for SessionGuard {
    fn drop(&mut self) {
        if let Some(session) = &self.0 {
            session.stop();
        }
    }
}

/// Loads the models, then answers requests until SIGTERM or SIGINT.
pub fn run(mut options: Options) -> Result<(), String> {
    let mut probe = Options {
        host: options.host.clone(),
        port: options.port,
        port_file: options.port_file.take(),
        max_connections: options.max_connections,
        cors_origin: options.cors_origin.clone(),
        api_key: options.api_key.take(),
        ranks: std::mem::take(&mut options.ranks),
        progress: options.progress.clone(),
        ..Options::default()
    };
    probe.also = options
        .also
        .iter_mut()
        .map(|o| Options {
            ranks: std::mem::take(&mut o.ranks),
            ..Options::default()
        })
        .collect();
    run_preparing_inner(probe, move |ranks, also_ranks, _| {
        options.ranks = ranks;
        for (o, r) in options.also.iter_mut().zip(also_ranks) {
            o.ranks = r;
        }
        Ok(options)
    })
}

/// Binds `/health` before running `prepare` to report fetch progress.
pub fn run_preparing<F>(probe: Options, prepare: F) -> Result<(), String>
where
    F: FnOnce(Option<Arc<Open>>) -> Result<Options, String> + Send + 'static,
{
    run_preparing_inner(probe, move |_, _, open| prepare(open))
}

fn run_preparing_inner<F>(mut probe: Options, prepare: F) -> Result<(), String>
where
    F: FnOnce(
            crate::ranks::Ranks,
            Vec<crate::ranks::Ranks>,
            Option<Arc<Open>>,
        ) -> Result<Options, String>
        + Send
        + 'static,
{
    let mentat_env = tessera_frontend_settings::mentat();
    probe.ranks.apply_mentat(&mentat_env)?;
    for more in &mut probe.also {
        more.ranks.validate_mentat()?;
    }
    let alone = probe.ranks.alone() && probe.also.iter().all(|o| o.ranks.alone());
    if !probe.also.is_empty() && !alone {
        return Err("--also cannot combine with ranks".into());
    }
    let probe_follows = probe.ranks.follows();
    let probe_ranks = std::mem::take(&mut probe.ranks);
    let probe_also_ranks: Vec<crate::ranks::Ranks> = probe
        .also
        .iter_mut()
        .map(|o| std::mem::take(&mut o.ranks))
        .collect();
    if probe_follows {
        let mut options = prepare(probe_ranks, probe_also_ranks, None)?;
        options.ranks.apply_mentat(&mentat_env)?;
        let settings = tessera_frontend_settings::read();
        let served = options.served();
        let session = SessionGuard(options.ranks.start_mentat(
            &served,
            &settings,
            &options.progress,
        )?);
        let turns = Turns::new(options.seating());
        let followed = load(options, Slot::default(), &turns);
        drop(session);
        return followed.and(tessera_engine::close_gpu(&settings));
    }

    let (host, port) = (probe.host.clone(), probe.port);
    let port_file = probe.port_file.take();
    let limits = tessera_http::Limits {
        gate: Arc::new(tessera_http::Capped::new(probe.max_connections)),
        cors: probe.cors_origin.clone(),
        ..Default::default()
    };
    let key = probe.api_key.take();
    let progress = probe.progress.clone();
    let max_connections = probe.max_connections;
    let drain = limits.drain.clone();

    tessera_http::Drain::catch_stop();
    let open = Arc::new(Open::default());
    let ready_models: Arc<OnceLock<Models>> = Arc::new(OnceLock::new());
    let prep_fault: Arc<OnceLock<String>> = Arc::new(OnceLock::new());

    let listener = TcpListener::bind((host.as_str(), port)).map_err(|e| e.to_string())?;
    let bound = listener.local_addr().map_err(|e| e.to_string())?;
    tessera_tasks::api::watch::bound(bound, max_connections);
    if let Some(path) = &port_file {
        write_port(path, bound.port()).map_err(|e| format!("{}: {e}", path.display()))?;
    }
    note!(progress, "listening on {bound}");
    let serving = {
        let open = open.clone();
        let ready_models = ready_models.clone();
        let prep_fault = prep_fault.clone();
        std::thread::Builder::new()
            .name("serve-http".into())
            .spawn(move || {
                tessera_http::run(listener, limits, move |request| {
                    if let Some(expected) = key.as_deref()
                        && let Some(denied) = check_auth(expected, request)
                    {
                        return denied;
                    }
                    match ready_models.get() {
                        Some(models) => models.route(Some(&open), request),
                        None => tessera_routes::loading_route(
                            Some(&open),
                            prep_fault.get().map(String::as_str),
                            request,
                        ),
                    }
                })
            })
            .map_err(|e| format!("spawn serve-http: {e}"))?
    };

    let (prep_tx, prep_rx) = channel();
    {
        let open = open.clone();
        std::thread::Builder::new()
            .name("serve-prepare".into())
            .stack_size(8 << 20)
            .spawn(move || {
                let outcome = match catch_unwind(AssertUnwindSafe(move || {
                    prepare(probe_ranks, probe_also_ranks, Some(open))
                })) {
                    Ok(res) => res,
                    Err(p) => Err(format!(
                        "worker serve-prepare panicked: {}",
                        panic_message(p.as_ref())
                    )),
                };
                let _ = prep_tx.send(outcome);
            })
            .map_err(|e| format!("spawn serve-prepare: {e}"))?;
    }

    let mut options = loop {
        if tessera_http::Drain::stopped() {
            drain.close();
            return Ok(());
        }
        match prep_rx.recv_timeout(Duration::from_millis(20)) {
            Ok(Ok(opts)) => break opts,
            Ok(Err(e)) => {
                let _ = prep_fault.set(e.clone());
                drain.close();
                return Err(e);
            }
            Err(RecvTimeoutError::Timeout) => {
                if serving.is_finished() {
                    return Err("serve-http exited during preparation".into());
                }
            }
            Err(RecvTimeoutError::Disconnected) => {
                drain.close();
                return Err("serve-prepare exited without a result".into());
            }
        }
    };

    options.ranks.apply_mentat(&mentat_env)?;
    for more in &mut options.also {
        more.ranks.validate_mentat()?;
    }
    let alone = options.ranks.alone() && options.also.iter().all(|o| o.ranks.alone());
    if !options.also.is_empty() && !alone {
        drain.close();
        return Err("--also cannot combine with ranks".into());
    }
    options.progress = options.progress.also(open.clone());
    for more in &mut options.also {
        more.progress = more.progress.also(open.clone());
    }
    let settings = tessera_frontend_settings::read();
    let served = options.served();
    let session = match options
        .ranks
        .start_mentat(&served, &settings, &options.progress)
    {
        Ok(s) => SessionGuard(s),
        Err(e) => {
            let _ = prep_fault.set(e.clone());
            drain.close();
            return Err(e);
        }
    };
    if options.ranks.follows() {
        drain.close();
        let turns = Turns::new(options.seating());
        let followed = load(options, Slot::default(), &turns);
        drop(session);
        return followed.and(tessera_engine::close_gpu(&settings));
    }
    let (models, failed) = match spawn_all(options, SamplingSource::Auto) {
        Ok(pair) => pair,
        Err(e) => {
            let _ = prep_fault.set(e.clone());
            drain.close();
            return Err(e);
        }
    };
    let slots: Vec<Slot> = models.named.iter().map(|(_, s)| s.clone()).collect();
    let _ = ready_models.set(models);

    if let Some(res) = drain.wait_stop(
        Duration::from_millis(20),
        &failed,
        || {
            if let Some(s) = &session.0
                && slots.iter().all(|slot| slot.get().is_some())
            {
                s.announce_serving(bound.port());
            }
            !serving.is_finished()
        },
        || slots.iter().all(|s| s.get().is_some()),
        || {
            if let Some(s) = &session.0 {
                s.stop();
            }
            tessera_engine::close_gpu(&settings)
        },
    ) {
        return res;
    }
    drop(session);
    serving
        .join()
        .map_err(|p| format!("worker serve-http panicked: {}", panic_message(p.as_ref())))
}

/// Writes `port` to `path` by rename, never in part.
fn write_port(path: &Path, port: u16) -> std::io::Result<()> {
    let mut part = path.as_os_str().to_owned();
    part.push(".part");
    std::fs::write(&part, format!("{port}\n")).and_then(|()| std::fs::rename(&part, path))
}

/// Constant-time equality over two byte slices.
fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

type Form = &'static dyn tessera_engine::form::Load;

/// Whether `form` is valid for `--head-dtype` and `--draft-head-dtype`.
fn head_form(form: Form) -> bool {
    (form.packs() || form.name() == "ec_mxfp8") && form.name() != "int4"
}

/// A form name `ok` takes, or `native`.
fn form_name(value: &str, ok: impl Fn(Form) -> bool) -> Option<String> {
    match value {
        "native" => Some("native".into()),
        _ => tessera_engine::form::named(value)
            .filter(|&f| ok(f))
            .map(|f| f.name().into()),
    }
}

/// Checks `Authorization: Bearer` or `x-api-key` on non-health routes.
pub(crate) fn check_auth(
    expected: &str,
    request: &tessera_http::Request,
) -> Option<tessera_http::Response> {
    if request.method == "GET" && tessera_routes::HEALTH.contains(&request.path.as_str()) {
        return None;
    }
    let bearer = request.header("authorization").and_then(|v| {
        v.strip_prefix("Bearer ")
            .or_else(|| v.strip_prefix("bearer "))
    });
    let ws_key = request
        .headers
        .iter()
        .filter(|(k, _)| k == "sec-websocket-protocol")
        .flat_map(|(_, v)| v.split(','))
        .find_map(|p| p.trim().strip_prefix("openai-insecure-api-key."));
    let provided = bearer.or_else(|| request.header("x-api-key")).or(ws_key);
    if provided.is_some_and(|got| ct_eq(got.as_bytes(), expected.as_bytes())) {
        return None;
    }
    let body = if request.path == "/v1/messages" {
        serde_json::json!({
            "type": "error",
            "error": {"type": "authentication_error", "message": "invalid api key"},
        })
    } else {
        serde_json::json!({
            "error": {
                "message": "invalid api key",
                "type": "AuthenticationError",
                "param": null,
                "code": 401,
            }
        })
    };
    Some(tessera_http::Response::json(401, &body))
}

/// Loads the model into `slot`.
fn load(mut options: Options, slot: Slot, turns: &Arc<Turns>) -> Result<(), String> {
    let mut settings = tessera_frontend_settings::read();
    if settings.asks.is_some() {
        settings.asks = Some(tessera_engine::Asks::default());
    }
    settings.names = options.names.clone().or(settings.names);
    settings.weight_streaming |= options.allow_weight_streaming;
    settings.weight_staging |= options.stage_weights;
    tessera_frontend_settings::apply_reads(&mut settings, options.reads, options.read_threads);
    if options.attic && settings.attic.is_none() {
        settings.attic = Some(tessera_frontend_settings::attic_default());
    }
    if let Some(cache) = options.kernel_cache.as_deref() {
        settings.kernel_cache = match cache {
            "off" => None,
            path => Some(PathBuf::from(path)),
        };
    }
    let info = Info {
        name: options.served(),
        context: options.max_model_len,
    };
    let name = options.name.as_deref().unwrap_or("model");
    let step = (options.progress).step(format!("load {name}"), Unit::Items, None);
    options.progress = step.progress();
    let mut load = Load::new(&options, info, &slot, step, settings.asks.clone(), turns);
    let source = options.sampling_source;
    let samples = matches!(options.task, "generate" | "live");
    if options.ranks.rank() == 0 && (samples || source == SamplingSource::Model) {
        load.sampling = source.read(&options.model, &options.config, |msg| {
            options.progress.note(msg)
        })?;
    }
    let picked = task::pick(&options).and_then(|e| task::hooks(&options, e).map(|_| e));
    picked
        .and_then(|entry| (entry.open)(&load, settings))
        .map_err(|err| task::enrich_memory_error(&options, err))
}
