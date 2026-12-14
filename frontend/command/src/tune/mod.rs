//! `tune`: scriptable knob tuning and kernel profiling.

pub(crate) mod live;
mod store;
#[cfg(test)]
mod tune_test;
#[cfg(feature = "tern")]
pub(crate) mod ui;
#[cfg(all(test, feature = "tern"))]
mod ui_test;

use crate::source::{Origin, Source, Stop};
use serde_json::{Map, Value, json};
use std::cell::{Cell, RefCell};
#[cfg(feature = "tern")]
use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::thread::sleep;
use std::time::{Duration, Instant};
pub(crate) use store::JournalPaths;
use store::{journal_append, journal_commit, journal_read, write_atomic};
use tessera_routes::Slot;
use tessera_script::{Guest, Host, Limits, Script};
use tessera_tasks::Error;
use tessera_tasks::task::{Collect, Run, Sink, Task};

/// The built-in tuning and profiling script.
pub(crate) const BUILTIN: &str = concat!(include_str!("tune.js"), include_str!("search.js"));

/// Stages `--stages` takes, in run order.
const STAGES: [&str; 6] = ["rules", "launch", "shape", "engine", "kept", "draft"];

/// Poll interval while waiting for an in-place reload.
const POLL: Duration = Duration::from_millis(20);

/// A secondary workload checked against regressions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Guard {
    pub prompt_tokens: usize,
    pub tokens: usize,
    pub streams: usize,
    pub target: String,
}

/// Parsed flags for `tesserax tune`.
pub(crate) struct Args {
    pub script: Option<PathBuf>,
    pub guest: Option<PathBuf>,
    pub url: Option<String>,
    pub profile_only: bool,
    pub target: String,
    pub scope_rows: bool,
    pub guards: Vec<Guard>,
    pub regimes: Vec<Guard>,
    pub regimes_auto: bool,
    pub stages: Vec<String>,
    pub base: Option<PathBuf>,
    pub probe_rules: bool,
    pub prompt_tokens: usize,
    pub tokens: usize,
    pub streams: usize,
    pub knobs: Vec<String>,
    pub max_trials: Option<usize>,
    pub abba: bool,
    pub output: Option<PathBuf>,
    pub json: bool,
    pub verbose: bool,
    pub ui: bool,
    pub tern: bool,
    pub extra: Map<String, Value>,
    pub serve: Vec<String>,
}

impl Default for Args {
    fn default() -> Self {
        Self {
            script: None,
            guest: None,
            url: None,
            profile_only: false,
            target: "decode".into(),
            scope_rows: false,
            guards: Vec::new(),
            regimes: Vec::new(),
            regimes_auto: false,
            stages: Vec::new(),
            base: None,
            probe_rules: false,
            prompt_tokens: 128,
            tokens: 32,
            streams: 1,
            knobs: Vec::new(),
            max_trials: None,
            abba: true,
            output: None,
            json: false,
            verbose: false,
            ui: false,
            tern: false,
            extra: Map::new(),
            serve: Vec::new(),
        }
    }
}

/// A tuning target: local model slot or remote server.
pub(crate) trait Backend {
    fn schema(&self) -> Result<Value, String>;
    fn recipe(&self) -> Result<Value, String>;
    fn explain(&self, ask: &Value) -> Result<Value, String>;
    fn apply(&self, ask: &Value) -> Result<Value, String>;
    fn measure(&self, ask: &Value) -> Result<Value, String>;
    /// Bounds apply, recipe and explain calls until `deadline`.
    fn bound(&self, _deadline: Option<Instant>) {}
}

/// Profile kernels and sweep runtime tuning knobs via script.
#[derive(Task)]
pub(crate) struct Tune {
    /// JavaScript tuning driver replacing the built-in script.
    #[arg(value = "<file>")]
    pub script: Option<PathBuf>,
    /// QuickJS wasm guest replacing the bundled one.
    #[arg(value = "<file.wasm>")]
    pub guest: Option<PathBuf>,
    /// Base URL of a running `tesserax serve --tune` server.
    #[arg(value = "<url>")]
    pub url: Option<String>,
    /// Measure baseline and rank hotspots without sweeping knobs.
    pub profile_only: bool,
    /// Primary metric to optimize: decode or prefill.
    #[arg(value = "<decode|prefill>")]
    pub target: Option<String>,
    /// Scope accepted knobs to the active row bucket.
    pub scope_rows: bool,
    /// Regression guard spec: <prompt>x<tokens>x<streams>[:decode|prefill].
    #[arg(value = "<spec>")]
    pub guard: Vec<String>,
    /// Workload to tune, or `auto`: <prompt>x<tokens>x<streams>[:decode|prefill].
    #[arg(value = "<spec>")]
    pub regime: Vec<String>,
    /// Comma-separated stages: rules, launch, shape, engine, kept, draft.
    #[arg(value = "<list>")]
    pub stages: Vec<String>,
    /// Recipe file to complete with the tuned fields.
    #[arg(value = "<file>")]
    pub base: Option<PathBuf>,
    /// Probe candidate rules in a profile.
    pub probe_rules: bool,
    /// Prompt length in tokens for measurements.
    #[arg(value = "<n>")]
    pub prompt_tokens: Option<usize>,
    /// Output tokens generated per measurement.
    #[arg(value = "<n>")]
    pub tokens: Option<usize>,
    /// Concurrent request streams per measurement.
    #[arg(value = "<n>")]
    pub streams: Option<usize>,
    /// Restrict sweep to comma-separated knob names.
    #[arg(value = "<list>")]
    pub knobs: Vec<String>,
    /// Maximum candidate trials to run.
    #[arg(value = "<n>")]
    pub max_trials: Option<usize>,
    /// Skip paired ABBA final confirmation.
    pub no_abba: bool,
    /// Enable paired ABBA final confirmation.
    pub abba: bool,
    /// File path to write the winning overlay.
    #[arg(value = "<file>")]
    pub output: Option<PathBuf>,
    /// Print the final result as JSON.
    pub json: bool,
    /// Print raw kernel profiles, all active knobs, and every trial.
    pub verbose: bool,
    /// Extra script argument as key=value.
    #[arg(value = "<k=v>")]
    pub arg: Vec<String>,
    /// Flags for the local server and model load.
    #[arg(extra)]
    pub flags: Vec<String>,
}

impl Tune {
    pub(crate) fn into_args(self) -> Result<Args, Stop> {
        let mut out = Args {
            script: self.script,
            guest: self.guest,
            url: self.url,
            profile_only: self.profile_only,
            scope_rows: self.scope_rows,
            probe_rules: self.probe_rules,
            base: self.base,
            max_trials: self.max_trials,
            abba: !self.no_abba || self.abba,
            output: self.output,
            json: self.json,
            verbose: self.verbose,
            serve: self.flags,
            ..Args::default()
        };
        if let Some(raw) = self.target {
            if !matches!(raw.as_str(), "decode" | "prefill") {
                return Err(Stop::Failed(format!(
                    "invalid --target {raw:?}: want decode or prefill"
                )));
            }
            out.target = raw;
        }
        if let Some(n) = self.prompt_tokens {
            out.prompt_tokens = n;
        }
        if let Some(n) = self.tokens {
            out.tokens = n;
        }
        if let Some(n) = self.streams {
            out.streams = n;
        }
        for spec in split_list(&self.guard) {
            out.guards.push(parse_guard(spec)?);
        }
        for spec in split_list(&self.regime) {
            if spec == "auto" {
                out.regimes_auto = true;
            } else {
                out.regimes.push(parse_guard(spec)?);
            }
        }
        for stage in split_list(&self.stages) {
            if !STAGES.contains(&stage) {
                return Err(Stop::Failed(format!(
                    "invalid --stages {stage:?}: want {}",
                    STAGES.join(", ")
                )));
            }
            out.stages.push(stage.into());
        }
        for knob in split_list(&self.knobs) {
            out.knobs.push(knob.into());
        }
        for raw in &self.arg {
            let Some((k, v)) = raw.split_once('=') else {
                return Err(Stop::Failed(format!("invalid --arg {raw:?}: want key=val")));
            };
            let parsed = serde_json::from_str(v).unwrap_or_else(|_| Value::String(v.into()));
            out.extra.insert(k.into(), parsed);
        }
        if out.prompt_tokens == 0 || out.tokens == 0 || out.streams == 0 {
            return Err(Stop::Failed(
                "--prompt-tokens, --tokens, and --streams must be at least 1".into(),
            ));
        }
        Ok(out)
    }
}

/// Captures script output when the caller is not a terminal.
struct SharedSink(Rc<RefCell<Collect>>);

impl Sink for SharedSink {
    fn text(&mut self, piece: &str) {
        self.0.borrow_mut().text(piece);
    }

    fn record(&mut self, record: Value) {
        self.0.borrow_mut().record(record);
    }

    fn file(&mut self, path: &Path) {
        self.0.borrow_mut().file(path);
    }

    fn note(&mut self, text: &str) {
        self.0.borrow_mut().note(text);
    }
}

fn split_list(lists: &[String]) -> impl Iterator<Item = &str> {
    lists
        .iter()
        .flat_map(|l| l.split(','))
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

fn parse_usize(raw: &str, flag: &str) -> Result<usize, Stop> {
    raw.parse::<usize>()
        .map_err(|_| Stop::Failed(format!("invalid {flag} {raw:?}")))
}

fn parse_guard(raw: &str) -> Result<Guard, Stop> {
    let (dims, target) = match raw.split_once(':') {
        Some((d, t)) => (d, t),
        None => (raw, "decode"),
    };
    if !matches!(target, "decode" | "prefill") {
        return Err(Stop::Failed(format!(
            "invalid --guard target {target:?}: want decode or prefill"
        )));
    }
    let parts: Vec<&str> = dims.split('x').collect();
    if parts.len() != 3 {
        return Err(Stop::Failed(format!(
            "invalid --guard {raw:?}: want <prompt>x<tokens>x<streams>[:decode|prefill]"
        )));
    }
    let prompt_tokens = parse_usize(parts[0], "--guard")?;
    let tokens = parse_usize(parts[1], "--guard")?;
    let streams = parse_usize(parts[2], "--guard")?;
    if prompt_tokens == 0 || tokens == 0 || streams == 0 {
        return Err(Stop::Failed(format!(
            "invalid --guard {raw:?}: sizes must be at least 1"
        )));
    }
    Ok(Guard {
        prompt_tokens,
        tokens,
        streams,
        target: target.into(),
    })
}

impl Run<Option<Origin>> for Tune {
    fn run(self, origin: Option<Origin>, sink: &mut dyn Sink) -> Result<(), Error> {
        let mut args = self.into_args()?;
        let custom_script = args.script.is_some();
        #[cfg(feature = "tern")]
        let (tern_active, interactive_tty) = (
            tessera_tern::sink().is_some(),
            std::io::stderr().is_terminal() && std::io::stdout().is_terminal(),
        );
        #[cfg(not(feature = "tern"))]
        let (tern_active, interactive_tty) = (false, false);
        args.ui = sink.passthrough()
            && !args.json
            && !args.verbose
            && !args.profile_only
            && !custom_script
            && (tern_active || interactive_tty);
        args.tern = args.ui && tern_active;
        let (name, source) = load_source(args.script.as_deref())?;
        let guest = load_guest(args.guest.as_deref())?;
        let mut config = script_config(&args);
        let base = match &args.base {
            Some(path) => Some(
                std::fs::read_to_string(path)
                    .map_err(|e| Stop::Failed(format!("{}: {e}", path.display())))?,
            ),
            None => None,
        };
        // The journal header binds the base recipe by hash.
        config["base_text"] = base.clone().map_or(Value::Null, Value::String);
        let save = Save {
            output: args.output.clone(),
            base,
        };
        let journal = JournalPaths::of(&args.extra, args.output.as_deref())?;
        let (driver_sink, captured) = if sink.passthrough() {
            (Rc::new(RefCell::new(crate::task::terminal())), None)
        } else {
            let buf = Rc::new(RefCell::new(Collect::default()));
            let boxed: Box<dyn Sink> = Box::new(SharedSink(buf.clone()));
            (Rc::new(RefCell::new(boxed)), Some(buf))
        };
        #[cfg(feature = "tern")]
        let on_event: Option<EventSink> = if args.ui && !args.tern {
            let mut dash = ui::Dashboard::stdio();
            Some(Rc::new(RefCell::new(move |ev: &Value| dash.handle(ev))))
        } else {
            None
        };
        #[cfg(not(feature = "tern"))]
        let on_event: Option<EventSink> = None;
        let backend: Rc<dyn Backend> = match &args.url {
            Some(url) => {
                if !args.serve.is_empty() {
                    let flags = args.serve.join(" ");
                    return Err(
                        Stop::Failed(format!("unexpected flags with --url: {flags}")).into(),
                    );
                }
                Rc::new(RemoteBackend::new(url))
            }
            None => {
                let progress = sink.progress();
                let src = Source::open_or_kind(origin, Some("generate"), progress)?;
                let mut options = src.options(&args.serve)?;
                let max_streams = args
                    .guards
                    .iter()
                    .map(|g| g.streams)
                    .fold(args.streams, usize::max);
                enable_tune(&mut options, max_streams)?;
                Rc::new(LocalBackend(crate::task::load(options)?))
            }
        };
        let (save, journal) = (&save, &journal);
        let result = drive(
            &guest,
            &name,
            &source,
            &config,
            backend,
            save,
            journal,
            driver_sink,
            on_event,
        )?;
        if let Some(buf) = captured {
            let collected = buf.borrow();
            if !collected.text.is_empty() {
                sink.text(&collected.text);
            }
            for note in &collected.notes {
                sink.note(note);
            }
            for rec in &collected.records {
                sink.record(rec.clone());
            }
            for file in &collected.files {
                sink.file(file);
            }
            sink.record(result);
        } else if args.json {
            let pretty = serde_json::to_string_pretty(&result).unwrap_or_default();
            sink.text(&format!("{pretty}\n"));
        }
        Ok(())
    }
}

crate::task::register!(Tune, crate::task::OnOrigin<true>, "", false);

/// Enables `--tune` and sizes slots for `streams`.
pub(crate) fn enable_tune(
    options: &mut tessera_serve::start::Options,
    streams: usize,
) -> Result<(), Stop> {
    if !options.switch("--tune") {
        return Err(Stop::Failed("failed to enable --tune".into()));
    }
    options.slots = options.slots.max(streams);
    Ok(())
}

/// JSON configuration passed into the script's `run(config)`.
pub(crate) fn script_config(args: &Args) -> Value {
    let journal = JournalPaths::parse(&args.extra);
    let work = |list: &[Guard]| -> Vec<Value> {
        let row = |g: &Guard| json!({"prompt_tokens": g.prompt_tokens, "tokens": g.tokens, "streams": g.streams, "target": g.target});
        list.iter().map(row).collect()
    };
    json!({
        "profile_only": args.profile_only,
        "target": args.target,
        "scope_rows": args.scope_rows,
        "guards": work(&args.guards),
        "regimes": work(&args.regimes),
        "regimes_auto": args.regimes_auto,
        "stages": args.stages,
        "probe_rules": args.probe_rules,
        "prompt_tokens": args.prompt_tokens,
        "tokens": args.tokens,
        "streams": args.streams,
        "knobs": args.knobs,
        "max_trials": args.max_trials,
        "abba": args.abba,
        "json": args.json,
        "ui": args.ui,
        "tern": args.tern,
        "output_path": args.output.as_ref().map(|p| p.display().to_string()),
        "journal": journal.journal.map(|p| p.display().to_string()),
        "resume": journal.resume.is_some(),
        "args": args.extra,
    })
}

fn load_source(path: Option<&Path>) -> Result<(String, String), Stop> {
    match path {
        Some(path) => {
            let text = std::fs::read_to_string(path)
                .map_err(|e| Stop::Failed(format!("{}: {e}", path.display())))?;
            let name = path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| "tune.js".into());
            Ok((name, text))
        }
        None => Ok(("tune.js".into(), BUILTIN.into())),
    }
}

fn load_guest(path: Option<&Path>) -> Result<Guest, Stop> {
    match path {
        Some(path) => {
            let bytes = std::fs::read(path)
                .map_err(|e| Stop::Failed(format!("{}: {e}", path.display())))?;
            Guest::new(&bytes).map_err(|e| Stop::Failed(e.to_string()))
        }
        None => Guest::shared()
            .cloned()
            .map_err(|e| Stop::Failed(e.to_string())),
    }
}

/// Where `save` writes, and the recipe it completes.
#[derive(Clone, Debug, Default)]
pub(crate) struct Save {
    pub output: Option<PathBuf>,
    pub base: Option<String>,
}

/// Callback receiving structured live events from `search.js`.
pub(crate) type EventHandler = RefCell<dyn FnMut(&Value)>;

/// Shared handle to a live event callback.
pub(crate) type EventSink = Rc<EventHandler>;

/// Runs `source` inside QuickJS and forwards live events to `on_event`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn drive(
    guest: &Guest,
    name: &str,
    source: &str,
    config: &Value,
    backend: Rc<dyn Backend>,
    save: &Save,
    journal: &JournalPaths,
    sink: Rc<RefCell<Box<dyn Sink>>>,
    on_event: Option<EventSink>,
) -> Result<Value, Stop> {
    let save = save.clone();
    let journal = journal.clone();
    let explain_spots = Cell::new(false);
    let t0 = Instant::now();
    let host: Host = Rc::new(RefCell::new(move |call: &str, args: Value| {
        if call == "clock" {
            return Ok(json!(t0.elapsed().as_secs_f64()));
        }
        let mut sink = sink.borrow_mut();
        dispatch(
            call,
            args,
            backend.as_ref(),
            &explain_spots,
            &save,
            &journal,
            &mut **sink,
            on_event.as_deref(),
        )
    }));
    let limits = Limits {
        fuel: 1 << 44,
        ..Limits::default()
    };
    let mut script = Script::with_host(guest, name, source, limits, Some(host))
        .map_err(|e| Stop::Failed(e.to_string()))?;
    script
        .call("run", config, &mut [])
        .map_err(|e| Stop::Failed(e.to_string()))
}

#[allow(clippy::too_many_arguments)]
fn dispatch(
    name: &str,
    mut args: Value,
    backend: &dyn Backend,
    explain_spots: &Cell<bool>,
    save: &Save,
    journal: &JournalPaths,
    sink: &mut dyn Sink,
    on_event: Option<&EventHandler>,
) -> Result<Value, String> {
    match name {
        "schema" => {
            let out = backend.schema()?;
            explain_spots.set(
                out.get("explain_spots")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
            );
            Ok(out)
        }
        "recipe" => wait_recipe(backend, &args),
        "explain" => {
            let keep = spots_flag(&mut args, explain_spots);
            let mut out = bound_call(backend, &mut args, |a| backend.explain(a))?;
            if !keep {
                strip_spots(&mut out);
            }
            Ok(out)
        }
        "apply" => {
            let keep = spots_flag(&mut args, explain_spots);
            let mut out = apply_and_wait(backend, &args)?;
            if !keep {
                for key in ["lowered", "draft_lowered"] {
                    if let Some(v) = out.get_mut(key) {
                        strip_spots(v);
                    }
                }
            }
            Ok(out)
        }
        "measure" => {
            let keep = take_flag(&mut args, "ranks");
            let mut out = bound_call(backend, &mut args, |a| backend.measure(a))?;
            if !keep && let Some(map) = out.as_object_mut() {
                map.remove("ranks");
            }
            Ok(out)
        }
        "save" => save_recipe(&args, save),
        "journal_read" => journal_read(journal),
        "journal_commit" => journal_commit(journal, &args),
        "journal_append" => journal_append(journal, &args),
        "say" => {
            sink.text(&text_arg(&args)?);
            Ok(Value::Null)
        }
        "note" => {
            sink.note(&text_arg(&args)?);
            Ok(Value::Null)
        }
        "record" => {
            sink.record(args);
            Ok(Value::Null)
        }
        "event" => {
            if let Some(cb) = on_event {
                (cb.borrow_mut())(&args);
            } else {
                #[cfg(feature = "tern")]
                let _ = tessera_tern::tune_event(&args);
            }
            Ok(Value::Null)
        }
        other => Err(format!("unknown tune host call `{other}`")),
    }
}

/// Takes the `spots` flag. Spot-capable servers then omit spots.
fn spots_flag(args: &mut Value, explain_spots: &Cell<bool>) -> bool {
    let keep = take_flag(args, "spots");
    if !keep
        && explain_spots.get()
        && let Some(map) = args.as_object_mut()
    {
        map.insert("spots".into(), Value::Bool(false));
    }
    keep
}

fn take_flag(args: &mut Value, key: &str) -> bool {
    args.as_object_mut()
        .and_then(|m| m.remove(key))
        .and_then(|v| v.as_bool())
        .unwrap_or(false)
}

fn strip_spots(report: &mut Value) {
    let drop_one = |v: &mut Value| {
        if let Some(m) = v.as_object_mut() {
            m.remove("spots");
            m.remove("step_us");
        }
    };
    if let Some(dec) = report.get_mut("decode") {
        if let Some(list) = dec.as_array_mut() {
            list.iter_mut().for_each(drop_one);
        } else {
            drop_one(dec);
        }
    }
    if let Some(pf) = report.get_mut("prefill") {
        drop_one(pf);
    }
    if let Some(draft) = report.get_mut("draft") {
        strip_spots(draft);
    }
}

fn text_arg(args: &Value) -> Result<String, String> {
    match args {
        Value::String(s) => Ok(s.clone()),
        Value::Object(m) => m
            .get("text")
            .and_then(Value::as_str)
            .map(String::from)
            .ok_or_else(|| "expected string or {\"text\": \"...\"}".into()),
        _ => Err("expected string or {\"text\": \"...\"}".into()),
    }
}

/// Applies `ask` and waits, bounded, until exactly its reload settles.
fn bound_call(
    backend: &dyn Backend,
    args: &mut Value,
    call: impl FnOnce(&Value) -> Result<Value, String>,
) -> Result<Value, String> {
    let limit = args
        .as_object_mut()
        .and_then(|m| m.remove("timeout_s"))
        .and_then(|v| v.as_f64())
        .filter(|s| *s > 0.0 && *s < 1e9);
    if let Some(s) = limit {
        backend.bound(Some(Instant::now() + Duration::from_secs_f64(s)));
    }
    let res = call(args);
    if limit.is_some() {
        backend.bound(None);
    }
    res
}

fn poll_settle(
    backend: &dyn Backend,
    want: u64,
    deadline: Instant,
    limit: Duration,
) -> Result<Value, String> {
    let late = || format!("reload #{want} did not settle within {limit:?}");
    loop {
        if Instant::now() >= deadline {
            return Err(late());
        }
        let s = backend.recipe().map_err(|e| format!("{}: {e}", late()))?;
        if s.get("closed") == Some(&Value::Bool(true)) {
            let why = s.get("error").and_then(Value::as_str).unwrap_or("closed");
            return Err(format!("reload worker stopped: {why}"));
        }
        let num = |k: &str| s.get(k).and_then(Value::as_u64);
        let id = num("load_id").or_else(|| num("loads"));
        let idle = s.get("applying") == Some(&Value::Bool(false));
        match id {
            Some(i) if i > want => {
                return Err(format!("reload superseded: load {i}, wanted {want}"));
            }
            Some(i) if idle && i == want => return Ok(s),
            None if idle => return Err("reload did not settle: status has no load_id".into()),
            _ => sleep(POLL),
        }
    }
}

fn wait_recipe(backend: &dyn Backend, args: &Value) -> Result<Value, String> {
    let Some(secs) = args
        .get("wait_s")
        .and_then(Value::as_f64)
        .filter(|s| *s > 0.0 && *s < 1e9)
    else {
        return backend.recipe();
    };
    let want = args
        .get("wait_load_id")
        .and_then(Value::as_u64)
        .ok_or("recipe wait requires wait_load_id")?;
    let limit = Duration::from_secs_f64(secs);
    let deadline = Instant::now() + limit;
    backend.bound(Some(deadline));
    let out = poll_settle(backend, want, deadline, limit);
    backend.bound(None);
    out
}

fn apply_and_wait(backend: &dyn Backend, args: &Value) -> Result<Value, String> {
    let wait = args.get("wait").and_then(Value::as_bool).unwrap_or(true);
    let mut ask = args.clone();
    if let Some(map) = ask.as_object_mut() {
        map.remove("wait");
        map.remove("timeout_s");
    }
    let limit = args.get("timeout_s").and_then(Value::as_f64);
    let limit = Duration::from_secs_f64(limit.filter(|s| *s > 0.0 && *s < 1e9).unwrap_or(600.0));
    let deadline = Instant::now() + limit;
    backend.bound(Some(deadline));
    let out = settle(backend, &ask, wait, deadline, limit);
    backend.bound(None);
    out
}

fn settle(
    backend: &dyn Backend,
    ask: &Value,
    wait: bool,
    deadline: Instant,
    limit: Duration,
) -> Result<Value, String> {
    let started = backend.apply(ask)?;
    if !wait || started.get("applying") == Some(&Value::Bool(false)) {
        return Ok(started);
    }
    // A reload id is required to prove this reload finished.
    let want = started
        .get("load_id")
        .and_then(Value::as_u64)
        .ok_or("reload did not settle: apply reply has no load_id")?;
    let state = poll_settle(backend, want, deadline, limit)?;
    let field = |k: &str| state.get(k).cloned().unwrap_or(Value::Null);
    // A failed reload settles on nothing the script may adopt.
    let failed = !field("error").is_null();
    let kept = |k: &str| if failed { Value::Null } else { field(k) };
    let from = |k: &str| started.get(k).cloned().unwrap_or(Value::Null);
    Ok(json!({
        "lowered": from("lowered"),
        "draft_lowered": from("draft_lowered"),
        "live": from("live"),
        "load_id": want,
        "recipe": field("recipe"),
        "loads": field("loads"),
        "seconds": field("seconds"),
        "error": field("error"),
        "closed": field("closed"),
        "recovered": field("recovered"),
        "settled_recipe": kept("recipe"),
        "settled_draft": kept("draft"),
        "draft_custom": kept("draft_custom"),
    }))
}

/// Writes tuned fields as `recipe.toml`, or JSON for `.json`.
pub(crate) fn save_recipe(args: &Value, save: &Save) -> Result<Value, String> {
    let lower = match (args.get("lower"), args.get("shape")) {
        (Some(lower), _) => lower.clone(),
        (None, Some(shape)) => json!({ "shape": shape }),
        (None, None) => return Err("save expects {\"lower\": {...}} or {\"shape\": [...]}".into()),
    };
    let serve = args.get("serve").cloned().unwrap_or_else(|| json!({}));
    let mut body = json!({ "lower": lower, "serve": serve });
    if let Some(draft) = args.get("draft") {
        body["draft"] = draft.clone();
    }
    let output = save.output.as_deref();
    let want_json = args
        .get("format")
        .and_then(Value::as_str)
        .is_some_and(|f| f.eq_ignore_ascii_case("json"))
        || output
            .and_then(|p| p.extension())
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("json"));
    let text = if want_json {
        format!(
            "{}\n",
            serde_json::to_string_pretty(&body).map_err(|e| e.to_string())?
        )
    } else {
        tessera_recipe::tuned_toml(save.base.as_deref(), &body).map_err(|e| e.to_string())?
    };
    let saved_path = match output {
        Some(path) => {
            write_atomic(path, &text).map_err(|e| format!("{}: {e}", path.display()))?;
            Value::String(path.display().to_string())
        }
        None => Value::Null,
    };
    Ok(json!({ "path": saved_path, "text": text }))
}

/// In-process backend backed by a loaded `--tune` model slot.
struct LocalBackend(Slot);

impl LocalBackend {
    fn tuner(&self) -> Result<&dyn tessera_tasks::api::Tune, String> {
        crate::task::model(&self.0)
            .tune
            .as_deref()
            .ok_or_else(|| "model was not loaded with --tune".into())
    }
}

impl Backend for LocalBackend {
    fn schema(&self) -> Result<Value, String> {
        Ok(self.tuner()?.schema())
    }

    fn recipe(&self) -> Result<Value, String> {
        Ok(self.tuner()?.recipe())
    }

    fn explain(&self, ask: &Value) -> Result<Value, String> {
        let bytes = serde_json::to_vec(ask).map_err(|e| e.to_string())?;
        self.tuner()?.explain(&bytes)
    }

    fn apply(&self, ask: &Value) -> Result<Value, String> {
        let bytes = serde_json::to_vec(ask).map_err(|e| e.to_string())?;
        self.tuner()?.apply(&bytes)
    }

    fn measure(&self, ask: &Value) -> Result<Value, String> {
        let m = crate::task::model(&self.0);
        let generator = m
            .generator
            .as_deref()
            .ok_or("loaded model does not generate")?;
        let bytes = serde_json::to_vec(ask).map_err(|e| e.to_string())?;
        self.tuner()?.measure(&bytes, m.tokens.as_ref(), generator)
    }
}

/// Remote HTTP backend talking to `tesserax serve --tune`.
struct RemoteBackend {
    base: String,
    agent: ureq::Agent,
    deadline: Cell<Option<Instant>>,
}

/// Read timeout for status calls outside an apply wait.
const STATUS_TIMEOUT: Duration = Duration::from_secs(600);

/// Read timeout for one measurement.
const MEASURE_TIMEOUT: Duration = Duration::from_secs(3600);

impl RemoteBackend {
    fn new(url: &str) -> Self {
        let base = url
            .trim_end_matches('/')
            .trim_end_matches("/v1")
            .to_string();
        let agent = tessera_http::client::builder()
            .timeout_connect(Duration::from_secs(15))
            .build();
        let deadline = Cell::new(None);
        Self {
            base,
            agent,
            deadline,
        }
    }

    /// Time left before the apply deadline, else `fallback`.
    fn left(&self, fallback: Duration) -> Duration {
        let left = |d: Instant| d.saturating_duration_since(Instant::now());
        let t = self.deadline.get().map_or(fallback, left);
        t.max(Duration::from_millis(1))
    }

    fn get(&self, path: &str) -> Result<Value, String> {
        let url = format!("{}{path}", self.base);
        let req = self.agent.get(&url).timeout(self.left(STATUS_TIMEOUT));
        read_http(req.call())
    }

    fn post(&self, path: &str, body: &Value, limit: Duration) -> Result<Value, String> {
        let url = format!("{}{path}", self.base);
        read_http(self.agent.post(&url).timeout(limit).send_json(body.clone()))
    }
}

fn read_http(resp: Result<ureq::Response, ureq::Error>) -> Result<Value, String> {
    match resp {
        Ok(ok) => ok.into_json::<Value>().map_err(|e| e.to_string()),
        Err(ureq::Error::Status(code, resp)) => {
            let text = resp.into_string().unwrap_or_default();
            if let Ok(val) = serde_json::from_str::<Value>(&text)
                && let Some(msg) = val.pointer("/error/message").and_then(Value::as_str)
            {
                return Err(format!("HTTP {code}: {msg}"));
            }
            Err(format!("HTTP {code}: {text}"))
        }
        Err(ureq::Error::Transport(e)) => Err(e.to_string()),
    }
}

impl Backend for RemoteBackend {
    fn schema(&self) -> Result<Value, String> {
        self.get("/tune/schema")
    }

    fn recipe(&self) -> Result<Value, String> {
        self.get("/tune/recipe")
    }

    fn explain(&self, ask: &Value) -> Result<Value, String> {
        self.post("/tune/explain", ask, self.left(STATUS_TIMEOUT))
    }

    fn apply(&self, ask: &Value) -> Result<Value, String> {
        let out = self.post("/tune/apply", ask, self.left(STATUS_TIMEOUT));
        // A lost reply leaves the reload outcome unknown.
        out.map_err(|e| {
            if e.starts_with("HTTP ") {
                e
            } else {
                format!("reload did not settle: {e}")
            }
        })
    }

    fn measure(&self, ask: &Value) -> Result<Value, String> {
        self.post("/tune/measure", ask, self.left(MEASURE_TIMEOUT))
    }

    fn bound(&self, deadline: Option<Instant>) {
        self.deadline.set(deadline);
    }
}
