//! Where the model comes from, and the options it gives.

use include_dir::{Dir, include_dir};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tessera_engine::progress::Progress;
use tessera_engine::wasm::{Module, Trace};
use tessera_recipe::kindling::Machine;
use tessera_recipe::v2::{self, Ask, Bundle, OverlayDoc};
use tessera_recipe::{Catalog, Files, Miss, Pick, Recipe};
use tessera_serve::start::Options;

/// Why a run stops early.
#[derive(Debug)]
pub enum Stop {
    Usage,
    /// The task list, after a message if given.
    Tasks(Option<String>),
    Failed(String),
    /// A child process exited with this status code.
    Code(u8),
}

impl std::fmt::Display for Stop {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Stop::Usage | Stop::Tasks(None) => f.write_str("bad usage"),
            Stop::Tasks(Some(text)) | Stop::Failed(text) => f.write_str(text),
            Stop::Code(code) => write!(f, "exited with status {code}"),
        }
    }
}

impl std::error::Error for Stop {}

impl From<tessera_recipe::Error> for Stop {
    fn from(e: tessera_recipe::Error) -> Self {
        Stop::Failed(e.to_string())
    }
}

/// Schema v2 overlay and ask selectors attached to `--recipe`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct V2Select {
    pub overlays: Vec<String>,
    pub ask: Ask,
}

impl V2Select {
    /// Whether no v2 selectors were given.
    pub fn is_empty(&self) -> bool {
        self.overlays.is_empty() && self.ask.is_empty()
    }
}

/// Where the model comes from.
pub enum Origin {
    Recipe(String),
    Model(String),
    /// `owner/name` or `owner/name@revision` on Hugging Face.
    Hub(String),
    /// A recipe built into tesserax, by catalog name.
    Builtin(&'static str),
    /// A catalog family's first pick that fits this machine.
    Catalog(String),
    /// A recipe from kindlingai/recipes, as `<model>[:<backend>][:<N>x][@<ref>]`.
    Kindling(String),
    /// A recipe with an explicit `--profile <name>` selection.
    Profiled(Box<Origin>, String),
    /// A recipe with v2 overlay or ask overrides.
    Selected(Box<Origin>, V2Select),
    /// A recipe paired with overriding weights.
    Paired(Box<Origin>, Box<Origin>),
}

/// One TOML file per built-in recipe, keyed by stem.
static RECIPES: Dir = include_dir!("$CARGO_MANIFEST_DIR/recipe");

/// Default built-in recipe name.
const DEFAULT: &str = "gemma-4-e4b";

/// Default kindling recipe for each `task <name>`.
pub(crate) const TASK_DEFAULTS: &[(&str, &str)] = &[
    ("ask", "kindling:gemma-4-e4b"),
    ("chat", "kindling:gemma-4-e4b"),
    ("embed", "kindling:embeddinggemma-2"),
    ("image", "kindling:qwen-image-2.1"),
    ("tag", "kindling:spacy"),
    ("transcribe", "kindling:qwen3-asr-1.7b"),
];

/// Default recipe spec for `task <name>`, if any.
pub(crate) fn task_default(name: &str) -> Option<&'static str> {
    TASK_DEFAULTS
        .iter()
        .find(|(task, _)| *task == name)
        .map(|(_, spec)| *spec)
}

/// Default origin for `task <name>`, if any.
pub(crate) fn default_origin(name: &str) -> Option<Origin> {
    task_default(name).map(|spec| recipe_origin(spec.to_string()))
}

/// Built-in recipes by name, default first, then sorted.
pub(crate) fn builtins() -> Vec<(&'static str, &'static str)> {
    let mut out = Vec::new();
    for file in RECIPES.files() {
        let Some(name) = file.path().file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        if file.path().extension().and_then(|e| e.to_str()) != Some("toml") {
            continue;
        }
        let Some(text) = file.contents_utf8() else {
            continue;
        };
        out.push((name, text));
    }
    out.sort_by_key(|(name, _)| (*name != DEFAULT, *name));
    out
}

/// The `--recipe` prefix that names a model catalog family.
pub(crate) const CATALOG_PREFIX: &str = "catalog:";

/// The `--recipe` prefix that names a kindlingai/recipes model.
pub(crate) const KINDLING_PREFIX: &str = "kindling:";

/// Catalog recipe `name`.
pub fn builtin(name: &str) -> Option<Result<Recipe, Stop>> {
    let (_, text) = builtins().into_iter().find(|(n, _)| *n == name)?;
    let path = PathBuf::from(format!("builtin/{name}.toml"));
    Some(Recipe::parse(text, &path).map_err(Stop::from))
}

/// Whether `name` is a catalog family and no path.
fn family_named(name: &str) -> bool {
    let plain = !name.contains(['/', ':', '#']) && !Path::new(name).exists();
    plain && Catalog::current().families.iter().any(|f| f.family == name)
}

/// Catalog family `name`'s first pick that fits this machine.
pub fn choose(name: &str) -> Result<(&'static Pick, Recipe), Stop> {
    let none = || Stop::Failed(format!("{name:?} is not in the model catalog"));
    let family = Catalog::current().find(name).ok_or_else(none)?;
    let available = crate::size::available();
    let version = release();
    family.pick(version, available).map_err(|miss| match miss {
        Miss::Memory(least) => Stop::Failed(format!(
            "{} needs {:.1} GB for its weights and this machine has {:.1} GB: \
             pick a smaller model",
            family.family,
            gb(least),
            gb(available)
        )),
        Miss::Version => Stop::Failed(format!(
            "{}'s best pick for this machine needs a newer tesserax than {}: \
             upgrade tesserax",
            family.family,
            env!("CARGO_PKG_VERSION")
        )),
    })
}

/// The version of a build the release tool never stamped.
const UNSTAMPED: &str = "0.1.0";

/// This build's release number. Unstamped builds skip version gates.
pub(crate) fn release() -> Option<&'static str> {
    Some(env!("CARGO_PKG_VERSION")).filter(|v| *v != UNSTAMPED)
}

/// Caps `m.room_bytes` to a `TESSERA_MEMORY` byte budget.
pub(crate) fn cap_room(m: &mut v2::Machine, memory: tessera_engine::Memory) {
    if let tessera_engine::Memory::Bytes(budget) = memory {
        m.room_bytes = m.room_bytes.min(budget);
    }
}

/// Builds a v2 machine description from probed hardware specs.
pub(crate) fn v2_machine(
    specs: &crate::size::Specs,
    nodes: Option<u32>,
    fabric: Option<String>,
    bundle: Option<&Bundle>,
    memory: tessera_engine::Memory,
) -> Result<v2::Machine, tessera_recipe::Error> {
    let want_backend = bundle.and_then(|b| b.spec_backend.as_deref());
    let switched = want_backend.is_some_and(|b| b != specs.backend);
    let backend = want_backend.unwrap_or(&specs.backend).to_string();
    let synth = match switched {
        true => Some(synthetic(&backend, "", None, specs.host[0])?),
        false => None,
    };
    let shares = match &synth {
        Some(s) => s.shares_host_memory,
        None => specs.integrated,
    };
    let (device_arch, device) = match switched {
        true => (String::new(), String::new()),
        false => (
            kindling_arch(&backend, &specs.arch).into(),
            specs.name.clone(),
        ),
    };
    let nodes = nodes
        .or_else(|| bundle.and_then(|b| b.spec_count).map(|n| n as u32))
        .unwrap_or(1)
        .max(1);
    let (dev_mem, room) = match synth {
        Some(s) if s.shares_host_memory => (s.device_memory_bytes, s.room_bytes),
        _ => (specs.memory, crate::size::room(specs)),
    };
    let mut m = v2::Machine {
        backend,
        device_arch,
        device,
        nodes,
        fabric,
        shares_host_memory: shares,
        device_memory_bytes: dev_mem,
        host_memory_bytes: specs.host[0],
        room_bytes: room,
        host_room_bytes: specs.host[1],
        reserve_bytes: None,
        tesserax: release().map(String::from),
    };
    cap_room(&mut m, memory);
    Ok(m)
}

/// A machine for `backend` with `bytes` of memory, from `resolve.js`.
pub(crate) fn synthetic(
    backend: &str,
    arch: &str,
    shares: Option<bool>,
    bytes: u64,
) -> Result<v2::Machine, tessera_recipe::Error> {
    v2::synthetic_machine(&v2::Synthetic {
        backend: backend.into(),
        device_arch: arch.into(),
        memory_gib: bytes as f64 / (1u64 << 30) as f64,
        shares_host_memory: shares,
        ..Default::default()
    })
}

/// Architecture matched against `kindlingai/recipes` entries.
pub(crate) fn kindling_arch<'a>(backend: &str, arch: &'a str) -> &'a str {
    if backend == "host" || arch == "cpu" {
        std::env::consts::ARCH
    } else {
        arch
    }
}

/// Memory bytes for picking a `kindling:` recipe.
pub(crate) fn kindling_bytes(spec: &str, specs: &crate::size::Specs) -> u64 {
    let host = tessera_recipe::kindling::Spec::parse(spec)
        .ok()
        .and_then(|s| s.backend)
        .is_some_and(|b| b == "host");
    match host {
        true => specs.host[1],
        false => crate::size::room(specs),
    }
}

/// The kindlingai/recipes v1 recipe `spec` names for this machine.
fn kindling_v1(spec: &str, cache: Option<&Path>) -> Result<Recipe, Stop> {
    let specs = crate::size::specs(&tessera_frontend_settings::read());
    let machine = Machine {
        backend: &specs.backend,
        arch: kindling_arch(&specs.backend, &specs.arch),
        version: release(),
        bytes: kindling_bytes(spec, &specs),
    };
    Ok(tessera_recipe::kindling::open_v1(spec, &machine, cache)?)
}

/// Bytes in decimal GB.
pub fn gb(bytes: u64) -> f64 {
    bytes as f64 / 1e9
}

/// A recipe's kind: its serve task, or text generation.
pub fn kind(r: &Recipe) -> &str {
    r.serve
        .get("task")
        .and_then(|v| v.as_str())
        .unwrap_or("generate")
}

/// Every catalog recipe that reads.
pub fn catalog() -> Vec<Recipe> {
    let read = |(name, _): (&str, &str)| builtin(name)?.ok();
    builtins().into_iter().filter_map(read).collect()
}

/// The default recipe's name and Hugging Face repository.
pub(crate) fn default_model() -> String {
    let Some(Ok(recipe)) = builtin(DEFAULT) else {
        return DEFAULT.into();
    };
    let hf = recipe.weights.hf.unwrap_or_default();
    let repo = hf.split('@').next().unwrap_or_default();
    format!("{} from {repo}", recipe.name)
}

/// The repository in a `--model hf:<owner>/<name>[@<revision>]` value.
fn hub_spec(value: &str) -> Option<Result<String, Stop>> {
    let spec = value.strip_prefix("hf:")?;
    let (repo, revision) = spec.split_once('@').unwrap_or((spec, "main"));
    let valid = |part: &str| !part.is_empty() && !part.contains(['/', '@']);
    let named = matches!(repo.split_once('/'), Some((o, n)) if valid(o) && valid(n));
    Some(if named && !revision.is_empty() {
        Ok(spec.to_string())
    } else {
        Err(Stop::Failed(format!(
            "{value}: use hf:<owner>/<name>[@<revision>]"
        )))
    })
}

/// Parses one `--recipe` value into an origin.
fn recipe_origin(value: String) -> Origin {
    if !Path::new(&value).exists()
        && let Some((name, _)) = builtins().into_iter().find(|(n, _)| *n == value)
    {
        return Origin::Builtin(name);
    }
    if let Some(family) = value.strip_prefix(CATALOG_PREFIX) {
        return Origin::Catalog(family.into());
    }
    if family_named(&value) {
        return Origin::Catalog(value);
    }
    if let Some(spec) = value.strip_prefix(KINDLING_PREFIX) {
        return Origin::Kindling(spec.into());
    }
    Origin::Recipe(value)
}

/// Parses one `TESSERA_ROUTER_MODEL` value into an origin.
pub(crate) fn router_origin(value: &str) -> Result<Origin, Stop> {
    if let Some(spec) = hub_spec(value) {
        return Ok(Origin::Hub(spec?));
    }
    let origin = recipe_origin(value.to_string());
    let path = Path::new(value);
    let is_recipe = path.join("recipe.toml").is_file()
        || (path.is_file()
            && path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("toml")));
    if matches!(origin, Origin::Recipe(_)) && !value.starts_with("git+") && !is_recipe {
        return Ok(Origin::Model(value.to_string()));
    }
    Ok(origin)
}

/// Top-level peer-to-peer CLI flags.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct P2pFlags {
    pub no_p2p: bool,
    pub p2p_seed: bool,
}

/// Splits out the model flags, up to `--`.
pub fn split(given: &[String]) -> Result<(Option<Origin>, Vec<String>), Stop> {
    let (origin, _, rest) = split_flags(given)?;
    Ok((origin, rest))
}

/// Splits out model and peer-to-peer flags, up to `--`.
pub(crate) fn split_flags(
    given: &[String],
) -> Result<(Option<Origin>, P2pFlags, Vec<String>), Stop> {
    let (mut recipe, mut model, mut profile) = (None, None, None);
    let mut select = V2Select::default();
    let mut p2p = P2pFlags::default();
    let mut rest = Vec::new();
    let mut args = given.iter();
    while let Some(arg) = args.next() {
        if arg == "--" || arg == "--also" {
            rest.push(arg.clone());
            rest.extend(args.by_ref().cloned());
            break;
        }
        if arg == "--no-p2p" {
            p2p.no_p2p = true;
            continue;
        }
        if arg == "--p2p-seed" {
            p2p.p2p_seed = true;
            continue;
        }
        let pre_slots = arg == "--slots" && rest.is_empty();
        let top = matches!(
            arg.as_str(),
            "--recipe" | "--model" | "--profile" | "--recipe-overlay" | "--variant" | "--component"
        );
        if !top && !pre_slots {
            rest.push(arg.clone());
            continue;
        }
        let value = args.next().ok_or(Stop::Usage)?.clone();
        match arg.as_str() {
            // A directory or source wins over a catalog name.
            "--recipe" => {
                if recipe.replace(recipe_origin(value)).is_some() {
                    return Err(Stop::Usage);
                }
            }
            "--profile" => {
                if value.is_empty() || profile.replace(value).is_some() {
                    return Err(Stop::Usage);
                }
            }
            "--recipe-overlay" => {
                if value.is_empty() {
                    return Err(Stop::Usage);
                }
                select.overlays.push(value);
            }
            "--variant" => {
                if value.is_empty() || select.ask.variant.replace(value).is_some() {
                    return Err(Stop::Usage);
                }
            }
            "--component" => {
                let (name, rung) = parse_comp(&value)?;
                select.ask.components.insert(name, rung);
            }
            "--slots" => {
                let n = value.parse::<u32>().ok().filter(|&n| n >= 1);
                let Some(n) = n else {
                    return Err(Stop::Usage);
                };
                if select.ask.slots.replace(n).is_some() {
                    return Err(Stop::Usage);
                }
            }
            _ => {
                let found = match hub_spec(&value) {
                    Some(spec) => Origin::Hub(spec?),
                    None => Origin::Model(value),
                };
                if model.replace(found).is_some() {
                    return Err(Stop::Usage);
                }
            }
        }
    }
    let recipe = match (recipe, select.is_empty()) {
        (Some(r), false) => Some(Origin::Selected(Box::new(r), select)),
        (Some(r), true) => Some(r),
        (None, false) => {
            return Err(Stop::Failed(
                "--recipe-overlay, --variant, --component, and --slots require --recipe".into(),
            ));
        }
        (None, true) => None,
    };
    let recipe = match (recipe, profile) {
        (Some(r), Some(p)) => Some(Origin::Profiled(Box::new(r), p)),
        (Some(r), None) => Some(r),
        (None, Some(_)) => {
            return Err(Stop::Failed("--profile requires --recipe".into()));
        }
        (None, None) => None,
    };
    let origin = match (recipe, model) {
        (Some(r), Some(m)) => Some(Origin::Paired(Box::new(r), Box::new(m))),
        (Some(o), None) | (None, Some(o)) => Some(o),
        (None, None) => None,
    };
    Ok((origin, p2p, rest))
}

/// Parses one `--component <name>=<rung>` flag value.
fn parse_comp(value: &str) -> Result<(String, String), Stop> {
    let Some((name, rung)) = value.split_once('=') else {
        return Err(Stop::Failed(format!(
            "invalid --component `{value}`: use <name>=<rung|none>"
        )));
    };
    if name.is_empty() || rung.is_empty() {
        return Err(Stop::Failed(format!(
            "invalid --component `{value}`: use <name>=<rung|none>"
        )));
    }
    Ok((name.to_string(), rung.to_string()))
}

/// Unwraps explicit `--profile` and v2 selectors from a recipe origin.
pub(crate) fn unwrap_origin(mut origin: &Origin) -> (&Origin, Option<&str>, V2Select) {
    let mut profile = None;
    let mut select = V2Select::default();
    loop {
        match origin {
            Origin::Profiled(inner, name) => {
                profile = Some(name.as_str());
                origin = inner.as_ref();
            }
            Origin::Selected(inner, sel) => {
                select = sel.clone();
                origin = inner.as_ref();
            }
            other => return (other, profile, select),
        }
    }
}

/// Unwraps an explicit `--profile` selector from a recipe origin.
pub(crate) fn unwrap_profile(origin: &Origin) -> (&Origin, Option<&str>) {
    let (inner, profile, _) = unwrap_origin(origin);
    (inner, profile)
}

/// Reads a single `--flag <value>` pair from `flags`.
fn flag_value(flags: &[String], name: &str) -> Option<String> {
    let idx = flags.iter().position(|f| f == name)?;
    flags.get(idx + 1).cloned()
}

/// Reads cluster interconnect fabric from serve flags, if given.
pub(crate) fn fabric_flag(flags: &[String]) -> Option<String> {
    if let Some(shape) = flag_value(flags, "--mentat-shape") {
        return Some(shape);
    }
    if flags.iter().any(|f| f == "--ring") {
        return Some("ring".into());
    }
    if flags.iter().any(|f| f == "--verbs") {
        return Some("mesh".into());
    }
    None
}

/// Counts ranks given by `--peers`, `--ranks`, or mentat env.
pub(crate) fn peers_count(flags: &[String]) -> Option<u32> {
    if let Some(idx) = flags.iter().position(|f| f == "--peers")
        && let Some(val) = flags.get(idx + 1)
    {
        let n = val.split(',').filter(|s| !s.trim().is_empty()).count();
        return (n > 0).then_some(n as u32);
    }
    if let Some(idx) = flags.iter().position(|f| f == "--ranks")
        && let Some(val) = flags.get(idx + 1)
    {
        return val.parse::<u32>().ok().filter(|&n| n > 0);
    }
    let env = tessera_frontend_settings::mentat();
    let active = env.addr.is_some() || flags.iter().any(|f| f == "--mentat");
    active.then(|| env.ranks.filter(|&n| n > 0)).flatten()
}

/// Opened v1 or v2 recipe state.
pub(crate) enum OpenedRecipe {
    V1 {
        recipe: Box<Recipe>,
        profile: Option<String>,
    },
    V2(Box<V2State>),
}

/// Loaded v2 bundle, extra overlays, and base ask.
#[derive(Clone, Debug)]
pub(crate) struct V2State {
    pub bundle: Bundle,
    pub extra: Vec<OverlayDoc>,
    pub ask: Ask,
}

/// Opens a v1 or v2 recipe from `origin`.
pub(crate) fn open_any(origin: &Origin) -> Result<Option<OpenedRecipe>, Stop> {
    let cache = tessera_frontend_settings::read().recipes;
    let side = recipe_side(origin);
    open_side(side, cache.as_deref())
}

fn recipe_side(origin: &Origin) -> Option<&Origin> {
    match origin {
        Origin::Paired(r, _) => Some(r.as_ref()),
        Origin::Profiled(_, _)
        | Origin::Selected(_, _)
        | Origin::Recipe(_)
        | Origin::Builtin(_)
        | Origin::Catalog(_)
        | Origin::Kindling(_) => Some(origin),
        Origin::Model(_) | Origin::Hub(_) => None,
    }
}

fn reject_v2_flags(select: &V2Select, label: &str) -> Result<(), Stop> {
    if !select.overlays.is_empty()
        || select.ask.variant.is_some()
        || !select.ask.components.is_empty()
    {
        return Err(Stop::Failed(format!(
            "{label} is a v1 recipe and does not support --recipe-overlay, --variant, or --component"
        )));
    }
    Ok(())
}

fn finish_v2(
    bundle: Bundle,
    profile: Option<&str>,
    select: V2Select,
    cache: Option<&Path>,
) -> Result<OpenedRecipe, Stop> {
    if profile.is_some() {
        return Err(Stop::Failed(
            "--profile applies to v1 recipes: use --variant or --component".into(),
        ));
    }
    let mut extra = Vec::with_capacity(select.overlays.len());
    for spec in &select.overlays {
        extra.push(v2::load_overlay(spec, bundle.model_id(), cache)?);
    }
    Ok(OpenedRecipe::V2(Box::new(V2State {
        bundle,
        extra,
        ask: select.ask,
    })))
}

fn open_side(side: Option<&Origin>, cache: Option<&Path>) -> Result<Option<OpenedRecipe>, Stop> {
    let Some(side) = side else {
        return Ok(None);
    };
    let (inner, profile, select) = unwrap_origin(side);
    match inner {
        Origin::Kindling(spec) => {
            if let Some(bundle) = tessera_recipe::kindling::load_v2(spec, cache)? {
                return Ok(Some(finish_v2(bundle, profile, select, cache)?));
            }
            reject_v2_flags(&select, &format!("kindling:{spec}"))?;
            Ok(Some(OpenedRecipe::V1 {
                recipe: Box::new(kindling_v1(spec, cache)?),
                profile: profile.map(String::from),
            }))
        }
        Origin::Recipe(src) => {
            if !src.starts_with("git+")
                && let Some(bundle) = v2::open_local(Path::new(src))?
            {
                return Ok(Some(finish_v2(bundle, profile, select, cache)?));
            }
            reject_v2_flags(&select, src)?;
            Ok(Some(OpenedRecipe::V1 {
                recipe: Box::new(Recipe::open(src, cache)?),
                profile: profile.map(String::from),
            }))
        }
        Origin::Builtin(name) => {
            reject_v2_flags(&select, name)?;
            Ok(Some(OpenedRecipe::V1 {
                recipe: Box::new(builtin(name).ok_or(Stop::Usage)??),
                profile: profile.map(String::from),
            }))
        }
        Origin::Catalog(family) => {
            reject_v2_flags(&select, family)?;
            Ok(Some(OpenedRecipe::V1 {
                recipe: Box::new(choose(family)?.1),
                profile: profile.map(String::from),
            }))
        }
        _ => Ok(None),
    }
}

/// An opened origin.
pub struct Source {
    origin: Origin,
    pub recipe: Option<Recipe>,
    pub profile: Option<String>,
    v2: Option<V2State>,
    pub cache: Option<PathBuf>,
    pub token: Option<String>,
    /// The snapshot directory, for a Hugging Face origin.
    pub fetched: Option<PathBuf>,
    dump_sites: Option<PathBuf>,
    /// Where downloads and the model load report.
    pub progress: Progress,
    /// Which bytes of remote weights to fetch.
    files: Files,
}

impl Source {
    /// Opens the recipe, if the origin is one.
    pub fn open(origin: Option<Origin>, progress: Progress) -> Result<Source, Stop> {
        Self::open_as(origin, progress, (Files::Whole, None))
    }

    /// As `open`, fetching `files` of remote weights for `manifest`.
    pub fn open_as(
        origin: Option<Origin>,
        progress: Progress,
        (files, manifest): (Files, Option<&str>),
    ) -> Result<Source, Stop> {
        let origin = origin.ok_or(Stop::Usage)?;
        let settings = tessera_frontend_settings::read();
        let (cache, token, dump_sites) = (settings.recipes, settings.hf_token, settings.dump_sites);
        let side = recipe_side(&origin);
        let model_side = match &origin {
            Origin::Paired(_, m) => Some(m.as_ref()),
            Origin::Model(_) | Origin::Hub(_) => Some(&origin),
            _ => None,
        };
        let (recipe, profile, v2_state) = match open_side(side, cache.as_deref())? {
            Some(OpenedRecipe::V1 { recipe, profile }) => {
                let resolved = match profile.as_deref() {
                    Some(p) => recipe.apply_profile(p)?,
                    None => *recipe,
                };
                (Some(resolved), profile, None)
            }
            Some(OpenedRecipe::V2(state)) => {
                let settings = tessera_frontend_settings::read();
                let specs = crate::size::specs(&settings);
                let m = v2_machine(&specs, None, None, Some(&state.bundle), settings.memory)?;
                let out = v2::resolve(&state.bundle, &state.extra, &m, &state.ask)?;
                (out.recipe, None, Some(*state))
            }
            None => (None, None, None),
        };
        let manifest = manifest.or_else(|| {
            recipe
                .as_ref()
                .and_then(|r| r.serve.get("manifest"))
                .and_then(|v| v.as_str())
        });
        let fetched = match model_side {
            Some(Origin::Hub(spec)) => {
                let dir = cache.as_deref().ok_or(tessera_recipe::Error::NoCache)?;
                Some(tessera_recipe::fetch_hf(
                    spec,
                    dir,
                    token.as_deref(),
                    &progress,
                    (files, manifest),
                )?)
            }
            _ => None,
        };
        Ok(Source {
            origin,
            recipe,
            profile,
            v2: v2_state,
            cache,
            token,
            fetched,
            dump_sites,
            progress,
            files,
        })
    }

    /// Resolves a v2 recipe with serve rank and knob flags.
    pub(crate) fn resolve_v2(&self, rest: &[String]) -> Result<Option<Recipe>, Stop> {
        let Some(state) = &self.v2 else {
            return Ok(None);
        };
        let settings = tessera_frontend_settings::read();
        let specs = crate::size::specs(&settings);
        let machine = v2_machine(
            &specs,
            peers_count(rest),
            fabric_flag(rest),
            Some(&state.bundle),
            settings.memory,
        )?;
        let rest_slots = flag_value(rest, "--slots").and_then(|s| s.parse::<u32>().ok());
        let rest_kv = flag_value(rest, "--kv-dtype");
        let manual_ctx = rest
            .iter()
            .any(|f| f == "--max-model-len" || f == "--kv-cache-tokens");
        let mut ask = state.ask.clone();
        if let Some(s) = rest_slots {
            ask.slots = Some(s);
        }
        if let Some(k) = rest_kv.clone() {
            ask.kv_dtype = Some(k);
        }
        let mut out = v2::resolve(&state.bundle, &state.extra, &machine, &ask)?;
        if out.recipe.is_none() && manual_ctx && (rest_slots.is_some() || rest_kv.is_some()) {
            out = v2::resolve(&state.bundle, &state.extra, &machine, &state.ask)?;
            ask = state.ask.clone();
        }
        let id = state.bundle.model_id().unwrap_or(&state.bundle.source);
        Ok(Some(v2::require_recipe(&out, id, &ask)?))
    }

    /// Opens `origin`, else the first catalog recipe of `of`.
    pub fn open_or_kind(
        origin: Option<Origin>,
        of: Option<&str>,
        progress: Progress,
    ) -> Result<Source, Stop> {
        if origin.is_some() {
            return Self::open(origin, progress);
        }
        for (name, _) in builtins() {
            let Some(Ok(recipe)) = builtin(name) else {
                continue;
            };
            if of.is_none_or(|k| k == kind(&recipe)) {
                return Self::open(Some(Origin::Builtin(name)), progress);
            }
        }
        let of = of.unwrap_or_default();
        let none = format!("no built-in model does {of}: give --recipe or --model");
        Err(Stop::Failed(none))
    }

    /// Attaches an additional progress sink before fetching.
    pub(crate) fn attach_progress(&mut self, open: Arc<tessera_engine::progress::Open>) {
        self.progress = self.progress.also(open);
    }

    /// Parses host, port, auth, and rank flags without fetching weights.
    pub(crate) fn serve_probe(&self, flags: &[String]) -> Result<Options, Stop> {
        let end = flags
            .iter()
            .position(|f| f == "--also")
            .unwrap_or(flags.len());
        let head = &flags[..end];
        let mut options = Options::default();
        options.progress = self.progress.clone();
        let v2_recipe = self.resolve_v2(head)?;
        if let Some(r) = v2_recipe.as_ref().or(self.recipe.as_ref()) {
            for (flag, value) in r.flags() {
                apply(&mut options, &flag, value)?;
            }
        }
        let mut given = head.iter().cloned();
        while let Some(flag) = given.next() {
            if options.switch(&flag) {
                continue;
            }
            let value = given.next().ok_or(Stop::Usage)?;
            apply(&mut options, &flag, Some(value))?;
        }
        Ok(options)
    }

    /// Sizes recipes before their fetch, and live models together.
    pub(crate) fn serve_options(mut self, flags: &[String]) -> Result<Options, Stop> {
        let end = flags
            .iter()
            .position(|f| f == "--also")
            .unwrap_or(flags.len());
        let early = matches!(unwrap_profile(&self.origin).0, Origin::Recipe(_))
            && self.recipe.as_ref().is_some_and(|r| {
                r.weights.hf.is_some() || r.weights.magnet.is_some() || !r.profile.is_empty()
            });
        if early {
            self.files = Files::Headers;
            crate::size::preflight(self.one(&flags[..end])?)?;
            self.files = Files::Whole;
        }
        let options = self.options(flags)?;
        // Live holds all its models at once: size them first.
        if options.live() && !early {
            crate::size::preflight(self.one(&flags[..end])?)?;
        }
        Ok(options)
    }

    /// Serve options. Each `--also` starts one more model.
    pub fn options(&self, rest: &[String]) -> Result<Options, Stop> {
        let Some(at) = rest.iter().position(|flag| flag == "--also") else {
            return self.one(rest);
        };
        let mut options = self.one(&rest[..at])?;
        let (origin, p2p, flags) = split_flags(&rest[at + 1..])?;
        tessera_frontend_settings::apply_p2p(p2p.no_p2p, p2p.p2p_seed);
        let more = Source::open(origin, self.progress.clone())?;
        let mut more = more.options(&flags)?;
        let further = std::mem::take(&mut more.also);
        options.also.push(more);
        options.also.extend(further);
        Ok(options)
    }

    /// Explicit weights directory from `--model`, if given.
    pub fn override_weights(&self) -> Option<PathBuf> {
        if let Some(dir) = &self.fetched {
            return Some(dir.clone());
        }
        match &self.origin {
            Origin::Model(dir) => Some(PathBuf::from(dir)),
            Origin::Paired(_, m) => match m.as_ref() {
                Origin::Model(dir) => Some(PathBuf::from(dir)),
                _ => None,
            },
            _ => None,
        }
    }

    /// Serve options for this model alone.
    fn one(&self, rest: &[String]) -> Result<Options, Stop> {
        let mut options = Options::default();
        options.progress = self.progress.clone();
        options.build = crate::version::build();
        let custom = self.override_weights();
        let resolved = if let Some(r) = self.resolve_v2(rest)? {
            Some(r)
        } else {
            match &self.recipe {
                Some(r) if !r.profile.is_empty() => {
                    let settings = tessera_frontend_settings::read();
                    let host = crate::size::host(&crate::size::specs(&settings), peers_count(rest));
                    Some(
                        r.resolve_profile(self.profile.as_deref(), Some(&host))?
                            .recipe,
                    )
                }
                Some(r) => Some(r.clone()),
                None => None,
            }
        };
        // A given `--draft auto` needs the bundled drafter.
        let resolved = resolved.map(|mut r| {
            if rest.windows(2).any(|w| w[0] == "--draft" && w[1] == "auto") {
                r.serve.insert("draft".into(), "auto".into());
            }
            // A given manifest picks the companion files to fetch.
            for w in rest.windows(2) {
                if matches!(w[0].as_str(), "--asr-manifest" | "--tts-manifest") {
                    let key = w[0].trim_start_matches("--");
                    r.serve.remove(key);
                    r.serve.insert(key.replace('-', "_"), w[1].clone().into());
                }
            }
            r
        });
        if let Some(r) = &resolved {
            let (cache, token) = (self.cache.as_deref(), self.token.as_deref());
            if custom.is_none() {
                options.model = r.weights_as(self.files, cache, token, &self.progress)?;
            }
            options.name = Some(r.name.clone());
            options.lower = r.lower.clone();
            options.draft_lower = r.draft.as_ref().and_then(|d| d.lower.clone());
            options.lower_kept = r.kept();
            options.names = r.names();
            options.config = tessera_bundle::Overrides::new(r.overrides());
            if let Some(bytes) = r.module_bytes(cache)? {
                let trace = Trace {
                    dump: self.dump_sites.clone(),
                    favor: r.lower.as_ref().and_then(|l| l.favor.clone()),
                };
                let module =
                    Module::open_with(&bytes, trace).map_err(|e| Stop::Failed(e.to_string()))?;
                let rules = module.rules.iter().copied();
                options.lower.get_or_insert_default().rules.extend(rules);
                options.module = Some(Arc::new(module));
            }
            for (flag, dir) in r.extras_as(self.files, cache, token, &self.progress)? {
                apply(&mut options, &flag, Some(dir.display().to_string()))?;
            }
            if let Some(script) = r.script() {
                apply(&mut options, "--script", Some(script.display().to_string()))?;
            }
            for (flag, value) in r.flags() {
                apply(&mut options, &flag, value)?;
            }
        }
        let mut given = rest.iter().cloned();
        while let Some(flag) = given.next() {
            if options.switch(&flag) {
                continue;
            }
            let value = given.next().ok_or(Stop::Usage)?;
            apply(&mut options, &flag, Some(value))?;
        }
        if let Some(dir) = custom {
            options.model = dir;
        }
        Ok(options)
    }
}

/// Takes one serve flag. `Usage` when it is bad.
fn apply(options: &mut Options, flag: &str, value: Option<String>) -> Result<(), Stop> {
    match value {
        None if options.switch(flag) => Ok(()),
        Some(value) => options.flag(flag, value).ok_or(Stop::Usage),
        None => Err(Stop::Usage),
    }
}
