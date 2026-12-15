//! Where the model comes from, and the options it gives.

use include_dir::{Dir, include_dir};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tessera_engine::progress::Progress;
use tessera_engine::wasm::{Module, Trace};
use tessera_recipe::kindling::Machine;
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
    /// A recipe paired with overriding weights.
    Paired(Box<Origin>, Box<Origin>),
}

/// One TOML file per built-in recipe, keyed by stem.
static RECIPES: Dir = include_dir!("$CARGO_MANIFEST_DIR/recipe");

/// Default built-in recipe name.
const DEFAULT: &str = "gemma-4-e4b";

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
fn release() -> Option<&'static str> {
    Some(env!("CARGO_PKG_VERSION")).filter(|v| *v != UNSTAMPED)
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

/// The kindlingai/recipes recipe `spec` names for this machine.
fn kindling(spec: &str, cache: Option<&Path>) -> Result<Recipe, Stop> {
    let specs = crate::size::specs(&tessera_frontend_settings::read());
    let machine = Machine {
        backend: &specs.backend,
        arch: kindling_arch(&specs.backend, &specs.arch),
        version: release(),
        bytes: kindling_bytes(spec, &specs),
    };
    Ok(tessera_recipe::kindling::open(spec, &machine, cache)?)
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

/// Splits out the model flags, up to `--`.
pub fn split(given: &[String]) -> Result<(Option<Origin>, Vec<String>), Stop> {
    let (mut recipe, mut model, mut profile) = (None, None, None);
    let mut rest = Vec::new();
    let mut args = given.iter();
    while let Some(arg) = args.next() {
        if arg == "--" || arg == "--also" {
            rest.push(arg.clone());
            rest.extend(args.by_ref().cloned());
            break;
        }
        if arg != "--recipe" && arg != "--model" && arg != "--profile" {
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
    Ok((origin, rest))
}

/// Unwraps an explicit `--profile` selector from a recipe origin.
pub(crate) fn unwrap_profile(origin: &Origin) -> (&Origin, Option<&str>) {
    match origin {
        Origin::Profiled(inner, name) => (inner.as_ref(), Some(name.as_str())),
        other => (other, None),
    }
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

/// Opens the raw recipe and explicit `--profile` name.
pub(crate) fn open_recipe(origin: &Origin) -> Result<(Option<Recipe>, Option<String>), Stop> {
    let cache = tessera_frontend_settings::read().recipes;
    let side = match origin {
        Origin::Paired(r, _) => Some(r.as_ref()),
        Origin::Profiled(_, _)
        | Origin::Recipe(_)
        | Origin::Builtin(_)
        | Origin::Catalog(_)
        | Origin::Kindling(_) => Some(origin),
        Origin::Model(_) | Origin::Hub(_) => None,
    };
    open_recipe_side(side, cache.as_deref())
}

fn open_recipe_side(
    side: Option<&Origin>,
    cache: Option<&Path>,
) -> Result<(Option<Recipe>, Option<String>), Stop> {
    let Some(side) = side else {
        return Ok((None, None));
    };
    let (inner, profile) = unwrap_profile(side);
    let recipe = match inner {
        Origin::Recipe(src) => Some(Recipe::open(src, cache)?),
        Origin::Builtin(name) => Some(builtin(name).ok_or(Stop::Usage)??),
        Origin::Catalog(family) => Some(choose(family)?.1),
        Origin::Kindling(spec) => Some(kindling(spec, cache)?),
        _ => None,
    };
    Ok((recipe, profile.map(String::from)))
}

/// An opened origin.
pub struct Source {
    origin: Origin,
    pub recipe: Option<Recipe>,
    pub profile: Option<String>,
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
        let (recipe_side, model_side) = match &origin {
            Origin::Paired(r, m) => (Some(r.as_ref()), Some(m.as_ref())),
            Origin::Profiled(_, _)
            | Origin::Recipe(_)
            | Origin::Builtin(_)
            | Origin::Catalog(_)
            | Origin::Kindling(_) => (Some(&origin), None),
            Origin::Model(_) | Origin::Hub(_) => (None, Some(&origin)),
        };
        let (raw_recipe, profile) = open_recipe_side(recipe_side, cache.as_deref())?;
        let recipe = match (raw_recipe, profile.as_deref()) {
            (Some(r), Some(p)) => Some(r.apply_profile(p)?),
            (r, _) => r,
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
            cache,
            token,
            fetched,
            dump_sites,
            progress,
            files,
        })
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
        let mut options = Options::default();
        options.progress = self.progress.clone();
        if let Some(r) = &self.recipe {
            for (flag, value) in r.flags() {
                apply(&mut options, &flag, value)?;
            }
        }
        let mut given = flags[..end].iter().cloned();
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
            && self
                .recipe
                .as_ref()
                .is_some_and(|r| r.weights.hf.is_some() || !r.profile.is_empty());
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
        let (origin, flags) = split(&rest[at + 1..])?;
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
        let custom = self.override_weights();
        let resolved = match &self.recipe {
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
