//! Settings read once from the environment, passed down.

use serde::Deserialize;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{OnceLock, RwLock};
use tessera_engine::{Asks, Attic, Backend, Memory, ModelLoader, Pick, Reads, Settings};

/// Each GPU runtime load error from the automatic pick.
static NO_GPU: OnceLock<String> = OnceLock::new();

/// Why a GPU build fell back to the CPU.
pub fn no_gpu() -> Option<String> {
    read();
    let why = NO_GPU.get()?;
    let choices: Vec<String> = gpus()
        .map(|b| format!("TESSERA_BACKEND={}", b.name()))
        .collect();
    Some(format!(
        "tesserax runs on the CPU because no GPU runtime is ready ({why}). \
         Set {} to require that GPU and stop on its error, \
         or TESSERA_BACKEND=cpu to keep the CPU without this message",
        choices.join(" or ")
    ))
}

/// The GPU backends this build has.
fn gpus() -> impl Iterator<Item = Backend> {
    Backend::ALL
        .iter()
        .copied()
        .filter(|b| tessera_engine::built(*b))
}

/// The GPU that loads, else `None` and the reason.
fn automatic(settings: &Settings) -> Option<Backend> {
    // The toolkit folders, such as ROCM_PATH, guide the runtime search.
    tessera_engine::configure(settings);
    let gpu = tessera_engine::gpu();
    if gpu.is_none()
        && let Some(why) = tessera_engine::missing()
    {
        let _ = NO_GPU.set(why);
    }
    gpu
}

/// `chose`, else the GPU that loads, else native CPU.
fn decide(
    chose: Option<Pick>,
    found: impl FnOnce() -> Option<Backend>,
    unbuilt: impl FnOnce() -> Option<Backend>,
) -> Result<Pick, String> {
    if let Some(pick) = chose {
        return Ok(pick);
    }
    if let Some(gpu) = found() {
        return Ok(Pick::Gpu(gpu));
    }
    match unbuilt() {
        None => Ok(Pick::Cpu),
        Some(gpu) => Err(format!(
            "this host has a {0} GPU, but this build has no {0} backend. \
             Rebuild with --features {0}, or set TESSERA_BACKEND=cpu \
             or TESSERA_BACKEND=host to run on the CPU",
            gpu.name()
        )),
    }
}

/// A `TESSERA_BACKEND` value this build can use, if any.
pub fn chosen(value: Option<&str>) -> Option<Pick> {
    match value? {
        "host" => return Some(Pick::Host),
        "cpu" => return Some(Pick::Cpu),
        _ => {}
    }
    let named = Backend::named(value?)?;
    if !tessera_engine::built(named) {
        let names: Vec<&str> = gpus().map(Backend::name).collect();
        panic!(
            "TESSERA_BACKEND={}: this build supports host, cpu and {}",
            named.name(),
            names.join(", ")
        );
    }
    Some(Pick::Gpu(named))
}

/// The `TESSERA_` variables.
#[derive(Deserialize)]
struct Env {
    backend: Option<String>,
    lanes: Option<usize>,
    costs: Option<PathBuf>,
    check: Option<PathBuf>,
    names: Option<PathBuf>,
    recipes: Option<PathBuf>,
    emulate: Option<Backend>,
    verbs: Option<String>,
    /// Bytes, maybe suffixed K, M, G or T, or `off`.
    memory: Option<String>,
    /// `true` lets weights page or load by stage.
    allow_weight_streaming: Option<bool>,
    /// `true` copies paged weights ahead of their reader.
    stage_weights: Option<bool>,
    /// `cached`, `direct` or `mmap`.
    reads: Option<String>,
    /// Reader threads per weight file, overriding mount defaults.
    read_threads: Option<usize>,
    /// Launches per profile report, or `dynamic`.
    profile: Option<String>,
    kernels: Option<PathBuf>,
    /// Compiled image cache directory, or `off`.
    kernel_cache: Option<String>,
    /// Prebuilt portable kernel pack directory, or `off`.
    kernel_pack: Option<String>,
    /// Extra NVRTC or hiprtc flags, whitespace separated.
    nvrtc: Option<String>,
    dump_sites: Option<PathBuf>,
    lower_report: Option<PathBuf>,
    device: Option<usize>,
    /// Display-carveout lender: `1`/`on`, `off`, `attic`, `dispram`, or socket.
    attic: Option<String>,
    /// Key file for the display-carveout lender.
    attic_key_file: Option<PathBuf>,
    /// Sidecar vision checkpoint path override.
    vision_path: Option<PathBuf>,
    /// Model or recipe for the default prompt router.
    router_model: Option<String>,
    /// DS4.1-1214 non-BOS router guard: `auto`, `1`/`on`, or `0`/`off`.
    ds41_bos_guard: Option<String>,
    /// Mentat daemon host or `host:port`.
    mentat: Option<String>,
    /// Mentat cluster group name.
    mentat_group: Option<String>,
    /// Optional rank-0 IP or DNS hostname.
    mentat_head: Option<String>,
    /// Optional cluster rank count.
    mentat_ranks: Option<u32>,
    /// Optional fabric shape: `mesh` or `ring`.
    mentat_shape: Option<String>,
    /// Optional rendezvous TCP peer port.
    mentat_port: Option<u16>,
    /// Optional mentat join timeout in seconds.
    mentat_timeout: Option<u64>,
    /// Disable peer-to-peer downloads when truthy (`1`/`true`/`on`).
    no_p2p: Option<String>,
    /// Enable or disable peer-to-peer downloads (`0`/`false`/`off` disables).
    p2p: Option<String>,
    /// Opt in to seeding verified peer-to-peer files when truthy (`1`/`true`/`on`).
    p2p_seed: Option<String>,
}

/// Mentat cluster settings from `TESSERA_MENTAT*` variables.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MentatEnv {
    /// Daemon host or `host:port`, from `TESSERA_MENTAT`.
    pub addr: Option<String>,
    /// Cluster group name, from `TESSERA_MENTAT_GROUP`.
    pub group: Option<String>,
    /// Rank-0 IP or DNS hostname, from `TESSERA_MENTAT_HEAD`.
    pub head: Option<String>,
    /// Cluster rank count, from `TESSERA_MENTAT_RANKS`.
    pub ranks: Option<u32>,
    /// Fabric shape (`mesh` or `ring`), from `TESSERA_MENTAT_SHAPE`.
    pub shape: Option<String>,
    /// Rendezvous TCP peer port, from `TESSERA_MENTAT_PORT`.
    pub port: Option<u16>,
    /// Join timeout in seconds, from `TESSERA_MENTAT_TIMEOUT`.
    pub timeout: Option<u64>,
}

/// A variable a request may set for one command.
pub struct Knob {
    /// The `Env` field, so `TESSERA_` plus this in capitals.
    pub name: &'static str,
    /// The knob's effect, for the model that picks commands.
    pub about: &'static str,
    /// A JSON schema `pattern` that values must match.
    pub pattern: &'static str,
    /// Whether `read` takes a value.
    pub takes: fn(&str) -> bool,
}

/// The variables a request may set.
pub const KNOBS: [Knob; 2] = [
    Knob {
        name: "profile",
        about: "a count times kernels, one report per that many launches. dynamic times requests that ask",
        pattern: "^([1-9][0-9]{0,8}|dynamic)$",
        takes: |v| v == "dynamic" || v.parse::<u32>().is_ok_and(|n| n > 0),
    },
    Knob {
        name: "allow_weight_streaming",
        about: "true lets weights page from the host when the model does not fit",
        pattern: "^true$",
        takes: |v| v == "true",
    },
];

/// The `TESSERA_` name of knob `name`.
pub fn knob_var(name: &str) -> String {
    format!("TESSERA_{}", name.to_ascii_uppercase())
}

/// Every environment variable `read` accepts, sorted.
pub fn env_vars() -> Vec<String> {
    struct Probe(&'static [&'static str]);
    impl<'de> serde::Deserializer<'de> for &mut Probe {
        type Error = serde::de::value::Error;
        fn deserialize_struct<V: serde::de::Visitor<'de>>(
            self,
            _: &'static str,
            fields: &'static [&'static str],
            _: V,
        ) -> Result<V::Value, Self::Error> {
            self.0 = fields;
            Err(serde::de::Error::custom(""))
        }
        serde::forward_to_deserialize_any! {
            bool i8 i16 i32 i64 u8 u16 u32 u64 f32 f64 char str string bytes
            byte_buf option unit unit_struct newtype_struct seq tuple
            tuple_struct map enum identifier ignored_any
        }
        fn deserialize_any<V: serde::de::Visitor<'de>>(
            self,
            _: V,
        ) -> Result<V::Value, Self::Error> {
            Err(serde::de::Error::custom(""))
        }
    }
    let mut probe = Probe(&[]);
    let _ = <Env as Deserialize>::deserialize(&mut probe);
    let mut vars: Vec<String> = probe
        .0
        .iter()
        .map(|f| format!("TESSERA_{}", f.to_ascii_uppercase()))
        .collect();
    for extra in [
        "DISPRAM_SOCKET",
        "HF_HOME",
        "HF_HUB_CACHE",
        "HF_TOKEN",
        "MODEL_LOADER",
        "MODEL_LOADER_LOCAL_OWNER",
        "MODEL_LOADER_LOCAL_TOKEN",
        "MODEL_LOADER_MODEL",
        "MODEL_LOADER_STORE",
        "SPARK_ATTIC_KEY_FILE",
        "SPARK_ATTIC_SOCK",
    ] {
        vars.push(extra.to_string());
    }
    vars.extend(TOOLKIT_VARS.map(String::from));
    vars.sort();
    vars
}

/// Variables that name a GPU toolkit folder.
const TOOLKIT_VARS: [&str; 3] = ["CUDA_HOME", "CUDA_PATH", "ROCM_PATH"];

/// The settings for `read`, filled on the first call.
static CURRENT: RwLock<Option<Settings>> = RwLock::new(None);

/// The router model override from `TESSERA_ROUTER_MODEL`.
static ROUTER_MODEL: RwLock<Option<String>> = RwLock::new(None);

/// The DS4.1 non-BOS guard mode from `TESSERA_DS41_BOS_GUARD`.
static DS41_BOS_GUARD: RwLock<Option<String>> = RwLock::new(None);

/// Mentat cluster overrides from `TESSERA_MENTAT*`.
static MENTAT: RwLock<Option<MentatEnv>> = RwLock::new(None);

/// CLI `--no-p2p` override applied over environment settings.
static CLI_NO_P2P: AtomicBool = AtomicBool::new(false);

/// CLI `--p2p-seed` override applied over environment settings.
static CLI_P2P_SEED: AtomicBool = AtomicBool::new(false);

/// `TESSERA_` variables, with any knobs over them.
pub fn read() -> Settings {
    if let Some(current) = CURRENT.read().unwrap_or_else(|e| e.into_inner()).as_ref() {
        return current.clone();
    }
    let mut current = CURRENT.write().unwrap_or_else(|e| e.into_inner());
    current.get_or_insert_with(|| parse(&[])).clone()
}

/// Model or recipe from `TESSERA_ROUTER_MODEL`, if set.
pub fn router_model() -> Option<String> {
    read();
    ROUTER_MODEL
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
}

/// DS4.1 non-BOS guard override from `TESSERA_DS41_BOS_GUARD`.
pub fn ds41_bos_guard() -> Option<String> {
    read();
    DS41_BOS_GUARD
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
}

/// Mentat cluster overrides from `TESSERA_MENTAT*` variables.
pub fn mentat() -> MentatEnv {
    read();
    MENTAT
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
        .unwrap_or_default()
}

/// Active `Reads` mode from loaded settings, or `Reads::Cached`.
pub fn current_reads() -> Reads {
    CURRENT
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map_or(Reads::Cached, |s| s.reads)
}

/// Overrides active `Reads` from a serve or recipe flag.
pub(crate) fn set_reads(reads: Reads) {
    let mut current = CURRENT.write().unwrap_or_else(|e| e.into_inner());
    current.get_or_insert_with(|| parse(&[])).reads = reads;
}

/// Active reader thread cap, or `None` for mount defaults.
pub fn read_threads() -> Option<usize> {
    CURRENT
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|s| s.read_threads)
}

/// Overrides active reader thread cap from a serve flag.
pub(crate) fn set_read_threads(threads: Option<usize>) {
    let mut current = CURRENT.write().unwrap_or_else(|e| e.into_inner());
    current.get_or_insert_with(|| parse(&[])).read_threads = threads;
}

/// Reads deprecated env vars declared by `knob_table!` entries.
fn legacy_knobs(set: &[(String, String)]) -> Vec<(String, u64)> {
    let mut out = Vec::new();
    for k in tessera_engine::knobs() {
        let Some(var) = k.legacy_env else { continue };
        let Some((_, raw)) = set.iter().rev().find(|(name, _)| name == var) else {
            continue;
        };
        let val: u64 = raw
            .parse()
            .unwrap_or_else(|e| panic!("{var}={raw}: want an integer: {e}"));
        if !(k.least..=k.most).contains(&val) {
            panic!("{var}={val}: want {}..={}", k.least, k.most);
        }
        let spot = format!("{}:{}", k.kernel, k.name);
        eprintln!(
            "tesserax: warning: {var} is deprecated; use --shape {spot}={val} or [lower] shape"
        );
        out.push((spot, val));
    }
    out
}

/// Sets knobs over the environment. `[]` clears all knobs.
pub fn knobs(knobs: &[(String, String)]) -> Result<(), String> {
    for (name, value) in knobs {
        let Some(knob) = KNOBS.iter().find(|k| k.name == name) else {
            return Err(format!("{name} is not a knob"));
        };
        if !(knob.takes)(value) {
            return Err(format!(
                "{}={value} does not match the knob pattern",
                knob_var(name)
            ));
        }
    }
    let settings = parse(knobs);
    *CURRENT.write().unwrap_or_else(|e| e.into_inner()) = Some(settings);
    Ok(())
}

/// Reads `TESSERA_` variables. Bad values panic, empty ones are unset.
#[allow(clippy::disallowed_methods, reason = "the one sanctioned reader")]
fn parse(knobs: &[(String, String)]) -> Settings {
    let mut set: Vec<(String, String)> = std::env::vars().filter(|(_, v)| !v.is_empty()).collect();
    for (name, value) in knobs {
        let var = knob_var(name);
        set.retain(|(k, _)| *k != var);
        set.push((var, value.clone()));
    }
    let legacy_knobs = legacy_knobs(&set);
    let env: Env = envy::prefixed("TESSERA_")
        .from_iter(set)
        .unwrap_or_else(|e| panic!("TESSERA_ environment: {e}"));
    *ROUTER_MODEL.write().unwrap_or_else(|e| e.into_inner()) = env.router_model;
    *DS41_BOS_GUARD.write().unwrap_or_else(|e| e.into_inner()) = env.ds41_bos_guard;
    *MENTAT.write().unwrap_or_else(|e| e.into_inner()) = Some(MentatEnv {
        addr: env.mentat,
        group: env.mentat_group,
        head: env.mentat_head,
        ranks: env.mentat_ranks,
        shape: env.mentat_shape,
        port: env.mentat_port,
        timeout: env.mentat_timeout,
    });
    if let Some(device) = env.device {
        tessera_engine::select(device);
    }
    let chose = chosen(env.backend.as_deref());
    let cache = |dir: &str| Some(std::env::home_dir()?.join(".cache/tessera").join(dir));
    let costs = env.costs.or_else(|| cache("costs"));
    let check = env.check.or_else(|| cache("check"));
    let recipes = env.recipes.or_else(|| cache("recipes"));
    let kernel_cache = match env.kernel_cache.as_deref() {
        Some("off") => None,
        Some(path) => Some(PathBuf::from(path)),
        None => cache("kernels"),
    };
    let kernel_pack = match env.kernel_pack.as_deref() {
        Some("off") => None,
        Some(path) => Some(PathBuf::from(path)),
        None => cache("kernel-pack"),
    };
    let nvrtc = env
        .nvrtc
        .as_deref()
        .map(|s| s.split_whitespace().map(str::to_string).collect())
        .unwrap_or_default();
    let (profile, asks) = match env.profile.as_deref() {
        None => (None, None),
        Some("dynamic") => (None, Some(Asks::default())),
        Some(n) => match n.parse::<u64>() {
            Ok(n) => ((n > 0).then_some(n), None),
            Err(e) => panic!("TESSERA_PROFILE={n}: want a count or dynamic: {e}"),
        },
    };
    let var = |k: &str| std::env::var_os(k).map(PathBuf::from);
    let mut toolkit_homes = Vec::new();
    for name in TOOLKIT_VARS {
        toolkit_homes.extend(
            var(name)
                .filter(|p| !p.as_os_str().is_empty())
                .map(|p| (name.to_string(), p)),
        );
    }
    let hub = (var("HF_HUB_CACHE"))
        .or_else(|| var("HF_HOME").map(|h| h.join("hub")))
        .or_else(|| Some(std::env::home_dir()?.join(".cache/huggingface/hub")));
    if env.stage_weights.is_some() {
        eprintln!(
            "tesserax: warning: TESSERA_STAGE_WEIGHTS is deprecated; use --stage-weights or [serve] stage_weights"
        );
    }
    if env.reads.is_some() {
        eprintln!(
            "tesserax: warning: TESSERA_READS is deprecated; use --reads <cached|direct|mmap> or [serve] reads"
        );
    }
    if env.read_threads == Some(0) {
        panic!("TESSERA_READ_THREADS=0: want a positive integer");
    }
    // The update fills only the feature-gated fields.
    let mut settings = Settings {
        host_lanes: env.lanes.unwrap_or(32),
        costs,
        check,
        names: env.names,
        recipes,
        emulate: env.emulate,
        verbs: env.verbs,
        memory: env.memory.map_or(Memory::Device, |m| memory(&m)),
        weight_streaming: env.allow_weight_streaming.unwrap_or(false),
        weight_staging: env.stage_weights.unwrap_or(false),
        reads: env.reads.map_or(Reads::Cached, |r| reads(&r)),
        read_threads: env.read_threads,
        hub,
        temp: Some(std::env::temp_dir()),
        hf_token: token(&var, std::env::home_dir()),
        profile,
        asks,
        kernels: env.kernels,
        kernel_cache,
        kernel_pack,
        nvrtc,
        dump_sites: env.dump_sites,
        lower_report: env.lower_report,
        device: env.device,
        attic: env
            .attic
            .as_deref()
            .and_then(|v| parse_attic(v, env.attic_key_file, &var, kindling_host())),
        legacy_knobs,
        vision_path: env.vision_path,
        model_loader: model_loader(&var),
        p2p: !CLI_NO_P2P.load(Ordering::Acquire)
            && parse_p2p(env.p2p.as_deref(), env.no_p2p.as_deref()),
        p2p_seed: CLI_P2P_SEED.load(Ordering::Acquire) || parse_p2p_seed(env.p2p_seed.as_deref()),
        ..Settings::default()
    };
    settings.set_toolkit_homes(toolkit_homes);
    let backend = decide(chose, || automatic(&settings), tessera_engine::unbuilt);
    settings.backend = backend.unwrap_or_else(|e| panic!("{e}"));
    settings
}

/// The Hugging Face host.
pub const HUB: &str = "huggingface.co";

/// The hub URL of `file` in `repo` at `revision`.
pub fn resolve(repo: &str, revision: &str, file: &str) -> String {
    format!("https://{HUB}/{repo}/resolve/{revision}/{file}")
}

/// `HF_TOKEN`, else the token file the Hugging Face tools write.
fn token(var: &dyn Fn(&str) -> Option<PathBuf>, home: Option<PathBuf>) -> Option<String> {
    let text = match var("HF_TOKEN") {
        Some(t) => t.to_string_lossy().into_owned(),
        None => {
            let home = var("HF_HOME").or_else(|| Some(home?.join(".cache/huggingface")));
            std::fs::read_to_string(home?.join("token")).ok()?
        }
    };
    Some(text.trim().to_string()).filter(|t| !t.is_empty())
}

/// The model-loader that `MODEL_LOADER_STORE` names, if set.
fn model_loader(var: &dyn Fn(&str) -> Option<PathBuf>) -> Option<ModelLoader> {
    let text = |k: &str| var(k).map(|v| v.to_string_lossy().trim().to_string());
    let store = var("MODEL_LOADER_STORE").filter(|p| !p.as_os_str().is_empty());
    let addr = text("MODEL_LOADER").filter(|a| !a.is_empty());
    let Some(store) = store else {
        if let Some(addr) = addr {
            panic!("MODEL_LOADER={addr}: set MODEL_LOADER_STORE to its store");
        }
        return None;
    };
    let socket = || format!("unix:{}", store.join("model-loader.sock").display());
    Some(ModelLoader {
        addr: addr.unwrap_or_else(socket),
        token: text("MODEL_LOADER_LOCAL_TOKEN").filter(|t| !t.is_empty()),
        #[cfg(windows)]
        owner: text("MODEL_LOADER_LOCAL_OWNER").map(|s| {
            let why = "MODEL_LOADER_LOCAL_OWNER must be PID:FILETIME";
            let (pid, created) = s.split_once(':').expect(why);
            (pid.parse().expect(why), created.parse().expect(why))
        }),
        model: text("MODEL_LOADER_MODEL").filter(|m| !m.is_empty()),
        store,
    })
}

/// A `TESSERA_MEMORY` value. Bad values panic.
fn memory(value: &str) -> Memory {
    if value == "off" {
        return Memory::Off;
    }
    let units = [("K", 10), ("M", 20), ("G", 30), ("T", 40)];
    let (digits, shift) = units
        .iter()
        .find_map(|(u, shift)| Some((value.strip_suffix(u)?, *shift)))
        .unwrap_or((value, 0));
    match digits.parse::<u64>() {
        Ok(n) => Memory::Bytes(n << shift),
        Err(e) => panic!("TESSERA_MEMORY={value}: {e}"),
    }
}

/// Applies CLI read mode and reader thread overrides.
pub fn apply_reads(settings: &mut Settings, reads: Option<Reads>, threads: Option<usize>) {
    if let Some(reads) = reads {
        settings.reads = reads;
        set_reads(reads);
    }
    if let Some(threads) = threads {
        settings.read_threads = Some(threads);
        set_read_threads(Some(threads));
    }
}

/// Applies CLI `--no-p2p` and `--p2p-seed` overrides.
pub fn apply_p2p(no_p2p: bool, p2p_seed: bool) {
    if !no_p2p && !p2p_seed {
        return;
    }
    if no_p2p {
        CLI_NO_P2P.store(true, Ordering::Release);
    }
    if p2p_seed {
        CLI_P2P_SEED.store(true, Ordering::Release);
    }
    let mut current = CURRENT.write().unwrap_or_else(|e| e.into_inner());
    if let Some(settings) = current.as_mut() {
        if no_p2p {
            settings.p2p = false;
        }
        if p2p_seed {
            settings.p2p_seed = true;
        }
    }
}

/// Parses a boolean toggle (`1`/`true`/`on`/`yes` or `0`/`false`/`off`/`no`).
fn parse_bool(var: &str, value: &str) -> bool {
    match value.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "on" | "yes" => true,
        "0" | "false" | "off" | "no" => false,
        _ => panic!("{var}={value}: want 1/true/on or 0/false/off"),
    }
}

/// Parses `TESSERA_P2P` and `TESSERA_NO_P2P`. Default is true.
fn parse_p2p(p2p: Option<&str>, no_p2p: Option<&str>) -> bool {
    if no_p2p.is_some_and(|v| parse_bool("TESSERA_NO_P2P", v)) {
        return false;
    }
    match p2p {
        Some(v) => parse_bool("TESSERA_P2P", v),
        None => true,
    }
}

/// Parses `TESSERA_P2P_SEED` (`false` by default).
fn parse_p2p_seed(p2p_seed: Option<&str>) -> bool {
    p2p_seed.is_some_and(|v| parse_bool("TESSERA_P2P_SEED", v))
}

/// Parses a weight read mode name.
pub fn parse_reads(value: &str) -> Option<Reads> {
    match value {
        "cached" => Some(Reads::Cached),
        "direct" => Some(Reads::Direct),
        "mmap" => Some(Reads::Mmap),
        _ => None,
    }
}

/// A `TESSERA_READS` value. Bad values panic.
fn reads(value: &str) -> Reads {
    parse_reads(value)
        .unwrap_or_else(|| panic!("TESSERA_READS={value}: want cached, direct or mmap"))
}

/// Whether `path` is a Linux mount point.
#[cfg(target_os = "linux")]
fn mount_point(path: &Path) -> bool {
    use std::os::unix::fs::MetadataExt;
    let Ok(meta) = std::fs::symlink_metadata(path) else {
        return false;
    };
    if !meta.is_dir() {
        return false;
    }
    let Some(parent) = path.parent() else {
        return false;
    };
    let Ok(parent_meta) = std::fs::metadata(parent) else {
        return false;
    };
    if meta.dev() != parent_meta.dev() {
        return true;
    }
    let target = path.to_string_lossy();
    let Ok(text) = std::fs::read_to_string("/proc/self/mountinfo") else {
        return false;
    };
    text.lines()
        .any(|line| line.split_whitespace().nth(4) == Some(target.as_ref()))
}

/// Whether `path` is a Linux mount point.
#[cfg(not(target_os = "linux"))]
fn mount_point(_path: &Path) -> bool {
    false
}

/// Whether this host boots Kindling OS.
fn kindling_host() -> bool {
    mount_point(Path::new(Attic::KINDLING_MOUNT))
}

/// The current user's home directory, if set.
#[allow(clippy::disallowed_methods, reason = "the one sanctioned reader")]
pub fn home_dir() -> Option<PathBuf> {
    std::env::home_dir()
}

/// Voice store directory, honoring `TESSERA_VOICES_DIR`.
#[allow(clippy::disallowed_methods, reason = "the one sanctioned reader")]
pub fn voices_dir() -> PathBuf {
    match std::env::var("TESSERA_VOICES_DIR") {
        Ok(dir) if !dir.trim().is_empty() => PathBuf::from(dir),
        _ => std::env::temp_dir().join("tessera-voices"),
    }
}

/// Optional check directory, honoring `TESSERA_CHECK`.
#[allow(clippy::disallowed_methods, reason = "the one sanctioned reader")]
pub fn check_dir() -> Option<PathBuf> {
    std::env::var_os("TESSERA_CHECK")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| Some(std::env::home_dir()?.join(".cache/tessera/check")))
}

/// Default carveout lender settings, honoring lender environment overrides.
#[allow(clippy::disallowed_methods, reason = "the one sanctioned reader")]
pub fn attic_default() -> Attic {
    let var = |k: &str| {
        std::env::var_os(k)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    };
    attic_auto(var("TESSERA_ATTIC_KEY_FILE"), &var, kindling_host())
}

/// Builds ordered display-carveout lenders for auto-detection.
fn attic_auto(
    key_file: Option<PathBuf>,
    var: &dyn Fn(&str) -> Option<PathBuf>,
    kindling: bool,
) -> Attic {
    let read_var = |k: &str| var(k).filter(|p| !p.as_os_str().is_empty());
    let spark_sock = read_var("SPARK_ATTIC_SOCK");
    let spark_key = key_file.or_else(|| read_var("SPARK_ATTIC_KEY_FILE"));
    let dispram_sock = read_var("DISPRAM_SOCKET");
    let has_spark = spark_sock.is_some() || spark_key.is_some();
    let has_dispram = dispram_sock.is_some();
    let spark = Attic::spark_attic(
        spark_sock.unwrap_or_else(|| PathBuf::from(Attic::DEFAULT_SOCKET)),
        spark_key.unwrap_or_else(|| PathBuf::from(Attic::DEFAULT_KEY_FILE)),
    );
    let dispram =
        Attic::dispram(dispram_sock.unwrap_or_else(|| PathBuf::from(Attic::DISPRAM_SOCKET)));
    if has_spark && !has_dispram {
        spark
    } else if has_dispram && !has_spark {
        dispram
    } else if kindling {
        dispram.then(spark)
    } else {
        spark.then(dispram)
    }
}

/// Parses `TESSERA_ATTIC` and `TESSERA_ATTIC_KEY_FILE`.
fn parse_attic(
    raw: &str,
    key_file: Option<PathBuf>,
    var: &dyn Fn(&str) -> Option<PathBuf>,
    kindling: bool,
) -> Option<Attic> {
    let read_var = |k: &str| var(k).filter(|p| !p.as_os_str().is_empty());
    match raw {
        "0" | "off" | "false" => None,
        "1" | "on" | "true" => Some(attic_auto(key_file, var, kindling)),
        "attic" | "spark-attic" => Some(Attic::spark_attic(
            read_var("SPARK_ATTIC_SOCK").unwrap_or_else(|| PathBuf::from(Attic::DEFAULT_SOCKET)),
            key_file
                .or_else(|| read_var("SPARK_ATTIC_KEY_FILE"))
                .unwrap_or_else(|| PathBuf::from(Attic::DEFAULT_KEY_FILE)),
        )),
        "dispram" => Some(Attic::dispram(
            read_var("DISPRAM_SOCKET").unwrap_or_else(|| PathBuf::from(Attic::DISPRAM_SOCKET)),
        )),
        other => {
            let socket = PathBuf::from(other);
            if let Some(key) = key_file.or_else(|| read_var("SPARK_ATTIC_KEY_FILE")) {
                return Some(Attic::spark_attic(socket, key));
            }
            let spark = Attic::spark_attic(socket.clone(), PathBuf::from(Attic::DEFAULT_KEY_FILE));
            let dispram = Attic::dispram(socket);
            Some(if kindling || other == Attic::DISPRAM_SOCKET {
                dispram.then(spark)
            } else {
                spark.then(dispram)
            })
        }
    }
}

#[cfg(test)]
mod lib_test;
