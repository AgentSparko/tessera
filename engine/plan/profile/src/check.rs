//! Offline NVRTC compilation and `ptxas` spill checks for CUDA kernels.

#[cfg(test)]
mod check_test;

use std::collections::hash_map::RandomState;
use std::collections::{BTreeMap, HashMap};
use std::fs::OpenOptions;
use std::hash::BuildHasher;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use tessera_gpukit::Error;

static NEXT_TMP: AtomicU64 = AtomicU64::new(0);

/// Resource counts reported by `ptxas -v` for one entry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PtxStats {
    pub regs: Option<u32>,
    pub smem: u32,
    pub stack_bytes: Option<u32>,
    pub spill_stores: Option<u32>,
    pub spill_loads: Option<u32>,
    pub barriers: u32,
}

impl PtxStats {
    /// Worst measured spill footprint when all spill fields are present.
    pub fn spill_bytes(self) -> Option<u32> {
        let stack = self.stack_bytes?;
        let stores = self.spill_stores?;
        let loads = self.spill_loads?;
        Some(stack.max(stores).max(loads))
    }

    /// True when any measured spill field is non-zero.
    fn has_spill(self) -> bool {
        self.stack_bytes.is_some_and(|n| n > 0)
            || self.spill_stores.is_some_and(|n| n > 0)
            || self.spill_loads.is_some_and(|n| n > 0)
    }
}

/// Verification result for one compiled kernel entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KernelResult {
    pub entry: String,
    pub rule: String,
    pub kind: &'static str,
    pub dynamic_shared: usize,
    pub threads: usize,
    pub ptx_bytes: usize,
    pub stats: Option<PtxStats>,
    pub error: Option<String>,
}

/// Options for offline NVRTC and `ptxas` verification.
#[derive(Clone, Debug)]
pub struct CheckConfig {
    pub arch: String,
    pub max_spills: Option<u32>,
    pub ptxas: Option<PathBuf>,
    pub run_ptxas: bool,
    pub overrides: Option<PathBuf>,
    pub temp: Option<PathBuf>,
}

impl Default for CheckConfig {
    fn default() -> Self {
        Self {
            arch: "sm_121".into(),
            max_spills: None,
            ptxas: None,
            run_ptxas: true,
            overrides: None,
            temp: None,
        }
    }
}

/// Summary of an offline kernel verification pass.
#[derive(Clone, Debug)]
pub struct CheckReport {
    pub arch: String,
    pub nvrtc: Option<String>,
    pub ptxas: Option<String>,
    pub kernels: Vec<KernelResult>,
}

impl CheckReport {
    /// True when kernels ran and every kernel succeeded.
    pub fn ok(&self) -> bool {
        !self.kernels.is_empty() && self.kernels.iter().all(|k| k.error.is_none())
    }

    /// Count of kernels that failed compilation or spill checks.
    pub fn failed(&self) -> usize {
        self.kernels.iter().filter(|k| k.error.is_some()).count()
    }

    /// Count of kernels with non-zero local spills.
    pub fn spilling(&self) -> usize {
        self.kernels
            .iter()
            .filter(|k| k.stats.is_some_and(PtxStats::has_spill))
            .count()
    }
}

/// One planned kernel entry with its source and launch.
#[derive(Clone)]
pub struct Collected {
    pub entry: String,
    pub rule: String,
    pub kind: &'static str,
    pub source: String,
    pub flags: Vec<String>,
    pub prep_error: Option<String>,
    pub resident: bool,
    pub dynamic_shared: usize,
    pub threads: usize,
}

/// Target architecture string passed to `ptxas --gpu-name`.
fn sm_target(target: &str) -> Result<String, Error> {
    let (major, minor, suffix) = tessera_gpukit::backend::cuda_arch(target)?;
    Ok(format!("sm_{major}{minor}{suffix}"))
}

/// Normalized compilation unit name passed to NVRTC.
fn unit_key(name: &str) -> String {
    match name.is_empty() {
        true => "kernel.cu".into(),
        false if name.contains('.') => name.to_string(),
        false => format!("{name}.cu"),
    }
}

type GroupKey<'a> = (String, &'a str, &'a [String], Option<&'a str>);

/// Groups entries by compile unit, source, flags and error.
fn compile_groups(entries: &[Collected]) -> BTreeMap<GroupKey<'_>, Vec<usize>> {
    let mut groups: BTreeMap<GroupKey<'_>, Vec<usize>> = BTreeMap::new();
    for (idx, item) in entries.iter().enumerate() {
        groups
            .entry((
                unit_key(&item.entry),
                item.source.as_str(),
                item.flags.as_slice(),
                item.prep_error.as_deref(),
            ))
            .or_default()
            .push(idx);
    }
    groups
}

/// Compiler tool versions and paths shared by one report.
struct Tools {
    sm: String,
    ptxas: Option<PathBuf>,
    nvrtc: Option<String>,
}

impl Tools {
    fn resolve(cfg: &CheckConfig) -> Result<Self, Error> {
        Ok(Self {
            sm: sm_target(&cfg.arch)?,
            ptxas: resolve_ptxas(cfg)?,
            nvrtc: nvrtc_tag(),
        })
    }

    fn report(&self, kernels: Vec<KernelResult>) -> CheckReport {
        CheckReport {
            arch: self.sm.clone(),
            nvrtc: self.nvrtc.clone(),
            ptxas: self.ptxas.as_ref().map(|p| p.display().to_string()),
            kernels,
        }
    }
}

impl KernelResult {
    fn file(
        entry: String,
        ptx_bytes: usize,
        stats: Option<PtxStats>,
        error: Option<String>,
    ) -> Self {
        Self {
            entry,
            rule: "file".into(),
            kind: "file",
            dynamic_shared: 0,
            threads: 0,
            ptx_bytes,
            stats,
            error,
        }
    }
}

/// A report holding one standalone file that failed to load.
pub fn file_failed(entry: String, error: String, cfg: &CheckConfig) -> Result<CheckReport, Error> {
    let result = KernelResult::file(entry, 0, None, Some(error));
    Ok(Tools::resolve(cfg)?.report(vec![result]))
}

/// Verifies one standalone CUDA source string offline.
pub fn check_source(
    name: &str,
    entry: Option<&str>,
    source: &str,
    flags: &[&str],
    cfg: &CheckConfig,
) -> Result<CheckReport, Error> {
    let tools = Tools::resolve(cfg)?;
    let unit = match nvrtc_compile(&cfg.arch, name, source, flags) {
        Ok(ptx) => ptx,
        Err(err) => {
            let want = entry.unwrap_or(name).to_string();
            return Ok(tools.report(vec![KernelResult::file(want, 0, None, Some(err))]));
        }
    };
    let found = ptx_entries(&String::from_utf8_lossy(&unit));
    if entry.is_none() && found.is_empty() {
        let msg = format!("missing `.entry` kernel in PTX for `{name}`");
        let result = KernelResult::file(name.into(), unit.len(), None, Some(msg));
        return Ok(tools.report(vec![result]));
    }
    let wanted = entry.map_or_else(|| found.clone(), |e| vec![e.to_string()]);
    let asm = tools
        .ptxas
        .as_deref()
        .map(|b| run_ptxas(b, &tools.sm, &unit, cfg.temp.as_deref()));
    let kernels = wanted
        .into_iter()
        .map(|want| {
            let missing = entry.is_some() && !found.iter().any(|e| e == &want);
            let (stats, error) = eval_entry(&want, missing, &found, asm.as_ref(), cfg.max_spills);
            KernelResult::file(want, unit.len(), stats, error)
        })
        .collect();
    Ok(tools.report(kernels))
}

/// Compiles and checks collected entries, one compile per unit.
pub fn verify(entries: Vec<Collected>, cfg: &CheckConfig) -> Result<CheckReport, Error> {
    let tools = Tools::resolve(cfg)?;
    // Group entries by exact compile unit name and source text.
    let groups: Vec<Vec<usize>> = compile_groups(&entries).into_values().collect();
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .clamp(1, 16)
        .min(groups.len().max(1));
    let next = AtomicUsize::new(0);
    let batch = Mutex::new(Vec::with_capacity(entries.len()));
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                loop {
                    let idx = next.fetch_add(1, Ordering::Relaxed);
                    if idx >= groups.len() {
                        break;
                    }
                    let done = verify_group(&entries, &groups[idx], cfg, &tools);
                    batch.lock().expect("check results").extend(done);
                }
            });
        }
    });
    let mut results: Vec<Option<KernelResult>> = vec![None; entries.len()];
    for (idx, res) in batch.into_inner().expect("check results") {
        results[idx] = Some(res);
    }
    let kernels = results.into_iter().flatten().collect();
    Ok(tools.report(kernels))
}

fn item_result(
    item: &Collected,
    ptx_bytes: usize,
    stats: Option<PtxStats>,
    error: Option<String>,
) -> KernelResult {
    KernelResult {
        entry: item.entry.clone(),
        rule: item.rule.clone(),
        kind: item.kind,
        dynamic_shared: item.dynamic_shared,
        threads: item.threads,
        ptx_bytes,
        stats,
        error,
    }
}

fn verify_group(
    entries: &[Collected],
    indices: &[usize],
    cfg: &CheckConfig,
    tools: &Tools,
) -> Vec<(usize, KernelResult)> {
    let first = &entries[indices[0]];
    let pre_err = first.prep_error.clone().or_else(|| {
        first
            .source
            .is_empty()
            .then(|| format!("kernel `{}` has empty CUDA source", first.entry))
    });
    if let Some(err) = pre_err {
        return indices
            .iter()
            .map(|&idx| (idx, item_result(&entries[idx], 0, None, Some(err.clone()))))
            .collect();
    }
    let flags: Vec<&str> = first.flags.iter().map(String::as_str).collect();
    let unit = nvrtc_compile(&cfg.arch, &first.entry, &first.source, &flags);
    let (ptx_bytes, found, assembled, nvrtc_err) = match unit {
        Ok(ptx) => {
            let found = ptx_entries(&String::from_utf8_lossy(&ptx));
            let asm = tools
                .ptxas
                .as_deref()
                .map(|bin| run_ptxas(bin, &tools.sm, &ptx, cfg.temp.as_deref()));
            (ptx.len(), found, asm, None)
        }
        Err(e) => (0, Vec::new(), None, Some(e)),
    };
    indices
        .iter()
        .map(|&idx| {
            let item = &entries[idx];
            let (stats, error) = match &nvrtc_err {
                Some(e) => (None, Some(e.clone())),
                None => {
                    let missing = !found.iter().any(|e| e == &item.entry);
                    eval_entry(
                        &item.entry,
                        missing,
                        &found,
                        assembled.as_ref(),
                        cfg.max_spills,
                    )
                }
            };
            (idx, item_result(item, ptx_bytes, stats, error))
        })
        .collect()
}

fn eval_entry(
    entry: &str,
    missing: bool,
    found: &[String],
    assembled: Option<&Result<HashMap<String, PtxStats>, String>>,
    max_spills: Option<u32>,
) -> (Option<PtxStats>, Option<String>) {
    match check_entry(entry, missing, found, assembled, max_spills) {
        Ok(stats) => (stats, None),
        Err((stats, msg)) => (stats, Some(msg)),
    }
}

type EntryFailure = (Option<PtxStats>, String);

fn check_entry(
    entry: &str,
    missing: bool,
    found: &[String],
    assembled: Option<&Result<HashMap<String, PtxStats>, String>>,
    max_spills: Option<u32>,
) -> Result<Option<PtxStats>, EntryFailure> {
    if missing {
        let msg = format!(
            "entry `{entry}` not found in PTX (found: [{}])",
            found.join(", ")
        );
        return Err((None, msg));
    }
    let stats = match assembled {
        None => {
            return match max_spills {
                Some(limit) => Err((
                    None,
                    format!("--max-spills {limit} B requested without ptxas stats for `{entry}`"),
                )),
                None => Ok(None),
            };
        }
        Some(Err(e)) => return Err((None, e.clone())),
        Some(Ok(map)) => map.get(entry).copied(),
    };
    let Some(limit) = max_spills else {
        return Ok(stats);
    };
    let s = stats.ok_or_else(|| {
        let msg = format!("missing ptxas stats for `{entry}` under --max-spills {limit} B");
        (None, msg)
    })?;
    let spill = s.spill_bytes().ok_or_else(|| {
        let msg = format!(
            "ptxas reported partial spill stats for `{entry}` under --max-spills {limit} B"
        );
        (Some(s), msg)
    })?;
    if spill > limit {
        let (st, wr, rd) = (
            s.stack_bytes.unwrap_or(0),
            s.spill_stores.unwrap_or(0),
            s.spill_loads.unwrap_or(0),
        );
        let msg = format!(
            "spill {spill} B exceeds --max-spills {limit} B (stack={st} B, stores={wr} B, loads={rd} B)"
        );
        return Err((Some(s), msg));
    }
    Ok(stats)
}

fn nvrtc_tag() -> Option<String> {
    #[cfg(feature = "cuda")]
    {
        tessera_gpukit::cuda::nvrtc_version().map(|(maj, min)| format!("{maj}.{min}"))
    }
    #[cfg(not(feature = "cuda"))]
    {
        None
    }
}

fn nvrtc_compile(arch: &str, name: &str, source: &str, flags: &[&str]) -> Result<Vec<u8>, String> {
    #[cfg(feature = "cuda")]
    {
        tessera_gpukit::cuda::compile_ptx_with(arch, name, source, flags).map_err(|e| e.to_string())
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (arch, name, source, flags);
        Err("this build has no CUDA support (enable feature `cuda`)".into())
    }
}

/// Extracts `.entry <name>` symbols from compiled PTX text.
fn ptx_entries(ptx: &str) -> Vec<String> {
    let mut out = Vec::new();
    for line in ptx.lines() {
        let trimmed = line.trim();
        let Some(rest) = trimmed
            .strip_prefix(".visible .entry ")
            .or_else(|| trimmed.strip_prefix(".entry "))
        else {
            continue;
        };
        let name: String = rest
            .trim_start()
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '$')
            .collect();
        if !name.is_empty() && !out.contains(&name) {
            out.push(name);
        }
    }
    out
}

fn resolve_ptxas(cfg: &CheckConfig) -> Result<Option<PathBuf>, Error> {
    if !cfg.run_ptxas {
        if cfg.max_spills.is_some() {
            return Err(Error::Cuda(
                "--max-spills cannot be combined with --no-ptxas".into(),
            ));
        }
        return Ok(None);
    }
    if let Some(path) = &cfg.ptxas {
        if !path.is_file() {
            return Err(Error::Cuda(format!(
                "ptxas not found at {}",
                path.display()
            )));
        }
        return Ok(Some(path.clone()));
    }
    let found = find_ptxas();
    if found.is_none() && cfg.max_spills.is_some() {
        return Err(Error::Cuda(
            "ptxas not found; pass --ptxas <path> to enforce --max-spills".into(),
        ));
    }
    Ok(found)
}

/// The `ptxas` version triple named by a `--version` log line.
fn parse_release(text: &str) -> Option<(u32, u32, u32)> {
    let after = text.split_once("release ")?;
    let mut numbers = after
        .1
        .split(|c: char| !c.is_ascii_digit())
        .filter_map(|n| n.parse::<u32>().ok());
    let (major, minor) = (numbers.next()?, numbers.next().unwrap_or(0));
    Some((major, minor, numbers.next().unwrap_or(0)))
}

/// The version of `ptxas` at `path`, or none.
fn ptxas_version(ptxas: &Path) -> Option<(u32, u32, u32)> {
    let out = Command::new(ptxas).arg("--version").output().ok()?;
    if !out.status.success() {
        return None;
    }
    parse_release(&String::from_utf8_lossy(&out.stdout))
}

fn find_ptxas() -> Option<PathBuf> {
    let mut candidates = vec![PathBuf::from("ptxas")];
    let mut roots: Vec<PathBuf> = vec![PathBuf::from("/usr/local/cuda/bin/ptxas")];
    if let Ok(entries) = std::fs::read_dir("/usr/local") {
        roots.extend(
            entries
                .filter_map(|e| e.ok())
                .filter(|e| {
                    e.file_name()
                        .to_str()
                        .is_some_and(|n| n.starts_with("cuda-"))
                })
                .map(|e| e.path().join("bin/ptxas")),
        );
    }
    candidates.extend(roots.into_iter().filter(|p| p.is_file()));
    // Old PATH ptxas (CUDA 11) rejects current PTX. Newest wins.
    candidates
        .into_iter()
        .filter_map(|p| ptxas_version(&p).map(|v| (v, p)))
        .max_by_key(|(v, _)| *v)
        .map(|(_, p)| p)
}

struct TempDir(PathBuf);

impl TempDir {
    /// Creates an exclusive private directory under `base`.
    fn create(base: &Path) -> Result<Self, String> {
        let pid = std::process::id();
        for attempt in 0..64u32 {
            let seq = NEXT_TMP.fetch_add(1, Ordering::Relaxed);
            let tag = RandomState::new().hash_one((pid, seq, attempt));
            let dir = base.join(format!("tessera-check-{pid}-{tag:016x}"));
            #[cfg_attr(not(unix), allow(unused_mut))]
            let mut builder = std::fs::DirBuilder::new();
            #[cfg(unix)]
            {
                use std::os::unix::fs::DirBuilderExt;
                builder.mode(0o700);
            }
            match builder.create(&dir) {
                Ok(()) => return Ok(Self(dir)),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(format!("create ptxas temp dir: {e}")),
            }
        }
        Err("create ptxas temp dir: exhausted unique names".into())
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn run_ptxas(
    ptxas: &Path,
    sm_arch: &str,
    ptx: &[u8],
    temp: Option<&Path>,
) -> Result<HashMap<String, PtxStats>, String> {
    let dir = TempDir::create(temp.unwrap_or_else(|| Path::new("/tmp")))?;
    let ptx_path = dir.0.join("input.ptx");
    let cubin_path = dir.0.join("output.cubin");
    // NVRTC includes a trailing NUL byte that ptxas rejects.
    let end = ptx.iter().rposition(|&b| b != 0).map_or(0, |i| i + 1);
    OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&ptx_path)
        .and_then(|mut file| file.write_all(&ptx[..end]))
        .map_err(|e| format!("write ptx temp: {e}"))?;
    let output = Command::new(ptxas)
        .args(["--gpu-name", sm_arch, "-v", "-o"])
        .arg(&cubin_path)
        .arg(&ptx_path)
        .output()
        .map_err(|e| format!("spawn ptxas: {e}"))?;
    let stderr = String::from_utf8_lossy(&output.stderr);
    if !output.status.success() {
        let stdout = String::from_utf8_lossy(&output.stdout);
        let log = format!("{stderr}{stdout}").trim().to_owned();
        if log.is_empty() {
            // No output on failure means ptxas crashed or was killed.
            let status = match output.status.code() {
                Some(code) => format!("exit {code}"),
                None => "signal".into(),
            };
            return Err(format!(
                "ptxas ({sm_arch}) died with {status} and no output; \
                 it likely crashed or ran out of memory"
            ));
        }
        return Err(format!("ptxas ({sm_arch}) failed: {log}"));
    }
    Ok(parse_ptxas(&stderr))
}

/// Extracts the unsigned integer directly before `marker` in `segment`.
fn num_before(segment: &str, marker: &str) -> Option<u32> {
    segment
        .split(marker)
        .next()?
        .split_whitespace()
        .last()?
        .parse()
        .ok()
}

fn merge_max(slot: &mut Option<u32>, value: u32) {
    *slot = Some(slot.map_or(value, |prev| prev.max(value)));
}

/// Parses `ptxas -v` stderr lines into per-entry resource stats.
fn parse_ptxas(stderr: &str) -> HashMap<String, PtxStats> {
    let mut map: HashMap<String, PtxStats> = HashMap::new();
    let mut current: Option<(String, PtxStats, bool)> = None;
    let mut in_props = false;
    let flush = |cur: &mut Option<(String, PtxStats, bool)>,
                 map: &mut HashMap<String, PtxStats>| {
        if let Some((name, stats, true)) = cur.take() {
            map.insert(name, stats);
        }
    };
    for line in stderr.lines().map(str::trim) {
        if let Some(name) = line
            .split("Compiling entry function '")
            .nth(1)
            .and_then(|r| r.split('\'').next())
        {
            flush(&mut current, &mut map);
            current = Some((name.to_string(), PtxStats::default(), false));
            in_props = false;
            continue;
        }
        let Some((ref entry, ref mut stats, ref mut seen)) = current else {
            continue;
        };
        if let Some(prop_fn) = line.split("Function properties for ").nth(1) {
            in_props = prop_fn.trim() == entry;
            continue;
        }
        if in_props && line.contains("stack frame") {
            for part in line.split(',') {
                for (tag, dst) in [
                    ("bytes stack frame", &mut stats.stack_bytes),
                    ("bytes spill stores", &mut stats.spill_stores),
                    ("bytes spill loads", &mut stats.spill_loads),
                ] {
                    if let Some(n) = num_before(part, tag) {
                        merge_max(dst, n);
                        *seen = true;
                    }
                }
            }
            in_props = false;
            continue;
        }
        if let Some(rest) = line.split("Used ").nth(1) {
            for part in rest.split(',') {
                if let Some(n) = num_before(part, "registers") {
                    stats.regs = Some(n);
                    *seen = true;
                } else if let Some(n) = num_before(part, "bytes smem") {
                    stats.smem = n;
                    *seen = true;
                } else if let Some(n) = num_before(part, "barriers") {
                    stats.barriers = n;
                    *seen = true;
                } else if let Some(n) = num_before(part, "bytes cumulative stack size") {
                    merge_max(&mut stats.stack_bytes, n);
                    *seen = true;
                }
            }
        }
    }
    flush(&mut current, &mut map);
    map
}
