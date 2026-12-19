//! Offline CUDA kernel compilation and spill verification without a GPU.

#[cfg(test)]
mod check_test;

use crate::Error;
use crate::kernels::group;
use crate::overrides;
use crate::run::Run;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use tessera_engine_settings::{Backend, Settings};
use tessera_gpukit::platform::{Asked, Platform};
use tessera_gpukit::{Error as GpuError, Limits};
use tessera_lower::{Plan, Source, Step};
pub use tessera_profile::check::{CheckConfig, CheckReport, KernelResult};
use tessera_profile::check::{Collected, check_source, file_failed, verify};

/// Applies disk-cache and NVRTC flag settings before offline checks.
pub fn configure(settings: &Settings) {
    crate::configure(settings);
}

/// Builds a synthetic CUDA `Platform` for offline lowering.
fn target_platform(target: &str) -> Result<Platform, Error> {
    let (major, minor, _) = tessera_gpukit::backend::cuda_arch(target)?;
    let arch = format!("sm_{major}{minor}");
    if let Some(p) = Platform::preset(Backend::Cuda.name(), &arch) {
        return Ok(p);
    }
    let limits = Limits {
        lanes: 32,
        group_bytes: 48 * 1024,
        dynamic_group_bytes: 99 * 1024,
        group_threads: 1024,
        compiler: true,
        pdl: false,
        msl_bfloat: false,
        tensor_ops: false,
        max_buffer_bytes: None,
    };
    Ok(Platform::new(Asked {
        backend: Backend::Cuda.name(),
        arch: arch.clone(),
        name: format!("offline {arch}"),
        driver: "13.0".into(),
        limits,
        units: 48,
        bandwidth: 273e9,
        integrated: false,
        memory: 128u64 << 30,
    }))
}

struct Captured {
    id: u64,
    closed: bool,
    platform: Platform,
    entries: BTreeMap<(String, String), Collected>,
}

static NEXT_SESSION: AtomicU64 = AtomicU64::new(1);

thread_local! {
    static ACTIVE: RefCell<Option<Arc<Mutex<Captured>>>> = const { RefCell::new(None) };
}

fn slot_is(slot: &Option<Arc<Mutex<Captured>>>, id: u64) -> bool {
    slot.as_ref()
        .is_some_and(|c| c.lock().is_ok_and(|g| g.id == id))
}

/// Replaces the slot with `to` if it holds `id`.
fn clear_slot(id: u64, to: Option<Arc<Mutex<Captured>>>) -> bool {
    ACTIVE
        .try_with(|cell| {
            let mut slot = cell.borrow_mut();
            let same = slot_is(&slot, id);
            if same {
                *slot = to;
            }
            same
        })
        .unwrap_or(false)
}

/// The active session on this thread, unless it is closed.
fn open_session() -> Option<Arc<Mutex<Captured>>> {
    ACTIVE.with(|cell| {
        let slot = cell.borrow();
        let arc = slot.as_ref()?;
        (!arc.lock().ok()?.closed).then(|| arc.clone())
    })
}

/// Check session handle forwarded to an intended loader thread.
#[derive(Clone)]
pub struct Scope(Arc<Mutex<Captured>>);

struct ScopeGuard {
    id: u64,
    prev: Option<Arc<Mutex<Captured>>>,
}

impl Drop for ScopeGuard {
    fn drop(&mut self) {
        clear_slot(self.id, self.prev.take());
    }
}

impl Scope {
    /// Runs `f` with this check session active on this thread.
    pub fn run<R>(self, f: impl FnOnce() -> R) -> R {
        let id = self.0.lock().expect("check session").id;
        let prev = ACTIVE.with(|cell| cell.borrow_mut().replace(self.0));
        let _guard = ScopeGuard { id, prev };
        f()
    }
}

/// Returns the current thread's check session scope, if active.
pub fn current_scope() -> Option<Scope> {
    open_session().map(Scope)
}

/// Guard holding an active offline kernel collection session.
pub struct Session {
    id: u64,
    handle: Arc<Mutex<Captured>>,
    live: bool,
}

impl Session {
    /// Ends collection and verifies all captured kernels.
    pub fn finish(mut self, cfg: &CheckConfig) -> Result<CheckReport, Error> {
        self.live = false;
        let owned = clear_slot(self.id, None);
        let mut captured = self.handle.lock().expect("check session");
        let was_closed = captured.closed;
        captured.closed = true;
        if !owned || was_closed {
            return Err(GpuError::Cuda(
                "offline kernel check session was lost before finish".into(),
            )
            .into());
        }
        let entries: Vec<Collected> = std::mem::take(&mut captured.entries)
            .into_values()
            .collect();
        drop(captured);
        verify_collected(entries, cfg)
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        if !self.live {
            return;
        }
        if let Ok(mut captured) = self.handle.lock() {
            captured.closed = true;
        }
        clear_slot(self.id, None);
    }
}

/// Starts offline kernel collection for CUDA `target`.
pub fn start(target: &str) -> Result<Session, Error> {
    let platform = target_platform(target)?;
    if active() {
        return Err(
            GpuError::Cuda("an offline kernel check session is already active".into()).into(),
        );
    }
    ACTIVE.with(|cell| {
        let mut slot = cell.borrow_mut();
        let id = NEXT_SESSION.fetch_add(1, Ordering::Relaxed);
        let handle = Arc::new(Mutex::new(Captured {
            id,
            closed: false,
            platform,
            entries: BTreeMap::new(),
        }));
        *slot = Some(handle.clone());
        Ok(Session {
            id,
            handle,
            live: true,
        })
    })
}

/// Whether offline kernel verification mode is active on this thread.
pub fn active() -> bool {
    open_session().is_some()
}

/// Active synthetic GPU backend while checking offline.
pub(crate) fn backend() -> Option<Backend> {
    active().then_some(Backend::Cuda)
}

/// Active synthetic GPU platform while checking offline.
pub(crate) fn platform() -> Option<Platform> {
    let session = open_session()?;
    let guard = session.lock().ok()?;
    Some(guard.platform.clone())
}

/// Opens a capture runner if offline verification is active.
pub(crate) fn open(plan: &Plan) -> Option<Box<dyn Run>> {
    let arc = open_session()?;
    let platform = arc.lock().expect("check session").platform.clone();
    Some(crate::sizer::passive(
        plan,
        platform,
        "offline check",
        move |p| {
            let mut guard = arc.lock().expect("check session");
            if !guard.closed {
                collect_plan(p, &mut guard.entries);
            }
        },
    ))
}

fn collect_step(step: &Step, out: &mut BTreeMap<(String, String), Collected>) {
    let src = step.kernel.source();
    let entry = overrides::entry(&src).to_string();
    let kind = match src {
        Source::Fixed { .. } => "fixed",
        Source::Made(_) => "made",
    };
    let source = overrides::text(step, Backend::Cuda);
    if entry.is_empty() && source.is_empty() {
        return;
    }
    let key = (entry.clone(), source.clone());
    let resident = step.kernel.resident().is_some();
    let dynamic_shared = step
        .kernel
        .resident()
        .map_or(step.kernel.needs().dynamic_shared, |r| r.shared as usize);
    let threads = step
        .kernel
        .resident()
        .map_or_else(|| group(step), |r| r.threads as usize);
    out.entry(key)
        .and_modify(|item| {
            item.resident |= resident;
            item.dynamic_shared = item.dynamic_shared.max(dynamic_shared);
            item.threads = item.threads.max(threads);
        })
        .or_insert(Collected {
            entry,
            rule: step.rule.to_string(),
            kind,
            source,
            flags: Vec::new(),
            prep_error: None,
            resident,
            dynamic_shared,
            threads,
        });
}

fn collect_plan(plan: &Plan, out: &mut BTreeMap<(String, String), Collected>) {
    for step in &plan.steps {
        collect_step(step, out);
    }
}

/// Verifies one standalone CUDA file offline.
pub fn check_file(
    path: &Path,
    entry: Option<&str>,
    cfg: &CheckConfig,
) -> Result<CheckReport, Error> {
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("kernel.cu");
    match overrides::load_file(path, Backend::Cuda)? {
        Ok((source, launch)) => {
            let flags = launch.as_ref().map_or_else(Vec::new, |l| l.flags());
            Ok(check_source(name, entry, &source, &flags, cfg)?)
        }
        Err(err) => Ok(file_failed(entry.unwrap_or(name).to_string(), err, cfg)?),
    }
}

fn verify_collected(mut entries: Vec<Collected>, cfg: &CheckConfig) -> Result<CheckReport, Error> {
    if let Some(dir) = &cfg.overrides {
        for item in &mut entries {
            let planned = item.source.clone();
            match overrides::load_entry(dir, Backend::Cuda, &item.entry, item.resident, || planned)
            {
                Ok(Some(prep)) => {
                    item.source = prep.source;
                    item.kind = "override";
                    if let Some(launch) = prep.launch {
                        item.flags = launch.nvrtc_flags;
                        item.threads = launch.threads.map_or(item.threads, |t| t as usize);
                        item.dynamic_shared = launch
                            .dynamic_shared
                            .map_or(item.dynamic_shared, |s| s as usize);
                    }
                }
                Ok(None) => {}
                Err(err) => {
                    item.kind = "override";
                    item.prep_error = Some(err);
                }
            }
        }
    }
    Ok(verify(entries, cfg)?)
}
