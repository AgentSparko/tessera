//! Counts the kernels of one plan as they compile.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use tessera_engine_settings::progress::{Progress, Step, Unit};

/// A compile shows its entry name after this long.
const SLOW: Duration = Duration::from_secs(3);
/// How often the line looks for a slow compile.
const LOOK: Duration = Duration::from_secs(1);

/// One compile in flight.
struct Active {
    id: u64,
    entry: String,
    since: Instant,
}

struct Shared {
    step: Step,
    /// Steps whose kernels are already built or stored.
    ready: usize,
    next: AtomicU64,
    active: Mutex<Vec<Active>>,
    stopped: Mutex<bool>,
    wake: Condvar,
}

/// Shows a plan's compiles. Ready kernels are not counted.
pub(crate) struct Tally {
    shared: Option<Arc<Shared>>,
    watcher: Option<JoinHandle<()>>,
}

/// One compile that `begin` started.
pub(crate) struct Token(u64);

impl Shared {
    fn label(&self) -> String {
        let active = self.active.lock().unwrap_or_else(|e| e.into_inner());
        let slow = active.iter().min_by_key(|a| a.since);
        let ready = self.ready;
        match slow.filter(|a| a.since.elapsed() >= SLOW) {
            Some(a) => {
                let secs = a.since.elapsed().as_secs();
                format!("compiling kernels ({ready} ready, {} {secs} s)", a.entry)
            }
            None => format!("compiling kernels ({ready} ready)"),
        }
    }

    /// Looks for slow compiles until stopped.
    fn watch(&self) {
        let mut shown = self.label();
        let mut stopped = self.stopped.lock().unwrap_or_else(|e| e.into_inner());
        while !*stopped {
            let (guard, _) = (self.wake)
                .wait_timeout(stopped, LOOK)
                .unwrap_or_else(|e| e.into_inner());
            stopped = guard;
            let label = self.label();
            if label != shown {
                self.step.rename(label.as_str());
                self.step.advance(0);
                shown = label;
            }
        }
    }
}

impl Tally {
    /// `total` kernels compile and `ready` steps need none.
    pub(crate) fn new(progress: &Progress, total: usize, ready: usize) -> Self {
        if total == 0 || !progress.listening() {
            return Self {
                shared: None,
                watcher: None,
            };
        }
        let step = progress.step("compiling kernels", Unit::Items, Some(total as u64));
        let shared = Arc::new(Shared {
            step,
            ready,
            next: AtomicU64::new(0),
            active: Mutex::new(Vec::new()),
            stopped: Mutex::new(false),
            wake: Condvar::new(),
        });
        shared.step.rename(shared.label());
        shared.step.advance(0);
        let from = shared.clone();
        let watcher = std::thread::spawn(move || from.watch());
        Self {
            shared: Some(shared),
            watcher: Some(watcher),
        }
    }

    /// Notes that the compile of `entry` starts.
    pub(crate) fn begin(&self, entry: &str) -> Token {
        let Some(shared) = &self.shared else {
            return Token(0);
        };
        let id = shared.next.fetch_add(1, Ordering::Relaxed);
        let mut active = shared.active.lock().unwrap_or_else(|e| e.into_inner());
        active.push(Active {
            id,
            entry: entry.to_string(),
            since: Instant::now(),
        });
        Token(id)
    }

    /// Counts one finished compile.
    pub(crate) fn end(&self, token: Token) {
        let Some(shared) = &self.shared else {
            return;
        };
        let mut active = shared.active.lock().unwrap_or_else(|e| e.into_inner());
        active.retain(|a| a.id != token.0);
        drop(active);
        shared.step.add(1);
    }

    fn stop(&mut self) {
        let Some(shared) = &self.shared else {
            return;
        };
        *shared.stopped.lock().unwrap_or_else(|e| e.into_inner()) = true;
        shared.wake.notify_all();
        if let Some(watcher) = self.watcher.take() {
            let _ = watcher.join();
        }
    }

    pub(crate) fn finish(mut self) {
        self.stop();
        if let Some(shared) = self.shared.take()
            && let Ok(shared) = Arc::try_unwrap(shared)
        {
            shared.step.finish();
        }
    }
}

impl Drop for Tally {
    fn drop(&mut self) {
        self.stop();
    }
}
