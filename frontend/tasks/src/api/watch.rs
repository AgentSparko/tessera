//! A feed of a server's work, for a live view.

use super::{Finish, Step};
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

/// How an answer ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum End {
    Stop,
    Length,
    /// The client left, a stop, or a failed start.
    Early,
}

/// One answer a server makes.
pub struct Run {
    /// The response id, such as `chatcmpl-..`.
    pub name: String,
    pub route: &'static str,
    pub model: String,
    pub prompt: usize,
    pub started: Instant,
    first: OnceLock<Instant>,
    tokens: AtomicUsize,
    cached: AtomicUsize,
    end: OnceLock<(Instant, End)>,
    stop: AtomicBool,
}

impl Run {
    pub fn new(name: &str, route: &'static str, model: &str, prompt: usize) -> Self {
        Self {
            name: name.into(),
            route,
            model: model.into(),
            prompt,
            started: Instant::now(),
            first: OnceLock::new(),
            tokens: AtomicUsize::new(0),
            cached: AtomicUsize::new(0),
            end: OnceLock::new(),
            stop: AtomicBool::new(false),
        }
    }

    /// When the first token or text came.
    pub fn first(&self) -> Option<Instant> {
        self.first.get().copied()
    }

    pub fn tokens(&self) -> usize {
        self.tokens.load(Relaxed)
    }

    /// Prompt tokens the cache covered.
    pub fn cached(&self) -> usize {
        self.cached.load(Relaxed)
    }

    pub fn end(&self) -> Option<(Instant, End)> {
        self.end.get().copied()
    }

    /// Asks the answer to end.
    pub fn stop(&self) {
        self.stop.store(true, Relaxed);
    }
}

/// Takes what a server does, from many threads.
pub trait Watch: Send + Sync {
    fn bound(&self, addr: SocketAddr, connections: usize);
    fn ready(&self, model: &str, seconds: f64);
    fn began(&self, run: Arc<Run>);
    /// A run ended.
    fn ended(&self);
}

static WATCH: OnceLock<Arc<dyn Watch>> = OnceLock::new();

/// Sets the process's watcher. The first call wins.
pub fn set(watch: Arc<dyn Watch>) {
    let _ = WATCH.set(watch);
}

/// The server listens on `addr`.
pub fn bound(addr: SocketAddr, connections: usize) {
    if let Some(watch) = WATCH.get() {
        watch.bound(addr, connections);
    }
}

/// The model `model` is ready.
pub fn ready(model: &str, seconds: f64) {
    if let Some(watch) = WATCH.get() {
        watch.ready(model, seconds);
    }
}

/// Wraps an answer's step callback for the watcher.
pub fn watched<F: FnMut(Step) -> bool>(
    name: &str,
    route: &'static str,
    model: &str,
    prompt: usize,
    mut each: F,
) -> impl FnMut(Step) -> bool + use<F> {
    let run = WATCH.get().map(|watch| {
        let run = Arc::new(Run::new(name, route, model, prompt));
        watch.began(run.clone());
        Running(run)
    });
    move |step| {
        let kept = run.as_ref().is_none_or(|r| r.step(&step));
        let sent = each(step);
        if !sent && let Some(run) = &run {
            run.left();
        }
        sent && kept
    }
}

/// One answer's hold on its run.
pub(crate) struct Running(pub(crate) Arc<Run>);

impl Running {
    /// Records `step`. `false` after `Run::stop`.
    pub(crate) fn step(&self, step: &Step) -> bool {
        let run = &self.0;
        match step {
            Step::Token { .. } => {
                run.tokens.fetch_add(1, Relaxed);
                let _ = run.first.set(Instant::now());
            }
            Step::Text { token, .. } => {
                run.tokens.fetch_max(*token, Relaxed);
                let _ = run.first.set(Instant::now());
            }
            Step::Done {
                finish,
                tokens,
                cached,
                ..
            } => {
                run.tokens.store(*tokens, Relaxed);
                run.cached.store(*cached, Relaxed);
                let end = match finish {
                    _ if run.stop.load(Relaxed) => End::Early,
                    Finish::Stop => End::Stop,
                    Finish::Length => End::Length,
                };
                self.end(end);
            }
            Step::Error { .. } => {
                self.end(End::Early);
                return false;
            }
            _ => {}
        }
        !run.stop.load(Relaxed)
    }

    /// The client left.
    pub(crate) fn left(&self) {
        self.end(End::Early);
    }

    /// Sets the end once, then tells the watcher.
    fn end(&self, end: End) {
        if self.0.end.set((Instant::now(), end)).is_ok()
            && let Some(watch) = WATCH.get()
        {
            watch.ended();
        }
    }
}

impl Drop for Running {
    fn drop(&mut self) {
        self.left();
    }
}
