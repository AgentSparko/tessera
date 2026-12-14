//! Tern views for the `tesserax` command.

mod blocks;
mod board;
mod compose;
#[cfg(test)]
mod compose_test;
mod page;
#[cfg(test)]
mod page_test;
mod shown;
#[cfg(test)]
mod shown_test;
mod state;
#[cfg(test)]
mod state_test;
mod status;
#[cfg(test)]
mod status_test;
mod steps;
#[cfg(test)]
mod steps_test;
mod tune;
pub mod tune_state;
#[cfg(test)]
mod tune_test;
mod ui;

pub use ui::{Ended, connect, leave};

use shown::view;
use state::State;
use std::net::SocketAddr;
use std::path::Path;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};
use tern_sdk::Waker;
use tessera_engine::progress::{Event, Progress, Report};
use tessera_tasks::api::watch::{Run, Watch};
use tessera_tasks::task::{Sink, Value};

/// The views of this process, once connected.
static SHARED: OnceLock<Arc<Shared>> = OnceLock::new();

/// The state the UI thread shares with the command threads.
struct Shared {
    state: Mutex<State>,
    changed: Condvar,
    waker: Waker,
    /// The views' clock starts here.
    start: Instant,
}

/// A message from a control in a view.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Msg {
    Allow,
    Deny,
    /// The chat editor asked for the keys.
    Focus,
    /// A page tab, by id.
    Tab(String),
    /// A requests filter, by id.
    Filter(String),
    /// A requests row, by run name.
    Row(String),
    /// Asks to cancel the selected run.
    Cancel,
    /// Closes the cancel prompt.
    Keep,
    /// Confirms the cancel.
    Stop,
    /// Tern submitted a line to the chat.
    Send(String),
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().expect("the views state lock")
    }

    /// Time on the views' clock.
    fn now(&self) -> Duration {
        self.start.elapsed()
    }

    /// Runs one reducer, then wakes every waiter.
    fn change<T>(&self, reduce: impl FnOnce(&mut State, Duration) -> T) -> T {
        let out = reduce(&mut self.lock(), self.now());
        self.changed.notify_all();
        self.waker.wake();
        out
    }

    /// Waits for `ready`. `None` once the views are gone.
    fn wait<T>(&self, mut ready: impl FnMut(&mut State) -> Option<T>) -> Option<T> {
        let mut state = self.lock();
        loop {
            if state.dead || state.closed {
                return None;
            }
            if let Some(out) = ready(&mut state) {
                return Some(out);
            }
            state = self.changed.wait(state).expect("the views state lock");
        }
    }
}

impl Report for Shared {
    fn report(&self, event: &Event) {
        self.change(|s, now| s.report(event, now));
    }

    fn note(&self, text: &str) {
        self.change(|s, now| s.note(text, now));
    }
}

impl Watch for Shared {
    fn bound(&self, addr: SocketAddr, connections: usize) {
        self.change(|s, now| s.bound(addr, connections, now));
    }

    fn ready(&self, model: &str, _seconds: f64) {
        self.change(|s, _| s.ready(model));
    }

    fn began(&self, run: Arc<Run>) {
        self.change(|s, _| s.began(run));
    }

    fn ended(&self) {
        self.waker.wake();
    }
}

/// The connected views as a sink.
pub fn sink() -> Option<Tern> {
    SHARED.get().cloned().map(Tern)
}

/// Sends one autotune event to the connected Tern block.
pub fn tune_event(event: &serde_json::Value) -> bool {
    let Some(shared) = SHARED.get() else {
        return false;
    };
    shared.change(|s, now| {
        if s.closed || s.dead {
            return false;
        }
        s.tune(event, now);
        true
    })
}

/// A sink that draws into the connected views.
#[derive(Clone)]
pub struct Tern(Arc<Shared>);

impl Sink for Tern {
    fn text(&mut self, piece: &str) {
        self.0.change(|s, now| s.text(piece, now));
    }

    fn record(&mut self, record: Value) {
        self.0.change(|s, now| s.record(record, now));
    }

    fn file(&mut self, path: &Path) {
        self.0.change(|s, now| s.file(path, now));
    }

    fn note(&mut self, text: &str) {
        self.0.change(|s, now| s.note(text, now));
    }

    fn confirm(&mut self, command: &str) -> Option<bool> {
        self.0.change(|s, now| s.ask(command, now));
        self.0.wait(|s| s.answer())
    }

    fn model(&mut self, name: &str) {
        self.0.change(|s, _| s.model = Some(name.into()));
    }

    fn turn(&mut self) -> Option<String> {
        self.0.change(|s, _| s.begin_turn());
        self.0.wait(|s| s.take_turn()).flatten()
    }

    fn progress(&self) -> Progress {
        Progress::new(self.0.clone())
    }

    fn show(&mut self, shown: tessera_tasks::task::Shown<'_>) -> bool {
        let node: tern_sdk::Node<Msg> = view(&shown);
        let failed = match shown {
            tessera_tasks::task::Shown::Failed(message, _) => Some(message.to_owned()),
            _ => None,
        };
        self.0.change(|s, now| {
            if s.closed || s.dead {
                return false;
            }
            s.failed = failed;
            s.show(node, now);
            true
        })
    }

    fn passthrough(&self) -> bool {
        true
    }
}
