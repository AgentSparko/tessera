//! The UI loop: the session on the main thread.

use std::panic::{self, AssertUnwindSafe};
use std::path::Path;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};
use tern_sdk::{Error, Font, Options, Session, Surface, SurfaceOptions};

use crate::state::{EDITOR, Mode, State};
use crate::status::Report;
use crate::{Msg, SHARED, Shared, board};

/// The open surfaces.
#[derive(Default)]
struct Surfaces {
    flow: Option<Surface>,
    chat: Option<Surface>,
    page: Option<Surface>,
    /// The last status report written.
    report: Option<Report>,
}

/// A connected session, before the command runs.
pub struct Ui {
    session: Session<Msg>,
    shared: Arc<Shared>,
}

/// How the command ended.
pub enum Ended<T> {
    Done(T),
    /// The person stopped the command.
    Stopped,
}

/// Handshakes on this thread. `None` without TSP.
pub fn connect() -> Option<Ui> {
    let options = Options::new().app("tesserax").feature("send");
    let options = options.version(env!("CARGO_PKG_VERSION"));
    let session = Session::<Msg>::connect(options).ok()??;
    let waker = session.waker()?;
    let shared = Arc::new(Shared {
        state: Mutex::new(State::default()),
        changed: Condvar::new(),
        waker,
        start: Instant::now(),
    });
    assert!(
        SHARED.set(shared.clone()).is_ok(),
        "one connect for each process"
    );
    tessera_tasks::api::watch::set(shared.clone());
    Some(Ui { session, shared })
}

/// Closes the views and restores the terminal.
pub fn leave() {
    let Some(shared) = SHARED.get().cloned() else {
        return;
    };
    shared.change(|s, _| s.leave = true);
    let _ = shared.wait(|_| None::<()>);
}

/// Joins the worker. Panics again if it did.
fn join<T>(handle: JoinHandle<thread::Result<T>>) -> T {
    match handle.join().expect("the command thread catches panics") {
        Ok(value) => value,
        Err(payload) => panic::resume_unwind(payload),
    }
}

/// Opens the flow surface once the first block exists.
fn open_flow(session: &mut Session<Msg>) -> Result<Surface, Error> {
    session.open(SurfaceOptions::flow().title("tesserax").font(Font::Sans))
}

/// Reads an image and sends it as a blob.
fn read_and_blob(session: &mut Session<Msg>, path: &Path, mime: &str) -> Result<String, ()> {
    let bytes = std::fs::read(path).map_err(|_| ())?;
    session.blob(bytes, Some(mime)).map_err(|_| ())
}

/// The chat composer's look: Tern draws the rest.
const CHAT_CSS: &str = include_str!("chat.css");

/// Opens a surface when `want` turns on, closes when off.
fn toggle(
    session: &mut Session<Msg>,
    slot: &mut Option<Surface>,
    want: bool,
    options: SurfaceOptions,
) -> Result<bool, Error> {
    match (want, *slot) {
        (true, None) => {
            *slot = Some(session.open(options.font(Font::Sans))?);
            Ok(true)
        }
        (false, Some(sf)) => {
            session.close_surface(sf, false)?;
            *slot = None;
            Ok(false)
        }
        _ => Ok(false),
    }
}

/// Opens and closes the chat and page surfaces.
fn surfaces(session: &mut Session<Msg>, shared: &Shared, open: &mut Surfaces) -> Result<(), Error> {
    let mode = shared.lock().mode;
    let chat = SurfaceOptions::inline().title("tesserax chat").chat(true);
    let was = open.chat.is_some();
    if toggle(session, &mut open.chat, mode == Mode::Chat, chat)? {
        let sf = open.chat.expect("the chat surface just opened");
        session.stylesheet(sf, "chat", Some(CHAT_CSS))?;
        session.render(sf, shared.lock().chat_view(shared.now()))?;
        session.focus(sf, Some(EDITOR))?;
        // Push the title, then name the folded caption.
        let title = format!("\x1b[22;0t\x1b]0;Chat with {}\x07", shared.lock().model());
        session.write_raw(title.as_bytes())?;
    } else if was && open.chat.is_none() {
        session.write_raw(b"\x1b[23;0t")?;
    }
    let page = SurfaceOptions::screen().title("tesserax serve");
    toggle(session, &mut open.page, mode == Mode::Page, page)?;
    if open.page.is_some() {
        let tokens = board::metric("tessera:generation_tokens_total");
        shared.lock().tick(shared.now(), tokens);
    }
    Ok(())
}

/// One loop pass: input, surfaces, previews, render.
fn body(
    session: &mut Session<Msg>,
    shared: &Arc<Shared>,
    open: &mut Surfaces,
) -> Result<(), Error> {
    // Pages and live tune blocks redraw clocks each second.
    let tick = open.page.is_some() || shared.lock().has_live_tune();
    let wait = tick.then_some(Duration::from_secs(1));
    if let Some(input) = session.next(wait)? {
        shared.lock().input(input, shared.now());
        shared.changed.notify_all();
    }
    let status = shared.lock().status();
    if status != open.report {
        if let Some(report) = &status {
            session.write_raw(report.osc().as_bytes())?;
        }
        open.report = status;
    }
    let refocus = std::mem::take(&mut shared.lock().refocus);
    if refocus && let Some(sf) = open.chat {
        session.focus(sf, Some(EDITOR))?;
    }
    if open.flow.is_none() && !shared.lock().is_empty() {
        open.flow = Some(open_flow(session)?);
    }
    surfaces(session, shared, open)?;
    let previews = shared.lock().previews();
    for (index, path, mime) in previews {
        let blob = read_and_blob(session, &path, mime);
        shared.lock().preview(index, blob);
    }
    if let Some(sf) = open.flow {
        let view = shared.lock().view(shared.now());
        session.render(sf, view)?;
    }
    if let Some(sf) = open.chat {
        let view = shared.lock().chat_view(shared.now());
        session.render(sf, view)?;
    }
    if let Some(sf) = open.page {
        let view = shared.lock().page_view(shared.now());
        session.render(sf, view)?;
    }
    Ok(())
}

impl Ui {
    /// Runs `work` on a thread and draws here.
    pub fn run<T: Send + 'static>(self, work: impl FnOnce() -> T + Send + 'static) -> Ended<T> {
        let Ui {
            mut session,
            shared,
        } = self;
        let ended = shared.clone();
        let handle = thread::Builder::new()
            .name("command".into())
            .stack_size(8 << 20)
            .spawn(move || {
                let out = panic::catch_unwind(AssertUnwindSafe(work));
                ended.change(|s, now| s.finish(now));
                out
            })
            .expect("spawn the command thread");
        let mut open = Surfaces::default();
        loop {
            let (done, quit, leave) = {
                let state = shared.lock();
                (state.done, state.quit, state.leave)
            };
            if quit || done {
                if let Some(sf) = open.flow {
                    let _ = session.render(sf, shared.lock().view(shared.now()));
                }
                // An interrupt reports idle, an end its outcome.
                let last = if quit {
                    Some(Report::Idle)
                } else {
                    shared.lock().status()
                };
                if let Some(last) = last.filter(|r| open.report.as_ref() != Some(r)) {
                    let _ = session.write_raw(last.osc().as_bytes());
                }
                let _ = session.close();
                if quit {
                    return Ended::Stopped;
                }
                return Ended::Done(join(handle));
            }
            if leave {
                let _ = session.close();
                shared.change(|s, _| s.closed = true);
                return Ended::Done(join(handle));
            }
            if body(&mut session, &shared, &mut open).is_err() {
                drop(session);
                shared.change(|s, now| {
                    s.dead = true;
                    s.end_chat(now);
                });
                let value = join(handle);
                println!("{}", shared.lock().view(shared.now()).plain(80));
                return Ended::Done(value);
            }
        }
    }
}
