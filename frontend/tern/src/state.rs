//! The views' state: the transcript and the flags.

use crate::compose::{Compose, Typed};
use crate::page::Page;
use crate::status::Report;
use crate::steps::Steps;
use crate::tune::Tune;
use crate::{Msg, blocks, board};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;
use tern_sdk::ui::{self, Icon, Transition, Wrap};
use tern_sdk::{Input, Node, View, nodes};
use tessera_engine::progress::Event;
use tessera_tasks::api::watch::Run;
use tessera_tasks::task::Value;

/// The chat editor's node id, from its keys.
pub(crate) const EDITOR: &str = "dock.composer.line.ed";

/// The prop naming a node's part in Tern's composer.
const PART: &str = "composerPart";

/// One part of the transcript.
pub(crate) enum Block {
    Steps(Steps),
    /// Answer text. `live` while more may arrive.
    Answer {
        text: String,
        live: bool,
    },
    Records(Vec<Value>),
    /// A file the task wrote. `blob` holds its preview.
    File {
        path: PathBuf,
        blob: Option<Result<String, ()>>,
    },
    Note(String),
    /// A command waiting for a yes or no.
    Ask {
        command: String,
        answer: Option<bool>,
    },
    /// A line the person sent in a chat.
    User(String),
    /// A result with its own view.
    Shown(Node<Msg>),
    /// Live autotune progress and executive scorecard.
    Tune(Box<Tune>),
}

/// A block and its last built node.
struct Entry {
    block: Block,
    /// `None` when a reducer changed the block.
    built: Option<Node<Msg>>,
}

/// The surface the person works in.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Mode {
    #[default]
    Flow,
    Chat,
    /// The serve page.
    Page,
}

/// One chat answer's pieces and when they came.
struct Pace {
    first: Duration,
    last: Duration,
    /// Pieces streamed. A piece is about one token.
    pieces: usize,
}

impl Pace {
    /// Pieces a second from the first piece to the last.
    fn rate(&self) -> f64 {
        let secs = self.last.saturating_sub(self.first).as_secs_f64();
        match secs > 0.0 {
            true => self.pieces as f64 / secs,
            false => 0.0,
        }
    }
}

/// The transcript, and the flags the UI loop reads.
#[derive(Default)]
pub(crate) struct State {
    entries: Vec<Entry>,
    /// The index of the last `Ask` block.
    ask: Option<usize>,
    /// The command returned.
    pub(crate) done: bool,
    /// The person asked to stop.
    pub(crate) quit: bool,
    /// The command asked to close the views.
    pub(crate) leave: bool,
    /// The views closed after `leave`.
    pub(crate) closed: bool,
    /// The connection failed.
    pub(crate) dead: bool,
    pub(crate) mode: Mode,
    /// The chat's blocks: the first, and the end once over.
    chat: Option<(usize, Option<usize>)>,
    compose: Compose,
    turns: usize,
    /// A sent line for `turn`. `Some(None)` ends the chat.
    typed: Option<Option<String>>,
    /// The editor asked for the keys back.
    pub(crate) refocus: bool,
    /// The latest chat answer's pace.
    pace: Option<Pace>,
    /// The chat's answer tokens, all turns.
    tokens: usize,
    /// The model the chat talks with.
    pub(crate) model: Option<String>,
    page: Page,
    /// The command's failure, once shown.
    pub(crate) failed: Option<String>,
}

impl State {
    /// The last block, marked changed.
    fn last(&mut self) -> Option<&mut Block> {
        let entry = self.entries.last_mut()?;
        entry.built = None;
        Some(&mut entry.block)
    }

    /// Pushes a `Shown` result.
    pub(crate) fn show(&mut self, node: Node<Msg>, now: Duration) {
        self.push(Block::Shown(node), now);
    }

    /// Updates the tune block, starting a fresh one on `init`.
    pub(crate) fn tune(&mut self, event: &serde_json::Value, now: Duration) {
        let is_init = event.get("kind").and_then(serde_json::Value::as_str) == Some("init");
        if is_init {
            self.halt_live_tune(now);
        } else {
            for entry in self.entries.iter_mut().rev() {
                if let Block::Tune(tune) = &mut entry.block {
                    entry.built = None;
                    return tune.apply(event, now);
                }
            }
        }
        let mut tune = Box::new(Tune::new(now));
        tune.apply(event, now);
        self.push(Block::Tune(tune), now);
    }

    /// Marks any unfinished tune blocks stopped at `now`.
    fn halt_live_tune(&mut self, now: Duration) {
        for entry in self.entries.iter_mut().rev() {
            if let Block::Tune(tune) = &mut entry.block
                && tune.is_live()
            {
                tune.halt(now);
                entry.built = None;
            }
        }
    }

    /// Whether an active autotune block needs per-second clock ticks.
    pub(crate) fn has_live_tune(&self) -> bool {
        !self.done
            && self
                .entries
                .iter()
                .rev()
                .any(|e| matches!(&e.block, Block::Tune(t) if t.is_live()))
    }

    /// Pushes `block`, settling a `Steps` group before it.
    fn push(&mut self, block: Block, now: Duration) {
        self.seal();
        if let Some(Block::Steps(steps)) = self.last() {
            steps.settle(now);
        }
        self.entries.push(Entry { block, built: None });
    }

    /// Ends a live answer: later text starts a new one.
    fn seal(&mut self) {
        if let Some(Entry {
            block: Block::Answer { live: true, .. },
            ..
        }) = self.entries.last()
            && let Some(Block::Answer { live, .. }) = self.last()
        {
            *live = false;
        }
    }

    /// One progress event. A known step updates its own group.
    pub(crate) fn report(&mut self, event: &Event, now: Duration) {
        for entry in self.entries.iter_mut().rev() {
            if let Block::Steps(steps) = &mut entry.block
                && steps.owns(event)
            {
                entry.built = None;
                return steps.apply(event, now);
            }
        }
        if let Some(Block::Steps(steps)) = self.last() {
            return steps.apply(event, now);
        }
        let mut steps = Steps::default();
        steps.apply(event, now);
        self.push(Block::Steps(steps), now);
    }

    /// Answer text, as it comes. Chat answers count pace.
    pub(crate) fn text(&mut self, piece: &str, now: Duration) {
        if self.mode == Mode::Chat {
            let pace = self.pace.get_or_insert(Pace {
                first: now,
                last: now,
                pieces: 0,
            });
            pace.pieces += 1;
            pace.last = now;
            self.tokens += 1;
        }
        if let Some(Block::Answer { text, live: true }) = self.last() {
            return text.push_str(piece);
        }
        let text = piece.into();
        self.push(Block::Answer { text, live: true }, now);
    }

    pub(crate) fn record(&mut self, record: Value, now: Duration) {
        if let Some(Block::Records(records)) = self.last() {
            return records.push(record);
        }
        self.push(Block::Records(vec![record]), now);
    }

    pub(crate) fn file(&mut self, path: &Path, now: Duration) {
        let path = path.to_owned();
        self.push(Block::File { path, blob: None }, now);
    }

    /// Notes join the newest `Steps` group, else stand alone.
    pub(crate) fn note(&mut self, text: &str, now: Duration) {
        let tail = self
            .entries
            .iter_mut()
            .rev()
            .find(|e| !matches!(e.block, Block::Note(_)));
        if let Some(entry) = tail
            && let Block::Steps(steps) = &mut entry.block
        {
            entry.built = None;
            return steps.fact(text);
        }
        if text.starts_with("warning") {
            return self.push(Block::Note(text.into()), now);
        }
        // The steps that follow join this note's group.
        let mut steps = Steps::default();
        steps.fact(text);
        self.push(Block::Steps(steps), now);
    }

    /// Pushes an `Ask` for `command`.
    pub(crate) fn ask(&mut self, command: &str, now: Duration) {
        let command = command.into();
        self.push(
            Block::Ask {
                command,
                answer: None,
            },
            now,
        );
        self.ask = Some(self.entries.len() - 1);
    }

    /// The answer to the last `Ask`, once given.
    pub(crate) fn answer(&self) -> Option<bool> {
        match self.entries[self.ask?].block {
            Block::Ask { answer, .. } => answer,
            _ => unreachable!("`ask` indexes an `Ask` block"),
        }
    }

    /// The pane's status, once there is output.
    pub(crate) fn status(&self) -> Option<Report> {
        if let Some(i) = self.ask
            && let Block::Ask {
                command,
                answer: None,
            } = &self.entries[i].block
        {
            return Some(Report::Asking(format!("Run {command}?")));
        }
        if let Some(error) = &self.failed {
            return Some(Report::Failed(error.clone()));
        }
        match self.mode {
            Mode::Page => Some(Report::Working(None)),
            Mode::Chat if !self.compose.waiting => Some(Report::Working(None)),
            Mode::Chat if self.turns == 0 => Some(Report::Idle),
            Mode::Chat => Some(Report::Done),
            Mode::Flow if self.entries.is_empty() => None,
            Mode::Flow if self.done => Some(Report::Done),
            Mode::Flow => Some(Report::Working(self.percent())),
        }
    }

    /// The newest open step's or live tune's percent.
    fn percent(&self) -> Option<u8> {
        for entry in self.entries.iter().rev() {
            match &entry.block {
                Block::Steps(steps) if !steps.is_settled() => return steps.percent(),
                Block::Tune(tune) if tune.is_live() => return Some(tune.percent()),
                _ => {}
            }
        }
        None
    }

    /// One key or control event.
    pub(crate) fn input(&mut self, input: Input<Msg>, now: Duration) {
        if let Input::Key(key) = &input
            && key.is("ctrl+c")
        {
            match self.mode {
                Mode::Page => self.leave_page(now),
                _ => self.quit = true,
            }
        } else if self.ask.is_some() && self.answer().is_none() {
            self.reply(&input);
        } else if let Input::Msg(Msg::Focus, _) = &input {
            self.refocus = true;
        } else if let Input::Msg(Msg::Send(line), _) = &input
            && self.mode == Mode::Chat
            && self.compose.waiting
        {
            self.send(Typed::Line(line.clone()), now);
        } else if let Input::Key(key) = &input
            && self.mode == Mode::Chat
            && let Some(typed) = self.compose.key(key)
        {
            self.send(typed, now);
        } else if self.mode == Mode::Page {
            match &input {
                Input::Key(key) if self.page.key(key) => self.leave_page(now),
                Input::Msg(msg, _) => self.page.act(msg),
                _ => {}
            }
        }
    }

    /// Quits the page and keeps a line about the server.
    fn leave_page(&mut self, now: Duration) {
        let requests = board::served();
        let up = board::uptime(now.saturating_sub(self.page.start));
        self.push(
            Block::Note(format!("served {requests} requests in {up}")),
            now,
        );
        self.quit = true;
    }

    /// The server listens: the page opens.
    pub(crate) fn bound(&mut self, addr: SocketAddr, connections: usize, now: Duration) {
        self.mode = Mode::Page;
        self.page.addr = Some(addr);
        self.page.connections = connections;
        self.page.start = now;
    }

    pub(crate) fn ready(&mut self, model: &str) {
        self.page.model = Some(model.into());
    }

    pub(crate) fn began(&mut self, run: Arc<Run>) {
        self.page.runs.push(run);
    }

    /// One page pass: a token sample, then old runs go.
    pub(crate) fn tick(&mut self, now: Duration, tokens: u64) {
        self.page.sample(now, tokens);
        self.page.prune();
    }

    /// Answers the waiting `Ask` from a key or a button.
    fn reply(&mut self, input: &Input<Msg>) {
        let allow = match input {
            Input::Key(k) if k.is("enter") || k.is("y") => true,
            Input::Key(k) if k.is("escape") || k.is("n") => false,
            Input::Msg(Msg::Allow, _) => true,
            Input::Msg(Msg::Deny, _) => false,
            _ => return,
        };
        let entry = &mut self.entries[self.ask.expect("an ask waits")];
        if let Block::Ask { answer, .. } = &mut entry.block {
            *answer = Some(allow);
            entry.built = None;
        }
    }

    /// Waits for a line. The first wait opens the chat.
    pub(crate) fn begin_turn(&mut self) {
        self.seal();
        if self.chat.is_none() {
            self.chat = Some((self.entries.len(), None));
            self.mode = Mode::Chat;
        }
        self.compose.waiting = true;
    }

    /// The sent line. `Some(None)` ends the chat.
    pub(crate) fn take_turn(&mut self) -> Option<Option<String>> {
        self.typed.take()
    }

    /// Hands a sent line or the chat's end to `turn`.
    fn send(&mut self, typed: Typed, now: Duration) {
        self.compose.waiting = false;
        match typed {
            Typed::Line(line) => {
                self.turns += 1;
                self.push(Block::User(line.clone()), now);
                self.typed = Some(Some(line));
                self.pace = None;
            }
            Typed::End => {
                self.end_chat(now);
                self.typed = Some(None);
            }
        }
    }

    /// Closes an open chat, noting its turns.
    pub(crate) fn end_chat(&mut self, now: Duration) {
        let Some((_, to @ None)) = &mut self.chat else {
            return;
        };
        *to = Some(self.entries.len());
        self.mode = Mode::Flow;
        let turns = turns(self.turns);
        self.push(Block::Note(format!("chat ended: {turns}")), now);
    }

    /// The command returned: settles open steps and tune blocks.
    pub(crate) fn finish(&mut self, now: Duration) {
        self.seal();
        if let Some(Block::Steps(steps)) = self.last() {
            steps.settle(now);
        }
        self.halt_live_tune(now);
        self.done = true;
    }

    /// Image files without a preview yet: index, path, mime.
    pub(crate) fn previews(&self) -> Vec<(usize, PathBuf, &'static str)> {
        let mut out = Vec::new();
        for (index, entry) in self.entries.iter().enumerate() {
            if let Block::File { path, blob: None } = &entry.block
                && let Some(mime) = mime(path)
            {
                out.push((index, path.clone(), mime));
            }
        }
        out
    }

    /// Stores the preview of the `File` block at `index`.
    pub(crate) fn preview(&mut self, index: usize, blob: Result<String, ()>) {
        let entry = &mut self.entries[index];
        let Block::File { blob: slot, .. } = &mut entry.block else {
            unreachable!("`previews` gives only `File` blocks");
        };
        *slot = Some(blob);
        entry.built = None;
    }

    /// Whether the transcript has no blocks.
    pub(crate) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The flow view. Rebuilds only changed blocks and open steps.
    pub(crate) fn view(&mut self, now: Duration) -> View<Msg> {
        // An open chat draws on its own surface.
        let (hidden, ended) = match self.chat {
            Some((from, Some(to))) => (0..0, from..to),
            Some((from, None)) => (from..self.entries.len(), 0..0),
            None => (0..0, 0..0),
        };
        let mut nodes = Vec::with_capacity(self.entries.len());
        for (i, entry) in self.entries.iter_mut().enumerate() {
            if hidden.contains(&i) {
                continue;
            }
            let ticking = matches!(&entry.block, Block::Steps(s) if !s.is_settled())
                || (!self.done && matches!(&entry.block, Block::Tune(t) if t.is_live()));
            let node = match &entry.built {
                Some(node) if !ticking => node.clone(),
                _ => {
                    let node = match ended.contains(&i) {
                        true => blocks::chat(&entry.block, now),
                        false => blocks::view(&entry.block, now),
                    };
                    let node = node.key(format!("b{i}"));
                    entry.built = Some(node.clone());
                    node
                }
            };
            nodes.push(node);
        }
        View::new().main(nodes)
    }

    /// The chat view: its blocks, then the composer.
    pub(crate) fn chat_view(&self, now: Duration) -> View<Msg> {
        let (from, _) = self.chat.expect("a chat view needs a chat");
        // New turns fade in, and the blocks they push glide.
        let mut main = ui::col().transition(Transition::Layout);
        if self.turns == 0 {
            let hint = blocks::muted("Enter sends · Esc ends the chat");
            let hint = hint.prop("chatPart", "notice").motion_key("hint");
            main = main.child(hint.key("hint"));
        }
        for (i, entry) in self.entries.iter().enumerate().skip(from) {
            let key = format!("b{i}");
            let node = blocks::chat(&entry.block, now).motion_key(key.clone());
            main = main.child(node.key(key));
        }
        let editor = ui::editor()
            .key("ed")
            .text(self.compose.draft())
            .cursor(self.compose.cursor_utf16())
            .placeholder(format!("Message {}", self.model()))
            .sendable(self.compose.waiting)
            .on_send(|line| Msg::Send(line.to_owned()))
            .on_focus(Msg::Focus);
        let line = ui::row().key("line").prop(PART, "fold-row").child(editor);
        let model = ui::row()
            .key("model")
            .prop(PART, "model")
            .align("center")
            .child(ui::icon(Icon::Cpu).key("icon"))
            .child(ui::text(self.model()).key("name").wrap(Wrap::None));
        let live = self.pace.as_ref().filter(|_| !self.compose.waiting);
        let (lead, tokens, role) = match live {
            Some(pace) => {
                let rate = ui::text(format!("{:.0} tok/s", pace.rate())).role("tessera.rate");
                (rate, pace.pieces, "tessera.chat.live")
            }
            None => {
                let turns = ui::text(turns(self.turns)).role("tessera.turns");
                (turns, self.tokens, "tessera.chat")
            }
        };
        let mut usage = ui::row()
            .key("usage")
            .role("tessera.usage")
            .child(lead.key("lead").wrap(Wrap::None));
        if tokens > 0 {
            let tokens = ui::text(format!("{tokens} tok")).role("tessera.tokens");
            usage = usage.child(tokens.key("tokens").wrap(Wrap::None));
        }
        let bar = ui::row()
            .key("bar")
            .prop(PART, "bar")
            .align("center")
            .child(model)
            .child(ui::row().key("gap").grow(1.0))
            .child(usage);
        // Tern folds a marked composer while the pane is unfocused.
        let composer = ui::col()
            .key("composer")
            .role(role)
            .prop(PART, "composer")
            .children(nodes![line, bar]);
        View::new().main(main).dock(nodes![composer])
    }

    /// The chat's model, named before the first turn.
    pub(crate) fn model(&self) -> &str {
        self.model.as_deref().expect("a chat names its model first")
    }

    /// The serve page, with this process's steps and notes.
    pub(crate) fn page_view(&self, now: Duration) -> View<Msg> {
        let mut load = Vec::new();
        for (i, entry) in self.entries.iter().enumerate() {
            if let Block::Steps(_) | Block::Note(_) = entry.block {
                load.push(blocks::view(&entry.block, now).key(format!("b{i}")));
            }
        }
        board::view(&self.page, load, now)
    }
}

/// `1 turn`, `2 turns`.
fn turns(n: usize) -> String {
    match n {
        1 => "1 turn".to_owned(),
        n => format!("{n} turns"),
    }
}

/// The mime of a file Tern can preview.
fn mime(path: &Path) -> Option<&'static str> {
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    match ext.as_str() {
        "png" => Some("image/png"),
        "jpg" | "jpeg" => Some("image/jpeg"),
        "webp" => Some("image/webp"),
        "gif" => Some("image/gif"),
        _ => None,
    }
}
