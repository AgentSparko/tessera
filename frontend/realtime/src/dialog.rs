//! Serial conversation history, independent of microphone reads.

use crate::prefill::Prompt;
use crate::protocol::{ProtoError, error_event};
use crate::vad;
use serde_json::{Value, json};
use std::collections::VecDeque;
use std::io;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, mpsc};
use tessera_chat::{Message, RenderOptions, ResponseEvent};
use tessera_tasks::Error;
use tessera_tasks::api::{Chat, Generator, LiveSequence, Model, Params, Sink, Step, Tokens};
use tessera_ws::WsSender;

pub(crate) enum Action {
    Configure {
        instructions: Option<String>,
        tools: Option<Vec<Value>>,
    },
    Feedback(Arc<AtomicU64>),
    Partial(String, Option<u32>),
    Item(Message),
    Ask(Option<String>),
    Cancel(Option<String>),
}

fn string(v: &Value, field: &str) -> Result<String, &'static str> {
    v[field]
        .as_str()
        .map(str::to_owned)
        .ok_or("expected a string")
}

impl Action {
    pub fn update(v: &Value) -> Result<Self, &'static str> {
        let instructions = v
            .get("instructions")
            .map(|_| string(v, "instructions"))
            .transpose()?;
        let tools = v
            .get("tools")
            .map(|tools| {
                tools
                    .as_array()
                    .ok_or("expected a tools array")?
                    .iter()
                    .map(|tool| {
                        if tool["type"] != "function" || !tool["name"].is_string() {
                            return Err("expected a named function");
                        }
                        let mut function = tool.clone();
                        function.as_object_mut().unwrap().remove("type");
                        Ok(json!({"type":"function", "function":function}))
                    })
                    .collect::<Result<Vec<_>, _>>()
            })
            .transpose()?;
        Ok(Self::Configure {
            instructions,
            tools,
        })
    }

    pub fn parse(kind: &str, v: &Value) -> Result<Self, &'static str> {
        match kind {
            "response.cancel" => Ok(Self::Cancel(
                v.get("response_id")
                    .map(|_| string(v, "response_id"))
                    .transpose()?,
            )),
            "response.create" => {
                let r = &v["response"];
                Ok(Self::Ask(
                    r.get("instructions")
                        .map(|_| string(r, "instructions"))
                        .transpose()?,
                ))
            }
            "conversation.item.create" => {
                let item = &v["item"];
                if item["type"] == "function_call_output" {
                    let mut msg = Message::text("tool", string(item, "output")?);
                    msg.tool_call_id = Some(string(item, "call_id")?);
                    return Ok(Self::Item(msg));
                }
                let role = string(item, "role")?;
                if item["type"] != "message"
                    || !matches!(role.as_str(), "system" | "user" | "assistant")
                {
                    return Err("expected a user, assistant or system message");
                }
                let mut text = String::new();
                for part in item["content"]
                    .as_array()
                    .ok_or("expected message content")?
                {
                    if !matches!(
                        part["type"].as_str(),
                        Some("text" | "input_text" | "output_text")
                    ) {
                        return Err("expected a text part");
                    }
                    text.push_str(part["text"].as_str().ok_or("expected text")?);
                }
                Ok(Self::Item(Message::text(role, text)))
            }
            _ => Err("unsupported conversation event"),
        }
    }
}

enum Event {
    Input(Action),
    Step(u64, Step),
    Lost(u64),
    Closed,
}

struct Reply {
    inbox: mpsc::Sender<Event>,
    serial: u64,
    active: Arc<AtomicBool>,
}

impl Drop for Reply {
    fn drop(&mut self) {
        if self.active.swap(false, Ordering::AcqRel) {
            let _ = self.inbox.send(Event::Lost(self.serial));
        }
    }
}

impl Reply {
    fn push(&self, step: Step) -> bool {
        if !self.active.load(Ordering::Acquire) {
            return false;
        }
        if matches!(step, Step::Done { .. }) {
            self.active.store(false, Ordering::Release);
        }
        self.inbox.send(Event::Step(self.serial, step)).is_ok()
    }
}

pub(crate) struct Dialog {
    pub semantic: bool,
    inbox: mpsc::Sender<Event>,
    capacity: Arc<AtomicUsize>,
    closed: Arc<AtomicBool>,
}

impl Drop for Dialog {
    fn drop(&mut self) {
        self.closed.store(true, Ordering::Release);
        let _ = self.inbox.send(Event::Closed);
    }
}

impl Dialog {
    pub fn prepare(
        model: &Model,
        session: String,
    ) -> Result<impl FnOnce(WsSender) -> io::Result<Self> + Send + 'static, Error> {
        let chat = model
            .chat
            .clone()
            .ok_or("a conversation needs a chat template")?;
        let generator = model
            .generator
            .clone()
            .ok_or("a conversation needs a generator")?;
        let tokens = model.tokens.clone();
        let live = generator.open_live()?;
        let semantic = live.is_some() && chat.marks_data();
        let context = model.info.context;
        Ok(move |tx| {
            let (inbox, rx) = mpsc::channel();
            let closed = Arc::new(AtomicBool::new(false));
            let capacity = Arc::new(AtomicUsize::new(context));
            let worker = Worker {
                live,
                feedback: Arc::default(),
                chat,
                generator,
                tokens,
                context,
                history: Vec::new(),
                instructions: None,
                tools: Vec::new(),
                tx,
                session,
                serial: 0,
                sent: 0,
                pending: VecDeque::new(),
                inbox: inbox.clone(),
                rx,
                capacity: capacity.clone(),
                closed: closed.clone(),
            };
            std::thread::Builder::new()
                .name("realtime-reply".into())
                .spawn(move || worker.run())?;
            Ok(Self {
                semantic,
                inbox,
                capacity,
                closed,
            })
        })
    }

    pub fn send(&self, action: Action) -> io::Result<()> {
        self.capacity
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_sub(1))
            .map_err(|_| io::Error::other("conversation queue exceeds model context"))?;
        self.inbox
            .send(Event::Input(action))
            .map_err(|_| io::ErrorKind::BrokenPipe.into())
    }

    pub fn transcript(&self, text: String, respond: bool) -> io::Result<()> {
        if !text.trim().is_empty() {
            self.send(Action::Item(Message::text("user", text)))?;
            if respond {
                self.send(Action::Ask(None))?;
            }
        }
        Ok(())
    }
}

struct Worker {
    live: Option<Box<dyn LiveSequence>>,
    feedback: Arc<AtomicU64>,
    chat: Arc<dyn Chat>,
    generator: Arc<dyn Generator>,
    tokens: Arc<dyn Tokens>,
    context: usize,
    history: Vec<Message>,
    instructions: Option<String>,
    tools: Vec<Value>,
    tx: WsSender,
    session: String,
    serial: u64,
    sent: u64,
    pending: VecDeque<Action>,
    inbox: mpsc::Sender<Event>,
    rx: mpsc::Receiver<Event>,
    capacity: Arc<AtomicUsize>,
    closed: Arc<AtomicBool>,
}

impl Worker {
    fn emit(&mut self, mut v: Value) -> Result<(), Error> {
        self.sent += 1;
        v["event_id"] = json!(format!("evt_{}_reply_{}", self.session, self.sent));
        self.tx.send_text(&v.to_string())?;
        Ok(())
    }

    fn run(mut self) {
        while !self.closed.load(Ordering::Acquire) {
            let action = match self.pending.pop_front() {
                Some(a) => a,
                None => match self.rx.recv() {
                    Ok(Event::Input(a)) => a,
                    Ok(Event::Step(..) | Event::Lost(_)) => continue,
                    _ => break,
                },
            };
            self.capacity.fetch_add(1, Ordering::Relaxed);
            match action {
                Action::Feedback(shared) => self.feedback = shared,
                Action::Partial(text, epoch) => {
                    if let Err(e) = self.partial(&text, epoch) {
                        let err = ProtoError::server(e.to_string(), None);
                        if self.emit(error_event("", &err)).is_err() {
                            break;
                        }
                    }
                }
                Action::Configure {
                    instructions,
                    tools,
                } => {
                    if instructions.is_some() {
                        self.instructions = instructions;
                    }
                    if let Some(tools) = tools {
                        self.tools = tools;
                    }
                }
                Action::Item(msg) => {
                    if self.history.len() >= self.context {
                        let err = ProtoError::server("conversation exceeds model context", None);
                        let _ = self.emit(error_event("", &err));
                        break;
                    }
                    self.history.push(msg);
                }
                Action::Cancel(_) => (),
                Action::Ask(instructions) => {
                    self.serial += 1;
                    let id = format!("resp_{}_{}", self.session, self.serial);
                    if self.emit(json!({"type":"response.created","response":{"id":id,"object":"realtime.response","status":"in_progress","output":[]}})).is_err() { break; }
                    let status = match self.answer(&id, instructions) {
                        Ok(status) => status,
                        Err(e) => {
                            let err = ProtoError::server(e.to_string(), None);
                            if self.emit(error_event("", &err)).is_err() {
                                break;
                            }
                            "failed"
                        }
                    };
                    if self.emit(json!({"type":"response.done","response":{"id":id,"object":"realtime.response","status":status}})).is_err() { break; }
                }
            }
        }
    }

    fn partial(&mut self, text: &str, epoch: Option<u32>) -> Result<(), Error> {
        let Some(live) = &mut self.live else {
            return Ok(());
        };
        let mut prompt = Prompt {
            chat: self.chat.as_ref(),
            tokens: self.tokens.as_ref(),
            history: &mut self.history,
            instructions: self.instructions.as_deref(),
            tools: &self.tools,
            context: self.context,
        };
        let Some(epoch) = epoch else {
            return prompt.stable(live.as_mut(), text);
        };
        vad::revert(&self.feedback, epoch);
        if let Some(p) = prompt.score(live.as_mut(), text)? {
            vad::decide(&self.feedback, epoch, p);
            live.rewind()?;
        }
        Ok(())
    }

    fn answer(&mut self, id: &str, instructions: Option<String>) -> Result<&'static str, Error> {
        let options = RenderOptions {
            think: Some(false),
            tools: &self.tools,
            ..Default::default()
        };
        let system = instructions.as_ref().or(self.instructions.as_ref());
        if let Some(text) = system {
            self.history.insert(0, Message::text("system", text));
        }
        let rendered = self.chat.render_options(&self.history, &options);
        if system.is_some() {
            self.history.remove(0);
        }
        let mut prompt = rendered?;
        let tools = !self.tools.is_empty();
        let parser = self
            .chat
            .response()
            .cloned()
            .map(|p| p.with_tools(&self.tools));
        if tools && !parser.as_ref().is_some_and(|p| p.supports_tools()) {
            return Err("the chat model does not support tools".into());
        }
        let skip = parser.as_ref().and_then(|p| p.thinking_off(tools));
        if let Some((end, _)) = skip {
            prompt.push_str(end);
        }
        let ids = self.tokens.encode_chat(&prompt)?;
        if ids.len() >= self.context {
            return Err("conversation exceeds model context".into());
        }
        let params = Params {
            max_tokens: self.context - ids.len(),
            raw: parser.is_some(),
            starts_thinking: parser.as_ref().is_some_and(|p| p.starts_thinking(&prompt)),
            starts_content: parser.as_ref().is_some_and(|p| p.starts_content(&prompt)),
            thinking_budget: skip.and_then(|(_, b)| b),
            ..Default::default()
        };
        let mut stream = parser
            .as_ref()
            .map(|p| p.stream_with(tools, params.starts_thinking, params.starts_content));
        let serial = self.serial;
        let running = Arc::new(AtomicBool::new(true));
        let reply = Reply {
            inbox: self.inbox.clone(),
            serial,
            active: running.clone(),
        };
        let closed = self.closed.clone();
        let sink: Sink = Box::new(move |step| !closed.load(Ordering::Acquire) && reply.push(step));
        if let Some(live) = &mut self.live {
            live.set(ids)?;
            live.generate(params, sink)?;
        } else {
            self.generator.generate(ids, params, sink)?;
        }
        let item = format!("item_{id}");
        let mut text = String::new();
        let mut raw = String::new();
        let mut events = Vec::new();
        let status = loop {
            let (piece, done) = match self.rx.recv()? {
                Event::Closed => return Ok("cancelled"),
                Event::Input(Action::Cancel(target)) => {
                    self.capacity.fetch_add(1, Ordering::Relaxed);
                    if target.as_deref().is_none_or(|s| s == id) {
                        running.store(false, Ordering::Release);
                        if let Some(live) = &mut self.live {
                            live.cancel()?;
                        }
                        break "cancelled";
                    }
                    continue;
                }
                Event::Input(a) => {
                    self.pending.push_back(a);
                    continue;
                }
                Event::Lost(n) if n == serial => {
                    return Err("generation stopped without completion".into());
                }
                Event::Lost(_) => continue,
                Event::Step(n, _) if n != serial => continue,
                Event::Step(_, Step::Token { text, .. } | Step::Text { text, .. }) => (text, None),
                Event::Step(_, Step::Done { text, finish, .. }) => (text, Some(finish)),
                Event::Step(..) => continue,
            };
            if tools {
                raw.push_str(&piece);
            }
            if let Some(s) = &mut stream {
                s.push(&piece, &mut events);
                if done.is_some() {
                    s.finish(&mut events);
                }
            } else {
                events.push(ResponseEvent::Content(piece));
            }
            for event in events.drain(..) {
                if let ResponseEvent::Content(delta) = event
                    && !delta.is_empty()
                {
                    text.push_str(&delta);
                    self.emit(json!({"type":"response.output_text.delta","response_id":id,"item_id":item,"output_index":0,"content_index":0,"delta":delta}))?;
                }
            }
            if let Some(finish) = done {
                break if finish == tessera_tasks::api::Finish::Stop {
                    "completed"
                } else {
                    "incomplete"
                };
            }
        };
        if !text.is_empty() {
            self.emit(json!({"type":"response.output_text.done","response_id":id,"item_id":item,"output_index":0,"content_index":0,"text":text}))?;
        }
        let mut msg = Message::text("assistant", text);
        if tools
            && status == "completed"
            && let Some(p) = parser
        {
            let mut calls = p
                .parse_in(
                    &raw,
                    true,
                    p.starts_thinking(&prompt),
                    p.starts_content(&prompt),
                    true,
                )
                .tool_calls;
            if calls.iter().any(|call| {
                !self
                    .tools
                    .iter()
                    .any(|t| t["function"]["name"] == call.function.name)
            }) {
                return Err("undeclared function call".into());
            }
            for (index, call) in calls.iter_mut().enumerate() {
                let name = &call.function.name;
                let call_id = format!("call_{id}_{index}");
                call.id = Some(call_id.clone());
                self.emit(json!({"type":"response.function_call_arguments.done","response_id":id,"item_id":call_id,"output_index":index,"call_id":call_id,"name":name,"arguments":call.function.arguments.to_string()}))?;
            }
            if !calls.is_empty() {
                msg.tool_calls = Some(calls);
            }
        }
        if msg.tool_calls.is_some() || msg.content.as_ref().is_some_and(|t| !t.is_empty()) {
            self.history.push(msg);
        }
        Ok(status)
    }
}
