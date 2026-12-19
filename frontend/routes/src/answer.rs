//! Completions and chat completions, whole or streamed.

use crate::echo::{EchoPrompt, format_logprobs, parse_logprobs, parse_prompt_lp};
use crate::http::{Body, Peer, Request, Response};
use crate::wire::{self, Chat, Common, Completion, Prompt, Refusal, ResponseFormat, bad, refuse};
use crate::{CancelGuard, Fed, Model, Slot, Usage, recv_step, take_meta, with_model};
use serde_json::{Map, Value, json};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use tessera_chat::{ResponseEvent, ResponseParser, ToolCall};
use tessera_engine::{Ask, Cancel};
use tessera_tasks::api::{Finish, Params, Refused, Step, StepLogprob, ToolChoice};

/// Validates a body's raw sampling knobs. `model` fills unset ones.
macro_rules! sampling {
    ($model:expr, $c:expr) => {
        $model
            .default_sampling
            .resolve(
                $c.temperature,
                $c.think_temperature,
                $c.top_p,
                $c.top_k,
                $c.min_p,
                $c.seed,
            )
            .map_err(|(msg, field)| $crate::wire::bad(msg, field))
    };
}
pub(crate) use sampling;

/// An answer's OpenAI shape.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Kind {
    Text,
    Chat,
}

/// How a chat answer parses structured output blocks.
#[derive(Default)]
struct Parsing {
    parser: Option<ResponseParser>,
    tools: bool,
    parallel_tools: bool,
    thinking: bool,
    content: bool,
    tool_choice: ToolChoice,
    guide_choice: ToolChoice,
    allowed_tools: Vec<String>,
    forced_prefix: String,
    thinking_budget: Option<u32>,
}

/// An answer in flight, and how to report it.
struct Started {
    kind: Kind,
    id: String,
    model: String,
    prompt_tokens: usize,
    stream: bool,
    usage: bool,
    logprobs: bool,
    echo: Option<EchoPrompt>,
    parsing: Parsing,
    steps: mpsc::Receiver<Step>,
    ask: AskHold,
    cancel: Cancel,
}

fn finish(f: Finish, called: bool) -> &'static str {
    match (f, called) {
        (Finish::Stop, true) => "tool_calls",
        (Finish::Stop, false) => "stop",
        (Finish::Length, _) => "length",
    }
}

/// A process-unique answer id, and the route it answers.
fn fresh_id(kind: Kind) -> (String, &'static str) {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let (prefix, route) = match kind {
        Kind::Text => ("cmpl", "/v1/completions"),
        Kind::Chat => ("chatcmpl", "/v1/chat/completions"),
    };
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    (format!("{prefix}-{:x}{n:x}", wire::now()), route)
}

/// Generates a fresh tool-call id unique within this process.
pub(crate) fn next_call_id() -> String {
    wire::next_id("call")
}

/// A tool-call id unique within this process.
fn call_id(call: &ToolCall) -> String {
    call.id.clone().unwrap_or_else(next_call_id)
}

/// Serializes tool call arguments into a JSON string.
pub(crate) fn format_args(arguments: &Value) -> String {
    match arguments {
        Value::String(s) => s.clone(),
        other => serde_json::to_string(other).unwrap_or_else(|_| "{}".into()),
    }
}

/// Formats one tool call in OpenAI's JSON shape.
fn format_call(call: &ToolCall, index: Option<usize>) -> Value {
    let args = format_args(&call.function.arguments);
    let mut obj = json!({
        "id": call_id(call),
        "type": call.kind,
        "function": {"name": call.function.name, "arguments": args},
    });
    if let Some(i) = index {
        obj["index"] = json!(i);
    }
    obj
}

/// The tokens asked for, or the room the context leaves.
pub(crate) fn budget(
    model: &Model,
    prompt: usize,
    asked: Option<usize>,
    param: &'static str,
) -> Result<usize, Refusal> {
    let context = model.info.context;
    let room = context.saturating_sub(prompt);
    match asked {
        Some(0) => Err(bad(format!("{param} must be at least 1"), param)),
        Some(n) if n <= room => Ok(n),
        None if room > 0 => Ok(room),
        _ => {
            let n = asked.unwrap_or(0);
            let message = format!(
                "This model's maximum context length is {context} tokens. However, you \
                 requested {} tokens ({prompt} in the messages, {n} in the completion). \
                 Please reduce the length of the messages or completion.",
                prompt + n
            );
            Err(bad(message, param))
        }
    }
}

/// Shared handle releasing a request's profile hold once.
#[derive(Clone)]
pub(crate) struct AskHold(Option<Arc<Mutex<Option<Ask>>>>);
impl AskHold {
    pub(crate) fn release(&self) {
        let ask = self
            .0
            .as_ref()
            .and_then(|a| a.lock().unwrap_or_else(|e| e.into_inner()).take());
        drop(ask);
    }
}
impl Drop for AskHold {
    fn drop(&mut self) {
        self.release();
    }
}
/// Sends steps to `sink`, releasing `ask` before `Done`.
pub(crate) fn sender(
    sink: mpsc::Sender<Step>,
    ask: Option<Ask>,
    cancel: Cancel,
) -> (impl FnMut(Step) -> bool, AskHold) {
    let shared = ask.map(|a| Arc::new(Mutex::new(Some(a))));
    let hold = AskHold(shared.clone());
    let emit = move |step: Step| {
        if cancel.is_set() {
            hold.release();
            return false;
        }
        if matches!(step, Step::Done { .. }) {
            hold.release();
        }
        let sent = sink.send(step).is_ok();
        if !sent {
            hold.release();
        }
        sent
    };
    (emit, AskHold(shared))
}

/// Starts the answer to `prompt` on the model's generator.
fn start(
    model: &Model,
    kind: Kind,
    (prompt, images): (Vec<u32>, Vec<Vec<u8>>),
    common: Common,
    echo: Option<EchoPrompt>,
    parsing: Parsing,
    (ask, cancel): (Option<Ask>, Cancel),
) -> Result<Started, Refusal> {
    let generator = model
        .generator
        .as_ref()
        .ok_or_else(|| refuse(404, "the model does not generate text", None))?;
    if prompt.is_empty() {
        return Err(bad("the prompt is empty", "prompt"));
    }
    let sampling = sampling!(model, common)?;
    let penalties = common.penalties()?;
    let thinking = common.thinking()?;
    let sequence = common.sequence()?;
    let (prompt, visual) = if images.is_empty() {
        (prompt, None)
    } else {
        let (expanded, vis) = generator
            .prepare_visual(prompt, &images)
            .map_err(|e| bad(e.to_string(), "messages"))?;
        (expanded, Some(vis))
    };
    let logprobs = parse_logprobs(kind, common.logprobs.as_ref(), common.top_logprobs)?;
    let echo = echo.map(|mut e| {
        if e.text.is_some() {
            e.echo_top = logprobs;
        }
        e.first_token = model.tokens.decode_raw(&prompt[..1]);
        e
    });
    let prompt_logprobs = echo.as_ref().and_then(EchoPrompt::need_top);
    let max_tokens = match (common.max_tokens, prompt_logprobs.is_some()) {
        (Some(0), true) if prompt.len() <= model.info.context => 0,
        _ => budget(model, prompt.len(), common.max_tokens, "max_tokens")?,
    };
    let min_tokens = common.min_tokens.unwrap_or(0);
    if min_tokens > max_tokens {
        return Err(bad("min_tokens must not exceed max_tokens", "min_tokens"));
    }
    let params = Params {
        max_tokens,
        min_tokens,
        stop: common.stop.map(wire::Strings::list).unwrap_or_default(),
        format: common.response_format.and_then(ResponseFormat::format),
        raw: parsing.parser.is_some(),
        sampling,
        penalties,
        thinking,
        sequence,
        loop_guard: common.loop_guard.clone().unwrap_or_default(),
        starts_thinking: parsing.thinking,
        starts_content: parsing.content,
        logprobs,
        prompt_logprobs,
        tool_choice: parsing.guide_choice.clone(),
        thinking_budget: parsing.thinking_budget,
        cancel: Some(cancel.clone()),
    };
    let (sink, steps) = mpsc::channel();
    let prompt_tokens = prompt.len();
    let (id, route) = fresh_id(kind);
    let (each, ask) = sender(sink, ask, cancel.clone());
    let (each, meter) = crate::watch_steps(&id, route, &model.info.name, prompt_tokens, each);
    generator
        .generate_visual(prompt, visual, params, Box::new(each))
        .map_err(|e| match e.downcast_ref::<Refused>() {
            Some(why) => bad(why.0.clone(), why.1),
            None => refuse(500, e.to_string(), None),
        })?;
    meter.admit();
    Ok(Started {
        kind,
        id,
        model: model.info.name.clone(),
        prompt_tokens,
        stream: common.stream,
        usage: common.stream_options.is_some_and(|o| o.include_usage),
        logprobs: logprobs.is_some(),
        echo,
        parsing,
        steps,
        ask,
        cancel,
    })
}

fn complete(model: &Model, body: &[u8], ctx: (Option<Ask>, Cancel)) -> Result<Started, Refusal> {
    let c: Completion = wire::parse(model, body)?;
    let echo_on = c.echo.unwrap_or(false);
    let prompt_top = parse_prompt_lp(c.prompt_logprobs.as_ref())?;
    let mut parsing = Parsing::default();
    let (prompt, prompt_text) = match c.prompt {
        Prompt::Ids(ids) => {
            let text = echo_on.then(|| model.tokens.decode(&ids));
            (ids, text)
        }
        Prompt::Text(texts) => match texts.list().as_slice() {
            [text] => {
                let aug = match &model.recall {
                    Some(rec) => rec.augment_prompt(text),
                    None => std::borrow::Cow::Borrowed(text.as_str()),
                };
                let text = aug.as_ref();
                let parser = model.chat.as_ref().and_then(|ch| ch.response());
                parsing.thinking = parser.is_some_and(|p| p.starts_thinking(text));
                let ids = model
                    .tokens
                    .encode(text)
                    .map_err(|e| bad(e.to_string(), "prompt"))?;
                (ids, echo_on.then(|| text.to_string()))
            }
            _ => return Err(bad("give one prompt per request", "prompt")),
        },
    };
    let echo = (echo_on || prompt_top.is_some()).then(|| EchoPrompt {
        text: prompt_text,
        first_token: String::new(),
        echo_top: None,
        prompt_top,
    });
    start(
        model,
        Kind::Text,
        (prompt, vec![]),
        c.common,
        echo,
        parsing,
        ctx,
    )
}

fn chat(model: &Model, body: &[u8], ctx: (Option<Ask>, Cancel)) -> Result<Started, Refusal> {
    let mut c: Chat = wire::parse(model, body)?;
    let given_tools = c.messages.tools.as_deref().unwrap_or(&[]);
    let allowed_tools: Vec<String> = given_tools
        .iter()
        .map(|t| t.function.name.clone())
        .collect();
    let (allow_tools, tool_choice) = match &c.tool_choice {
        Some(choice) => choice.resolve(given_tools)?,
        None => (true, ToolChoice::Auto),
    };
    if tool_choice != ToolChoice::Auto && c.common.response_format.is_some() {
        return Err(bad(
            "`tool_choice` cannot force a tool call with `response_format`",
            "tool_choice",
        ));
    }
    let mut parser = model.chat.as_ref().and_then(|ch| ch.response().cloned());
    let has_tools = allow_tools && !given_tools.is_empty();
    if has_tools && parser.as_ref().is_none_or(|p| !p.supports_tools()) {
        return Err(bad("this model does not support tool calling", "tools"));
    }
    let guided = !matches!(c.common.response_format, None | Some(ResponseFormat::Text));
    let (mut prompt, images, thinking_budget) = crate::render(
        model,
        c.messages,
        (allow_tools, guided),
        &tool_choice,
        c.thinking_budget,
        &mut parser,
    )?;
    let (thinking, content, forced_prefix, guide_choice) =
        force_prefix(model, parser.as_ref(), &mut prompt, &tool_choice)?;
    let prompt = model
        .tokens
        .encode_chat(&prompt)
        .map_err(|e| bad(e.to_string(), "messages"))?;
    c.common.max_tokens = c.max_completion_tokens.or(c.common.max_tokens);
    let parsing = Parsing {
        parser,
        tools: has_tools,
        parallel_tools: c.parallel_tool_calls.unwrap_or(true),
        thinking,
        content,
        tool_choice,
        guide_choice,
        allowed_tools,
        forced_prefix,
        thinking_budget,
    };
    start(
        model,
        Kind::Chat,
        (prompt, images),
        c.common,
        None,
        parsing,
        ctx,
    )
}

impl Started {
    fn object(&self) -> &'static str {
        match (self.kind, self.stream) {
            (Kind::Text, _) => "text_completion",
            (Kind::Chat, false) => "chat.completion",
            (Kind::Chat, true) => "chat.completion.chunk",
        }
    }

    /// One choice: whole text, or a piece of a stream.
    fn choice(
        &self,
        text: &str,
        end: Option<Finish>,
        logprobs: &[StepLogprob],
    ) -> Result<Value, Refusal> {
        let reason = end.map(|f| finish(f, false));
        let lp = format_logprobs(self.kind, self.logprobs, logprobs);
        match (self.kind, self.stream) {
            (Kind::Text, _) => {
                Ok(json!({"index": 0, "text": text, "logprobs": lp, "finish_reason": reason}))
            }
            (Kind::Chat, false) => self.chat_choice(text, end, lp),
            (Kind::Chat, true) => {
                let delta = match text.is_empty() {
                    true => json!({}),
                    false => json!({"content": text}),
                };
                Ok(self.delta_choice(delta, reason, lp))
            }
        }
    }

    fn delta_choice(&self, delta: Value, reason: Option<&str>, logprobs: Value) -> Value {
        json!({"index": 0, "delta": delta, "logprobs": logprobs, "finish_reason": reason})
    }

    fn chat_choice(
        &self,
        text: &str,
        end: Option<Finish>,
        logprobs: Value,
    ) -> Result<Value, Refusal> {
        let Some(parser) = &self.parsing.parser else {
            return Ok(json!({
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "logprobs": logprobs,
                "finish_reason": end.map(|f| finish(f, false)),
            }));
        };
        let p = &self.parsing;
        let parsed = parser.parse_in(
            text,
            p.tools,
            p.thinking,
            p.content,
            end == Some(Finish::Stop),
        );
        let limit = match self.parsing.parallel_tools {
            true => parsed.tool_calls.len(),
            false => 1.min(parsed.tool_calls.len()),
        };
        let chosen = &parsed.tool_calls[..limit];
        check_calls(&p.tool_choice, &p.allowed_tools, chosen)?;
        let called = !chosen.is_empty();
        let mut msg = Map::new();
        msg.insert("role".into(), json!("assistant"));
        let content = match (called, parsed.content.is_empty()) {
            (true, true) => Value::Null,
            _ => Value::String(parsed.content),
        };
        msg.insert("content".into(), content);
        if !parsed.commentary.is_empty() {
            msg.insert("commentary".into(), Value::String(parsed.commentary));
        }
        if !parsed.reasoning.is_empty() {
            msg.insert("reasoning_content".into(), Value::String(parsed.reasoning));
        }
        if called {
            let calls: Vec<Value> = chosen.iter().map(|c| format_call(c, None)).collect();
            msg.insert("tool_calls".into(), Value::Array(calls));
        }
        Ok(json!({
            "index": 0,
            "message": Value::Object(msg),
            "logprobs": logprobs,
            "finish_reason": end.map(|f| finish(f, called)),
        }))
    }

    /// Formats a response body with optional `usage`.
    fn body(&self, choices: Value, usage: Option<&Usage>) -> Value {
        let mut body = json!({
            "id": self.id,
            "object": self.object(),
            "created": wire::now(),
            "model": self.model,
            "choices": choices,
        });
        if let Some((tokens, reasoning, cached, spec)) = usage {
            let mut u = json!({
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": tokens,
                "total_tokens": self.prompt_tokens + tokens,
                "prompt_tokens_details": {"cached_tokens": cached},
            });
            if *reasoning > 0 {
                u["completion_tokens_details"] = json!({"reasoning_tokens": reasoning});
            }
            insert_spec(&mut u, spec.as_ref());
            body["usage"] = u;
        }
        body
    }

    /// Waits for the end and answers in one body.
    fn whole(self, peer: &Peer) -> Response {
        if let Some(echo) = &self.echo {
            let Some((choice, usage)) =
                echo.collect_whole(&self.steps, peer, self.logprobs, finish)
            else {
                return refuse(500, STOPPED, None).into();
            };
            return Response::json(200, &self.body(json!([choice]), Some(&usage)));
        }
        let p = &self.parsing;
        let flags = (p.tools, p.thinking, p.content);
        let Some((text, finish, usage, logprobs)) = collect_steps(
            &self.steps,
            peer,
            p.parser.as_ref(),
            flags,
            &p.forced_prefix,
        ) else {
            return refuse(500, STOPPED, None).into();
        };
        let choice = match self.choice(&text, Some(finish), &logprobs) {
            Ok(choice) => choice,
            Err(refused) => return refused.into(),
        };
        Response::json(200, &self.body(json!([choice]), Some(&usage)))
    }

    /// Sends each step as a chunk, then `[DONE]`.
    fn forward(self, out: &mpsc::Sender<String>) {
        let send = |v: Value| out.send(v.to_string()).is_ok();
        if self.kind == Kind::Chat
            && let Some(parser) = self.parsing.parser.clone()
        {
            self.forward_parsed(&parser, out);
            return;
        }
        if self.kind == Kind::Chat {
            let delta = json!([{"index": 0, "delta": {"role": "assistant", "content": ""},
                "logprobs": null, "finish_reason": null}]);
            if !send(self.body(delta, None)) {
                return;
            }
        }
        let mut step_lp: Vec<StepLogprob> = Vec::new();
        let mut prompt_lp: Vec<StepLogprob> = Vec::new();
        let mut echo_sent = false;
        let mut text_off = 0usize;
        let mut spec = None;
        while let Some(step) = recv_step(&self.steps, || self.cancel.is_set()) {
            if let Step::PromptLogprobs(chunk) = step {
                prompt_lp.extend(chunk);
                continue;
            }
            let Some(step) = take_meta(step, &mut step_lp, &mut spec) else {
                continue;
            };
            let (text, end) = match step {
                Step::Token { text, .. } | Step::Text { text, .. } if text.is_empty() => continue,
                Step::Token { text, .. } | Step::Text { text, .. } => (text, None),
                Step::Done {
                    text,
                    finish,
                    tokens,
                    cached,
                } => (text, Some((finish, (tokens, 0, cached, spec.take())))),
                _ => continue,
            };
            if !echo_sent && let Some(echo) = &self.echo {
                echo_sent = true;
                let (chunk, off) = echo.stream_chunk(&prompt_lp);
                text_off = off;
                if !send(self.body(json!([chunk]), None)) {
                    return;
                }
            }
            let chunk_lps = if text.is_empty() {
                Vec::new()
            } else {
                std::mem::take(&mut step_lp)
            };
            let mut choice = match self.choice(&text, end.as_ref().map(|(f, _)| *f), &chunk_lps) {
                Ok(choice) => choice,
                Err(refused) => return self.done(out, Some(refused.body())),
            };
            crate::echo::shift_offsets(&mut choice, text_off);
            text_off += text.chars().count();
            if !send(self.body(json!([choice]), None)) {
                return;
            }
            if let Some((_, usage)) = end {
                if self.usage {
                    send(self.body(json!([]), Some(&usage)));
                }
                return self.done(out, None);
            }
        }
        // The steps stopped before `Done`.
        if !self.cancel.is_set() {
            self.done(out, Some(refuse(500, STOPPED, None).body()));
        }
    }

    /// Streams parsed content, reasoning and tool calls.
    fn forward_parsed(&self, parser: &ResponseParser, out: &mpsc::Sender<String>) {
        let send = |v: Value| out.send(v.to_string()).is_ok();
        let forced = self.parsing.tool_choice != ToolChoice::Auto;
        let send_role = || {
            let init = json!([{"index": 0, "delta": {"role": "assistant", "content": ""},
                "logprobs": null, "finish_reason": null}]);
            send(self.body(init, None))
        };
        let mut role_sent = !forced;
        if role_sent && !send_role() {
            return;
        }
        let mut send_delta = |delta: Value, reason: Option<&str>, lps: &[StepLogprob]| -> bool {
            if !role_sent {
                if !send_role() {
                    return false;
                }
                role_sent = true;
            }
            let lp = format_logprobs(self.kind, self.logprobs, lps);
            let choice = self.delta_choice(delta, reason, lp);
            send(self.body(json!([choice]), None))
        };
        let p = &self.parsing;
        let check = |name: &str| check_call_name(&p.tool_choice, &p.allowed_tools, name);
        let mut stream = parser.stream_with(p.tools, p.thinking, p.content);
        let mut fed = Fed::default();
        let mut pending_content: Vec<String> = Vec::new();
        let mut calls = 0usize;
        let mut active_call: Option<usize> = None;
        let mut suppress_call = false;
        let mut seen = 0usize;
        if !p.forced_prefix.is_empty() {
            fed.feed(&mut stream, Some(0), &p.forced_prefix, None);
        }
        let mut step_lp: Vec<StepLogprob> = Vec::new();
        let mut spec = None;
        while let Some(step) = recv_step(&self.steps, || self.cancel.is_set()) {
            let Some(step) = take_meta(step, &mut step_lp, &mut spec) else {
                continue;
            };
            let (tok, text, end) = next_step(step, &mut seen);
            fed.feed(&mut stream, tok, &text, end.map(|e| e.0));
            for event in fed.events.drain(..) {
                let delta = match event {
                    ResponseEvent::Content(s) => {
                        if forced && calls == 0 {
                            pending_content.push(s);
                            continue;
                        }
                        json!({"content": s})
                    }
                    ResponseEvent::Commentary(s) => json!({"commentary": s}),
                    ResponseEvent::Reasoning(s) => json!({"reasoning_content": s}),
                    ResponseEvent::ToolCall(tc) => {
                        if !self.parsing.parallel_tools && calls > 0 {
                            continue;
                        }
                        if let Err(refused) = check(&tc.function.name) {
                            return self.done(out, Some(refused.body()));
                        }
                        for held in pending_content.drain(..) {
                            if !send_delta(json!({"content": held}), None, &[]) {
                                return;
                            }
                        }
                        let chunk = format_call(&tc, Some(calls));
                        calls += 1;
                        json!({"tool_calls": [chunk]})
                    }
                    ResponseEvent::ToolCallStart { id, kind, name } => {
                        if !self.parsing.parallel_tools && calls > 0 {
                            suppress_call = true;
                            continue;
                        }
                        if let Err(refused) = check(&name) {
                            return self.done(out, Some(refused.body()));
                        }
                        for held in pending_content.drain(..) {
                            if !send_delta(json!({"content": held}), None, &[]) {
                                return;
                            }
                        }
                        suppress_call = false;
                        let idx = calls;
                        calls += 1;
                        active_call = Some(idx);
                        let cid = id.unwrap_or_else(next_call_id);
                        json!({"tool_calls": [{
                            "index": idx,
                            "id": cid,
                            "type": kind,
                            "function": {"name": name, "arguments": ""},
                        }]})
                    }
                    ResponseEvent::ToolCallArgs(args) => {
                        if suppress_call || args.is_empty() {
                            continue;
                        }
                        let Some(idx) = active_call else {
                            continue;
                        };
                        json!({"tool_calls": [{
                            "index": idx,
                            "function": {"arguments": args},
                        }]})
                    }
                    ResponseEvent::ToolCallEnd => {
                        active_call = None;
                        suppress_call = false;
                        continue;
                    }
                };
                let chunk_lps = std::mem::take(&mut step_lp);
                if !send_delta(delta, None, &chunk_lps) {
                    return;
                }
            }
            if let Some((reason, tokens, cached)) = end {
                if forced && calls == 0 {
                    return self.done(out, Some(missing_call(&p.tool_choice).body()));
                }
                let chunk_lps = std::mem::take(&mut step_lp);
                if !send_delta(json!({}), Some(finish(reason, calls > 0)), &chunk_lps) {
                    return;
                }
                if self.usage {
                    let u = (tokens, fed.reasoning.min(tokens), cached, spec.take());
                    send(self.body(json!([]), Some(&u)));
                }
                return self.done(out, None);
            }
        }
        if !self.cancel.is_set() {
            self.done(out, Some(refuse(500, STOPPED, None).body()));
        }
    }

    /// Releases any profile hold, then sends `last` and `[DONE]`.
    fn done(&self, out: &mpsc::Sender<String>, last: Option<Value>) {
        self.ask.release();
        if let Some(v) = last {
            let _ = out.send(v.to_string());
        }
        let _ = out.send("[DONE]".into());
    }

    fn respond(self, peer: &Peer) -> Response {
        if !self.stream {
            return self.whole(peer);
        }
        let (out, events) = mpsc::channel();
        let guard = (self.ask.clone(), CancelGuard(self.cancel.clone()));
        std::thread::spawn(move || self.forward(&out));
        Response {
            status: 200,
            body: Body::Events(crate::http::Events::guarded(events, guard)),
        }
    }
}

/// The error when steps end before `Done`.
pub(crate) const STOPPED: &str = "the inference worker stopped";

/// Asks to profile launches while the answer runs.
const PROFILE: &str = "x-tessera-profile";

/// Reports whether `prompt` starts inside thinking or framed content.
pub(crate) fn prompt_state(parser: Option<&ResponseParser>, prompt: &str) -> (bool, bool) {
    let thinking = parser.is_some_and(|p| p.starts_thinking(prompt));
    (
        thinking,
        !thinking && parser.is_some_and(|p| p.starts_content(prompt)),
    )
}

/// Forces a tool call prefix when guides are absent.
pub(crate) fn force_prefix(
    model: &Model,
    parser: Option<&ResponseParser>,
    prompt: &mut String,
    choice: &ToolChoice,
) -> Result<(bool, bool, String, ToolChoice), Refusal> {
    let (mut thinking, content) = prompt_state(parser, prompt);
    if *choice == ToolChoice::Auto || model.generator.as_ref().is_none_or(|g| g.supports_guides()) {
        return Ok((thinking, content, String::new(), choice.clone()));
    }
    let name = match choice {
        ToolChoice::Function(n) => Some(n.as_str()),
        ToolChoice::Required | ToolChoice::Auto => None,
    };
    let cannot = || bad("this model cannot force a tool call", "tool_choice");
    let open = parser
        .and_then(|p| p.call_prefix_for(name, thinking, content))
        .ok_or_else(cannot)?;
    let shown = match (name, model.chat.as_ref(), parser) {
        (Some(n), Some(chat), Some(p)) => {
            let data = chat
                .data(n)
                .map_err(|e| bad(e.to_string(), "tool_choice"))?;
            p.call_prefix_for(Some(&data), thinking, content)
                .ok_or_else(cannot)?
        }
        _ => open.clone(),
    };
    if thinking {
        let close = parser
            .and_then(|p| p.markers().think_close.into_iter().next())
            .ok_or_else(cannot)?;
        let framed = parser.is_some_and(ResponseParser::has_framed_content);
        *prompt += &match framed {
            true => close.into(),
            false => format!("\n{close}\n\n"),
        };
        thinking = false;
    }
    prompt.push_str(&shown);
    Ok((thinking, content, open, ToolChoice::Auto))
}

/// Error when a required tool call is absent.
pub(crate) fn missing_call(choice: &ToolChoice) -> Refusal {
    let msg = match choice {
        ToolChoice::Function(name) => format!("model did not call required tool `{name}`"),
        _ => "model did not produce the required tool call".into(),
    };
    refuse(500, msg, None)
}

/// Validates one called tool name against `choice`.
pub(crate) fn check_call_name(
    choice: &ToolChoice,
    allowed: &[String],
    name: &str,
) -> Result<(), Refusal> {
    match choice {
        ToolChoice::Auto => Ok(()),
        ToolChoice::Required if allowed.iter().any(|t| t == name) => Ok(()),
        ToolChoice::Required => Err(refuse(
            500,
            format!("model called undeclared tool `{name}`"),
            None,
        )),
        ToolChoice::Function(want) if name == want => Ok(()),
        ToolChoice::Function(want) => {
            let msg = format!("model called `{name}` instead of required tool `{want}`");
            Err(refuse(500, msg, None))
        }
    }
}

/// Validates all tool calls against `choice`.
pub(crate) fn check_calls(
    choice: &ToolChoice,
    allowed: &[String],
    calls: &[ToolCall],
) -> Result<(), Refusal> {
    if *choice == ToolChoice::Auto {
        return Ok(());
    }
    if calls.is_empty() {
        return Err(missing_call(choice));
    }
    for call in calls {
        check_call_name(choice, allowed, &call.function.name)?;
    }
    Ok(())
}

/// A hold on the profile count, if `request` asks.
pub(crate) fn ask(model: &Model, request: &Request) -> Result<Option<Ask>, Refusal> {
    let Some(value) = request.header(PROFILE).filter(|v| *v != "0") else {
        return Ok(None);
    };
    match (&model.asks, value) {
        (Some(asks), "1") => Ok(Some(asks.hold())),
        (Some(_), _) => Err(bad(format!("{PROFILE} must be 0 or 1"), PROFILE)),
        (None, _) => Err(bad(
            "start the server with TESSERA_PROFILE=dynamic",
            PROFILE,
        )),
    }
}

pub(crate) fn completions(slot: &Slot, request: &Request) -> Response {
    let cancel = request.peer.cancel();
    match with_model(slot, |m| {
        complete(m, &request.body, (ask(m, request)?, cancel))
    }) {
        Ok(started) => started.respond(&request.peer),
        Err(refused) => refused.into(),
    }
}

pub(crate) fn chat_completions(slot: &Slot, request: &Request) -> Response {
    let cancel = request.peer.cancel();
    match with_model(slot, |m| chat(m, &request.body, (ask(m, request)?, cancel))) {
        Ok(started) => started.respond(&request.peer),
        Err(refused) => refused.into(),
    }
}

/// Drains `steps` into text, finish, usage and logprobs.
pub(crate) fn collect_steps(
    steps: &mpsc::Receiver<Step>,
    peer: &Peer,
    parser: Option<&ResponseParser>,
    (tools, thinking, content): (bool, bool, bool),
    forced_prefix: &str,
) -> Option<(String, Finish, Usage, Vec<StepLogprob>)> {
    let mut text = forced_prefix.to_string();
    let mut stream = parser.map(|p| p.stream_with(tools, thinking, content));
    let mut fed = Fed::default();
    let mut seen = 0usize;
    let mut logprobs = Vec::new();
    let mut spec = None;
    if !forced_prefix.is_empty()
        && let Some(s) = &mut stream
    {
        fed.feed(s, Some(0), forced_prefix, None);
        fed.events.clear();
    }
    while let Some(step) = recv_step(steps, || peer.disconnected()) {
        let Some(step) = take_meta(step, &mut logprobs, &mut spec) else {
            continue;
        };
        let (tok, piece, end) = next_step(step, &mut seen);
        if let Some(s) = &mut stream {
            fed.events.clear();
            fed.feed(s, tok, &piece, end.map(|e| e.0));
        }
        text += &piece;
        if let Some((finish, tokens, cached)) = end {
            if finish == Finish::Stop
                && stream
                    .as_ref()
                    .is_some_and(|s| s.unclosed_initial_thinking())
            {
                fed.reasoning = 0;
            }
            let usage = (tokens, fed.reasoning.min(tokens), cached, spec);
            return Some((text, finish, usage, logprobs));
        }
    }
    None
}

/// Maps one generator step into token index, text, and end.
pub(crate) fn next_step(
    step: Step,
    seen: &mut usize,
) -> (Option<usize>, String, Option<(Finish, usize, usize)>) {
    match step {
        Step::Logprob(_) | Step::PromptLogprobs(_) | Step::Spec(_) => (None, String::new(), None),
        Step::Token { text, .. } => {
            *seen += 1;
            (Some(*seen), text, None)
        }
        Step::Text { token, text } => {
            *seen = (*seen).max(token);
            (Some(token), text, None)
        }
        Step::Done {
            text,
            finish,
            tokens,
            cached,
        } => {
            let tok = (!text.is_empty()).then(|| {
                if *seen < tokens {
                    *seen += 1;
                }
                *seen
            });
            (tok, text, Some((finish, tokens, cached)))
        }
    }
}

/// Inserts `speculative` totals into an API `usage` JSON object.
pub(crate) fn insert_spec(usage: &mut Value, spec: Option<&tessera_engine::SpecStats>) {
    if let Some(s) = spec {
        usage["speculative"] = json!({
            "steps": s.steps,
            "drafted": s.drafted,
            "accepted": s.accepted,
            "accepted_hist": s.accepted_hist,
        });
    }
}
