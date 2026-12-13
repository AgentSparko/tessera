//! Anthropic `/v1/messages` route, whole or streamed.

#[cfg(test)]
mod messages_test;

use crate::answer::{STOPPED, check_calls, force_prefix, missing_call};
use crate::http::{Body, Request, Response};
use crate::wire::{self, next_id};
use crate::{Model, Slot, thinking_budget};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use std::sync::mpsc;
use tessera_chat::{
    FunctionCall, Message, MessagePart, RenderOptions, ResponseEvent, ResponseParser, ToolCall,
};
use tessera_tasks::api::{Finish, Params, Refused, Step, ToolChoice, watch};
use tessera_tasks::vision::decode_uri;

/// Anthropic error payload with HTTP status.
#[derive(Debug)]
struct Fail {
    status: u16,
    kind: &'static str,
    message: String,
}

impl Fail {
    fn of(status: u16, kind: &'static str, msg: impl Into<String>) -> Self {
        Self {
            status,
            kind,
            message: msg.into(),
        }
    }
    fn bad(msg: impl Into<String>) -> Self {
        Self::of(400, "invalid_request_error", msg)
    }
    fn missing(msg: impl Into<String>) -> Self {
        Self::of(404, "not_found_error", msg)
    }
    fn busy(msg: impl Into<String>) -> Self {
        Self::of(503, "overloaded_error", msg)
    }
    fn internal(msg: impl Into<String>) -> Self {
        Self::of(500, "api_error", msg)
    }

    fn body(&self) -> Value {
        json!({"type": "error", "error": {"type": self.kind, "message": self.message}})
    }

    fn response(self) -> Response {
        Response::json(self.status, &self.body())
    }
}

#[derive(Deserialize)]
struct TextBlock {
    #[serde(rename = "type")]
    kind: String,
    text: String,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum System {
    Text(String),
    Blocks(Vec<TextBlock>),
}

#[derive(Deserialize)]
#[serde(untagged)]
enum ResultText {
    Text(String),
    Blocks(Vec<TextBlock>),
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ImageSource {
    Base64 {
        media_type: Option<String>,
        data: String,
    },
    Url {
        url: String,
    },
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Block {
    Text {
        text: String,
    },
    Image {
        source: ImageSource,
    },
    Thinking {
        thinking: String,
    },
    RedactedThinking {},
    ToolUse {
        id: String,
        name: String,
        #[serde(default)]
        input: Value,
    },
    ToolResult {
        tool_use_id: String,
        content: Option<ResultText>,
    },
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Content {
    Text(String),
    Blocks(Vec<Block>),
}

#[derive(Deserialize)]
struct Turn {
    role: String,
    content: Content,
}

#[derive(Deserialize)]
struct ToolDef {
    name: String,
    description: Option<String>,
    input_schema: Option<Value>,
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Choice {
    Auto,
    Any,
    None,
    Tool { name: String },
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Think {
    Enabled { budget_tokens: Option<u32> },
    Adaptive,
    Disabled,
}

#[derive(Deserialize)]
struct OutputConfig {
    #[serde(default, deserialize_with = "wire::effort")]
    effort: Option<String>,
}

#[derive(Deserialize)]
struct Input {
    model: Option<String>,
    max_tokens: usize,
    messages: Vec<Turn>,
    system: Option<System>,
    tools: Option<Vec<ToolDef>>,
    tool_choice: Option<Choice>,
    thinking: Option<Think>,
    output_config: Option<OutputConfig>,
    temperature: Option<f32>,
    think_temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<i64>,
    #[serde(default)]
    stop_sequences: Vec<String>,
    #[serde(default)]
    stream: bool,
    #[serde(default, deserialize_with = "thinking_budget")]
    thinking_budget: Option<u32>,
}

/// Joins text blocks into one string.
fn join_blocks(blocks: Vec<TextBlock>) -> Result<String, Fail> {
    let mut out = String::new();
    for b in blocks {
        if b.kind != "text" {
            return Err(Fail::bad("block type must be \"text\""));
        }
        out.push_str(&b.text);
    }
    Ok(out)
}

/// Decodes an Anthropic `image` block source into raw image bytes.
fn decode_image(source: ImageSource) -> Result<Vec<u8>, Fail> {
    match source {
        ImageSource::Base64 { media_type, data } => {
            if let Some(mt) = media_type.as_deref()
                && !mt.starts_with("image/")
            {
                return Err(Fail::bad(format!("unsupported image media_type `{mt}`")));
            }
            decode_uri(&data).map_err(|e| Fail::bad(e.to_string()))
        }
        ImageSource::Url { url } => decode_uri(&url).map_err(|e| Fail::bad(e.to_string())),
    }
}

/// Converts Anthropic turns and system prompt into template messages.
fn convert(system: Option<System>, turns: Vec<Turn>) -> Result<(Vec<Message>, Vec<Vec<u8>>), Fail> {
    let mut out = Vec::new();
    let mut images = Vec::new();
    if let Some(sys) = system {
        let text = match sys {
            System::Text(s) => s,
            System::Blocks(bs) => join_blocks(bs)?,
        };
        if !text.is_empty() {
            out.push(Message::text("system", text));
        }
    }
    for turn in turns {
        match turn.content {
            Content::Text(text) => out.push(Message::text(turn.role, text)),
            Content::Blocks(blocks) => push_blocks(&mut out, &mut images, turn.role, blocks)?,
        }
    }
    Ok((out, images))
}

/// Flattens one multi-block turn into template messages and images.
fn push_blocks(
    out: &mut Vec<Message>,
    images: &mut Vec<Vec<u8>>,
    role: String,
    blocks: Vec<Block>,
) -> Result<(), Fail> {
    let (mut text, mut thinking) = (String::new(), String::new());
    let (mut calls, mut results) = (Vec::new(), Vec::new());
    let mut parts = Vec::new();
    let mut has_img = false;
    for block in blocks {
        match block {
            Block::Text { text: s } => {
                text.push_str(&s);
                parts.push(MessagePart::Text { text: s });
            }
            Block::Image { source } => {
                images.push(decode_image(source)?);
                parts.push(MessagePart::ImageUrl {});
                has_img = true;
            }
            Block::Thinking { thinking: s } => thinking.push_str(&s),
            Block::RedactedThinking {} => {}
            Block::ToolUse { id, name, input } => {
                let arguments = match input {
                    Value::Object(m) => Value::Object(m),
                    Value::Null => json!({}),
                    _ => return Err(Fail::bad("tool_use input must be a JSON object")),
                };
                calls.push(ToolCall {
                    id: Some(id),
                    kind: "function".into(),
                    function: FunctionCall { name, arguments },
                });
            }
            Block::ToolResult {
                tool_use_id,
                content,
            } => {
                let body = match content {
                    None => String::new(),
                    Some(ResultText::Text(s)) => s,
                    Some(ResultText::Blocks(bs)) => join_blocks(bs)?,
                };
                results.push((tool_use_id, body));
            }
        }
    }
    for (id, body) in results {
        out.push(Message {
            role: "tool".into(),
            content: Some(body),
            parts: None,
            reasoning: None,
            tool_calls: None,
            tool_call_id: Some(id),
            name: None,
        });
    }
    if has_img || !text.is_empty() || !thinking.is_empty() || !calls.is_empty() || out.is_empty() {
        let (content, msg_parts) = if has_img {
            (None, Some(parts))
        } else {
            ((!text.is_empty() || calls.is_empty()).then_some(text), None)
        };
        let reasoning = (!thinking.is_empty()).then_some(thinking);
        let tool_calls = (!calls.is_empty()).then_some(calls);
        out.push(Message {
            role,
            content,
            parts: msg_parts,
            reasoning,
            tool_calls,
            tool_call_id: None,
            name: None,
        });
    }
    Ok(())
}

/// Builds OpenAI-shaped tool schemas, allowed names, and engine `tool_choice`.
fn tool_schemas(
    tools: Option<Vec<ToolDef>>,
    choice: Option<&Choice>,
) -> Result<(Vec<Value>, Vec<String>, ToolChoice), Fail> {
    if matches!(choice, Some(Choice::None)) {
        return Ok((Vec::new(), Vec::new(), ToolChoice::Auto));
    }
    let given = tools.unwrap_or_default();
    let pick = match choice {
        Some(Choice::Tool { name }) => Some(name.as_str()),
        _ => None,
    };
    let (mut out, mut names) = (Vec::new(), Vec::new());
    for t in given {
        if t.name.trim().is_empty() {
            return Err(Fail::bad("tool name is empty"));
        }
        if pick.is_some_and(|want| want != t.name) {
            continue;
        }
        names.push(t.name.clone());
        let mut func = Map::new();
        func.insert("name".into(), Value::String(t.name));
        if let Some(desc) = t.description {
            func.insert("description".into(), Value::String(desc));
        }
        if let Some(schema) = t.input_schema {
            func.insert("parameters".into(), schema);
        }
        out.push(json!({"type": "function", "function": Value::Object(func)}));
    }
    let tc = match choice {
        None | Some(Choice::Auto | Choice::None) => ToolChoice::Auto,
        Some(Choice::Any) if out.is_empty() => {
            return Err(Fail::bad("tool_choice \"any\" needs at least one tool"));
        }
        Some(Choice::Any) => ToolChoice::Required,
        Some(Choice::Tool { name }) if out.is_empty() => {
            return Err(Fail::bad(format!("tool `{name}` is not in tools")));
        }
        Some(Choice::Tool { name }) => ToolChoice::Function(name.clone()),
    };
    Ok((out, names, tc))
}

/// Emits canonical parsed blocks after a forced reply validates.
fn flush_forced(
    reasoning: String,
    content: String,
    calls: Vec<ToolCall>,
    open: &mut Option<(&'static str, usize)>,
    next_idx: &mut usize,
    called: &mut bool,
    send: &impl Fn(&str, Value) -> bool,
) -> bool {
    if !reasoning.is_empty()
        && !emit_event(
            ResponseEvent::Reasoning(reasoning),
            open,
            next_idx,
            called,
            send,
        )
    {
        return false;
    }
    if !content.is_empty()
        && !emit_event(
            ResponseEvent::Content(content),
            open,
            next_idx,
            called,
            send,
        )
    {
        return false;
    }
    calls
        .into_iter()
        .all(|tc| emit_event(ResponseEvent::ToolCall(tc), open, next_idx, called, send))
}

/// Maps engine finish state to Anthropic `stop_reason`.
fn stop_reason(finish: Finish, called: bool) -> &'static str {
    match (finish, called) {
        (Finish::Stop, true) => "tool_use",
        (Finish::Stop, false) => "end_turn",
        (Finish::Length, _) => "max_tokens",
    }
}

/// Formats one Anthropic SSE event line pair.
fn sse(event: &str, data: &Value) -> String {
    format!("event: {event}\ndata: {data}")
}

/// Formats a parsed tool call as an Anthropic `tool_use` block.
fn tool_block(tc: &ToolCall) -> Value {
    let id = tc.id.clone().unwrap_or_else(|| next_id("toolu"));
    let input = match &tc.function.arguments {
        Value::Object(m) => Value::Object(m.clone()),
        Value::String(s) => serde_json::from_str(s).unwrap_or_else(|_| json!({})),
        _ => json!({}),
    };
    json!({"type": "tool_use", "id": id, "name": tc.function.name, "input": input})
}

struct Started {
    id: String,
    model: String,
    input_tokens: usize,
    stream: bool,
    parser: Option<ResponseParser>,
    tools: bool,
    thinking: bool,
    content: bool,
    tool_choice: ToolChoice,
    allowed_tools: Vec<String>,
    forced_prefix: String,
    steps: mpsc::Receiver<Step>,
}

/// Starts one Anthropic `/v1/messages` generation.
fn start(model: &Model, body: &[u8]) -> Result<Started, Fail> {
    let mut input: Input = serde_json::from_slice(body).map_err(|e| Fail::bad(e.to_string()))?;
    if let Some(name) = &input.model
        && *name != model.info.name
    {
        return Err(Fail::missing(format!("model `{name}` does not exist")));
    }
    if input.max_tokens == 0 {
        return Err(Fail::bad("max_tokens must be at least 1"));
    }
    if input.messages.is_empty() {
        return Err(Fail::bad("messages must be non-empty"));
    }
    let chat = model
        .chat
        .as_ref()
        .ok_or_else(|| Fail::bad("model has no chat template"))?;
    let generator = model
        .generator
        .as_ref()
        .ok_or_else(|| Fail::missing("model does not generate text"))?;
    let parser = chat.response().cloned();
    let (tools, allowed_tools, tool_choice) =
        tool_schemas(input.tools.take(), input.tool_choice.as_ref())?;
    if !tools.is_empty() && parser.as_ref().is_none_or(|p| !p.supports_tools()) {
        return Err(Fail::bad("model does not support tool calling"));
    }
    let parser = parser.map(|p| p.with_tools(&tools));
    let (think, enabled_budget) = match input.thinking {
        Some(Think::Enabled { budget_tokens }) => (Some(true), budget_tokens),
        Some(Think::Adaptive) => (Some(true), None),
        Some(Think::Disabled) => (Some(false), None),
        None => (None, None),
    };
    let asked_effort = input
        .output_config
        .as_ref()
        .and_then(|c| c.effort.as_deref());
    let (think, effort) =
        tessera_chat::choose_effort(think, asked_effort, model.default_effort.as_deref());
    let sampling = model
        .default_sampling
        .resolve(
            input.temperature,
            input.think_temperature,
            input.top_p,
            input.top_k,
            None,
            None,
        )
        .map_err(|(msg, _)| Fail::bad(msg))?;
    let (msgs, images) = convert(input.system, input.messages)?;
    let options = RenderOptions {
        think,
        clear_thinking: None,
        reasoning_effort: effort,
        tools: &tools,
    };
    let (mut rendered, order) = chat
        .render_multimodal(&msgs, &options)
        .map_err(|e| Fail::bad(e.to_string()))?;
    let images = crate::reorder_images(images, &order).map_err(Fail::bad)?;
    let off = (
        think == Some(false) && tool_choice == ToolChoice::Auto,
        !tools.is_empty(),
    );
    let asked = input.thinking_budget.or(enabled_budget);
    let mut thinking_budget = crate::skip_thinking(model, off, &mut rendered, asked);
    let (thinking, content, forced_prefix, guide_choice) =
        force_prefix(model, parser.as_ref(), &mut rendered, &tool_choice)
            .map_err(|e| Fail::bad(e.message))?;
    if thinking_budget.is_none()
        && think != Some(false)
        && forced_prefix.is_empty()
        && parser.as_ref().is_some_and(|p| {
            let m = p.markers();
            !m.think_open.is_empty() && !m.think_close.is_empty()
        })
    {
        thinking_budget = u32::try_from((input.max_tokens / 2).saturating_sub(1)).ok();
    }
    let prompt = model
        .tokens
        .encode_chat(&rendered)
        .map_err(|e| Fail::bad(e.to_string()))?;
    let (prompt, visual) = if images.is_empty() {
        (prompt, None)
    } else {
        let (expanded, vis) = generator
            .prepare_visual(prompt, &images)
            .map_err(|e| Fail::bad(e.to_string()))?;
        (expanded, Some(vis))
    };
    let (len, max, ctx) = (prompt.len(), input.max_tokens, model.info.context);
    if max > ctx.saturating_sub(len) {
        return Err(Fail::bad(format!(
            "prompt ({len}) + max_tokens ({max}) exceeds context ({ctx})"
        )));
    }
    let params = Params {
        max_tokens: input.max_tokens,
        stop: input.stop_sequences,
        raw: parser.is_some(),
        sampling,
        starts_thinking: thinking,
        starts_content: content,
        tool_choice: guide_choice,
        thinking_budget,
        ..Params::default()
    };
    let (sink, steps) = mpsc::channel();
    let input_tokens = prompt.len();
    let id = next_id("msg");
    let send = move |step: Step| sink.send(step).is_ok();
    let each = watch::watched(&id, "/v1/messages", &model.info.name, input_tokens, send);
    generator
        .generate_visual(prompt, visual, params, Box::new(each))
        .map_err(|e| match e.downcast_ref::<Refused>() {
            Some(why) => Fail::bad(why.0.clone()),
            None => Fail::internal(e.to_string()),
        })?;
    Ok(Started {
        id,
        model: model.info.name.clone(),
        input_tokens,
        stream: input.stream,
        parser,
        tools: !tools.is_empty(),
        thinking,
        content,
        tool_choice,
        allowed_tools,
        forced_prefix,
        steps,
    })
}

impl Started {
    fn whole(self) -> Response {
        let mut text = self.forced_prefix.clone();
        let mut spec = None;
        while let Ok(step) = self.steps.recv() {
            match step {
                Step::Logprob(_) => continue,
                Step::Spec(s) => spec = Some(s),
                Step::Token { text: piece, .. } | Step::Text { text: piece, .. } => {
                    text.push_str(&piece)
                }
                Step::Done {
                    text: tail,
                    finish,
                    tokens,
                    cached,
                } => {
                    text.push_str(&tail);
                    return self.reply(&text, finish, tokens, cached, spec.as_ref());
                }
            }
        }
        Fail::internal(STOPPED).response()
    }

    fn reply(
        &self,
        text: &str,
        finish: Finish,
        tokens: usize,
        cached: usize,
        spec: Option<&tessera_engine::SpecStats>,
    ) -> Response {
        let mut content = Vec::new();
        let mut called = false;
        if let Some(parser) = &self.parser {
            let stopped = finish == Finish::Stop;
            let parsed = if self.tool_choice != ToolChoice::Auto {
                let Some(parsed) = parser
                    .parse_forced(
                        &self.forced_prefix,
                        text,
                        self.thinking,
                        self.content,
                        stopped,
                    )
                    .filter(|p| p.calls_within_depth(125))
                else {
                    return Fail::internal(missing_call(&self.tool_choice).message).response();
                };
                parsed
            } else {
                parser.parse_in(text, self.tools, self.thinking, self.content, stopped)
            };
            if let Err(err) =
                check_calls(&self.tool_choice, &self.allowed_tools, &parsed.tool_calls)
            {
                return Fail::internal(err.message).response();
            }
            if !parsed.reasoning.is_empty() {
                content.push(json!({"type": "thinking", "thinking": parsed.reasoning}));
            }
            if !parsed.content.is_empty() || (parsed.tool_calls.is_empty() && content.is_empty()) {
                content.push(json!({"type": "text", "text": parsed.content}));
            }
            called = !parsed.tool_calls.is_empty();
            for tc in &parsed.tool_calls {
                content.push(tool_block(tc));
            }
        } else {
            if self.tool_choice != ToolChoice::Auto {
                return Fail::internal(missing_call(&self.tool_choice).message).response();
            }
            content.push(json!({"type": "text", "text": text}));
        }
        let mut usage = json!({
            "input_tokens": self.input_tokens,
            "output_tokens": tokens,
            "cache_read_input_tokens": cached,
        });
        crate::answer::insert_spec(&mut usage, spec);
        let body = json!({
            "id": self.id,
            "type": "message",
            "role": "assistant",
            "content": content,
            "model": self.model,
            "stop_reason": stop_reason(finish, called),
            "stop_sequence": null,
            "usage": usage,
        });
        Response::json(200, &body)
    }

    fn forward(self, out: &mpsc::Sender<String>) {
        let send = |ev: &str, data: Value| out.send(sse(ev, &data)).is_ok();
        let head = json!({
            "type": "message_start",
            "message": {
                "id": self.id,
                "type": "message",
                "role": "assistant",
                "content": [],
                "model": self.model,
                "stop_reason": null,
                "stop_sequence": null,
                "usage": {"input_tokens": self.input_tokens, "output_tokens": 0},
            },
        });
        if !send("message_start", head) {
            return;
        }
        let forced = self.tool_choice != ToolChoice::Auto;
        let mut parser = (!forced)
            .then(|| {
                self.parser
                    .as_ref()
                    .map(|p| p.stream_with(self.tools, self.thinking, self.content))
            })
            .flatten();
        let mut events = Vec::new();
        let mut open: Option<(&'static str, usize)> = None;
        let mut next_idx = 0usize;
        let mut called = false;
        let mut raw = String::new();
        let mut spec = None;
        while let Ok(step) = self.steps.recv() {
            let (piece, end) = match step {
                Step::Logprob(_) => continue,
                Step::Spec(s) => {
                    spec = Some(s);
                    continue;
                }
                Step::Token { text, .. } | Step::Text { text, .. } => (text, None),
                Step::Done {
                    text,
                    finish,
                    tokens,
                    cached,
                } => (text, Some((finish, tokens, cached))),
            };
            if forced {
                raw.push_str(&piece);
            } else {
                if let Some(s) = &mut parser {
                    s.push(&piece, &mut events);
                    if end.is_some() {
                        s.finish(&mut events);
                    }
                } else if !piece.is_empty() {
                    events.push(ResponseEvent::Content(piece));
                }
                for ev in events.drain(..) {
                    if !emit_event(ev, &mut open, &mut next_idx, &mut called, &send) {
                        return;
                    }
                }
            }
            if let Some((finish, tokens, cached)) = end {
                if forced && let Some(p) = &self.parser {
                    let full = if self.forced_prefix.is_empty() {
                        raw
                    } else {
                        format!("{}{raw}", self.forced_prefix)
                    };
                    let stopped = finish == Finish::Stop;
                    let Some(parsed) = p
                        .parse_forced(
                            &self.forced_prefix,
                            &full,
                            self.thinking,
                            self.content,
                            stopped,
                        )
                        .filter(|p| p.calls_within_depth(125))
                    else {
                        let err = missing_call(&self.tool_choice);
                        let _ = send("error", Fail::internal(err.message).body());
                        return;
                    };
                    if let Err(err) =
                        check_calls(&self.tool_choice, &self.allowed_tools, &parsed.tool_calls)
                    {
                        let _ = send("error", Fail::internal(err.message).body());
                        return;
                    }
                    if !flush_forced(
                        parsed.reasoning,
                        parsed.content,
                        parsed.tool_calls,
                        &mut open,
                        &mut next_idx,
                        &mut called,
                        &send,
                    ) {
                        return;
                    }
                }
                if !close_block(&mut open, &send) {
                    return;
                }
                if forced && !called {
                    let err = missing_call(&self.tool_choice);
                    let _ = send("error", Fail::internal(err.message).body());
                    return;
                }
                let mut usage = json!({"output_tokens": tokens, "cache_read_input_tokens": cached});
                crate::answer::insert_spec(&mut usage, spec.as_ref());
                let delta = json!({
                    "type": "message_delta",
                    "delta": {"stop_reason": stop_reason(finish, called), "stop_sequence": null},
                    "usage": usage,
                });
                let _ = send("message_delta", delta);
                let _ = send("message_stop", json!({"type": "message_stop"}));
                return;
            }
        }
        let _ = send("error", Fail::internal(STOPPED).body());
    }
}

/// Closes any open Anthropic SSE content block.
fn close_block(
    open: &mut Option<(&'static str, usize)>,
    send: &impl Fn(&str, Value) -> bool,
) -> bool {
    open.take().is_none_or(|(_, idx)| {
        send(
            "content_block_stop",
            json!({"type": "content_block_stop", "index": idx}),
        )
    })
}

/// Emits one parsed response event as Anthropic SSE blocks.
fn emit_event(
    event: ResponseEvent,
    open: &mut Option<(&'static str, usize)>,
    next_idx: &mut usize,
    called: &mut bool,
    send: &impl Fn(&str, Value) -> bool,
) -> bool {
    match event {
        ResponseEvent::Reasoning(ref s) | ResponseEvent::Content(ref s) => {
            let (kind, dk, fk) = match &event {
                ResponseEvent::Reasoning(_) => ("thinking", "thinking_delta", "thinking"),
                _ => ("text", "text_delta", "text"),
            };
            let init = json!({"type": kind, fk: ""});
            if !open_block(kind, init, open, next_idx, send) {
                return false;
            }
            let Some((_, idx)) = *open else { return false };
            send(
                "content_block_delta",
                json!({"type": "content_block_delta", "index": idx, "delta": {"type": dk, fk: s}}),
            )
        }
        ResponseEvent::ToolCallStart { id, name, .. } => {
            *called = true;
            if !close_block(open, send) {
                return false;
            }
            let idx = *next_idx;
            *next_idx += 1;
            *open = Some(("tool_use", idx));
            let id = id.unwrap_or_else(|| next_id("toolu"));
            send(
                "content_block_start",
                json!({"type": "content_block_start", "index": idx, "content_block": {"type": "tool_use", "id": id, "name": name, "input": {}}}),
            )
        }
        ResponseEvent::ToolCallArgs(raw) => {
            let Some(("tool_use", idx)) = *open else {
                return true;
            };
            raw.is_empty()
                || send(
                    "content_block_delta",
                    json!({"type": "content_block_delta", "index": idx, "delta": {"type": "input_json_delta", "partial_json": raw}}),
                )
        }
        ResponseEvent::ToolCallEnd => match *open {
            Some(("tool_use", _)) => close_block(open, send),
            _ => true,
        },
        ResponseEvent::ToolCall(tc) => {
            let raw = crate::answer::format_args(&tc.function.arguments);
            emit_event(
                ResponseEvent::ToolCallStart {
                    kind: tc.kind,
                    id: tc.id,
                    name: tc.function.name,
                },
                open,
                next_idx,
                called,
                send,
            ) && emit_event(
                ResponseEvent::ToolCallArgs(raw),
                open,
                next_idx,
                called,
                send,
            ) && emit_event(ResponseEvent::ToolCallEnd, open, next_idx, called, send)
        }
    }
}

/// Switches the active streaming block to `kind` when needed.
fn open_block(
    kind: &'static str,
    block: Value,
    open: &mut Option<(&'static str, usize)>,
    next_idx: &mut usize,
    send: &impl Fn(&str, Value) -> bool,
) -> bool {
    if open.is_some_and(|(k, _)| k == kind) {
        return true;
    }
    if !close_block(open, send) {
        return false;
    }
    let idx = *next_idx;
    *next_idx += 1;
    *open = Some((kind, idx));
    send(
        "content_block_start",
        json!({"type": "content_block_start", "index": idx, "content_block": block}),
    )
}

/// Builds an Anthropic 500 error response.
pub(crate) fn failed(message: &str) -> Response {
    Fail::internal(message).response()
}

crate::endpoint!("POST", "/v1/messages", "tessera:messages_requests_total", "Requests to /v1/messages." => |ctx| messages(ctx.slot, ctx.request));

/// Handles `POST /v1/messages`.
pub(crate) fn messages(slot: &Slot, request: &Request) -> Response {
    let Some(model) = slot.get() else {
        return Fail::busy("the model is loading").response();
    };
    let started = match start(model, &request.body) {
        Ok(s) => s,
        Err(fail) => return fail.response(),
    };
    if !started.stream {
        return started.whole();
    }
    let (out, events) = mpsc::channel();
    std::thread::spawn(move || started.forward(&out));
    Response {
        status: 200,
        body: Body::Events(events.into()),
    }
}
