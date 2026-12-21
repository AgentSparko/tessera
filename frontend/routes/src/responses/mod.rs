//! OpenAI `/v1/responses` routes, whole, streamed, and stored.

#[cfg(test)]
mod responses_test;
mod stream;

use crate::answer::{AskHold, ask, budget, force_prefix, sampling, sender};
use crate::http::{Body, Peer, Request, Response};
use crate::wire::{self, Bag, Bagged, Refusal, bad, next_id, paths, refuse};
use crate::{CancelGuard, Model, Slot, thinking_budget, with_model};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::collections::HashMap;
use std::error::Error;
use std::sync::{Arc, RwLock, mpsc};
use stream::Meta;
use tessera_chat::{FunctionCall, Message, MessagePart, RenderOptions, ResponseParser, ToolCall};
use tessera_engine::{Ask, Cancel};
use tessera_tasks::api::{Format, Params, Refused, Step, ToolChoice, ToolSpec};

/// Error returned by a response store backend.
pub type StoreError = Box<dyn Error + Send + Sync>;

/// One stored response and its accumulated input items.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StoredResponse {
    pub id: String,
    pub response: Value,
    pub input_items: Vec<Value>,
}

/// Pluggable backend for `/v1/responses` session storage.
pub trait ResponseStore: Send + Sync {
    /// Saves or replaces a record by `record.id`.
    fn save(&self, record: StoredResponse) -> Result<(), StoreError>;

    /// Returns the stored record for `id`, if present.
    fn get(&self, id: &str) -> Result<Option<StoredResponse>, StoreError>;

    /// Removes the record for `id` and reports presence.
    fn delete(&self, id: &str) -> Result<bool, StoreError>;
}

/// In-memory response store for one server process.
#[derive(Default)]
pub struct MemoryStore {
    entries: RwLock<HashMap<String, StoredResponse>>,
}

impl ResponseStore for MemoryStore {
    fn save(&self, record: StoredResponse) -> Result<(), StoreError> {
        let mut map = self
            .entries
            .write()
            .map_err(|_| "response store lock poisoned")?;
        map.insert(record.id.clone(), record);
        Ok(())
    }

    fn get(&self, id: &str) -> Result<Option<StoredResponse>, StoreError> {
        let map = self
            .entries
            .read()
            .map_err(|_| "response store lock poisoned")?;
        Ok(map.get(id).cloned())
    }

    fn delete(&self, id: &str) -> Result<bool, StoreError> {
        let mut map = self
            .entries
            .write()
            .map_err(|_| "response store lock poisoned")?;
        Ok(map.remove(id).is_some())
    }
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Input {
    Text(String),
    Items(Vec<Value>),
}

#[derive(Deserialize)]
struct ToolDef {
    #[serde(rename = "type")]
    kind: String,
    name: Option<String>,
    description: Option<String>,
    parameters: Option<Value>,
    strict: Option<bool>,
    tools: Option<Vec<ToolDef>>,
    #[serde(flatten)]
    extra: Bag,
}

#[derive(Deserialize)]
struct ReasoningSpec {
    #[serde(default, deserialize_with = "wire::effort")]
    effort: Option<String>,
    summary: Option<String>,
    #[serde(flatten)]
    extra: Bag,
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum TextFormat {
    Text {
        #[serde(flatten)]
        extra: Bag,
    },
    JsonObject {
        #[serde(flatten)]
        extra: Bag,
    },
    JsonSchema {
        name: String,
        schema: Value,
        description: Option<String>,
        strict: Option<bool>,
        #[serde(flatten)]
        extra: Bag,
    },
}

#[derive(Deserialize)]
struct TextSpec {
    format: Option<TextFormat>,
    verbosity: Option<String>,
    #[serde(flatten)]
    extra: Bag,
}

#[derive(Deserialize)]
struct Create {
    input: Input,
    instructions: Option<String>,
    previous_response_id: Option<String>,
    store: Option<bool>,
    tools: Option<Vec<ToolDef>>,
    tool_choice: Option<Value>,
    parallel_tool_calls: Option<bool>,
    max_output_tokens: Option<usize>,
    #[serde(default, deserialize_with = "thinking_budget")]
    thinking_budget: Option<u32>,
    temperature: Option<f32>,
    think_temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<i64>,
    min_p: Option<f32>,
    seed: Option<i64>,
    reasoning: Option<ReasoningSpec>,
    text: Option<TextSpec>,
    #[serde(default)]
    stream: bool,
    metadata: Option<Value>,
    truncation: Option<String>,
    background: Option<bool>,
    #[serde(default, rename = "include")]
    _include: Option<Vec<String>>,
    #[serde(flatten)]
    extra: Bag,
}

impl Bagged for Create {
    fn bags(&self) -> (&Bag, Vec<String>) {
        let mut nested = Vec::new();
        if let Some(tools) = &self.tools {
            collect_tool_bags("tools", tools, &mut nested);
        }
        if let Some(r) = &self.reasoning {
            nested.extend(paths("reasoning", &r.extra));
        }
        if let Some(t) = &self.text {
            nested.extend(paths("text", &t.extra));
            if let Some(f) = &t.format {
                let bag = match f {
                    TextFormat::Text { extra } | TextFormat::JsonObject { extra } => extra,
                    TextFormat::JsonSchema { extra, .. } => extra,
                };
                nested.extend(paths("text.format", bag));
            }
        }
        (&self.extra, nested)
    }
}

/// Validates and extracts text parts from a content array.
fn extract_parts(parts: &[Value], param: &'static str) -> Result<Vec<MessagePart>, Refusal> {
    let mut out = Vec::with_capacity(parts.len());
    for part in parts {
        let Some(obj) = part.as_object() else {
            return Err(bad("content part must be an object", param));
        };
        let kind = obj.get("type").and_then(Value::as_str).unwrap_or("");
        let text = match kind {
            "input_text" | "output_text" | "text" | "reasoning_text" | "summary_text" => obj
                .get("text")
                .and_then(Value::as_str)
                .ok_or_else(|| bad("content part missing `text`", param))?,
            "refusal" => obj
                .get("refusal")
                .and_then(Value::as_str)
                .ok_or_else(|| bad("refusal part missing `refusal`", param))?,
            _ => {
                return Err(bad(
                    format!("unsupported content part type `{kind}`"),
                    param,
                ));
            }
        };
        out.push(MessagePart::Text {
            text: text.to_string(),
        });
    }
    Ok(out)
}

/// Validates and joins plain text from content parts.
fn part_text(parts: &[Value], param: &'static str) -> Result<String, Refusal> {
    let mut out = String::new();
    for part in extract_parts(parts, param)? {
        if let MessagePart::Text { text } = part {
            out.push_str(&text);
        }
    }
    Ok(out)
}

/// Normalizes one message item into canonical OpenAI JSON.
fn norm_message(mut obj: Map<String, Value>) -> Result<Value, Refusal> {
    let role = obj
        .get("role")
        .and_then(Value::as_str)
        .ok_or_else(|| bad("message item missing `role`", "input"))?
        .to_string();
    if !matches!(role.as_str(), "user" | "assistant" | "system" | "developer") {
        return Err(bad(format!("unsupported message role `{role}`"), "input"));
    }
    let part_kind = if role == "assistant" {
        "output_text"
    } else {
        "input_text"
    };
    let content = match obj.get("content") {
        Some(Value::String(s)) => json!([{"type": part_kind, "text": s}]),
        Some(Value::Array(parts)) => {
            let _ = part_text(parts, "input")?;
            Value::Array(parts.clone())
        }
        _ => return Err(bad("message content must be string or array", "input")),
    };
    obj.entry("id".to_string())
        .or_insert_with(|| json!(next_id("msg")));
    obj.insert("type".into(), json!("message"));
    obj.insert("content".into(), content);
    Ok(Value::Object(obj))
}

/// Normalizes one input item into canonical OpenAI JSON.
fn norm_item(item: Value) -> Result<Value, Refusal> {
    let Value::Object(mut obj) = item else {
        return Err(bad("input item must be an object", "input"));
    };
    let kind = obj
        .get("type")
        .and_then(Value::as_str)
        .map(str::to_string)
        .or_else(|| obj.contains_key("role").then(|| "message".into()))
        .ok_or_else(|| bad("input item missing `type`", "input"))?;
    match kind.as_str() {
        "message" => norm_message(obj),
        "function_call" => {
            if obj.get("call_id").and_then(Value::as_str).is_none() {
                return Err(bad("function_call missing `call_id`", "input"));
            }
            if obj.get("name").and_then(Value::as_str).is_none() {
                return Err(bad("function_call missing `name`", "input"));
            }
            let raw = obj.get("arguments").cloned().unwrap_or_else(|| json!("{}"));
            let parsed = wire::parse_args(raw.clone()).map_err(|e| bad(e.message, "input"))?;
            let args = match raw {
                Value::String(s) => s,
                _ => serde_json::to_string(&parsed).unwrap_or_else(|_| "{}".into()),
            };
            obj.entry("id".to_string())
                .or_insert_with(|| json!(next_id("fc")));
            obj.insert("arguments".into(), Value::String(args));
            Ok(Value::Object(obj))
        }
        "function_call_output" => {
            if obj.get("call_id").and_then(Value::as_str).is_none() {
                return Err(bad("function_call_output missing `call_id`", "input"));
            }
            match obj.get("output") {
                Some(Value::String(_)) => {}
                Some(Value::Array(parts)) => {
                    let _ = part_text(parts, "input")?;
                }
                _ => return Err(bad("function_call_output missing `output`", "input")),
            }
            obj.entry("id".to_string())
                .or_insert_with(|| json!(next_id("fco")));
            Ok(Value::Object(obj))
        }
        "reasoning" => {
            obj.entry("id".to_string())
                .or_insert_with(|| json!(next_id("rs")));
            Ok(Value::Object(obj))
        }
        other => Err(bad(
            format!("unsupported input item type `{other}`"),
            "input",
        )),
    }
}

/// Normalizes request `input` into canonical item objects.
fn normalize_input(input: Input) -> Result<Vec<Value>, Refusal> {
    match input {
        Input::Text(s) => Ok(vec![json!({
            "id": next_id("msg"),
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": s}],
        })]),
        Input::Items(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                out.push(norm_item(item)?);
            }
            Ok(out)
        }
    }
}

/// Extracts text from a reasoning item's content or summary.
fn reasoning_text(obj: &Map<String, Value>) -> Result<String, Refusal> {
    if let Some(Value::Array(parts)) = obj.get("content") {
        let text = part_text(parts, "input")?;
        if !text.is_empty() {
            return Ok(text);
        }
    }
    if let Some(Value::Array(parts)) = obj.get("summary") {
        return part_text(parts, "input");
    }
    Ok(String::new())
}

enum PartContent {
    Text(String),
    Parts(Vec<MessagePart>),
}

/// Accumulates adjacent assistant items into one template message.
#[derive(Default)]
struct Pending {
    text: String,
    parts: Option<Vec<MessagePart>>,
    reasoning: String,
    calls: Vec<ToolCall>,
    active: bool,
}

impl Pending {
    fn push_content(&mut self, item: PartContent) {
        match item {
            PartContent::Text(s) => match &mut self.parts {
                Some(parts) => parts.push(MessagePart::Text { text: s }),
                None => self.text.push_str(&s),
            },
            PartContent::Parts(mut incoming) => {
                let parts = self.parts.get_or_insert_with(|| {
                    if self.text.is_empty() {
                        Vec::new()
                    } else {
                        vec![MessagePart::Text {
                            text: std::mem::take(&mut self.text),
                        }]
                    }
                });
                parts.append(&mut incoming);
            }
        }
        self.active = true;
    }

    fn flush(&mut self, out: &mut Vec<Message>) {
        if !self.active {
            return;
        }
        let text = std::mem::take(&mut self.text);
        let parts = self.parts.take();
        let reasoning = std::mem::take(&mut self.reasoning);
        let calls = std::mem::take(&mut self.calls);
        let (content, parts) = match parts {
            Some(p) => (None, Some(p)),
            None => ((!text.is_empty() || calls.is_empty()).then_some(text), None),
        };
        let reasoning = (!reasoning.is_empty()).then_some(reasoning);
        let tool_calls = (!calls.is_empty()).then_some(calls);
        out.push(Message {
            role: "assistant".into(),
            content,
            parts,
            reasoning,
            tool_calls,
            ..Message::default()
        });
        self.active = false;
    }
}

/// Extracts string or content-part items from `val`.
fn value_content(val: Option<&Value>) -> Result<PartContent, Refusal> {
    match val {
        Some(Value::String(s)) => Ok(PartContent::Text(s.clone())),
        Some(Value::Array(parts)) => Ok(PartContent::Parts(extract_parts(parts, "input")?)),
        _ => Ok(PartContent::Text(String::new())),
    }
}

/// Converts instructions and OpenAI items into template messages.
fn to_messages(instructions: Option<&str>, items: &[Value]) -> Result<Vec<Message>, Refusal> {
    let mut out = Vec::new();
    if let Some(sys) = instructions
        && !sys.is_empty()
    {
        out.push(Message::text("system", sys));
    }
    let mut pending = Pending::default();
    let str_field = |o: &Map<String, Value>, k: &str| {
        o.get(k).and_then(Value::as_str).unwrap_or("").to_string()
    };
    for item in items {
        let Some(obj) = item.as_object() else {
            continue;
        };
        match obj.get("type").and_then(Value::as_str).unwrap_or("") {
            "reasoning" => {
                let text = reasoning_text(obj)?;
                if !text.is_empty() {
                    if !pending.calls.is_empty()
                        || !pending.text.is_empty()
                        || pending.parts.is_some()
                    {
                        pending.flush(&mut out);
                    }
                    pending.reasoning.push_str(&text);
                    pending.active = true;
                }
            }
            "message" => {
                let role = obj.get("role").and_then(Value::as_str).unwrap_or("user");
                let body = value_content(obj.get("content"))?;
                if role == "assistant" {
                    if !pending.calls.is_empty() {
                        pending.flush(&mut out);
                    }
                    pending.push_content(body);
                } else {
                    pending.flush(&mut out);
                    let role = if role == "developer" { "system" } else { role };
                    let msg = match body {
                        PartContent::Text(s) => Message::text(role, s),
                        PartContent::Parts(p) => Message::parts(role, p),
                    };
                    out.push(msg);
                }
            }
            "function_call" => {
                let (call_id, name) = (str_field(obj, "call_id"), str_field(obj, "name"));
                let raw = obj.get("arguments").cloned().unwrap_or_else(|| json!("{}"));
                let arguments = wire::parse_args(raw).map_err(|e| bad(e.message, "input"))?;
                pending.calls.push(ToolCall {
                    id: Some(call_id),
                    kind: "function".into(),
                    function: FunctionCall { name, arguments },
                });
                pending.active = true;
            }
            "function_call_output" => {
                pending.flush(&mut out);
                let call_id = str_field(obj, "call_id");
                let base = match value_content(obj.get("output"))? {
                    PartContent::Text(s) => Message::text("tool", s),
                    PartContent::Parts(p) => Message::parts("tool", p),
                };
                out.push(Message {
                    tool_call_id: Some(call_id),
                    ..base
                });
            }
            _ => {}
        }
    }
    pending.flush(&mut out);
    Ok(out)
}

#[derive(Default)]
struct ParsedTools {
    template: Vec<Value>,
    echoed: Vec<Value>,
    names: Vec<String>,
    specs: Vec<ToolSpec>,
}

/// Hosted built-in Responses tools skipped by local servers.
const HOSTED_TOOLS: &[&str] = &[
    "web_search",
    "web_search_preview",
    "web_search_preview_2025_03_11",
    "web_search_preview_2025_06_26",
    "file_search",
    "code_interpreter",
    "image_generation",
    "computer_use_preview",
    "mcp",
];

/// Collects unknown fields for function and namespace tools.
fn collect_tool_bags(prefix: &str, tools: &[ToolDef], nested: &mut Vec<String>) {
    for (i, t) in tools.iter().enumerate() {
        if HOSTED_TOOLS.contains(&t.kind.as_str()) {
            continue;
        }
        let here = format!("{prefix}[{i}]");
        nested.extend(paths(&here, &t.extra));
        if t.kind == "namespace"
            && let Some(children) = &t.tools
        {
            collect_tool_bags(&format!("{here}.tools"), children, nested);
        }
    }
}

/// Appends one validated `"function"` tool into `out`.
fn push_function_tool(tool: ToolDef, out: &mut ParsedTools) -> Result<(), Refusal> {
    let name = tool
        .name
        .filter(|n| !n.trim().is_empty())
        .ok_or_else(|| bad("tool function name is empty", "tools"))?;
    let mut func = Map::from_iter([("name".into(), Value::String(name.clone()))]);
    let mut wire_tool = Map::from_iter([
        ("type".into(), json!("function")),
        ("name".into(), Value::String(name.clone())),
    ]);
    if let Some(desc) = tool.description {
        func.insert("description".into(), Value::String(desc.clone()));
        wire_tool.insert("description".into(), Value::String(desc));
    }
    if let Some(params) = &tool.parameters {
        func.insert("parameters".into(), params.clone());
        wire_tool.insert("parameters".into(), params.clone());
    }
    if let Some(strict) = tool.strict {
        wire_tool.insert("strict".into(), Value::Bool(strict));
    }
    out.specs.push(ToolSpec {
        name: name.clone(),
        parameters: tool.parameters,
        strict: tool.strict.unwrap_or(false),
    });
    out.template
        .push(json!({"type": "function", "function": Value::Object(func)}));
    out.echoed.push(Value::Object(wire_tool));
    out.names.push(name);
    Ok(())
}

/// Validates tools into template schemas and echoed definitions.
fn parse_tools(given: Option<Vec<ToolDef>>) -> Result<ParsedTools, Refusal> {
    let mut out = ParsedTools::default();
    for tool in given.unwrap_or_default() {
        match tool.kind.as_str() {
            "function" => push_function_tool(tool, &mut out)?,
            "namespace" => {
                for child in tool.tools.unwrap_or_default() {
                    if child.kind != "function" {
                        return Err(bad("only \"function\" tools are supported", "tools"));
                    }
                    push_function_tool(child, &mut out)?;
                }
            }
            kind if HOSTED_TOOLS.contains(&kind) => {}
            _ => return Err(bad("only \"function\" tools are supported", "tools")),
        }
    }
    Ok(out)
}

/// Resolves Responses API `tool_choice` into engine policy.
fn resolve_choice(
    choice: Option<Value>,
    names: &[String],
) -> Result<(bool, ToolChoice, Value), Refusal> {
    let Some(val) = choice else {
        return Ok((true, ToolChoice::Auto, json!("auto")));
    };
    if let Some(mode) = val.as_str() {
        let (on, choice) = wire::choice_mode(mode, names.is_empty())?;
        return Ok((on, choice, val));
    }
    let Some(obj) = val.as_object() else {
        return Err(bad(
            "`tool_choice` must be a string or function object",
            "tool_choice",
        ));
    };
    let kind = obj.get("type").and_then(Value::as_str);
    let name = obj.get("name").and_then(Value::as_str);
    let extra = obj.keys().any(|k| k != "type" && k != "name");
    if kind != Some("function") || name.is_none_or(|n| n.trim().is_empty()) || extra {
        return Err(bad(
            "`tool_choice` object must be `{\"type\": \"function\", \"name\": ...}`",
            "tool_choice",
        ));
    }
    let name = name.unwrap();
    if !names.iter().any(|t| t == name) {
        return Err(bad(
            format!("tool `{name}` is not in `tools`"),
            "tool_choice",
        ));
    }
    Ok((true, ToolChoice::Function(name.to_string()), val))
}

/// Extracts structured output format and echoed `text` field.
fn parse_text(spec: Option<TextSpec>) -> (Option<Format>, Value) {
    let Some(spec) = spec else {
        return (None, json!({"format": {"type": "text"}}));
    };
    let (format, echoed_fmt) = match spec.format {
        None | Some(TextFormat::Text { .. }) => (None, json!({"type": "text"})),
        Some(TextFormat::JsonObject { .. }) => {
            (Some(Format::Object), json!({"type": "json_object"}))
        }
        Some(TextFormat::JsonSchema {
            name,
            schema,
            description,
            strict,
            ..
        }) => {
            let mut m = Map::new();
            m.insert("type".into(), json!("json_schema"));
            m.insert("name".into(), Value::String(name));
            m.insert("schema".into(), schema.clone());
            if let Some(d) = description {
                m.insert("description".into(), Value::String(d));
            }
            if let Some(s) = strict {
                m.insert("strict".into(), Value::Bool(s));
            }
            (Some(Format::Schema(schema)), Value::Object(m))
        }
    };
    let mut out = Map::new();
    out.insert("format".into(), echoed_fmt);
    if let Some(v) = spec.verbosity {
        out.insert("verbosity".into(), Value::String(v));
    }
    (format, Value::Object(out))
}

struct Started {
    meta: Meta,
    stream: bool,
    parser: Option<ResponseParser>,
    tools_on: bool,
    thinking: bool,
    content: bool,
    parallel_tools: bool,
    tool_choice: ToolChoice,
    allowed_tools: Vec<String>,
    forced_prefix: String,
    steps: mpsc::Receiver<Step>,
    store: Arc<dyn ResponseStore>,
    ask: AskHold,
    cancel: Cancel,
}

/// Starts one `/v1/responses` generation.
fn start(
    model: &Model,
    store: Arc<dyn ResponseStore>,
    body: &[u8],
    (ask, cancel): (Option<Ask>, Cancel),
) -> Result<Started, Refusal> {
    let req: Create = wire::parse(model, body)?;
    if req.background == Some(true) {
        return Err(bad("`background` mode is not supported", "background"));
    }
    let truncation = match req.truncation.as_deref() {
        None | Some("disabled") => "disabled".to_string(),
        Some("auto") => "auto".to_string(),
        Some(_) => {
            return Err(bad(
                "`truncation` must be \"disabled\" or \"auto\"",
                "truncation",
            ));
        }
    };
    let metadata = match req.metadata {
        None | Some(Value::Null) => json!({}),
        Some(Value::Object(m)) => Value::Object(m),
        Some(_) => return Err(bad("`metadata` must be a JSON object", "metadata")),
    };
    let mut input_items = Vec::new();
    if let Some(prev_id) = &req.previous_response_id {
        let prev = store
            .get(prev_id)
            .map_err(|e| refuse(500, format!("store error: {e}"), None))?
            .ok_or_else(|| {
                bad(
                    format!("Previous response with id `{prev_id}` not found."),
                    "previous_response_id",
                )
            })?;
        input_items.extend(prev.input_items);
        if let Some(Value::Array(out)) = prev.response.get("output") {
            input_items.extend(out.iter().cloned());
        }
    }
    input_items.extend(normalize_input(req.input)?);
    if input_items.is_empty() {
        return Err(bad("`input` must not be empty", "input"));
    }
    let tools = parse_tools(req.tools)?;
    let (allow_tools, tool_choice, echoed_choice) = resolve_choice(req.tool_choice, &tools.names)?;
    let (format, echoed_text) = parse_text(req.text);
    if tool_choice != ToolChoice::Auto && format.is_some() {
        return Err(bad(
            "`tool_choice` cannot force a tool call with `text.format`",
            "tool_choice",
        ));
    }
    let chat = model
        .chat
        .as_ref()
        .ok_or_else(|| bad("the model has no chat template", "input"))?;
    let generator = model
        .generator
        .as_ref()
        .ok_or_else(|| refuse(404, "the model does not generate text", None))?;
    let parser = chat.response().cloned();
    let active_tools: &[Value] = if allow_tools { &tools.template } else { &[] };
    if !active_tools.is_empty() && parser.as_ref().is_none_or(|p| !p.supports_tools()) {
        return Err(bad("this model does not support tool calling", "tools"));
    }
    let mut parser = parser.map(|p| p.with_tools(active_tools));
    let sampling = sampling!(model, req)?;
    let asked = req.reasoning.as_ref().and_then(|r| r.effort.as_deref());
    let (mut think, mut effort) =
        tessera_chat::choose_effort(None, asked, model.default_effort.as_deref());
    let guided = format.is_some();
    crate::unframe_guided(guided, &mut parser, &mut think, &mut effort);
    let summary = req.reasoning.as_ref().and_then(|r| r.summary.clone());
    let mut msgs = to_messages(req.instructions.as_deref(), &input_items)?;
    if let Some(recall) = &model.recall {
        recall.augment_messages(&mut msgs);
    }
    let options = RenderOptions {
        think,
        clear_thinking: None,
        reasoning_effort: effort,
        tools: active_tools,
    };
    let mut rendered = chat
        .render_options(&msgs, &options)
        .map_err(|e| bad(e.to_string(), "input"))?;
    let off = think == Some(false) && tool_choice == ToolChoice::Auto;
    let off = (off, !active_tools.is_empty() && !guided);
    let thinking_budget =
        crate::skip_thinking(model, off, &mut rendered, req.thinking_budget).filter(|_| !guided);
    let (thinking, content, forced_prefix, guide_choice) =
        force_prefix(model, parser.as_ref(), &mut rendered, &tool_choice)?;
    let prompt = model
        .tokens
        .encode_chat(&rendered)
        .map_err(|e| bad(e.to_string(), "input"))?;
    if prompt.is_empty() {
        return Err(bad("the prompt is empty", "input"));
    }
    let limit = req.max_output_tokens;
    let max_tokens = budget(model, prompt.len(), limit, "max_output_tokens")?;
    let parallel_tools = req.parallel_tool_calls.unwrap_or(true);
    let params = Params {
        max_tokens,
        format,
        raw: parser.is_some(),
        sampling,
        starts_thinking: thinking,
        starts_content: content,
        tool_choice: guide_choice,
        tools: if allow_tools { tools.specs } else { Vec::new() },
        parallel_tool_calls: parallel_tools,
        thinking_budget,
        cancel: Some(cancel.clone()),
        ..Params::default()
    };
    let input_tokens = prompt.len();
    let (sink, steps) = mpsc::channel();
    let id = next_id("resp");
    let (each, ask) = sender(sink, ask, cancel.clone());
    let (each, meter) =
        crate::watch_steps(&id, "/v1/responses", &model.info.name, input_tokens, each);
    generator
        .generate(prompt, params, Box::new(each))
        .map_err(|e| match e.downcast_ref::<Refused>() {
            Some(why) => bad(why.0.clone(), why.1),
            None => refuse(503, e.to_string(), None),
        })?;
    meter.admit();
    let meta = Meta {
        id,
        created_at: wire::now(),
        model: model.info.name.clone(),
        instructions: req.instructions,
        previous_response_id: req.previous_response_id,
        max_output_tokens: req.max_output_tokens,
        parallel_tool_calls: parallel_tools,
        reasoning: json!({"effort": effort, "summary": summary}),
        store_flag: req.store.unwrap_or(true),
        temperature: sampling.temperature,
        top_p: sampling.top_p,
        text: echoed_text,
        tool_choice: echoed_choice,
        tools: tools.echoed,
        truncation,
        metadata,
        input_tokens,
        input_items,
    };
    Ok(Started {
        meta,
        stream: req.stream,
        parser,
        tools_on: !active_tools.is_empty(),
        thinking,
        content,
        parallel_tools,
        tool_choice,
        allowed_tools: tools.names,
        forced_prefix,
        steps,
        store,
        ask,
        cancel,
    })
}

impl Started {
    fn respond(self, peer: &Peer) -> Response {
        if !self.stream {
            return stream::whole(self, peer);
        }
        let (out, events) = mpsc::channel();
        let guard = (self.ask.clone(), CancelGuard(self.cancel.clone()));
        std::thread::spawn(move || stream::forward(self, &out));
        Response {
            status: 200,
            body: Body::Events(crate::http::Events::guarded(events, guard)),
        }
    }
}

crate::endpoint!("POST", "/v1/responses", workload = "llm", generation, "tessera:response_requests_total", "Requests to /v1/responses." => |ctx| create(ctx.slot, ctx.responses.clone(), ctx.request));
crate::endpoint!(prefix "/v1/responses/", workload = "llm" => |ctx| route_stored(&**ctx.responses, &ctx.request.method, &ctx.request.path));

/// Routes stored `/v1/responses/{id}` read and delete requests.
fn route_stored(store: &dyn ResponseStore, method: &str, path: &str) -> Option<Response> {
    type Handler = fn(&dyn ResponseStore, &str) -> Response;
    let rest = path.strip_prefix("/v1/responses/")?;
    let (raw, run): (&str, Handler) = match method {
        "GET" => rest
            .strip_suffix("/input_items")
            .map_or((rest, get), |r| (r, input_items)),
        "DELETE" => (rest, delete),
        _ => return None,
    };
    let id = crate::decode_id(raw);
    if id.is_empty() || raw.contains('/') {
        return Some(refuse(404, "no such route", None).into());
    }
    Some(run(store, &id))
}

/// Handles `POST /v1/responses`.
pub(crate) fn create(slot: &Slot, store: Arc<dyn ResponseStore>, request: &Request) -> Response {
    let cancel = request.peer.cancel();
    let started = with_model(slot, |m| {
        start(m, store, &request.body, (ask(m, request)?, cancel))
    });
    match started {
        Ok(s) => s.respond(&request.peer),
        Err(refused) => refused.into(),
    }
}

fn stored<T>(
    id: &str,
    got: Result<Option<T>, StoreError>,
    ok: impl FnOnce(T) -> Response,
) -> Response {
    match got {
        Ok(Some(v)) => ok(v),
        Ok(None) => refuse(404, format!("Response with id `{id}` not found."), None).into(),
        Err(e) => refuse(500, format!("store error: {e}"), None).into(),
    }
}

/// Handles `GET /v1/responses/{id}`.
pub(crate) fn get(store: &dyn ResponseStore, id: &str) -> Response {
    stored(id, store.get(id), |rec| Response::json(200, &rec.response))
}

/// Handles `DELETE /v1/responses/{id}`.
pub(crate) fn delete(store: &dyn ResponseStore, id: &str) -> Response {
    let found = store.delete(id).map(|b| b.then_some(()));
    stored(id, found, |()| {
        Response::json(
            200,
            &json!({"id": id, "object": "response.deleted", "deleted": true}),
        )
    })
}

/// Handles `GET /v1/responses/{id}/input_items`.
pub(crate) fn input_items(store: &dyn ResponseStore, id: &str) -> Response {
    fn item_id(v: Option<&Value>) -> Option<&str> {
        v.and_then(|v| v.get("id")).and_then(Value::as_str)
    }
    stored(id, store.get(id), |rec| {
        let body = json!({
            "object": "list",
            "data": rec.input_items,
            "first_id": item_id(rec.input_items.first()),
            "last_id": item_id(rec.input_items.last()),
            "has_more": false,
        });
        Response::json(200, &body)
    })
}
