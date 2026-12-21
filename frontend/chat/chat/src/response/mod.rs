//! Generic response parser driven by `tokenizer_config.json`.

tessera_automod::dir!("src/response", private, skip = ["formats"]);
mod formats;

use crate::template::{FunctionCall, Message, Template, ToolCall, spaced};
use closer::Closers;
use schema::ArgTypes;
use serde_json::{Map, Value, json};
use spec::{BlockSpec, Body, ConfigFile, Opener};
use std::error::Error;
use std::sync::Arc;

pub use formats::{FORMATS, Format, Markers, ToolBody, ToolGrammar, escape_attr, pick};
pub use json::repair_tool_args;
pub use reply::ResponseStream;

/// One parsed piece from a model response.
#[derive(Clone, Debug, PartialEq)]
pub enum ResponseEvent {
    Content(String),
    Commentary(String),
    Reasoning(String),
    ToolCall(ToolCall),
    ToolCallStart {
        id: Option<String>,
        kind: String,
        name: String,
    },
    ToolCallArgs(String),
    ToolCallEnd,
}

/// A full parsed assistant response.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ParsedResponse {
    pub content: String,
    pub commentary: String,
    pub reasoning: String,
    pub tool_calls: Vec<ToolCall>,
}

impl ParsedResponse {
    /// Whether every tool call's arguments stay below `max` JSON levels.
    pub fn calls_within_depth(&self, max: usize) -> bool {
        self.tool_calls
            .iter()
            .all(|tc| call::within_depth(&tc.function.arguments, max))
    }
}

/// Compiled `response_template` from `tokenizer_config.json`.
#[derive(Clone)]
pub struct ResponseParser {
    atem: bool,
    thinking: Option<BlockSpec>,
    content: Option<BlockSpec>,
    tool_calls: Option<BlockSpec>,
    content_close: Closers,
    stops: Closers,
    tool_prompt: Option<String>,
    thinking_off: Option<[String; 2]>,
    thinking_off_budget: Option<u32>,
    arg_types: Arc<ArgTypes>,
}

impl ResponseParser {
    /// Parses `response_template` from `tokenizer_config.json` text.
    pub fn from_config(text: &str) -> Result<Option<Self>, Box<dyn Error + Send + Sync>> {
        let config: ConfigFile = serde_json::from_str(text)?;
        let Some(template) = config.response_template else {
            return Ok(None);
        };
        Self::compile(template).map(Some)
    }

    /// The first built-in format whose markers `chat` writes.
    pub fn builtin(chat: &Template) -> Result<Option<Self>, Box<dyn Error + Send + Sync>> {
        Ok(formats::pick(chat)?.map(|(_, parser)| parser))
    }

    /// Jinja that lists `tools` in the system prompt, if any.
    pub fn tool_prompt(&self) -> Option<&str> {
        self.tool_prompt.as_deref()
    }

    /// Constrains tag arguments by parameter `"type"` in `tools`.
    pub fn with_tools(mut self, tools: &[Value]) -> Self {
        self.arg_types = Arc::new(schema::arg_types(tools));
        self
    }

    /// Whether this parser defines a tool-call block.
    pub fn supports_tools(&self) -> bool {
        self.tool_calls.is_some()
    }

    /// Whether this parser defines a thinking block.
    pub fn supports_thinking(&self) -> bool {
        self.thinking.is_some()
    }

    /// Prompt end that skips thinking, and a thinking budget.
    pub fn thinking_off(&self, tools: bool) -> Option<(&str, Option<u32>)> {
        let [plain, tooled] = self.thinking_off.as_ref()?;
        Some(match tools {
            true => (tooled.as_str(), self.thinking_off_budget),
            false => (plain.as_str(), None),
        })
    }

    /// `messages` with tool calls written into `content` as model text.
    pub fn inline_calls(&self, messages: &[Message]) -> Vec<Message> {
        let mut out = messages.to_vec();
        let Some(BlockSpec {
            open: Opener::Literal(opens),
            close,
            body: Body::Json(_),
            transform: None,
            ..
        }) = &self.tool_calls
        else {
            return out;
        };
        let open = &opens[0];
        for m in &mut out {
            let Some(calls) = m.tool_calls.take() else {
                continue;
            };
            let mut plain = Vec::with_capacity(calls.len());
            for call in &calls {
                plain.push(
                    json!({"name": call.function.name, "arguments": call.function.arguments}),
                );
            }
            let mut suffix = String::new();
            match close.consuming().into_iter().next() {
                Some(close) => {
                    for call in plain {
                        suffix += &format!("{open}{}{close}", spaced(&call));
                    }
                }
                None => suffix += &format!("{open}{}", spaced(&Value::Array(plain))),
            }
            m.push_text(&suffix);
        }
        out
    }

    /// Whether `prompt` already opened the thinking block.
    pub fn starts_thinking(&self, prompt: &str) -> bool {
        matches!(
            &self.thinking,
            Some(BlockSpec { open: Opener::Literal(opens), .. })
                if opens.iter().any(|s| {
                    prompt.ends_with(s.as_str())
                        || prompt.trim_end_matches('\n').ends_with(s.as_str())
                })
        )
    }

    /// Whether `prompt` already opened a single-opener literal content block.
    pub fn starts_content(&self, prompt: &str) -> bool {
        matches!(
            &self.content,
            Some(BlockSpec { open: Opener::Literal(opens), .. })
                if opens.len() == 1
                    && (prompt.ends_with(opens[0].as_str())
                        || prompt.trim_end_matches('\n').ends_with(opens[0].as_str()))
        )
    }

    /// Whether this parser wraps content in literal open/close tags.
    pub fn has_framed_content(&self) -> bool {
        matches!(
            &self.content,
            Some(BlockSpec { open: Opener::Literal(opens), close, .. })
                if opens.len() == 1 && !close.consuming().is_empty()
        )
    }

    pub(super) fn content_calls(&self) -> bool {
        matches!(
            (&self.content, &self.tool_calls),
            (
                Some(BlockSpec { open: Opener::Literal(opens), .. }),
                Some(BlockSpec { in_text: Some(ends), .. }),
            ) if opens.len() == 1 && ends.iter().any(|e| opens[0].ends_with(e.as_str()))
        )
    }

    /// Parses a complete raw reply at once.
    pub fn parse(&self, text: &str, parse_tools: bool, in_thinking: bool) -> ParsedResponse {
        self.parse_finished(text, parse_tools, in_thinking, false)
    }

    /// Parses a reply, re-parsing unclosed prompt-opened thinking on clean stop.
    pub fn parse_finished(
        &self,
        text: &str,
        parse_tools: bool,
        in_thinking: bool,
        stopped: bool,
    ) -> ParsedResponse {
        self.parse_in(text, parse_tools, in_thinking, false, stopped)
    }

    /// Parses a reply with optional prompt-opened content framing.
    pub fn parse_in(
        &self,
        text: &str,
        parse_tools: bool,
        in_thinking: bool,
        in_content: bool,
        stopped: bool,
    ) -> ParsedResponse {
        let mut stream = self.stream_with(parse_tools, in_thinking, in_content);
        let mut events = Vec::new();
        stream.push(text, &mut events);
        stream.finish_with(stopped, &mut events);
        if stopped && stream.unclosed_initial_thinking() {
            return self.parse_in(text, parse_tools, false, in_content, false);
        }
        collect_events(events)
    }
}

pub(super) fn collect_events(events: Vec<ResponseEvent>) -> ParsedResponse {
    let mut out = ParsedResponse::default();
    let mut open: Option<(Option<String>, String, String, String)> = None;
    for event in events {
        match event {
            ResponseEvent::Content(s) => out.content.push_str(&s),
            ResponseEvent::Commentary(s) => out.commentary.push_str(&s),
            ResponseEvent::Reasoning(s) => out.reasoning.push_str(&s),
            ResponseEvent::ToolCall(tc) => out.tool_calls.push(tc),
            ResponseEvent::ToolCallStart { id, kind, name } => {
                open = Some((id, kind, name, String::new()));
            }
            ResponseEvent::ToolCallArgs(frag) => {
                if let Some((_, _, _, args)) = &mut open {
                    args.push_str(&frag);
                }
            }
            ResponseEvent::ToolCallEnd => {
                if let Some((id, kind, name, raw)) = open.take() {
                    let arguments = if raw.trim().is_empty() {
                        Value::Object(Map::new())
                    } else {
                        serde_json::from_str(&raw).unwrap_or(Value::String(raw))
                    };
                    out.tool_calls.push(ToolCall {
                        id,
                        kind,
                        function: FunctionCall { name, arguments },
                    });
                }
            }
        }
    }
    out
}
