//! ATEM messages route by recipient, not by body tags.

use super::{Mode, ResponseEvent, ResponseStream, tail_hold};
use crate::response::schema::ArgTypes;
use crate::response::spec::{TagType, unescape_attr};
use crate::{FunctionCall, ToolCall, escape_attr};
use serde_json::{Map, Value};

pub(in crate::response) const ANCHOR: &str = "<|start|>assistant";
const MESSAGE: &str = "<|message|>";
const EOM: &str = "<|eom|>";
const EOT: &str = "<|eot|>";
const MARKS: &[&str] = &[MESSAGE, EOM, EOT, "<|end_of_text|>"];

pub(super) enum Frame {
    Header { first: bool, text: String },
    Reasoning,
    Commentary,
    User,
    Tool { name: String, body: String },
    Skip,
}

impl Frame {
    pub(super) fn header(first: bool) -> Self {
        Self::Header {
            first,
            text: String::new(),
        }
    }

    fn route(&self, tools: bool, types: &ArgTypes) -> Option<Self> {
        let Self::Header { first, text } = self else {
            return None;
        };
        let header = match text.strip_prefix(ANCHOR) {
            Some(rest) => rest,
            None if *first => text.as_str(),
            None => return None,
        };
        Some(match header.strip_prefix(" to=")? {
            "self" => Self::Reasoning,
            "commentary" => Self::Commentary,
            "user" => Self::User,
            name if tools && types.contains_key(name) => Self::Tool {
                name: name.into(),
                body: String::new(),
            },
            _ => Self::Skip,
        })
    }

    fn append(&mut self, piece: &str, out: &mut Vec<ResponseEvent>) {
        if piece.is_empty() {
            return;
        }
        match self {
            Self::Header { text, .. } | Self::Tool { body: text, .. } => text.push_str(piece),
            Self::Reasoning => out.push(ResponseEvent::Reasoning(piece.into())),
            Self::Commentary => out.push(ResponseEvent::Commentary(piece.into())),
            Self::User => out.push(ResponseEvent::Content(piece.into())),
            Self::Skip => {}
        }
    }
}

impl ResponseStream<'_> {
    /// A clean stop can consume the final message terminator.
    pub fn finish_with(&mut self, stopped: bool, out: &mut Vec<ResponseEvent>) {
        if self.parser.atem && stopped && self.mode != Mode::Closed {
            self.buf.push_str(EOT);
        }
        self.finish(out);
    }

    pub(super) fn drain_atem(&mut self, out: &mut Vec<ResponseEvent>, eof: bool) {
        while !self.buf.is_empty() && self.mode != Mode::Closed {
            let next = MARKS
                .iter()
                .filter_map(|m| Some((self.buf.find(m)?, *m)))
                .min();
            let n = next.map_or_else(|| self.buf.len() - tail_hold(&self.buf, MARKS), |(i, _)| i);
            self.atem.append(&self.buf[..n], out);
            self.drain_buf(n, matches!(self.atem, Frame::Reasoning));
            let Some((_, mark)) = next else { break };
            self.drain_buf(mark.len(), false);
            if mark == MESSAGE {
                self.atem = self
                    .atem
                    .route(self.parse_tools, &self.parser.arg_types)
                    .unwrap_or(Frame::Skip);
                continue;
            }
            self.end_message(out);
            if mark != EOM {
                self.mode = Mode::Closed;
            }
        }
        if eof {
            if self.buf == "<" {
                self.atem.append("<", out);
            }
            if matches!(self.atem, Frame::Tool { .. })
                && let Some(check) = &mut self.bad_call
            {
                check.bad = true;
            }
            self.mode = Mode::Closed;
        }
    }

    fn end_message(&mut self, out: &mut Vec<ResponseEvent>) {
        match std::mem::replace(&mut self.atem, Frame::header(false)) {
            Frame::Tool { name, body } => {
                if let Some(call) = invocation(&name, &body, &self.parser.arg_types) {
                    out.push(ResponseEvent::ToolCall(call));
                    return;
                }
            }
            Frame::Reasoning | Frame::Commentary | Frame::User => return,
            Frame::Header { .. } | Frame::Skip => {}
        }
        if let Some(check) = &mut self.bad_call {
            check.bad = true;
        }
    }
}

pub(in crate::response) fn prefix(name: &str) -> Option<String> {
    if matches!(name, "" | "self" | "commentary" | "user")
        || name.contains(['\r', '\n'])
        || name.contains("<|")
    {
        return None;
    }
    let attr = escape_attr(name)
        .replace('\'', "&#39;")
        .replace('<', "&lt;")
        .replace('>', "&gt;");
    Some(format!(
        " to={name}{MESSAGE}<atem:function_calls>\n<atem:invoke name=\"{attr}\">\n"
    ))
}

fn attribute(input: &str) -> Option<(String, &str)> {
    let (name, rest) = input.split_once("\">")?;
    if name.is_empty() || name.contains(['"', '\n', '\r', '<', '>']) {
        return None;
    }
    let name = name
        .replace("&#39;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">");
    Some((unescape_attr(&name).into_owned(), rest))
}

fn invocation(name: &str, body: &str, types: &ArgTypes) -> Option<ToolCall> {
    let hints = types.get(name)?;
    let inner = body
        .trim()
        .strip_prefix("<atem:function_calls>")?
        .strip_suffix("</atem:function_calls>")?
        .trim();
    let (called, args) = attribute(inner.strip_prefix("<atem:invoke name=\"")?)?;
    if name != called || body.contains("<|") {
        return None;
    }
    let mut args = args.strip_suffix("</atem:invoke>")?.trim();
    let mut map = Map::new();
    while !args.is_empty() {
        let (key, value) = attribute(args.strip_prefix("<atem:parameter name=\"")?)?;
        let (raw, rest) = value.split_once("</atem:parameter>")?;
        if raw.contains("<atem:parameter") || map.contains_key(&key) {
            return None;
        }
        let value = TagType::Any.decode(raw, hints.get(&key).copied(), true)?;
        map.insert(key, value);
        args = rest.trim_start();
    }
    Some(ToolCall {
        id: None,
        kind: "function".into(),
        function: FunctionCall {
            name: name.into(),
            arguments: Value::Object(map),
        },
    })
}
