//! Built-in `response_template`s, and the block markers of any.

use super::call::{
    json_wrapper_keys, json_wrapper_prefixes, parse_tool_strict, strip_bounded, unique_wrapper_keys,
};
use super::closer::Closers;
use super::json::ObjScan;
use super::spec::{ContentArgs, TagType, find_tags_close, json_tag_inner, next_tag, unescape_attr};
use super::tool_stream::ToolState;
use super::{BlockSpec, Body, Opener, ParsedResponse, ResponseEvent, ResponseParser};
use crate::template::{FunctionCall, Template, ToolCall};
use serde::Deserialize;
use serde_json::Value;
use std::borrow::Cow;
use std::collections::BTreeSet;
use std::error::Error;

/// Text the chat template must hold besides the opener.
#[derive(Deserialize)]
struct Needs {
    #[serde(default)]
    requires: Vec<String>,
}

/// A built-in reply format: its name and its JSON text.
pub struct Format {
    pub name: &'static str,
    pub json: &'static str,
}

tessera_frontend_registry::registry! {
    /// Every registered built-in reply format.
    pub static FORMATS: Ordered<Format>;
}

/// Registers a built-in reply format: name, rank, then JSON text.
#[macro_export]
macro_rules! reply_format {
    ($name:literal, $rank:expr, $json:expr) => {
        $crate::register! {
            [$crate::FORMATS]: Ordered($rank)<$crate::Format>,
            $name => $crate::Format { name: $name, json: $json }
        }
    };
}

/// Escapes `&` and `"` for XTML attribute values.
pub fn escape_attr(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for ch in value.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '"' => out.push_str("&quot;"),
            _ => out.push(ch),
        }
    }
    out
}

type Picked = Option<(&'static str, ResponseParser)>;

/// The first format `chat` writes, from the lowest rank up.
pub fn pick(chat: &Template) -> Result<Picked, Box<dyn Error + Send + Sync>> {
    let found = tessera_frontend_registry::ordered(&FORMATS, |f| fits(chat, f).transpose());
    found.ok().transpose()
}

/// The parser for `format`, if `chat` writes its markers.
fn fits(chat: &Template, format: &Format) -> Result<Picked, Box<dyn Error + Send + Sync>> {
    let needs: Needs = serde_json::from_str(format.json)?;
    let parser = ResponseParser::compile(serde_json::from_str(format.json)?)?;
    let opener = parser
        .tool_calls
        .as_ref()
        .and_then(|t| t.open.triggers().first().copied());
    let Some(opener) = opener else {
        return Ok(None);
    };
    if chat.mentions(opener.trim()) && needs.requires.iter().all(|s| chat.mentions(s)) {
        return Ok(Some((format.name, parser)));
    }
    Ok(None)
}

/// Something for each marker that opens or closes a block.
#[derive(Clone, Copy, Debug, Default, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Markers<T> {
    pub think_open: T,
    pub think_close: T,
    pub call_open: T,
    pub call_close: T,
}

/// Tool-call dialect metadata for a response parser.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolGrammar {
    pub outer: Option<[String; 2]>,
    pub open: Vec<String>,
    pub close: Vec<String>,
    pub call_prefix: Option<String>,
    pub body: ToolBody,
}

/// Body syntax of a parsed tool-call block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ToolBody {
    JsonObject,
    JsonWrapped {
        name_key: String,
        args_key: String,
    },
    JsonCustom {
        unquoted_keys: bool,
        string_delims: Vec<[String; 2]>,
    },
    Tags {
        pattern: String,
        xtml_attrs: bool,
        json_tag: Option<[String; 2]>,
    },
    Atem,
    Text,
}

fn open(b: &Option<BlockSpec>) -> Vec<&str> {
    b.as_ref().map_or(Vec::new(), |b| b.open.triggers())
}

/// Whether two blocks share opener sources and literal closers.
fn same(a: &Option<BlockSpec>, b: &Option<BlockSpec>) -> bool {
    match (a, b) {
        (Some(a), Some(b)) => {
            a.open.source() == b.open.source() && a.close.literals() == b.close.literals()
        }
        _ => false,
    }
}

fn close(b: &Option<BlockSpec>) -> Vec<&str> {
    b.as_ref().map_or(Vec::new(), |b| b.close.consuming())
}

impl ResponseParser {
    /// Each marker's texts. Pattern openers give their fixed start.
    pub fn markers(&self) -> Markers<Vec<&str>> {
        if self.atem {
            // Recipient markers require the leading space.
            return Markers {
                call_open: vec!["<atem:function_calls>"],
                call_close: vec!["</atem:function_calls>"],
                ..Default::default()
            };
        }
        Markers {
            think_open: open(&self.thinking),
            think_close: close(&self.thinking),
            call_open: open(&self.tool_calls),
            call_close: close(&self.tool_calls),
        }
    }

    /// Tool-call dialect metadata, or `None` without tool support.
    pub fn tool_grammar(&self) -> Option<ToolGrammar> {
        let block = self.tool_calls.as_ref()?;
        if self.atem {
            return Some(ToolGrammar {
                outer: None,
                open: vec!["<atem:function_calls>".into()],
                close: vec!["</atem:function_calls>".into()],
                call_prefix: None,
                body: ToolBody::Atem,
            });
        }
        let body = match &block.body {
            Body::Json(args) if args.unquoted_keys || !args.string_delims.is_empty() => {
                ToolBody::JsonCustom {
                    unquoted_keys: args.unquoted_keys,
                    string_delims: args.string_delims.clone(),
                }
            }
            Body::Json(_) => match json_wrapper_keys(block.transform.as_ref()) {
                Some((name_key, args_key)) => ToolBody::JsonWrapped {
                    name_key: name_key.into(),
                    args_key: args_key.into(),
                },
                None => ToolBody::JsonObject,
            },
            Body::Tags {
                regex,
                xtml_attrs,
                json_tag,
                ..
            } => ToolBody::Tags {
                pattern: regex.as_str().into(),
                xtml_attrs: *xtml_attrs,
                json_tag: json_tag.clone(),
            },
            Body::Text => ToolBody::Text,
        };
        Some(ToolGrammar {
            outer: block.outer.clone(),
            open: block.open.triggers().into_iter().map(Into::into).collect(),
            close: block
                .close
                .consuming()
                .into_iter()
                .map(Into::into)
                .collect(),
            call_prefix: block.call_prefix.clone(),
            body,
        })
    }

    /// Copies `thinking_off`, its budget and `in_text` from a matching built-in.
    pub(crate) fn inherit_builtin(
        &mut self,
        chat: &Template,
    ) -> Result<(), Box<dyn Error + Send + Sync>> {
        let Some((_, builtin)) = pick(chat)? else {
            return Ok(());
        };
        if builtin.markers() != self.markers() || open(&builtin.content) != open(&self.content) {
            return Ok(());
        }
        if self.thinking_off.is_none() {
            self.thinking_off = builtin.thinking_off;
            self.thinking_off_budget = builtin.thinking_off_budget;
        }
        if same(&self.content, &builtin.content)
            && same(&self.tool_calls, &builtin.tool_calls)
            && self.hosts_fit()
            && let (Some(own), Some(theirs)) = (&mut self.tool_calls, builtin.tool_calls)
            && own.in_text.is_none()
            && own.transform == theirs.transform
        {
            own.in_text = theirs.in_text;
        }
        Ok(())
    }

    /// Prefix text that opens a tool call, optionally naming `name`.
    pub fn call_prefix(&self, name: Option<&str>) -> Option<String> {
        self.call_prefix_for(name, false, false)
    }

    /// Call prefix including any framed-content transition for the prompt state.
    pub fn call_prefix_for(
        &self,
        name: Option<&str>,
        in_thinking: bool,
        in_content: bool,
    ) -> Option<String> {
        if self.atem {
            return super::reply::atem::prefix(name?);
        }
        let block = self.tool_calls.as_ref()?;
        let base = self.base_call_prefix(block, name)?;
        if block.outer.is_some()
            && let Some(BlockSpec {
                open: Opener::Literal(opens),
                close,
                ..
            }) = &self.content
            && opens.len() == 1
            && let Some(cc) = close.consuming().into_iter().next()
        {
            if in_content {
                return Some(format!("{cc}{base}"));
            }
            if in_thinking {
                return Some(format!("{}{cc}{base}", opens[0]));
            }
        }
        Some(base)
    }

    fn base_call_prefix(&self, block: &BlockSpec, name: Option<&str>) -> Option<String> {
        let outer = block.outer.as_ref().map_or("", |[o, _]| o.as_str());
        let Some(name) = name else {
            let trigger = block.open.triggers().into_iter().next()?;
            return Some(format!("{outer}{trigger}"));
        };
        if let Some(tmpl) = &block.call_prefix {
            let shown = if block.xtml_attrs() {
                escape_attr(name)
            } else {
                name.to_string()
            };
            return Some(format!("{outer}{}", tmpl.replace("{name}", &shown)));
        }
        match &block.open {
            Opener::Pattern {
                opt_prefix,
                prefix,
                regex,
            } if !prefix.is_empty() => {
                if let Some((name_key, args_key)) = json_wrapper_keys(block.transform.as_ref())
                    && matches!(block.body, Body::Json(_))
                {
                    let open = opt_prefix
                        .as_deref()
                        .map(|opt| format!("{opt}{name}{prefix}"))
                        .filter(|c| matches!(block.open.strip(c), Some((_, r)) if r.is_empty()))
                        .or_else(|| {
                            matches!(block.open.strip(prefix), Some((_, r)) if r.is_empty())
                                .then(|| prefix.clone())
                        });
                    if let Some(open) = open {
                        let nk = serde_json::to_string(name_key).ok()?;
                        let ak = serde_json::to_string(args_key).ok()?;
                        let quoted = serde_json::to_string(name).ok()?;
                        return Some(format!("{outer}{open}{{{nk}:{quoted},{ak}:"));
                    }
                }
                let cand = if prefix.ends_with("<function=") {
                    format!("{prefix}{name}>")
                } else if regex.as_str().contains("<function=(?P<name>") {
                    format!("{prefix}\n<function={name}>\n")
                } else {
                    format!("{prefix}{name}")
                };
                let (caps, rest) = block.open.strip(&cand)?;
                if caps.get("name").map(String::as_str) != Some(name) || !rest.trim().is_empty() {
                    return None;
                }
                Some(format!("{outer}{cand}"))
            }
            Opener::Literal(opens) if matches!(block.body, Body::Json(_)) => {
                let open = opens.first()?;
                let (name_key, args_key) = json_wrapper_keys(block.transform.as_ref())?;
                let nk = serde_json::to_string(name_key).ok()?;
                let ak = serde_json::to_string(args_key).ok()?;
                let quoted = serde_json::to_string(name).ok()?;
                Some(format!("{outer}{open}{{{nk}: {quoted}, {ak}: "))
            }
            _ => None,
        }
    }

    /// Validates and parses a forced-tool reply with bounded JSON depth.
    pub fn parse_forced(
        &self,
        forced_prefix: &str,
        text: &str,
        in_thinking: bool,
        in_content: bool,
        stopped: bool,
    ) -> Option<ParsedResponse> {
        if !forced_prefix.is_empty() && text.strip_prefix(forced_prefix).is_none_or(str::is_empty) {
            return None;
        }
        let mut stream = self.stream_with(true, in_thinking, in_content);
        stream.bad_call = Some(CallCheck::default());
        let mut events = Vec::new();
        stream.push(text, &mut events);
        stream.finish_with(stopped, &mut events);
        if stopped && stream.unclosed_initial_thinking() {
            return self.parse_forced(forced_prefix, text, false, in_content, false);
        }
        (stream.bad_call.is_none_or(|c| !c.bad) && valid_call_events(&events))
            .then(|| super::collect_events(events))
    }

    /// Checks whether a forced-tool reply has valid tool-call blocks.
    pub fn valid_forced_reply(
        &self,
        forced_prefix: &str,
        text: &str,
        in_thinking: bool,
        in_content: bool,
        stopped: bool,
    ) -> bool {
        self.parse_forced(forced_prefix, text, in_thinking, in_content, stopped)
            .is_some()
    }

    /// Validates one tool-call block starting `text`, returning its strict calls.
    pub(super) fn valid_call_block(
        &self,
        text: &str,
        force_buffered: bool,
    ) -> Option<Vec<ToolCall>> {
        let block = self.tool_calls.as_ref()?;
        let (captures, open_len, after_open, mut body, has_close, json_header) =
            if let Some((captures, after_open)) = block.open.strip(text) {
                let open_len = text.len() - after_open.len();
                let (body, close_len) = self.find_call_body(block, text, open_len, after_open);
                let end = open_len + body.len();
                let mut state = ToolState::default();
                let probe_src = if close_len.is_some() || state.header_before(block, text, end) {
                    text
                } else {
                    &text[..end]
                };
                let mut probe_out = Vec::new();
                if !force_buffered {
                    let mut probe = probe_src.to_string();
                    state.step(
                        block,
                        &self.arg_types,
                        &mut probe,
                        &mut probe_out,
                        true,
                        true,
                    );
                }
                if state.started() {
                    let json_header = matches!(state, ToolState::JsonArgs { .. })
                        .then(|| match probe_out.pop() {
                            Some(ResponseEvent::ToolCallStart { id, kind, name }) => {
                                Some((id, kind, name))
                            }
                            _ => None,
                        })
                        .flatten();
                    if probe_src.len() == text.len() {
                        (
                            captures,
                            open_len,
                            after_open,
                            body,
                            close_len.is_some(),
                            json_header,
                        )
                    } else {
                        let (c, a) = block.open.strip(probe_src)?;
                        (c, probe_src.len() - a.len(), a, a, false, json_header)
                    }
                } else {
                    let json_fallback = matches!(
                        &block.body,
                        Body::Tags {
                            json_tag: Some([open, _]),
                            ..
                        } if after_open.trim_start().starts_with(open.as_str())
                    );
                    let is_tags = matches!(&block.body, Body::Tags { .. }) && !json_fallback;
                    let ctx = match close_len {
                        Some(clen) if !is_tags => &text[..end + clen],
                        Some(_) => text,
                        None => &text[..end],
                    };
                    let (c, a, len) = strip_bounded(block, ctx, end)?;
                    (
                        c,
                        ctx.len() - a.len(),
                        a,
                        &a[..len],
                        close_len.is_some(),
                        None,
                    )
                }
            } else {
                let from = block.open.min_close_offset(text);
                let (body, close_len) = self.find_call_body(block, text, from, &text[from..]);
                let end = from + body.len();
                if end == text.len() {
                    return None;
                }
                let is_tags = matches!(&block.body, Body::Tags { .. });
                let ctx = match close_len {
                    Some(clen) if !is_tags => &text[..end + clen],
                    Some(_) => text,
                    None => &text[..end],
                };
                let (c, a, len) = strip_bounded(block, ctx, end)?;
                (
                    c,
                    ctx.len() - a.len(),
                    a,
                    &a[..len],
                    close_len.is_some(),
                    None,
                )
            };
        if json_header.is_some()
            && !has_close
            && !block.close.is_empty()
            && let Some(end) = ObjScan::value_end(body)
        {
            let tail = body[end..].trim_start();
            if block.close.is_literal_prefix(tail) {
                body = &body[..end];
            }
        }
        let strict = || {
            let mut calls =
                parse_tool_strict(block, captures, after_open, body.len(), &self.arg_types)
                    .filter(|calls| !calls.is_empty())?;
            if let Some((id, kind, name)) = json_header {
                if calls.len() != 1 || calls[0].function.name != name {
                    return None;
                }
                calls[0].id = id;
                calls[0].kind = kind;
            }
            Some(calls)
        };
        match &block.body {
            Body::Json(args) => {
                let prefixes = json_wrapper_prefixes(block.transform.as_ref());
                (prefixes.is_empty() || unique_wrapper_keys(body.trim(), args, &prefixes))
                    .then(strict)?
            }
            Body::Tags {
                xtml_attrs,
                json_tag,
                ..
            } => {
                let prefixes = json_wrapper_prefixes(block.transform.as_ref());
                if let Some([open, close]) = json_tag
                    && body.trim_start().starts_with(open.as_str())
                {
                    let uniq = prefixes.is_empty()
                        || json_tag_inner(
                            after_open,
                            body.len(),
                            open,
                            close,
                            *xtml_attrs,
                            &block.close,
                            true,
                        )
                        .is_some_and(|inner| {
                            unique_wrapper_keys(inner.trim(), &ContentArgs::default(), &prefixes)
                        });
                    return uniq.then(strict)?;
                }
                let allow_end_fn = text[..open_len].contains("<function=");
                valid_tag_body(
                    after_open,
                    body.len(),
                    block,
                    has_close,
                    allow_end_fn,
                    &prefixes,
                )?;
                strict()
            }
            Body::Text => strict(),
        }
    }

    fn find_call_body<'a>(
        &self,
        block: &BlockSpec,
        text: &'a str,
        from: usize,
        after: &'a str,
    ) -> (&'a str, Option<usize>) {
        let json_tag_off = match &block.body {
            Body::Tags {
                json_tag: Some([open, _]),
                ..
            } => {
                let t = after.trim_start();
                t.starts_with(open.as_str())
                    .then(|| after.len() - t.len() + open.len())
            }
            _ => None,
        };
        let find_end = |closers: &Closers| match (&block.body, json_tag_off) {
            (_, Some(off)) => ObjScan::default()
                .find_closer(closers, &after[off..], true)
                .map(|(at, len)| (off + at, len)),
            (Body::Json(args), None) if !args.string_delims.is_empty() => {
                find_delim_closer(after, &args.string_delims, closers)
            }
            _ => {
                find_tags_close(block, closers, text, from, true).map(|(at, len)| (at - from, len))
            }
        };
        let stop_at = find_end(&self.stops).map(|(at, _)| at);
        let close_at = find_end(&block.close).filter(|&(at, _)| stop_at.is_none_or(|s| at <= s));
        match (close_at, stop_at) {
            (Some((at, len)), _) => (&after[..at], Some(len)),
            (None, Some(at)) => (&after[..at], None),
            (None, None) => (after, None),
        }
    }
}

fn find_delim_closer(
    text: &str,
    delims: &[[String; 2]],
    closers: &Closers,
) -> Option<(usize, usize)> {
    let bytes = text.as_bytes();
    let mut pos = 0;
    while pos < text.len() {
        let hit = closers.find_from_for(text, pos, true);
        let delim = delims
            .iter()
            .filter(|[o, c]| !o.is_empty() && !c.is_empty())
            .filter_map(|[o, c]| text[pos..].find(o.as_str()).map(|r| (pos + r, o.len(), c)))
            .min_by_key(|(at, _, _)| *at);
        let quote = text[pos..].find('"').map(|r| pos + r);
        let next_str = match (delim, quote) {
            (Some((d_at, _, _)), Some(q_at)) if q_at < d_at => Some((q_at, None)),
            (Some((d_at, d_len, c)), _) => Some((d_at, Some((d_len, c)))),
            (None, Some(q_at)) => Some((q_at, None)),
            (None, None) => None,
        };
        let Some((s_at, custom)) = next_str.filter(|&(at, _)| hit.is_none_or(|(h, _)| at < h))
        else {
            return hit;
        };
        if let Some((o_len, close)) = custom {
            let after = s_at + o_len;
            pos = after + text[after..].find(close.as_str())? + close.len();
        } else {
            let (mut i, mut esc) = (s_at + 1, false);
            pos = loop {
                let b = *bytes.get(i)?;
                if esc {
                    esc = false;
                } else if b == b'\\' {
                    esc = true;
                } else if b == b'"' {
                    break i + 1;
                }
                i += 1;
            };
        }
    }
    None
}

#[derive(Default)]
pub(super) struct CallCheck {
    pub(super) bad: bool,
    start: usize,
    want: Option<Vec<ToolCall>>,
}

impl CallCheck {
    pub(super) fn enter(&mut self, parser: &ResponseParser, text: &str, out_len: usize) {
        self.start = out_len;
        self.want = parser.valid_call_block(text, false);
        self.bad |= self.want.is_none();
    }

    pub(super) fn exit(&mut self, out: &[ResponseEvent]) {
        let ok = self
            .want
            .take()
            .is_some_and(|want| calls_match(&out[self.start..], &want));
        self.bad |= !ok;
    }

    pub(super) fn check_calls(&mut self, parser: &ResponseParser, text: &str, calls: &[ToolCall]) {
        let ok = parser
            .valid_call_block(text, true)
            .is_some_and(|want| want == calls);
        self.bad |= !ok;
    }
}

fn calls_match(events: &[ResponseEvent], want: &[ToolCall]) -> bool {
    let mut got = Vec::new();
    let mut cur: Option<(Option<String>, String, String, String)> = None;
    for ev in events {
        match ev {
            ResponseEvent::ToolCall(tc) if cur.is_none() => got.push(tc.clone()),
            ResponseEvent::ToolCallStart { id, kind, name } if cur.is_none() => {
                cur = Some((id.clone(), kind.clone(), name.clone(), String::new()));
            }
            ResponseEvent::ToolCallArgs(chunk) => {
                let Some((_, _, _, args)) = &mut cur else {
                    return false;
                };
                args.push_str(chunk);
            }
            ResponseEvent::ToolCallEnd => {
                let Some((id, kind, name, args)) = cur.take() else {
                    return false;
                };
                let Ok(arguments) = serde_json::from_str::<Value>(&args) else {
                    return false;
                };
                if !arguments.is_object() {
                    return false;
                }
                got.push(ToolCall {
                    id,
                    kind,
                    function: FunctionCall { name, arguments },
                });
            }
            _ => return false,
        }
    }
    cur.is_none() && !got.is_empty() && got == want
}

fn valid_call_events(events: &[ResponseEvent]) -> bool {
    let mut count = 0usize;
    let mut open: Option<String> = None;
    for ev in events {
        match ev {
            ResponseEvent::ToolCall(tc) => {
                if !tc.function.arguments.is_object() {
                    return false;
                }
                count += 1;
            }
            ResponseEvent::ToolCallStart { .. } => {
                if open.is_some() {
                    return false;
                }
                open = Some(String::new());
            }
            ResponseEvent::ToolCallArgs(frag) => {
                if let Some(raw) = &mut open {
                    raw.push_str(frag);
                }
            }
            ResponseEvent::ToolCallEnd => {
                let Some(raw) = open.take() else {
                    return false;
                };
                let blank = raw
                    .trim_matches(|c: char| matches!(c, ' ' | '\t' | '\n' | '\r'))
                    .is_empty();
                if !blank && !serde_json::from_str::<Value>(&raw).is_ok_and(|v| v.is_object()) {
                    return false;
                }
                count += 1;
            }
            _ => {}
        }
    }
    open.is_none() && count > 0
}

fn valid_tag_body(
    full: &str,
    body_len: usize,
    block: &BlockSpec,
    has_close: bool,
    allow_end_fn: bool,
    prefixes: &BTreeSet<Vec<String>>,
) -> Option<usize> {
    let Body::Tags {
        regex,
        delims,
        xtml_attrs,
        ..
    } = &block.body
    else {
        return None;
    };
    let body = &full[..body_len];
    let (mut pos, mut count) = (0, 0);
    let mut seen = BTreeSet::new();
    while pos < body_len {
        let from_full = if full.len() > body_len {
            next_tag(regex, full, pos, body_len)?
        } else {
            None
        };
        let from_body = next_tag(regex, body, pos, body_len)?;
        let Some((start, mut end, raw_key, kind, val_start, mut raw)) =
            (match (from_full, from_body) {
                (Some(f), Some(b)) if b.0 < f.0 => Some(b),
                (Some(f), _) => Some(f),
                (None, b) => b,
            })
        else {
            break;
        };
        if !body[pos..start].trim().is_empty() {
            return None;
        }
        let tag_type = TagType::parse(kind);
        if tag_type.is_structured()
            && let Some(d) = delims
        {
            let (at, len) =
                ObjScan::default().find_closers(&d.val_close, &body[val_start..], true)?;
            raw = &body[val_start..val_start + at];
            if d.trim_trail_nl {
                raw = raw.strip_suffix('\n').unwrap_or(raw);
            }
            end = val_start + at + len;
        }
        if !prefixes.is_empty() {
            let key = if *xtml_attrs {
                unescape_attr(raw_key)
            } else {
                Cow::Borrowed(raw_key)
            };
            if prefixes.contains(&[][..]) && !seen.insert(key.to_string()) {
                return None;
            }
            let sub: BTreeSet<Vec<String>> = prefixes
                .iter()
                .filter(|p| p.first().map(String::as_str) == Some(key.as_ref()))
                .map(|p| p[1..].to_vec())
                .collect();
            if !sub.is_empty() && !matches!(tag_type, TagType::String) {
                let trimmed = raw.trim();
                if serde_json::from_str::<Value>(trimmed)
                    .is_ok_and(|v| v.is_object() || v.is_array())
                    && !unique_wrapper_keys(trimmed, &ContentArgs::default(), &sub)
                {
                    return None;
                }
            }
        }
        count += 1;
        let step = body[pos..].chars().next().map_or(1, char::len_utf8);
        pos = end.min(body_len).max(pos + step);
    }
    let tail = body[pos..].trim();
    if count == 0 {
        return (has_close && (tail.is_empty() || (allow_end_fn && tail == "</function>")))
            .then_some(0);
    }
    let tail = if allow_end_fn {
        tail.strip_prefix("</function>").map_or(tail, str::trim)
    } else {
        tail
    };
    (tail.is_empty() || (!has_close && block.close.is_literal_prefix(tail))).then_some(count)
}
