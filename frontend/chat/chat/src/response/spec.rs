//! The `response_template` schema and its compiled blocks.

use super::ResponseParser;
use super::call::json_wrapper_keys;
use super::call::parse_json_bounded;
use super::closer::{CloserCursor, Closers, find_literals_for, tail_hold};
use super::json::{ObjScan, parse_json};
use super::pattern::{TagDelims, split_opt_prefix};
use fancy_regex::Regex;
use serde::Deserialize;
use serde_json::{Map, Value};
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;

#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub(super) enum Strings {
    One(String),
    Many(Vec<String>),
}

impl Strings {
    fn list(self) -> Vec<String> {
        match self {
            Strings::One(s) => vec![s],
            Strings::Many(v) => v,
        }
    }
}

#[derive(Clone, Debug, Default, Deserialize)]
pub(super) struct ContentArgs {
    #[serde(default)]
    pub(super) string_delims: Vec<[String; 2]>,
    #[serde(default)]
    pub(super) unquoted_keys: bool,
    /// `tags` content: a regex with `key` and `value` groups.
    #[serde(alias = "tag_pattern")]
    pub(super) pattern: Option<String>,
    /// Unescapes `&quot;` and `&amp;` in XTML attribute captures.
    #[serde(default)]
    pub(super) xtml_attrs: bool,
    /// Fallback `[open, close]` JSON object tag inside a `tags` block.
    #[serde(default)]
    pub(super) json_tag: Option<[String; 2]>,
}

#[derive(Clone, Debug, Deserialize)]
struct FieldSpec {
    open: Option<Strings>,
    open_pattern: Option<String>,
    close: Option<Strings>,
    close_pattern: Option<String>,
    content: Option<String>,
    #[serde(default)]
    content_args: ContentArgs,
    transform: Option<Value>,
    /// Wraps a run of calls. Text between calls is dropped.
    outer: Option<[String; 2]>,
    /// Template with `{name}` for forced calls.
    call_prefix: Option<String>,
    /// Ends of text-block openers whose blocks may hold a call.
    in_text: Option<Vec<String>>,
}

#[derive(Clone, Debug, Deserialize)]
pub(super) struct ResponseTemplate {
    #[serde(default)]
    fields: BTreeMap<String, FieldSpec>,
    /// Jinja that lists `tools` when the chat template does not.
    tool_prompt: Option<String>,
    /// Prompt ends that skip thinking: without tools, then with.
    thinking_off: Option<[String; 2]>,
    /// Thinking tokens a reply may spend after the tools end.
    thinking_off_budget: Option<u32>,
    /// Message terminators that end parsing even with framed content.
    stop: Option<Strings>,
}

#[derive(Deserialize)]
pub(super) struct ConfigFile {
    pub(super) response_template: Option<ResponseTemplate>,
}

#[derive(Clone)]
pub(super) enum Opener {
    /// Any one of these strings.
    Literal(Vec<String>),
    Pattern {
        opt_prefix: Option<String>,
        prefix: String,
        regex: Regex,
    },
}

impl Opener {
    pub(super) fn compile(
        open: Option<Strings>,
        pattern: Option<String>,
    ) -> Result<Option<Self>, Box<dyn Error + Send + Sync>> {
        if let Some(pat) = pattern {
            let (opt_prefix, prefix) = split_opt_prefix(&pat);
            let regex = Regex::new(&pat)?;
            return Ok(Some(Opener::Pattern {
                opt_prefix,
                prefix,
                regex,
            }));
        }
        let mut opens = open.map(Strings::list).unwrap_or_default();
        opens.retain(|s| !s.is_empty());
        Ok((!opens.is_empty()).then_some(Opener::Literal(opens)))
    }

    /// The literals, or the pattern's source.
    pub(super) fn source(&self) -> Vec<&str> {
        match self {
            Opener::Literal(opens) => opens.iter().map(String::as_str).collect(),
            Opener::Pattern { regex, .. } => vec![regex.as_str()],
        }
    }

    pub(super) fn triggers(&self) -> Vec<&str> {
        match self {
            Opener::Literal(opens) => opens.iter().map(String::as_str).collect(),
            Opener::Pattern { prefix, .. } if !prefix.is_empty() => vec![prefix.as_str()],
            Opener::Pattern { .. } => Vec::new(),
        }
    }

    pub(super) fn find_for(&self, text: &str, eof: bool) -> Option<(usize, usize)> {
        match self {
            Opener::Literal(opens) => find_literals_for(text, opens, eof),
            Opener::Pattern {
                opt_prefix: None,
                prefix,
                ..
            } if !prefix.is_empty() => text.find(prefix.as_str()).map(|at| (at, 0)),
            Opener::Pattern { regex, .. } => {
                regex.find(text).ok().flatten().map(|m| (m.start(), 0))
            }
        }
    }

    /// Trailing bytes held to match this opener across chunks.
    pub(super) fn hold(&self, buf: &str) -> usize {
        match self {
            Opener::Literal(opens) => {
                let needles: Vec<&str> = opens.iter().map(String::as_str).collect();
                tail_hold(buf, &needles)
            }
            Opener::Pattern {
                opt_prefix, prefix, ..
            } => {
                let mut needles = Vec::new();
                if !prefix.is_empty() {
                    needles.push(prefix.as_str());
                }
                if let Some(opt) = opt_prefix {
                    needles.push(opt.as_str());
                }
                let mut keep = tail_hold(buf, &needles);
                if let Some(opt) = opt_prefix {
                    if let Some(at) = buf.rfind(opt.as_str()) {
                        keep = keep.max(buf.len() - at);
                    }
                    if !prefix.is_empty()
                        && let Some(at) = buf.rfind(prefix.as_str())
                    {
                        keep = keep.max(buf.len() - at);
                    }
                }
                keep
            }
        }
    }

    /// Earliest byte offset where a block closer can match.
    pub(super) fn min_close_offset(&self, text: &str) -> usize {
        let floor = text.chars().next().map_or(0, char::len_utf8);
        match self {
            Opener::Literal(opens) => opens
                .iter()
                .find(|s| text.starts_with(s.as_str()))
                .map_or(floor, String::len),
            Opener::Pattern {
                opt_prefix: None,
                prefix,
                ..
            } if !prefix.is_empty() && text.starts_with(prefix) => prefix.len(),
            Opener::Pattern { .. } => floor,
        }
    }

    /// Strips the opener at byte zero and returns captures.
    pub(super) fn strip<'a>(&self, block: &'a str) -> Option<(BTreeMap<String, String>, &'a str)> {
        match self {
            Opener::Literal(opens) => {
                let rest = opens.iter().find_map(|s| block.strip_prefix(s.as_str()))?;
                Some((BTreeMap::new(), rest))
            }
            Opener::Pattern { regex, .. } => {
                let caps = regex.captures(block).ok()??;
                let whole = caps.get(0)?;
                if whole.start() != 0 {
                    return None;
                }
                let mut map = BTreeMap::new();
                for name in regex.capture_names().flatten() {
                    if let Some(m) = caps.name(name) {
                        map.insert(name.to_string(), m.as_str().to_string());
                    }
                }
                Some((map, &block[whole.end()..]))
            }
        }
    }
}

pub(super) type StringArgs = BTreeMap<String, BTreeSet<String>>;

fn is_str_prop(prop: &Value) -> bool {
    match prop.get("type") {
        Some(Value::String(t)) => t == "string",
        Some(Value::Array(ts)) => !ts.is_empty() && ts.iter().all(|v| v.as_str() == Some("string")),
        _ => false,
    }
}

pub(super) fn string_args(tools: &[Value]) -> StringArgs {
    let mut out = StringArgs::new();
    for tool in tools {
        let func = tool.get("function").unwrap_or(tool);
        let Some(name) = func.get("name").and_then(Value::as_str) else {
            continue;
        };
        let Some(props) = func
            .get("parameters")
            .and_then(|p| p.get("properties"))
            .and_then(Value::as_object)
        else {
            continue;
        };
        for (key, prop) in props {
            if is_str_prop(prop) {
                out.entry(name.to_string()).or_default().insert(key.clone());
            }
        }
    }
    out
}

/// Declared value type on a typed-tag argument.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TagType {
    Any,
    String,
    Number,
    Boolean,
    Null,
    Object,
    Array,
}

impl TagType {
    pub(super) fn parse(s: Option<&str>) -> Self {
        match s {
            Some("string") => Self::String,
            Some("number") => Self::Number,
            Some("boolean") => Self::Boolean,
            Some("null") => Self::Null,
            Some("object") => Self::Object,
            Some("array") => Self::Array,
            _ => Self::Any,
        }
    }

    fn decode(self, raw: &str, force_str: bool, strict: bool) -> Option<Value> {
        if force_str || self == Self::String {
            return Some(Value::String(raw.to_string()));
        }
        let deep = strict
            && match self {
                Self::Any => true,
                Self::Object => raw.trim_start().starts_with('{'),
                Self::Array => raw.trim_start().starts_with('['),
                _ => false,
            };
        match serde_json::from_str::<Value>(raw) {
            Ok(v) if self.matches(&v) => Some(v),
            Err(e) if deep && e.to_string().contains("recursion limit exceeded") => None,
            _ => Some(Value::String(raw.to_string())),
        }
    }

    pub(super) fn encode(self, raw: &str, force_str: bool) -> String {
        if force_str || self == Self::String {
            return super::json::json_str(raw);
        }
        let trimmed = raw.trim_matches(|c: char| matches!(c, ' ' | '\t' | '\n' | '\r'));
        match serde_json::from_str::<Value>(trimmed) {
            Ok(v) if self.matches(&v) => match self {
                Self::Number | Self::Object | Self::Array => trimmed.to_string(),
                _ => serde_json::to_string(&v).unwrap_or_else(|_| super::json::json_str(raw)),
            },
            _ => super::json::json_str(raw),
        }
    }

    fn matches(self, v: &Value) -> bool {
        match self {
            Self::Any => true,
            Self::String => false,
            Self::Number => v.is_number(),
            Self::Boolean => v.is_boolean(),
            Self::Null => v.is_null(),
            Self::Object => v.is_object(),
            Self::Array => v.is_array(),
        }
    }
}

/// How a block's body becomes a value.
#[derive(Clone)]
pub(super) enum Body {
    Text,
    Json(ContentArgs),
    /// One object entry per `key`/`value` match.
    Tags {
        regex: Regex,
        delims: Option<TagDelims>,
        xtml_attrs: bool,
        json_tag: Option<[String; 2]>,
    },
}

impl Body {
    pub(super) fn compile(
        kind: Option<&str>,
        args: ContentArgs,
    ) -> Result<Self, Box<dyn Error + Send + Sync>> {
        Ok(match kind {
            Some("json") => Body::Json(args),
            Some("tags" | "xml-inline" | "xml_params") => {
                let raw = args
                    .pattern
                    .ok_or("tags content needs content_args.pattern")?;
                let pat = if raw.starts_with("(?") {
                    raw
                } else {
                    format!("(?s){raw}")
                };
                let delims = TagDelims::from_pattern(&pat);
                let json_tag = args
                    .json_tag
                    .filter(|[o, c]| !o.is_empty() && !c.is_empty());
                Body::Tags {
                    regex: Regex::new(&pat)?,
                    delims,
                    xtml_attrs: args.xtml_attrs,
                    json_tag,
                }
            }
            _ => Body::Text,
        })
    }

    pub(super) fn parse(
        &self,
        full: &str,
        body_len: usize,
        keep: Option<&BTreeSet<String>>,
        block_close: &Closers,
        bounded: bool,
        strict: bool,
    ) -> Option<Value> {
        let body = &full[..body_len];
        match self {
            Body::Text => Some(Value::String(body.to_string())),
            Body::Json(args) if bounded => parse_json_bounded(body.trim(), args),
            Body::Json(args) => parse_json(body.trim(), args),
            Body::Tags {
                regex,
                delims,
                xtml_attrs,
                json_tag,
            } => {
                if let Some([open, close]) = json_tag {
                    let lead = body.trim_start();
                    if lead.starts_with(open.as_str()) {
                        let inner = json_tag_inner(
                            full,
                            body_len,
                            open,
                            close,
                            *xtml_attrs,
                            block_close,
                            strict,
                        )?;
                        return serde_json::from_str::<Value>(inner.trim())
                            .ok()
                            .filter(Value::is_object);
                    }
                    let lead_end = lead.trim_end();
                    let hold = if strict {
                        block_close.literal_tail_hold(lead_end)
                    } else {
                        block_close.tail_hold(lead_end)
                    };
                    let clean = if *xtml_attrs && full.len() == body_len {
                        trim_xtml_tail(lead_end, hold, true).trim_end()
                    } else {
                        lead_end
                    };
                    if !clean.is_empty() && open.starts_with(clean) {
                        return None;
                    }
                }
                let mut map = Map::new();
                let mut pos = 0;
                while pos < body_len {
                    let from_full = if full.len() > body_len {
                        next_tag(regex, full, pos, body_len)?
                    } else {
                        None
                    };
                    let from_body = next_tag(regex, body, pos, body_len)?;
                    let Some((_, mut end, key, kind, val_start, mut raw)) =
                        (match (from_full, from_body) {
                            (Some(f), Some(b)) if b.0 < f.0 => Some(b),
                            (Some(f), _) => Some(f),
                            (None, b) => b,
                        })
                    else {
                        break;
                    };
                    let key = if *xtml_attrs {
                        unescape_attr(key)
                    } else {
                        Cow::Borrowed(key)
                    };
                    let force_str = keep.is_some_and(|keys| keys.contains(key.as_ref()));
                    let tag_type = TagType::parse(kind);
                    if matches!(tag_type, TagType::Object | TagType::Array)
                        && let Some(delims) = delims
                        && let Some((at, len)) = ObjScan::default().find_closers(
                            &delims.val_close,
                            &body[val_start..],
                            true,
                        )
                    {
                        raw = &body[val_start..val_start + at];
                        if delims.trim_trail_nl {
                            raw = raw.strip_suffix('\n').unwrap_or(raw);
                        }
                        end = val_start + at + len;
                    }
                    let val = tag_type.decode(raw, force_str, strict)?;
                    map.insert(key.into_owned(), val);
                    pos = end.max(pos + body[pos..].chars().next().map_or(1, char::len_utf8));
                }
                Some(Value::Object(map))
            }
        }
    }
}

#[derive(Clone)]
pub(super) struct BlockSpec {
    pub(super) open: Opener,
    pub(super) close: Closers,
    pub(super) body: Body,
    pub(super) transform: Option<Value>,
    pub(super) outer: Option<[String; 2]>,
    pub(super) call_prefix: Option<String>,
    pub(super) in_text: Option<Vec<String>>,
}

impl BlockSpec {
    pub(super) fn xtml_attrs(&self) -> bool {
        matches!(
            self.body,
            Body::Tags {
                xtml_attrs: true,
                ..
            }
        )
    }
}

/// Decodes XTML entities in opener captures when `spec` enables them.
pub(super) fn unescape_caps(spec: &BlockSpec, caps: &mut BTreeMap<String, String>) {
    if spec.xtml_attrs() {
        for val in caps.values_mut() {
            if val.contains('&') {
                *val = unescape_attr(val).into_owned();
            }
        }
    }
}

impl ResponseParser {
    pub(super) fn compile(
        template: ResponseTemplate,
    ) -> Result<Self, Box<dyn Error + Send + Sync>> {
        let mut thinking = None;
        let mut content = None;
        let mut tool_calls = None;
        let stops = match template.stop {
            Some(list) => {
                let items: Vec<String> =
                    list.list().into_iter().filter(|s| !s.is_empty()).collect();
                Closers::compile(items, None)?
            }
            None => Closers::empty(),
        };
        let mut content_close = Closers::empty();
        for (name, spec) in template.fields {
            let raw_close: Vec<String> = spec
                .close
                .map(Strings::list)
                .unwrap_or_default()
                .into_iter()
                .filter(|s| !s.is_empty())
                .collect();
            let close = Closers::compile(raw_close, spec.close_pattern)?;
            if name != "tool_calls" && spec.in_text.is_some() {
                return Err(format!("{name}: in_text belongs to tool_calls").into());
            }
            if name == "content" {
                match Opener::compile(spec.open, spec.open_pattern)? {
                    Some(open) => {
                        content = Some(BlockSpec {
                            open,
                            close,
                            body: Body::Text,
                            transform: None,
                            outer: None,
                            call_prefix: None,
                            in_text: None,
                        });
                    }
                    None => content_close = close,
                }
                continue;
            }
            let Some(open) = Opener::compile(spec.open, spec.open_pattern)? else {
                if spec.in_text.is_some_and(|ends| !ends.is_empty()) {
                    return Err(format!("{name}: in_text needs an opener").into());
                }
                continue;
            };
            let block = BlockSpec {
                open,
                close,
                body: Body::compile(spec.content.as_deref(), spec.content_args)?,
                transform: spec.transform,
                outer: spec.outer.filter(|[o, c]| !o.is_empty() && !c.is_empty()),
                call_prefix: spec.call_prefix.filter(|s| !s.is_empty()),
                in_text: spec.in_text,
            };
            match name.as_str() {
                "thinking" | "reasoning_content" => thinking = Some(block),
                "tool_calls" => tool_calls = Some(block),
                _ => {}
            }
        }
        let parser = Self {
            thinking,
            content,
            tool_calls,
            content_close,
            stops,
            string_args: std::sync::Arc::default(),
            tool_prompt: template.tool_prompt,
            thinking_off: template.thinking_off,
            thinking_off_budget: template.thinking_off_budget,
        };
        let in_text = parser.tool_calls.as_ref().and_then(|t| t.in_text.as_ref());
        if in_text.is_some_and(|ends| ends.iter().any(String::is_empty)) {
            return Err("in_text entries must not be empty".into());
        }
        if in_text.is_some_and(|ends| !ends.is_empty()) && !parser.hosts_fit() {
            let shape = "a literal or (?:HEAD[^<]*)?TRIGGER call opener";
            return Err(format!("in_text needs {shape}, shared closers, call objects").into());
        }
        Ok(parser)
    }

    /// Whether text blocks here can hold calls, for `in_text`.
    pub(super) fn hosts_fit(&self) -> bool {
        let (Some(text), Some(calls)) = (&self.content, &self.tool_calls) else {
            return false;
        };
        let closers = text.close.literals().filter(|c| !c.is_empty());
        let plain =
            matches!(&calls.body, Body::Json(a) if a.string_delims.is_empty() && !a.unquoted_keys);
        let objects = calls
            .transform
            .as_ref()
            .and_then(|t| json_wrapper_keys(Some(t)));
        // Each text opener must differ from the start of others.
        let distinct = match &text.open {
            Opener::Literal(opens) => !opens
                .iter()
                .any(|a| opens.iter().any(|b| a != b && b.starts_with(a.as_str()))),
            Opener::Pattern { .. } => true,
        };
        closers.is_some()
            && closers == calls.close.literals()
            && plain
            && plain_opener(&calls.open)
            && objects.is_some()
            && calls.outer.is_none()
            && distinct
    }
}

/// Whether `open` is one literal or `(?:HEAD[^<]*)?TRIGGER`.
fn plain_opener(open: &Opener) -> bool {
    match open {
        Opener::Literal(opens) => opens.len() == 1,
        Opener::Pattern {
            opt_prefix: Some(head),
            prefix,
            regex,
        } => {
            let shape = format!("(?:{}[^<]*)?{}", escaped(head), escaped(prefix));
            let lone = |s: &str| s.starts_with('<') && !s[1..].contains('<');
            let apart = !prefix.starts_with(head.as_str()) && !head.starts_with(prefix.as_str());
            lone(head) && lone(prefix) && apart && regex.as_str() == shape
        }
        Opener::Pattern { .. } => false,
    }
}

/// `text` with regex metacharacters escaped.
fn escaped(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        if "\\()[]{}.*+?|^$".contains(c) {
            out.push('\\');
        }
        out.push(c);
    }
    out
}

/// Extracts the JSON payload inside a `json_tag` wrapper.
pub(super) fn json_tag_inner<'a>(
    full: &'a str,
    body_len: usize,
    open: &str,
    close: &str,
    xtml_attrs: bool,
    block_close: &Closers,
    strict: bool,
) -> Option<&'a str> {
    let lead = full[..body_len].trim_start();
    let after = lead.strip_prefix(open)?;
    Some(match ObjScan::default().find_unquoted(after, close) {
        Some(end) => {
            let trailing = after[end + close.len()..].trim();
            let close_prefix = if strict {
                block_close.is_literal_prefix(trailing)
            } else {
                !trailing.is_empty() && block_close.tail_hold(trailing) == trailing.len()
            };
            let partial_close = xtml_attrs
                && full.len() == body_len
                && close_prefix
                && (trailing.starts_with("<|") || trailing == "<");
            if !trailing.is_empty() && !partial_close {
                return None;
            }
            &after[..end]
        }
        None if xtml_attrs && full.len() == body_len => {
            let after_end = after.trim_end();
            let close_hold = if strict {
                block_close.literal_tail_hold(after_end)
            } else {
                block_close.tail_hold(after_end)
            };
            let hold = tail_hold(after_end, &[close]).max(close_hold);
            let done = hold == 1 && after_end.ends_with('<') && {
                let mut scan = ObjScan::default();
                scan.feed(&after_end[..after_end.len() - 1]);
                scan.done()
            };
            trim_xtml_tail(after_end, hold, done)
        }
        None => after,
    })
}

/// Unescapes `&quot;` and `&amp;` in XTML attribute values.
pub(super) fn unescape_attr(s: &str) -> Cow<'_, str> {
    if !s.contains('&') {
        return Cow::Borrowed(s);
    }
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(at) = rest.find('&') {
        out.push_str(&rest[..at]);
        rest = &rest[at..];
        if let Some(after) = rest.strip_prefix("&quot;") {
            out.push('"');
            rest = after;
        } else if let Some(after) = rest.strip_prefix("&amp;") {
            out.push('&');
            rest = after;
        } else {
            out.push('&');
            rest = &rest[1..];
        }
    }
    out.push_str(rest);
    Cow::Owned(out)
}

type TagMatch<'a> = (usize, usize, &'a str, Option<&'a str>, usize, &'a str);

/// Next tag capture bounded inside `body_len`.
pub(super) fn next_tag<'a>(
    regex: &Regex,
    text: &'a str,
    pos: usize,
    body_len: usize,
) -> Option<Option<TagMatch<'a>>> {
    let Some(caps) = regex.captures_from_pos(text, pos).ok()? else {
        return Some(None);
    };
    let whole = caps.get(0)?;
    if whole.start() >= body_len {
        return Some(None);
    }
    let (key, value) = (caps.name("key")?, caps.name("value")?);
    if key.end() > body_len || value.end() > body_len {
        return Some(None);
    }
    let kind = caps
        .name("type")
        .filter(|m| m.end() <= body_len)
        .map(|m| m.as_str());
    Some(Some((
        whole.start(),
        whole.end(),
        key.as_str(),
        kind,
        value.start(),
        value.as_str(),
    )))
}

pub(super) fn trim_xtml_tail(text: &str, hold: usize, allow_lt: bool) -> &str {
    let strip = hold > 0
        && (text[text.len() - hold..].starts_with("<|")
            || (allow_lt && hold == 1 && text.ends_with('<')));
    if strip {
        &text[..text.len() - hold]
    } else {
        text
    }
}

pub(super) fn trim_partial_tag<'a>(
    text: &'a str,
    delims: &TagDelims,
    spec: &BlockSpec,
    allow_lt: bool,
) -> &'a str {
    if !spec.xtml_attrs() {
        return text;
    }
    let hold = tail_hold(text, &delims.val_needles()).max(spec.close.tail_hold(text));
    trim_xtml_tail(text, hold, allow_lt)
}

pub(super) enum KeyScan {
    Found(usize, usize, TagType),
    Wait,
    Reject(usize),
}

pub(super) fn scan_typed_key(tail: &str, delims: &TagDelims, scanned: &mut [usize; 2]) -> KeyScan {
    let (Some(kf), Some(tf)) = (delims.key_forbid, delims.type_forbid) else {
        return KeyScan::Wait;
    };
    if scanned[0] > tail.len() {
        *scanned = [0, 0];
    }
    let Some(rel) = tail[scanned[0]..].find(kf) else {
        scanned[0] = tail.len();
        return KeyScan::Wait;
    };
    let k = scanned[0] + rel;
    scanned[0] = k;
    let rest = &tail[k..];
    if !rest.starts_with(delims.key_close.as_str()) {
        return if delims.key_close.starts_with(rest) {
            KeyScan::Wait
        } else {
            KeyScan::Reject(k)
        };
    }
    let after_kc = k + delims.key_close.len();
    let t_tail = &tail[after_kc..];
    if scanned[1] > t_tail.len() {
        scanned[1] = 0;
    }
    let Some(t_rel) = t_tail[scanned[1]..].find(tf) else {
        scanned[1] = t_tail.len();
        return KeyScan::Wait;
    };
    let t = scanned[1] + t_rel;
    scanned[1] = t;
    if t == 0 {
        return KeyScan::Reject(after_kc);
    }
    let after_t = &t_tail[t..];
    if after_t.starts_with(delims.val_open.as_str()) {
        let tag_type = TagType::parse(Some(&t_tail[..t]));
        KeyScan::Found(k, after_kc + t + delims.val_open.len(), tag_type)
    } else if delims.val_open.starts_with(after_t) {
        KeyScan::Wait
    } else {
        KeyScan::Reject(after_kc + t)
    }
}

pub(super) fn find_key_end(tail: &str, delims: &TagDelims) -> Option<(usize, usize)> {
    if delims.val_open.is_empty() {
        let k = tail.find(delims.key_close.as_str())?;
        return Some((k, k + delims.key_close.len()));
    }
    let mut pos = 0;
    while let Some(rel) = tail[pos..].find(delims.key_close.as_str()) {
        let k = pos + rel;
        let after_kc = k + delims.key_close.len();
        let ws_end = after_kc
            + tail[after_kc..]
                .find(|c: char| !c.is_whitespace())
                .unwrap_or(tail.len() - after_kc);
        if tail[ws_end..].starts_with(delims.val_open.as_str()) {
            return Some((k, ws_end + delims.val_open.len()));
        }
        pos = k + tail[k..].chars().next().map_or(1, char::len_utf8);
    }
    None
}

#[derive(Clone, Copy, Default)]
pub(super) struct AttrScan {
    scanned: usize,
    odd_quotes: bool,
    first_unclosed: Option<(usize, usize)>,
}

pub(super) fn find_attr_closer(
    state: &mut AttrScan,
    closers: &Closers,
    buf: &str,
    eof: bool,
) -> Option<(usize, usize)> {
    if state.scanned > buf.len() {
        *state = AttrScan::default();
    }
    let tail = &buf[state.scanned..];
    let mut cursor = closers.slice().map(|s| CloserCursor::new(s, tail, eof));
    let mut pos = 0;
    let mut counted = 0;
    let mut quotes = usize::from(state.odd_quotes);
    loop {
        let found = match &mut cursor {
            Some(c) => c.next_from(pos),
            None => closers.find_from_for(tail, pos, eof),
        };
        let Some((at, len)) = found else {
            let safe = if eof {
                tail.len()
            } else {
                tail.len() - closers.tail_hold(tail)
            };
            if safe > counted {
                quotes += tail[counted..safe].bytes().filter(|&b| b == b'"').count();
                state.scanned += safe;
                state.odd_quotes = !quotes.is_multiple_of(2);
                if !state.odd_quotes {
                    state.first_unclosed = None;
                }
            }
            if eof && state.odd_quotes {
                return state.first_unclosed;
            }
            return None;
        };
        quotes += tail[counted..at].bytes().filter(|&b| b == b'"').count();
        if quotes.is_multiple_of(2) {
            state.first_unclosed = None;
            return Some((state.scanned + at, len));
        }
        if eof && !tail[at..].contains('"') {
            return state.first_unclosed.or(Some((state.scanned + at, len)));
        }
        let Some(rel) = tail[at..].find('"') else {
            state
                .first_unclosed
                .get_or_insert((state.scanned + at, len));
            let safe = if eof {
                tail.len()
            } else {
                tail.len() - closers.tail_hold(tail)
            };
            if safe > at {
                quotes += tail[at..safe].bytes().filter(|&b| b == b'"').count();
                state.scanned += safe;
                state.odd_quotes = !quotes.is_multiple_of(2);
            }
            return None;
        };
        state.first_unclosed = None;
        quotes += 1;
        counted = at + rel + 1;
        pos = counted;
    }
}

pub(super) fn find_tags_close(
    spec: &BlockSpec,
    closers: &Closers,
    buf: &str,
    from: usize,
    eof: bool,
) -> Option<(usize, usize)> {
    let Body::Tags {
        delims, json_tag, ..
    } = &spec.body
    else {
        return closers.find_from_for(buf, from, eof);
    };
    let tail = &buf[from..];
    let trimmed = tail.trim_start();
    if let Some([j_open, _]) = json_tag
        && let Some(after) = trimmed.strip_prefix(j_open.as_str())
    {
        let start = buf.len() - after.len();
        let hit = ObjScan::default()
            .find_closer(closers, after, eof)
            .or_else(|| eof.then(|| closers.find_from_for(after, 0, true)).flatten());
        return hit.map(|(at, len)| (start + at, len));
    }
    let Some(d) = delims.as_ref().filter(|d| d.type_forbid.is_some()) else {
        return closers.find_from_for(buf, from, eof);
    };
    let mut pos = from;
    while pos < buf.len() {
        let close = closers.find_from_for(buf, pos, eof);
        let key = buf[pos..].find(d.key_open.as_str()).map(|r| pos + r);
        let Some(k_at) = key.filter(|&k| close.is_none_or(|(c, _)| k < c)) else {
            return close;
        };
        let after_ko = k_at + d.key_open.len();
        let mut key_pos = [0, 0];
        match scan_typed_key(&buf[after_ko..], d, &mut key_pos) {
            KeyScan::Found(_, end, tag_type) => {
                let val_start = after_ko + end;
                if matches!(tag_type, TagType::Object | TagType::Array) {
                    let c_hit = ObjScan::default().find_closer(closers, &buf[val_start..], eof);
                    let v_hit =
                        ObjScan::default().find_closers(&d.val_close, &buf[val_start..], eof);
                    if let Some((c_at, c_len)) = c_hit
                        && v_hit.is_none_or(|(v_at, _)| c_at <= v_at)
                    {
                        return Some((val_start + c_at, c_len));
                    }
                    let (v_at, v_len) = v_hit?;
                    pos = val_start + v_at + v_len;
                } else {
                    pos = val_start;
                }
            }
            KeyScan::Wait if spec.xtml_attrs() => {
                let mut scan = AttrScan::default();
                return find_attr_closer(&mut scan, closers, &buf[k_at..], eof)
                    .map(|(at, len)| (k_at + at, len));
            }
            KeyScan::Wait | KeyScan::Reject(_) => {
                pos = after_ko;
            }
        }
    }
    None
}
