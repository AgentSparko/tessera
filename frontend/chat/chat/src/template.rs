//! The model's chat template, from `tokenizer_config.json`.

use crate::marks::Marks;
use minijinja::syntax::SyntaxConfig;
use minijinja::value::{Kwargs, Serde};
use minijinja::{Environment, ErrorKind, Value};
use minijinja_contrib::pycompat::unknown_method_callback;
use serde::{Deserialize, Serialize};
use serde_json::ser::{CompactFormatter, Formatter};
use std::borrow::Cow;
use std::error::Error;
use std::io;
use std::path::Path;
use std::sync::Arc;

const SPACES: [u8; 32] = [b' '; 32];
const HEX: &[u8; 16] = b"0123456789abcdef";

fn function_kind() -> String {
    "function".into()
}

/// Function name and arguments for one tool call.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct FunctionCall {
    pub name: String,
    pub arguments: serde_json::Value,
}

/// One tool call on an assistant message.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(rename = "type", default = "function_kind")]
    pub kind: String,
    pub function: FunctionCall,
}

/// One block inside a multimodal chat message.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum MessagePart {
    Text { text: String },
    ImageUrl {},
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Message {
    pub role: String,
    /// Null, not absent, when unset: templates test `is none`.
    #[serde(default)]
    pub content: Option<String>,
    /// Multimodal content parts when present (rendered in place of `content`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parts: Option<Vec<MessagePart>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

impl Message {
    /// A plain text message for `role`.
    pub fn text(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: Some(content.into()),
            ..Self::default()
        }
    }
}

#[derive(Serialize)]
#[serde(untagged)]
enum ShownContent<'a> {
    Text(&'a str),
    Parts(&'a [MessagePart]),
}

/// A message with `reasoning` also as `reasoning_content`.
#[derive(Serialize)]
struct Shown<'a> {
    role: &'a str,
    content: Option<ShownContent<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<&'a [ToolCall]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_call_id: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    name: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_content: Option<&'a str>,
}

/// Top-level variables passed to the chat template.
#[derive(Serialize)]
struct RenderCtx<'a> {
    messages: Vec<Shown<'a>>,
    add_generation_prompt: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    bos_token: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    eos_token: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    enable_thinking: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    clear_thinking: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    drop_thinking: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    preserve_thinking: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_effort: Option<Effort<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<&'a [serde_json::Value]>,
}

/// An effort name, or a level number.
#[derive(Serialize)]
#[serde(untagged)]
enum Effort<'a> {
    Int(i64),
    Level(f64),
    Name(&'a str),
}

impl<'a> Effort<'a> {
    fn of(text: &'a str) -> Self {
        if let Ok(n) = text.parse::<i64>() {
            return Self::Int(n);
        }
        match text.parse::<f64>() {
            Ok(level) if level.is_finite() => Self::Level(level),
            _ => Self::Name(text),
        }
    }
}

/// Extra variables for rendering a chat prompt.
#[derive(Clone, Debug, Default)]
pub struct RenderOptions<'a> {
    pub think: Option<bool>,
    pub clear_thinking: Option<bool>,
    pub reasoning_effort: Option<&'a str>,
    pub tools: &'a [serde_json::Value],
}

/// The time `strftime_now` reads. Tests and replays supply their own.
pub type Clock = Arc<dyn Fn() -> jiff::Zoned + Send + Sync>;

/// Hugging Face's `strftime_now`: the clock's time, formatted.
fn strftime_now(clock: &Clock, format: &str) -> Result<String, minijinja::Error> {
    jiff::fmt::strtime::format(format, &clock())
        .map_err(|e| minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, e.to_string()))
}

/// Custom JSON spacing and indentation matching Python `json.dumps`.
struct JsonFmt<'a> {
    indent: Option<&'a [u8]>,
    item_sep: &'a [u8],
    key_sep: &'a [u8],
    depth: usize,
    has_value: bool,
}

impl<'a> JsonFmt<'a> {
    fn new(indent: Option<&'a [u8]>, item_sep: &'a [u8], key_sep: &'a [u8]) -> Self {
        Self {
            indent,
            item_sep,
            key_sep,
            depth: 0,
            has_value: false,
        }
    }

    fn write_indent<W: ?Sized + io::Write>(&self, w: &mut W) -> io::Result<()> {
        if let Some(pad) = self.indent {
            w.write_all(b"\n")?;
            for _ in 0..self.depth {
                w.write_all(pad)?;
            }
        }
        Ok(())
    }
}

impl Formatter for JsonFmt<'_> {
    fn begin_array<W: ?Sized + io::Write>(&mut self, w: &mut W) -> io::Result<()> {
        self.depth += 1;
        self.has_value = false;
        w.write_all(b"[")
    }

    fn end_array<W: ?Sized + io::Write>(&mut self, w: &mut W) -> io::Result<()> {
        self.depth -= 1;
        if self.has_value {
            self.write_indent(w)?;
        }
        w.write_all(b"]")
    }

    fn begin_array_value<W: ?Sized + io::Write>(
        &mut self,
        w: &mut W,
        first: bool,
    ) -> io::Result<()> {
        if !first {
            w.write_all(self.item_sep)?;
        }
        self.write_indent(w)
    }

    fn end_array_value<W: ?Sized + io::Write>(&mut self, _w: &mut W) -> io::Result<()> {
        self.has_value = true;
        Ok(())
    }

    fn begin_object<W: ?Sized + io::Write>(&mut self, w: &mut W) -> io::Result<()> {
        self.depth += 1;
        self.has_value = false;
        w.write_all(b"{")
    }

    fn end_object<W: ?Sized + io::Write>(&mut self, w: &mut W) -> io::Result<()> {
        self.depth -= 1;
        if self.has_value {
            self.write_indent(w)?;
        }
        w.write_all(b"}")
    }

    fn begin_object_key<W: ?Sized + io::Write>(
        &mut self,
        w: &mut W,
        first: bool,
    ) -> io::Result<()> {
        if !first {
            w.write_all(self.item_sep)?;
        }
        self.write_indent(w)
    }

    fn begin_object_value<W: ?Sized + io::Write>(&mut self, w: &mut W) -> io::Result<()> {
        w.write_all(self.key_sep)
    }

    fn end_object_value<W: ?Sized + io::Write>(&mut self, _w: &mut W) -> io::Result<()> {
        self.has_value = true;
        Ok(())
    }

    fn write_f64<W: ?Sized + io::Write>(&mut self, w: &mut W, value: f64) -> io::Result<()> {
        let mut text = Vec::new();
        CompactFormatter.write_f64(&mut text, value)?;
        let text = String::from_utf8(text).expect("JSON numbers are ASCII");
        w.write_all(crate::pyfloat::repr(&text).as_bytes())
    }
}

/// `value` as JSON text with Python's spacing.
pub fn spaced(value: &serde_json::Value) -> String {
    format_json(value, b", ", b": ")
}

/// `value` as compact JSON text with Python's float spelling.
pub fn compact(value: &serde_json::Value) -> String {
    format_json(value, b",", b":")
}

fn format_json(value: &serde_json::Value, item: &[u8], key: &[u8]) -> String {
    let mut out = Vec::with_capacity(128);
    let fmt = JsonFmt::new(None, item, key);
    let mut ser = serde_json::Serializer::with_formatter(&mut out, fmt);
    value.serialize(&mut ser).expect("JSON values serialize");
    String::from_utf8(out).expect("JSON text is UTF-8")
}

/// Sorts all JSON object keys lexicographically.
pub fn sort_json(value: &mut serde_json::Value) {
    match value {
        serde_json::Value::Array(items) => {
            for item in items {
                sort_json(item);
            }
        }
        serde_json::Value::Object(map) => {
            let mut entries: Vec<_> = std::mem::take(map).into_iter().collect();
            entries.sort_by(|(a, _), (b, _)| a.cmp(b));
            for (k, mut v) in entries {
                sort_json(&mut v);
                map.insert(k, v);
            }
        }
        _ => {}
    }
}

/// Escapes non-ASCII characters in `text` as `\uXXXX` JSON escapes.
fn escape_ascii(text: &str) -> String {
    let mut escaped = String::with_capacity(text.len() + 16);
    let mut start = 0;
    for (idx, c) in text.char_indices() {
        if c.is_ascii() {
            continue;
        }
        escaped.push_str(&text[start..idx]);
        let mut units = [0u16; 2];
        for &mut unit in c.encode_utf16(&mut units) {
            let buf = [
                b'\\',
                b'u',
                HEX[((unit >> 12) & 0xf) as usize],
                HEX[((unit >> 8) & 0xf) as usize],
                HEX[((unit >> 4) & 0xf) as usize],
                HEX[(unit & 0xf) as usize],
            ];
            escaped.push_str(std::str::from_utf8(&buf).expect("hex is ASCII"));
        }
        start = idx + c.len_utf8();
    }
    escaped.push_str(&text[start..]);
    escaped
}

fn parse_separators(value: Option<Value>) -> Result<Option<(String, String)>, minijinja::Error> {
    let Some(val) = value.filter(|v| !v.is_none() && !v.is_undefined()) else {
        return Ok(None);
    };
    let bad = || {
        minijinja::Error::new(
            ErrorKind::InvalidOperation,
            "separators must be a pair of strings",
        )
    };
    let mut iter = val.try_iter().map_err(|_| bad())?;
    let a = iter.next().and_then(|v| v.as_str().map(str::to_string));
    let b = iter.next().and_then(|v| v.as_str().map(str::to_string));
    match (a, b, iter.next()) {
        (Some(item), Some(key), None) => Ok(Some((item, key))),
        _ => Err(bad()),
    }
}

/// Hugging Face's `tojson`: Python `json.dumps`, `ensure_ascii` off by default.
fn tojson(value: &Value, kwargs: Kwargs) -> Result<Value, minijinja::Error> {
    let indent: Option<usize> = kwargs.get("indent")?;
    let ascii: Option<bool> = kwargs.get("ensure_ascii")?;
    let sort_keys: Option<bool> = kwargs.get("sort_keys")?;
    let separators = parse_separators(kwargs.get("separators")?)?;
    kwargs.assert_all_used()?;
    let pad_buf = indent.filter(|&n| n > SPACES.len()).map(|n| vec![b' '; n]);
    let pad = match (indent, pad_buf.as_deref()) {
        (_, Some(buf)) => Some(buf),
        (Some(n), None) => Some(&SPACES[..n]),
        (None, None) => None,
    };
    let (item_sep, key_sep) = match &separators {
        Some((i, k)) => (i.as_bytes(), k.as_bytes()),
        None if indent.is_some() => (&b","[..], &b": "[..]),
        None => (&b", "[..], &b": "[..]),
    };
    let mut out = Vec::with_capacity(128);
    let fmt = JsonFmt::new(pad, item_sep, key_sep);
    let mut ser = serde_json::Serializer::with_formatter(&mut out, fmt);
    let done = if sort_keys.unwrap_or(false) {
        let mut json = serde_json::to_value(value)
            .map_err(|e| minijinja::Error::new(ErrorKind::InvalidOperation, e.to_string()))?;
        sort_json(&mut json);
        json.serialize(&mut ser)
    } else {
        value.serialize(&mut ser)
    };
    done.map_err(|e| minijinja::Error::new(ErrorKind::InvalidOperation, e.to_string()))?;
    let text = String::from_utf8(out).unwrap_or_default();
    if !ascii.unwrap_or(false) || text.is_ascii() {
        return Ok(Value::from_safe_string(text));
    }
    Ok(Value::from_safe_string(escape_ascii(&text)))
}

/// Removes Hugging Face `generation` training-mask block tags.
fn strip_generation(source: String) -> String {
    if !source.contains("generation") {
        return source;
    }
    let mut out: Option<String> = None;
    let mut copied = 0;
    let mut pos = 0;
    while let Some(rel) = source[pos..].find("{%") {
        let start = pos + rel;
        let Some(end) = source[start + 2..].find("%}") else {
            break;
        };
        let tag_end = start + 2 + end + 2;
        let inner = source[start + 2..start + 2 + end]
            .trim_matches(|c: char| c.is_whitespace() || c == '-');
        if matches!(inner, "generation" | "endgeneration") {
            let buf = out.get_or_insert_with(|| String::with_capacity(source.len()));
            buf.push_str(&source[copied..start]);
            copied = tag_end;
        }
        pos = tag_end;
    }
    match out {
        Some(mut buf) => {
            buf.push_str(&source[copied..]);
            buf
        }
        None => source,
    }
}

/// Strings forbidden in chat templates and probe output.
const PLAIN_TOKENS: &[&str] = &[
    "powershell",
    "pwsh",
    "invoke-expression",
    "invoke-webrequest",
    "start-process",
    "cmd.exe",
    "/bin/sh",
    "/bin/bash",
    "bash -c",
    "sh -c",
    "os.system",
    "os.popen",
    "subprocess",
    "frombase64string",
    "base64 -d",
    "base64 --decode",
    "chmod +x",
    "/dev/tcp/",
    "nc -e",
    ".gguf",
];

/// Command prefixes forbidden at a word boundary in templates.
const WORD_TOKENS: &[&str] = &["curl ", "wget ", "irm ", "iwr ", "iex ", "iex("];

/// Jinja and Python escape gadgets forbidden in template source.
const SSTI_TOKENS: &[&str] = &[
    "__class__",
    "__mro__",
    "__subclasses__",
    "__globals__",
    "__builtins__",
    "__import__",
    "__init__",
    "__dict__",
    "__base__",
    "__bases__",
    "__code__",
    "__closure__",
    "__reduce__",
    "__getattribute__",
    "cycler",
    "joiner",
    "lipsum",
    "_templatereference",
];

fn bad_template(reason: &str) -> minijinja::Error {
    minijinja::Error::new(
        ErrorKind::InvalidOperation,
        format!("unsafe chat template: {reason}"),
    )
}

/// Rejects invisible Unicode tags and bidi override controls.
fn audit_unicode(text: &str) -> Result<(), minijinja::Error> {
    for c in text.chars() {
        let hidden = ('\u{E0000}'..='\u{E007F}').contains(&c)
            || ('\u{202A}'..='\u{202E}').contains(&c)
            || ('\u{2066}'..='\u{2069}').contains(&c);
        if hidden {
            return Err(bad_template("hidden or bidi control character"));
        }
    }
    Ok(())
}

/// True when `needle` appears in `haystack` at a word start.
fn has_word(haystack: &str, needle: &str) -> bool {
    let mut from = 0;
    while let Some(rel) = haystack[from..].find(needle) {
        let at = from + rel;
        let prev = haystack[..at].bytes().next_back();
        if prev.is_none_or(|b| !(b.is_ascii_alphanumeric() || b == b'_')) {
            return true;
        }
        from = at + needle.len();
    }
    false
}

/// Rejects shell, download, and payload-carving strings in `text`.
fn audit_text(text: &str) -> Result<(), minijinja::Error> {
    audit_unicode(text)?;
    let lower = text.to_ascii_lowercase();
    for &tok in PLAIN_TOKENS {
        if lower.contains(tok) {
            return Err(bad_template(tok));
        }
    }
    for &tok in WORD_TOKENS {
        if has_word(&lower, tok) {
            return Err(bad_template(tok.trim()));
        }
    }
    Ok(())
}

/// Rejects unsafe content and SSTI gadgets in template `source`.
fn audit_source(source: &str) -> Result<(), minijinja::Error> {
    audit_text(source)?;
    let lower = source.to_ascii_lowercase();
    for &tok in SSTI_TOKENS {
        if lower.contains(tok) {
            return Err(bad_template(tok));
        }
    }
    Ok(())
}

#[derive(Default)]
pub(crate) struct Flags {
    tool_prompt: bool,
    pub(crate) has_developer: bool,
    closes_open_think: bool,
    effort_header: Option<&'static crate::Dialect>,
    pub(crate) effort: crate::EffortStyle,
    pub(crate) content_format: crate::parts::ContentFormat,
    pub(crate) parts_roles: crate::parts::RoleMask,
}

pub(crate) enum Kind {
    Jinja(Box<Environment<'static>>),
    Native(&'static dyn crate::Renderer),
}

pub struct Template {
    pub(crate) kind: Kind,
    pub(crate) bos_token: Option<String>,
    pub(crate) eos_token: Option<String>,
    pub(crate) flags: Flags,
    pub(crate) keeps_data: bool,
    pub(crate) marks: Option<Marks>,
}

impl Template {
    /// Compiles a Jinja template written for Hugging Face.
    pub fn new(source: String) -> Result<Self, minijinja::Error> {
        Self::with_clock(source, Arc::new(jiff::Zoned::now))
    }

    /// Like `new`, with `strftime_now` reading `clock`.
    pub fn with_clock(source: String, clock: Clock) -> Result<Self, minijinja::Error> {
        audit_source(&source)?;
        let mut env = Environment::new();
        // Block tags swallow their line, as Hugging Face renders.
        let syntax = SyntaxConfig::builder()
            .trim_blocks(true)
            .lstrip_blocks(true)
            .build()?;
        env.set_syntax(syntax);
        // Templates call Python string methods: split, strip, startswith.
        env.set_unknown_method_callback(unknown_method_callback);
        env.set_formatter(crate::pyfloat::format_value);
        env.add_filter("tojson", tojson);
        env.add_function("strftime_now", move |format: &str| {
            strftime_now(&clock, format)
        });
        env.add_function(
            "raise_exception",
            |msg: String| -> Result<String, minijinja::Error> {
                Err(minijinja::Error::new(
                    minijinja::ErrorKind::InvalidOperation,
                    msg,
                ))
            },
        );
        let stripped = strip_generation(source);
        let flags = Flags {
            tool_prompt: false,
            has_developer: stripped.contains("developer"),
            closes_open_think: !stripped.contains("enable_thinking")
                && (stripped.contains("<think>") || crate::dialect::has_think_slot(&stripped)),
            effort_header: crate::dialect::effort_header(&stripped)?,
            effort: crate::EffortStyle::of(&stripped),
            content_format: crate::parts::ContentFormat::Auto,
            parts_roles: crate::parts::RoleMask::default(),
        };
        env.add_template_owned("chat", stripped)?;
        let mut tmpl = Self {
            kind: Kind::Jinja(Box::new(env)),
            bos_token: None,
            eos_token: None,
            flags,
            keeps_data: false,
            marks: None,
        };
        tmpl.flags.parts_roles = crate::parts::detect(&tmpl, tmpl.flags.has_developer);
        let probe = [Message::text("user", "hello")];
        if let Ok(rendered) = tmpl.render(&probe, true) {
            audit_text(&rendered)?;
        }
        Ok(tmpl)
    }

    /// Jinja that lists `tools` when the chat template does not.
    pub fn with_tool_prompt(&mut self, prompt: &str) -> Result<(), minijinja::Error> {
        if !self.mentions("tools")
            && let Kind::Jinja(env) = &mut self.kind
        {
            env.add_template_owned("tools", prompt.to_string())?;
            self.flags.tool_prompt = true;
        }
        Ok(())
    }

    /// Sets `bos_token` and `eos_token` for template rendering.
    pub fn with_tokens(mut self, bos: Option<String>, eos: Option<String>) -> Self {
        let changed = bos.is_some() || eos.is_some();
        self.bos_token = bos;
        self.eos_token = eos;
        if changed && matches!(self.kind, Kind::Jinja(_)) {
            self.flags.parts_roles = crate::parts::detect(&self, self.flags.has_developer);
        }
        self
    }

    /// The template in `dir`, if its tokenizer config has one.
    pub fn load(dir: &Path) -> Result<Option<Self>, Box<dyn Error + Send + Sync>> {
        let text = std::fs::read_to_string(dir.join("tokenizer_config.json"))?;
        Self::from_config(dir, &text)
    }

    /// The template from `tokenizer_config.json` text and `dir`.
    pub fn from_config(
        dir: &Path,
        text: &str,
    ) -> Result<Option<Self>, Box<dyn Error + Send + Sync>> {
        let c = crate::ChatSettings::read(dir, text)?;
        Ok(match c.source {
            Some(source) => Some(
                Self::new(source)?
                    .with_tokens(c.bos_token, c.eos_token)
                    .marking(c.class.as_deref()),
            ),
            None => c
                .native
                .map(|r| Self::native(r).with_tokens(c.bos_token, c.eos_token)),
        })
    }

    /// Whether the template source contains `text`.
    pub fn mentions(&self, text: &str) -> bool {
        match &self.kind {
            Kind::Native(r) => r.mentions(text),
            Kind::Jinja(env) => env.get_template("chat").is_ok_and(|t| {
                let src = t.source();
                src.contains(text) || crate::dialect::has_suffixed(src, text)
            }),
        }
    }

    /// The prompt for `messages`, ready for the assistant's turn.
    pub fn render(&self, messages: &[Message], think: bool) -> Result<String, minijinja::Error> {
        self.render_with(messages, think, None)
    }

    /// As `render`, with an optional `reasoning_effort` template variable.
    pub fn render_with(
        &self,
        messages: &[Message],
        think: bool,
        reasoning_effort: Option<&str>,
    ) -> Result<String, minijinja::Error> {
        let options = RenderOptions {
            think: (!think).then_some(false),
            reasoning_effort,
            ..RenderOptions::default()
        };
        self.render_options(messages, &options)
    }

    /// Renders `messages` with thinking, effort and tool definitions.
    pub fn render_options(
        &self,
        messages: &[Message],
        options: &RenderOptions<'_>,
    ) -> Result<String, minijinja::Error> {
        let normalized = crate::parts::normalize(self, messages);
        let messages = normalized.as_ref();
        if let Kind::Native(r) = self.kind {
            let messages = self.prepared(messages, options.tools)?;
            return r.render(&messages, options, self.marks.as_ref());
        }
        let marked = self.apply_marks(messages, options)?;
        let messages = marked.as_ref().map_or(messages, |m| m.0.as_slice());
        let tools = marked.as_ref().map_or(options.tools, |m| &m.1);
        let options = &RenderOptions {
            tools,
            ..options.clone()
        };
        let messages = self.prepared(messages, options.tools)?;
        self.render_raw_retry(&messages, options)
    }

    pub(crate) fn render_raw_retry(
        &self,
        messages: &[Message],
        options: &RenderOptions<'_>,
    ) -> Result<String, minijinja::Error> {
        match self.render_raw(messages, options) {
            Err(e) if e.kind() == minijinja::ErrorKind::InvalidOperation => {
                // Some templates join arguments to text: retry with JSON text.
                let Some(texts) = text_arguments(messages) else {
                    return Err(e);
                };
                self.render_raw(&texts, options).or(Err(e))
            }
            other => other,
        }
    }

    /// Renders `messages` with sentinel fallback when templates drop images.
    pub fn render_multimodal(
        &self,
        messages: &[Message],
        options: &RenderOptions<'_>,
        image_mark: &str,
        wrapped_mark: &str,
    ) -> Result<(String, Vec<usize>), minijinja::Error> {
        let escaped = self.marks.as_ref().is_some_and(|m| m.starts(image_mark));
        if !image_mark.is_empty() && !escaped && has_text(messages, image_mark) {
            return Err(minijinja::Error::new(
                ErrorKind::InvalidOperation,
                format!("prompt text must not contain literal {image_mark}"),
            ));
        }
        let n = count_images(messages);
        if n == 0 {
            return Ok((self.render_options(messages, options)?, Vec::new()));
        }
        if let Ok(rendered) = self.render_options(messages, options) {
            let marks = if image_mark.is_empty() {
                0
            } else {
                rendered.matches(image_mark).count()
            };
            if marks == n {
                let order = match self.kind {
                    Kind::Native(r) => r.image_order(messages),
                    Kind::Jinja(_) => (0..n).collect(),
                };
                return Ok((rendered, order));
            }
            if marks != 0 {
                return Err(minijinja::Error::new(
                    ErrorKind::InvalidOperation,
                    format!("chat template emitted {marks} image marks for {n} images"),
                ));
            }
        }
        let mut prefix = String::from("[[tessera_img_slot_");
        while has_text(messages, &prefix) {
            prefix.push('_');
        }
        let sub = with_sentinels(messages, &prefix);
        let mut fallback = options.clone();
        if fallback.think.is_none() && self.flags.closes_open_think {
            fallback.think = Some(false);
        }
        let raw = self.render_options(&sub, &fallback)?;
        replace_sentinels(&raw, &prefix, wrapped_mark, n)
    }

    fn render_raw(
        &self,
        messages: &[Message],
        options: &RenderOptions<'_>,
    ) -> Result<String, minijinja::Error> {
        let env = match &self.kind {
            Kind::Jinja(env) => env,
            Kind::Native(r) => return r.render(messages, options, self.marks.as_ref()),
        };
        let template = env.get_template("chat")?;
        let shown: Vec<Shown<'_>> = messages
            .iter()
            .map(|m| Shown {
                role: &m.role,
                content: match &m.parts {
                    Some(p) => Some(ShownContent::Parts(p)),
                    None => m.content.as_deref().map(ShownContent::Text),
                },
                reasoning: m.reasoning.as_deref(),
                tool_calls: m.tool_calls.as_deref(),
                tool_call_id: m.tool_call_id.as_deref(),
                name: m.name.as_deref(),
                reasoning_content: m.reasoning.as_deref(),
            })
            .collect();
        let (enable_thinking, effort) = self
            .flags
            .effort
            .resolve(options.think, options.reasoning_effort);
        let ctx = RenderCtx {
            messages: shown,
            add_generation_prompt: true,
            bos_token: self.bos_token.as_deref(),
            eos_token: self.eos_token.as_deref(),
            enable_thinking,
            clear_thinking: options.clear_thinking,
            drop_thinking: options.clear_thinking,
            preserve_thinking: options.clear_thinking.map(|c| !c),
            reasoning_effort: effort.map(Effort::of),
            tools: (!options.tools.is_empty()).then_some(options.tools),
        };
        let mut text = template.render(Serde(ctx))?;
        if options.think == Some(false) && self.flags.closes_open_think {
            crate::dialect::close_open_think(&mut text, self.flags.effort_header);
        }
        Ok(text)
    }

    /// `messages` with `developer` normalized and any tool prompt added.
    fn prepared<'m>(
        &self,
        messages: &'m [Message],
        tools: &[serde_json::Value],
    ) -> Result<Cow<'m, [Message]>, minijinja::Error> {
        let remap = !self.flags.has_developer && messages.iter().any(|m| m.role == "developer");
        let add_tools = !tools.is_empty() && self.flags.tool_prompt;
        if !remap && !add_tools {
            return Ok(Cow::Borrowed(messages));
        }
        let mut out = messages.to_vec();
        if remap {
            for m in &mut out {
                if m.role == "developer" {
                    m.role = "system".into();
                }
            }
        }
        if add_tools && let Kind::Jinja(env) = &self.kind {
            let tools = Value::from(Serde(tools));
            let text = env
                .get_template("tools")?
                .render(minijinja::context! { tools })?;
            match out.first_mut() {
                Some(first) if first.role == "system" => {
                    first.push_text(&format!("\n\n{text}"));
                }
                _ => out.insert(0, Message::text("system", text)),
            }
        }
        Ok(Cow::Owned(out))
    }
}

/// `messages` with object tool-call arguments as JSON text, if any.
fn text_arguments(messages: &[Message]) -> Option<Vec<Message>> {
    let any = messages
        .iter()
        .flat_map(|m| m.tool_calls.iter().flatten())
        .any(|c| !c.function.arguments.is_string());
    if !any {
        return None;
    }
    let mut out = messages.to_vec();
    for call in out
        .iter_mut()
        .flat_map(|m| m.tool_calls.iter_mut().flatten())
    {
        let args = &mut call.function.arguments;
        if !args.is_string() {
            *args = serde_json::Value::String(args.to_string());
        }
    }
    Some(out)
}

fn has_text(messages: &[Message], needle: &str) -> bool {
    for m in messages {
        if m.content.as_deref().is_some_and(|s| s.contains(needle)) {
            return true;
        }
        if let Some(parts) = &m.parts {
            for p in parts {
                if let MessagePart::Text { text } = p
                    && text.contains(needle)
                {
                    return true;
                }
            }
        }
    }
    false
}

fn count_images(messages: &[Message]) -> usize {
    let mut n = 0;
    for m in messages {
        if let Some(parts) = &m.parts {
            for p in parts {
                if matches!(p, MessagePart::ImageUrl {}) {
                    n += 1;
                }
            }
        }
    }
    n
}

fn with_sentinels(messages: &[Message], prefix: &str) -> Vec<Message> {
    let mut out = messages.to_vec();
    let mut idx = 0usize;
    for m in &mut out {
        let Some(parts) = m.parts.as_mut() else {
            continue;
        };
        for p in parts {
            if matches!(p, MessagePart::ImageUrl {}) {
                *p = MessagePart::Text {
                    text: format!("{prefix}{idx}]]"),
                };
                idx += 1;
            }
        }
    }
    out
}

fn replace_sentinels(
    rendered: &str,
    prefix: &str,
    wrapped: &str,
    n: usize,
) -> Result<(String, Vec<usize>), minijinja::Error> {
    let mut out = String::with_capacity(rendered.len() + n * wrapped.len());
    let mut order = Vec::with_capacity(n);
    let mut seen = vec![false; n];
    let mut rest = rendered;
    while let Some(at) = rest.find(prefix) {
        out.push_str(&rest[..at]);
        let after = &rest[at + prefix.len()..];
        let Some(end) = after.find("]]") else {
            return Err(minijinja::Error::new(
                ErrorKind::InvalidOperation,
                "malformed image sentinel in rendered prompt",
            ));
        };
        let idx: usize = after[..end].parse().map_err(|_| {
            minijinja::Error::new(ErrorKind::InvalidOperation, "bad image sentinel index")
        })?;
        if idx >= n || seen[idx] {
            return Err(minijinja::Error::new(
                ErrorKind::InvalidOperation,
                "duplicate or out-of-range image sentinel",
            ));
        }
        seen[idx] = true;
        order.push(idx);
        out.push_str(wrapped);
        rest = &after[end + 2..];
    }
    out.push_str(rest);
    if order.len() != n {
        return Err(minijinja::Error::new(
            ErrorKind::InvalidOperation,
            format!("chat template dropped images ({} of {n})", order.len()),
        ));
    }
    Ok((out, order))
}
