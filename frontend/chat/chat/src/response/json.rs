//! JSON scanning: relaxed values, streamed bodies and call headers.

use super::ResponseEvent;
use super::closer::{Closer, CloserCursor, Closers, safe_value_emit};
use super::spec::{BlockSpec, Body, ContentArgs};
use super::tool_stream::StepOutcome;
use serde_json::{Map, Value, json};

/// Parses JSON with optional custom string delimiters and bare keys.
pub(super) fn parse_json(input: &str, args: &ContentArgs) -> Option<Value> {
    if args.string_delims.is_empty() && !args.unquoted_keys {
        return serde_json::from_str(input).ok();
    }
    let mut cursor = Cursor {
        src: input,
        pos: 0,
        args,
    };
    let value = cursor.value()?;
    cursor.skip_ws();
    cursor.rest().is_empty().then_some(value)
}

pub(super) struct Cursor<'a> {
    src: &'a str,
    pos: usize,
    args: &'a ContentArgs,
}

impl<'a> Cursor<'a> {
    pub(super) fn new(src: &'a str, args: &'a ContentArgs) -> Self {
        Self { src, pos: 0, args }
    }

    pub(super) fn rest(&self) -> &'a str {
        &self.src[self.pos..]
    }

    pub(super) fn skip_ws(&mut self) {
        let trimmed = self.rest().trim_start();
        self.pos = self.src.len() - trimmed.len();
    }

    pub(super) fn eat(&mut self, ch: u8) -> bool {
        if self.rest().as_bytes().first() == Some(&ch) {
            self.pos += 1;
            return true;
        }
        false
    }

    fn value(&mut self) -> Option<Value> {
        self.skip_ws();
        if let Some(s) = self.delim_string() {
            return Some(Value::String(s));
        }
        let &first = self.rest().as_bytes().first()?;
        match first {
            b'{' => self.object(),
            b'[' => self.array(),
            b'"' => self.quoted().map(Value::String),
            b't' if self.rest().starts_with("true") => {
                self.pos += 4;
                Some(Value::Bool(true))
            }
            b'f' if self.rest().starts_with("false") => {
                self.pos += 5;
                Some(Value::Bool(false))
            }
            b'n' if self.rest().starts_with("null") => {
                self.pos += 4;
                Some(Value::Null)
            }
            b'-' | b'0'..=b'9' => self.number(),
            _ => None,
        }
    }

    pub(super) fn delim_string(&mut self) -> Option<String> {
        for [open, close] in &self.args.string_delims {
            if let Some(after) = self.rest().strip_prefix(open.as_str()) {
                let end = after.find(close.as_str())?;
                let text = after[..end].to_string();
                self.pos += open.len() + end + close.len();
                return Some(text);
            }
        }
        None
    }

    pub(super) fn quoted(&mut self) -> Option<String> {
        let QuotedScan::Done(text, end) = scan_quoted(self.src, self.pos) else {
            return None;
        };
        self.pos = end;
        Some(text)
    }

    pub(super) fn key(&mut self) -> Option<String> {
        self.skip_ws();
        if let Some(s) = self.delim_string() {
            return Some(s);
        }
        if self.rest().starts_with('"') {
            return self.quoted();
        }
        if !self.args.unquoted_keys {
            return None;
        }
        let bytes = self.rest().as_bytes();
        let mut end = 0;
        while end < bytes.len() {
            match bytes[end] {
                b':' => break,
                b'{' | b'}' | b'[' | b']' | b',' => return None,
                _ => end += 1,
            }
        }
        let key = self.rest()[..end].trim();
        if key.is_empty() {
            return None;
        }
        let out = key.to_string();
        self.pos += end;
        Some(out)
    }

    fn object(&mut self) -> Option<Value> {
        if !self.eat(b'{') {
            return None;
        }
        let mut map = Map::new();
        self.skip_ws();
        if self.eat(b'}') {
            return Some(Value::Object(map));
        }
        loop {
            let k = self.key()?;
            self.skip_ws();
            if !self.eat(b':') {
                return None;
            }
            let v = self.value()?;
            map.insert(k, v);
            self.skip_ws();
            if self.eat(b',') {
                self.skip_ws();
                if self.eat(b'}') {
                    return Some(Value::Object(map));
                }
                continue;
            }
            if self.eat(b'}') {
                return Some(Value::Object(map));
            }
            return None;
        }
    }

    fn array(&mut self) -> Option<Value> {
        if !self.eat(b'[') {
            return None;
        }
        let mut items = Vec::new();
        self.skip_ws();
        if self.eat(b']') {
            return Some(Value::Array(items));
        }
        loop {
            items.push(self.value()?);
            self.skip_ws();
            if self.eat(b',') {
                self.skip_ws();
                if self.eat(b']') {
                    return Some(Value::Array(items));
                }
                continue;
            }
            if self.eat(b']') {
                return Some(Value::Array(items));
            }
            return None;
        }
    }

    pub(super) fn scalar(&mut self) -> Option<Value> {
        match *self.rest().as_bytes().first()? {
            b'"' => self.quoted().map(Value::String),
            b't' if self.rest().starts_with("true") => {
                self.pos += 4;
                Some(Value::Bool(true))
            }
            b'f' if self.rest().starts_with("false") => {
                self.pos += 5;
                Some(Value::Bool(false))
            }
            b'n' if self.rest().starts_with("null") => {
                self.pos += 4;
                Some(Value::Null)
            }
            b'-' | b'0'..=b'9' => self.number(),
            _ => None,
        }
    }

    fn number(&mut self) -> Option<Value> {
        let bytes = self.rest().as_bytes();
        let mut end = 0;
        while end < bytes.len()
            && matches!(bytes[end], b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9')
        {
            end += 1;
        }
        let num: serde_json::Number = serde_json::from_str(&self.rest()[..end]).ok()?;
        self.pos += end;
        Some(Value::Number(num))
    }
}

/// Incremental normalizer state for delimited or bare-key JSON.
#[derive(Default)]
pub(super) struct RelaxedState {
    stack: Vec<bool>,
    expect_key: bool,
    pending_comma: bool,
    mode: RelaxedMode,
}

#[derive(Default)]
enum RelaxedMode {
    #[default]
    Normal,
    InDelim(usize),
    InQuoted {
        escaped: bool,
    },
}

/// Flushes a truncated relaxed-JSON call on EOF.
pub(super) fn finish_relaxed(state: &RelaxedState, rest: &str, out: &mut Vec<ResponseEvent>) {
    if let RelaxedMode::InDelim(_) = state.mode
        && !rest.is_empty()
    {
        out.push(ResponseEvent::ToolCallArgs(json_escape_inner(rest)));
    }
    out.push(ResponseEvent::ToolCallEnd);
}

/// Normalizes relaxed JSON bytes from `buf` into standard JSON chunks.
pub(super) fn step_relaxed(
    spec: &BlockSpec,
    state: &mut RelaxedState,
    buf: &mut String,
    out: &mut Vec<ResponseEvent>,
    eof: bool,
) -> StepOutcome {
    let Body::Json(args) = &spec.body else {
        unreachable!()
    };
    let mut emitted = String::new();
    let done = loop {
        match state.mode {
            RelaxedMode::InDelim(idx) => {
                let close_delim = &args.string_delims[idx][1];
                if let Some(at) = buf.find(close_delim.as_str()) {
                    emitted.push_str(&json_escape_inner(&buf[..at]));
                    emitted.push('"');
                    buf.drain(..at + close_delim.len());
                    state.mode = RelaxedMode::Normal;
                    continue;
                }
                if let Some((at, len)) = spec.close.find_for(buf, eof) {
                    emitted.push_str(&json_escape_inner(&buf[..at]));
                    emitted.push('"');
                    buf.drain(..at + len);
                    break true;
                }
                let emit = safe_value_emit(buf, &[close_delim.as_str()], &spec.close, false);
                if emit > 0 {
                    emitted.push_str(&json_escape_inner(&buf[..emit]));
                    buf.drain(..emit);
                }
                break false;
            }
            RelaxedMode::InQuoted { mut escaped } => {
                let bytes = buf.as_bytes();
                let mut closed = None;
                for (i, &b) in bytes.iter().enumerate() {
                    if escaped {
                        escaped = false;
                    } else if b == b'\\' {
                        escaped = true;
                    } else if b == b'"' {
                        closed = Some(i + 1);
                        break;
                    }
                }
                if let Some(cut) = closed {
                    emitted.push_str(&buf[..cut]);
                    buf.drain(..cut);
                    state.mode = RelaxedMode::Normal;
                    continue;
                }
                if let Some((at, len)) = spec.close.find_for(buf, eof) {
                    emitted.push_str(&buf[..at]);
                    buf.drain(..at + len);
                    break true;
                }
                let emit = buf.len() - spec.close.tail_hold(buf);
                if emit > 0 {
                    let mut esc = matches!(state.mode, RelaxedMode::InQuoted { escaped: true });
                    for &b in &buf.as_bytes()[..emit] {
                        if esc {
                            esc = false;
                        } else if b == b'\\' {
                            esc = true;
                        }
                    }
                    emitted.push_str(&buf[..emit]);
                    buf.drain(..emit);
                    state.mode = RelaxedMode::InQuoted { escaped: esc };
                }
                break false;
            }
            RelaxedMode::Normal => {
                let trimmed = buf.len() - buf.trim_start().len();
                if trimmed > 0 {
                    buf.drain(..trimmed);
                }
                if buf.is_empty() {
                    break false;
                }
                if let Some((0, len)) = spec.close.find_for(buf, eof) {
                    buf.drain(..len);
                    break true;
                }
                if let Some(idx) = match_delim_open(buf, args) {
                    flush_comma(state, &mut emitted);
                    emitted.push('"');
                    buf.drain(..args.string_delims[idx][0].len());
                    state.mode = RelaxedMode::InDelim(idx);
                    continue;
                }
                if !eof && prefix_of_any(buf, args, &spec.close) {
                    break false;
                }
                let first = buf.as_bytes()[0];
                match first {
                    b'{' => {
                        flush_comma(state, &mut emitted);
                        emitted.push('{');
                        buf.drain(..1);
                        state.stack.push(true);
                        state.expect_key = true;
                    }
                    b'[' => {
                        flush_comma(state, &mut emitted);
                        emitted.push('[');
                        buf.drain(..1);
                        state.stack.push(false);
                        state.expect_key = false;
                    }
                    b'}' => {
                        state.pending_comma = false;
                        state.expect_key = false;
                        state.stack.pop();
                        emitted.push('}');
                        buf.drain(..1);
                    }
                    b']' => {
                        state.pending_comma = false;
                        state.expect_key = false;
                        state.stack.pop();
                        emitted.push(']');
                        buf.drain(..1);
                    }
                    b',' => {
                        state.pending_comma = true;
                        state.expect_key = state.stack.last().copied().unwrap_or(false);
                        buf.drain(..1);
                    }
                    b':' => {
                        state.expect_key = false;
                        emitted.push(':');
                        buf.drain(..1);
                    }
                    b'"' => {
                        flush_comma(state, &mut emitted);
                        emitted.push('"');
                        buf.drain(..1);
                        state.mode = RelaxedMode::InQuoted { escaped: false };
                    }
                    _ if state.expect_key && args.unquoted_keys => {
                        let Some(colon) = buf.find(':') else {
                            break false;
                        };
                        let key = buf[..colon].trim();
                        flush_comma(state, &mut emitted);
                        emitted.push_str(&json_str(key));
                        emitted.push(':');
                        buf.drain(..colon + 1);
                        state.expect_key = false;
                    }
                    _ => {
                        let len = buf.bytes().take_while(|b| is_prim_byte(*b)).count();
                        if len == 0 {
                            if let Some((at, clen)) = spec.close.find_for(buf, eof) {
                                buf.drain(..at + clen);
                                break true;
                            }
                            break false;
                        }
                        flush_comma(state, &mut emitted);
                        emitted.push_str(&buf[..len]);
                        buf.drain(..len);
                    }
                }
            }
        }
    };
    if !emitted.is_empty() {
        out.push(ResponseEvent::ToolCallArgs(emitted));
    }
    if done {
        out.push(ResponseEvent::ToolCallEnd);
        StepOutcome::Done
    } else {
        StepOutcome::Wait
    }
}

fn flush_comma(state: &mut RelaxedState, out: &mut String) {
    if state.pending_comma {
        out.push(',');
        state.pending_comma = false;
    }
}

fn match_delim_open(buf: &str, args: &ContentArgs) -> Option<usize> {
    args.string_delims
        .iter()
        .position(|[open, _]| buf.starts_with(open.as_str()))
}

fn prefix_of_any(buf: &str, args: &ContentArgs, closes: &Closers) -> bool {
    let any_delim = args
        .string_delims
        .iter()
        .any(|[open, _]| open.starts_with(buf));
    let any_close = !buf.is_empty() && closes.tail_hold(buf) == buf.len();
    any_delim || any_close
}

fn is_prim_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'-' | b'+' | b'.')
}

/// Incremental JSON value-prefix check for streamed tag arguments.
#[derive(Clone, Copy, Default)]
pub(super) struct PrefixScan {
    state: u8,
}

impl PrefixScan {
    pub(super) fn feed_with(&mut self, text: &str, bool_ci: bool) {
        for &b in text.as_bytes() {
            self.step(b, bool_ci);
        }
    }

    pub(super) fn ok(self) -> bool {
        self.state != 21
    }

    fn step(&mut self, b: u8, bool_ci: bool) {
        let ws = matches!(b, b' ' | b'\t' | b'\n' | b'\r');
        let b_bool = if bool_ci { b.to_ascii_lowercase() } else { b };
        self.state = match self.state {
            0 if ws => 0,
            0 => match b {
                b'{' | b'[' | b'"' => 1,
                b'n' => 9,
                b'-' => 12,
                b'0' => 13,
                b'1'..=b'9' => 14,
                _ if b_bool == b't' => 2,
                _ if b_bool == b'f' => 5,
                _ => 21,
            },
            1 => 1,
            2 if b_bool == b'r' => 3,
            3 if b_bool == b'u' => 4,
            4 if b_bool == b'e' => 20,
            5 if b_bool == b'a' => 6,
            6 if b_bool == b'l' => 7,
            7 if b_bool == b's' => 8,
            8 if b_bool == b'e' => 20,
            9 if b == b'u' => 10,
            10 if b == b'l' => 11,
            11 if b == b'l' => 20,
            12 => match b {
                b'0' => 13,
                b'1'..=b'9' => 14,
                _ => 21,
            },
            13 => match b {
                b'.' => 15,
                b'e' | b'E' => 17,
                _ if ws => 20,
                _ => 21,
            },
            14 => match b {
                b'0'..=b'9' => 14,
                b'.' => 15,
                b'e' | b'E' => 17,
                _ if ws => 20,
                _ => 21,
            },
            15 if b.is_ascii_digit() => 16,
            16 => match b {
                b'0'..=b'9' => 16,
                b'e' | b'E' => 17,
                _ if ws => 20,
                _ => 21,
            },
            17 => match b {
                b'+' | b'-' => 18,
                b'0'..=b'9' => 19,
                _ => 21,
            },
            18 | 19 if b.is_ascii_digit() => 19,
            19 if ws => 20,
            20 if ws => 20,
            _ => 21,
        };
    }
}

pub(super) enum QuotedScan {
    Done(String, usize),
    Wait,
    Invalid,
}

pub(super) fn scan_quoted(src: &str, start: usize) -> QuotedScan {
    let bytes = src.as_bytes();
    if bytes.get(start) != Some(&b'"') {
        return QuotedScan::Invalid;
    }
    let mut i = start + 1;
    while i < bytes.len() {
        match bytes[i] {
            b'\\' => i += 2,
            b'"' => {
                return match serde_json::from_str::<String>(&src[start..=i]) {
                    Ok(s) => QuotedScan::Done(s, i + 1),
                    Err(_) => QuotedScan::Invalid,
                };
            }
            _ => i += 1,
        }
    }
    QuotedScan::Wait
}

pub(super) fn skip_ws(bytes: &[u8], mut pos: usize) -> usize {
    while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
        pos += 1;
    }
    pos
}

pub(super) fn is_json_start(b: u8) -> bool {
    matches!(
        b,
        b'{' | b'[' | b'"' | b't' | b'f' | b'n' | b'-' | b'0'..=b'9'
    )
}

pub(super) fn json_str(s: &str) -> String {
    serde_json::to_string(s).unwrap_or_else(|_| "\"\"".into())
}

pub(super) fn json_escape_inner(s: &str) -> String {
    let quoted = json_str(s);
    quoted[1..quoted.len() - 1].to_string()
}

pub(super) enum HeaderScan {
    Wait,
    Fallback,
    Ready {
        id: Option<String>,
        kind: String,
        name: String,
        args_offset: usize,
    },
}

/// Scans a JSON wrapper object up to `"<args_key>": {`.
pub(super) fn scan_json_header(src: &str, name_key: &str, args_key: &str) -> HeaderScan {
    let bytes = src.as_bytes();
    let mut pos = skip_ws(bytes, 0);
    if pos >= bytes.len() {
        return HeaderScan::Wait;
    }
    if bytes[pos] != b'{' {
        return HeaderScan::Fallback;
    }
    pos += 1;
    let mut name: Option<String> = None;
    let mut id: Option<String> = None;
    let mut kind = String::from("function");
    loop {
        pos = skip_ws(bytes, pos);
        if pos >= bytes.len() {
            return HeaderScan::Wait;
        }
        if bytes[pos] == b'}' {
            return HeaderScan::Fallback;
        }
        let (key, next) = match scan_quoted(src, pos) {
            QuotedScan::Done(s, n) => (s, n),
            QuotedScan::Wait => return HeaderScan::Wait,
            QuotedScan::Invalid => return HeaderScan::Fallback,
        };
        pos = skip_ws(bytes, next);
        if pos >= bytes.len() {
            return HeaderScan::Wait;
        }
        if bytes[pos] != b':' {
            return HeaderScan::Fallback;
        }
        pos = skip_ws(bytes, pos + 1);
        if pos >= bytes.len() {
            return HeaderScan::Wait;
        }
        if key == args_key {
            if bytes[pos] == b'{'
                && let Some(name) = name
            {
                return HeaderScan::Ready {
                    id,
                    kind,
                    name,
                    args_offset: pos,
                };
            }
            return HeaderScan::Fallback;
        }
        let (val, next) = match scan_quoted(src, pos) {
            QuotedScan::Done(s, n) => (s, n),
            QuotedScan::Wait => return HeaderScan::Wait,
            QuotedScan::Invalid => return HeaderScan::Fallback,
        };
        if key == name_key {
            name = Some(val);
        } else if key == "id" {
            id = Some(val);
        } else if key == "type" {
            kind = val;
        } else {
            return HeaderScan::Fallback;
        }
        pos = skip_ws(bytes, next);
        if pos >= bytes.len() {
            return HeaderScan::Wait;
        }
        if bytes[pos] == b',' {
            pos += 1;
        } else {
            return HeaderScan::Fallback;
        }
    }
}

/// Repairs malformed tool arguments, keeping unrecoverable input under `_raw`.
pub fn repair_tool_args(s: &str) -> Value {
    let mut out = String::with_capacity(s.len() + 16);
    let mut stack = Vec::new();
    let mut in_str = false;
    let mut escaped = false;
    for ch in s.trim_start().chars() {
        out.push(ch);
        if in_str {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_str = false;
            }
        } else {
            match ch {
                '"' => in_str = true,
                '{' | '[' => stack.push(ch),
                '}' | ']' => {
                    stack.pop();
                }
                _ => {}
            }
        }
    }
    if in_str {
        if escaped && out.ends_with('\\') {
            out.pop();
        }
        out.push('"');
    }
    let close = |mut buf: String| -> Option<Value> {
        while let Some(c) = buf.chars().last() {
            if c.is_whitespace() || c == ',' {
                buf.pop();
            } else {
                break;
            }
        }
        if buf.ends_with(':') {
            buf.push_str("null");
        }
        for &open in stack.iter().rev() {
            buf.push(if open == '{' { '}' } else { ']' });
        }
        match serde_json::from_str::<Value>(&buf) {
            Ok(Value::Object(map)) => Some(Value::Object(map)),
            _ => None,
        }
    };
    if let Some(obj) = close(out.clone()) {
        return obj;
    }
    let mut with_val = out;
    with_val.push_str(":null");
    close(with_val).unwrap_or_else(|| json!({"_raw": s}))
}

/// Tracks nested JSON object/array balance and string state.
#[derive(Clone, Default)]
pub(super) struct ObjScan {
    stack: Vec<u8>,
    in_str: bool,
    escaped: bool,
    started: bool,
    done: bool,
    invalid: bool,
}

impl ObjScan {
    pub(super) fn feed(&mut self, text: &str) {
        for &b in text.as_bytes() {
            self.step(b);
        }
    }

    pub(super) fn done(&self) -> bool {
        self.done && !self.invalid
    }

    pub(super) fn in_str(&self) -> bool {
        self.in_str && !self.invalid
    }

    /// Byte offset right after the first balanced JSON value.
    pub(super) fn value_end(text: &str) -> Option<usize> {
        let mut scan = Self::default();
        for (i, &b) in text.as_bytes().iter().enumerate() {
            scan.step(b);
            if scan.done() {
                return Some(i + 1);
            }
            if scan.invalid {
                return None;
            }
        }
        None
    }

    fn skip_string(&mut self, text: &str, pos: &mut usize) -> bool {
        let bytes = text.as_bytes();
        while *pos < bytes.len() && self.in_str && !self.invalid {
            if self.escaped {
                self.step(bytes[*pos]);
                *pos += 1;
            } else if let Some(rel) = bytes[*pos..].iter().position(|&b| b == b'"' || b == b'\\') {
                *pos += rel;
                self.step(bytes[*pos]);
                *pos += 1;
            } else {
                return false;
            }
        }
        true
    }

    /// First occurrence of `needle` outside a valid JSON string.
    pub(super) fn find_unquoted(&self, text: &str, needle: &str) -> Option<usize> {
        let mut rel = text.find(needle)?;
        let mut probe = self.clone();
        let mut pos = 0;
        loop {
            let at = pos + rel;
            probe.feed(&text[pos..at]);
            if probe.invalid || !probe.in_str {
                return Some(at);
            }
            pos = at;
            if !probe.skip_string(text, &mut pos) {
                return None;
            }
            rel = text[pos..].find(needle)?;
        }
    }

    /// First match of `closers` outside a valid JSON string.
    pub(super) fn find_closer(
        &self,
        closers: &Closers,
        text: &str,
        eof: bool,
    ) -> Option<(usize, usize)> {
        if let Some(list) = closers.slice() {
            return self.find_closers(list, text, eof);
        }
        let (mut at, mut len) = closers.find_from_for(text, 0, eof)?;
        let mut probe = self.clone();
        let mut pos = 0;
        loop {
            probe.feed(&text[pos..at]);
            if probe.invalid || !probe.in_str {
                return Some((at, len));
            }
            pos = at;
            if !probe.skip_string(text, &mut pos) {
                return None;
            }
            (at, len) = closers.find_from_for(text, pos, eof)?;
        }
    }

    /// First match of literal `closers` outside a valid JSON string.
    pub(super) fn find_closers(
        &self,
        closers: &[Closer],
        text: &str,
        eof: bool,
    ) -> Option<(usize, usize)> {
        let mut cursor = CloserCursor::new(closers, text, eof);
        let (mut at, mut len) = cursor.next_from(0)?;
        let mut probe = self.clone();
        let mut pos = 0;
        loop {
            probe.feed(&text[pos..at]);
            if probe.invalid || !probe.in_str {
                return Some((at, len));
            }
            pos = at;
            if !probe.skip_string(text, &mut pos) {
                return None;
            }
            (at, len) = cursor.next_from(pos)?;
        }
    }

    fn step(&mut self, b: u8) {
        if self.invalid {
            return;
        }
        if self.done {
            if !b.is_ascii_whitespace() {
                self.done = false;
                self.invalid = true;
            }
            return;
        }
        if !self.started {
            if b.is_ascii_whitespace() {
                return;
            }
            match b {
                b'{' => {
                    self.started = true;
                    self.stack.push(b'}');
                }
                b'[' => {
                    self.started = true;
                    self.stack.push(b']');
                }
                b'"' => {
                    self.started = true;
                    self.in_str = true;
                }
                _ => self.invalid = true,
            }
            return;
        }
        if self.in_str {
            if self.escaped {
                self.escaped = false;
            } else if b == b'\\' {
                self.escaped = true;
            } else if b == b'"' {
                self.in_str = false;
                if self.stack.is_empty() {
                    self.done = true;
                }
            }
            return;
        }
        match b {
            b'"' => self.in_str = true,
            b'{' => self.stack.push(b'}'),
            b'[' => self.stack.push(b']'),
            b'}' | b']' => {
                if self.stack.pop() != Some(b) {
                    self.invalid = true;
                } else if self.stack.is_empty() {
                    self.done = true;
                }
            }
            _ => {}
        }
    }
}
