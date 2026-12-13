//! Tool calls from parsed blocks, through `transform` templates.

use super::json::Cursor;
use super::spec::{BlockSpec, ContentArgs, StringArgs, unescape_caps};
use crate::template::{FunctionCall, ToolCall};
use serde_json::{Map, Value};
use std::collections::{BTreeMap, BTreeSet};

type Captures = BTreeMap<String, String>;

/// Calls in a block, optionally capping relaxed JSON depth.
pub(super) fn parse_tool_in(
    spec: &BlockSpec,
    text: &str,
    body_end: usize,
    string_args: &StringArgs,
    bounded: bool,
) -> Option<Vec<ToolCall>> {
    calls_from(
        shape_tool(spec, text, body_end, string_args, bounded)?,
        to_call,
    )
}

/// Like `parse_tool`, rejecting missing, null, non-object, or conflicting arguments.
pub(super) fn parse_tool_strict(
    spec: &BlockSpec,
    captures: Captures,
    after_open: &str,
    body_len: usize,
    string_args: &StringArgs,
) -> Option<Vec<ToolCall>> {
    calls_from(
        shape_tool_from(
            spec,
            captures,
            after_open,
            body_len,
            string_args,
            true,
            true,
        )?,
        to_call_strict,
    )
}

fn shape_tool(
    spec: &BlockSpec,
    text: &str,
    body_end: usize,
    string_args: &StringArgs,
    bounded: bool,
) -> Option<Value> {
    let (captures, rest) = spec.open.strip(&text[..body_end])?;
    let open_len = body_end - rest.len();
    shape_tool_from(
        spec,
        captures,
        &text[open_len..],
        rest.len(),
        string_args,
        false,
        bounded,
    )
}

pub(super) fn strip_bounded<'a>(
    spec: &BlockSpec,
    text: &'a str,
    body_end: usize,
) -> Option<(Captures, &'a str, usize)> {
    let (caps, rest) = spec.open.strip(&text[..body_end])?;
    let open_len = body_end - rest.len();
    Some((caps, &text[open_len..], rest.len()))
}

fn shape_tool_from(
    spec: &BlockSpec,
    mut captures: Captures,
    after_open: &str,
    body_len: usize,
    string_args: &StringArgs,
    strict: bool,
    bounded: bool,
) -> Option<Value> {
    unescape_caps(spec, &mut captures);
    let tool = spec
        .transform
        .as_ref()
        .and_then(|tmpl| transform_meta(tmpl, &captures))
        .map(|(_, _, name)| name);
    let keep = tool.as_deref().and_then(|name| string_args.get(name));
    let parsed = spec
        .body
        .parse(after_open, body_len, keep, &spec.close, bounded, strict)?;
    if strict
        && let Some(tmpl) = &spec.transform
        && wrapper_conflict(tmpl, &parsed)
    {
        return None;
    }
    Some(match &spec.transform {
        Some(tmpl) => apply_transform(tmpl, &captures, &parsed),
        None => parsed,
    })
}

fn calls_from(shaped: Value, map: impl Fn(Value) -> Option<ToolCall>) -> Option<Vec<ToolCall>> {
    match shaped {
        Value::Array(items) => items.into_iter().map(map).collect(),
        one => map(one).map(|call| vec![call]),
    }
}

/// The name inside a whole-string `{name}`.
fn placeholder(s: &str) -> Option<&str> {
    s.strip_prefix('{')?.strip_suffix('}')
}

/// `s`, or the capture that `{name}` names, if present.
fn fill<'a>(s: &'a str, captures: &'a Captures) -> Option<&'a str> {
    match placeholder(s) {
        Some(key) => captures.get(key).map(String::as_str),
        None => Some(s),
    }
}

fn resolve_path(root: &Value, path: &str) -> Option<Value> {
    let mut cur = root;
    for seg in path.split('.') {
        cur = cur.get(seg)?;
    }
    Some(cur.clone())
}

fn apply_transform(tmpl: &Value, captures: &Captures, content: &Value) -> Value {
    match tmpl {
        Value::String(s) if s == "{content}" => content.clone(),
        Value::String(s) => match placeholder(s).and_then(|k| k.strip_prefix("content.")) {
            Some(path) => resolve_path(content, path).unwrap_or(Value::Null),
            None => Value::String(fill(s, captures).unwrap_or(s).to_string()),
        },
        Value::Array(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                out.push(apply_transform(item, captures, content));
            }
            Value::Array(out)
        }
        Value::Object(map) => {
            let mut out = Map::new();
            for (k, v) in map {
                out.insert(k.clone(), apply_transform(v, captures, content));
            }
            Value::Object(out)
        }
        other => other.clone(),
    }
}

/// The `function` object of a call, or the call itself.
fn function(obj: &Map<String, Value>) -> Option<&Map<String, Value>> {
    match obj.get("function") {
        Some(Value::Object(inner)) => Some(inner),
        None => Some(obj),
        _ => None,
    }
}

/// A call's id, kind, name and function object.
type Head<'a> = (Option<String>, String, String, &'a Map<String, Value>);

/// The call fields of `obj`, each string read by `read`.
fn head(obj: &Map<String, Value>, read: impl Fn(&Value) -> Option<String>) -> Option<Head<'_>> {
    let func = function(obj)?;
    let name = read(func.get("name")?)?;
    let id = obj.get("id").and_then(&read);
    let kind = obj.get("type").and_then(&read);
    Some((id, kind.unwrap_or_else(|| "function".into()), name, func))
}

fn to_call(value: Value) -> Option<ToolCall> {
    let Value::Object(obj) = value else {
        return None;
    };
    let (id, kind, name, func) = head(&obj, |v| v.as_str().map(str::to_string))?;
    let arguments = match func.get("arguments") {
        Some(Value::String(s)) => {
            serde_json::from_str(s).unwrap_or_else(|_| Value::String(s.clone()))
        }
        Some(Value::Null) | None => Value::Object(Map::new()),
        Some(other) => other.clone(),
    };
    Some(ToolCall {
        id,
        kind,
        function: FunctionCall { name, arguments },
    })
}

fn to_call_strict(value: Value) -> Option<ToolCall> {
    let Value::Object(obj) = value else {
        return None;
    };
    if map_has_conflict(&obj) {
        return None;
    }
    let (id, kind, name, func) = head(&obj, |v| v.as_str().map(str::to_string))?;
    if map_has_conflict(func) {
        return None;
    }
    let arguments = match func.get("arguments")? {
        Value::Object(m) => Value::Object(m.clone()),
        Value::String(s) => serde_json::from_str::<Value>(s)
            .ok()
            .filter(Value::is_object)?,
        _ => return None,
    };
    if !within_depth(&arguments, 128) {
        return None;
    }
    Some(ToolCall {
        id,
        kind,
        function: FunctionCall { name, arguments },
    })
}

/// `(id, kind, name)` when `tmpl` maps `arguments` to `{content}`.
pub(super) fn transform_meta(
    tmpl: &Value,
    captures: &Captures,
) -> Option<(Option<String>, String, String)> {
    let Value::Object(obj) = tmpl else {
        return None;
    };
    let read = |v: &Value| fill(v.as_str()?, captures).map(str::to_string);
    let (id, kind, name, func) = head(obj, read)?;
    if func.get("arguments")?.as_str()? != "{content}" {
        return None;
    }
    Some((id, kind, name))
}

/// Field names `(name, arguments)` for a JSON-wrapped tool call.
pub(super) fn json_wrapper_keys(tmpl: Option<&Value>) -> Option<(&str, &str)> {
    let Some(tmpl) = tmpl else {
        return Some(("name", "arguments"));
    };
    let obj = tmpl.as_object()?;
    if obj.get("id").is_some() {
        return None;
    }
    if obj
        .get("type")
        .is_some_and(|v| v.as_str() != Some("function"))
    {
        return None;
    }
    if obj.get("function").and_then(Value::as_str) == Some("{content}") {
        return Some(("name", "arguments"));
    }
    let func = function(obj)?;
    let name_key = content_field(func.get("name")?.as_str()?)?;
    let args_key = content_field(func.get("arguments")?.as_str()?)?;
    Some((name_key, args_key))
}

/// Wrapper object path prefixes whose keys must be unique.
pub(super) fn json_wrapper_prefixes(tmpl: Option<&Value>) -> BTreeSet<Vec<String>> {
    let mut prefixes = BTreeSet::new();
    let Some(tmpl) = tmpl else {
        prefixes.insert(Vec::new());
        prefixes.insert(vec!["function".into()]);
        return prefixes;
    };
    collect_call_prefixes(tmpl, &mut prefixes);
    collect_content_prefixes(tmpl, &mut prefixes);
    prefixes
}

fn add_parents(segs: &[String], prefixes: &mut BTreeSet<Vec<String>>) {
    for n in 0..segs.len() {
        prefixes.insert(segs[..n].to_vec());
    }
}

fn content_segs(s: &str) -> Option<Vec<String>> {
    let p = placeholder(s)?.strip_prefix("content.")?;
    Some(p.split('.').map(str::to_string).collect())
}

fn collect_call_prefixes(v: &Value, prefixes: &mut BTreeSet<Vec<String>>) {
    match v {
        Value::String(s) if s == "{content}" => {
            prefixes.insert(Vec::new());
            prefixes.insert(vec!["function".into()]);
        }
        Value::String(s) => {
            if let Some(mut segs) = content_segs(s) {
                add_parents(&segs, prefixes);
                prefixes.insert(segs.clone());
                segs.push("function".into());
                prefixes.insert(segs);
            }
        }
        Value::Array(items) => {
            for item in items {
                collect_call_prefixes(item, prefixes);
            }
        }
        Value::Object(obj) => {
            if let Some(s) = obj.get("function").and_then(Value::as_str) {
                if s == "{content}" {
                    prefixes.insert(Vec::new());
                } else if let Some(segs) = content_segs(s) {
                    add_parents(&segs, prefixes);
                    prefixes.insert(segs);
                }
            }
        }
        _ => {}
    }
}

fn collect_content_prefixes(v: &Value, prefixes: &mut BTreeSet<Vec<String>>) {
    match v {
        Value::String(s) => {
            if let Some(segs) = content_segs(s) {
                add_parents(&segs, prefixes);
            }
        }
        Value::Array(items) => {
            for item in items {
                collect_content_prefixes(item, prefixes);
            }
        }
        Value::Object(map) => {
            for x in map.values() {
                collect_content_prefixes(x, prefixes);
            }
        }
        _ => {}
    }
}

fn content_field(s: &str) -> Option<&str> {
    let field = placeholder(s)?.strip_prefix("content.")?;
    (!field.is_empty() && !field.contains('.')).then_some(field)
}

fn wrapper_conflict(tmpl: &Value, parsed: &Value) -> bool {
    match tmpl {
        Value::Array(items) => items.iter().any(|item| wrapper_conflict(item, parsed)),
        Value::Object(obj) => {
            if let Some(s) = obj.get("function").and_then(Value::as_str) {
                if s == "{content}" {
                    return obj_has_conflict(parsed);
                }
                if let Some(segs) = content_segs(s) {
                    if let Some(inner) = resolve_segs(parsed, &segs)
                        && obj_has_conflict(inner)
                    {
                        return true;
                    }
                    if path_has_conflict(parsed, &segs) {
                        return true;
                    }
                }
            }
            let Some(func) = function(obj) else {
                return false;
            };
            let nsegs = func
                .get("name")
                .and_then(Value::as_str)
                .and_then(content_segs);
            let asegs = func
                .get("arguments")
                .and_then(Value::as_str)
                .and_then(content_segs);
            nsegs
                .as_deref()
                .is_some_and(|s| path_has_conflict(parsed, s))
                || asegs
                    .as_deref()
                    .is_some_and(|s| path_has_conflict(parsed, s))
        }
        Value::String(s) => content_segs(s).is_some_and(|segs| path_has_conflict(parsed, &segs)),
        _ => false,
    }
}

fn resolve_segs<'a>(root: &'a Value, segs: &[String]) -> Option<&'a Value> {
    let mut cur = root;
    for seg in segs {
        cur = cur.get(seg)?;
    }
    Some(cur)
}

fn map_has_conflict(obj: &Map<String, Value>) -> bool {
    obj.contains_key("function") && (obj.contains_key("name") || obj.contains_key("arguments"))
}

pub(super) fn within_depth(root: &Value, max: usize) -> bool {
    let mut stack = vec![(root, 0usize)];
    while let Some((val, depth)) = stack.pop() {
        let next = depth + 1;
        match val {
            Value::Array(items) => {
                if next >= max {
                    return false;
                }
                stack.extend(items.iter().map(|v| (v, next)));
            }
            Value::Object(map) => {
                if next >= max {
                    return false;
                }
                stack.extend(map.values().map(|v| (v, next)));
            }
            _ => {}
        }
    }
    true
}

fn obj_has_conflict(val: &Value) -> bool {
    val.as_object().is_some_and(map_has_conflict)
}

fn path_has_conflict(root: &Value, segs: &[String]) -> bool {
    let Some((leaf, parent)) = segs.split_last() else {
        return false;
    };
    let mut cur = root;
    for seg in parent {
        if seg == "function"
            && let Value::Object(obj) = cur
            && (obj.contains_key("name") || obj.contains_key("arguments"))
        {
            return true;
        }
        let Some(next) = cur.get(seg) else {
            return false;
        };
        cur = next;
    }
    let Value::Object(obj) = cur else {
        return false;
    };
    if leaf == "function" {
        obj.contains_key("name") || obj.contains_key("arguments")
    } else {
        obj.contains_key("function")
    }
}

/// Parses relaxed JSON for forced checks with a 128-level cap.
pub(super) fn parse_json_bounded(input: &str, args: &ContentArgs) -> Option<Value> {
    if args.string_delims.is_empty() && !args.unquoted_keys {
        return serde_json::from_str(input).ok();
    }
    StrictCursor::new(input, args).finish(None)
}

/// Checks that JSON call wrapper objects have no duplicate keys.
pub(super) fn unique_wrapper_keys(
    input: &str,
    args: &ContentArgs,
    prefixes: &BTreeSet<Vec<String>>,
) -> bool {
    StrictCursor::new(input, args)
        .finish(Some(prefixes))
        .is_some()
}

struct StrictCursor<'a> {
    cur: Cursor<'a>,
    depth: usize,
}

impl<'a> StrictCursor<'a> {
    fn new(input: &'a str, args: &'a ContentArgs) -> Self {
        Self {
            cur: Cursor::new(input, args),
            depth: 0,
        }
    }

    fn finish(mut self, prefixes: Option<&BTreeSet<Vec<String>>>) -> Option<Value> {
        self.cur.skip_ws();
        let root: &[String] = &[];
        let val = if prefixes.is_some() {
            match self.cur.rest().as_bytes().first() {
                Some(b'{') => self.object(Some(root), prefixes)?,
                Some(b'[') => self.array(Some(root), prefixes)?,
                _ => self.value()?,
            }
        } else {
            self.value()?
        };
        self.cur.skip_ws();
        self.cur.rest().is_empty().then_some(val)
    }

    fn value(&mut self) -> Option<Value> {
        self.cur.skip_ws();
        if let Some(s) = self.cur.delim_string() {
            return Some(Value::String(s));
        }
        match *self.cur.rest().as_bytes().first()? {
            b'{' => self.object(None, None),
            b'[' => self.array(None, None),
            _ => self.cur.scalar(),
        }
    }

    fn object(
        &mut self,
        path: Option<&[String]>,
        prefixes: Option<&BTreeSet<Vec<String>>>,
    ) -> Option<Value> {
        if self.depth >= 128 || !self.cur.eat(b'{') {
            return None;
        }
        self.depth += 1;
        let out = (|| {
            let mut map = Map::new();
            self.cur.skip_ws();
            if self.cur.eat(b'}') {
                return Some(Value::Object(map));
            }
            let unique = path.is_some_and(|p| prefixes.is_some_and(|s| s.contains(p)));
            loop {
                let k = self.cur.key()?;
                if unique && map.contains_key(&k) {
                    return None;
                }
                self.cur.skip_ws();
                if !self.cur.eat(b':') {
                    return None;
                }
                let child = path.and_then(|p| {
                    let mut next = p.to_vec();
                    next.push(k.clone());
                    prefixes?.contains(&next).then_some(next)
                });
                let v = if let Some(ref next) = child {
                    self.cur.skip_ws();
                    match self.cur.rest().as_bytes().first() {
                        Some(b'{') => self.object(Some(next), prefixes)?,
                        Some(b'[') => self.array(Some(next), prefixes)?,
                        _ => self.value()?,
                    }
                } else {
                    self.value()?
                };
                map.insert(k, v);
                self.cur.skip_ws();
                if self.cur.eat(b',') {
                    self.cur.skip_ws();
                    if self.cur.eat(b'}') {
                        return Some(Value::Object(map));
                    }
                    continue;
                }
                if self.cur.eat(b'}') {
                    return Some(Value::Object(map));
                }
                return None;
            }
        })();
        self.depth -= 1;
        out
    }

    fn array(
        &mut self,
        elem_path: Option<&[String]>,
        prefixes: Option<&BTreeSet<Vec<String>>>,
    ) -> Option<Value> {
        if self.depth >= 128 || !self.cur.eat(b'[') {
            return None;
        }
        self.depth += 1;
        let out = (|| {
            let mut items = Vec::new();
            self.cur.skip_ws();
            if self.cur.eat(b']') {
                return Some(Value::Array(items));
            }
            loop {
                let item = if let Some(p) = elem_path {
                    self.cur.skip_ws();
                    if self.cur.rest().starts_with('{') {
                        self.object(Some(p), prefixes)?
                    } else {
                        self.value()?
                    }
                } else {
                    self.value()?
                };
                items.push(item);
                self.cur.skip_ws();
                if self.cur.eat(b',') {
                    self.cur.skip_ws();
                    if self.cur.eat(b']') {
                        return Some(Value::Array(items));
                    }
                    continue;
                }
                if self.cur.eat(b']') {
                    return Some(Value::Array(items));
                }
                return None;
            }
        })();
        self.depth -= 1;
        out
    }
}
