//! Compiles forced JSON-body tool calls into Lark grammars.

use crate::api::{ToolChoice, ToolSpec};
use serde_json::json;
use std::fmt::Write;
use tessera_chat::{ToolBody, ToolGrammar};

/// Compiled Lark grammar for a forced tool call.
#[cfg_attr(not(test), allow(dead_code))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ForcedLark {
    pub(crate) grammar: String,
    pub(crate) stop_on_accept: bool,
}

/// Builds a forced-tool Lark grammar for JSON-body tool dialects.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn build_forced_lark(
    spec: &ToolGrammar,
    tools: &[ToolSpec],
    choice: &ToolChoice,
    parallel: bool,
    special_id: impl Fn(&str) -> Option<u32>,
) -> Option<ForcedLark> {
    if !matches!(
        spec.body,
        ToolBody::JsonObject | ToolBody::JsonWrapped { .. }
    ) {
        return None;
    }
    let stop_on_accept = spec.close.is_empty();
    let grammar = match choice {
        ToolChoice::Auto => return None,
        ToolChoice::Function(name) => {
            let tool = tools.iter().find(|t| t.name == *name && t.strict)?;
            let schema = schema_json(tool);
            match &spec.body {
                ToolBody::JsonWrapped { .. } => wrapped_function(spec, &schema, &special_id),
                ToolBody::JsonObject => object_function(spec, &schema, &special_id),
                _ => return None,
            }
        }
        ToolChoice::Required => {
            if !tools.iter().any(|t| t.strict) {
                return None;
            }
            match &spec.body {
                ToolBody::JsonWrapped { name_key, args_key } => {
                    wrapped_required(spec, tools, name_key, args_key, parallel, &special_id)
                }
                ToolBody::JsonObject => object_required(spec, tools, &special_id)?,
                _ => return None,
            }
        }
    };
    Some(ForcedLark {
        grammar,
        stop_on_accept,
    })
}

fn schema_json(tool: &ToolSpec) -> String {
    let value = if tool.strict
        && let Some(schema) = &tool.parameters
        && !schema.is_null()
    {
        schema.clone()
    } else {
        json!({"type": "object"})
    };
    serde_json::to_string(&value).unwrap_or_else(|_| r#"{"type":"object"}"#.into())
}

fn lark_str(s: &str) -> String {
    let encoded = serde_json::to_string(s).unwrap_or_else(|_| "\"\"".into());
    if encoded.contains('\x7f') {
        encoded.replace('\x7f', "\\u007f")
    } else {
        encoded
    }
}

fn json_quoted(s: &str) -> String {
    let raw = serde_json::to_string(s).unwrap_or_else(|_| "\"\"".into());
    lark_str(&raw)
}

fn delim_end(rest: &str) -> Option<usize> {
    let close = match rest.as_bytes().first()? {
        b'<' => '>',
        b'[' => ']',
        _ => return None,
    };
    let end = rest.find(close)? + 1;
    (end > 2 && !rest[1..end - 1].chars().any(char::is_whitespace)).then_some(end)
}

/// Emits Lark atoms, preserving special tokens as `<[id]>`.
fn lark_text(s: &str, special_id: &impl Fn(&str) -> Option<u32>) -> String {
    if s.is_empty() {
        return String::new();
    }
    if let Some(id) = special_id(s) {
        return format!("<[{id}]>");
    }
    let mut parts = Vec::new();
    let mut lit_start = 0;
    let mut i = 0;
    while i < s.len() {
        let rest = &s[i..];
        if let Some(len) = delim_end(rest)
            && let Some(id) = special_id(&rest[..len])
        {
            if lit_start < i {
                parts.push(lark_str(&s[lit_start..i]));
            }
            parts.push(format!("<[{id}]>"));
            lit_start = i + len;
            i = lit_start;
            continue;
        }
        i += rest.chars().next().map_or(1, char::len_utf8);
    }
    if lit_start < s.len() {
        parts.push(lark_str(&s[lit_start..]));
    }
    parts.join(" ")
}

fn close_alts(closers: &[&str], special_id: &impl Fn(&str) -> Option<u32>) -> Option<String> {
    let mut parts = Vec::new();
    for &c in closers {
        if !c.is_empty() {
            parts.push(lark_text(c, special_id));
        }
    }
    match parts.len() {
        0 => None,
        1 => parts.pop(),
        _ => Some(format!("({})", parts.join(" | "))),
    }
}

fn split_closers(spec: &ToolGrammar) -> (Vec<&str>, Vec<&str>) {
    let mut fenced = Vec::new();
    let mut bare = Vec::new();
    for c in &spec.close {
        if let Some(tail) = c.strip_prefix("```") {
            fenced.push(tail);
        } else {
            bare.push(c.as_str());
        }
    }
    (fenced, bare)
}

fn trailing_tag(s: &str) -> Option<&str> {
    if !s.ends_with('>') {
        return None;
    }
    let start = s.rfind('<')?;
    let tag = &s[start..];
    (delim_end(tag) == Some(tag.len())).then_some(tag)
}

fn valid_object_name(name: &str, after: &str, sep: Option<&str>) -> bool {
    if name.is_empty() || name.contains(['\n', '\r']) {
        return false;
    }
    if !after.is_empty() && name.contains(after) {
        return false;
    }
    if after.starts_with('[') && name.contains('[') {
        return false;
    }
    if sep.is_some() && name.contains('<') {
        return false;
    }
    true
}

fn wrapped_function(
    spec: &ToolGrammar,
    schema: &str,
    special_id: &impl Fn(&str) -> Option<u32>,
) -> String {
    let closers: Vec<&str> = spec.close.iter().map(String::as_str).collect();
    let mut out = String::from("start: args WS? \"}\"");
    if let Some(close) = close_alts(&closers, special_id) {
        let _ = write!(out, " WS? {close}");
    }
    let _ = write!(out, "\nargs: %json {schema}\nWS: /[ \\t\\r\\n]+/");
    out
}

fn wrapped_required(
    spec: &ToolGrammar,
    tools: &[ToolSpec],
    name_key: &str,
    args_key: &str,
    parallel: bool,
    special_id: &impl Fn(&str) -> Option<u32>,
) -> String {
    let closers: Vec<&str> = spec.close.iter().map(String::as_str).collect();
    let array = if parallel {
        "\"[\" WS? call (WS? \",\" WS? call)* WS? \"]\""
    } else {
        "\"[\" WS? call WS? \"]\""
    };
    let mut out = format!("start: WS? (call | {array})");
    if let Some(close) = close_alts(&closers, special_id) {
        let _ = write!(out, " WS? {close}");
    }
    let refs: Vec<String> = (0..tools.len()).map(|i| format!("call_{i}")).collect();
    let _ = write!(out, "\ncall: {}", refs.join(" | "));
    let nk = json_quoted(name_key);
    let ak = json_quoted(args_key);
    for (i, tool) in tools.iter().enumerate() {
        let tn = json_quoted(&tool.name);
        let schema = schema_json(tool);
        let _ = write!(
            out,
            "\ncall_{i}: \"{{\" WS? {nk} WS? \":\" WS? {tn} WS? \",\" WS? {ak} WS? \":\" WS? args_{i} WS? \"}}\"\nargs_{i}: %json {schema}"
        );
    }
    out.push_str("\nWS: /[ \\t\\r\\n]+/");
    out
}

fn object_function(
    spec: &ToolGrammar,
    schema: &str,
    special_id: &impl Fn(&str) -> Option<u32>,
) -> String {
    let (fenced, bare) = split_closers(spec);
    let mut out = String::from("start: ");
    if !fenced.is_empty() {
        let f_close = close_alts(&fenced, special_id);
        let b_close = close_alts(&bare, special_id);
        if f_close == b_close {
            out.push_str(r#"("```json\n" args "\n"? "```" | args "\n"?)"#);
            if let Some(close) = f_close {
                let _ = write!(out, " {close}");
            }
        } else {
            let mut alts = Vec::new();
            let mut f_alt = String::from(r#""```json\n" args "\n"? "```""#);
            if let Some(close) = f_close {
                let _ = write!(f_alt, " {close}");
            }
            alts.push(f_alt);
            if !bare.is_empty() {
                let mut b_alt = String::from(r#"args "\n"?"#);
                if let Some(close) = b_close {
                    let _ = write!(b_alt, " {close}");
                }
                alts.push(b_alt);
            }
            let _ = write!(out, "({})", alts.join(" | "));
        }
    } else if let Some(close) = close_alts(&bare, special_id) {
        let _ = write!(out, r#"args "\n"? {close}"#);
    } else {
        out.push_str("args");
    }
    let _ = write!(out, "\nargs: %json {schema}");
    out
}

fn object_required(
    spec: &ToolGrammar,
    tools: &[ToolSpec],
    special_id: &impl Fn(&str) -> Option<u32>,
) -> Option<String> {
    let open0 = spec.open.first()?;
    let rest = spec.call_prefix.as_deref()?.strip_prefix(open0.as_str())?;
    let (before_name, after_name) = rest.split_once("{name}")?;
    let sep_tag = trailing_tag(before_name);
    if !tools
        .iter()
        .all(|t| valid_object_name(&t.name, after_name, sep_tag))
    {
        return None;
    }
    let (fenced, bare) = split_closers(spec);
    let f_close = close_alts(&fenced, special_id);
    let b_close = close_alts(&bare, special_id);
    let shared_close = !fenced.is_empty() && f_close == b_close;
    let mut out = String::from("start: ");
    if !before_name.is_empty() {
        let _ = write!(out, "({})? ", lark_text(before_name, special_id));
    }
    let refs: Vec<String> = (0..tools.len()).map(|i| format!("call_{i}")).collect();
    if refs.len() == 1 {
        out.push_str(&refs[0]);
    } else {
        let _ = write!(out, "({})", refs.join(" | "));
    }
    if shared_close {
        if let Some(close) = &f_close {
            let _ = write!(out, " {close}");
        }
    } else if fenced.is_empty()
        && let Some(close) = &b_close
    {
        let _ = write!(out, r#" "\n"? {close}"#);
    }
    let after_tok = lark_text(after_name, special_id);
    let sep_tok = sep_tag.map(|t| lark_text(t, special_id));
    for (i, tool) in tools.iter().enumerate() {
        let name_tok = lark_str(&tool.name);
        let schema = schema_json(tool);
        if !fenced.is_empty() {
            let f_sep = if after_tok.is_empty() {
                r#""```json\n""#.to_string()
            } else {
                format!(r#"{after_tok} "```json\n""#)
            };
            let b_sep = match (&sep_tok, after_tok.is_empty()) {
                (Some(sep), false) => format!("({after_tok} | {sep})"),
                (Some(sep), true) => sep.clone(),
                (None, _) => after_tok.clone(),
            };
            let mut f_alt = format!(r#"{f_sep} args_{i} "\n"? "```""#);
            let mut b_alt = if b_sep.is_empty() {
                format!(r#"args_{i} "\n"?"#)
            } else {
                format!(r#"{b_sep} args_{i} "\n"?"#)
            };
            if !shared_close {
                if let Some(close) = &f_close {
                    let _ = write!(f_alt, " {close}");
                }
                if let Some(close) = &b_close {
                    let _ = write!(b_alt, " {close}");
                }
            }
            let _ = write!(
                out,
                "\ncall_{i}: {name_tok} ({f_alt} | {b_alt})\nargs_{i}: %json {schema}"
            );
        } else if after_tok.is_empty() {
            let _ = write!(
                out,
                "\ncall_{i}: {name_tok} args_{i}\nargs_{i}: %json {schema}"
            );
        } else {
            let _ = write!(
                out,
                "\ncall_{i}: {name_tok} {after_tok} args_{i}\nargs_{i}: %json {schema}"
            );
        }
    }
    Some(out)
}
