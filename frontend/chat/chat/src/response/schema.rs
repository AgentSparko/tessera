//! Tool parameter schema hints for typed XML tag arguments.

use serde_json::Value;
use std::collections::BTreeMap;

/// Schema type hint for a tool argument.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ArgType {
    String,
    Boolean,
}

pub(super) type ArgTypes = BTreeMap<String, BTreeMap<String, ArgType>>;

fn is_null_prop(prop: &Value) -> bool {
    prop.get("type").and_then(Value::as_str) == Some("null")
}

fn prop_type(prop: &Value) -> Option<ArgType> {
    if let Some(t) = prop.get("type") {
        return match t {
            Value::String(s) if s == "string" => Some(ArgType::String),
            Value::String(s) if s == "boolean" => Some(ArgType::Boolean),
            Value::Array(ts) if !ts.is_empty() => {
                if ts.iter().all(|v| v.as_str() == Some("string")) {
                    return Some(ArgType::String);
                }
                let non_null: Vec<_> = ts.iter().filter(|v| v.as_str() != Some("null")).collect();
                (!non_null.is_empty() && non_null.iter().all(|v| v.as_str() == Some("boolean")))
                    .then_some(ArgType::Boolean)
            }
            _ => None,
        };
    }
    for key in ["anyOf", "oneOf"] {
        if let Some(branches) = prop.get(key).and_then(Value::as_array) {
            let non_null: Vec<_> = branches.iter().filter(|b| !is_null_prop(b)).collect();
            if !non_null.is_empty()
                && non_null
                    .iter()
                    .all(|b| prop_type(b) == Some(ArgType::Boolean))
            {
                return Some(ArgType::Boolean);
            }
        }
    }
    None
}

/// Collects string and boolean parameter hints from OpenAI `tools`.
pub(super) fn arg_types(tools: &[Value]) -> ArgTypes {
    let mut out = ArgTypes::new();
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
            if let Some(kind) = prop_type(prop) {
                out.entry(name.to_string())
                    .or_default()
                    .insert(key.clone(), kind);
            }
        }
    }
    out
}

/// Parses a JSON boolean literal, accepting ASCII case variants.
pub(super) fn parse_bool_literal(raw: &str) -> Option<bool> {
    let trimmed = raw.trim_matches(|c: char| matches!(c, ' ' | '\t' | '\n' | '\r'));
    if trimmed.eq_ignore_ascii_case("true") {
        Some(true)
    } else if trimmed.eq_ignore_ascii_case("false") {
        Some(false)
    } else {
        None
    }
}
