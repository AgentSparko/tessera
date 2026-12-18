//! Tekken v15 native chat renderer for Mistral 5 models.

use minijinja::{Error, ErrorKind};
use serde::Deserialize;
use serde_json::Value;
use std::fs::File;
use std::io::BufReader;
use std::path::Path;
use tessera_chat::{Marks, Message, MessagePart, RenderOptions, Renderer, Signs, ToolCall, spaced};

const BOS: &str = "<s>";
const EOS: &str = "</s>";
const SYS_OPEN: &str = "[SYSTEM_PROMPT]";
const SYS_CLOSE: &str = "[/SYSTEM_PROMPT]";
const TOOLS_OPEN: &str = "[AVAILABLE_TOOLS]";
const TOOLS_CLOSE: &str = "[/AVAILABLE_TOOLS]";
const CFG_OPEN: &str = "[MODEL_SETTINGS]";
const CFG_CLOSE: &str = "[/MODEL_SETTINGS]";
const INST_OPEN: &str = "[INST]";
const INST_CLOSE: &str = "[/INST]";
const THINK_OPEN: &str = "[THINK]";
const THINK_CLOSE: &str = "[/THINK]";
const CALL_OPEN: &str = "[TOOL_CALLS]";
const ARGS_OPEN: &str = "[ARGS]";
const RES_OPEN: &str = "[TOOL_RESULTS]";
const RES_CLOSE: &str = "[/TOOL_RESULTS]";
const IMG: &str = "[IMG]";

const MARKERS: &str = concat!(
    "tools tool_calls ",
    "[THINK] [/THINK] [TOOL_CALLS] [ARGS] ",
    "[AVAILABLE_TOOLS] [/AVAILABLE_TOOLS] ",
    "[TOOL_RESULTS] [/TOOL_RESULTS] </s>",
);

#[derive(Deserialize)]
struct TekkenFile {
    #[serde(default)]
    config: Option<TekkenConfig>,
    #[serde(default)]
    special_tokens: Vec<TekkenToken>,
}

#[derive(Deserialize)]
struct TekkenConfig {
    #[serde(default)]
    version: Option<String>,
}

#[derive(Deserialize)]
struct TekkenToken {
    #[serde(default)]
    token_str: String,
}

/// Native Tekken v15 chat renderer for Mistral 5.
pub(crate) struct Mistral5;

fn is_tekken_v15(dir: &Path) -> bool {
    let path = dir.join("tekken.json");
    let Ok(file) = File::open(&path) else {
        return false;
    };
    let Ok(meta): Result<TekkenFile, _> = serde_json::from_reader(BufReader::new(file)) else {
        return false;
    };
    if meta.config.and_then(|c| c.version).as_deref() != Some("v15") {
        return false;
    }
    let has = |tok: &str| meta.special_tokens.iter().any(|t| t.token_str == tok);
    has(INST_OPEN) && has(INST_CLOSE) && has(CFG_OPEN) && has(THINK_OPEN)
}

fn bad(msg: impl Into<String>) -> Error {
    Error::new(ErrorKind::InvalidOperation, msg.into())
}

fn resolve_effort(options: &RenderOptions<'_>) -> Result<&'static str, Error> {
    if options.think == Some(false) {
        return Ok("none");
    }
    match options.reasoning_effort {
        None | Some("high") | Some("medium") => Ok("high"),
        Some("low") => Ok("low"),
        Some("max") | Some("xhigh") => Ok("max"),
        Some("none") | Some("off") | Some("minimal") | Some("no_think") | Some("0") => Ok("none"),
        Some(other) => Err(bad(format!(
            "unsupported reasoning_effort {other:?}; expected low, high, max, or none"
        ))),
    }
}

fn push_marked(out: &mut String, text: &str, marks: Option<&Marks>) -> Result<(), Error> {
    let Some(m) = marks else {
        out.push_str(text);
        return Ok(());
    };
    let mut buf = text.to_string();
    m.escape(&mut [&mut buf], false)?;
    out.push_str(&buf);
    Ok(())
}

fn push_body(out: &mut String, msg: &Message, marks: Option<&Marks>) -> Result<(), Error> {
    if let Some(parts) = &msg.parts {
        for part in parts {
            match part {
                MessagePart::Text { text } => push_marked(out, text, marks)?,
                MessagePart::ImageUrl {} => out.push_str(IMG),
            }
        }
        return Ok(());
    }
    if let Some(text) = &msg.content {
        push_marked(out, text, marks)?;
    }
    Ok(())
}

fn push_json(out: &mut String, value: &Value, marks: Option<&Marks>) -> Result<(), Error> {
    let Some(m) = marks else {
        out.push_str(&spaced(value));
        return Ok(());
    };
    let mut copy = value.clone();
    m.json(&mut copy)?;
    out.push_str(&spaced(&copy));
    Ok(())
}

fn push_args(out: &mut String, args: &Value, marks: Option<&Marks>) -> Result<(), Error> {
    match args {
        Value::String(s) => match serde_json::from_str::<Value>(s) {
            Ok(parsed) => push_json(out, &parsed, marks),
            Err(_) => push_marked(out, s, marks),
        },
        other => push_json(out, other, marks),
    }
}

fn push_call(out: &mut String, call: &ToolCall, marks: Option<&Marks>) -> Result<(), Error> {
    out.push_str(CALL_OPEN);
    push_marked(out, &call.function.name, marks)?;
    out.push_str(ARGS_OPEN);
    push_args(out, &call.function.arguments, marks)
}

fn is_system(role: &str) -> bool {
    role == "system" || role == "developer"
}

fn render_v15(
    messages: &[Message],
    options: &RenderOptions<'_>,
    marks: Option<&Marks>,
) -> Result<String, Error> {
    let effort = resolve_effort(options)?;
    let mut out = String::from(BOS);

    let mut sys = String::new();
    for msg in messages.iter().filter(|m| is_system(&m.role)) {
        let mut piece = String::new();
        push_body(&mut piece, msg, marks)?;
        if !piece.is_empty() {
            if !sys.is_empty() {
                sys.push_str("\n\n");
            }
            sys.push_str(&piece);
        }
    }
    if !sys.is_empty() {
        out.push_str(SYS_OPEN);
        out.push_str(&sys);
        out.push_str(SYS_CLOSE);
    }

    if !options.tools.is_empty() {
        out.push_str(TOOLS_OPEN);
        push_json(&mut out, &Value::Array(options.tools.to_vec()), marks)?;
        out.push_str(TOOLS_CLOSE);
    }

    out.push_str(CFG_OPEN);
    out.push_str(r#"{"reasoning_effort": ""#);
    out.push_str(effort);
    out.push_str(r#""}"#);
    out.push_str(CFG_CLOSE);

    for msg in messages.iter().filter(|m| !is_system(&m.role)) {
        match msg.role.as_str() {
            "user" => {
                out.push_str(INST_OPEN);
                push_body(&mut out, msg, marks)?;
                out.push_str(INST_CLOSE);
            }
            "assistant" => {
                if let Some(think) = msg.reasoning.as_deref().filter(|s| !s.is_empty()) {
                    out.push_str(THINK_OPEN);
                    push_marked(&mut out, think, marks)?;
                    out.push_str(THINK_CLOSE);
                }
                push_body(&mut out, msg, marks)?;
                for call in msg.tool_calls.iter().flatten() {
                    push_call(&mut out, call, marks)?;
                }
                out.push_str(EOS);
            }
            "tool" => {
                out.push_str(RES_OPEN);
                push_body(&mut out, msg, marks)?;
                out.push_str(RES_CLOSE);
            }
            other => return Err(bad(format!("unsupported message role {other:?}"))),
        }
    }
    Ok(out)
}

fn image_indices(messages: &[Message]) -> Vec<usize> {
    let mut order = Vec::new();
    let mut idx = 0usize;
    for msg in messages {
        let count = msg
            .parts
            .iter()
            .flatten()
            .filter(|p| matches!(p, MessagePart::ImageUrl {}))
            .count();
        if !is_system(&msg.role) {
            for j in 0..count {
                order.push(idx + j);
            }
        }
        idx += count;
    }
    order
}

impl Renderer for Mistral5 {
    fn name(&self) -> &'static str {
        "mistral5"
    }

    fn detect(&self, signs: &Signs<'_>) -> bool {
        is_tekken_v15(signs.dir)
    }

    fn render(
        &self,
        messages: &[Message],
        options: &RenderOptions<'_>,
        marks: Option<&Marks>,
    ) -> Result<String, Error> {
        render_v15(messages, options, marks)
    }

    fn mentions(&self, text: &str) -> bool {
        MARKERS.contains(text)
    }

    fn image_order(&self, messages: &[Message]) -> Vec<usize> {
        image_indices(messages)
    }

    fn end_token(&self) -> &'static str {
        EOS
    }

    fn edges(&self) -> bool {
        false
    }
}
