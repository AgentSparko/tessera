//! JSON schema for chat template and response parser cases.

use serde::Deserialize;
use serde_json::Value;
use std::collections::BTreeMap;
use tessera_chat::{Markers, Message};

fn default_true() -> bool {
    true
}

/// One JSON file of shared definitions and sorted cases.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CaseFile {
    #[serde(default)]
    pub templates: BTreeMap<String, String>,
    #[serde(default)]
    pub parsers: BTreeMap<String, Value>,
    pub cases: Vec<Case>,
}

/// One test case, tagged by `kind`.
#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Case {
    Render(Box<RenderCase>),
    Parse(Box<ParseCase>),
    Parser(Box<ParserCase>),
    ChooseEffort(ChooseEffortCase),
    CheckEffort(CheckEffortCase),
}

impl Case {
    pub fn name(&self) -> &str {
        match self {
            Case::Render(c) => &c.name,
            Case::Parse(c) => &c.name,
            Case::Parser(c) => &c.name,
            Case::ChooseEffort(c) => &c.name,
            Case::CheckEffort(c) => &c.name,
        }
    }
}

/// Renders one chat template and checks the output.
#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RenderCase {
    pub name: String,
    pub template: Option<String>,
    pub template_ref: Option<String>,
    pub hf_fixture: Option<String>,
    pub bos_token: Option<String>,
    pub eos_token: Option<String>,
    pub clock: Option<String>,
    pub builtin_parser: bool,
    pub messages: Vec<Message>,
    pub tools: Vec<Value>,
    pub think: Option<bool>,
    pub clear_thinking: Option<bool>,
    pub reasoning_effort: Option<String>,
    pub multimodal: Option<Multimodal>,
    pub want: RenderWant,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Multimodal {
    pub mark: String,
    pub wrap: String,
}

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RenderWant {
    pub text: Option<String>,
    pub text_file: Option<String>,
    pub error: bool,
    pub order: Option<Vec<usize>>,
    pub starts_thinking: Option<bool>,
}

/// How to build a `ResponseParser` for a case.
#[derive(Default, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum ParserSpec {
    #[default]
    #[serde(skip)]
    Missing,
    Ref(String),
    Format(String),
    FormatPatch {
        format: String,
        #[serde(default)]
        set: BTreeMap<String, Value>,
    },
    BuiltinFor(String),
    Inline(Value),
    Hf {
        name: String,
        #[serde(default)]
        replace: Option<[String; 2]>,
        #[serde(default)]
        set: BTreeMap<String, Value>,
        #[serde(default = "default_true")]
        inherit: bool,
    },
    XmlTool {
        close_pattern: String,
        tag_pattern: String,
    },
}

/// Split streaming checks run on a `ParseCase`.
#[derive(Clone, Copy, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SplitMode {
    #[default]
    None,
    All,
    Chars,
    AllAndChars,
}

/// Parses and optionally streams a model reply.
#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ParseCase {
    pub name: String,
    pub parser: ParserSpec,
    pub also_parsers: Vec<ParserSpec>,
    pub tools: Vec<Value>,
    pub raw: Option<String>,
    pub chunks: Option<Vec<String>>,
    pub no_tools: bool,
    pub in_thinking: bool,
    pub stopped: Option<bool>,
    pub no_finish: bool,
    pub splits: SplitMode,
    pub chunk_bytes: Option<usize>,
    pub truncated: bool,
    pub want: ParseWant,
}

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ParseWant {
    pub commentary: String,
    pub content: String,
    pub reasoning: String,
    pub tool_calls: Vec<WantCall>,
    pub events: Option<Vec<[String; 2]>>,
    pub started_at: Option<usize>,
    pub early_args: Option<EarlyArgs>,
    pub before_finish_empty: bool,
    pub reasoning_tokens: Option<usize>,
    pub inline_contains: Option<String>,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct WantCall {
    pub name: String,
    pub arguments: Value,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EarlyArgs {
    pub by_chunk: usize,
    pub min: usize,
}

/// Checks parser validation, markers, prefixes, and thinking-off metadata.
#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ParserCase {
    pub name: String,
    pub parser: ParserSpec,
    pub error: bool,
    pub none: bool,
    pub supports_tools: Option<bool>,
    pub markers: Option<Markers<Vec<String>>>,
    pub starts_thinking: Vec<(String, bool)>,
    pub call_prefix: Vec<PrefixCheck>,
    pub thinking_off: Vec<ThinkingOffCheck>,
}

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PrefixCheck {
    pub name: Option<String>,
    pub want: Option<String>,
    pub absent: bool,
    pub non_empty: bool,
    pub roundtrip_suffix: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ThinkingOffCheck {
    pub tools: bool,
    #[serde(default)]
    pub want: Option<(String, Option<u32>)>,
}

/// Checks `choose_effort` precedence.
#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ChooseEffortCase {
    pub name: String,
    pub think: Option<bool>,
    pub effort: Option<String>,
    pub fallback: Option<String>,
    pub want_think: Option<bool>,
    pub want_effort: Option<String>,
}

/// Checks `Chat::check_effort` validation.
#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CheckEffortCase {
    pub name: String,
    pub template: Option<String>,
    pub template_ref: Option<String>,
    pub hf_fixture: Option<String>,
    pub efforts: Vec<(String, bool)>,
}
