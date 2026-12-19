//! Runs JSON chat cases and collects all failures.

pub mod fixtures;
pub mod spec;

use serde_json::{Value, json};
use spec::{
    Case, CaseFile, CheckEffortCase, ChooseEffortCase, ParseCase, ParseWant, ParserCase,
    ParserSpec, PrefixCheck, RenderCase, SplitMode, WantCall,
};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Debug;
use std::path::Path;
use std::sync::Arc;
use tessera_chat::{
    Chat, Message, RenderOptions, ResponseEvent, ResponseParser, Template, ToolCall, choose_effort,
};

struct FileCtx<'a> {
    root: &'a Path,
    file: &'a CaseFile,
    used_templates: BTreeSet<String>,
    used_parsers: BTreeSet<String>,
}

/// Runs every `*.json` file in `dir`.
pub fn check_dir(root: &Path, dir: &Path) {
    let mut paths = Vec::new();
    for item in std::fs::read_dir(dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display())) {
        let path = item.expect("a directory entry").path();
        if path.extension().is_some_and(|x| x == "json") {
            paths.push(path);
        }
    }
    paths.sort();
    assert!(!paths.is_empty(), "{} has no JSON cases", dir.display());
    let (mut seen, mut failed) = (BTreeSet::new(), Vec::new());
    for path in paths {
        let label = path.file_name().unwrap().to_string_lossy().into_owned();
        let text = std::fs::read_to_string(&path).expect("a readable case file");
        let parsed: CaseFile =
            serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        for pair in parsed.cases.windows(2) {
            let (a, b) = (pair[0].name(), pair[1].name());
            assert!(a < b, "{label}: case {b} must sort after {a}");
        }
        let mut ctx = FileCtx {
            root,
            file: &parsed,
            used_templates: BTreeSet::new(),
            used_parsers: BTreeSet::new(),
        };
        for case in &parsed.cases {
            let name = case.name();
            assert!(!name.is_empty(), "{label}: empty case name");
            assert!(seen.insert(name.to_string()), "{label}: case {name} twice");
            if let Err(e) = run_case(&mut ctx, case) {
                failed.push(format!("{label}: {name}: {e}"));
            }
        }
        for key in parsed.templates.keys() {
            if !ctx.used_templates.contains(key) {
                failed.push(format!("{label}: unused template {key}"));
            }
        }
        for key in parsed.parsers.keys() {
            if !ctx.used_parsers.contains(key) {
                failed.push(format!("{label}: unused parser {key}"));
            }
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

fn check_eq<T: PartialEq + Debug>(got: &T, want: &T, what: &str) -> Result<(), String> {
    if got != want {
        return Err(format!("{what}: got {got:?}, want {want:?}"));
    }
    Ok(())
}

fn run_case(ctx: &mut FileCtx<'_>, case: &Case) -> Result<(), String> {
    match case {
        Case::Render(c) => run_render(ctx, c),
        Case::Parse(c) => run_parse(ctx, c),
        Case::Parser(c) => run_parser(ctx, c),
        Case::ChooseEffort(c) => run_choose(c),
        Case::CheckEffort(c) => run_check_effort(ctx, c),
    }
}

fn resolve_template(
    ctx: &mut FileCtx<'_>,
    inline: Option<&str>,
    name: Option<&str>,
) -> Result<String, String> {
    match (inline, name) {
        (Some(s), None) => Ok(s.to_string()),
        (None, Some(k)) => {
            ctx.used_templates.insert(k.to_string());
            ctx.file
                .templates
                .get(k)
                .cloned()
                .ok_or_else(|| format!("unknown template_ref {k}"))
        }
        _ => Err("need exactly one template source".into()),
    }
}

fn render_once(
    ctx: &mut FileCtx<'_>,
    case: &RenderCase,
) -> Result<(Chat, String, Option<Vec<usize>>), String> {
    let n = usize::from(case.template.is_some())
        + usize::from(case.template_ref.is_some())
        + usize::from(case.hf_fixture.is_some());
    if n != 1 {
        return Err("set exactly one of template, template_ref, hf_fixture".into());
    }
    let chat = if let Some(name) = &case.hf_fixture {
        load_hf_chat(ctx.root, name)?
    } else {
        let src = resolve_template(ctx, case.template.as_deref(), case.template_ref.as_deref())?;
        let mut tmpl = match &case.clock {
            Some(ts) => {
                let fixed: jiff::Zoned = ts.parse().map_err(|e| format!("clock: {e}"))?;
                Template::with_clock(src, Arc::new(move || fixed.clone()))
            }
            None => Template::new(src),
        }
        .map_err(|e| e.to_string())?;
        if case.bos_token.is_some() || case.eos_token.is_some() {
            tmpl = tmpl.with_tokens(case.bos_token.clone(), case.eos_token.clone());
        }
        if case.builtin_parser {
            Chat::with_parser(Some(tmpl), None).map_err(|e| e.to_string())?
        } else {
            Chat {
                template: Some(tmpl),
                response: None,
            }
        }
    };
    let tmpl = chat.template.as_ref().ok_or("missing template")?;
    let opts = RenderOptions {
        think: case.think,
        clear_thinking: case.clear_thinking,
        reasoning_effort: case.reasoning_effort.as_deref(),
        tools: &case.tools,
    };
    let (out, order) = match &case.multimodal {
        Some(mm) => {
            let (t, o) = tmpl
                .render_multimodal(&case.messages, &opts, &mm.mark, &mm.wrap)
                .map_err(|e| e.to_string())?;
            (t, Some(o))
        }
        None => (
            tmpl.render_options(&case.messages, &opts)
                .map_err(|e| e.to_string())?,
            None,
        ),
    };
    Ok((chat, out, order))
}

fn run_render(ctx: &mut FileCtx<'_>, case: &RenderCase) -> Result<(), String> {
    let want = &case.want;
    if want.error {
        if want.text.is_some()
            || want.text_file.is_some()
            || want.order.is_some()
            || want.starts_thinking.is_some()
        {
            return Err("error case must not set text, order, or starts_thinking".into());
        }
        return match render_once(ctx, case) {
            Ok((_, out, _)) => Err(format!("expected error, rendered {out:?}")),
            Err(_) => Ok(()),
        };
    }
    let (chat, out, order) = render_once(ctx, case)?;
    let expected = match (&want.text, &want.text_file) {
        (Some(t), None) => t.clone(),
        (None, Some(f)) => read_file(ctx.root, "tests", f)?,
        _ => return Err("need exactly one of want.text or want.text_file".into()),
    };
    check_eq(&out, &expected, "text")?;
    if let Some(want_ord) = &want.order {
        check_eq(&order.as_ref(), &Some(want_ord), "order")?;
    }
    if let Some(want_think) = want.starts_thinking {
        let p = chat
            .response
            .as_ref()
            .ok_or("starts_thinking needs a parser")?;
        check_eq(&p.starts_thinking(&out), &want_think, "starts_thinking")?;
    }
    Ok(())
}

fn build_parser(
    ctx: &mut FileCtx<'_>,
    spec: &ParserSpec,
) -> Result<Option<ResponseParser>, String> {
    match spec {
        ParserSpec::Missing => Err("missing parser".into()),
        ParserSpec::Ref(name) => {
            ctx.used_parsers.insert(name.clone());
            let val = ctx
                .file
                .parsers
                .get(name)
                .ok_or_else(|| format!("unknown parser ref {name}"))?;
            compile_value(val)
        }
        ParserSpec::Format(name) => compile_value(&read_format(ctx.root, name)?),
        ParserSpec::FormatPatch { format, set } => {
            let mut val = read_format(ctx.root, format)?;
            apply_sets(&mut val, set)?;
            compile_value(&val)
        }
        ParserSpec::BuiltinFor(src) => {
            let tmpl = Template::new(src.clone()).map_err(|e| e.to_string())?;
            ResponseParser::builtin(&tmpl).map_err(|e| e.to_string())
        }
        ParserSpec::Inline(val) => compile_value(val),
        ParserSpec::Hf {
            name,
            replace,
            set,
            inherit,
        } => {
            let dir = ctx.root.join("../../../fixtures/hf").join(name);
            let mut text = std::fs::read_to_string(dir.join("tokenizer_config.json"))
                .map_err(|e| format!("{name}: {e}"))?;
            if let Some([from, to]) = replace {
                text = text.replace(from, to);
            }
            let mut cfg: Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
            apply_sets(&mut cfg, set)?;
            let raw = cfg.to_string();
            if *inherit {
                Ok(Chat::from_config(&dir, &raw)
                    .map_err(|e| e.to_string())?
                    .response)
            } else {
                ResponseParser::from_config(&raw).map_err(|e| e.to_string())
            }
        }
        ParserSpec::XmlTool {
            close_pattern,
            tag_pattern,
        } => compile_value(&json!({
            "fields": {"tool_calls": {
                "open_pattern": r"<tool_call>\s*<function=(?P<name>[^>\n]+)>",
                "close_pattern": close_pattern,
                "content": "xml-inline",
                "content_args": {"tag_pattern": tag_pattern},
                "transform": {"type": "function", "function": {"name": "{name}", "arguments": "{content}"}},
            }}
        })),
    }
}

fn compile_value(val: &Value) -> Result<Option<ResponseParser>, String> {
    ResponseParser::from_config(&json!({"response_template": val}).to_string())
        .map_err(|e| e.to_string())
}

fn run_parse(ctx: &mut FileCtx<'_>, case: &ParseCase) -> Result<(), String> {
    let full = match (&case.raw, &case.chunks) {
        (Some(raw), None) => raw.clone(),
        (None, Some(chunks)) => chunks.concat(),
        _ => return Err("set exactly one of raw or chunks".into()),
    };
    let mut specs = vec![&case.parser];
    specs.extend(&case.also_parsers);
    for (idx, spec) in specs.into_iter().enumerate() {
        let mut parser = build_parser(ctx, spec)?.ok_or("parser built None")?;
        if !case.tools.is_empty() {
            parser = parser.with_tools(&case.tools);
        }
        parse_one(&parser, case, &full).map_err(|e| format!("parser[{idx}]: {e}"))?;
    }
    Ok(())
}

fn parse_one(parser: &ResponseParser, case: &ParseCase, full: &str) -> Result<(), String> {
    let tools = !case.no_tools;
    if case.truncated || case.no_finish {
        let pieces: Vec<&str> = match &case.chunks {
            Some(parts) => parts.iter().map(String::as_str).collect(),
            None => vec![full],
        };
        return run_stream(parser, &pieces, case, false, "stream");
    }
    let parsed = match case.stopped {
        Some(stopped) => parser.parse_finished(full, tools, case.in_thinking, stopped),
        None => parser.parse(full, tools, case.in_thinking),
    };
    check_parts(
        &parsed.commentary,
        &parsed.reasoning,
        &parsed.content,
        &calls_of(&parsed.tool_calls),
        &case.want,
        "parse",
    )?;
    if let Some(sub) = &case.want.inline_contains {
        let turn = Message {
            role: "assistant".into(),
            tool_calls: Some(parsed.tool_calls),
            ..Default::default()
        };
        let inlined = parser.inline_calls(&[turn]);
        let text = inlined[0]
            .content
            .as_deref()
            .ok_or("inline_calls missing content")?;
        if !text.contains(sub) {
            return Err(format!("inlined {text:?} missing {sub:?}"));
        }
        let round = parser.parse(text, tools, false);
        check_eq(
            &calls_of(&round.tool_calls),
            &case.want.tool_calls,
            "inline",
        )?;
    }
    if let Some(chunks) = &case.chunks {
        let pieces: Vec<&str> = chunks.iter().map(String::as_str).collect();
        run_stream(parser, &pieces, case, true, "chunks")?;
    }
    if let Some(step) = case.chunk_bytes {
        let mut pieces = Vec::new();
        for ch in full.as_bytes().chunks(step) {
            pieces.push(std::str::from_utf8(ch).map_err(|e| e.to_string())?);
        }
        run_stream(parser, &pieces, case, false, "chunk_bytes")?;
    }
    if matches!(case.splits, SplitMode::All | SplitMode::AllAndChars) {
        let mut cuts: Vec<usize> = full.char_indices().map(|(i, _)| i).collect();
        cuts.push(full.len());
        for cut in cuts {
            run_stream(
                parser,
                &[&full[..cut], &full[cut..]],
                case,
                false,
                &format!("split {cut}"),
            )?;
        }
    }
    if matches!(case.splits, SplitMode::Chars | SplitMode::AllAndChars) {
        let chars: Vec<String> = full.chars().map(String::from).collect();
        let pieces: Vec<&str> = chars.iter().map(String::as_str).collect();
        run_stream(parser, &pieces, case, false, "chars")?;
    }
    Ok(())
}

fn run_stream(
    parser: &ResponseParser,
    pieces: &[&str],
    case: &ParseCase,
    track: bool,
    tag: &str,
) -> Result<(), String> {
    let mut stream = parser.stream(!case.no_tools, case.in_thinking);
    let (mut events, mut started_at, mut early) = (Vec::new(), None, 0usize);
    let limit = case.want.early_args.as_ref().map(|e| e.by_chunk);
    for (i, piece) in pieces.iter().enumerate() {
        let before = events.len();
        stream.push(piece, &mut events);
        if track {
            if started_at.is_none()
                && events[before..]
                    .iter()
                    .any(|e| matches!(e, ResponseEvent::ToolCallStart { .. }))
            {
                started_at = Some(i);
            }
            if limit.is_some_and(|max| i <= max) {
                for ev in &events[before..] {
                    if matches!(ev, ResponseEvent::ToolCallArgs(_)) {
                        early += 1;
                    }
                }
            }
        }
    }
    if track && case.want.before_finish_empty && !events.is_empty() {
        return Err(format!("expected empty before finish, got {events:?}"));
    }
    if !case.no_finish {
        stream.finish_with(case.stopped == Some(true), &mut events);
    }
    if case.truncated {
        let started = events
            .iter()
            .any(|e| matches!(e, ResponseEvent::ToolCallStart { .. }));
        if !started || events.last() != Some(&ResponseEvent::ToolCallEnd) {
            return Err(format!("bad truncated events: {events:?}"));
        }
        return Ok(());
    }
    if track {
        if let Some(want_at) = case.want.started_at {
            check_eq(&started_at, &Some(want_at), "started_at")?;
        }
        if let Some(ea) = &case.want.early_args
            && early < ea.min
        {
            return Err(format!(
                "early_args {early} <= {}, want >= {} ({events:?})",
                ea.by_chunk, ea.min
            ));
        }
        if let Some(toks) = case.want.reasoning_tokens {
            check_eq(&stream.reasoning_tokens(), &toks, "reasoning_tokens")?;
        }
        if let Some(want_ev) = &case.want.events {
            let mut got = Vec::with_capacity(events.len());
            for ev in &events {
                got.push(match ev {
                    ResponseEvent::Content(s) => ["content".into(), s.clone()],
                    ResponseEvent::Commentary(s) => ["commentary".into(), s.clone()],
                    ResponseEvent::Reasoning(s) => ["reasoning".into(), s.clone()],
                    ResponseEvent::ToolCallArgs(s) => ["tool_call_args".into(), s.clone()],
                    ResponseEvent::ToolCallStart { name, .. } => {
                        ["tool_call_start".into(), name.clone()]
                    }
                    ResponseEvent::ToolCallEnd => ["tool_call_end".into(), String::new()],
                    ResponseEvent::ToolCall(tc) => ["tool_call".into(), tc.function.name.clone()],
                });
            }
            check_eq(&got, want_ev, "events")?;
        }
    }
    let mut commentary = String::new();
    let (mut reasoning, mut content, mut calls, mut open) = (
        String::new(),
        String::new(),
        Vec::new(),
        None::<(String, String)>,
    );
    for ev in &events {
        match ev {
            ResponseEvent::Reasoning(s) => reasoning.push_str(s),
            ResponseEvent::Content(s) => content.push_str(s),
            ResponseEvent::Commentary(s) => commentary.push_str(s),
            ResponseEvent::ToolCall(tc) => calls.push(WantCall {
                name: tc.function.name.clone(),
                arguments: tc.function.arguments.clone(),
            }),
            ResponseEvent::ToolCallStart { name, .. } => open = Some((name.clone(), String::new())),
            ResponseEvent::ToolCallArgs(frag) => {
                if let Some((_, raw)) = &mut open {
                    raw.push_str(frag);
                }
            }
            ResponseEvent::ToolCallEnd => {
                if let Some((name, raw)) = open.take() {
                    let arguments: Value = serde_json::from_str(&raw)
                        .map_err(|e| format!("{tag}: invalid tool args {raw:?}: {e}"))?;
                    calls.push(WantCall { name, arguments });
                }
            }
        }
    }
    check_parts(&commentary, &reasoning, &content, &calls, &case.want, tag)
}

fn check_parts(
    commentary: &str,
    reasoning: &str,
    content: &str,
    calls: &[WantCall],
    want: &ParseWant,
    tag: &str,
) -> Result<(), String> {
    check_eq(
        &reasoning,
        &want.reasoning.as_str(),
        &format!("{tag} reasoning"),
    )?;
    check_eq(
        &commentary,
        &want.commentary.as_str(),
        &format!("{tag} commentary"),
    )?;
    check_eq(&content, &want.content.as_str(), &format!("{tag} content"))?;
    check_eq(&calls, &want.tool_calls.as_slice(), &format!("{tag} calls"))
}

fn calls_of(calls: &[ToolCall]) -> Vec<WantCall> {
    calls
        .iter()
        .map(|tc| WantCall {
            name: tc.function.name.clone(),
            arguments: tc.function.arguments.clone(),
        })
        .collect()
}

fn run_parser(ctx: &mut FileCtx<'_>, case: &ParserCase) -> Result<(), String> {
    if case.error {
        return match build_parser(ctx, &case.parser) {
            Ok(_) => Err("expected parser error, got Ok".into()),
            Err(_) => Ok(()),
        };
    }
    let maybe = build_parser(ctx, &case.parser)?;
    if case.none {
        return match maybe {
            None => Ok(()),
            Some(_) => Err("wanted None parser, got Some".into()),
        };
    }
    let parser = maybe.ok_or("parser built None")?;
    let checked = case.supports_tools.is_some()
        || case.markers.is_some()
        || !case.starts_thinking.is_empty()
        || !case.call_prefix.is_empty()
        || !case.thinking_off.is_empty();
    if !checked {
        return Err("parser case has no assertions".into());
    }
    if let Some(want) = case.supports_tools {
        check_eq(&parser.supports_tools(), &want, "supports_tools")?;
    }
    if let Some(want) = &case.markers {
        let m = parser.markers();
        let owned = |v: Vec<&str>| v.into_iter().map(str::to_string).collect();
        let got = tessera_chat::Markers {
            think_open: owned(m.think_open),
            think_close: owned(m.think_close),
            call_open: owned(m.call_open),
            call_close: owned(m.call_close),
        };
        check_eq(&got, want, "markers")?;
    }
    for (prompt, want) in &case.starts_thinking {
        check_eq(
            &parser.starts_thinking(prompt),
            want,
            &format!("starts_thinking({prompt:?})"),
        )?;
    }
    for check in &case.call_prefix {
        check_prefix(&parser, check)?;
    }
    for check in &case.thinking_off {
        let want = check.want.as_ref().map(|(t, b)| (t.as_str(), *b));
        check_eq(
            &parser.thinking_off(check.tools),
            &want,
            &format!("thinking_off({})", check.tools),
        )?;
    }
    Ok(())
}

fn check_prefix(parser: &ResponseParser, check: &PrefixCheck) -> Result<(), String> {
    let any =
        check.absent || check.non_empty || check.want.is_some() || check.roundtrip_suffix.is_some();
    if !any {
        return Err("empty call_prefix check".into());
    }
    let got = parser.call_prefix(check.name.as_deref());
    if check.absent {
        return check_eq(&got, &None, "call_prefix");
    }
    let prefix = got.ok_or_else(|| format!("missing call_prefix({:?})", check.name))?;
    if check.non_empty && prefix.is_empty() {
        return Err("call_prefix is empty".into());
    }
    if let Some(want) = &check.want {
        check_eq(&prefix, want, "call_prefix")?;
    }
    if let Some(suffix) = &check.roundtrip_suffix {
        let expected = check
            .name
            .as_deref()
            .ok_or("roundtrip_suffix requires name")?;
        let raw = format!("{prefix}{suffix}");
        let parsed = parser.parse(&raw, true, false);
        if parsed.tool_calls.len() != 1 || parsed.tool_calls[0].function.name != expected {
            return Err(format!("roundtrip {raw:?} got {:?}", parsed.tool_calls));
        }
    }
    Ok(())
}

fn run_choose(case: &ChooseEffortCase) -> Result<(), String> {
    let got = choose_effort(case.think, case.effort.as_deref(), case.fallback.as_deref());
    check_eq(
        &got,
        &(case.want_think, case.want_effort.as_deref()),
        "choose_effort",
    )
}

fn run_check_effort(ctx: &mut FileCtx<'_>, case: &CheckEffortCase) -> Result<(), String> {
    let chat = match &case.hf_fixture {
        Some(name) => load_hf_chat(ctx.root, name)?,
        None => {
            let src =
                resolve_template(ctx, case.template.as_deref(), case.template_ref.as_deref())?;
            Chat::with_parser(Some(Template::new(src).map_err(|e| e.to_string())?), None)
                .map_err(|e| e.to_string())?
        }
    };
    for (effort, want_ok) in &case.efforts {
        check_eq(
            &chat.check_effort(effort).is_ok(),
            want_ok,
            &format!("check_effort({effort:?})"),
        )?;
    }
    Ok(())
}

fn load_hf_chat(root: &Path, name: &str) -> Result<Chat, String> {
    let dir = root.join("../../../fixtures/hf").join(name);
    let text = std::fs::read_to_string(dir.join("tokenizer_config.json"))
        .map_err(|e| format!("{name}: {e}"))?;
    Chat::from_config(&dir, &text).map_err(|e| e.to_string())
}

fn read_file(root: &Path, dir: &str, name: &str) -> Result<String, String> {
    let path = root.join(dir).join(name);
    std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))
}

fn read_format(root: &Path, name: &str) -> Result<Value, String> {
    let text = read_file(root, "../formats", &format!("{name}.json"))?;
    serde_json::from_str(&text).map_err(|e| format!("{name}.json: {e}"))
}

fn apply_sets(root: &mut Value, set: &BTreeMap<String, Value>) -> Result<(), String> {
    for (path, value) in set {
        let parts: Vec<&str> = path.split('.').collect();
        let (last, parents) = parts.split_last().ok_or("empty key path")?;
        let mut cur = &mut *root;
        for seg in parents {
            cur = cur
                .get_mut(*seg)
                .ok_or_else(|| format!("missing key {seg} in {path}"))?;
        }
        cur.as_object_mut()
            .ok_or_else(|| format!("{path}: parent is not object"))?
            .insert((*last).to_string(), value.clone());
    }
    Ok(())
}
