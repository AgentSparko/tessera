//! Checks which built-in reply format each chat template picks.

use std::collections::BTreeSet;
use std::path::Path;
use tessera_chat::{FORMATS, ResponseParser, Template, ToolBody, ToolGrammar, pick_format as pick};
use tessera_chat_formats as _;
use tessera_chat_kimi as _;

#[test]
fn picks_builtin_format() {
    let ws = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
    let hf_cases = [
        ("deepseek", Some("deepseek"), false),
        ("gemma4", Some("gemma4"), true),
        ("glm53", Some("glm53"), true),
        ("granite", Some("granite"), false),
        ("hy4", Some("hy4"), true),
        ("inkling2", Some("inkling2"), true),
        ("qwen3", Some("qwen3"), false),
        ("qwen35", Some("qwen35"), true),
        ("smollm2", None, false),
    ];
    let mut tested = BTreeSet::new();
    for (fixture, want, parts) in hf_cases {
        let dir = ws.join("fixtures/hf").join(fixture);
        let chat = Template::load(&dir).unwrap().unwrap();
        let got = pick(&chat).unwrap().map(|(name, _)| name);
        assert_eq!(got, want, "fixture {fixture}");
        for role in ["system", "user", "assistant", "tool"] {
            assert_eq!(chat.accepts_parts(role), parts, "{fixture}/{role}");
        }
        if let Some(name) = want {
            tested.insert(name);
        }
    }
    for (source, want) in [
        ("{{ '<tool_call>[' }}", Some("smollm2")),
        (
            "{{ '<|open|>call tool=\"<|open|>argument key=\"' }}",
            Some("kimi_k31"),
        ),
        (
            "{{ '<｜DSML｜ calls>\\n<｜DSML｜ invoke name=\\\"$TOOL_NAME\\\">' }}",
            Some("deepseek_v41"),
        ),
        ("{{ '[TOOL_CALLS]fn[ARGS]' }}", Some("mistral5")),
        (
            "{{ '<|start|>assistant to=self<|message|><atem:function_calls><atem:invoke' }}",
            Some("muse_glimmer"),
        ),
        ("no tools", None),
    ] {
        let chat = Template::new(source.into()).unwrap();
        let got = pick(&chat).unwrap().map(|(n, _)| n);
        assert_eq!(got, want, "{source}");
        if let Some(name) = want {
            tested.insert(name);
        }
    }

    for format in FORMATS.iter() {
        let stem = format.name;
        assert!(
            tested.contains(stem),
            "format {stem} missing from pick test"
        );
    }
}

#[test]
fn builtin_tool_grammars() {
    use ToolBody::*;
    let parse = |s: &str| {
        let p = ResponseParser::from_config(&format!(r#"{{"response_template":{s}}}"#)).unwrap();
        p.unwrap().tool_grammar()
    };
    assert!(parse(r#"{"fields":{"thinking":{"open":"<t>","close":"</t>"}}}"#).is_none());
    let txt = parse(r#"{"fields":{"tool_calls":{"open":"<c>","close":"</c>","content":"text"}}}"#);
    assert_eq!(txt.unwrap().body, Text);
    let mut got = Vec::new();
    for f in FORMATS.iter() {
        let g: ToolGrammar = parse(f.json).unwrap();
        let body = match g.body {
            JsonObject => "obj".into(),
            JsonWrapped {
                name_key: n,
                args_key: a,
            } => format!("w:{n}/{a}"),
            JsonCustom {
                unquoted_keys: u,
                string_delims: d,
            } => format!("c:{u}:{d:?}"),
            Tags {
                pattern: p,
                xtml_attrs: x,
                json_tag: j,
            } => format!(
                "t:{x}:{j:?}:{}:{}",
                p.contains("(?P<key>"),
                p.contains("(?P<value>")
            ),
            Atem => "atem".into(),
            Text => "text".into(),
        };
        let (o, op, cl, pf) = (g.outer, g.open, g.close, g.call_prefix);
        got.push(format!("{}|{o:?}|{op:?}|{cl:?}|{pf:?}|{body}", f.name));
    }
    got.sort_by(|a, b| a.split('|').next().cmp(&b.split('|').next()));
    let want = [
        r#"deepseek|Some(["<｜tool▁calls▁begin｜>", "<｜tool▁calls▁end｜>"])|["<｜tool▁call▁begin｜>"]|["```<｜tool▁call▁end｜>", "<｜tool▁call▁end｜>"]|Some("<｜tool▁call▁begin｜>function<｜tool▁sep｜>{name}\n")|obj"#,
        r#"deepseek_v41|Some(["<｜DSML｜ calls>", "</｜DSML｜ calls>"])|["<｜DSML｜ invoke"]|["</｜DSML｜ invoke>"]|Some("\n<｜DSML｜ invoke name=\"{name}\">\n")|t:false:None:true:true"#,
        r#"gemma4|None|["<|tool_call>call:"]|["<tool_call|>"]|None|c:true:[["<|\"|>", "<|\"|>"]]"#,
        r#"glm53|None|["<tool_call>"]|["</tool_call>"]|None|t:false:None:true:true"#,
        r#"granite|None|["<|tool_call|>", "<tool_call>"]|[]|None|w:name/arguments"#,
        r#"hy4|Some(["<tool_calls:opensource>", "</tool_calls:opensource>"])|["<tool_call:opensource>"]|["</tool_call:opensource>"]|Some("<tool_call:opensource>{name}")|t:false:None:true:true"#,
        r#"inkling2|None|["<|content_invoke_tool_json|>"]|["<|end_message|>"]|None|w:name/args"#,
        r#"kimi_k31|Some(["<|open|>tools<|sep|>", "<|close|>tools<|sep|>"])|["<|open|>call tool=\""]|["<|close|>call<|sep|>"]|Some("<|open|>call tool=\"{name}\" index=\"1\"<|sep|>")|t:true:Some(["<|open|>json type=\"object\"<|sep|>", "<|close|>json<|sep|>"]):true:true"#,
        r#"mistral5|None|["[TOOL_CALLS]"]|[]|Some("[TOOL_CALLS]{name}[ARGS]")|obj"#,
        r#"muse_glimmer|None|["<atem:function_calls>"]|["</atem:function_calls>"]|None|atem"#,
        r#"qwen3|None|["<tool_call>\n"]|["</tool_call>"]|None|w:name/arguments"#,
        r#"qwen35|None|["<tool_call>"]|["</tool_call>"]|Some("<tool_call>\n<function={name}>")|t:false:None:true:true"#,
        r#"smollm2|None|["<tool_call>"]|["</tool_call>"]|None|w:name/arguments"#,
    ];
    assert_eq!(got, want);
}
