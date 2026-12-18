//! Checks Tekken v15 detection, rendering, and reply parsing.

use crate::mistral5::Mistral5;
use serde_json::{from_str, json};
use std::fs;
use tessera_chat::{Chat, Message, RenderOptions, Renderer, Signs};
use tessera_testkit::Scratch;

fn mk(tag: &str, ver: &str) -> Scratch {
    let d = Scratch::new(&format!("m5-{tag}"));
    let toks = r#"[{"token_str":"[INST]"},{"token_str":"[/INST]"},{"token_str":"[THINK]"},{"token_str":"[MODEL_SETTINGS]"}]"#;
    let body = format!(r#"{{"config":{{"version":"{ver}"}},"special_tokens":{toks}}}"#);
    fs::write(d.join("tekken.json"), body).unwrap();
    d
}

#[test]
fn mistral5_v15_chat() {
    let (v15, v7) = (mk("v15", "v15"), mk("v7", "v7"));
    let mut s = Signs {
        dir: &v15,
        added: None,
        auto_map: None,
        class: None,
    };
    assert!(Mistral5.detect(&s));
    s.dir = &v7;
    assert!(!Mistral5.detect(&s));
    let j = r#"[{"role":"system","content":"Sys"},{"role":"user","parts":[{"type":"image_url"},{"type":"text","text":"Hi"}]},{"role":"assistant","reasoning":"Ok","tool_calls":[{"function":{"name":"f","arguments":{"a":1}}}]},{"role":"tool","content":"2"}]"#;
    let msgs: Vec<Message> = from_str(j).unwrap();
    let tools = [json!({"type": "function"})];
    let opts = RenderOptions {
        reasoning_effort: Some("low"),
        tools: &tools,
        ..Default::default()
    };
    let out = Mistral5.render(&msgs, &opts, None).unwrap();
    assert!(out.starts_with("<s>[SYSTEM_PROMPT]Sys[/SYSTEM_PROMPT][AVAILABLE_TOOLS]"));
    assert!(out.contains(r#""reasoning_effort": "low""#) && out.contains("[INST][IMG]Hi[/INST]"));
    assert!(out.ends_with(
        r#"[THINK]Ok[/THINK][TOOL_CALLS]f[ARGS]{"a": 1}</s>[TOOL_RESULTS]2[/TOOL_RESULTS]"#
    ));
    assert_eq!(Mistral5.image_order(&msgs), vec![0]);

    let mut chat = Chat::from_config(&v15, "{}").unwrap();
    let controls = vec!["<s>".into(), "[INST]".into()];
    assert!(chat.template.as_mut().unwrap().mark_data(&controls));
    let raw = r#"[THINK]T[/THINK][TOOL_CALLS]f[ARGS]{"a":1}[TOOL_CALLS]g[ARGS]{"b":2}</s>"#;
    let p = chat.response.unwrap().parse(raw, true, false);
    assert!(p.reasoning == "T" && p.content.is_empty() && p.tool_calls.len() == 2);
    assert_eq!(p.tool_calls[1].function.name, "g");
}
