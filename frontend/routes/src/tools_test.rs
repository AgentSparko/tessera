use crate::mocks::{MockGenerator, json, loaded_with};
use serde_json::json;
use std::sync::Arc;
#[test]
fn chat_string_tool_args() {
    let cfg = format!(
        r#"{{"response_template": {}}}"#,
        include_str!("../../chat/formats/glm53.json")
    );
    let parser = tessera_chat::ResponseParser::from_config(&cfg)
        .unwrap()
        .unwrap();
    let mock = Arc::new(MockGenerator::saying(&[
        "<tool_call>write_file<arg_key>content</arg_key><arg_value>84",
        "43</arg_value><arg_key>append</arg_key><arg_value>True</arg_value></tool_call>",
    ]));
    let slot = loaded_with(&mock, true, Some(parser));
    let body = json!({
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [{"type": "function", "function": {"name": "write_file", "parameters": {"properties": {"content": {"type": "string"}, "append": {"type": "boolean"}}}}}],
    });
    let (status, got) = json(&slot, "/v1/chat/completions", Some(body));
    assert_eq!(status, 200);
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(
            got["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]
                .as_str()
                .unwrap()
        )
        .unwrap(),
        json!({"content": "8443", "append": true})
    );
}
