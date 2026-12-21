use crate::mocks::{MockGenerator, json, loaded_with};
use serde_json::json;
use std::sync::Arc;
use tessera_chat::ResponseParser;

fn parser(format: &str) -> Option<ResponseParser> {
    let cfg = format!(r#"{{"response_template": {format}}}"#);
    ResponseParser::from_config(&cfg).unwrap()
}

#[test]
fn chat_string_tool_args() {
    let parser = parser(include_str!("../../chat/formats/glm53.json"));
    let mock = Arc::new(MockGenerator::saying(&[
        "<tool_call>write_file<arg_key>content</arg_key><arg_value>84",
        "43</arg_value><arg_key>append</arg_key><arg_value>True</arg_value></tool_call>",
    ]));
    let slot = loaded_with(&mock, true, parser);
    let body = json!({
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [{"type": "function", "function": {"name": "write_file", "parameters": {"properties": {"content": {"type": "string"}, "append": {"type": "boolean"}}}}}],
    });
    let (status, got) = json(&slot, "/v1/chat/completions", Some(body));
    assert_eq!(status, 200);
    let call = &got["choices"][0]["message"]["tool_calls"][0];
    let args = call["function"]["arguments"].as_str().unwrap();
    let actual: serde_json::Value = serde_json::from_str(args).unwrap();
    assert_eq!(actual, json!({"content": "8443", "append": true}));
}

#[test]
fn atem_stop() {
    use crate::mocks::{events, stream};
    use tessera_tasks::api::Finish;
    let body = json!({"messages":[{"role":"user","content":"hi"}],
        "tools":[{"type":"function","function":{"name":"ping"}}]});
    for finish in [Finish::Stop, Finish::Length] {
        let mut mock = MockGenerator::saying(&[
            " to=ping<|message|><atem:function_calls>",
            "<atem:invoke name=\"ping\"></atem:invoke></atem:function_calls>",
        ]);
        mock.finish = Some(finish);
        let parser = parser(include_str!("../../chat/formats/muse_glimmer.json"));
        let slot = loaded_with(&Arc::new(mock), true, parser);
        let (status, sse) = stream(&slot, "/v1/chat/completions", body.clone());
        assert_eq!(status, 200);
        let called = |v: &serde_json::Value| v["choices"][0]["delta"]["tool_calls"].is_array();
        assert_eq!(events(&sse).iter().any(called), finish == Finish::Stop);
    }
}

#[test]
fn strict_tool_plumbing() {
    use tessera_tasks::api::ToolSpec;
    let schema = json!({"type": "object", "properties": {"q": {"type": "string"}}});
    let want = vec![ToolSpec {
        name: "ping".into(),
        parameters: Some(schema.clone()),
        strict: true,
    }];
    let parser = parser(include_str!("../../chat/formats/glm53.json"));
    let mock = Arc::new(MockGenerator::saying(&["ok"]));
    let slot = loaded_with(&mock, true, parser);
    let cases = [
        (
            "/v1/chat/completions",
            json!({
                "messages": [{"role": "user", "content": "a"}],
                "parallel_tool_calls": false,
                "tools": [{"type": "function", "function": {"name": "ping", "parameters": schema, "strict": true}}],
            }),
            false,
        ),
        (
            "/v1/responses",
            json!({
                "model": "m",
                "input": "a",
                "parallel_tool_calls": false,
                "tools": [{"type": "function", "name": "ping", "parameters": schema, "strict": true}],
            }),
            false,
        ),
        (
            "/v1/messages",
            json!({
                "model": "m",
                "max_tokens": 2,
                "messages": [{"role": "user", "content": "a"}],
                "tool_choice": {"type": "auto", "disable_parallel_tool_use": true},
                "tools": [{"name": "ping", "input_schema": schema, "strict": true}],
            }),
            false,
        ),
    ];
    for (path, body, parallel) in cases {
        let (status, got) = json(&slot, path, Some(body));
        assert_eq!(status, 200, "{path}: {got}");
        let params = mock.took();
        assert_eq!((&params.tools, params.parallel_tool_calls), (&want, parallel), "{path}");
        if path == "/v1/responses" {
            assert_eq!(got["tools"][0]["strict"], true);
        }
    }
}
