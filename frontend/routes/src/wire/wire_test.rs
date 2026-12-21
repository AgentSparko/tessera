use crate::fixtures::tags_parser;
use crate::mocks::{
    MockGenerator, MockTokens, json, loaded, loaded_as, loaded_with, refused, stream,
};
use crate::wire::{ResponseFormat, parse_args};
use serde_json::json;
use std::sync::Arc;
use tessera_tasks::api::{Format, Tokens};
#[test]
fn formats_parse() {
    let schema = json!({"type": "object"});
    let named = json!({"name": "n", "strict": true, "schema": schema});
    let cases = [
        (json!({"type": "text"}), None),
        (json!({"type": "json_object"}), Some(Format::Object)),
        (
            json!({"type": "json_schema", "json_schema": named}),
            Some(Format::Schema(schema.clone())),
        ),
    ];
    for (given, want) in cases {
        let parsed: ResponseFormat = serde_json::from_value(given).unwrap();
        assert_eq!(parsed.format(), want);
    }
}
#[test]
fn bad_schemas_refused() {
    let slot = loaded(&Arc::new(MockGenerator::default()), false);
    let format = json!({"type": "json_schema", "json_schema": {"schema": true}});
    let body = json!({"prompt": "a", "response_format": format});
    refused(&slot, "/v1/completions", body, "response_format");
}
#[test]
fn tool_wire_checks() {
    let slot = loaded(&Arc::new(MockGenerator::default()), true);
    let tool = json!({"type": "function", "function": {"name": "ping"}});
    let hi = json!([{"role": "user", "content": "hi"}]);
    let cases = [
        (json!({"messages": hi, "tools": [tool]}), "tools"),
        (
            json!({"messages": hi, "tool_choice": "required"}),
            "tool_choice",
        ),
        (
            json!({"messages": [{"role": "assistant", "tool_calls": [
                {"id": "1", "function": {"name": "ping", "arguments": "bad"}}
            ]}]}),
            "messages",
        ),
    ];
    for (body, want) in cases {
        refused(&slot, "/v1/chat/completions", body, want);
    }
    let none_body = json!({"messages": hi, "tool_choice": "none", "tools": [tool]});
    assert_eq!(json(&slot, "/v1/chat/completions", Some(none_body)).0, 200);
    let history = json!({"messages": [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": null, "reasoning": "a", "reasoning_content": "a", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "ping", "arguments": "{\"x\":1}"}}
        ]},
        {"role": "tool", "tool_call_id": "c1", "name": "ping", "content": "ok"}
    ]});
    assert_eq!(json(&slot, "/tokenize", Some(history)).0, 200);
    // `malformed_args_recover` covers each argument form.
    for (args, want) in [
        ("{\"a\":1,\"b\":", 200),
        ("{\"pattern\":\"x\",\"\",\"path\":\".\"}", 200),
        ("{\"path\":\"a\",\"end_line\":2\"}}", 200),
        ("[1,2]", 400),
    ] {
        let call = json!({"id": "c2", "type": "function", "function": {"name": "submit", "arguments": args}});
        let turns = json!([{"role": "user", "content": "hi"}, {"role": "assistant", "content": null, "tool_calls": [call]}]);
        let (status, error) = json(&slot, "/tokenize", Some(json!({"messages": turns})));
        assert_eq!(status, want, "{args}");
        assert_eq!(want == 400, error["error"]["param"] == "messages");
    }
}
#[test]
fn malformed_args_recover() {
    let cases = [
        ("{\"text\":\"cut", json!({"text": "cut"})),
        ("{\"text\":\"ok   ", json!({"text": "ok   "})),
        ("{\"text\":\"cut\\", json!({"text": "cut"})),
        ("{\"text\":\"cut\\\\", json!({"text": "cut\\"})),
        ("{\"a\":1,\"b\":", json!({"a": 1, "b": null})),
        ("{\"a\":1,\"b\":   ", json!({"a": 1, "b": null})),
        ("{\"a\":1,\"b\"", json!({"a": 1, "b": null})),
        ("{\"a\":1,\"b\"   ", json!({"a": 1, "b": null})),
        ("{\"a\":[1,2,", json!({"a": [1, 2]})),
        ("{\"a\":{\"b\":\"x", json!({"a": {"b": "x"}})),
        ("{\"a\":tru", json!({"_raw": "{\"a\":tru"})),
        (
            "{\"pattern\":\"foo\",\"\",\"path\":\".\"}",
            json!({"_raw": "{\"pattern\":\"foo\",\"\",\"path\":\".\"}"}),
        ),
        (
            "{\"path\":\"a.rs\",\"end_line\":1700\"}}",
            json!({"_raw": "{\"path\":\"a.rs\",\"end_line\":1700\"}}"}),
        ),
        ("{\"a\":1} trailing", json!({"_raw": "{\"a\":1} trailing"})),
        ("{\"a\":[1}", json!({"_raw": "{\"a\":[1}"})),
        ("{\"a\":1,}", json!({"_raw": "{\"a\":1,}"})),
    ];
    for (raw, want) in cases {
        let got = parse_args(json!(raw)).expect(raw);
        assert_eq!(got, want, "{raw}");
    }
    for invalid in ["bad", "[1,2]", "[1,2"] {
        assert!(parse_args(json!(invalid)).is_err(), "{invalid}");
    }
}
#[test]
fn clear_thinking_forwards() {
    for strict in [false, true] {
        let mock = Arc::new(MockGenerator::default());
        let slot = loaded_as(&mock, |m| {
            m.info.context = 64;
            m.strict = strict;
        });
        let msg = json!([{"role": "user", "content": "hi"}]);
        for (kwargs, want) in [
            (json!({"clear_thinking": false}), "user:hi|clear=false"),
            (json!({"preserve_thinking": true}), "user:hi|clear=false"),
            (json!({"preserve_thinking": false}), "user:hi|clear=true"),
            (
                json!({"clear_thinking": false, "preserve_thinking": true}),
                "user:hi|clear=false",
            ),
            (
                json!({"clear_thinking": true, "preserve_thinking": false}),
                "user:hi|clear=true",
            ),
        ] {
            let body = json!({"messages": msg, "chat_template_kwargs": kwargs});
            let (status, got) = json(&slot, "/tokenize", Some(body.clone()));
            assert_eq!((status, &got["count"]), (200, &json!(want.len())));
            assert_eq!(json(&slot, "/v1/chat/completions", Some(body)).0, 200);
            assert_eq!(MockTokens.decode(&mock.prompt.lock().unwrap()), want);
        }
        for bad in [
            json!({"clear_thinking": true, "preserve_thinking": true}),
            json!({"clear_thinking": false, "preserve_thinking": false}),
        ] {
            let body = json!({"messages": msg, "chat_template_kwargs": bad});
            for path in ["/tokenize", "/v1/chat/completions"] {
                refused(&slot, path, body.clone(), "chat_template_kwargs");
            }
        }
        let bad = json!({"messages": msg, "chat_template_kwargs": {"preserve_thinking": "no"}});
        assert_eq!(json(&slot, "/v1/chat/completions", Some(bad)).0, 400);
    }
}
#[test]
fn thinking_keys() {
    let mock = Arc::new(MockGenerator::default());
    let slot = loaded(&mock, true);
    let body = json!({"prompt": "a", "thinking_presence_penalty": 0.25,
        "thinking_frequency_penalty": 0.5, "think_end_boost": "start=8|0.5x,per1k=2,max=10",
        "sequence_penalty": "answer=1:1.5:8:10"});
    assert_eq!(json(&slot, "/v1/completions", Some(body)).0, 200);
    let asked = mock.took();
    let thinking = asked.thinking;
    assert!(thinking.frequency == 0.5 && thinking.boost.is_some());
    assert!(asked.sequence.answer.is_some());
    let bad = [
        ("thinking_frequency_penalty", json!(-2.5)),
        ("think_end_boost", json!(true)),
        ("think_end_boost", json!("start=1,per1k=1,max=inf")),
        ("sequence_penalty", json!(true)),
        ("sequence_penalty", json!("guard=1:1.5:8:10")),
    ];
    for (key, value) in bad {
        let body = json!({"prompt": "a", key: value});
        refused(&slot, "/v1/completions", body, key);
    }
}
#[test]
fn tool_choice_validation() {
    let slot = loaded(&Arc::new(MockGenerator::default()), true);
    let named = |name: &str| json!({"type": "function", "function": {"name": name}});
    let (tool, hi) = (named("ping"), json!([{"role": "user", "content": "hi"}]));
    let json_object = json!({"type": "json_object"});
    let bad_cases = [
        json!({"messages": hi, "tool_choice": "bogus"}),
        json!({"messages": hi, "tools": [tool], "tool_choice": named("other")}),
        json!({"messages": hi, "tools": [tool], "tool_choice": named("")}),
        json!({"messages": hi, "tools": [tool], "tool_choice": "required", "response_format": json_object}),
    ];
    for body in bad_cases {
        refused(&slot, "/v1/chat/completions", body, "tool_choice");
    }
    // Model without tool parser still rejects forced tool_choice on tools.
    let req_body = json!({"messages": hi, "tools": [tool], "tool_choice": tool});
    refused(&slot, "/v1/chat/completions", req_body, "tools");
}
#[test]
fn caps_parallel_calls() {
    let mock = Arc::new(MockGenerator::saying(&[
        "<tool_call>ping<arg_key>a</arg_key><arg_value>one</arg_value></tool_call>",
        "<tool_call>ping<arg_key>a</arg_key><arg_value>two</arg_value></tool_call>",
    ]));
    let slot = loaded_with(&mock, true, Some(tags_parser(false)));
    let tool = json!({"type": "function", "function": {"name": "ping"}});
    let body = json!({"messages": [{"role": "user", "content": "hi"}], "tools": [tool],
        "parallel_tool_calls": false});
    let (status, got) = json(&slot, "/v1/chat/completions", Some(body.clone()));
    assert_eq!(status, 200);
    let calls = got["choices"][0]["message"]["tool_calls"]
        .as_array()
        .unwrap();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0]["function"]["arguments"], "{\"a\":\"one\"}");
    let (s_status, sse) = stream(&slot, "/v1/chat/completions", body);
    assert_eq!(s_status, 200);
    assert!(sse.contains(r#"\"one\""#) && !sse.contains(r#"\"two\""#));
}
#[test]
fn openai_neutral_fields() {
    let slot = loaded(&Arc::new(MockGenerator::default()), true);
    let ok = json!({"messages": [{"role": "user", "content": "hi"}], "store": false, "metadata": {}, "service_tier": "auto", "prompt_cache_key": "session-1", "safety_identifier": "acct-1", "top_logprobs": null, "modalities": ["text"]});
    assert_eq!(json(&slot, "/v1/chat/completions", Some(ok)).0, 200);
    let hi = json!([{"role": "user", "content": "hi"}]);
    let default_tier = json!({"messages": hi, "service_tier": "default"});
    assert_eq!(
        json(&slot, "/v1/chat/completions", Some(default_tier)).0,
        200
    );
    let bad = [
        ("store", json!(true)),
        ("metadata", json!({"k": "v"})),
        ("service_tier", json!("priority")),
        ("logprobs", json!("yes")),
        ("top_logprobs", json!(5)),
        ("top_logprobs", json!(21)),
        ("modalities", json!(["text", "audio"])),
    ];
    // `top_logprobs` needs `logprobs`.
    for (flag, want) in [(true, 200), (false, 400)] {
        let body = json!({"messages": hi, "logprobs": flag, "top_logprobs": 3});
        assert_eq!(json(&slot, "/v1/chat/completions", Some(body)).0, want);
    }
    for (key, value) in bad {
        let body = json!({"messages": hi, key: value});
        refused(&slot, "/v1/chat/completions", body, key);
    }
}
#[test]
fn embeddings_mrl_and_multimodal() {
    let slot = loaded(&Arc::new(MockGenerator::default()), true);
    let mrl = json!({"input": "abc", "dimensions": 2, "encoding_format": "base64"});
    let (status, got) = json(&slot, "/v1/embeddings", Some(mrl));
    assert_eq!(status, 200);
    let raw =
        tessera_http::base64_decode_any(got["data"][0]["embedding"].as_str().unwrap()).unwrap();
    assert_eq!(raw.len(), 8);
    let ids = json!({"input": [1, 2, 3]});
    assert_eq!(json(&slot, "/v1/embeddings", Some(ids)).0, 200);
    let png_b64 = crate::base64(b"imgbytes");
    let mm = json!({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{png_b64}")}}, {"type": "text", "text": "hi"}]}], "dimensions": 3});
    let (status, got) = json(&slot, "/v1/embeddings", Some(mm));
    assert_eq!(status, 200);
    assert_eq!(got["data"][0]["embedding"].as_array().unwrap().len(), 3);
    let bad_dim = json!({"input": "a", "dimensions": 0});
    assert_eq!(json(&slot, "/v1/embeddings", Some(bad_dim)).0, 400);
    let bad_fmt = json!({"input": "a", "encoding_format": "int8"});
    assert_eq!(json(&slot, "/v1/embeddings", Some(bad_fmt)).0, 400);
}

#[test]
fn embeddings_error_codes() {
    use tessera_tasks::api::{Embed, Embedded, OverBudget, Refused};
    struct FailEmbed;
    impl Embed for FailEmbed {
        fn embed(&self, texts: &[String]) -> Result<Embedded, tessera_tasks::Error> {
            match texts[0].as_str() {
                "oom" => Err(OverBudget("over budget".into()).into()),
                "bad" => Err(Refused("too long".into(), "input").into()),
                _ => Err("kernel error".into()),
            }
        }
    }
    let slot = crate::mocks::loaded_as(&Arc::new(MockGenerator::default()), |m| {
        m.embed = Some(Arc::new(FailEmbed));
    });
    let (s, g) = json(&slot, "/v1/embeddings", Some(json!({"input": "oom"})));
    assert_eq!(s, 503);
    assert_eq!(g["error"]["type"], "ServiceUnavailableError");
    let (s, g) = json(&slot, "/v1/embeddings", Some(json!({"input": "bad"})));
    assert_eq!(s, 400);
    assert_eq!(g["error"]["param"], "input");
    let (s, g) = json(&slot, "/v1/embeddings", Some(json!({"input": "err"})));
    assert_eq!(s, 500);
    assert_eq!(g["error"]["type"], "InternalServerError");
}
