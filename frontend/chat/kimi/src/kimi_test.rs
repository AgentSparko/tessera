//! Checks Kimi K3 XTML chat rendering, marking, and response parsing.

use serde_json::{Value, json};
use std::path::Path;
use tessera_chat::{
    Chat, FunctionCall, Message, MessagePart, RenderOptions, ResponseEvent, ToolCall,
};

fn kimi_config() -> String {
    json!({
        "added_tokens_decoder": {
            "163584": {"content": "[BOS]", "special": true},
            "163585": {"content": "[EOS]", "special": true},
            "163586": {"content": "<|end_of_msg|>", "special": true},
            "163587": {"content": "<|open|>", "special": false},
            "163588": {"content": "<|close|>", "special": false},
            "163589": {"content": "<|sep|>", "special": false}
        },
        "bos_token": "[BOS]",
        "eos_token": "[EOS]",
        "tokenizer_class": "TikTokenTokenizer"
    })
    .to_string()
}

fn kimi_chat() -> Chat {
    Chat::from_config(Path::new(""), &kimi_config()).unwrap()
}

fn sample_history() -> Vec<Message> {
    let call = |id: &str, name: &str, arguments: Value| ToolCall {
        id: Some(id.into()),
        function: FunctionCall {
            name: name.into(),
            arguments,
        },
        ..ToolCall::default()
    };
    vec![
        Message::text("developer", "Be brief."),
        Message {
            role: "user".into(),
            parts: Some(vec![
                MessagePart::ImageUrl {},
                MessagePart::Text { text: "Hi".into() },
            ]),
            ..Message::default()
        },
        Message {
            role: "assistant".into(),
            content: Some(String::new()),
            reasoning: Some("plan".into()),
            tool_calls: Some(vec![
                call("c1", "get_weather", json!({"city": "NYC", "days": 2})),
                call(
                    "c2",
                    "raw_fn",
                    Value::String("{\"n\": 1e400, \"s\": \"a\nb\"}".into()),
                ),
                call("c3", "bad_fn", Value::String("{bad".into())),
            ]),
            ..Message::default()
        },
        Message {
            role: "tool".into(),
            parts: Some(vec![
                MessagePart::ImageUrl {},
                MessagePart::Text { text: "r2".into() },
            ]),
            tool_call_id: Some("c2".into()),
            ..Message::default()
        },
        Message {
            role: "tool".into(),
            parts: Some(vec![
                MessagePart::ImageUrl {},
                MessagePart::Text { text: "r1".into() },
            ]),
            tool_call_id: Some("c1".into()),
            ..Message::default()
        },
    ]
}

fn collect_stream(
    chat: &Chat,
    raw: &str,
    think: bool,
    content_open: bool,
    step: usize,
) -> (String, String, Vec<ToolCall>) {
    let parser = chat.response.as_ref().unwrap();
    let mut stream = parser.stream_with(true, think, content_open);
    let mut events = Vec::new();
    let mut i = 0;
    while i < raw.len() {
        let mut end = (i + step).min(raw.len());
        while !raw.is_char_boundary(end) {
            end += 1;
        }
        stream.push(&raw[i..end], &mut events);
        i = end;
    }
    stream.finish(&mut events);
    let (mut content, mut reasoning, mut calls) = (String::new(), String::new(), Vec::new());
    let mut open: Option<(Option<String>, String, String, String)> = None;
    for ev in events {
        match ev {
            ResponseEvent::Content(s) | ResponseEvent::Commentary(s) => content.push_str(&s),
            ResponseEvent::Reasoning(s) => reasoning.push_str(&s),
            ResponseEvent::ToolCall(tc) => calls.push(tc),
            ResponseEvent::ToolCallStart { id, kind, name } => {
                open = Some((id, kind, name, String::new()));
            }
            ResponseEvent::ToolCallArgs(s) => {
                if let Some((_, _, _, args)) = &mut open {
                    args.push_str(&s);
                }
            }
            ResponseEvent::ToolCallEnd => {
                if let Some((id, kind, name, args)) = open.take() {
                    let arguments = serde_json::from_str(&args).unwrap_or(Value::String(args));
                    calls.push(ToolCall {
                        id,
                        kind,
                        function: FunctionCall { name, arguments },
                    });
                }
            }
        }
    }
    (content, reasoning, calls)
}

#[test]
fn render_xtml() {
    let mut chat = kimi_chat();
    let parser = chat.response.as_ref().unwrap().clone();
    assert!(parser.supports_tools());
    assert_eq!(
        tessera_chat::ChatSettings::read(Path::new(""), &kimi_config())
            .unwrap()
            .templated_eos(),
        Some(crate::kimi::END_OF_MSG)
    );
    let tools = [
        json!({"type": "function", "function": {"name": "get_weather", "parameters": {"b": 1, "a": 2}}}),
    ];
    let opts = RenderOptions {
        reasoning_effort: Some("high"),
        tools: &tools,
        ..Default::default()
    };
    let (out, order) = chat
        .template
        .as_ref()
        .unwrap()
        .render_multimodal(
            &sample_history(),
            &opts,
            "<|kimi_image_placeholder|>",
            "<|kimi_image_placeholder|>",
        )
        .unwrap();
    assert_eq!(order, vec![0, 2, 1]);
    for needle in [
        "\"a\":2,\"b\":1",
        "`thinking_effort=high`.",
        "<|kimi_image_placeholder|>Hi",
        "<|open|>argument key=\"n\" type=\"number\"<|sep|>1e400<|close|>argument<|sep|>",
        "<|open|>argument key=\"s\" type=\"string\"<|sep|>a\nb<|close|>argument<|sep|>",
        "<|open|>json type=\"object\"<|sep|>{bad<|close|>json<|sep|>",
        "tool=\"get_weather\" index=\"1\"<|sep|><|kimi_image_placeholder|>r1",
        "tool=\"raw_fn\" index=\"2\"<|sep|><|kimi_image_placeholder|>r2",
    ] {
        assert!(out.contains(needle), "missing {needle} in {out}");
    }
    assert!(parser.starts_thinking(&out));
    assert!(
        chat.template
            .as_ref()
            .unwrap()
            .render(&[Message::text("user", "hi")], true)
            .unwrap()
            .contains("`thinking_effort=max`.")
    );

    let off = chat
        .template
        .as_ref()
        .unwrap()
        .render_with(&[Message::text("user", "hi")], false, None)
        .unwrap();
    assert!(parser.starts_content(&off) && !parser.starts_thinking(&off));
    for ok in ["low", "medium", "high", "max", "off", "none"] {
        assert!(chat.check_effort(ok).is_ok(), "{ok}");
    }
    assert!(chat.check_effort("bogus").is_err());

    let bad_arg = Message {
        role: "assistant".into(),
        tool_calls: Some(vec![ToolCall {
            function: FunctionCall {
                name: "f".into(),
                arguments: json!(123),
            },
            ..ToolCall::default()
        }]),
        ..Message::default()
    };
    assert!(
        chat.template
            .as_ref()
            .unwrap()
            .render(&[bad_arg], true)
            .is_err()
    );

    let tmpl = chat.template.as_mut().unwrap();
    assert!(tmpl.can_mark(None));
    assert!(
        tmpl.mark_data(&["<|open|>", "<|close|>", "<|sep|>", "<|end_of_msg|>"].map(String::from))
    );
    let esc = Message {
        role: "assistant".into(),
        tool_calls: Some(vec![ToolCall {
            function: FunctionCall {
                name: "f".into(),
                arguments: Value::String(r#"{"k": "\u003c|end_of_msg|\u003e"}"#.into()),
            },
            ..ToolCall::default()
        }]),
        ..Message::default()
    };
    let marked = tmpl.render(&[esc], true).unwrap();
    assert!(!marked.contains("type=\"string\"<|sep|><|end_of_msg|>"));
}

#[test]
fn parse_streaming_and_prefixes() {
    let chat = kimi_chat();
    let raw = concat!(
        "step 1<|close|>think<|sep|><|open|>response<|sep|>Checking.<|close|>response<|sep|>",
        "<|open|>tools<|sep|>",
        "<|open|>call tool=\"get&amp;&quot;w\" index=\"1\"<|sep|>",
        "<|open|>argument key=\"code\" type=\"string\"<|sep|>00123<|close|>argument<|sep|>",
        "<|open|>argument key=\"\" type=\"number\"<|sep|>true<|close|>argument<|sep|>",
        "<|open|>argument key=\"a&quot;b\" type=\"array\"<|sep|>[1, 2]<|close|>argument<|sep|>",
        "<|open|>argument key=\"obj\" type=\"object\"<|sep|>{\"s\":\"<|close|>argument<|sep|>\"}<|close|>argument<|sep|>",
        "<|open|>argument key=\"big\" type=\"number\"<|sep|>1e400<|close|>argument<|sep|>",
        "<|close|>call<|sep|>",
        "<|open|>call tool=\"raw\" index=\"2\"<|sep|><|open|>json type=\"object\"<|sep|>{\"x\": 1, \"s\": \"<|close|>json<|sep|><|close|>call<|sep|><|end_of_msg|>\"}<|close|>json<|sep|><|close|>call<|sep|>",
        "<|open|>call tool=\"ping\" index=\"3\"<|sep|><|close|>call<|sep|>",
        "<|close|>tools<|sep|><|close|>message<|sep|><|end_of_msg|>"
    );
    let parser = chat.response.as_ref().unwrap();
    assert!(parser.valid_forced_reply("", raw, true, false, true));
    let whole = parser.parse(raw, true, true);
    assert_eq!(
        (whole.reasoning.as_str(), whole.content.as_str()),
        ("step 1", "Checking.")
    );
    assert_eq!(whole.tool_calls.len(), 3);
    assert_eq!(whole.tool_calls[0].function.name, "get&\"w");
    assert_eq!(
        whole.tool_calls[0].function.arguments,
        json!({"code": "00123", "": "true", "a\"b": [1, 2], "obj": {"s": "<|close|>argument<|sep|>"}, "big": "1e400"})
    );
    assert_eq!(
        whole.tool_calls[1].function.arguments,
        json!({"x": 1, "s": "<|close|>json<|sep|><|close|>call<|sep|><|end_of_msg|>"})
    );
    assert_eq!(whole.tool_calls[2].function.arguments, json!({}));
    for step in [1, 3, 7, raw.len()] {
        let got = collect_stream(&chat, raw, true, false, step);
        assert_eq!(
            got,
            (
                whole.content.clone(),
                whole.reasoning.clone(),
                whole.tool_calls.clone()
            )
        );
    }

    let in_resp = "Literal <|open|>tools<|sep|> [EOS] text<|close|>response<|sep|><|close|>message<|sep|>trailing";
    assert_eq!(
        collect_stream(&chat, in_resp, false, true, 1),
        (
            "Literal <|open|>tools<|sep|> [EOS] text".into(),
            String::new(),
            vec![]
        )
    );
    assert_eq!(
        collect_stream(&chat, "Hello<|close|>resp", false, true, 1).0,
        "Hello"
    );
    let cut = "<|open|>tools<|sep|><|open|>call tool=\"f\" index=\"1\"<|sep|><|open|>argument key=\"a\" type=\"string\"<|sep|>Paris<|close|>arg";
    assert_eq!(
        collect_stream(&chat, cut, false, false, 3).2[0]
            .function
            .arguments,
        json!({"a": "Paris"})
    );
    assert_eq!(
        parser
            .call_prefix_for(Some("a&\"b"), true, false)
            .as_deref(),
        Some(
            "<|open|>response<|sep|><|close|>response<|sep|><|open|>tools<|sep|><|open|>call tool=\"a&amp;&quot;b\" index=\"1\"<|sep|>"
        )
    );
    assert_eq!(
        parser.call_prefix_for(Some("f"), false, true).as_deref(),
        Some(
            "<|close|>response<|sep|><|open|>tools<|sep|><|open|>call tool=\"f\" index=\"1\"<|sep|>"
        )
    );
}
