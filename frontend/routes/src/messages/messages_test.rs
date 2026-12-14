use super::{System, Turn, convert};
use crate::Slot;
use crate::fixtures::*;
use crate::mocks::*;
use serde_json::{Value, json};
use std::sync::{Arc, OnceLock};
use tessera_chat::ResponseParser;
use tessera_tasks::api::ToolChoice;
fn tool_parser() -> ResponseParser {
    let cfg = r#"{"response_template":{"fields":{
      "thinking":{"open":"<think>","close":"</think>","content":"text"},
      "tool_calls":{"open_pattern":"<call:(?P<name>\\w+)>","close":"</call>",
        "content":"json","transform":{"type":"function","function":{"name":"{name}","arguments":"{content}"}}}
    }}}"#;
    ResponseParser::from_config(cfg).unwrap().unwrap()
}
#[test]
fn messages_whole_and_errors() {
    let empty: Slot = Arc::new(OnceLock::new());
    let (status, body) = json(&empty, "/v1/messages", Some(json!({})));
    let err = body["error"]["type"].as_str();
    assert_eq!((status, err), (503, Some("overloaded_error")));
    let mock = Arc::new(MockGenerator::default());
    let slot = loaded(&mock, true);
    let req = json!({"model": "m", "max_tokens": 2,
        "system": [{"type": "text", "text": "s", "cache_control": {"type": "ephemeral"}}],
        "messages": [{"role": "user", "content": [{"type": "text", "text": "h"}]}]});
    let (status, res) = json(&slot, "/v1/messages", Some(req));
    let head = (status, res["type"].as_str(), res["stop_reason"].as_str());
    assert_eq!(head, (200, Some("message"), Some("end_turn")));
    assert_eq!(res["content"][0], json!({"type": "text", "text": "hello"}));
    assert_eq!(res["usage"]["output_tokens"], 2);
    let msg = |m, max| json!({"model": m, "max_tokens": max, "messages": [{"role": "user", "content": "a"}]});
    assert_eq!(json(&slot, "/v1/messages", Some(msg("other", 2))).0, 404);
    assert_eq!(json(&slot, "/v1/messages", Some(msg("m", 0))).0, 400);
}
#[test]
fn messages_tools_and_stream() {
    let turns: Vec<Turn> = serde_json::from_value(json!([
        {"role": "assistant", "content": [
            {"type": "redacted_thinking", "data": "opaque"},
            {"type": "thinking", "thinking": "p"},
            {"type": "tool_use", "id": "t1", "name": "go", "input": {"x": 0}}
        ]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "ok"}]}
    ]))
    .unwrap();
    let (converted, images) = convert(Some(System::Text("s".into())), turns).unwrap();
    assert!(images.is_empty());
    assert_eq!(converted.len(), 3);
    let reasoning = converted[1].reasoning.as_deref();
    assert_eq!((reasoning, converted[2].role.as_str()), (Some("p"), "tool"));
    let parts = ["<think>plan</think>", "<call:go>{\"x\":1}</call>"];
    let mock = Arc::new(MockGenerator::saying(&parts));
    let slot = loaded_with(&mock, true, Some(tool_parser()));
    let body = json!({"model": "m", "max_tokens": 2, "thinking": {"type": "enabled"},
        "tools": [{"name": "go", "input_schema": {"type": "object"}}],
        "tool_choice": {"type": "tool", "name": "go"},
        "messages": [{"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "ok"}]}]});
    let (status, whole) = json(&slot, "/v1/messages", Some(body.clone()));
    let plan = json!({"type": "thinking", "thinking": "plan"});
    assert!(status == 200 && whole["stop_reason"] == "tool_use" && whole["content"][0] == plan);
    let c = &whole["content"][1];
    assert!(c["name"] == "go" && c["input"] == json!({"x": 1}));
    let (status, sse) = stream(&slot, "/v1/messages", body);
    assert_eq!(status, 200);
    for ev in [
        "event: message_start\n",
        "\"type\":\"thinking_delta\"",
        "\"type\":\"input_json_delta\"",
        "\"stop_reason\":\"tool_use\"",
        "event: message_stop\n",
    ] {
        assert!(sse.contains(ev), "missing {ev} in {sse}");
    }
    let adaptive = json!({"model": "m", "max_tokens": 2, "thinking": {"type": "adaptive", "display": "updates"}, "output_config": {"effort": "high"}, "messages": [{"role": "user", "content": "h"}]});
    let budgeted = json!({"model": "m", "max_tokens": 2, "thinking": {"type": "enabled", "budget_tokens": 512}, "messages": [{"role": "user", "content": "h"}]});
    for thinking in [adaptive, budgeted] {
        assert_eq!(json(&slot, "/v1/messages", Some(thinking)).0, 200);
    }
    assert_eq!(mock.took().thinking_budget, Some(0));
}
#[test]
fn messages_stream_tool_deltas() {
    let mock = Arc::new(MockGenerator::saying(&[
        "<tool_call>save\n<arg_key>body</arg_key><arg_value>",
        "alpha ",
        "beta",
        "</arg_value><arg_key>ok</arg_key><arg_value>true</arg_value></tool_call>",
    ]));
    let slot = loaded_with(&mock, true, Some(tags_parser(false)));
    let body = json!({"model": "m", "max_tokens": 2, "stream": true,
        "tools": [{"name": "save", "input_schema": {"type": "object"}}],
        "messages": [{"role": "user", "content": "go"}]});
    let (status, sse) = call(&slot, "/v1/messages", Some(body));
    assert_eq!(status, 200);
    let (mut partial, mut deltas, mut started, mut stopped) = (String::new(), 0usize, false, false);
    for v in events(&sse) {
        match v["type"].as_str() {
            Some("content_block_start") if v["content_block"]["type"] == "tool_use" => {
                assert_eq!(v["content_block"]["name"], "save");
                started = true;
            }
            Some("content_block_delta") if v["delta"]["type"] == "input_json_delta" => {
                partial.push_str(v["delta"]["partial_json"].as_str().unwrap());
                deltas += 1;
            }
            Some("content_block_stop") if started => stopped = true,
            _ => {}
        }
    }
    assert!(started && stopped);
    assert!(deltas >= 3, "expected incremental input_json_delta: {sse}");
    let args: Value = serde_json::from_str(&partial).unwrap();
    assert_eq!(args, json!({"body": "alpha beta", "ok": true}));
}
#[test]
fn messages_image_blocks() {
    let img = |mt: &str| json!({"type": "image", "source": {"type": "base64", "media_type": mt, "data": "AQID"}});
    let raw = json!([{"role": "user", "content": [img("image/png"), {"type": "text", "text": "describe"}]}]);
    let turns: Vec<Turn> = serde_json::from_value(raw).unwrap();
    let (msgs, imgs) = convert(None, turns).unwrap();
    assert_eq!(imgs, vec![vec![1u8, 2, 3]]);
    assert!(msgs[0].content.is_none() && msgs[0].parts.as_ref().unwrap().len() == 2);
    let bad_raw = json!([{"role": "user", "content": [img("text/plain")]}]);
    assert!(convert(None, serde_json::from_value(bad_raw).unwrap()).is_err());
    let slot = loaded(&Arc::new(MockGenerator::default()), true);
    let req = json!({"model": "m", "max_tokens": 2, "messages": [{"role": "user", "content": [img("image/png")]}]});
    assert_eq!(json(&slot, "/v1/messages", Some(req)).0, 400);
}
#[test]
fn glm53_vision_messages() {
    use tessera_tasks::api::Finish;
    let slot = glm53v(&["TESSERA 60000 ", "and blue."], None);
    let read = json!([{"type": "text", "text": "TESSERA 60000 and blue."}]);
    // Default multimodal request emits text blocks on whole and SSE.
    let img_req = json!({"model": "m", "max_tokens": 32, "messages": [{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AQID"}},
            {"type": "text", "text": "Read the bottom text."}
        ]}]
    });
    let (status, whole) = json(&slot, "/v1/messages", Some(img_req.clone()));
    assert_eq!((status, &whole["content"]), (200, &read));
    let (s_status, sse) = stream(&slot, "/v1/messages", img_req.clone());
    assert!(s_status == 200 && sse.contains("\"type\":\"text_delta\""));
    assert!(!sse.contains("\"type\":\"thinking_delta\""));
    // Explicit thinking=enabled without </think> recovers text on clean stop.
    let mut enabled = img_req;
    enabled["thinking"] = json!({"type": "enabled"});
    let (e_status, e_whole) = json(&slot, "/v1/messages", Some(enabled.clone()));
    assert_eq!((e_status, &e_whole["content"]), (200, &read));
    // Length truncation mid-thought preserves the thinking block.
    let cut = glm53v(&["Reading bottom text..."], Some(Finish::Length));
    let (c_status, c_whole) = json(&cut, "/v1/messages", Some(enabled));
    let thought = json!([{"type": "thinking", "thinking": "Reading bottom text..."}]);
    let cut_ok = c_status == 200 && c_whole["stop_reason"] == "max_tokens";
    assert!(cut_ok && c_whole["content"] == thought);
    // Text-only GLM-5.3 still emits thinking + text when </think> is present.
    let text_gen = glm53v(&["plan", "</think>answer"], None);
    let text_req =
        json!({"model": "m", "max_tokens": 32, "messages": [{"role": "user", "content": "hi"}]});
    let (t_status, t_whole) = json(&text_gen, "/v1/messages", Some(text_req));
    let want =
        json!([{"type": "thinking", "thinking": "plan"}, {"type": "text", "text": "answer"}]);
    assert_eq!((t_status, &t_whole["content"]), (200, &want));
}
#[test]
fn messages_default_think_budget() {
    let mock = Arc::new(MockGenerator::saying(&["ok"]));
    let slot = chat_slot(mock.clone(), Some(tool_parser()));
    let off = json!({"thinking": {"type": "disabled"}});
    let enabled = json!({"thinking": {"type": "enabled", "budget_tokens": 39}});
    for (model, mut req, want) in [
        (slot.clone(), json!({}), Some(19)),
        (slot.clone(), enabled, Some(19)),
        (slot.clone(), json!({"thinking_budget": 40}), Some(19)),
        (slot.clone(), json!({"thinking_budget": 30}), Some(30)),
        (slot, off, None),
        (inkling(&mock, "low", Some(1024)), json!({}), Some(19)),
        (chat_slot(mock.clone(), None), json!({}), None),
    ] {
        req["max_tokens"] = json!(40);
        req["messages"] = json!([{"role": "user", "content": "hi"}]);
        assert_eq!(json(&model, "/v1/messages", Some(req)).0, 200);
        assert_eq!(mock.took().thinking_budget, want);
    }
}
/// A `tool_choice` request body with `tools`.
fn forced(tc: &Value, tools: Value) -> Value {
    json!({"model": "m", "max_tokens": 2, "tools": tools, "tool_choice": tc, "messages": [{"role": "user", "content": "hi"}]})
}
/// Whole and streamed answers to `tc` with the `go` tool.
fn run(s: &Slot, tc: &Value) -> ((u16, Value), (u16, String)) {
    let go = json!([{"name": "go", "input_schema": {"type": "object"}}]);
    let (p, b) = ("/v1/messages", forced(tc, go));
    (json(s, p, Some(b.clone())), stream(s, p, b))
}
/// An SSE error event, without `n` or `message_stop`.
fn failed(s: &str, n: &str) -> bool {
    s.contains("event: error\n") && !s.contains(n) && !s.contains("message_stop")
}
/// A streamed `go` tool use.
fn hit(s: &str) -> bool {
    s.contains("\"name\":\"go\"") && s.contains("\"tool_use\"")
}
/// Checks each reply in `list` against `want`. Tabs split steps.
fn check_forced(pr: &ResponseParser, guides: bool, tc: &Value, list: &str, want: Option<&Value>) {
    for raw in list.split('\x1e') {
        let chunks: Vec<_> = raw.split('\t').collect();
        let (&last, head) = chunks.split_last().unwrap();
        let mut steps: Vec<_> = head.iter().map(|s| token(1, s)).collect();
        steps.push(done(last, usize::from(!last.is_empty())));
        let s = chat_slot(Arc::new(StepsMock { steps, guides }), Some(pr.clone()));
        let ((st, got), (ss, sse)) = run(&s, tc);
        let Some(w) = want else {
            assert!(st == 500 && failed(&sse, "\"tool_use\"") && !sse.contains("free"));
            continue;
        };
        let c = &got["content"][0];
        assert!(st == 200 && ss == 200 && got["stop_reason"] == "tool_use" && hit(&sse));
        assert!(c["name"] == "go" && c["input"] == *w);
    }
}
#[test]
fn messages_tool_choice() {
    let p = "/v1/messages";
    let any = json!({"type": "any"});
    let go = json!({"type": "tool", "name": "go"});
    let plain = Arc::new(MockGenerator::saying(&["free text"]));
    let pslot = loaded_with(&plain, true, Some(tool_parser()));
    let (rt, gt) = (ToolChoice::Required, ToolChoice::Function("go".into()));
    for (tc, want) in [(&any, rt), (&go, gt)] {
        let ((st, got), (ss, sse)) = run(&pslot, tc);
        assert_eq!((st, plain.took().tool_choice), (500, want));
        assert!(got["error"]["type"] == "api_error" && ss == 200 && failed(&sse, "free text"));
    }
    assert_eq!(json(&pslot, p, Some(forced(&any, json!([])))).0, 400);
    let bad = "<think>p</think><call:other>{}</call>";
    let w = Arc::new(MockGenerator::saying(&[bad]));
    let wslot = loaded_with(&w, true, Some(tool_parser()));
    for tc in [&any, &go] {
        let ((st, _), (_, sse)) = run(&wslot, tc);
        assert!(st == 500 && failed(&sse, "\"tool_use\"") && !sse.contains("thinking_delta"));
    }
    let jp = ResponseParser::from_config(r#"{"response_template":{"fields":{"tool_calls":{"open_pattern":"<call:(?P<name>\\w+)>","call_prefix":"<call:{name}>","close":"</call>","content":"json","transform":{"type":"function","function":{"name":"{name}","arguments":"{content}"}}}}}}"#).unwrap().unwrap();
    let wp = ResponseParser::from_config(r#"{"response_template":{"fields":{"tool_calls":{"open":"<tool_call>\n","close":"</tool_call>","content":"json"}}}}"#).unwrap().unwrap();
    let (tp, x1, mt) = (tags_parser(false), json!({"x": 1}), json!({}));
    let tp_b = "\x1e\n<tool_call>other<arg_key>x</arg_key><arg_value>1</arg_value></tool_call>";
    let wp_b = "{\x1e{}}\tgarbage</tool_call>\x1e{\"x\":\"</tool_call>\"}}</tool_call>\x1e{}}</tool_call><tool_call>\n{\"name\":\"go\",\"arguments\":{\"x\":\"</tool_call>\"}}</tool_call>\x1e{}}</tool_call>\n<tool_call>\nfree text</tool_call>\x1e{}}</tool_call><tool_call>\n{\"arguments\":{\"x\":1},\"name\":\"go\"}</tool\x1e{},\"name\":\"other\",\"arguments\":{\"x\":1}}</tool_call>";
    let wp_o = "{\t}\t}\x1e{}}\t\n</\ttoo\tl";
    let gq = "<tool_call>\n{\"name\": \"go\", \"arguments\": {\"x\":\"</tool_call>\"}}</tool_call>\x1e<tool_call>\nfree</tool_call>\n<tool_call>\n{\"name\":\"go\",\"arguments\":{}}\n</tool_call>";
    let kv = "\n<arg_key>x</arg_key>\t<arg_value>1</arg_value></tool_call>";
    let qim = "{\"x\":\"<|im_end|>\"}}</tool_call>";
    check_forced(&tp, false, &go, tp_b, None);
    check_forced(&tp, true, &go, "<tool_call>go\nfree text", None);
    check_forced(&jp, false, &go, "free text\x1e{\"x\":1}\u{00a0}", None);
    check_forced(&wp, false, &go, wp_b, None);
    check_forced(&wp, true, &go, gq, None);
    check_forced(&tp, false, &go, "</tool_call>", Some(&mt));
    check_forced(&tp, false, &go, kv, Some(&x1));
    check_forced(&tp, false, &any, "go</tool_call>", Some(&mt));
    let j_o = "{\"x\":1}</call>\x1e{\"x\":1}\u{00a0}\t</call>";
    check_forced(&jp, false, &go, j_o, Some(&x1));
    check_forced(&wp, false, &go, wp_o, Some(&mt));
    check_forced(&wp, false, &go, qim, Some(&json!({"x": "<|im_end|>"})));
    let mk2 = |pr, guides, a, b| {
        let steps = vec![token(1, a), done(b, 1)];
        chat_slot(Arc::new(StepsMock { steps, guides }), Some(pr))
    };
    let m2 =
        "{}}</tool_call><tool_call>\n{\"name\":\"go\",\"arguments\":{\"x\":1}}</tool_call>Done";
    let ((st, got), (ss, sse)) = run(&mk2(wp, false, "", m2), &go);
    let arr = got["content"].as_array().unwrap();
    assert!(st == 200 && ss == 200 && arr.len() == 3 && arr[0]["text"] == "Done");
    assert!(arr[1]["input"] == mt && arr[2]["input"] == x1);
    assert_eq!(sse.matches("\"type\":\"tool_use\"").count(), 2);
    assert!(sse.find("\"type\":\"text\"").unwrap() < sse.find("\"type\":\"tool_use\"").unwrap());
    assert!(sse.contains("\\\"x\\\":1") && !sse.contains('\u{00a0}'));
    let ((st, got), (ss, sse)) = run(&mk2(jp, false, "{\"x\":1}\u{00a0}", "</call>"), &go);
    assert!(st == 200 && ss == 200 && got["content"][0]["input"] == x1);
    assert!(sse.contains("\"partial_json\":\"{\\\"x\\\":1}\"") && !sse.contains('\u{00a0}'));
    let cfg = |s| ResponseParser::from_config(s).unwrap().unwrap();
    let d_cfg = r#"{"response_template":{"fields":{"tool_calls":{"outer":["<｜tool▁calls▁begin｜>","<｜tool▁calls▁end｜>"],"open_pattern":"<｜tool▁call▁begin｜>(?:function<｜tool▁sep｜>)?(?P<name>[^\\n<]+)(?:\\n(?:```json\\n)?|<｜tool▁sep｜>)","close":["```<｜tool▁call▁end｜>","<｜tool▁call▁end｜>"],"content":"json","transform":{"type":"function","function":{"name":"{name}","arguments":"{content}"}}}}}}"#;
    let g_cfg = r#"{"response_template":{"fields":{"tool_calls":{"open_pattern":"<\\|tool_call>call:(?P<name>\\w+)","close":"<tool_call|>","content":"json","content_args":{"string_delims":[["<|\"|>","<|\"|>"]],"unquoted_keys":true},"transform":{"type":"function","function":{"name":"{name}","arguments":"{content}"}}}}}}"#;
    let r_cfg = r#"{"response_template":{"fields":{"thinking":{"open_pattern":"<think>(?:\\r?\\n)?","close":"</think>","content":"text"},"tool_calls":{"open":"<tool>","close":"</tool>","content":"json"}}}}"#;
    let ft = json!([{"name": "fetch", "input_schema": {"type": "object"}}]);
    let fbody = forced(&json!({"type": "tool", "name": "fetch"}), ft);
    let rf = |s: &Slot| (json(s, p, Some(fbody.clone())), stream(s, p, fbody.clone()));
    let d_a = "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>fetch";
    let d_b = "\n{}<｜tool▁call▁end｜><｜tool▁calls▁end｜>";
    let ((st, got), (ss, sse)) = rf(&mk2(cfg(d_cfg), true, d_a, d_b));
    let c = &got["content"][0];
    assert!(st == 200 && ss == 200 && c["name"] == "fetch" && c["input"] == mt);
    assert!(sse.contains("\"name\":\"fetch\"") && !sse.contains("event: error"));
    let (g_a, g_b) = ("{x:<|\"|>text <tool_call|>", " text<|\"|>}<tool_call|>");
    let ((st, got), (ss, sse)) = rf(&mk2(cfg(g_cfg), false, g_a, g_b));
    let arr = got["content"].as_array().unwrap();
    assert!(st == 200 && ss == 200 && arr.len() == 1);
    assert_eq!(arr[0]["input"], json!({"x": "text <tool_call|> text"}));
    assert!(sse.contains("text <tool_call|> text") && !sse.contains("text_delta"));
    let r_a = "<think>\r";
    let r_b = "\nplan</think><tool>{\"name\":\"go\",\"arguments\":{}}</tool>";
    let ((st, got), (ss, sse)) = run(&mk2(cfg(r_cfg), true, r_a, r_b), &go);
    assert!(st == 200 && ss == 200 && got["content"][0]["thinking"] == "plan");
    assert!(sse.contains("\"thinking\":\"plan\"") && !sse.contains("\\r\\nplan"));
    let ((st, got), (ss, sse)) = run(&glm53v(&["<tool_call>", "go</tool_call>"], None), &any);
    assert!(st == 200 && ss == 200 && got["stop_reason"] == "tool_use" && hit(&sse));
    assert!(!sse.contains("thinking_delta"));
    let u_cfg = r#"{"response_template":{"fields":{"tool_calls":{"open":"<t>","close":"</t>","content":"json","content_args":{"unquoted_keys":true}}}}}"#;
    let th = std::thread::Builder::new().stack_size(2 << 20);
    let h = th.spawn(move || {
        for (n, ok) in [(123, true), (124, false), (2048, false)] {
            let (l, r) = ("[".repeat(n), "]".repeat(n));
            let raw = format!("{{name:\"go\",arguments:{{v:{l}{r}}}}}</t>");
            let steps = vec![done(&raw, 1)];
            let m = StepsMock {
                steps,
                guides: false,
            };
            let s = chat_slot(Arc::new(m), Some(cfg(u_cfg)));
            let ((st, _), (_, sse)) = run(&s, &any);
            assert!(
                ok && st == 200 && hit(&sse) || !ok && st == 500 && failed(&sse, "\"tool_use\"")
            );
        }
    });
    h.unwrap().join().unwrap();
    let ((st, _), (ss, sse)) = run(&glm53v(&["<tool_call>go\nfree text"], None), &go);
    assert!(st == 500 && ss == 200 && failed(&sse, "\"tool_use\""));
}
