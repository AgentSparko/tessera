use crate::fixtures::{HoldMock, StepsMock, chat_slot, inkling};
use crate::mocks::{
    MockChat, MockGenerator, MockTokens, call, done, events, json, loaded, loaded_with, on_chat,
    stream, token,
};
use serde_json::{Value, json};
use std::sync::{Arc, Mutex, OnceLock};
use tessera_chat::ResponseParser;
use tessera_tasks::api::{Step, Tokens};
#[test]
fn completion_whole() {
    let mock = Arc::new(MockGenerator::default());
    let slot = loaded(&mock, false);
    let body =
        json!({"model": "m", "prompt": "abcd", "stop": "x", "min_tokens": 2, "temperature": 0});
    let (status, got) = json(&slot, "/v1/completions", Some(body));
    assert!(status == 200 && got["object"] == "text_completion");
    assert!(got["choices"][0]["text"] == "hello" && got["choices"][0]["finish_reason"] == "stop");
    let usage = json!({"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6,
        "prompt_tokens_details": {"cached_tokens": 3}});
    assert_eq!(got["usage"], usage);
    let a = mock.took();
    // The room the 16-token context leaves.
    assert!((a.max_tokens, a.min_tokens) == (12, 2) && a.stop == ["x"]);
}
#[test]
fn chat_streamed() {
    let slot = loaded(&Arc::new(MockGenerator::default()), false);
    let body = json!({"messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
        "stream": true, "stream_options": {"include_usage": true}});
    let (status, text) = call(&slot, "/v1/chat/completions", Some(body));
    assert!(status == 200 && text.ends_with("data: [DONE]\n\n"));
    let cs = events(&text);
    let want = json!([{"role": "assistant", "content": ""}, {"content": "he"}, {"content": "llo"}]);
    assert!(
        cs[..3]
            .iter()
            .zip(want.as_array().unwrap())
            .all(|(c, w)| &c["choices"][0]["delta"] == w)
    );
    assert!(cs[2]["choices"][0]["finish_reason"] == "stop" && cs[3]["choices"] == json!([]));
    assert!(cs[3]["usage"]["total_tokens"] == 9);
    assert!(cs.iter().all(|c| c["object"] == "chat.completion.chunk"));
}
#[test]
fn refusals() {
    let slot = loaded(&Arc::new(MockGenerator::default()), false);
    for (param, value, status) in [
        ("model", json!("other"), 404),
        ("tools", json!([{}]), 400),
        ("presence_penalty", json!(2.5), 400),
        ("temperature", json!(-0.1), 400),
        ("top_p", json!(0.0), 400),
        ("top_k", json!(-2), 400),
        ("min_p", json!(1.5), 400),
        ("max_tokens", json!(13), 400),
    ] {
        let mut body = json!({"prompt": "abcd"});
        body[param] = value;
        let (got, error) = json(&slot, "/v1/completions", Some(body));
        assert_eq!((got, &error["error"]["param"]), (status, &json!(param)));
        assert_eq!(error["error"]["code"], status);
    }
}
#[test]
fn unknown_fields() {
    let said = json!({"role": "user", "content": "hi", "bogus": "x", "reasoning": "r"});
    let body = json!({"messages": [said]});
    for (strict, status) in [(false, 200), (true, 400)] {
        let slot = loaded(&Arc::new(MockGenerator::default()), strict);
        let (got, answer) = json(&slot, "/v1/chat/completions", Some(body.clone()));
        assert_eq!(got, status);
        assert_eq!(strict, answer["error"]["param"] == "messages[0].bogus");
    }
}
fn tool_parser() -> ResponseParser {
    let cfg = r#"{"response_template":{"fields":{
      "thinking":{"open":"<|channel>thought\n","close":"<channel|>","content":"text"},
      "tool_calls":{"open_pattern":"<\\|tool_call>call:(?P<name>\\w+)","close":"<tool_call|>",
        "content":"json","content_args":{"string_delims":[["<|\"|>","<|\"|>"]],"unquoted_keys":true},
        "transform":{"type":"function","function":{"name":"{name}","arguments":"{content}"}}}
    }}}"#;
    ResponseParser::from_config(cfg).unwrap().unwrap()
}
#[test]
fn chat_tool_calls() {
    let mock = Arc::new(MockGenerator::saying(&[
        "<|channel>thought\ncheck<channel|>",
        "<|tool_call>call:ping{a:<|\"|>o",
        "k<|\"|>}<tool_call|><|tool_call>call:go{}<tool_call|>",
    ]));
    let slot = loaded_with(&mock, true, Some(tool_parser()));
    let tool = json!({"type": "function", "function": {"name": "ping"}});
    let mut body = json!({"messages": [{"role": "user", "content": "hi"}], "tools": [tool],
        "tool_choice": "auto", "parallel_tool_calls": true});
    let (status, got) = json(&slot, "/v1/chat/completions", Some(body.clone()));
    assert!(status == 200 && mock.took().raw);
    let c = &got["choices"][0];
    assert!(c["finish_reason"] == "tool_calls" && c["message"]["content"].is_null());
    assert!(c["message"]["reasoning_content"] == "check");
    assert_eq!(
        got["usage"]["completion_tokens_details"]["reasoning_tokens"],
        1
    );
    assert_eq!(
        c["message"]["tool_calls"][0]["function"],
        json!({"name": "ping", "arguments": "{\"a\":\"ok\"}"})
    );
    body["stream"] = json!(true);
    body["stream_options"] = json!({"include_usage": true});
    let (s_status, sse) = call(&slot, "/v1/chat/completions", Some(body.clone()));
    assert!(
        s_status == 200
            && sse.contains("\"finish_reason\":\"tool_calls\"")
            && sse.contains("\"reasoning_tokens\":1")
    );
    let (_, args) = streamed(&sse, 2);
    let first: Value = serde_json::from_str(&args[0].0).unwrap();
    assert!(args[0].1 >= 2 && first == json!({"a": "ok"}));
    assert_eq!(
        serde_json::from_str::<Value>(&args[1].0).unwrap(),
        json!({})
    );
    body["parallel_tool_calls"] = json!(false);
    let (s2, sse2) = call(&slot, "/v1/chat/completions", Some(body));
    assert!(s2 == 200 && !sse2.contains("\"go\"") && !sse2.contains("\"index\":1"));
}
#[test]
fn sampling_params_accepted() {
    let slot = loaded(&Arc::new(MockGenerator::default()), true);
    let body = json!({"prompt": "a", "temperature": 0.8, "top_p": 0.95, "top_k": 40,
        "min_p": 0.05, "seed": 42, "presence_penalty": 0.5, "frequency_penalty": -0.25,
        "repetition_penalty": 1.1});
    assert_eq!(json(&slot, "/v1/completions", Some(body)).0, 200);
}
fn steps_slot(steps: Vec<Step>, guides: bool, parser: ResponseParser) -> crate::Slot {
    chat_slot(Arc::new(StepsMock { steps, guides }), Some(parser))
}
fn unguided_slot(text: &str, parser: ResponseParser) -> crate::Slot {
    steps_slot(vec![done(text, 1)], false, parser)
}
#[test]
fn forced_tool_choice() {
    let tool = json!({"type": "function", "function": {"name": "ping"}});
    // Mismatched function name fails on both whole and SSE.
    let bad_slot = unguided_slot("pong{}<tool_call|>", tool_parser());
    let req = json!({"messages": [{"role": "user", "content": "hi"}], "tools": [tool],
        "tool_choice": tool});
    let (s, got) = json(&bad_slot, "/v1/chat/completions", Some(req.clone()));
    let msg = got["error"]["message"].as_str().unwrap();
    assert!(s == 500 && msg.contains("pingpong"));
    let (_, sse) = stream(&bad_slot, "/v1/chat/completions", req.clone());
    assert!(!sse.contains("\"tool_calls\"") && !sse.contains("\"choices\""));
    assert!(sse.contains("\"error\"") && sse.contains("[DONE]"));
    // Matching function name succeeds on whole and SSE.
    let ok_slot = unguided_slot("{}<tool_call|>", tool_parser());
    let (status, got) = json(&ok_slot, "/v1/chat/completions", Some(req.clone()));
    assert!(status == 200 && got["choices"][0]["finish_reason"] == "tool_calls");
    let tc = &got["choices"][0]["message"]["tool_calls"][0]["function"];
    assert_eq!(tc["name"], "ping");
    // Missing required tool call fails on whole and SSE.
    let miss_slot = unguided_slot("never mind", tool_parser());
    let mut req_req = req.clone();
    req_req["tool_choice"] = json!("required");
    let (status, got) = json(&miss_slot, "/v1/chat/completions", Some(req_req.clone()));
    assert!(status == 500 && got["error"]["message"].as_str().is_some());
    let (_, sse) = stream(&miss_slot, "/v1/chat/completions", req_req);
    assert!(!sse.contains("never mind") && !sse.contains("\"stop\"") && sse.contains("\"error\""));
    // Early SSE refusal and drop release active profiling.
    let asks = tessera_engine::Asks::default();
    let mk = |step| {
        let h = Arc::new(HoldMock(step, Mutex::new(None)));
        let mc = Arc::new(MockChat {
            response: Some(tool_parser()),
        });
        let mut m = on_chat(mc, h.clone());
        m.asks = Some(asks.clone());
        (Arc::new(OnceLock::from(m)), h)
    };
    let open = |s: &_, p: &str, body: &[u8]| {
        let headers = vec![("x-tessera-profile".into(), "1".into())];
        let r = crate::http::Request {
            method: "POST".into(),
            path: p.into(),
            headers,
            body: body.to_vec(),
            ..crate::http::Request::default()
        };
        let crate::http::Body::Events(ev) = crate::route(s, &r).body else {
            panic!("sse")
        };
        ev
    };
    let (slot, h) = mk(Some(token(1, "pong{}<tool_call|>")));
    let (chat, resp, mut b) = ("/v1/chat/completions", "/v1/responses", req);
    b["stream"] = json!(true);
    let rb = br#"{"input":"hi","tools":[{"type":"function","name":"ping"}],"tool_choice":{"type":"function","name":"ping"},"stream":true}"#;
    let ev = open(&slot, chat, &b.to_string().into_bytes());
    assert!(ev.iter().any(|e| e.contains("[DONE]")) && asks.state() == (false, 1));
    assert!(h.1.lock().unwrap().is_some());
    let ev = open(&slot, resp, rb);
    assert!(ev.iter().any(|e| e.contains("response.failed")) && asks.state() == (false, 2));
    // Receiver drop releases profiling and sets cancel flag.
    let (slot2, h2) = mk(Some(token(1, "abc")));
    let cb = &br#"{"messages":[{"role":"user","content":"hi"}],"stream":true}"#[..];
    for (p, body, ep) in [
        (chat, cb, 2),
        (resp, &br#"{"input":"hi","stream":true}"#[..], 3),
    ] {
        let ev = open(&slot2, p, body);
        while !ev.recv().unwrap().contains("abc") {}
        let c = h2.1.lock().unwrap().as_ref().unwrap().0.clone();
        assert!(asks.state() == (true, ep) && !c.is_set());
        drop(ev);
        assert!(asks.state() == (false, ep + 1) && c.is_set());
    }
    let (slot3, h3) = mk(None);
    for (p, body) in [
        (chat, cb),
        (resp, &br#"{"input":"hi","stream":true}"#[..]),
        (
            "/v1/messages",
            &br#"{"max_tokens":4,"messages":[{"role":"user","content":"hi"}],"stream":true}"#[..],
        ),
    ] {
        let ev = open(&slot3, p, body);
        let (c, mut sink) = h3.1.lock().unwrap().take().unwrap();
        assert!(!c.is_set());
        drop(ev);
        assert!(c.is_set() && !sink(token(1, "x")));
    }
}
fn check_think_with_content(
    pat: &str,
    content_close: Option<&str>,
    pieces: &[&str],
    want_reason: &str,
    want_content: &str,
    want_tokens: u64,
) {
    let mut fields = json!({
        "reasoning_content": {"open": "<think>", "close_pattern": pat, "content": "text"},
    });
    if let Some(close) = content_close {
        fields["content"] = json!({"close_pattern": close, "content": "text"});
    }
    let cfg = json!({"response_template": {"fields": fields}}).to_string();
    let parser = ResponseParser::from_config(&cfg).unwrap().unwrap();
    let mock = Arc::new(MockGenerator::saying(pieces));
    let slot = loaded_with(&mock, true, Some(parser));
    check_slot_think(&slot, want_reason, want_content, want_tokens);
}
fn check_slot_think(slot: &crate::Slot, want_reason: &str, want_content: &str, want_tokens: u64) {
    let mut body = json!({"messages": [{"role": "user", "content": "hi"}]});
    let (status, got) = json(slot, "/v1/chat/completions", Some(body.clone()));
    assert_eq!(status, 200);
    assert_eq!(
        got["choices"][0]["message"]["reasoning_content"],
        want_reason
    );
    assert_eq!(got["choices"][0]["message"]["content"], want_content);
    let rt = &got["usage"]["completion_tokens_details"]["reasoning_tokens"];
    assert_eq!(*rt, want_tokens);
    body["stream"] = json!(true);
    body["stream_options"] = json!({"include_usage": true});
    let (s_status, sse) = call(slot, "/v1/chat/completions", Some(body));
    let ([content, reasoning], _) = streamed(&sse, 0);
    assert!(s_status == 200 && (&*content, &*reasoning) == (want_content, want_reason));
    let want = format!("\"reasoning_tokens\":{want_tokens}");
    assert!(sse.contains(&want), "sse: {sse}");
}
fn check_stop_tail_usage() {
    let cfg = json!({"response_template": {"fields": {
        "reasoning_content": {"open": "<think>", "close_pattern": "</think>", "content": "text"},
    }}})
    .to_string();
    let parser = ResponseParser::from_config(&cfg).unwrap().unwrap();
    let steps = vec![token(1, "preface"), token(2, " <think>"), done("é", 2)];
    check_slot_think(&steps_slot(steps, true, parser.clone()), "é", "preface ", 1);
    // Tagged stop pieces keep third non-reasoning token uncounted.
    let pieces = [(1, "<think>"), (1, "a"), (2, "</think"), (2, ">"), (3, "b")];
    let mut steps: Vec<Step> = pieces
        .iter()
        .map(|&(t, s)| Step::Text {
            token: t,
            text: s.into(),
        })
        .collect();
    steps.push(done("", 3));
    check_slot_think(&steps_slot(steps, true, parser), "a", "b", 2);
}
fn check_xml_tool_case(
    close_pat: &str,
    tag_pat: &str,
    pieces: &[&str],
    want_args: &[Value],
    want_content: &str,
) {
    let tool_cfg = json!({"response_template": {"fields": {"tool_calls": {
        "open_pattern": r"<tool_call>\s*<function=(?P<name>[^>\n]+)>",
        "close_pattern": close_pat,
        "content": "xml-inline",
        "content_args": {"tag_pattern": tag_pat},
        "transform": {"type": "function", "function": {"name": "{name}", "arguments": "{content}"}},
    }}}})
    .to_string();
    let mock = Arc::new(MockGenerator::saying(pieces));
    let slot = loaded_with(&mock, true, ResponseParser::from_config(&tool_cfg).unwrap());
    let body = json!({"messages": [{"role": "user", "content": "hi"}],
        "tools": [{"type": "function", "function": {"name": "ping"}}],
        "tool_choice": "auto", "parallel_tool_calls": true});
    let (status, got) = json(&slot, "/v1/chat/completions", Some(body.clone()));
    assert!(status == 200 && got["choices"][0]["message"]["content"] == want_content);
    let calls = got["choices"][0]["message"]["tool_calls"]
        .as_array()
        .unwrap();
    assert_eq!(calls.len(), want_args.len());
    for (call, want) in calls.iter().zip(want_args) {
        let raw = call["function"]["arguments"].as_str().unwrap();
        assert!(
            call["function"]["name"] == "ping"
                && &serde_json::from_str::<Value>(raw).unwrap() == want
        );
    }
    let (s_status, sse) = stream(&slot, "/v1/chat/completions", body);
    let ([content, _], args) = streamed(&sse, want_args.len());
    assert!(s_status == 200 && content == want_content);
    for ((raw, _), want) in args.iter().zip(want_args) {
        assert_eq!(&serde_json::from_str::<Value>(raw).unwrap(), want);
    }
}
/// Streamed text and reasoning, and each call's arguments and chunks.
fn streamed(sse: &str, calls: usize) -> ([String; 2], Vec<(String, usize)>) {
    let mut text = [String::new(), String::new()];
    let mut args = vec![(String::new(), 0); calls];
    for v in events(sse) {
        let delta = &v["choices"][0]["delta"];
        for (out, key) in text.iter_mut().zip(["content", "reasoning_content"]) {
            if let Some(piece) = delta[key].as_str() {
                out.push_str(piece);
            }
        }
        for item in delta["tool_calls"].as_array().into_iter().flatten() {
            let i = item["index"].as_u64().unwrap() as usize;
            if let Some(a) = item["function"]["arguments"].as_str() {
                args[i].0.push_str(a);
                args[i].1 += usize::from(item["function"]["name"].is_null());
            }
        }
    }
    (text, args)
}
fn check_lookahead_tools() {
    let implicit = r"<parameter=(?P<key>[^>\n]+)>\n?(?P<value>.*?)\n?(?:</parameter>|(?=<parameter=)|(?=</function>))";
    let explicit = r"<parameter=(?P<key>[^>\n]+)>\n?(?P<value>.*?)\n?</parameter>";
    let loose = r"<parameter=(?P<key>[^>]+)>(?P<value>.*?)(?:</parameter>|$)";
    let ahead =
        r"[<]parameter=(?P<key>[^>]+)>(?P<value>.*?)(?:</parameter>|(?=</function></tool_call>))";
    let lines: &[&str] = &[
        "<tool_call>\n<function=ping>\n<parameter=x>1</parameter>\n</function>\n</tool_call>",
        "\n<tool_call>\n<function=ping>\n<parameter=x>2</parameter>\n</function>\n</tool_call> All done.",
    ];
    let closed: &[&str] = &[
        "<tool_call><function=ping><parameter=x>1</parameter></function></tool_call>",
        "\n<tool_call><function=ping><parameter=x>2</parameter></function></tool_call>",
        " All done.",
    ];
    let bare: &[&str] = &[
        "<tool_call><function=ping><parameter=x>1</function></tool_call>",
        "\n<tool_call><function=ping><parameter=x>2</function></tool_call>",
        " All done.",
    ];
    let mixed: &[&str] = &[
        "<tool_call><function=ping><parameter=y>2</parameter><parameter=x>1</function></tool_call> All done.",
    ];
    let open: &[&str] = &[
        "<tool_call><function=ping><parameter=y>2</parameter><parameter=x>1</function>",
        "</tool_call> All done.",
    ];
    let two: &[Value] = &[json!({"x": 1}), json!({"x": 2})];
    let one: &[Value] = &[json!({"y": 2, "x": 1})];
    let (behind, closer) = (
        r"(?<=</parameter></function>)</tool_call>",
        "</function></tool_call>",
    );
    let (done, kept) = ("\n All done.", "</function></tool_call> All done.");
    let digit = r"(?<=[0-9])</function></tool_call>";
    for (close_pat, tag_pat, pieces, want, content) in [
        ("</tool_call>(?!-literal)", explicit, lines, two, done),
        (behind, explicit, closed, two, done),
        (closer, implicit, bare, two, done),
        (r"[<]/function></tool_call>", implicit, bare, two, done),
        (digit, implicit, bare, two, done),
        (closer, loose, mixed, one, " All done."),
        (r"(?=</function>)", ahead, open, one, kept),
    ] {
        check_xml_tool_case(close_pat, tag_pat, pieces, want, content);
    }
}
fn check_think_cases() {
    let spaced: &[&str] = &["<think>plan</think> ", "The ", "answer ", "is ", "42.", ""];
    let tight: &[&str] = &["<think>plan</think>", "The ", "answer ", "is ", "42.", ""];
    let split: &[&str] = &["<think>plan", "", "é", " more</think>answer", ""];
    let analysis: &[&str] = &["<think>plan</think> ", "</analysis>answer", ""];
    let five: &[&str] = &[
        "<think>one</think> <think>two",
        " three",
        " four",
        " five</think>",
        "answer",
        "",
    ];
    let raw: &[&str] = &["<think>raw</think> first", " end</think>answer", ""];
    let closed: &[&str] = &["<think>plan</think>", "</analysis>answer", ""];
    let literal = [&["<end>-literal <think>plan"], &split[1..]].concat();
    let (not_lit, not_any) = ("</think>(?!-literal)", "</think>(?!.*-literal)");
    let either = "</think>\\s*</analysis>|</think>(?!-literal)";
    let maybe = "</think>(?:\\s*</analysis>)?(?!-literal)";
    let not_raw = r"</think\s*>(?<!raw</think>)";
    let (both, lit) = ("</think></analysis>|</think>", "<end>-literal answer");
    let (end, answer) = (Some("<end>(?!.*literal)"), " The answer is 42.");
    for (pat, content, pieces, reason, want, tokens) in [
        (not_lit, None, spaced, "plan", answer, 1),
        (not_lit, None, tight, "plan", &answer[1..], 1),
        (not_any, None, spaced, "plan", answer, 1),
        (either, None, &analysis[..2], "plan", "answer", 2),
        ("</think>", None, split, "plané more", "answer", 4),
        (not_any, None, five, "onetwo three four five", " answer", 4),
        (maybe, None, analysis, "plan", "answer", 2),
        (not_raw, None, raw, "raw</think> first end", "answer", 2),
        (both, None, closed, "plan", "answer", 2),
        ("</think>", end, &literal[..], "plané more", lit, 4),
    ] {
        check_think_with_content(pat, content, pieces, reason, want, tokens);
    }
    check_stop_tail_usage();
}
#[test]
fn lookahead_closer_usage() {
    check_think_cases();
    check_lookahead_tools();
}
#[test]
fn chat_logprobs_content() {
    use tessera_tasks::api::{StepLogprob, TopLogprob};
    let cfg = json!({"response_template": {"fields": {}}}).to_string();
    let parser = ResponseParser::from_config(&cfg).unwrap().unwrap();
    let top = |tok: &str, logprob: f32| TopLogprob {
        id: 1,
        token: tok.into(),
        bytes: tok.as_bytes().to_vec(),
        logprob,
    };
    let entry = |tok: &str, lp: f32| StepLogprob {
        id: 1,
        token: tok.into(),
        bytes: tok.as_bytes().to_vec(),
        logprob: lp,
        top_logprobs: vec![top(tok, lp), top("x", -1.5)],
    };
    let steps = vec![
        Step::Logprob(entry("hi", -0.2)),
        token(1, "hi"),
        done("", 1),
    ];
    let slot = steps_slot(steps, true, parser);
    let req = json!({"messages": [{"role": "user", "content": "hi"}], "logprobs": true, "top_logprobs": 2});
    let (status, got) = json(&slot, "/v1/chat/completions", Some(req.clone()));
    let content = got["choices"][0]["logprobs"]["content"].as_array().unwrap();
    assert!(status == 200 && content.len() == 1 && content[0]["token"] == "hi");
    assert_eq!(content[0]["top_logprobs"].as_array().unwrap().len(), 2);
    let (s_status, sse) = stream(&slot, "/v1/chat/completions", req);
    assert!(s_status == 200 && sse.contains("top_logprobs"));
}
/// Thinking off ends the prompt by tools, and budgets resolve.
#[test]
fn thinking_off_prefills() {
    let generator = Arc::new(MockGenerator::saying(&["Yes.<|end_message|>"]));
    let slots = [None, Some(32)].map(|flag| inkling(&generator, "none", flag));
    let heard = |at: usize, path: &str, body: Value| {
        let got = call(&slots[at], path, Some(body)).1;
        let asked = generator.took();
        let prompt = MockTokens.decode(&generator.prompt.lock().unwrap());
        (prompt, got, asked.thinking_budget)
    };
    let said = json!([{"role": "user", "content": "hi"}]);
    let ping = json!([{"type": "function", "function": {"name": "ping"}}]);
    let chat = "/v1/chat/completions";
    let text = "0 hi<|message_model|><|content_text|>";
    let routes = [
        (chat, json!({"messages": said}), ping.clone()),
        (
            "/v1/responses",
            json!({"input": "hi"}),
            json!([{"type": "function", "name": "ping"}]),
        ),
        (
            "/v1/messages",
            json!({"max_tokens": 4, "messages": said}),
            json!([{"name": "ping"}]),
        ),
    ];
    for (path, mut body, tools) in routes {
        let (prompt, got, budget) = heard(0, path, body.clone());
        let clean = got.contains("\"Yes.\"") && !got.contains("end_message");
        assert!(
            prompt.ends_with(text) && clean && budget.is_none(),
            "{prompt} {got}"
        );
        body["tools"] = tools;
        let (prompt, _, budget) = heard(0, path, body.clone());
        assert!(prompt.ends_with("0 hi") && budget == Some(96), "{prompt}");
        assert_eq!(heard(1, path, body.clone()).2, Some(32));
        body["thinking_budget"] = json!(0);
        assert_eq!(heard(1, path, body).2, Some(0));
    }
    let low = json!({"messages": said, "tools": ping, "reasoning_effort": "low"});
    let (prompt, _, budget) = heard(0, chat, low);
    assert!(prompt.ends_with("0.2 hi") && budget.is_none());
    for (raw, want) in [
        (json!("2048"), Some(2048)),
        (json!(" 0 "), Some(0)),
        (json!(null), None),
    ] {
        let body = json!({"messages": said, "thinking_budget": raw});
        assert_eq!(heard(0, chat, body).2, want);
    }
    for bad in [
        json!(-1),
        json!(1.5),
        json!("-1"),
        json!("1.5"),
        json!("x"),
        json!(""),
        json!(true),
    ] {
        let body = json!({"messages": said, "thinking_budget": bad});
        assert_eq!(call(&slots[0], chat, Some(body)).0, 400);
    }
}
