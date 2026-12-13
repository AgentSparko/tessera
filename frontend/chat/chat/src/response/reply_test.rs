use super::reply::{Blocks, Hit, Mode, Turns};

fn walk(hits: &[Hit]) -> Vec<Mode> {
    let mut turns = Blocks::default();
    let mut mode = Mode::Text;
    let mut seen = Vec::new();
    for &hit in hits {
        mode = turns.next(mode, hit);
        seen.push(mode);
    }
    seen
}

#[test]
fn blocks_turns() {
    use Hit::*;
    use Mode::{Calls as InCalls, Closed, Text, Thinking as Think, ToolCall as Call};
    let hits = [
        Thinking, End, ToolCall, End, Calls, ToolCall, End, ToolCall, End, End,
    ];
    let want = [
        Think, Text, Call, Text, InCalls, Call, InCalls, Call, InCalls, Text,
    ];
    assert_eq!(walk(&hits), want);
    assert_eq!(
        walk(&[Calls, ToolCall, Close, End]),
        [InCalls, Call, Closed, Closed]
    );
    assert_eq!(
        walk(&[Content, End, Thinking]),
        [Mode::Content, Text, Think]
    );
}

#[test]
fn split_stop_precedence() {
    use super::json::ObjScan;
    use super::{ResponseEvent, ResponseParser};

    let spec = serde_json::json!({
        "stop": ["ABCD"],
        "fields": {
            "content": { "close": "BC" },
            "tool_calls": {
                "outer": ["<T>", "AB"],
                "open": "<C>",
                "close": "</C>",
                "content": "json"
            }
        }
    });
    let parser = ResponseParser::compile(serde_json::from_value(spec).unwrap()).unwrap();
    let run = |chunks: &[&str]| {
        let mut s = parser.stream(true, false);
        let mut out = Vec::new();
        for c in chunks {
            s.push(c, &mut out);
        }
        s.finish(&mut out);
        out.into_iter()
            .filter_map(|e| match e {
                ResponseEvent::Content(t) => Some(t),
                _ => None,
            })
            .collect::<String>()
    };
    assert_eq!(run(&["answerABC", "D"]), "answer");
    assert_eq!(run(&["<T>AB", "CDleak"]), "");

    let rev = serde_json::json!({
        "stop": ["BC"],
        "fields": {
            "content": { "open": "<R>", "close": "ABCD" },
            "tool_calls": {
                "outer": ["<T>", "ABCD"],
                "open": "<C>",
                "close": "ABCD",
                "content": "json"
            }
        }
    });
    let rev_p = ResponseParser::compile(serde_json::from_value(rev).unwrap()).unwrap();
    let run_rev = |chunks: &[&str]| {
        let mut s = rev_p.stream(true, false);
        let mut out = Vec::new();
        for c in chunks {
            s.push(c, &mut out);
        }
        s.finish(&mut out);
        out.into_iter()
            .filter_map(|e| match e {
                ResponseEvent::Content(t) => Some(t),
                _ => None,
            })
            .collect::<String>()
    };
    assert_eq!(run_rev(&["<T>ABC", "Dtail"]), "tail");
    assert_eq!(run_rev(&["<R>hiABC", "Dtail"]), "hitail");

    let mut live = rev_p.stream(true, false);
    let mut live_out = Vec::new();
    live.push(
        "<C>{\"name\":\"f\",\"arguments\":{\"a\":1}}ABCDtail",
        &mut live_out,
    );
    assert!(
        live_out
            .iter()
            .any(|e| matches!(e, ResponseEvent::ToolCallEnd))
    );
    assert!(
        live_out
            .iter()
            .any(|e| matches!(e, ResponseEvent::Content(t) if t == "tail"))
    );

    let pat = serde_json::json!({
        "stop": ["STOP"],
        "fields": { "content": { "open_pattern": "<R name=[a-zA-Z]+>", "close": "</R>" } }
    });
    let pat_p = ResponseParser::compile(serde_json::from_value(pat).unwrap()).unwrap();
    assert_eq!(
        pat_p
            .parse("<R name=123>beforeSTOPafter</R>tail", false, false)
            .content,
        "<R name=123>before"
    );
    assert_eq!(
        pat_p
            .parse("<R name=aSTOPb>after</R>tail", false, false)
            .content,
        "<R name=a"
    );

    for (raw, want) in [
        ("{\"a\":[1,{\"b\":\"}]\"}]}", true),
        ("[{\"a\":1}]", true),
        ("\"hello[EOS]world\"", true),
        ("{\"outer\":[}", false),
        ("{}x}", false),
    ] {
        let mut scan = ObjScan::default();
        scan.feed(raw);
        assert_eq!(scan.done(), want, "{raw}");
    }

    let mk = |j: &str| {
        let cfg = format!(r#"{{"response_template":{j}}}"#);
        ResponseParser::from_config(&cfg).unwrap().unwrap()
    };
    for (j, raw, want) in [
        (
            r#"{"fields":{"tool_calls":{"open":"<tool>","close_pattern":"<\\|end_[0-9]+\\|>","content":"tags","content_args":{"pattern":"<k=(?P<key>[^>]+)>(?P<value>.*?)</k>","xtml_attrs":true,"json_tag":["<json>","</json>"]}}}}"#,
            r#"<tool><json>{"name":"go","arguments":{}}</json><|end_1"#,
            1,
        ),
        (
            r#"{"fields":{"tool_calls":{"open_pattern":"<t>(?P<name>\\w+)(?=</t>)","close":"</t>","content":"tags","content_args":{"pattern":"<k=(?P<key>[^>]+)>(?P<value>.*?)</k>"},"transform":{"name":"{name}","arguments":{"p":"{content}"}}}}}"#,
            "<t>go</t>",
            0,
        ),
    ] {
        let p = mk(j);
        assert_eq!(p.parse(raw, true, false).tool_calls.len(), want);
        let (mut st, mut evs) = (p.stream(true, false), Vec::new());
        raw.chars().for_each(|c| st.push(&c.to_string(), &mut evs));
        st.finish(&mut evs);
        let n = evs
            .iter()
            .filter(|e| matches!(e, ResponseEvent::ToolCall(_)))
            .count();
        assert_eq!(n, want);
    }
    let fn_t = mk(
        r#"{"fields":{"tool_calls":{"open":"<t>","close":"</t>","content":"json","transform":{"function":{"name":"{content.function.name}","arguments":"{content.function.arguments}"}}}}}"#,
    );
    let bad = r#"<t>{"name":"other","arguments":{},"function":{"name":"go","arguments":{}}}</t>"#;
    let ok = r#"<t>{"function":{"name":"go","arguments":{"function":"ok","name":"ok"}}}</t>"#;
    for p in ["<t>", ""] {
        assert!(!fn_t.valid_forced_reply(p, bad, false, false, true));
        assert!(fn_t.valid_forced_reply(p, ok, false, false, true));
    }
    let t = std::thread::Builder::new().stack_size(2 << 20);
    t.spawn(move || {
        let fmt = |n: &str| mk(crate::FORMATS.iter().find(|f| f.name == n).unwrap().json);
        let rj = mk(r#"{"fields":{"tool_calls":{"open":"<t>","close":"</t>","content":"json","content_args":{"unquoted_keys":true}}}}"#);
        let (l, r) = ("[".repeat(1536), "]".repeat(1536));
        let d = format!("<t>{{name:\"go\",arguments:{{v:{l}0{r}}}}}</t>");
        assert_eq!(rj.parse(&d, true, false).tool_calls.len(), 1);
        let (mut st, mut evs) = (rj.stream(true, false), Vec::new());
        d.chars().for_each(|c| st.push(&c.to_string(), &mut evs));
        st.finish(&mut evs);
        assert!(evs.iter().any(|e| matches!(e, ResponseEvent::ToolCall(_))));
        let gm = fmt("gemma4");
        let pref = gm.call_prefix(Some("go")).unwrap();
        let (l, r) = ("[".repeat(2048), "]".repeat(2048));
        let full = format!("{pref}{{v:{l}{r}}}<tool_call|>");
        assert_eq!(gm.parse_in(&full, true, false, false, true).tool_calls.len(), 1);
        assert!(!gm.valid_forced_reply(&pref, &full, false, false, true));
        let dl = mk(r#"{"fields":{"tool_calls":{"open":"<t>","close":"</t>","content":"json","content_args":{"string_delims":[["[[","]]"]]}}}}"#);
        assert!(!dl.valid_forced_reply("<t>", &format!("<t>{l}</t>]]</t>"), false, false, true));
        assert!(dl.parse_forced("<t>", &format!("<t>{l}"), false, false, true).is_none());
        let ed = mk(r#"{"fields":{"tool_calls":{"open":"<t>","close":"</t>","content":"json","content_args":{"string_delims":[["",""]]}}}}"#);
        let call = r#"<t>{"name":"go","arguments":{}}</t>"#;
        assert!(ed.parse(call, true, false).tool_calls.is_empty());
        assert!(!ed.valid_forced_reply("<t>", call, false, false, true));
        let ink = fmt("inkling2");
        let h = r#"<|content_invoke_tool_json|>{"name":"go","args":{}}<|end_message|><|content_text|><|content_invoke_tool_json|>"#;
        for tail in [r#"{"name":"other","args":oops}"#, &format!("{{\"a\":{l}!")] {
            assert!(ink.parse_forced("", &format!("{h}{tail}"), false, false, true).is_none());
        }
        let tr = mk(r#"{"fields":{"tool_calls":{"open":"<t>","close":"</t>","content":"json","transform":{"name":"go","arguments":{"query":{"params":{"data":"{content}"}}}}}}}"#);
        let nest = |n, s| format!("{}{s}{}", "[".repeat(n), "]".repeat(n));
        for leaf in ["0", ""] {
            assert!(tr.parse_forced("<t>", &format!("<t>{}</t>", nest(124, leaf)), false, false, true).is_some());
            assert!(tr.parse_forced("<t>", &format!("<t>{}</t>", nest(125, leaf)), false, false, true).is_none());
        }
        let kt = mk(r#"{"fields":{"tool_calls":{"open_pattern":"<c=(?P<name>[^>]+)>","close":"</c>","content":"tags","content_args":{"pattern":"(?s)<a k=\"(?P<key>[^\"]+)\" t=\"(?P<type>[^\"]+)\">(?P<value>.*?)</a>","xtml_attrs":true},"transform":{"name":"{name}","arguments":"{content}"}}}}"#);
        let kc = |n| format!("<c=go><a k=\"x\" t=\"array\">{}</a></c>", nest(n, "0"));
        assert!(kt.parse_forced("<c=go>", &kc(126), false, false, true).unwrap().tool_calls[0].function.arguments["x"].is_array());
        for n in [127, 128, 2048] {
            assert!(kt.parse_forced("<c=go>", &kc(n), false, false, true).is_none());
        }
    })
    .unwrap()
    .join()
    .unwrap();
}
