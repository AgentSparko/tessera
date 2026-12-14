use super::pattern::TagDelims;
use serde_json::Value;
use tessera_chat_formats as _;

#[test]
fn tag_inline_flags() {
    let base = r"<parameter=(?P<key>[^>]+)>(?P<value>.*?)</parameter>";
    assert!(TagDelims::from_pattern(&format!("(?s){base}")).is_some());
    for name in ["qwen35", "glm53", "deepseek_v41"] {
        let format = crate::FORMATS.iter().find(|f| f.name == name);
        let v: Value = serde_json::from_str(format.expect(name).json).unwrap();
        let pat = v["fields"]["tool_calls"]["content_args"]["pattern"]
            .as_str()
            .unwrap();
        let compiled = if pat.starts_with("(?") {
            pat.to_string()
        } else {
            format!("(?s){pat}")
        };
        assert!(TagDelims::from_pattern(&compiled).is_some(), "{compiled}");
    }
    for prefix in ["(?is)", "(?i)", "(?-s)", "(?U)", "(?x)", "(?m)", "(?s)(?i)"] {
        let pat = format!("{prefix}{base}");
        assert!(TagDelims::from_pattern(&pat).is_none(), "{pat}");
    }
    assert!(
        TagDelims::from_pattern(r"(?s)<parameter=(?P<key>(?i)[^>]+)>(?P<value>.*?)</parameter>")
            .is_none()
    );
}

#[test]
fn tag_capture_allowlist() {
    let allowed = [
        r"(?s)<parameter=(?P<key>[^>\n]+)>\n?(?P<value>.*?)\n?</parameter>",
        r"(?s)<parameter=(?P<key>[^>]+)>(?P<value>.*?)</parameter>",
        r"<arg_key>(?P<key>[\s\S]*?)</arg_key>\s*<arg_value>(?P<value>[\s\S]*?)</arg_value>",
        r"(?s)<parameter=(?P<key>[^>]+)>(?P<value>.*?)(?:</parameter>|STOP)",
    ];
    for pat in allowed {
        assert!(TagDelims::from_pattern(pat).is_some(), "{pat}");
    }
    let rejected = [
        r#"(?s)<parameter=(?P<key>[^>]+)>(?P<value>"[^"]*")</parameter>"#,
        r"(?s)<parameter=(?P<key>[^>]+)>(?P<value>.*)</parameter>",
        r"(?s)<parameter=(?P<key>[^>]+)>(?P<value>.+)</parameter>",
        r"(?s)<parameter=(?P<key>[^>]+)>(?P<value>.+?)</parameter>",
        r"(?s)<parameter=(?P<key>[^>]+)>(?P<value>[^<]+)</parameter>",
        r"(?s)<parameter=(?P<key>[^>]+)>(?P<value>\w+)</parameter>",
        r"(?s)<parameter=(?P<key>[^>]+)>(?P<value>[\s\S]*)</parameter>",
        r"<parameter=(?P<key>[^>]+)>(?P<value>.*?)</parameter>",
        r"(?s)<parameter=(?P<key>\w+)>(?P<value>.*?)</parameter>",
        r"(?s)<parameter=(?P<key>[^>\s]+)>(?P<value>.*?)</parameter>",
        r"(?s)<parameter=(?P<key>[^<]+)>(?P<value>.*?)</parameter>",
        r"(?s)<parameter=(?P<key>[^>]+)</key>(?P<value>.*?)</parameter>",
        r"(?s)<parameter=(?P<key>[^>]+)>\s*(?P<value>.*?)</parameter>",
        r"(?s)<parameter=(?P<key>.+?)>(?P<value>.*?)</parameter>",
        r"(?s)<parameter=(?P<key>[\s\S]+?)>(?P<value>.*?)</parameter>",
        r"(?s)<k=(?P<key>[^>]+)>\s*<v>(?P<value>.*?)</v>",
        r"<arg_key>(?P<key>[\s\S]*?)</arg_key>\s* <arg_value>(?P<value>[\s\S]*?)</arg_value>",
        r"(?s)<parameter=(?P<key>[^>]+)>(?P<value>.*?)</parameter>|STOP",
        r"(?s)<parameter=(?P<key>[^>]+)>\n?(?P<value>.*?)\n</parameter>",
        r"(?s)<parameter=(?P<key>[^>]+)>\n?(?P<value>.*?)(?:\n</parameter>|\n</p>)",
    ];
    for pat in rejected {
        assert!(TagDelims::from_pattern(pat).is_none(), "{pat}");
    }
}

#[test]
fn forced_call_syntax() {
    let raw = |n: &str| crate::FORMATS.iter().find(|f| f.name == n).unwrap().json;
    let parse = |j: &str| {
        let cfg = format!(r#"{{"response_template":{j}}}"#);
        super::ResponseParser::from_config(&cfg).unwrap().unwrap()
    };
    let chk = |j: &str, name: Option<&str>, ok: &str, bad: &str| {
        let p = parse(j);
        let pref = p.call_prefix(name).unwrap();
        let run = |g: &str| p.valid_forced_reply(&pref, &format!("{pref}{g}"), false, false, true);
        for g in ok.split('\t') {
            assert!(run(g), "{g}");
        }
        for g in bad.split('\t') {
            assert!(!run(g), "{g}");
        }
    };
    let (s, f) = (Some("go"), |n, a, o: &str, b: &str| chk(raw(n), a, o, b));
    let ga = "\n<arg_key>x</arg_key><arg_value>1</arg_value></tool_call>";
    let gb = "\t\n\t\nfree\t\nfree</tool_call>\t</function></tool_call>\t\n<tool_call>other<arg_key>x</arg_key><arg_value>1</arg_value></tool_call>\t\n<arg_key>x</arg_key><arg_value>1</arg_value>\n<tool_call>other</tool_call>";
    f("glm53", s, &format!("</tool_call>\t{ga}"), gb);
    let qa = "\n<parameter=x>1</parameter>\n</function>\n</tool_call>";
    let qb = "\t\nfree</tool_call>\t\nfree</function></tool_call>\t\n<parameter=x>1</parameter>\n<tool_call>other</tool_call>";
    f("qwen35", s, &format!("</function>\n</tool_call>\t{qa}"), qb);
    let q35a = "<function=go></function></tool_call>\t<function=go><parameter=x>1</parameter></function></tool_call>";
    f(
        "qwen35",
        None,
        q35a,
        "<function=go>free</function></tool_call>",
    );
    let hyb = "</function></tool_call:opensource>\t\n";
    f("hy4", s, "</tool_call:opensource>", hyb);
    let ds = "{\"x\":1}<｜tool▁call▁end｜>\t```json\n{\"x\":1}```<｜tool▁call▁end｜>\t{\"x\":1}\u{00a0}<｜tool▁call▁end｜>";
    let dsb = "\tfree\tfalse\tnull\t{\"x\":\"<｜tool▁call▁end｜>\"}\n<｜tool▁call▁end｜>\t{\"x\":1}\n<｜tool▁call▁e\t{\"x\":1}\u{00a0}";
    f("deepseek", s, ds, dsb);
    let d41 = "</｜DSML｜ invoke>\n</｜DSML｜ calls>\t<｜DSML｜ parameter name=\"p\" string=\"true\">8443</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"o\" string=\"false\">{\"s\":\"</｜DSML｜ parameter>\"}</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
    f(
        "deepseek_v41",
        s,
        d41,
        "\tfree\tfree</｜DSML｜ invoke>\n</｜DSML｜ calls>",
    );
    f(
        "deepseek_v41",
        None,
        " name=\"go\">\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
        " name=\"go\">\nfree</｜DSML｜ invoke>",
    );
    f(
        "gemma4",
        s,
        "{x:<|\"|>1<|\"|>}<tool_call|>\t{x:<|\"|>a <tool_call|> b<|\"|>}<tool_call|>\t{x:\"text <tool_call|> text\"}<tool_call|>\t{x:\"a \\\"<tool_call|>\\\" b\"}<tool_call|>",
        "\nfree text\tfalse",
    );
    f("gemma4", None, "go{}<tool_call|>", "go\nfree text");
    let im = "{\"x\":\"<|im_end|>\"}}</tool_call>";
    let cl = "{\"x\":\"</tool_call>\"}}</tool_call>";
    let m_ok = "{}}</tool_call><tool_call>\n{\"name\":\"go\",\"arguments\":{\"x\":1}}</tool_call>";
    let m_b = "{}}</tool_call><tool_call>\n{\"name\":\"go\",\"arguments\":{\"x\":\"</tool_call>\"}}</tool_call>";
    let m_f = "{}}</tool_call>\n<tool_call>\nfree text</tool_call>\t{}}</tool_call>\n<tool_call>\n{\"name\":\"go\",\"argu\t{}}</tool_call><tool_call>\n{\"arguments\":{\"x\":1},\"name\":\"go\"}</tool\t{},\"function\":{\"name\":\"other\",\"arguments\":{\"x\":1}}}</tool_call>\t{},\"name\":\"other\",\"arguments\":{\"x\":1}}</tool_call>\t{},\"arguments\":{\"x\":1}}</tool_call>";
    let q3o = format!(
        "{{}}}}\t{{}}}}\n</tool_call>\t{{}}}}\n</tool\t{{}},\"id\":\"c1\"}}</tool_call>\t{{}},\"type\":\"custom\"}}</tool_call>\t{im}\t{m_ok}"
    );
    let q3b = format!(
        "{{\tfree\t\"s\"}}\tnull}}\t{{}}}}garbage</tool_call>\t{{}},\"id\":\"c1\",\"id\":\"c2\"}}</tool_call>\t{cl}\t{m_b}\t{m_f}"
    );
    f("qwen3", s, &q3o, &q3b);
    f(
        "qwen3",
        None,
        "{\"name\":\"go\",\"arguments\":{},\"id\":\"c1\"}</tool_call>\t{\"id\":\"c1\",\"name\":\"go\",\"arguments\":{}}</tool_call>\t{\"arguments\":{},\"name\":\"go\",\"id\":\"c1\"}</tool_call>\t{\"function\":{\"name\":\"go\",\"arguments\":{\"function\":\"ok\",\"name\":\"ok\"}}}</tool_call>",
        "{\"name\":\"go\",\"arguments\":{},\"id\":\"c1\",\"id\":\"c2\"}</tool_call>\t{\"function\":{\"name\":\"go\",\"arguments\":{},\"function\":{\"name\":\"other\"}}}</tool_call>",
    );
    let mut qs: Value = serde_json::from_str(raw("qwen3")).unwrap();
    qs["stop"] = serde_json::json!(["<|im_end|>"]);
    chk(&qs.to_string(), s, "{}}</tool_call>", im);
    let iko = "{}}\t{\"function\":\"ok\",\"name\":\"ok\"}}<|end_message|>\t{}}<|end_mess\t{}}<|end_message|><|content_text|>see <|content_invoke_tool_json|> docs<|end_message|>\t{}}<|end_message|><|content_text|>see <|content_invoke_tool_json|><|end_message|>";
    let ikb = "null}\t{}} junk\t{},\"function\":{\"name\":\"other\",\"arguments\":{}}}<|end_message|>\tnull,\"function\":{\"args\":{}}}<|end_message|>\t{\"x\":\"<|end_message|>\"}}<|end_message|>\t{}}<|end_message|><|content_text|><|content_invoke_tool_json|>{\"name\":\"go\",\"args\":{<|end_message|>\t{}}<|end_message|><|content_text|>go <|content_invoke_tool_json|>{\"name\":\"other\",\"args\":{}}<|end_mess";
    f("inkling2", s, iko, ikb);
    f(
        "inkling2",
        None,
        "{\"id\":\"c1\",\"name\":\"go\",\"args\":{\"function\":\"ok\"}}<|end_message|>",
        "{\"id\":\"c1\",\"name\":\"go\",\"args\":null}<|end_message|>\t{\"name\":\"go\",\"args\":{},\"function\":{\"name\":\"other\",\"arguments\":{}}}<|end_message|>",
    );
    let (qp, gp) = (parse(raw("qwen3")), parse(raw("glm53")));
    let qpref = qp.call_prefix(s).unwrap();
    let gq = format!("{qpref}{cl}");
    let gbad = "<tool_call>\nfree</tool_call>\n<tool_call>\n{\"name\":\"go\",\"arguments\":{}}\n</tool_call>";
    let ggarb = "<tool_call>\n{garbage}</tool_call><tool_call>\n{\"name\":\"go\",\"arguments\":{}}\n</tool_call>";
    let cut2 = format!("{qpref}{{}}}}</tool_call>\n<tool_call>\n{{\"name\":\"go\",\"argu");
    let cut_fb = format!(
        "{qpref}{{}}}}</tool_call><tool_call>\n{{\"arguments\":{{\"x\":1}},\"name\":\"go\"}}</tool"
    );
    for bad in [&gq, gbad, ggarb, &cut_fb] {
        assert!(!qp.valid_forced_reply("", bad, false, false, true));
    }
    assert!(!qp.valid_forced_reply(&qpref, &cut2, false, false, false));
    assert!(!qp.valid_forced_reply(&qpref, &cut_fb, false, false, false));
    assert!(!gp.valid_forced_reply("", "<tool_call>go\nfree text", true, false, true));
    assert!(gp.valid_forced_reply("", "<tool_call>go</tool_call>", true, false, true));
    f("granite", s, "{}}", "free\t{\tnull}\t{}}<|end_of_text|>");
    let smo = "[{\"name\":\"go\",\"arguments\":{}}]</tool_call>";
    let smb = "[]</tool_call>\t[{\"name\":\"go\",\"arguments\":null}]</tool_call>\tfree\t[{\"name\":\"go\",\"arguments\":{}}]</tool_call><tool_call>[{\"name\":\"go\",\"arguments\":{\"x\":1}}]</tool\t[{\"name\":\"go\",\"arguments\":{},\"name\":\"other\"}]</tool_call>";
    f("smollm2", None, smo, smb);
    let kp = parse(include_str!("../../../kimi/kimi_k31.json"));
    let kpref = kp.call_prefix(s).unwrap();
    let k_ok = |body: &str| {
        let m = format!("{kpref}{body}");
        assert!(kp.valid_forced_reply(&kpref, &m, false, false, true));
        assert!(kp.valid_forced_reply("", &m, false, false, true));
    };
    for cl in [
        "<|close|>argument<|sep|>",
        "<|close|>call<|sep|>",
        "<|end_of_msg|>",
    ] {
        let a = format!(
            "<|open|>argument key=\"o\" type=\"object\"<|sep|>{{\"s\":\"{cl}\"}}<|close|>argument<|sep|><|close|>call<|sep|><|close|>tools<|sep|><|end_of_msg|>"
        );
        k_ok(&a);
    }
    let kj = "<|open|>json type=\"object\"<|sep|>{\"s\":\"<|end_of_msg|>\"}<|close|>json<|sep|><|close|>call<|sep|><|close|>tools<|sep|>";
    k_ok(kj);
    let xj = r#"{"fields":{"tool_calls":{"open_pattern":"<tool_call><function=(?P<name>[^>]+)>","close_pattern":"</function>","content":"xml-inline","content_args":{"pattern":"<parameter=(?P<key>[^>]+)>(?P<value>.*?)</parameter></function></tool_call>"},"transform":{"type":"function","function":{"name":"{name}","arguments":"{content}"}}}}}"#;
    let xr =
        "<tool_call><function=ping><parameter=x>1</parameter></function></tool_call> All done.";
    assert!(parse(xj).valid_forced_reply("", xr, false, false, true));
    for row in [
        r#"{"fields":{"tool_calls":{"open":"<tool>","close":"</tool>","content":"json","transform":{"id":"{content.id}","type":"function","function":{"name":"{content.name}","arguments":"{content.arguments}"}}}}}@@{"id":"t","name":"go","arguments":{}}</tool>@@{"id":"t","name":"other","name":"go","arguments":{}}</tool>||{"id":"t","name":"go"}</tool>||{"id":"t","name":"go","arguments":null}</tool>"#,
        r#"{"fields":{"tool_calls":{"open":"<tool>","close":"</tool>","content":"json","transform":{"id":"{content.id}","function":"{content.payload}"}}}}@@{"id":"t","payload":{"name":"go","arguments":{}}}</tool>@@{"id":"t","payload":{"name":"go"}}</tool>||{"id":"t","payload":{"name":"go","arguments":null}}</tool>||{"id":"t","payload":{"name":"other","name":"go","arguments":{}}}</tool>"#,
        r#"{"fields":{"tool_calls":{"open":"<tool>","close":"</tool>","content":"json","transform":{"id":"{content.id}","function":{"name":"{content.meta.name}","arguments":"{content.payload.args}"}}}}}@@{"meta":{"name":"go"},"payload":{"args":{}},"id":"t"}</tool>@@{"meta":{"name":"other","name":"go"},"payload":{"args":{}},"id":"t"}</tool>||{"meta":{"name":"go"},"payload":{"args":null},"id":"t"}</tool>"#,
        r#"{"fields":{"tool_calls":{"open":"<tool>","close":"</tool>","content":"json","transform":{"function":{"name":"{content.function.name}","arguments":"{content.function.arguments}"}}}}}@@{"function":{"name":"go","arguments":{"function":"ok","name":"ok"}}}</tool>@@{"name":"other","arguments":{},"function":{"name":"go","arguments":{}}}</tool>||{"function":{"name":"go","arguments":{},"function":{"name":"other"}}}</tool>"#,
        r#"{"fields":{"tool_calls":{"open":"<tool>","close":"</tool>","content":"json","transform":"{content.payload}"}}}@@{"payload":{"function":{"name":"go","arguments":{"x":1}}}}</tool>||{"payload":[{"name":"go","arguments":{"x":1}}]}</tool>@@{"payload":{"arguments":{},"function":{"name":"go","arguments":null}}}</tool>||{"payload":{"arguments":{},"function":{"name":"go"}}}</tool>||{"payload":[{"name":"other","name":"go","arguments":{}}]}</tool>"#,
        r#"{"fields":{"tool_calls":{"open":"<tool>","close":"</tool>","content":"tags","content_args":{"pattern":"<k=(?P<key>[^>]+)>(?P<value>.*?)</k>","json_tag":["<json>","</json>"]},"transform":"{content.payload}"}}}@@<json>{"payload":{"name":"go","arguments":{}}}</json></tool>||<k=payload>{"name":"go","arguments":{}}</k></tool>@@<json>{"payload":{"name":"go","arguments":null}}</json></tool>||<json>{"payload":{"name":"other","name":"go","arguments":{}}}</json></tool>||<k=payload>{"name":"other","name":"go","arguments":{}}</k></tool>"#,
        r#"{"fields":{"tool_calls":{"open":"<tool>","close":"</tool>","content":"tags","content_args":{"pattern":"<k=(?P<key>[^>]+)>(?P<value>.*?)</k>"}}}}@@<k=name>go</k><k=arguments>{}</k></tool>@@</tool>||<k=name>go</k><k=arguments>null</k></tool>||<k=name>go</k></tool>||<k=name>other</k><k=name>go</k><k=arguments>{}</k></tool>"#,
        r#"{"fields":{"tool_calls":{"open":"<tool>","close":"</tool>","content":"text","transform":{"name":"go","arguments":"{content}"}}}}@@{"x":1}</tool>@@null</tool>||free</tool>"#,
        r#"{"fields":{"tool_calls":{"open":"<tool>","close":"</tool>","content":"json","transform":{"name":"go","arguments":{"query":"{content}"}}}}}@@"abc"</tool>||42</tool>@@free</tool>"#,
        r#"{"fields":{"tool_calls":{"open":"<tool>","close":"</tool>","content":"json","transform":"{content.}"}}}@@{"":{"name":"go","arguments":{}}}</tool>@@{"":{"name":"other","name":"go","arguments":{}}}</tool>"#,
        r#"{"fields":{"tool_calls":{"open":"<tool>","close_pattern":"[<]/tool>","content":"tags","content_args":{"pattern":"<k=(?P<key>[^>]+)>(?P<value>.*?)</k>"}}}}@@<k=name>go</k><k=arguments>{}</k></tool>@@<k=name>go</k><k=arguments>{}</k><k=name>other"#,
        r#"{"fields":{"tool_calls":{"open":"<tool>","close_pattern":"</tool>(?!-literal)","content":"json"}}}@@{"name":"go","arguments":{}}</tool>@@{"name":"go","arguments":{}}</tool>-literal junk"#,
        r#"{"fields":{"tool_calls":{"open":"<tool>","close_pattern":"<\\|end>(?!-literal)","content":"tags","content_args":{"pattern":"<k=(?P<key>[^>]+)>(?P<value>.*?)</k>","xtml_attrs":true,"json_tag":["<json>","</json>"]}}}}@@<json>{"name":"go","arguments":{}}</json><|end>@@<json>{"name":"go","arguments":{}}<|end>-literal junk||<json>{"name":"go","arguments":{}}</json><|end>-literal junk"#,
        r#"{"fields":{"tool_calls":{"open_pattern":"<tool_call>(?P<name>[^<\\s]+)(?=\\s|<)","close":"</tool_call>","content":"tags","content_args":{"pattern":"<arg_key>(?P<key>.*?)</arg_key><arg_value>(?P<value>.*?)</arg_value>"},"transform":{"type":"function","function":{"name":"{name}","arguments":"{content}"}}}}}@@go</tool_call>@@go free</tool_call>"#,
        r#"{"fields":{"tool_calls":{"open_pattern":"<tool_call>(?P<name>[^<\\s]+)(?=\\s|<)","close_pattern":"[<]/tool_call>","content":"tags","content_args":{"pattern":"<arg_key>(?P<key>.*?)</arg_key><arg_value>(?P<value>.*?)</arg_value>"},"transform":{"type":"function","function":{"name":"{name}","arguments":"{content}"}}}}}@@go </tool_call>@@go</tool_call>||go free</tool_call>"#,
        r#"{"fields":{"tool_calls":{"open_pattern":"<tool_call>(?P<name>[^<\\s]+)(?=\\s|$)","close":"</tool_call>","content":"tags","content_args":{"pattern":"<arg_key>(?P<key>.*?)</arg_key><arg_value>(?P<value>.*?)</arg_value>"},"transform":{"type":"function","function":{"name":"{name}","arguments":"{content}"}}}}}@@go</tool_call>@@go free</tool_call>"#,
        r#"{"fields":{"tool_calls":{"open_pattern":"<tool_call>(?P<name>[^<\\s]+)(?=\\s|$)","close_pattern":"[<]/tool_call>","content":"tags","content_args":{"pattern":"<arg_key>(?P<key>.*?)</arg_key><arg_value>(?P<value>.*?)</arg_value>"},"transform":{"type":"function","function":{"name":"{name}","arguments":"{content}"}}}}}@@go</tool_call>@@go free</tool_call>"#,
        r#"{"fields":{"tool_calls":{"open_pattern":"<tool_call>(?P<name>\\w+(?:-\\w+(?=\\s|$))?)","close":"</tool_call>","content":"tags","content_args":{"pattern":"<arg_key>(?P<key>[a-z]+)</arg_key><arg_value>(?P<value>.*?)</arg_value>"},"transform":{"type":"function","function":{"name":"{name}","arguments":"{content}"}}}}}@@go-now</tool_call>@@go-now free</tool_call>"#,
        r#"{"fields":{"tool_calls":{"open_pattern":"<tool_call>(?P<name>\\w+(?:-\\w+(?=\\s|$))?)","close_pattern":"[<]/tool_call>","content":"tags","content_args":{"pattern":"<arg_key>(?P<key>[a-z]+)</arg_key><arg_value>(?P<value>.*?)</arg_value>"},"transform":{"type":"function","function":{"name":"{name}","arguments":"{content}"}}}}}@@go-now</tool_call>@@go-now free</tool_call>"#,
        r#"{"fields":{"tool_calls":{"open_pattern":"<tool_call>(?P<name>\\w+(?:-\\w+(?=\\s|$))?)","close":"</tool_call>","content":"tags","content_args":{"pattern":"<arg_key>(?P<key>.*?)</arg_key><arg_value>(?P<value>.*?)</arg_value>"},"transform":{"type":"function","function":{"name":"{name}","arguments":{"params":"{content}"}}}}}}@@go-now</tool_call>@@go-now free</tool_call>"#,
        r#"{"fields":{"tool_calls":{"open_pattern":"<tool_call>(?P<name>\\w+(?:-\\w+(?=\\s|$))?)","close_pattern":"[<]/tool_call>","content":"tags","content_args":{"pattern":"<arg_key>(?P<key>.*?)</arg_key><arg_value>(?P<value>.*?)</arg_value>"},"transform":{"type":"function","function":{"name":"{name}","arguments":{"params":"{content}"}}}}}}@@go-now</tool_call>@@go-now free</tool_call>"#,
        r#"{"fields":{"tool_calls":{"open_pattern":"<t>(?P<name>\\w+(?:-\\w+(?=<k>.*</v>$))?)","close":"</t>","content":"tags","content_args":{"pattern":"<k>(?P<key>.*?)</k><v>(?P<value>.*?)</v>"},"transform":{"name":"{name}","arguments":"{content}"}}},"stop":["<end>"]}@@go-now<k>x</k><v>1</v>@@go-now<k>x</k><v>1</v><end>||go-now<k>x</k><v>1</v></t>"#,
    ] {
        let mut p = row.split("@@");
        let (j, ok, bad) = (p.next().unwrap(), p.next().unwrap(), p.next().unwrap());
        chk(j, None, &ok.replace("||", "\t"), &bad.replace("||", "\t"));
    }
    let gn = parse(
        r#"{"fields":{"tool_calls":{"open_pattern":"<tool_call>(?P<name>\\w+(?:-\\w+(?=\\s|$))?)","close":"</tool_call>","content":"tags","content_args":{"pattern":"<arg_key>(?P<key>.*?)</arg_key><arg_value>(?P<value>.*?)</arg_value>"},"transform":{"type":"function","function":{"name":"{name}","arguments":{"params":"{content}"}}}}}}"#,
    );
    let g = "<tool_call>go-now</tool_call>";
    assert!(gn.valid_forced_reply("", g, false, false, true));
    assert!(gn.valid_forced_reply("<tool_call>go-now", g, false, false, true));
    assert_eq!(
        gn.parse(g, true, false).tool_calls[0].function.name,
        "go-now"
    );
    let st = parse(
        r#"{"fields":{"tool_calls":{"open_pattern":"<t>(?P<name>\\w+(?:-\\w+(?=<k>.*</v>$))?)","close":"</t>","content":"tags","content_args":{"pattern":"<k>(?P<key>.*?)</k><v>(?P<value>.*?)</v>"},"transform":{"name":"{name}","arguments":"{content}"}}},"stop":["<end>"]}"#,
    );
    assert!(!st.valid_forced_reply(
        "<t>go",
        "<t>go-now<k>x</k><v>1</v><end>",
        false,
        false,
        true
    ));
    let xl = parse(
        r#"{"fields":{"tool_calls":{"open":"<tool>","close_pattern":"<\\|end>(?!-literal)","content":"tags","content_args":{"pattern":"<k=(?P<key>[^>]+)>(?P<value>.*?)</k>","xtml_attrs":true,"json_tag":["<json>","</json>"]}}}}"#,
    );
    for raw in [
        r#"<tool><json>{"name":"go","arguments":{}}<|e"#,
        r#"<tool><json>{"name":"go","arguments":{}}</json><|"#,
    ] {
        assert_eq!(xl.parse(raw, true, false).tool_calls.len(), 1);
    }
    let mut v: Value = serde_json::from_str(raw("glm53")).unwrap();
    v["fields"]["tool_calls"]
        .as_object_mut()
        .unwrap()
        .remove("close");
    chk(
        &v.to_string(),
        s,
        "\n<arg_key>x</arg_key><arg_value>1</arg_value>",
        "\n\t\n<|endoftext|>",
    );
}
