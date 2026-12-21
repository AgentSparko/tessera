use crate::{api::ToolChoice as C, api::*, guided::Guides, tool_lark::build_forced_lark as b};
use serde_json::json;
use tessera_chat::ResponseParser as Rp;

#[test]
fn tool_lark_spec() {
    struct Stub;
    impl Guides for Stub {
        fn guide(&self, _: &Format) -> Result<Box<dyn tessera_engine::Guide>, crate::Error> {
            Err("x".into())
        }
    }
    let load = |n| {
        let t = std::fs::read_to_string(format!("../chat/formats/{n}.json")).unwrap();
        let c = format!(r#"{{"response_template":{t}}}"#);
        let p = Rp::from_config(&c).unwrap().unwrap();
        let g = p.tool_grammar().unwrap();
        (p, g)
    };
    assert!(Stub.special_id("<eos>").is_none() && Stub.lark_subspan("start: \"a\"", false).is_err());
    let p = json!({"type":"object","properties":{"n":{"type":"integer"}},"required":["n"],"additionalProperties":false});
    let mk = |n: &str, parameters, strict| ToolSpec {
        name: n.into(),
        parameters,
        strict,
    };
    let ts = [mk("ping", Some(p), true), mk("echo", None, false)];
    let (q, mut mg, ds) = (load("qwen3").1, load("mistral5").1, load("deepseek").1);
    let (req, fp) = (C::Required, C::Function("ping".into()));
    let no = |g: &_, t: &_, c: &_| b(g, t, c, true, |_| None).is_none();
    let nf = |n| no(&load(n).1, &ts, &req);
    assert!(no(&mg, &[mk("a[b", None, true)], &req) && no(&ds, &[mk("a<b", None, true)], &req));
    mg.call_prefix = None;
    assert!(no(&q, &ts, &C::Auto) && no(&q, &ts[1..], &req) && nf("qwen35") && nf("gemma4"));
    assert!(no(&mg, &ts, &req) && no(&q, &ts, &C::Function("echo".into())) && nf("muse_glimmer"));
    let bf = b(&q, &[mk("ping", None, true)], &fp, true, |_| None).unwrap();
    assert!(bf.grammar.contains(r#"{"type":"object"}"#));
    let (em, ce, sp, ar) = ("<|end_message|>", "<｜tool▁call▁end｜>", "<｜tool▁sep｜>", "[ARGS]");
    let (tc, j) = ("</tool_call>", r#"{"n": 7}"#);
    let w = r#"{"name": "ping", "arguments": {"n":7}}"#;
    let ik = r#"{"name":"ping","args":{"n":7}}"#;
    let fc = format!("```json\n{j}\n```{ce}");
    #[cfg(feature = "guided")]
    let g: Box<dyn Guides> = {
        let mut voc = json!({"Ġ": 94, "Ċ": 95});
        (33..127u8).for_each(|c| voc[(c as char).to_string()] = json!(c - 33));
        let doc = json!({"version":"1.0","added_tokens":[{"id":96,"content":"<eos>","special":true,"single_word":false,"lstrip":false,"rstrip":false,"normalized":false},{"id":97,"content":em,"special":true,"single_word":false,"lstrip":false,"rstrip":false,"normalized":false},{"id":98,"content":ce,"special":true,"single_word":false,"lstrip":false,"rstrip":false,"normalized":false},{"id":99,"content":sp,"special":true,"single_word":false,"lstrip":false,"rstrip":false,"normalized":false},{"id":100,"content":ar,"special":true,"single_word":false,"lstrip":false,"rstrip":false,"normalized":false}],"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true},"decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true},"model":{"type":"BPE","vocab":voc,"merges":[]}});
        let bytes = serde_json::to_vec(&doc).unwrap();
        Box::new(tessera_grammar::Vocab::new(&bytes, &[96], 128).unwrap())
    };
    #[cfg(not(feature = "guided"))]
    let g: Box<dyn Guides> = Box::new(Stub);
    for (fmt, ft, rt) in [
        ("qwen3", format!("{j}}}{tc}"), format!("{w}\n{tc}")),
        ("mistral5", j.into(), format!("ping{ar}{j}")),
        ("deepseek", fc, format!("ping{sp}{j}{ce}")),
        ("granite", format!("{j}}}"), format!("[{w}]")),
        ("smollm2", format!("{j}}}{tc}"), format!("[{w}]{tc}")),
        ("inkling2", format!("{j}}}{em}"), format!("{ik}{em}")),
    ] {
        let (p, spec) = load(fmt);
        for (ch, nm, tail) in [(&fp, Some("ping"), ft), (&req, None, rt)] {
            let fl = b(&spec, &ts, ch, fmt != "granite", |t| g.special_id(t)).unwrap();
            assert!(fl.stop_on_accept == spec.close.is_empty() && fl.grammar.contains("%json "));
            #[cfg(feature = "guided")]
            {
                let mut m = g.lark_subspan(&fl.grammar, fl.stop_on_accept).unwrap();
                let (mut k, mut s) = (m.fork(), tail.as_str());
                assert!(!m.allowed().unwrap().allows(0) && !m.fork().forced().contains(&0));
                while let Some(&x) = s.as_bytes().first() {
                    let h = [em, ce, sp, ar].iter().position(|t| s.starts_with(t));
                    let c = u32::from(x.wrapping_sub(33)).min(95 - u32::from(x == 32));
                    let (i, n) = h.map_or((c, 1), |i| (97 + i as u32, [em, ce, sp, ar][i].len()));
                    let a = m.allowed().unwrap();
                    assert!(!(fmt == "granite" && *ch == req && s.len() == 1) || !a.allows(11));
                    assert!(a.allows(i) && !m.finished() && m.accept(i).and(k.accept(i)).is_ok());
                    s = &s[n..];
                }
                let full = format!("{}{tail}", p.call_prefix_for(nm, false, false).unwrap());
                let c = p.parse_in(&full, true, false, false, true).tool_calls;
                assert!(m.finished() && k.finished() && c.len() == 1);
                assert!(c[0].function.name == "ping" && c[0].function.arguments == json!({"n": 7}));
            }
            #[cfg(not(feature = "guided"))]
            let _ = (&p, nm, &tail);
        }
    }
}
