use crate::fixtures::{StepsMock, chat_slot};
use crate::mocks::{done, json, stream, token};
use serde_json::json;
use std::sync::Arc;
use tessera_chat::ResponseParser;
use tessera_tasks::api::{Step, StepLogprob, TopLogprob};

#[test]
fn echo_and_prompt_logprobs() {
    let cfg = json!({"response_template": {"fields": {}}}).to_string();
    let parser = ResponseParser::from_config(&cfg).unwrap().unwrap();
    let top = |id: u32, tok: &str, logprob: f32| TopLogprob {
        id,
        token: tok.into(),
        bytes: tok.as_bytes().to_vec(),
        logprob,
    };
    let entry = |id: u32, tok: &str, lp: f32| StepLogprob {
        id,
        token: tok.into(),
        bytes: tok.as_bytes().to_vec(),
        logprob: lp,
        top_logprobs: vec![top(id, tok, lp), top(99, "z", -2.5)],
    };
    let steps = vec![
        Step::PromptLogprobs(vec![entry(98, "b", -0.4), entry(99, "c", -0.8)]),
        Step::Logprob(entry(100, "d", -0.2)),
        token(100, "d"),
        done("", 1),
    ];
    let mock = |steps, p| {
        chat_slot(
            Arc::new(StepsMock {
                steps,
                guides: true,
            }),
            p,
        )
    };
    let slot = mock(steps.clone(), Some(parser.clone()));
    let req = json!({"prompt": "abc", "max_tokens": 1, "echo": true, "logprobs": 0});
    let (status, got) = json(&slot, "/v1/completions", Some(req.clone()));
    let c = &got["choices"][0];
    let lps = &c["logprobs"];
    assert!(status == 200 && c["text"] == "abcd" && c.get("prompt_logprobs").is_none());
    assert!(
        lps["tokens"] == json!(["a", "b", "c", "d"]) && lps["text_offset"] == json!([0, 1, 2, 3])
    );
    assert!(lps["token_logprobs"][0].is_null() && lps["top_logprobs"][0].is_null());
    assert_eq!(lps["token_logprobs"].as_array().unwrap().len(), 4);
    assert_eq!(lps["top_logprobs"][1].as_object().unwrap().len(), 1);
    let s_slot = mock(steps, Some(parser.clone()));
    let (s_status, sse) = stream(&s_slot, "/v1/completions", req);
    assert!(
        s_status == 200
            && sse.contains("\"text\":\"abc\"")
            && sse.contains("\"text\":\"d\"")
            && sse.contains("\"text_offset\":[3]")
    );
    let (u_lp, _) = crate::echo::echo_logprobs("é", &[entry(98, "β", -0.4)], &[], 0);
    assert_eq!(u_lp["text_offset"], json!([0, 1]));
    let steps2 = vec![
        Step::PromptLogprobs(vec![entry(98, "b", -0.4), entry(99, "c", -0.8)]),
        done("", 0),
    ];
    let slot2 = mock(steps2, Some(parser));
    let req2 = json!({"prompt": "abc", "max_tokens": 0, "prompt_logprobs": 0});
    let (status2, got2) = json(&slot2, "/v1/completions", Some(req2));
    let plp = got2["choices"][0]["prompt_logprobs"].as_array().unwrap();
    assert!(status2 == 200 && plp.len() == 3 && plp[0].is_null());
    assert!(plp[1].as_object().unwrap().len() == 1 && plp[1]["98"]["decoded_token"] == "b");
    let msgs = json!([{"role": "user", "content": "hi"}]);
    for (p, b) in [
        (
            "/v1/completions",
            json!({"prompt": "abc", "prompt_logprobs": 25}),
        ),
        (
            "/v1/completions",
            json!({"prompt": "abc", "max_tokens": 0, "echo": true}),
        ),
        (
            "/v1/chat/completions",
            json!({"messages": msgs, "echo": true}),
        ),
    ] {
        assert_eq!(json(&slot2, p, Some(b)).0, 400);
    }
    let cases = [
        ("/v1/chat/completions", json!({"messages": msgs}), "[DONE]"),
        ("/v1/completions", json!({"prompt": "hi"}), "[DONE]"),
        ("/v1/responses", json!({"input": "hi"}), "response.failed"),
        (
            "/v1/messages",
            json!({"max_tokens": 4, "messages": msgs}),
            "event: error",
        ),
    ];
    for (retryable, want) in [(true, 503u16), (false, 413u16)] {
        let message = "needs 72256902400 over 60129542144".into();
        let bad = mock(vec![Step::Error { message, retryable }], None);
        for (path, body, mark) in &cases {
            let (s1, got) = json(&bad, path, Some(body.clone()));
            let (s2, sse) = stream(&bad, path, body.clone());
            let m = got["error"]["message"].as_str().unwrap_or("");
            assert!(s1 == want && m.contains("72256902400") && m.contains("60129542144"));
            assert!(s2 == 200 && sse.contains("72256902400") && sse.contains(mark));
        }
    }
}
