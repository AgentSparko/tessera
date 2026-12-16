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
    let slot = chat_slot(
        Arc::new(StepsMock {
            steps: steps.clone(),
            guides: true,
        }),
        Some(parser.clone()),
    );
    let req = json!({"prompt": "abc", "max_tokens": 1, "echo": true, "logprobs": 0});
    let (status, got) = json(&slot, "/v1/completions", Some(req.clone()));
    assert_eq!(status, 200);
    let c = &got["choices"][0];
    assert_eq!(c["text"], "abcd");
    let lps = &c["logprobs"];
    assert_eq!(lps["tokens"], json!(["a", "b", "c", "d"]));
    assert!(lps["token_logprobs"][0].is_null() && lps["top_logprobs"][0].is_null());
    assert_eq!(lps["token_logprobs"].as_array().unwrap().len(), 4);
    assert_eq!(lps["top_logprobs"][1].as_object().unwrap().len(), 1);
    assert_eq!(lps["text_offset"], json!([0, 1, 2, 3]));
    assert!(c.get("prompt_logprobs").is_none());
    let s_slot = chat_slot(
        Arc::new(StepsMock {
            steps,
            guides: true,
        }),
        Some(parser.clone()),
    );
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
    let slot2 = chat_slot(
        Arc::new(StepsMock {
            steps: steps2,
            guides: true,
        }),
        Some(parser),
    );
    let req2 = json!({"prompt": "abc", "max_tokens": 0, "prompt_logprobs": 0});
    let (status2, got2) = json(&slot2, "/v1/completions", Some(req2));
    assert_eq!(status2, 200);
    let plp = got2["choices"][0]["prompt_logprobs"].as_array().unwrap();
    assert!(plp.len() == 3 && plp[0].is_null());
    assert_eq!(plp[1].as_object().unwrap().len(), 1);
    assert_eq!(plp[1]["98"]["decoded_token"], "b");
    let bad = json!({"prompt": "abc", "prompt_logprobs": 25});
    assert_eq!(json(&slot2, "/v1/completions", Some(bad)).0, 400);
    let zero = json!({"prompt": "abc", "max_tokens": 0, "echo": true});
    assert_eq!(json(&slot2, "/v1/completions", Some(zero)).0, 400);
    let chat_echo = json!({"messages": [{"role": "user", "content": "hi"}], "echo": true});
    assert_eq!(json(&slot2, "/v1/chat/completions", Some(chat_echo)).0, 400);
}
