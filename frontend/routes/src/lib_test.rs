use crate::mocks::{
    MockChat, MockGenerator, call, json, loaded, models_call, on_chat, served, stream,
};
use crate::{Fault, Model, Slot};
use serde_json::json;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock, mpsc};
use tessera_tasks::Error;
use tessera_tasks::api::{
    AsrStream, Embed, EmbedInfo, Embedded, Generator, Params, Read, SamplingDefaults, Score, Sink,
    StreamAsr, StreamAsrConfig, StreamAsrInfo,
};
struct VisionEmbed;
impl Embed for VisionEmbed {
    fn info(&self) -> Option<EmbedInfo> {
        Some(EmbedInfo {
            dimensions: 1024,
            max_tokens: 8192,
            vision: true,
        })
    }
    fn embed(&self, _: &[String]) -> Result<Embedded, Error> {
        Ok(Embedded::default())
    }
}
struct AsrOnly;
impl StreamAsr for AsrOnly {
    fn info(&self) -> StreamAsrInfo {
        StreamAsrInfo {
            model: "asr",
            sample_rate: 16_000,
            frame_ms: 80,
            default_lookahead: 0,
            supported_lookaheads: vec![0],
        }
    }
    fn open_stream(&self, _: &StreamAsrConfig) -> Result<Box<dyn AsrStream>, Error> {
        Err("unused".into())
    }
}
#[test]
fn health_waits() {
    let empty: Slot = Arc::new(OnceLock::new());
    let (status, loading) = json(&empty, "/v1/health", None);
    assert_eq!(status, 503);
    assert_eq!(loading["error"]["type"], "unavailable_error");
    let (status, _) = call(&empty, "/v1/completions", Some(json!({"prompt": "a"})));
    assert_eq!(status, 503);
    assert_eq!(call(&empty, "/v1/diarize", Some(json!({}))).0, 503);
    let slot = loaded(&Arc::new(MockGenerator::default()), false);
    assert_eq!(json(&slot, "/ping", None).1, json!({"status": "ok"}));
    let (_, version) = json(&slot, "/version", None);
    assert_eq!(version["version"], env!("CARGO_PKG_VERSION"));
}
#[test]
fn small_routes() {
    let slot = loaded(&Arc::new(MockGenerator::default()), false);
    let (_, models) = json(&slot, "/v1/models", None);
    let first = &models["data"][0];
    assert_eq!(
        (
            &first["id"],
            &first["max_model_len"],
            &first["context_length"],
            &first["image"]
        ),
        (&json!("m"), &json!(16), &json!(16), &json!(true))
    );
    assert!(first["chat"] == true && first["tools"] == false && first["reasoning"] == false);
    assert!(first["guided"] == true && first.get("default_sampling").is_none());
    let (_, tokens) = json(&slot, "/tokenize", Some(json!({"prompt": "ab"})));
    assert_eq!(
        tokens,
        json!({"count": 2, "max_model_len": 16, "tokens": [97, 98]})
    );
    let (_, text) = json(&slot, "/detokenize", Some(json!({"tokens": [97, 98]})));
    assert_eq!(text["prompt"], "ab");
    let inputs = json!({"input": ["a", "bcd"]});
    let (_, embedded) = json(&slot, "/v1/embeddings", Some(inputs));
    assert_eq!(embedded["data"][1]["embedding"], json!([3.0]));
    assert_eq!(embedded["usage"]["prompt_tokens"], 2);
    assert_eq!(call(&slot, "/v1/diarize", Some(json!({}))).0, 404);
}
#[test]
fn metrics_text() {
    let slot = loaded(&Arc::new(MockGenerator::default()), false);
    let (status, text) = call(&slot, "/metrics", None);
    let has = |line: String| assert!(text.lines().any(|l| l == line), "{line}");
    assert_eq!(status, 200);
    let gauges = "vllm:kv_cache_size_tokens tessera:requests_running tessera:http_connections_open";
    for name in gauges.split(' ') {
        has(format!("# TYPE {name} gauge"));
    }
    let counters = "completion_requests diarize_requests api_errors http_aborted
        requests_finished_stop requests_finished_length requests_finished_aborted
        spec_verify_steps spec_draft_tokens
        spec_accepted_tokens spec_drafter_steps spec_drafter_draft_tokens
        spec_drafter_accepted_tokens spec_suffix_steps spec_suffix_bypass_steps
        spec_suffix_draft_tokens spec_suffix_accepted_tokens";
    for name in counters.split_whitespace() {
        has(format!("# TYPE tessera:{name}_total counter"));
    }
    let hists = "http_ttfb_seconds http_request_duration_seconds
        time_to_first_token_seconds time_per_output_token_seconds";
    for name in hists.split_whitespace() {
        has(format!("# TYPE tessera:{name} histogram"));
    }
    let req = crate::http::Request {
        method: "GET".into(),
        path: "/metrics".into(),
        ..crate::http::Request::default()
    };
    assert_eq!(crate::loading_route(None, None, &req).status, 200);
    let (err0, ttft0, tpot0) = (
        crate::API_ERRORS.get(),
        crate::TTFT.count(),
        crate::TPOT.count(),
    );
    let (stop0, len0, ab0) = (
        crate::FINISHED_STOP.get(),
        crate::FINISHED_LENGTH.get(),
        crate::FINISHED_ABORTED.get(),
    );
    let empty: Slot = Arc::new(OnceLock::new());
    assert_eq!(
        call(&empty, "/v1/completions", Some(json!({"prompt": "a"}))).0,
        503
    );
    assert!(crate::API_ERRORS.get() > err0);
    assert_eq!(
        json(&slot, "/v1/completions", Some(json!({"prompt": "a"}))).0,
        200
    );
    let capped = MockGenerator {
        pieces: vec!["a".into(), "b".into()],
        finish: Some(tessera_tasks::api::Finish::Length),
        ..MockGenerator::default()
    };
    let len_slot = loaded(&Arc::new(capped), false);
    assert_eq!(
        json(&len_slot, "/v1/completions", Some(json!({"prompt": "a"}))).0,
        200
    );
    assert_eq!(
        json(
            &dead_slot(false),
            "/v1/completions",
            Some(json!({"prompt": "a"}))
        )
        .0,
        500
    );
    assert!(crate::TTFT.count() >= ttft0 + 2 && crate::TPOT.count() >= tpot0 + 2);
    assert!(
        crate::FINISHED_STOP.get() > stop0
            && crate::FINISHED_LENGTH.get() > len0
            && crate::FINISHED_ABORTED.get() > ab0
    );
}
/// Speculative stats appear under `usage.speculative` on all endpoints.
#[test]
fn speculative_usage() {
    let mut spec = tessera_engine::SpecStats::default();
    spec.record(4, 2);
    spec.record(4, 0);
    let want = json!({"steps": 2, "drafted": 8, "accepted": 2, "accepted_hist": [1, 0, 1]});
    let mock = MockGenerator {
        spec: Some(spec),
        ..MockGenerator::default()
    };
    let slot = loaded(&Arc::new(mock), false);
    let msgs = json!([{"role": "user", "content": "hi"}]);
    for (path, body) in [
        ("/v1/chat/completions", json!({"messages": msgs})),
        ("/v1/responses", json!({"input": "hi"})),
        ("/v1/messages", json!({"max_tokens": 4, "messages": msgs})),
    ] {
        let (_, got) = json(&slot, path, Some(body));
        assert_eq!(got["usage"]["speculative"], want);
    }
    let stream =
        json!({"messages": msgs, "stream": true, "stream_options": {"include_usage": true}});
    let (_, sse) = call(&slot, "/v1/chat/completions", Some(stream));
    let last = crate::mocks::events(&sse).pop().unwrap();
    assert_eq!(last["usage"]["speculative"], want);
}
/// Conversations need both a generator and streaming ASR.
#[test]
fn conversation_card() {
    let mock = Arc::new(MockGenerator::default());
    let card = |change: fn(&mut Model)| {
        let slot = crate::mocks::loaded_as(&mock, change);
        json(&slot, "/v1/models/m", None).1
    };
    let both = card(|m| m.stream_asr = Some(Arc::new(AsrOnly)));
    assert!(both["realtime"] == true && both["conversation"] == true && both["transcribe"] == true);
    let asr_only = card(|m| {
        m.generator = None;
        m.stream_asr = Some(Arc::new(AsrOnly));
    });
    assert!(asr_only["realtime"] == true && asr_only["transcribe"] == true);
    assert!(asr_only.get("conversation").is_none());
    let text = card(|_| {});
    assert!(text.get("conversation").is_none() && text.get("realtime").is_none());
    assert!(text.get("transcribe").is_none());
}
#[test]
fn card_metadata() {
    let mock = Arc::new(MockGenerator::default());
    let cfg = r#"{"response_template":{"fields":{"thinking":{"open":"<think>","close":"</think>"},"tool_calls":{"open":"<tool_call>","close":"</tool_call>","content":"json"}}}}"#;
    let parser = tessera_chat::ResponseParser::from_config(cfg).unwrap();
    let slot = crate::mocks::loaded_as(&mock, |m| {
        m.created = 1_700_000_000;
        m.chat = Some(Arc::new(MockChat { response: parser }));
        m.default_effort = Some("medium".into());
        m.default_thinking_budget = Some(256);
        m.default_sampling = SamplingDefaults {
            temperature: Some(0.5),
            top_p: Some(0.75),
            ..SamplingDefaults::default()
        };
        (m.slots, m.kv_cache_tokens) = (Some(8), Some(4096));
        m.embed = Some(Arc::new(VisionEmbed));
    });
    let (_, list) = json(&slot, "/v1/models", None);
    let (_, one) = json(&slot, "/v1/models/m", None);
    assert!(list["data"][0]["created"] == 1_700_000_000 && one["created"] == 1_700_000_000);
    assert!(one["chat"] == true && one["tools"] == true && one["reasoning"] == true);
    assert!(one["guided"] == true && one["default_reasoning_effort"] == "medium");
    assert!(one["default_thinking_budget"] == 256 && one["slots"] == 8);
    assert!(one["kv_cache_tokens"] == 4096 && one["embed"] == true && one["vision"] == true);
    assert!(one["embedding_dimensions"] == 1024 && one["max_input_tokens"] == 8192);
    assert_eq!(
        one["default_sampling"],
        json!({"temperature": 0.5, "top_p": 0.75})
    );
    assert_eq!(
        one["image_sizes"],
        json!({"step": 2, "largest": 8, "default": 2, "rectangular": true})
    );
    let img_only = crate::mocks::loaded_as(&mock, |m| {
        (m.generator, m.embed, m.decide) = (None, None, None);
    });
    let (_, img) = json(&img_only, "/v1/models/m", None);
    assert!(img["image"] == true && img.get("max_model_len").is_none());
    assert!(img.get("context_length").is_none() && img.get("chat").is_none());
}
#[test]
fn retrieve_model() {
    let empty: Slot = Arc::new(OnceLock::new());
    assert_eq!(json(&empty, "/v1/models/m", None).0, 503);
    let slot = loaded(&Arc::new(MockGenerator::default()), false);
    let (status, found) = json(&slot, "/v1/models/m", None);
    assert_eq!(status, 200);
    assert_eq!(found["id"], "m");
    assert_eq!(found["object"], "model");
    assert_eq!(found["max_model_len"], 16);
    let (status, decoded) = json(&slot, "/v1/models/%6D", None);
    assert_eq!(status, 200);
    assert_eq!(decoded["id"], "m");
    let (status, missing) = json(&slot, "/v1/models/other", None);
    assert_eq!(status, 404);
    assert_eq!(missing["error"]["type"], "NotFoundError");
    assert_eq!(missing["error"]["param"], "model");
    let (status, card) = json(&crate::fixtures::glm53v(&[], None), "/v1/models/m", None);
    assert_eq!(
        (status, &card["vision"], &card["vision_model"]),
        (200, &json!(true), &json!("glm53v"))
    );
    let reordered = crate::reorder_images(vec![vec![1], vec![2]], &[1, 0]).unwrap();
    assert_eq!(reordered, vec![vec![2], vec![1]]);
}
#[test]
fn sender_holds_asks() {
    let (asks, (tx, rx)) = (tessera_engine::Asks::default(), mpsc::channel());
    let rx = Arc::new(std::sync::Mutex::new(rx));
    let saw = Arc::new(AtomicBool::new(false));
    let (r2, s2) = (rx.clone(), saw.clone());
    asks.on_empty(move || s2.store(r2.lock().unwrap().try_recv().is_err(), Ordering::SeqCst));
    let (mut emit, _h) = crate::answer::sender(tx, Some(asks.hold()), Default::default());
    assert!(emit(crate::mocks::token(1, "a")) && asks.state() == (true, 0));
    assert!(rx.lock().unwrap().try_recv().is_ok() && emit(crate::mocks::done("a", 1)));
    assert!(saw.load(Ordering::SeqCst) && asks.state() == (false, 1));
    assert!(rx.lock().unwrap().try_recv().is_ok());
}
struct DeadGenerator {
    reject_enqueue: bool,
}
impl Generator for DeadGenerator {
    fn generate(&self, _prompt: Vec<u32>, _params: Params, _sink: Sink) -> Result<(), Error> {
        if self.reject_enqueue {
            return Err("the engine stopped".into());
        }
        Ok(())
    }
}
impl Score for DeadGenerator {
    fn score(&self, _prompt: Vec<u32>, _reads: Vec<Read>) -> Result<Vec<Vec<f32>>, Error> {
        Err("the engine stopped".into())
    }
}
fn dead_slot(reject_enqueue: bool) -> Slot {
    let dead = Arc::new(DeadGenerator { reject_enqueue });
    let chat = Arc::new(MockChat { response: None });
    let mut model = Model {
        strict: false,
        score: Some(dead.clone()),
        ..on_chat(chat, dead)
    };
    model.info.context = 512;
    Arc::new(OnceLock::from(model))
}
#[test]
fn models_fault_routes() {
    let fault = Fault::default();
    let models = served(Arc::new(OnceLock::new()), fault.clone());
    assert_eq!(models_call(&models, None, "/health", None).0, 503);
    assert_eq!(models_call(&models, None, "/v1/models", None).0, 503);
    let msg = "worker serve-engine-r0 (m) panicked: drive_step boom";
    let _ = fault.set(msg.into());
    for path in ["/health", "/v1/models", "/v1/models/m"] {
        let (status, body) = models_call(&models, None, path, None);
        assert_eq!(status, 500, "{path}: {body}");
        assert_eq!(body["error"]["message"], msg);
    }
    let (status, body) = models_call(&models, None, "/v1/messages", Some(json!({})));
    let kind = body["error"]["type"].as_str();
    assert_eq!((status, kind), (500, Some("api_error")));
    assert_eq!(models_call(&models, None, "/version", None).0, 200);
    // Post-load crash flips `/health` from 200 to 500.
    let crashed = Fault::default();
    let live = served(
        loaded(&Arc::new(MockGenerator::default()), false),
        crashed.clone(),
    );
    assert_eq!(models_call(&live, None, "/health", None).0, 200);
    let _ = crashed.set(msg.into());
    let (status, body) = models_call(&live, None, "/health", None);
    let kind = body["error"]["type"].as_str();
    assert_eq!((status, kind), (500, Some("server_error")));
    let chat = models_call(&live, None, "/v1/chat/completions", Some(json!({})));
    assert_eq!(chat.0, 500);
}
#[test]
fn stopped_worker_errors() {
    let chat = json!({"messages": [{"role": "user", "content": "hi"}]});
    let msg = json!({"max_tokens": 2, "messages": [{"role": "user", "content": "hi"}]});
    for reject in [true, false] {
        let slot = dead_slot(reject);
        let (status, body) = json(&slot, "/v1/chat/completions", Some(chat.clone()));
        assert_eq!((status, body["error"]["code"].as_u64()), (500, Some(500)));
        let (status, body) = json(&slot, "/v1/messages", Some(msg.clone()));
        let kind = body["error"]["type"].as_str();
        assert_eq!((status, kind), (500, Some("api_error")));
    }
    let dropped = dead_slot(false);
    let (_, sse) = stream(&dropped, "/v1/chat/completions", chat);
    let failed = sse.contains("\"code\":500") && sse.contains("InternalServerError");
    assert!(failed, "{sse}");
    let (_, sse) = stream(&dropped, "/v1/messages", msg);
    assert!(sse.contains("\"type\":\"api_error\""), "{sse}");
    let decide = json!({"state": "x",
        "questions": {"c": {"type": "choice", "criteria": {"a": null, "b": null}}}});
    assert_eq!(json(&dropped, "/v1/systemone", Some(decide)).0, 500);
}
