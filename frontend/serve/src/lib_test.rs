use crate::Slot;
use crate::mocks::{MockGenerator, RULES, call, json, loaded};
use crate::start::Options;
use crate::task::Load;
use crate::task::draft::{SpecBatch, drive_batch, drive_tuned};
use crate::task::intake::{Arrival, Feed};
use crate::task::tune::{ReloadMode, Served, Tuner};
use serde_json::{Value, json};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock, mpsc};
use tessera_engine::progress::{Open, Progress, Unit};
use tessera_engine::settings::FAST_MAX_ROWS;
use tessera_engine::testing::{host_settings, open_engine};
use tessera_engine::turns::Turns;
use tessera_engine::{Batch, Engine, Error, Fair, Graph, Norm, Recipe, Request, Sink};
use tessera_models::decoder::{Config, stepper};
use tessera_models::shared::Swiglu;
use tessera_tasks::api::{Info, Params};
use tessera_tasks::{Generate, Job, Steer};
use tessera_testkit::{Noise, weights};
use tessera_tokenize::hf::Hf;

fn auth_status(method: &str, path: &str, hdr: Option<(&str, &str)>) -> Option<u16> {
    let headers = hdr.into_iter().map(|(a, b)| (a.into(), b.into())).collect();
    let req = crate::http::Request {
        method: method.into(),
        path: path.into(),
        query: String::new(),
        headers,
        body: Vec::new(),
    };
    crate::start::check_auth("k", &req).map(|r| r.status)
}
#[test]
fn api_key_auth() {
    let mut o = crate::start::Options::default();
    assert!(o.flag("--api-key", String::new()).is_none());
    assert!(o.flag("--api-key", "k".into()).is_some());
    let key = "--api-key-file";
    assert!(o.flag(key, "Cargo.toml".into()).is_none());
    let mut file = crate::start::Options::default();
    assert!(file.flag(key, "Cargo.toml".into()).is_some());
    assert!(file.flag("--api-key", "k".into()).is_none());
    let (chat, messages) = ("/v1/chat/completions", "/v1/messages");
    let ws = (
        "sec-websocket-protocol",
        "realtime, openai-insecure-api-key.k",
    );
    for (method, path, header, want) in [
        ("GET", "/health", None, None),
        ("POST", chat, None, Some(401)),
        ("GET", "/tune/schema", None, Some(401)),
        ("POST", "/tune/apply", None, Some(401)),
        ("POST", messages, Some(("x-api-key", "x")), Some(401)),
        ("POST", chat, Some(("authorization", "Bearer k")), None),
        ("POST", messages, Some(("x-api-key", "k")), None),
        ("GET", "/v1/realtime", Some(ws), None),
    ] {
        assert_eq!(auth_status(method, path, header), want, "{path}");
    }
    let slot = loaded(&Arc::new(MockGenerator::default()), false);
    assert_eq!(json(&slot, "/tune/schema", None).0, 404);
    assert_eq!(json(&slot, "/tune/apply", Some(json!({}))).0, 404);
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
        (&first["id"], &first["max_model_len"]),
        (&json!("m"), &json!(16))
    );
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
    let counters = "completion_requests diarize_requests spec_verify_steps spec_draft_tokens
        spec_accepted_tokens spec_drafter_steps spec_drafter_draft_tokens
        spec_drafter_accepted_tokens spec_suffix_steps spec_suffix_bypass_steps
        spec_suffix_draft_tokens spec_suffix_accepted_tokens";
    for name in counters.split_whitespace() {
        has(format!("# TYPE tessera:{name}_total counter"));
    }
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
    let (status, card) = json(&crate::mocks::glm53v(&[], None), "/v1/models/m", None);
    assert_eq!(
        (status, &card["vision"], &card["vision_model"]),
        (200, &json!(true), &json!("glm53v"))
    );
    let reordered = crate::reorder_images(vec![vec![1], vec![2]], &[1, 0]).unwrap();
    assert_eq!(reordered, vec![vec![2], vec![1]]);
}
#[test]
fn warm_rows_buckets() {
    use crate::task::{warm_prefill_rows, warm_rows};
    assert_eq!(warm_rows(1, None), vec![1]);
    assert_eq!(warm_rows(8, Some(4)), vec![1, 2, 4, 8, 3]);
    assert_eq!(warm_rows(6, Some(12)), vec![1, 2, 4, 6, 3, 5, 7, 8, 9, 12]);
    assert_eq!(
        warm_rows(8, Some(32)),
        vec![1, 2, 4, 8, 3, 5, 6, 7, 9, 12, 16, 24, 32]
    );
    assert_eq!(
        warm_rows(32, Some(256)),
        vec![
            1, 2, 4, 8, 16, 32, 3, 5, 6, 7, 9, 12, 24, 40, 48, 56, 64, 96, 128, 160, 192, 224, 256
        ]
    );
    assert_eq!(warm_prefill_rows(1), Vec::<usize>::new());
    assert_eq!(warm_prefill_rows(4), vec![4]);
    assert_eq!(warm_prefill_rows(64), vec![64, 48, 32]);
    assert_eq!(
        warm_prefill_rows(2048),
        vec![2048, 1024, 512, 256, 128, 64, 48, 32]
    );
    assert_eq!(crate::task::spec_warm_rows(1, 7, 64, 0, 256), 8);
    assert_eq!(crate::task::spec_warm_rows(1, 7, 64, 15, 256), 16);
    assert_eq!(crate::task::spec_warm_rows(4, 15, 64, 15, 256), 64);
    assert_eq!(crate::task::spec_warm_rows(4, 15, 64, 64, 256), 65);
    assert_eq!(crate::task::spec_warm_rows(4, 15, 64, 128, 256), 129);
    assert_eq!(crate::task::spec_warm_rows(4, 15, 64, 128, 64), 64);
}
/// A plain batch for a speculative one. Fails once stopped.
struct Plain<'a>(Batch<'a>, &'a AtomicBool, bool);

impl SpecBatch for Plain<'_> {
    fn busy(&self) -> bool {
        self.0.busy()
    }

    fn submit(&mut self, request: Request, mut sink: Sink) {
        if self.2 {
            sink(tessera_engine::Event::Done(tessera_engine::Reason::Context));
            return;
        }
        self.0.submit(request, sink);
    }

    fn settle(&mut self) -> Result<(), Error> {
        self.0.settle()
    }

    fn step(&mut self) -> Result<bool, Error> {
        match self.1.load(Ordering::Acquire) {
            true => Err(Error::Stateful),
            false => self.0.step(),
        }
    }

    fn follow(&mut self) -> Result<(), Error> {
        Ok(())
    }
}
/// A generator over 32 one-word tokens.
fn words() -> Generate {
    let vocab: Vec<String> = (0..32).map(|i| format!("\"w{i}\": {i}")).collect();
    let file = format!(
        r#"{{"model": {{"type": "WordLevel", "vocab": {{{}}}, "unk_token": "w0"}}}}"#,
        vocab.join(", ")
    );
    Generate {
        tokenizer: Hf::from_json(file.as_bytes()).unwrap(),
        template: None,
        response: None,
        stop: Vec::new(),
        steer: Steer::Unguided("speculative decoding"),
        sampling: false,
        vision: None,
        audio: None,
        loop_guard: None,
    }
}
/// A `--tune` host engine at `shape`, its load and slot.
fn spec_load(
    shape: &[&str],
    peers: Option<&str>,
    check: impl FnOnce(&Load, &mut Engine, (&Graph, &Recipe), &Slot),
) {
    let g = stepper::<Norm, Swiglu>(&Config::toy(2, 32));
    let mut recipe = Recipe::default();
    for knob in shape {
        recipe.shape.parse(knob).unwrap();
    }
    let settings = host_settings();
    let mut engine = open_engine(&g, &weights(&g, &mut Noise(3)), 32, &recipe, &settings);
    let mut options = Options::default();
    options.given.insert("--tune", vec![String::new()]);
    if let Some(peers) = peers {
        options.ranks.flag("--peers", peers).unwrap();
    }
    let (slot, open) = (Arc::new(OnceLock::new()), Arc::new(Open::default()));
    let (step, turns) = (
        Progress::new(open).step("m", Unit::Items, None),
        Turns::new(RULES),
    );
    let load = Load::new(&options, INFO, &slot, step, None, &turns);
    check(&load, &mut engine, (&g, &recipe), &slot);
}
/// Answers that each take three steps.
#[derive(Default)]
struct Answers {
    left: Vec<usize>,
    submitted: usize,
    steps: usize,
}
impl SpecBatch for Answers {
    fn busy(&self) -> bool {
        !self.left.is_empty()
    }

    fn submit(&mut self, _: Request, _: Sink) {
        self.left.push(3);
        self.submitted += 1;
    }

    fn settle(&mut self) -> Result<(), Error> {
        Ok(())
    }

    fn step(&mut self) -> Result<bool, Error> {
        self.steps += 1;
        for left in &mut self.left {
            *left -= 1;
        }
        self.left.retain(|&l| l > 0);
        Ok(true)
    }

    fn follow(&mut self) -> Result<(), Error> {
        Ok(())
    }
}
/// Verifies `drive_tuned` drains running answers while an apply waits.
fn drain_on_apply(tuner: &Tuner) {
    let (queue, jobs) = mpsc::channel();
    let mut feed = Feed::new(jobs, Box::new(Arrival::default()));
    let mut batch = Answers::default();
    batch.submit(Request::default(), Box::new(|_| true));
    let sink: Sink = Box::new(|_| true);
    queue.send(Job::new(Request::default(), sink)).unwrap();
    // The running answer finishes. The queued one waits.
    let asked = drive_tuned(&mut batch, &mut feed, Some(tuner)).unwrap();
    assert_eq!(
        asked.unwrap().recipe.shape.get("attn_res", "warps"),
        Some(4)
    );
    assert_eq!((batch.steps, batch.submitted), (3, 1));
    assert_eq!(feed.ready(false).len(), 1);
    drop(queue);
    assert!(drive_tuned(&mut batch, &mut feed, None).unwrap().is_none());
}
fn check_spec(immediate: bool) {
    spec_load(&[], None, |load, engine, at, slot| {
        if !immediate {
            let (live, tuner) = Served::new(load, words(), engine, Some(at), None, true, FULL);
            let b = br#"{"recipe":{"shape":[["attn_res:warps",4]]}}"#;
            assert!(live.tune.unwrap().apply(b).is_ok());
            drain_on_apply(&tuner.unwrap());
        }
        let served = Served::new(load, words(), engine, Some(at), None, true, None).0;
        let stop = AtomicBool::new(false);
        let (ended, (got, refused)) = std::thread::scope(|s| {
            let asked = s.spawn(|| ask(slot, &stop));
            let mut b = Plain(Batch::new(engine, Box::new(Fair)), &stop, immediate);
            let e = drive_batch(load, &mut b, served).unwrap_err();
            (e, asked.join().unwrap())
        });
        let got = got.unwrap();
        let l = got["launches"].as_u64();
        let ok = if immediate { l == Some(0) } else { l > Some(0) };
        let tok = if immediate { 0 } else { 2 };
        assert!(ok && got["tokens"] == tok, "{got}");
        assert!(refused.unwrap_err().contains("cannot reload"));
        assert_eq!(ended, Error::Stateful.to_string());
        let (m, mock) = (slot.wait(), crate::mocks::MockGenerator::default());
        let (t, tk) = (m.tune.as_deref().unwrap(), m.tokens.as_ref());
        let b = br#"{"prompt_tokens":3,"tokens":1}"#;
        assert_eq!(t.measure(b, tk, &mock).unwrap_err(), ended);
    });
}
#[test]
fn spec_measures() {
    [false, true].into_iter().for_each(check_spec);
    let (asks, (tx, rx)) = (tessera_engine::Asks::default(), mpsc::channel());
    let rx = Arc::new(std::sync::Mutex::new(rx));
    let saw = Arc::new(AtomicBool::new(false));
    let (r2, s2) = (rx.clone(), saw.clone());
    asks.on_empty(move || s2.store(r2.lock().unwrap().try_recv().is_err(), Ordering::SeqCst));
    let (mut emit, _h) = crate::answer::sender(tx, Some(asks.hold()));
    assert!(emit(crate::mocks::token(1, "a")) && asks.state() == (true, 0));
    assert!(rx.lock().unwrap().try_recv().is_ok() && emit(crate::mocks::done("a", 1)));
    assert!(saw.load(Ordering::SeqCst) && asks.state() == (false, 1));
    assert!(rx.lock().unwrap().try_recv().is_ok());
}
#[test]
fn spec_schema() {
    let peers = Some("127.0.0.1:12001,127.0.0.1:12002");
    spec_load(&["batch:rows=2"], peers, |load, engine, at, _| {
        let (fixed, live) = Served::new(load, words(), engine, Some(at), None, true, FULL);
        assert!(live.is_none());
        let refused = fixed.tune.unwrap().apply(br#"{"recipe": {}}"#).unwrap_err();
        assert!(refused.contains("cannot reload"), "{refused}");
        let mut schema = |batched| {
            let served = Served::new(load, words(), engine, Some(at), None, batched, None).0;
            served.tune.unwrap().schema()
        };
        let (one, many) = (schema(false), schema(true));
        assert_eq!(one["ranked"], true);
        let rows = [&one["prefill_rows"], &many["prefill_rows"]];
        assert_eq!(rows, [&json!(FAST_MAX_ROWS), &json!(2)]);
        assert_eq!([&one["slots"], &many["slots"]], [&json!(1), &json!(4)]);
    });
}
/// Measures and applies through `slot`, then stops the loop.
fn ask(slot: &Slot, stop: &AtomicBool) -> (Result<Value, String>, Result<Value, String>) {
    let model = slot.wait();
    let (tune, generator) = (model.tune.as_deref().unwrap(), model.generator.as_deref());
    let ask = br#"{"prompt_tokens": 3, "tokens": 2}"#;
    let got = tune.measure(ask, model.tokens.as_ref(), generator.unwrap());
    let refused = tune.apply(br#"{"recipe": {}}"#);
    // A last job wakes the loop, which then stops.
    stop.store(true, Ordering::Release);
    let _ = generator
        .unwrap()
        .generate(vec![1], Params::default(), Box::new(|_| true));
    (got, refused)
}
const FULL: Option<ReloadMode> = Some(ReloadMode::SpecFull);

const INFO: Info = Info {
    name: String::new(),
    context: 32,
};
