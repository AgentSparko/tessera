use crate::mocks::{
    MockChat, MockGenerator, MockTokens, RULES, exchange, json, loaded, on_chat, stream,
};
use crate::ranks::Ranks;
use crate::start::{Options, panic_message, spawn_worker, worker_name};
use crate::task::{Load, ready_line};
use crate::{Fault, Model, Models, Slot};
use serde_json::{Value, json};
use std::sync::{Arc, OnceLock, mpsc};
use tessera_engine::progress::{Open, Progress, Unit};
use tessera_engine::turns::Turns;
use tessera_tasks::Error;
use tessera_tasks::api::{Generator, Info, Params, Read, SamplingSource, Score, Sink};

fn models_call(
    models: &Models,
    open: Option<&Open>,
    path: &str,
    body: Option<Value>,
) -> (u16, Value) {
    let method = if body.is_some() { "POST" } else { "GET" };
    let (status, text) = exchange(method, path, body, |r| models.route(open, r));
    (status, serde_json::from_str(&text).unwrap())
}
/// Model `m` on `slot`, with `fault`.
fn served(slot: Slot, fault: Fault) -> Models {
    Models {
        named: vec![("m".into(), slot)],
        fault,
        turns: Turns::new(RULES),
        responses: Arc::new(crate::responses::MemoryStore::default()),
    }
}
#[test]
fn health_boot_phases() {
    let (open, slot) = (Arc::new(Open::default()), Arc::new(OnceLock::new()));
    let models = served(slot.clone(), Fault::default());
    let outer = Progress::new(open.clone()).step("load m", Unit::Items, None);
    let warm = outer.progress().step("warm plans", Unit::Items, Some(2));
    warm.advance(1);
    let bucket = warm.progress().step("warm decode 1", Unit::Items, None);
    let (status, body) = models_call(&models, Some(&open), "/health", None);
    assert_eq!(status, 503);
    let steps = body["progress"].as_array().unwrap();
    let names: Vec<_> = steps.iter().map(|s| s["name"].as_str().unwrap()).collect();
    assert_eq!(names, ["load m", "warm plans", "warm decode 1"]);
    assert_eq!(
        (&steps[1]["done"], &steps[1]["total"]),
        (&json!(1), &json!(2))
    );
    bucket.finish();
    warm.finish();
    let options = Options {
        name: Some("m".into()),
        ..Options::default()
    };
    let info = Info {
        name: "m".into(),
        context: 16,
    };
    let mut load = Load::new(&options, info, &slot, outer, None, &models.turns);
    load.sampling.temperature = Some(0.5);
    load.fill(Arc::new(MockTokens), |_| {});
    assert_eq!(slot.get().unwrap().default_sampling.temperature, Some(0.5));
    assert!(open.steps().is_empty());
    let health = models_call(&models, Some(&open), "/health", None);
    assert_eq!(health, (200, json!({"status": "ok"})));
    assert_eq!(ready_line("m", None, 12.34), "ready: m in 12.3 s");
    assert_eq!(ready_line("m", Some(1), 12.34), "rank 1: ready m in 12.3 s");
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
fn run_case(
    name: &str,
    work: impl FnOnce() -> Result<(), String> + Send + 'static,
) -> (Option<String>, Option<String>) {
    let (fault, (tx, rx)) = (Fault::default(), mpsc::channel());
    spawn_worker(name.into(), "demo".into(), fault.clone(), tx, work);
    (rx.recv().ok(), fault.get().cloned())
}
#[test]
fn worker_panic_reports() {
    let solo = Ranks::default();
    assert_eq!(worker_name(0, 1, &solo), "serve-engine");
    assert_eq!(worker_name(1, 2, &solo), "serve-engine-1");
    let mut ranked = Ranks::default();
    ranked.flag("--peers", "127.0.0.1:1,127.0.0.2:1").unwrap();
    assert_eq!(worker_name(0, 1, &ranked), "serve-engine-r0");
    assert_eq!(panic_message(&42u32), "unknown panic");
    // Panics report the named thread and message.
    let (got, saved) = run_case("serve-engine-r0", || {
        assert_eq!(std::thread::current().name(), Some("serve-engine-r0"));
        panic!("drive_step boom");
    });
    let err = got.unwrap();
    assert!(
        err.contains("serve-engine-r0") && err.contains("demo") && err.contains("drive_step boom"),
        "{err}"
    );
    assert_eq!(saved.as_deref(), Some(err.as_str()));
    // Clean `Ok(())` leaves `fault` empty. Returned `Err` propagates directly.
    assert_eq!(run_case("serve-engine", || Ok(())), (None, None));
    let miss = Some("missing weights".to_string());
    assert_eq!(
        run_case("serve-engine", || Err("missing weights".into())),
        (miss.clone(), miss)
    );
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
#[test]
fn loading_flags() {
    let mut o = Options::default();
    assert_eq!(o.sampling_source, SamplingSource::Auto);
    for (flag, mode) in [
        ("model", SamplingSource::Model),
        ("greedy", SamplingSource::Greedy),
    ] {
        assert!(o.flag("--sampling-defaults", flag.into()).is_some());
        assert_eq!(o.sampling_source, mode);
    }
    assert!(o.flag("--sampling-defaults", "openai".into()).is_none());
    assert!(o.switch("--stage-weights") && o.stage_weights);
    for (arg, want) in [
        ("direct", tessera_engine::Reads::Direct),
        ("cached", tessera_engine::Reads::Cached),
        ("mmap", tessera_engine::Reads::Mmap),
    ] {
        assert!(o.flag("--reads", arg.into()).is_some() && o.reads == Some(want));
    }
    assert!(o.flag("--reads", "bogus".into()).is_none());
    assert!(o.flag("--read-threads", "8".into()).is_some() && o.read_threads == Some(8));
    assert!(o.flag("--read-threads", "0".into()).is_none());
    assert!(o.flag("--loop-guard", "min=16".into()).is_some());
    assert!(o.flag("--loop-guard", "min=8".into()).is_none() && o.loop_guards == ["min=16"]);
}
