//! Mocks of each trait, and a client for the routes.
mod chat;
mod embed;
mod generator;
mod image;
mod tokens;
use crate::http::{Body, Request, Response};
use crate::responses::MemoryStore;
use crate::{Fault, Model, Models, Slot, route};
pub(crate) use chat::MockChat;
use embed::MockEmbed;
pub use generator::MockGenerator;
pub use generator::{done, token};
use image::MockImage;
use serde_json::Value;
use std::sync::{Arc, OnceLock};
use tessera_chat::ResponseParser;
use tessera_engine::progress::Open;
use tessera_engine::turns::{Rules, Turns};
use tessera_tasks::api::{Chat, Generator, Info};
pub use tokens::MockTokens;
/// Seating rules with no memory budget.
pub const RULES: Rules = Rules {
    budget: None,
    learn: false,
    quantum: 4.0,
};
/// The mocks as model `m`, 16 tokens of context.
pub fn loaded(generator: &Arc<MockGenerator>, strict: bool) -> Slot {
    loaded_with(generator, strict, None)
}
/// Like `loaded`, with an optional response parser.
pub(crate) fn loaded_with(
    generator: &Arc<MockGenerator>,
    strict: bool,
    response: Option<ResponseParser>,
) -> Slot {
    Arc::new(OnceLock::from(model(generator, strict, response)))
}
/// Like `loaded`, with `change` made to the model.
pub fn loaded_as(generator: &Arc<MockGenerator>, change: impl FnOnce(&mut Model)) -> Slot {
    let mut m = model(generator, true, None);
    change(&mut m);
    Arc::new(OnceLock::from(m))
}
/// The mocks as one model.
fn model(generator: &Arc<MockGenerator>, strict: bool, response: Option<ResponseParser>) -> Model {
    let mut m = on_chat(Arc::new(MockChat { response }), generator.clone());
    m.info.context = 16;
    m.embed = Some(Arc::new(MockEmbed));
    m.image = Some(Arc::new(MockImage));
    m.score = Some(generator.clone());
    m.strict = strict;
    m
}
/// Model `m` on `chat` alone, 256 tokens of context.
pub(crate) fn on_chat(chat: Arc<dyn Chat>, generator: Arc<dyn Generator>) -> Model {
    Model {
        info: Info {
            name: "m".into(),
            context: 256,
        },
        tokens: Arc::new(MockTokens),
        chat: Some(chat),
        default_effort: None,
        default_thinking_budget: None,
        default_sampling: Default::default(),
        generator: Some(generator),
        embed: None,
        image: None,
        video: None,
        score: None,
        decide: None,
        diarize: None,
        speech: None,
        stream_asr: None,
        detect: None,
        strict: true,
        asks: None,
        tune: None,
        recall: None,
    }
}
/// The status and body of `method` on `path`, through `route`.
pub fn exchange(
    method: &str,
    path: &str,
    body: Option<Value>,
    route: impl FnOnce(&Request) -> Response,
) -> (u16, String) {
    let request = Request {
        method: method.into(),
        path: path.into(),
        query: String::new(),
        headers: Vec::new(),
        body: body.map_or_else(Vec::new, |b| b.to_string().into_bytes()),
    };
    let response = route(&request);
    let text = match response.body {
        Body::Full { bytes, .. } => String::from_utf8(bytes).unwrap(),
        Body::Events(events) => events
            .iter()
            .map(|e| match e.starts_with("event: ") {
                true => format!("{e}\n\n"),
                false => format!("data: {e}\n\n"),
            })
            .collect(),
        Body::Stream { chunks, .. } => {
            let bytes: Vec<u8> = chunks.into_iter().flatten().collect();
            String::from_utf8_lossy(&bytes).into_owned()
        }
        Body::Upgrade { .. } => String::new(),
    };
    (response.status, text)
}
/// The status and body of a call. No body: GET.
pub fn call(slot: &Slot, path: &str, body: Option<Value>) -> (u16, String) {
    let method = if body.is_some() { "POST" } else { "GET" };
    exchange(method, path, body, |r| route(slot, r))
}
/// The same, with the body as JSON.
pub fn json(slot: &Slot, path: &str, body: Option<Value>) -> (u16, Value) {
    let (status, text) = call(slot, path, body);
    (status, serde_json::from_str(&text).unwrap())
}
/// The status and events of `body` with `stream` on.
pub fn stream(slot: &Slot, path: &str, mut body: Value) -> (u16, String) {
    body["stream"] = Value::Bool(true);
    call(slot, path, Some(body))
}
/// Asserts that a call fails with 400 on `param`.
pub fn refused(slot: &Slot, path: &str, body: Value, param: &str) {
    let (status, got) = json(slot, path, Some(body));
    let got = (status, got["error"]["param"].as_str());
    assert_eq!(got, (400, Some(param)), "{path}");
}
/// The JSON data of each `sse` event, apart from `[DONE]`.
pub fn events(sse: &str) -> Vec<Value> {
    let data = sse.lines().filter_map(|l| l.strip_prefix("data: "));
    let data = data.filter(|d| *d != "[DONE]");
    data.map(|d| serde_json::from_str(d).unwrap()).collect()
}
pub fn models_call(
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
pub fn served(slot: Slot, fault: Fault) -> Models {
    Models {
        named: vec![("m".into(), slot)],
        fault,
        turns: Turns::new(RULES),
        responses: Arc::new(MemoryStore::default()),
    }
}
