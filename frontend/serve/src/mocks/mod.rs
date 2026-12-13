//! Mocks of each trait, and a client for the routes.
mod chat;
mod embed;
mod generator;
mod image;
mod tokens;
use crate::http::{Body, Request, Response};
use crate::{Model, Slot, route};
pub(crate) use chat::{MockChat, TemplateChat};
use embed::MockEmbed;
pub use generator::MockGenerator;
pub(crate) use generator::{HoldMock, StepsMock, done, token};
use image::MockImage;
use serde_json::{Value, json};
use std::sync::{Arc, OnceLock};
use tessera_chat::ResponseParser;
use tessera_engine::turns::Rules;
use tessera_tasks::api::{Chat, Finish, Generator, Info};
pub(crate) use tokens::MockTokens;
/// Seating rules with no memory budget.
pub(crate) const RULES: Rules = Rules {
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
pub(crate) fn loaded_as(generator: &Arc<MockGenerator>, change: impl FnOnce(&mut Model)) -> Slot {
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
        score: None,
        decide: None,
        diarize: None,
        speech: None,
        stream_asr: None,
        detect: None,
        strict: true,
        asks: None,
        tune: None,
    }
}
/// Model `m` on `MockChat` with `response`, 256 tokens of context.
pub(crate) fn chat_slot(generator: Arc<dyn Generator>, response: Option<ResponseParser>) -> Slot {
    let chat = Arc::new(MockChat { response });
    Arc::new(OnceLock::from(on_chat(chat, generator)))
}
/// Inkling-2's layout, served with default effort and thinking budget.
pub(crate) fn inkling(generator: &Arc<MockGenerator>, effort: &str, budget: Option<u32>) -> Slot {
    let mut model = on_chat(Arc::new(TemplateChat::inkling2()), generator.clone());
    model.default_effort = Some(effort.into());
    model.default_thinking_budget = budget;
    Arc::new(OnceLock::from(model))
}
/// Model `m` with the GLM-5.3 template and sentinel fallback.
pub(crate) fn loaded_glm53(generator: &Arc<MockGenerator>) -> Slot {
    let chat = Arc::new(TemplateChat::glm53());
    Arc::new(OnceLock::from(on_chat(chat, generator.clone())))
}
/// GLM-5.3 with a vision tower, saying `pieces`, ending on `finish`.
pub(crate) fn glm53v(pieces: &[&str], finish: Option<Finish>) -> Slot {
    let generator = MockGenerator {
        vision_model: Some("glm53v"),
        finish,
        ..MockGenerator::saying(pieces)
    };
    loaded_glm53(&Arc::new(generator))
}
/// GLM-style `<tool_call>` tags, after `<think>` blocks when `thinking`.
pub(crate) fn tags_parser(thinking: bool) -> ResponseParser {
    let mut fields = serde_json::Map::new();
    if thinking {
        let think = json!({"open": "<think>", "close": "</think>", "content": "text"});
        fields.insert("thinking".into(), think);
    }
    let pair = r"<arg_key>(?P<key>[\s\S]*?)</arg_key>\s*<arg_value>(?P<value>[\s\S]*?)</arg_value>";
    let calls = json!({
        "open_pattern": r"<tool_call>\s*(?P<name>[^<\s]+)", "close": "</tool_call>",
        "content": "tags", "content_args": {"pattern": pair},
        "transform": {"type": "function", "function": {"name": "{name}", "arguments": "{content}"}},
    });
    fields.insert("tool_calls".into(), calls);
    let cfg = json!({"response_template": {"fields": fields}}).to_string();
    ResponseParser::from_config(&cfg).unwrap().unwrap()
}
/// The status and body of `method` on `path`, through `route`.
pub(crate) fn exchange(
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
pub(crate) fn stream(slot: &Slot, path: &str, mut body: Value) -> (u16, String) {
    body["stream"] = Value::Bool(true);
    call(slot, path, Some(body))
}
/// Asserts that a call fails with 400 on `param`.
pub(crate) fn refused(slot: &Slot, path: &str, body: Value, param: &str) {
    let (status, got) = json(slot, path, Some(body));
    let got = (status, got["error"]["param"].as_str());
    assert_eq!(got, (400, Some(param)), "{path}");
}
/// The JSON data of each `sse` event, apart from `[DONE]`.
pub(crate) fn events(sse: &str) -> Vec<Value> {
    let data = sse.lines().filter_map(|l| l.strip_prefix("data: "));
    let data = data.filter(|d| *d != "[DONE]");
    data.map(|d| serde_json::from_str(d).unwrap()).collect()
}
