//! OpenAI-shaped HTTP routes over the `tasks::api` traits.

mod answer;
#[cfg(test)]
mod answer_test;
mod audio;
mod decide;
#[cfg(test)]
mod decide_test;
mod echo;
#[cfg(test)]
mod echo_test;
use tessera_http as http;
#[cfg(test)]
mod fixtures;
mod images;
#[cfg(test)]
mod images_test;
#[cfg(test)]
mod lib_test;
mod messages;
mod metrics;
#[cfg(any(test, feature = "testing"))]
pub mod mocks;
pub mod responses;

#[cfg(test)]
mod tools_test;
#[cfg(test)]
mod vision_test;
mod wire;

use http::{Body, Request, Response};
pub use images::base64;
use responses::{MemoryStore, ResponseStore};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::sync::{Arc, OnceLock};
use tessera_chat::{RenderOptions, ResponseParser};
use tessera_engine::progress::{Event, Open, Unit};
use tessera_engine::turns::Turns;
pub use tessera_frontend_registry::scatter;
pub use tessera_tasks::api::Model;
use tessera_tasks::api::ToolChoice;
use wire::{Detokenize, Messages, Tokenize};
pub use wire::{Refusal, bad, refuse};

/// The model once it loads. Until then routes answer 503.
pub type Slot = Arc<OnceLock<Model>>;

/// Worker error or panic reason, once stopped.
pub type Fault = Arc<OnceLock<String>>;

/// Each served model by name. The first is the default.
pub struct Models {
    pub named: Vec<(String, Slot)>,
    pub fault: Fault,
    pub turns: Arc<Turns>,
    pub responses: Arc<dyn ResponseStore>,
}

/// The one field of a request that picks its model.
#[derive(Deserialize)]
struct Named {
    model: Option<String>,
}

impl Models {
    /// The slot named by query or body, else the first.
    fn pick(&self, request: &Request) -> &Slot {
        let first = &self.named[0].1;
        if self.named.len() == 1 {
            return first;
        }
        let asked = request.query_param("model").or_else(|| {
            serde_json::from_slice::<Named>(&request.body)
                .ok()
                .and_then(|n| n.model)
        });
        let found = asked.and_then(|m| self.named.iter().find(|(name, _)| *name == m));
        found.map_or(first, |(_, slot)| slot)
    }

    /// Answers one request. Health lists `open`'s load steps.
    pub fn route(&self, open: Option<&Open>, request: &Request) -> Response {
        let mut slots = self.named.iter().map(|(_, slot)| slot);
        let fault = self.fault.get().map(String::as_str);
        match (request.method.as_str(), request.path.as_str()) {
            ("GET", path) if HEALTH.contains(&path) => {
                health(slots.all(|s| s.get().is_some()), fault, open)
            }
            ("GET", "/version" | "/metrics") => {
                route_with(self.pick(request), &self.responses, request)
            }
            ("POST", "/v1/messages") if fault.is_some() => {
                messages::failed(fault.unwrap_or_default())
            }
            _ if fault.is_some() => refuse(500, fault.unwrap_or_default(), None).into(),
            ("GET", "/v1/models") => cards(slots, Some(&self.turns)),
            ("GET", path) if path.starts_with("/v1/models/") => {
                model_card(slots, &path["/v1/models/".len()..], Some(&self.turns))
            }
            _ => route_with(self.pick(request), &self.responses, request),
        }
    }
}

/// Runs `f` on the model, or refuses while it loads.
pub fn with_model<T>(
    slot: &Slot,
    f: impl FnOnce(&Model) -> Result<T, Refusal>,
) -> Result<T, Refusal> {
    let loading = || refuse(503, "the model is loading", None);
    f(slot.get().ok_or_else(loading)?)
}

/// Reorders decoded request images to match rendered placeholder order.
pub(crate) fn reorder_images(
    images: Vec<Vec<u8>>,
    order: &[usize],
) -> Result<Vec<Vec<u8>>, &'static str> {
    if order.len() == images.len() && order.iter().enumerate().all(|(i, &o)| i == o) {
        return Ok(images);
    }
    order
        .iter()
        .map(|&idx| {
            images
                .get(idx)
                .cloned()
                .ok_or("rendered image order out of bounds")
        })
        .collect()
}

/// Disables thinking and response parsing for guided structured output.
pub(crate) fn unframe_guided(
    guided: bool,
    parser: &mut Option<ResponseParser>,
    think: &mut Option<bool>,
    effort: &mut Option<&str>,
) {
    if guided {
        *think = Some(false);
        *effort = None;
        *parser = None;
    }
}

/// A prompt, its images, and its thinking budget.
type Rendered = (String, Vec<Vec<u8>>, Option<u32>);

/// The messages as one prompt, by the model's template.
fn render(
    model: &Model,
    m: Messages,
    (allow_tools, guided_format): (bool, bool),
    choice: &ToolChoice,
    asked: Option<u32>,
    parser: &mut Option<tessera_chat::ResponseParser>,
) -> Result<Rendered, Refusal> {
    let chat = model
        .chat
        .as_ref()
        .ok_or_else(|| bad("the model has no chat template", "messages"))?;
    let mut messages = Vec::with_capacity(m.messages.len());
    let mut images = Vec::new();
    for said in m.messages {
        let (msg, imgs) = said.into_message()?;
        messages.push(msg);
        images.extend(imgs);
    }
    if let Some(rec) = &model.recall {
        rec.augment_messages(&mut messages);
    }
    let mut tools = Vec::new();
    if allow_tools && let Some(given) = m.tools {
        for tool in given {
            tools.push(tool.to_value()?);
        }
    }
    let kwargs = &m.chat_template_kwargs;
    let effort = m.reasoning_effort.as_deref();
    let effort = effort.or(kwargs.reasoning_effort.as_deref());
    let switch = kwargs.enable_thinking.or(kwargs.thinking);
    let (mut think, mut effort) =
        tessera_chat::choose_effort(switch, effort, model.default_effort.as_deref());
    unframe_guided(guided_format, parser, &mut think, &mut effort);
    let clear_thinking = match (kwargs.clear_thinking, kwargs.preserve_thinking) {
        (Some(c), Some(p)) if c == p => {
            return Err(bad(
                "`clear_thinking` and `preserve_thinking` contradict each other",
                "chat_template_kwargs",
            ));
        }
        (Some(c), _) => Some(c),
        (None, p) => p.map(|p| !p),
    };
    let options = RenderOptions {
        think,
        clear_thinking,
        reasoning_effort: effort,
        tools: &tools,
    };
    let (mut prompt, order) = chat
        .render_multimodal(&messages, &options)
        .map_err(|e| bad(e.to_string(), "messages"))?;
    let images = reorder_images(images, &order).map_err(|e| bad(e, "messages"))?;
    *parser = parser.take().map(|p| p.with_tools(&tools));
    let off = think == Some(false) && *choice == ToolChoice::Auto;
    let off = (off, !tools.is_empty() && !guided_format);
    let budget = skip_thinking(model, off, &mut prompt, asked).filter(|_| !guided_format);
    Ok((prompt, images, budget))
}

/// Skips thinking when off. Gives the thinking budget.
pub(crate) fn skip_thinking(
    model: &Model,
    (off, tools): (bool, bool),
    p: &mut String,
    asked: Option<u32>,
) -> Option<u32> {
    let parser = model.chat.as_ref().and_then(|c| c.response());
    let skip = parser.and_then(|r| r.thinking_off(tools)).filter(|_| off);
    if let Some((end, _)) = skip {
        p.push_str(end);
    }
    let format = skip.and_then(|(_, budget)| budget);
    asked.or(model.default_thinking_budget).or(format)
}

/// A `thinking_budget`: whole tokens from 0, number or string.
pub(crate) fn thinking_budget<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> Result<Option<u32>, D::Error> {
    let Some(v) = Option::<Value>::deserialize(d)?.filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let parsed = match &v {
        Value::Number(n) => n.as_u64().and_then(|u| u32::try_from(u).ok()),
        Value::String(s) => {
            let t = s.trim();
            (!t.is_empty() && t.bytes().all(|b| b.is_ascii_digit()))
                .then(|| t.parse::<u32>().ok())
                .flatten()
        }
        _ => None,
    };
    parsed.map(Some).ok_or_else(|| {
        serde::de::Error::custom(format!(
            "thinking_budget must be a whole number of tokens from 0, not {v}"
        ))
    })
}

/// A JSON answer, or the refusal.
pub fn reply(slot: &Slot, f: impl FnOnce(&Model) -> Result<Value, Refusal>) -> Response {
    with_model(slot, f).map_or_else(Into::into, |v| Response::json(200, &v))
}

/// A 200 answer of `bytes`.
pub(crate) fn full(content_type: &'static str, bytes: Vec<u8>) -> Response {
    let body = Body::Full {
        content_type,
        bytes,
    };
    Response { status: 200, body }
}

/// Paths that answer `health`.
pub const HEALTH: [&str; 4] = ["/health", "/v1/health", "/v1/health/ready", "/ping"];

/// Ready, loading, or failed, with open load steps.
fn health(ready: bool, fault: Option<&str>, open: Option<&Open>) -> Response {
    if let Some(message) = fault {
        let error = json!({"code": 500, "message": message, "type": "server_error"});
        return Response::json(500, &json!({"error": error}));
    }
    if ready {
        return Response::json(200, &json!({"status": "ok"}));
    }
    let error =
        json!({"code": 503, "message": "the model is loading", "type": "unavailable_error"});
    let mut body = json!({"error": error});
    if let Some(open) = open {
        body["progress"] = open.steps().iter().map(step).collect();
    }
    Response::json(503, &body)
}

/// One open load step as JSON.
pub fn step(event: &Event) -> Value {
    let unit = match event.unit {
        Unit::Bytes => "bytes",
        Unit::Items => "items",
    };
    json!({
        "id": event.id,
        "parent": event.parent,
        "name": &*event.name,
        "unit": unit,
        "done": event.done,
        "total": event.total,
    })
}

/// One loaded model's OpenAI card, with its seat's numbers.
fn card(m: &Model, turns: Option<&Turns>) -> Value {
    let mut out = json!({
        "id": m.info.name,
        "object": "model",
        "created": wire::now(),
        "owned_by": "tessera",
        "root": m.info.name,
        "max_model_len": m.info.context,
    });
    if let Some(vm) = m.generator.as_deref().and_then(|g| g.vision_model()) {
        out["vision"] = true.into();
        out["vision_model"] = vm.into();
    }
    if let Some(am) = m.generator.as_deref().and_then(|g| g.audio_model()) {
        out["audio"] = true.into();
        out["audio_model"] = am.into();
    }
    if let Some(d) = m.diarize.as_deref() {
        out["diarize"] = true.into();
        if let Some(dm) = d.diarizer_model() {
            out["diarizer_model"] = dm.into();
        }
    }
    if let Some(s) = m.speech.as_deref() {
        let info = s.info();
        out["speech"] = true.into();
        out["speech_model"] = info.model.into();
        out["sample_rate"] = info.sample_rate.into();
        out["codebooks"] = info.codebooks.into();
    }
    if let Some(a) = m.stream_asr.as_deref() {
        let info = a.info();
        out["realtime"] = true.into();
        if m.generator.is_some() {
            out["conversation"] = true.into();
        }
        out["stream_asr_model"] = info.model.into();
        out["stream_asr_sample_rate"] = info.sample_rate.into();
        out["stream_asr_frame_ms"] = info.frame_ms.into();
        out["stream_asr_default_lookahead"] = info.default_lookahead.into();
        out["stream_asr_lookaheads"] = info.supported_lookaheads.into();
        if a.open_vad().is_some() {
            out["vad"] = "silero_vad".into();
        }
    }
    if let Some(d) = m.detect.as_deref() {
        let info = d.info();
        out["detect"] = true.into();
        out["image_size"] = info.image_size.into();
        out["detect_task"] = info.task.into();
        out["classes"] = info.classes.into();
    }
    if m.image.is_some() {
        out["image"] = true.into();
    }
    if m.video.is_some() {
        out["video"] = true.into();
    }
    if m.decide.is_some() {
        out["decide"] = true.into();
    }
    if let Some(seat) = turns.and_then(|t| t.status(&m.info.name)) {
        out["resident"] = seat.resident.into();
        out["bytes"] = seat.bytes.into();
        out["load_seconds"] = seat.seconds.into();
        out["loads"] = seat.loads.into();
    }
    out
}

/// Decodes `%XX` escapes in a URL path segment.
pub(crate) use http::decode_pct as decode_id;

/// A card for each loaded model, with its seat's numbers.
fn cards<'a>(slots: impl Iterator<Item = &'a Slot>, turns: Option<&Turns>) -> Response {
    let data: Vec<Value> = slots
        .filter_map(|slot| slot.get())
        .map(|m| card(m, turns))
        .collect();
    match data.is_empty() {
        true => refuse(503, "the model is loading", None).into(),
        false => Response::json(200, &json!({"object": "list", "data": data})),
    }
}

/// One model card by id, or 404 when absent.
fn model_card<'a>(
    slots: impl Iterator<Item = &'a Slot>,
    raw_id: &str,
    turns: Option<&Turns>,
) -> Response {
    let loaded: Vec<&Model> = slots.filter_map(|slot| slot.get()).collect();
    if loaded.is_empty() {
        return refuse(503, "the model is loading", None).into();
    }
    let id = decode_id(raw_id);
    if id.is_empty() {
        return refuse(404, "no such route", None).into();
    }
    match loaded.into_iter().find(|m| m.info.name == id) {
        Some(m) => Response::json(200, &card(m, turns)),
        None => refuse(
            404,
            format!("The model `{id}` does not exist."),
            Some("model"),
        )
        .into(),
    }
}

fn tokenize(slot: &Slot, body: &[u8]) -> Response {
    reply(slot, |m| {
        let tokens = match wire::parse(m, body)? {
            Tokenize::Prompt { prompt, .. } => m.tokens.encode(&prompt),
            Tokenize::Chat { messages, .. } => {
                let auto = &ToolChoice::Auto;
                let text = render(m, messages, (true, false), auto, None, &mut None)?.0;
                m.tokens.encode_chat(&text)
            }
        };
        let tokens = tokens.map_err(|e| bad(e.to_string(), "prompt"))?;
        Ok(json!({"count": tokens.len(), "max_model_len": m.info.context, "tokens": tokens}))
    })
}

fn detokenize(slot: &Slot, body: &[u8]) -> Response {
    reply(slot, |m| {
        let d: Detokenize = wire::parse(m, body)?;
        Ok(json!({"prompt": m.tokens.decode(&d.tokens)}))
    })
}

#[derive(Serialize)]
#[serde(untagged)]
enum EmbedVec {
    Float(Vec<f32>),
    Base64(String),
}

#[derive(Serialize)]
struct EmbedRow {
    object: &'static str,
    index: usize,
    embedding: EmbedVec,
}

#[derive(Serialize)]
struct EmbedUsage {
    prompt_tokens: usize,
    total_tokens: usize,
}

#[derive(Serialize)]
struct EmbedBody<'a> {
    object: &'static str,
    data: Vec<EmbedRow>,
    model: &'a str,
    usage: EmbedUsage,
}

fn embeddings(slot: &Slot, body: &[u8]) -> Response {
    with_model(slot, |m| {
        let embed = m
            .embed
            .as_ref()
            .ok_or_else(|| refuse(404, "the model does not embed text", None))?;
        let (inputs, options, as_base64) = wire::parse_embeddings(m, body)?;
        let got = embed.embed_inputs(&inputs, options).map_err(|err| {
            let msg = err.to_string();
            let param = if msg.contains("dimensions") {
                "dimensions"
            } else {
                "input"
            };
            bad(msg, param)
        })?;
        let mut data = Vec::with_capacity(got.vectors.len());
        for (index, v) in got.vectors.into_iter().enumerate() {
            let embedding = if as_base64 {
                let mut bytes = Vec::with_capacity(v.len() * 4);
                for x in v {
                    bytes.extend_from_slice(&x.to_le_bytes());
                }
                EmbedVec::Base64(base64(&bytes))
            } else {
                EmbedVec::Float(v)
            };
            data.push(EmbedRow {
                object: "embedding",
                index,
                embedding,
            });
        }
        let reply = EmbedBody {
            object: "list",
            data,
            model: &m.info.name,
            usage: EmbedUsage {
                prompt_tokens: got.tokens,
                total_tokens: got.tokens,
            },
        };
        let bytes = serde_json::to_vec(&reply)
            .map_err(|err| refuse(500, format!("encode embeddings: {err}"), None))?;
        Ok(full("application/json", bytes))
    })
    .unwrap_or_else(Into::into)
}

tessera_engine::metric_registry!(pub(crate) API = "api");

/// Inputs passed to a registered HTTP route handler.
pub struct RouteCtx<'a> {
    pub slot: &'a Slot,
    pub responses: &'a Arc<dyn ResponseStore>,
    pub request: &'a Request,
}

/// One registered HTTP route.
pub struct Route {
    pub method: Option<&'static str>,
    pub path: &'static str,
    pub handle: fn(&RouteCtx) -> Option<Response>,
}

tessera_frontend_registry::adopt! {
    pub static ROUTES: ByName<Route>, key |r| format!("{} {}", r.method.unwrap_or("*"), r.path);
}

/// Registers an exact, counted, or prefix HTTP route.
#[macro_export]
macro_rules! endpoint {
    (@add $method:expr, $path:literal, $handle:expr) => {
        $crate::scatter! {
            #[scatter($crate::ROUTES)]
            static ROUTE: $crate::Route = $crate::Route { method: $method, path: $path, handle: $handle };
        }
    };
    ($method:literal, $path:literal $(, $metric:literal, $help:literal)? => $handle:expr) => {
        const _: () = {
            $(use $crate::API; tessera_engine::metric!(COUNT in API = Counter $metric, $help);)?
            fn call(ctx: &$crate::RouteCtx) -> Option<$crate::http::Response> {
                let f: fn(&$crate::RouteCtx) -> $crate::http::Response = $handle;
                $(let _ = $metric; COUNT.add(1);)?
                Some(f(ctx))
            }
            $crate::endpoint!(@add Some($method), $path, call);
        };
    };
    (prefix $path:literal => $handle:expr) => {
        const _: () = { $crate::endpoint!(@add None, $path, $handle); };
    };
}

endpoint!("GET", "/version" => |_| Response::json(200, &json!({"version": env!("CARGO_PKG_VERSION")})));
endpoint!("POST", "/tokenize" => |ctx| tokenize(ctx.slot, &ctx.request.body));
endpoint!("POST", "/detokenize" => |ctx| detokenize(ctx.slot, &ctx.request.body));
endpoint!("POST", "/v1/completions", "tessera:completion_requests_total", "Requests to /v1/completions." => |ctx| answer::completions(ctx.slot, ctx.request));
endpoint!("POST", "/v1/chat/completions", "tessera:chat_requests_total", "Requests to /v1/chat/completions." => |ctx| answer::chat_completions(ctx.slot, ctx.request));
endpoint!("POST", "/v1/embeddings", "tessera:embedding_requests_total", "Requests to /v1/embeddings." => |ctx| embeddings(ctx.slot, &ctx.request.body));

/// Shared default in-memory store for `route`.
fn default_store() -> Arc<dyn ResponseStore> {
    static STORE: OnceLock<Arc<dyn ResponseStore>> = OnceLock::new();
    STORE
        .get_or_init(|| Arc::new(MemoryStore::default()))
        .clone()
}

/// Dispatches `request` through the registered routes.
pub(crate) fn route_with(
    slot: &Slot,
    responses: &Arc<dyn ResponseStore>,
    request: &Request,
) -> Response {
    let ctx = RouteCtx {
        slot,
        responses,
        request,
    };
    let (method, path) = (request.method.as_str(), request.path.as_str());
    for prefix in [false, true] {
        for r in ROUTES.iter() {
            let hit = (r.path.ends_with('/') == prefix)
                && (if prefix {
                    path.starts_with(r.path)
                } else {
                    r.path == path
                });
            if hit
                && r.method.is_none_or(|m| m == method)
                && let Some(resp) = (r.handle)(&ctx)
            {
                return resp;
            }
        }
    }
    refuse(404, "no such route", None).into()
}

/// Token counts and optional speculative totals for one answer.
pub(crate) type Usage = (usize, usize, usize, Option<tessera_engine::SpecStats>);

/// Captures `Logprob` or `Spec` metadata steps.
pub(crate) fn take_meta(
    step: tessera_tasks::api::Step,
    lps: &mut Vec<tessera_tasks::api::StepLogprob>,
    spec: &mut Option<tessera_engine::SpecStats>,
) -> Option<tessera_tasks::api::Step> {
    match step {
        tessera_tasks::api::Step::Logprob(lp) => {
            lps.push(lp);
            None
        }
        tessera_tasks::api::Step::PromptLogprobs(_) => None,
        tessera_tasks::api::Step::Spec(s) => {
            *spec = Some(s);
            None
        }
        other => Some(other),
    }
}

/// Parsed events, and the reasoning tokens so far.
#[derive(Default)]
pub(crate) struct Fed {
    pub(crate) events: Vec<tessera_chat::ResponseEvent>,
    pub(crate) reasoning: usize,
}

impl Fed {
    /// Feeds one token's text to `stream` and updates reasoning count.
    pub(crate) fn feed(
        &mut self,
        stream: &mut tessera_chat::ResponseStream<'_>,
        token: Option<usize>,
        text: &str,
        done: bool,
    ) {
        if let Some(id) = token
            && (!done || !text.is_empty())
        {
            stream.push_for(id, text, &mut self.events);
        }
        if done {
            stream.finish(&mut self.events);
        }
        self.reasoning = stream.reasoning_tokens();
    }
}

/// Answers one request before `Models` exists.
pub fn loading_route(open: Option<&Open>, fault: Option<&str>, request: &Request) -> Response {
    match (request.method.as_str(), request.path.as_str()) {
        ("GET", path) if HEALTH.contains(&path) => health(false, fault, open),
        ("GET", "/v1/models") => Response::json(200, &json!({"object": "list", "data": []})),
        _ => health(false, fault, None),
    }
}

/// Answers one request.
pub fn route(slot: &Slot, request: &Request) -> Response {
    match (request.method.as_str(), request.path.as_str()) {
        ("GET", path) if HEALTH.contains(&path) => health(slot.get().is_some(), None, None),
        ("GET", "/v1/models") => cards(std::iter::once(slot), None),
        ("GET", path) if path.starts_with("/v1/models/") => {
            model_card(std::iter::once(slot), &path["/v1/models/".len()..], None)
        }
        _ => route_with(slot, &default_store(), request),
    }
}
