//! `/v1/images/generations` over `GenerateImage`, as base64 PNGs.

use crate::http::Response;
use crate::wire::{self, Images, Refusal, bad, refuse};
use crate::{Slot, reply};
use serde_json::{Value, json};
use tessera_tasks::api::{Sizes, fresh};
use tessera_tasks::png;

/// The most pictures one request may ask for.
const MOST: usize = 10;

pub use crate::http::base64;

/// The side a square `size` ("WxH") asks for.
fn side(size: Option<&str>, s: Sizes) -> Result<usize, Refusal> {
    let Some(size) = size else {
        return Ok(s.default);
    };
    let wrong = || {
        bad(
            format!(
                "`size` must be square, a multiple of {} up to {}",
                s.step, s.largest
            ),
            "size",
        )
    };
    let (w, h) = size.split_once('x').ok_or_else(wrong)?;
    let (w, h): (usize, usize) = (
        w.parse().map_err(|_| wrong())?,
        h.parse().map_err(|_| wrong())?,
    );
    match w == h {
        true => s.square(w).map_err(|_| wrong()),
        false => Err(wrong()),
    }
}

crate::endpoint!("POST", "/v1/images/generations", "tessera:image_requests_total", "Requests to /v1/images/generations." => |ctx| generations(ctx.slot, &ctx.request.body));
crate::endpoint!("POST", "/v1/videos", "tessera:video_requests_total", "Requests to /v1/videos." => |ctx| video(ctx.slot, ctx.request));
crate::endpoint!("POST", "/v1/detect", "tessera:detect_requests_total", "Requests to /v1/detect." => |ctx| detect(ctx.slot, ctx.request));

fn video(slot: &Slot, req: &crate::http::Request) -> Response {
    crate::with_model(slot, |m| Ok(tessera_video::route(m, req))).unwrap_or_else(Into::into)
}

fn detect(slot: &Slot, req: &crate::http::Request) -> Response {
    crate::with_model(slot, |m| {
        let out = tessera_tasks::detect::handle_detect(
            m,
            req.header("content-type"),
            &req.query,
            &req.body,
        )
        .map_err(|e| refuse(e.status, e.message, e.field))?;
        Ok(crate::full("application/json", out))
    })
    .unwrap_or_else(Into::into)
}

pub(crate) fn generations(slot: &Slot, body: &[u8]) -> Response {
    reply(slot, |m| {
        let paint = m
            .image
            .as_ref()
            .ok_or_else(|| refuse(404, "the model does not paint pictures", None))?;
        let r: Images = wire::parse(m, body)?;
        let n = r.n.unwrap_or(1);
        if n == 0 || n > MOST {
            return Err(bad(format!("`n` must be 1 to {MOST}"), "n"));
        }
        if r.response_format
            .as_deref()
            .is_some_and(|f| f != "b64_json")
        {
            return Err(bad("`b64_json` is the supported format", "response_format"));
        }
        let size = side(r.size.as_deref(), paint.sizes())?;
        let seed = r.seed.unwrap_or_else(fresh);
        let images =
            paint
                .generate(&r.prompt, n, seed, size)
                .map_err(|e| match e.downcast_ref::<tessera_tasks::api::Refused>() {
                    Some(why) => bad(why.0.clone(), why.1),
                    None => refuse(500, e.to_string(), None),
                })?;
        let data: Vec<Value> = (images.iter())
            .map(|i| json!({"b64_json": base64(&png::encode(i))}))
            .collect();
        Ok(json!({"created": wire::now(), "data": data}))
    })
}

/// One OpenAI `image_url` object inside a chat content array.
#[derive(serde::Deserialize)]
pub(crate) struct ChatImageUrl {
    pub(crate) url: String,
    #[serde(flatten)]
    pub(crate) extra: std::collections::BTreeMap<String, serde_json::Value>,
}

/// One typed part inside an OpenAI chat message `content` array.
#[derive(serde::Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(crate) enum ChatPart {
    Text {
        text: String,
        #[serde(flatten)]
        extra: std::collections::BTreeMap<String, serde_json::Value>,
    },
    ImageUrl {
        image_url: ChatImageUrl,
        #[serde(flatten)]
        extra: std::collections::BTreeMap<String, serde_json::Value>,
    },
}

pub(crate) type DecodedParts = (
    Option<String>,
    Option<Vec<tessera_chat::MessagePart>>,
    Vec<Vec<u8>>,
);

/// Decodes OpenAI chat `content` parts into text or multimodal parts.
pub(crate) fn decode_chat_parts(parts: Vec<ChatPart>) -> Result<DecodedParts, crate::Refusal> {
    let has_img = parts.iter().any(|p| matches!(p, ChatPart::ImageUrl { .. }));
    if !has_img {
        let text: String = parts
            .into_iter()
            .map(|p| match p {
                ChatPart::Text { text, .. } => text,
                ChatPart::ImageUrl { .. } => String::new(),
            })
            .collect();
        return Ok((Some(text), None, Vec::new()));
    }
    let mut out_parts = Vec::with_capacity(parts.len());
    let mut images = Vec::new();
    for part in parts {
        match part {
            ChatPart::Text { text, .. } => {
                out_parts.push(tessera_chat::MessagePart::Text { text });
            }
            ChatPart::ImageUrl { image_url, .. } => {
                let bytes = tessera_tasks::vision::decode_uri(&image_url.url)
                    .map_err(|e| crate::bad(e.to_string(), "messages"))?;
                images.push(bytes);
                out_parts.push(tessera_chat::MessagePart::ImageUrl {});
            }
        }
    }
    Ok((None, Some(out_parts), images))
}

impl ChatPart {
    pub(crate) fn extra_paths(&self, base: &str, out: &mut Vec<String>) {
        let push = |prefix: &str,
                    bag: &std::collections::BTreeMap<String, serde_json::Value>,
                    out: &mut Vec<String>| {
            for k in bag.keys() {
                out.push(format!("{prefix}.{k}"));
            }
        };
        match self {
            Self::Text { extra, .. } => push(base, extra, out),
            Self::ImageUrl { image_url, extra } => {
                push(base, extra, out);
                push(&format!("{base}.image_url"), &image_url.extra, out);
            }
        }
    }
}
