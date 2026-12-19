//! `/v1/videos`: a prompt to PNG frames and a soundtrack.

use crate::archive::{tar, wav};
use serde::Deserialize;
use serde_json::json;
use std::time::Instant;
use tessera_http::{Body, Request, Response};
use tessera_tasks::api::{GenerateVideo, Model, Refused, VideoRequest, fresh};

tessera_engine::metric!(
    VIDEO_SECONDS = "tessera:video_request_seconds",
    "Video generation request duration in seconds.",
    1_000_000,
    [
        1_000_000,
        2_500_000,
        5_000_000,
        10_000_000,
        30_000_000,
        60_000_000,
        120_000_000,
        300_000_000
    ]
);

/// The most seconds and steps a request may ask for.
const MOST_SECONDS: f64 = 60.0;
const MOST_STEPS: usize = 200;

/// The request body. `size` gives only a shape, like `1280x720`.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Asked {
    model: Option<String>,
    prompt: String,
    seed: Option<u32>,
    seconds: Option<f64>,
    size: Option<String>,
    steps: Option<usize>,
}

fn fail(status: u16, message: impl Into<String>, param: Option<&str>) -> Response {
    let kind = match status {
        404 => "NotFoundError",
        500.. => "InternalServerError",
        _ => "BadRequestError",
    };
    let error = json!({"message": message.into(), "type": kind, "param": param, "code": status});
    Response::json(status, &json!({ "error": error }))
}

/// The width and height `size` names.
fn aspect(size: &str) -> Option<[f64; 2]> {
    let (w, h) = size.split_once('x')?;
    let (w, h): (f64, f64) = (w.parse().ok()?, h.parse().ok()?);
    (w.is_finite() && h.is_finite() && w > 0.0 && h > 0.0).then_some([w, h])
}

/// `/v1/videos` over the model's clips.
pub fn route(model: &Model, req: &Request) -> Response {
    answer(&model.info.name, model.video.as_deref(), req)
}

/// The response for model `name`, with clips from `make`.
pub(crate) fn answer(name: &str, make: Option<&dyn GenerateVideo>, req: &Request) -> Response {
    if req.method != "POST" || req.path != "/v1/videos" {
        return fail(
            404,
            format!("no route for {} {}", req.method, req.path),
            None,
        );
    }
    let Some(make) = make else {
        return fail(400, "this model does not make videos", None);
    };
    let asked: Asked = match serde_json::from_slice(&req.body) {
        Ok(asked) => asked,
        Err(e) => return fail(400, e.to_string(), None),
    };
    if asked.model.as_deref().is_some_and(|m| m != name) {
        return fail(404, "the model does not exist", Some("model"));
    }
    if asked
        .seconds
        .is_some_and(|s| !(s > 0.0 && s <= MOST_SECONDS))
    {
        return fail(
            400,
            format!("`seconds` runs up to {MOST_SECONDS}"),
            Some("seconds"),
        );
    }
    if asked.steps.is_some_and(|s| !(2..=MOST_STEPS).contains(&s)) {
        return fail(
            400,
            format!("`steps` runs from 2 to {MOST_STEPS}"),
            Some("steps"),
        );
    }
    let aspect = match asked.size.as_deref().map(aspect) {
        Some(None) => return fail(400, "`size` is like 1280x720", Some("size")),
        Some(shape) => shape,
        None => None,
    };
    let request = VideoRequest {
        prompt: asked.prompt,
        seed: asked.seed.unwrap_or_else(fresh),
        seconds: asked.seconds,
        aspect,
        steps: asked.steps,
    };
    let started = Instant::now();
    // Clips uses Worker. Worker tracks WAITING and RUNNING.
    let video = match make.generate(&request) {
        Ok(video) => video,
        Err(e) => match e.downcast_ref::<Refused>() {
            Some(why) => return fail(400, why.0.clone(), Some(why.1)),
            None => return fail(500, e.to_string(), None),
        },
    };
    let info = json!({"fps": video.fps, "frames": video.frames.len(), "sample_rate": video.rate});
    let mut files = vec![("clip.json".to_string(), info.to_string().into_bytes())];
    for (i, frame) in video.frames.iter().enumerate() {
        match frame.png() {
            Ok(png) => files.push((format!("frame_{i:05}.png"), png)),
            Err(e) => return fail(500, e.to_string(), None),
        }
    }
    files.push(("audio.wav".into(), wav(&video.audio, video.rate)));
    let bytes = tar(&files);
    VIDEO_SECONDS.observe(started.elapsed().as_micros() as u64);
    Response {
        status: 200,
        body: Body::Full {
            content_type: "application/x-tar",
            bytes,
        },
    }
}
