//! OpenAI Realtime WebSocket sessions for streaming transcription and speech.

mod audio;
mod dialog;
mod metrics;
mod nemotron;
mod output;
mod prefill;
#[cfg(test)]
mod prefill_test;
mod protocol;
#[cfg(test)]
mod realtime_test;
mod session;
mod vad;
#[cfg(test)]
mod vad_test;
mod voice;
#[cfg(test)]
mod voice_test;

pub use nemotron::{Extras, Opened, OpenedDiarize, open, open_diarize};

use protocol::SessionIntent;
use serde_json::json;
use session::RealtimeSession;
use tessera_http::{Body, Request, Response};
use tessera_tasks::api::{Model, Refused, StreamAsrConfig};
use tessera_ws::WebSocket;

const MAX_WS_MSG: usize = 32 << 20;

fn error_response(status: u16, kind: &str, message: &str, param: Option<&str>) -> Response {
    Response::json(
        status,
        &json!({
            "error": {
                "message": message,
                "type": kind,
                "param": param,
                "code": status,
            }
        }),
    )
}

/// Routes `GET /v1/realtime` WebSocket upgrade requests for `model`.
pub fn route(model: &Model, req: &Request) -> Response {
    let Some(asr) = model.stream_asr.as_ref() else {
        return error_response(
            404,
            "NotFoundError",
            "the model does not support realtime streaming transcription",
            None,
        );
    };
    let headers = match tessera_ws::accept(req, &["realtime"]) {
        Ok(headers) => headers,
        Err(why) => return error_response(426, "UpgradeRequired", why, None),
    };
    let intent = match req.query_param("intent").as_deref() {
        None if model.generator.is_some() => SessionIntent::Conversation,
        None | Some("transcription") => SessionIntent::Transcription,
        Some("conversation") => SessionIntent::Conversation,
        Some(other) => {
            return error_response(
                400,
                "InvalidRequestError",
                &format!("unsupported realtime intent `{other}`"),
                Some("intent"),
            );
        }
    };
    let lookahead = match req.query_param("lookahead") {
        None => None,
        Some(raw) => match raw.parse::<usize>() {
            Ok(n) => Some(n),
            Err(_) => {
                return error_response(
                    400,
                    "InvalidRequestError",
                    "lookahead must be a non-negative integer",
                    Some("lookahead"),
                );
            }
        },
    };
    let config = StreamAsrConfig {
        language: req.query_param("language").filter(|s| !s.is_empty()),
        prompt: req.query_param("prompt").filter(|s| !s.is_empty()),
        lookahead,
    };
    let speaker_diarization = match req.query_param("speaker_diarization").as_deref() {
        None | Some("false") | Some("0") => false,
        Some("true") | Some("1") => true,
        Some(_) => {
            return error_response(
                400,
                "InvalidRequestError",
                "speaker_diarization must be true or false",
                Some("speaker_diarization"),
            );
        }
    };
    let mut sess = match RealtimeSession::open(
        asr.clone(),
        model.info.name.clone(),
        intent,
        config,
        speaker_diarization,
    ) {
        Ok(s) => s,
        Err(e) => {
            if let Some(r) = e.downcast_ref::<Refused>() {
                return error_response(400, "InvalidRequestError", &r.0, Some(r.1));
            }
            return error_response(500, "ServerError", &e.to_string(), None);
        }
    };
    let start = if intent == SessionIntent::Conversation && model.generator.is_some() {
        match dialog::Dialog::prepare(model, sess.id().to_owned()) {
            Ok(start) => Some(start),
            Err(e) => {
                let msg = e.to_string();
                let (status, kind) = if msg.contains("no free slot") {
                    (503, "ServiceUnavailableError")
                } else {
                    (400, "InvalidRequestError")
                };
                return error_response(status, kind, &msg, None);
            }
        }
    } else {
        None
    };
    Response {
        status: 101,
        body: Body::Upgrade {
            headers,
            run: Box::new(move |stream, buf| {
                if let Ok(socket) = WebSocket::server(stream, buf, MAX_WS_MSG) {
                    if let Some(start) = start {
                        match start(socket.sender()) {
                            Ok(dialog) => sess.dialog = Some(dialog),
                            Err(_) => {
                                let _ = socket.sender().close(1011, "failed to start conversation");
                                return;
                            }
                        }
                    }
                    sess.serve(socket);
                }
            }),
        },
    }
}
