//! Audio transcription, speaker diarization, and text-to-speech endpoints.

use crate::http::{Request, Response};
use crate::wire::refuse;
use crate::{Slot, with_model};
use tessera_tasks::audio::{AudioBody, TranscribeError, handle_diarize, handle_transcribe};

crate::endpoint!("POST", "/v1/audio/transcriptions", workload = "transcribe", "tessera:audio_requests_total", "Requests to /v1/audio/transcriptions." => |ctx| audio(ctx.slot, ctx.request, handle_transcribe));
crate::endpoint!("POST", "/v1/diarize", workload = "diarize", "tessera:diarize_requests_total", "Requests to /v1/diarize." => |ctx| audio(ctx.slot, ctx.request, handle_diarize));
crate::endpoint!("POST", "/v1/audio/speech", workload = "speech", "tessera:speech_requests_total", "Requests to /v1/audio/speech." => |ctx| speech(ctx.slot, ctx.request));
crate::endpoint!("GET", "/v1/audio/voices", workload = "speech" => |ctx| speech(ctx.slot, ctx.request));
crate::endpoint!("POST", "/v1/audio/voices", workload = "speech" => |ctx| speech(ctx.slot, ctx.request));
crate::endpoint!(prefix "/v1/audio/voices/", workload = "speech" => |ctx| Some(speech(ctx.slot, ctx.request)));
crate::endpoint!("GET", "/v1/realtime", workload = "live", "tessera:realtime_requests_total", "Requests to /v1/realtime." => |ctx| realtime(ctx.slot, ctx.request));

type Run = fn(&crate::Model, Option<&str>, &[u8]) -> Result<AudioBody, TranscribeError>;

fn audio(slot: &Slot, req: &Request, f: Run) -> Response {
    with_model(slot, |m| {
        let out = f(m, req.header("content-type"), &req.body)
            .map_err(|e| refuse(e.status, e.message, e.field))?;
        Ok(crate::full(out.content_type, out.bytes))
    })
    .unwrap_or_else(Into::into)
}

fn speech(slot: &Slot, req: &Request) -> Response {
    with_model(slot, |m| Ok(tessera_speech::route(m, req))).unwrap_or_else(Into::into)
}

fn realtime(slot: &Slot, req: &Request) -> Response {
    with_model(slot, |m| Ok(tessera_realtime::route(m, req))).unwrap_or_else(Into::into)
}
