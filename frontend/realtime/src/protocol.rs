//! OpenAI Realtime wire protocol parsing and event serialization.

use crate::audio::AudioFormat;
use crate::vad::ServerVad;
use serde_json::{Value, json};
use tessera_tasks::api::{StreamAsrConfig, WordTimestamp};

/// Operating mode of a Realtime WebSocket session.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SessionIntent {
    /// Transcription-only mode (`?intent=transcription`).
    Transcription,
    /// Full session mode extensible for future speech-to-speech.
    Conversation,
}

impl SessionIntent {
    /// Turn detection in effect until the client sets its own.
    pub fn vad(self) -> ServerVad {
        let mut vad = ServerVad::default();
        if self == Self::Conversation {
            vad.silence_duration_ms = 200;
        }
        vad
    }

    /// Conversations use the smallest supported lookahead.
    pub fn lookahead(self, supported: &[usize]) -> Option<usize> {
        match self {
            Self::Conversation => supported.iter().copied().min(),
            Self::Transcription => None,
        }
    }
}

/// Mutable session configuration mirrored in session events.
#[derive(Clone, Debug)]
pub(crate) struct SessionState {
    pub id: String,
    pub model: String,
    pub intent: SessionIntent,
    pub format: AudioFormat,
    pub asr: StreamAsrConfig,
    pub vad: Option<ServerVad>,
    pub speaker_diarization: bool,
}

/// Optional field updates from `session.update` or `transcription_session.update`.
#[derive(Clone, Debug, Default)]
pub(crate) struct SessionPatch {
    pub format: Option<AudioFormat>,
    pub language: Option<Option<String>>,
    pub prompt: Option<Option<String>>,
    pub lookahead: Option<Option<usize>>,
    pub vad: Option<Option<ServerVad>>,
    pub speaker_diarization: Option<bool>,
}

/// Parsed Realtime client event.
#[derive(Debug)]
pub(crate) enum ClientEvent {
    Update {
        event_id: Option<String>,
        patch: SessionPatch,
    },
    AppendAudio {
        event_id: Option<String>,
        audio: String,
    },
    Commit {
        event_id: Option<String>,
    },
    Clear,
    Unsupported {
        event_id: Option<String>,
        kind: String,
    },
}

/// Protocol error formatted into a server `error` event.
#[derive(Debug)]
pub(crate) struct ProtoError {
    pub kind: &'static str,
    pub code: &'static str,
    pub message: String,
    pub param: Option<String>,
    pub client_event_id: Option<String>,
}

impl ProtoError {
    pub fn invalid(
        code: &'static str,
        message: impl Into<String>,
        param: Option<&str>,
        client_event_id: Option<String>,
    ) -> Self {
        Self {
            kind: "invalid_request_error",
            code,
            message: message.into(),
            param: param.map(str::to_string),
            client_event_id,
        }
    }

    pub fn server(message: impl Into<String>, client_event_id: Option<String>) -> Self {
        Self {
            kind: "server_error",
            code: "server_error",
            message: message.into(),
            param: None,
            client_event_id,
        }
    }
}

fn opt_str(v: &Value) -> Result<Option<String>, &'static str> {
    match v {
        Value::Null => Ok(None),
        Value::String(s) => {
            let trimmed = s.trim();
            Ok((!trimmed.is_empty()).then(|| trimmed.to_string()))
        }
        _ => Err("expected a string or null"),
    }
}

fn parse_format_value(v: &Value) -> Result<AudioFormat, &'static str> {
    match v {
        Value::String(s) => AudioFormat::parse_str(s),
        Value::Object(map) => {
            let kind = map
                .get("type")
                .and_then(Value::as_str)
                .ok_or("audio format object needs string `type`")?;
            let rate = match map.get("rate") {
                None | Some(Value::Null) => None,
                Some(r) => {
                    let n = r.as_u64().ok_or("audio format rate must be integer")?;
                    Some(u32::try_from(n).map_err(|_| "audio format rate out of range")?)
                }
            };
            AudioFormat::parse_mime(kind, rate)
        }
        _ => Err("invalid input audio format"),
    }
}

fn parse_vad(v: &Value, current: ServerVad) -> Result<Option<ServerVad>, &'static str> {
    if v.is_null() {
        return Ok(None);
    }
    let obj = v
        .as_object()
        .ok_or("turn_detection must be object or null")?;
    let kind = obj
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or("server_vad");
    if kind != "server_vad" {
        return Err("only turn_detection.type `server_vad` is supported");
    }
    let mut cfg = current;
    if let Some(t) = obj.get("threshold").filter(|v| !v.is_null()) {
        cfg.threshold = t
            .as_f64()
            .ok_or("turn_detection.threshold must be a number")? as f32;
    }
    if let Some(p) = obj.get("prefix_padding_ms").filter(|v| !v.is_null()) {
        let n = p
            .as_u64()
            .ok_or("turn_detection.prefix_padding_ms must be integer")?;
        cfg.prefix_padding_ms = u32::try_from(n).map_err(|_| "prefix_padding_ms too large")?;
    }
    if let Some(s) = obj.get("silence_duration_ms").filter(|v| !v.is_null()) {
        let n = s
            .as_u64()
            .ok_or("turn_detection.silence_duration_ms must be integer")?;
        cfg.silence_duration_ms = u32::try_from(n).map_err(|_| "silence_duration_ms too large")?;
    }
    Ok(Some(cfg.validate()?))
}

fn parse_transcription(
    v: &Value,
    patch: &mut SessionPatch,
    eid: &Option<String>,
) -> Result<(), ProtoError> {
    let Some(obj) = v.as_object() else {
        return Err(ProtoError::invalid(
            "invalid_value",
            "input_audio_transcription must be an object",
            Some("session.input_audio_transcription"),
            eid.clone(),
        ));
    };
    if let Some(lang) = obj.get("language") {
        let parsed = opt_str(lang).map_err(|m| {
            ProtoError::invalid(
                "invalid_value",
                m,
                Some("session.input_audio_transcription.language"),
                eid.clone(),
            )
        })?;
        patch.language = Some(parsed);
    }
    if let Some(prompt) = obj.get("prompt") {
        let parsed = opt_str(prompt).map_err(|m| {
            ProtoError::invalid(
                "invalid_value",
                m,
                Some("session.input_audio_transcription.prompt"),
                eid.clone(),
            )
        })?;
        patch.prompt = Some(parsed);
    }
    if let Some(look) = obj.get("lookahead") {
        let parsed = match look {
            Value::Null => None,
            v => {
                let n = v.as_u64().ok_or_else(|| {
                    ProtoError::invalid(
                        "invalid_value",
                        "lookahead must be a non-negative integer",
                        Some("session.input_audio_transcription.lookahead"),
                        eid.clone(),
                    )
                })?;
                Some(n as usize)
            }
        };
        patch.lookahead = Some(parsed);
    }
    if let Some(sd) = obj.get("speaker_diarization") {
        patch.speaker_diarization = Some(parse_bool_field(
            sd,
            "session.input_audio_transcription.speaker_diarization",
            eid,
        )?);
    }
    Ok(())
}

fn parse_bool_field(
    v: &Value,
    param: &'static str,
    eid: &Option<String>,
) -> Result<bool, ProtoError> {
    v.as_bool().ok_or_else(|| {
        ProtoError::invalid(
            "invalid_value",
            "expected a boolean",
            Some(param),
            eid.clone(),
        )
    })
}

fn parse_input_fields(
    obj: &serde_json::Map<String, Value>,
    keys: (&str, &str, &str),
    params: (&str, &str),
    current_vad: ServerVad,
    eid: &Option<String>,
    patch: &mut SessionPatch,
) -> Result<(), ProtoError> {
    if let Some(fmt) = obj.get(keys.0) {
        patch.format =
            Some(parse_format_value(fmt).map_err(|m| {
                ProtoError::invalid("invalid_value", m, Some(params.0), eid.clone())
            })?);
    }
    if let Some(tr) = obj.get(keys.1)
        && !tr.is_null()
    {
        parse_transcription(tr, patch, eid)?;
    }
    if let Some(td) = obj.get(keys.2) {
        patch.vad =
            Some(parse_vad(td, current_vad).map_err(|m| {
                ProtoError::invalid("invalid_value", m, Some(params.1), eid.clone())
            })?);
    }
    Ok(())
}

fn parse_update(
    obj: &serde_json::Map<String, Value>,
    current_vad: ServerVad,
    eid: Option<String>,
) -> Result<ClientEvent, ProtoError> {
    let session = obj
        .get("session")
        .and_then(Value::as_object)
        .ok_or_else(|| {
            ProtoError::invalid(
                "missing_required_parameter",
                "session update requires a `session` object",
                Some("session"),
                eid.clone(),
            )
        })?;
    let mut patch = SessionPatch::default();
    parse_input_fields(
        session,
        (
            "input_audio_format",
            "input_audio_transcription",
            "turn_detection",
        ),
        ("session.input_audio_format", "session.turn_detection"),
        current_vad,
        &eid,
        &mut patch,
    )?;
    if let Some(sd) = session.get("speaker_diarization") {
        patch.speaker_diarization =
            Some(parse_bool_field(sd, "session.speaker_diarization", &eid)?);
    }
    // Also accept GA `session.audio.input.{format,transcription,turn_detection}`.
    if let Some(input) = session
        .get("audio")
        .and_then(|a| a.get("input"))
        .and_then(Value::as_object)
    {
        parse_input_fields(
            input,
            ("format", "transcription", "turn_detection"),
            (
                "session.audio.input.format",
                "session.audio.input.turn_detection",
            ),
            current_vad,
            &eid,
            &mut patch,
        )?;
    }
    Ok(ClientEvent::Update {
        event_id: eid,
        patch,
    })
}

/// Parses one JSON client event from a WebSocket text frame.
pub(crate) fn parse_client(text: &str, current_vad: ServerVad) -> Result<ClientEvent, ProtoError> {
    let val: Value = serde_json::from_str(text).map_err(|e| {
        ProtoError::invalid("invalid_json", format!("malformed JSON: {e}"), None, None)
    })?;
    let obj = val.as_object().ok_or_else(|| {
        ProtoError::invalid(
            "invalid_json",
            "event payload must be a JSON object",
            None,
            None,
        )
    })?;
    let eid = obj
        .get("event_id")
        .and_then(Value::as_str)
        .map(str::to_string);
    let kind = obj.get("type").and_then(Value::as_str).ok_or_else(|| {
        ProtoError::invalid(
            "missing_required_parameter",
            "client event missing string `type`",
            Some("type"),
            eid.clone(),
        )
    })?;
    match kind {
        "transcription_session.update" | "session.update" => parse_update(obj, current_vad, eid),
        "input_audio_buffer.append" => {
            let audio = obj
                .get("audio")
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    ProtoError::invalid(
                        "missing_required_parameter",
                        "input_audio_buffer.append requires string `audio`",
                        Some("audio"),
                        eid.clone(),
                    )
                })?
                .to_string();
            Ok(ClientEvent::AppendAudio {
                event_id: eid,
                audio,
            })
        }
        "input_audio_buffer.commit" => Ok(ClientEvent::Commit { event_id: eid }),
        "input_audio_buffer.clear" => Ok(ClientEvent::Clear),
        other => Ok(ClientEvent::Unsupported {
            event_id: eid,
            kind: other.to_string(),
        }),
    }
}

/// Serializes the session payload for `*.created` / `*.updated` events.
pub(crate) fn session_event(event_id: &str, created: bool, state: &SessionState) -> Value {
    let kind = match (state.intent, created) {
        (SessionIntent::Transcription, true) => "transcription_session.created",
        (SessionIntent::Transcription, false) => "transcription_session.updated",
        (SessionIntent::Conversation, true) => "session.created",
        (SessionIntent::Conversation, false) => "session.updated",
    };
    let td = match state.vad {
        Some(v) => json!({
            "type": "server_vad",
            "threshold": v.threshold,
            "prefix_padding_ms": v.prefix_padding_ms,
            "silence_duration_ms": v.silence_duration_ms,
        }),
        None => Value::Null,
    };
    let transcription = json!({
        "model": state.model,
        "language": state.asr.language,
        "prompt": state.asr.prompt,
        "lookahead": state.asr.lookahead,
        "speaker_diarization": state.speaker_diarization,
    });
    let session = json!({
        "id": state.id,
        "object": match state.intent {
            SessionIntent::Transcription => "realtime.transcription_session",
            SessionIntent::Conversation => "realtime.session",
        },
        "input_audio_format": state.format.beta_name(),
        "input_audio_transcription": transcription,
        "turn_detection": td,
        "speaker_diarization": state.speaker_diarization,
        "audio": {
            "input": {
                "format": {
                    "type": state.format.mime_type(),
                    "rate": state.format.sample_rate(),
                },
                "transcription": transcription,
                "turn_detection": td,
            }
        }
    });
    json!({
        "event_id": event_id,
        "type": kind,
        "session": session,
    })
}

pub(crate) fn speech_started(event_id: &str, audio_start_ms: u64, item_id: &str) -> Value {
    json!({
        "event_id": event_id,
        "type": "input_audio_buffer.speech_started",
        "audio_start_ms": audio_start_ms,
        "item_id": item_id,
    })
}

pub(crate) fn speech_stopped(event_id: &str, audio_end_ms: u64, item_id: &str) -> Value {
    json!({
        "event_id": event_id,
        "type": "input_audio_buffer.speech_stopped",
        "audio_end_ms": audio_end_ms,
        "item_id": item_id,
    })
}

pub(crate) fn buffer_committed(event_id: &str, prev: Option<&str>, item_id: &str) -> Value {
    json!({
        "event_id": event_id,
        "type": "input_audio_buffer.committed",
        "previous_item_id": prev,
        "item_id": item_id,
    })
}

pub(crate) fn buffer_cleared(event_id: &str) -> Value {
    json!({
        "event_id": event_id,
        "type": "input_audio_buffer.cleared",
    })
}

pub(crate) fn transcript_delta(
    event_id: &str,
    item_id: &str,
    delta: &str,
    speaker: Option<&str>,
) -> Value {
    let mut v = json!({
        "event_id": event_id,
        "type": "conversation.item.input_audio_transcription.delta",
        "item_id": item_id,
        "content_index": 0,
        "delta": delta,
    });
    if let Some(spk) = speaker {
        v["speaker"] = json!(spk);
    }
    v
}

pub(crate) fn transcript_done(
    event_id: &str,
    item_id: &str,
    transcript: &str,
    speaker: Option<&str>,
    words: &[WordTimestamp],
) -> Value {
    let mut v = json!({
        "event_id": event_id,
        "type": "conversation.item.input_audio_transcription.completed",
        "item_id": item_id,
        "content_index": 0,
        "transcript": transcript,
    });
    if let Some(spk) = speaker {
        v["speaker"] = json!(spk);
    }
    if !words.is_empty() {
        v["words"] = json!(words);
    }
    v
}

pub(crate) fn error_event(event_id: &str, err: &ProtoError) -> Value {
    json!({
        "event_id": event_id,
        "type": "error",
        "error": {
            "type": err.kind,
            "code": err.code,
            "message": err.message,
            "param": err.param,
            "event_id": err.client_event_id,
        }
    })
}
