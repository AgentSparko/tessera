//! Turns server events into per-turn latencies.

use super::wer::words;
use serde::Serialize;
use serde_json::Value;
use std::collections::BTreeMap;

const LATENCY_KEY: &str = "speech_to_speech.turn_latency";
/// Server timings, in seconds. Reported as `_ms`.
const SECONDS: [&str; 9] = [
    "vad_decision_s",
    "hold_s",
    "stt_s",
    "ttft_s",
    "clause_s",
    "llm_s",
    "tts_ttfa_s",
    "e2e_s",
    "audio_s",
];

/// Event that completes the measured turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Wait {
    Transcript,
    FirstAudio,
    ResponseDone,
    TextDone,
}

/// The server's own breakdown of one response.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Server {
    pub status: String,
    pub smart_status: Option<String>,
    pub tts_rtf: Option<f64>,
    pub ms: BTreeMap<String, f64>,
}

/// A user turn on the run clock, in ms.
#[derive(Debug, Clone, Copy)]
pub struct Anchor {
    /// Audio position of the first voiced sample.
    pub audio_start_ms: f64,
    /// Audio position just past the last voiced sample.
    pub audio_end_ms: f64,
    /// Send completion of the chunk with the first voiced sample.
    pub first_ms: f64,
    /// Send completion of the chunk with the last voiced sample.
    pub last_ms: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    Delta(String),
    Completed(String),
    Stopped,
    ReplyText,
    /// Decoded bytes of one reply audio chunk.
    Audio(usize),
    Done {
        status: String,
        latency: Result<Option<Server>, String>,
    },
    Error(String),
}

/// A server event and its receipt time.
#[derive(Debug, Clone)]
pub struct Seen {
    pub at_ms: f64,
    pub event: Event,
}

/// The latency string in `response.metadata`. Absent is `None`.
fn server_latency(metadata: &Value) -> Result<Option<Server>, String> {
    let Some(raw) = metadata.get(LATENCY_KEY) else {
        return Ok(None);
    };
    let text = raw.as_str().ok_or("turn_latency is not a string")?;
    let parsed: Value = serde_json::from_str(text).map_err(|e| format!("turn_latency: {e}"))?;
    let obj = parsed.as_object().ok_or("turn_latency is not an object")?;
    let text_of = |key: &str| obj.get(key).and_then(Value::as_str).map(str::to_string);
    let mut ms = BTreeMap::new();
    for key in SECONDS {
        if let Some(s) = obj.get(key).and_then(Value::as_f64) {
            ms.insert(format!("{}_ms", key.trim_end_matches("_s")), s * 1e3);
        }
    }
    Ok(Some(Server {
        status: text_of("status").unwrap_or_default(),
        smart_status: text_of("smart_status"),
        tts_rtf: obj.get("tts_rtf").and_then(Value::as_f64),
        ms,
    }))
}

/// Reads timed events. Others return `None`.
pub(super) fn parse_event(v: &Value) -> Option<Event> {
    let text = |key: &str| {
        v.get(key)
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string()
    };
    match v.get("type")?.as_str()? {
        "conversation.item.input_audio_transcription.delta" => Some(Event::Delta(text("delta"))),
        "conversation.item.input_audio_transcription.completed" => {
            Some(Event::Completed(text("transcript")))
        }
        "input_audio_buffer.speech_stopped" => Some(Event::Stopped),
        "response.output_text.delta" | "response.text.delta"
            if v["delta"].as_str().is_some_and(|s| !s.is_empty()) =>
        {
            Some(Event::ReplyText)
        }
        "response.output_audio.delta" | "response.audio.delta" => {
            let b64 = text("delta");
            let pad = b64.bytes().rev().take_while(|&b| b == b'=').count();
            Some(Event::Audio((b64.len() / 4 * 3).saturating_sub(pad)))
        }
        "response.done" => Some(Event::Done {
            status: v
                .pointer("/response/status")
                .and_then(Value::as_str)
                .unwrap_or("completed")
                .to_string(),
            latency: server_latency(v.pointer("/response/metadata").unwrap_or(&Value::Null)),
        }),
        "error" => Some(Event::Error(
            v.pointer("/error/message")
                .and_then(Value::as_str)
                .unwrap_or("error event")
                .to_string(),
        )),
        _ => None,
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct TurnReport {
    pub turn: usize,
    pub audio_start_ms: f64,
    pub audio_end_ms: f64,
    /// Run-clock send completion of the first voiced sample.
    pub first_sent_ms: f64,
    /// Run-clock send completion of the last voiced sample.
    pub last_sent_ms: f64,
    /// First voiced sample sent to first transcript delta.
    pub first_partial_ms: Option<f64>,
    /// Last voiced sample sent to the delta completing the text.
    pub text_complete_ms: Option<f64>,
    /// Last voiced sample sent to the last `speech_stopped`.
    pub speech_stopped_ms: Option<f64>,
    /// Last voiced sample sent to the last `transcription.completed`.
    pub final_ms: Option<f64>,
    /// Last voiced sample sent to first reply text.
    pub first_text_ms: Option<f64>,
    /// Last voiced sample sent to first reply audio.
    pub first_audio_ms: Option<f64>,
    /// Last voiced sample sent to the last `response.done`.
    pub response_done_ms: Option<f64>,
    /// Status of the last response.
    pub response_status: Option<String>,
    /// Responses of this turn that did not complete.
    pub bad_responses: usize,
    /// Server breakdown of the last response.
    pub server: Option<Server>,
    pub audio_bytes: usize,
    pub transcript: String,
    /// All transcript deltas joined.
    pub partial: String,
    /// Why the turn failed, if it did.
    pub error: Option<&'static str>,
    /// More events could still complete this turn.
    #[serde(skip)]
    pub pending: bool,
}

/// The latest turn that had started sending.
fn turn_of(anchors: &[Anchor], at_ms: f64) -> usize {
    anchors
        .iter()
        .rposition(|a| a.first_ms <= at_ms)
        .unwrap_or(0)
}

fn completes(deltas: &[(f64, &str)], transcript: &str) -> Option<f64> {
    let want = words(transcript);
    if want.is_empty() {
        return None;
    }
    let mut have = String::new();
    for (at, text) in deltas {
        have.push_str(text);
        if words(&have) == want {
            return Some(*at);
        }
    }
    None
}

fn turn_report(turn: usize, a: &Anchor, seen: &[&Seen], wait: Wait) -> TurnReport {
    let mut r = TurnReport {
        turn,
        audio_start_ms: a.audio_start_ms,
        audio_end_ms: a.audio_end_ms,
        first_sent_ms: a.first_ms,
        last_sent_ms: a.last_ms,
        first_partial_ms: None,
        text_complete_ms: None,
        speech_stopped_ms: None,
        final_ms: None,
        first_text_ms: None,
        first_audio_ms: None,
        response_done_ms: None,
        response_status: None,
        bad_responses: 0,
        server: None,
        audio_bytes: 0,
        transcript: String::new(),
        partial: String::new(),
        error: None,
        pending: false,
    };
    let mut deltas = Vec::new();
    let mut finals = Vec::new();
    let mut bad = None;
    let mut bad_metadata = false;
    for s in seen {
        let after_last = Some(s.at_ms - a.last_ms);
        match &s.event {
            Event::Delta(t) if !t.trim().is_empty() => {
                r.first_partial_ms.get_or_insert(s.at_ms - a.first_ms);
                r.partial.push_str(t);
                deltas.push((s.at_ms, t.as_str()));
            }
            Event::Completed(t) => {
                r.final_ms = after_last;
                finals.push(t.as_str());
            }
            Event::Stopped => r.speech_stopped_ms = after_last,
            Event::ReplyText => {
                r.first_text_ms.get_or_insert(s.at_ms - a.last_ms);
            }
            Event::Audio(n) if *n > 0 => {
                r.first_audio_ms.get_or_insert(s.at_ms - a.last_ms);
                r.audio_bytes += n;
            }
            Event::Done { status, latency } => {
                r.response_done_ms = after_last;
                r.response_status = Some(status.clone());
                if status != "completed" {
                    r.bad_responses += 1;
                    bad = Some(match status.as_str() {
                        "cancelled" => "response_cancelled",
                        "failed" => "response_failed",
                        _ => "response_incomplete",
                    });
                }
                match latency {
                    Ok(server) => r.server = server.clone(),
                    Err(_) => bad_metadata = true,
                }
            }
            _ => {}
        }
    }
    r.transcript = finals.join(" ");
    r.text_complete_ms = completes(&deltas, &r.transcript).map(|at| at - a.last_ms);
    let done = r.response_done_ms.is_some();
    let no_audio =
        matches!(wait, Wait::FirstAudio | Wait::ResponseDone) && r.first_audio_ms.is_none();
    r.pending = r.final_ms.is_none()
        || match wait {
            Wait::Transcript => false,
            Wait::FirstAudio => no_audio && !done,
            Wait::ResponseDone | Wait::TextDone => !done,
        };
    r.error = if r.final_ms.is_none() {
        Some("no_final")
    } else if bad.is_some() {
        bad
    } else if bad_metadata {
        Some("bad_turn_latency")
    } else if wait != Wait::Transcript
        && (r.first_audio_ms.is_some_and(|ms| ms < 0.0)
            || r.first_text_ms.is_some_and(|ms| ms < 0.0))
    {
        Some("reply_before_speech_end")
    } else if no_audio {
        Some("no_first_audio")
    } else if wait == Wait::TextDone && r.first_text_ms.is_none() {
        Some("no_first_text")
    } else if matches!(wait, Wait::ResponseDone | Wait::TextDone) && !done {
        Some("no_response_done")
    } else {
        None
    };
    r
}

/// One report per turn.
pub fn score(anchors: &[Anchor], seen: &[Seen], wait: Wait) -> Vec<TurnReport> {
    let mut parts: Vec<Vec<&Seen>> = vec![Vec::new(); anchors.len()];
    for s in seen {
        parts[turn_of(anchors, s.at_ms)].push(s);
    }
    let mut out = Vec::with_capacity(anchors.len());
    for (turn, (a, part)) in anchors.iter().zip(&parts).enumerate() {
        out.push(turn_report(turn, a, part, wait));
    }
    out
}
