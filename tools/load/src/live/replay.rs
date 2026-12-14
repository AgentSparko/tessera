use super::Config;
use super::audio::{RATE, Voiced};
use super::score::{Anchor, Event, Seen, parse_event, score};
use serde_json::{Value, json};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::thread;
use std::time::{Duration, Instant};
use tessera_http::base64;
use tessera_ws::{Message, WebSocket, WsSender, connect};

/// Same cap as the server's own message limit.
const MAX_MSG: usize = 32 << 20;

enum Inbound {
    Event(Instant, Value),
    End(String),
}

pub struct Capture {
    pub anchors: Vec<Anchor>,
    pub seen: Vec<Seen>,
    /// How far each chunk went out after it was due.
    pub lag_ms: Vec<f64>,
    /// Why the connection ended before every turn finished.
    pub closed: Option<String>,
}

fn millis(d: Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

fn read_loop(mut ws: WebSocket, tx: Sender<Inbound>) {
    let end = loop {
        match ws.recv() {
            Ok(Some(Message::Text(text))) => {
                let at = Instant::now();
                let event = serde_json::from_str(&text).unwrap_or_else(|e| {
                    json!({"type": "error", "error": {"message": format!("malformed event: {e}")}})
                });
                if tx.send(Inbound::Event(at, event)).is_err() {
                    return;
                }
            }
            Ok(Some(Message::Binary(_))) => break "unexpected binary frame".to_string(),
            Ok(Some(Message::Close(info))) => break format!("server closed {info:?}"),
            Ok(None) => break "connection closed".to_string(),
            Err(e) => break e.to_string(),
        }
    };
    let _ = tx.send(Inbound::End(end));
}

fn error_text(v: &Value) -> String {
    v.pointer("/error/message")
        .and_then(Value::as_str)
        .unwrap_or("error event")
        .to_string()
}

/// Waits for an event type ending in `suffix`.
fn await_type(rx: &Receiver<Inbound>, suffix: &str, timeout: Duration) -> Result<Value, String> {
    let deadline = Instant::now() + timeout;
    loop {
        let left = deadline.saturating_duration_since(Instant::now());
        match rx.recv_timeout(left) {
            Ok(Inbound::Event(_, v)) => match v["type"].as_str() {
                Some(t) if t.ends_with(suffix) => return Ok(v),
                Some("error") => return Err(error_text(&v)),
                _ => {}
            },
            Ok(Inbound::End(why)) => return Err(why),
            Err(_) => return Err(format!("no {suffix} within {timeout:?}")),
        }
    }
}

fn merge(into: &mut Value, from: &Value) {
    match (into, from) {
        (Value::Object(a), Value::Object(b)) => {
            for (key, value) in b {
                merge(a.entry(key).or_insert(Value::Null), value);
            }
        }
        (a, b) => *a = b.clone(),
    }
}

/// A profile server must echo its lookahead and input rate.
fn check_session(ready: &Value, lookahead: Option<usize>) -> Result<(), String> {
    let session = &ready["session"];
    if let Some(lookahead) = lookahead {
        let got = session
            .pointer("/input_audio_transcription/lookahead")
            .and_then(Value::as_u64);
        if got != Some(lookahead as u64) {
            return Err(format!("server lookahead {got:?}, wanted {lookahead}"));
        }
    }
    let rate = session
        .pointer("/audio/input/format/rate")
        .and_then(Value::as_u64);
    if rate != Some(RATE as u64) && (rate.is_some() || lookahead.is_some()) {
        return Err(format!("server input rate {rate:?}, wanted {RATE}"));
    }
    Ok(())
}

fn absorb(msg: Inbound, t0: Instant, seen: &mut Vec<Seen>) -> Option<String> {
    match msg {
        Inbound::Event(at, v) => {
            if let Some(event) = parse_event(&v) {
                let at_ms = millis(at.saturating_duration_since(t0));
                seen.push(Seen { at_ms, event });
            }
            None
        }
        Inbound::End(why) => Some(why),
    }
}

fn anchors(turns: &[Voiced], sent_ms: &[f64], chunk: usize) -> Vec<Anchor> {
    let ms = |sample: usize| sample as f64 * 1e3 / RATE as f64;
    let mut out = Vec::with_capacity(turns.len());
    for v in turns {
        out.push(Anchor {
            audio_start_ms: ms(v.start),
            audio_end_ms: ms(v.end),
            first_ms: sent_ms[v.start / chunk],
            last_ms: sent_ms[(v.end - 1) / chunk],
        });
    }
    out
}

fn open_session(
    cfg: &Config,
    lookahead: Option<usize>,
    tx: &WsSender,
    rx: &Receiver<Inbound>,
) -> Result<(), String> {
    let timeout = Duration::from_millis(cfg.timeout_ms);
    let setup = |e: String| format!("session: {e}");
    await_type(rx, "session.created", timeout).map_err(setup)?;
    // The legacy server only takes the unformatted 16 kHz default.
    let session = match lookahead {
        Some(_) => json!({"audio": {"input": {"format": {"type": "audio/pcm", "rate": RATE}}}}),
        None => json!({"type": "realtime"}),
    };
    let mut update = json!({"type": "session.update", "session": session});
    if let Some(extra) = &cfg.session {
        merge(&mut update["session"], extra);
    }
    tx.send_text(&update.to_string())
        .map_err(|e| format!("send: {e}"))?;
    let ready = await_type(rx, "session.updated", timeout).map_err(setup)?;
    check_session(&ready, lookahead).map_err(setup)
}

struct Paced {
    t0: Instant,
    sent_ms: Vec<f64>,
    lag_ms: Vec<f64>,
}

/// Sends each chunk when its last sample is due.
fn pace(
    pcm: &[i16],
    chunk: usize,
    tx: &WsSender,
    rx: &Receiver<Inbound>,
    seen: &mut Vec<Seen>,
) -> Result<Paced, String> {
    let t0 = Instant::now();
    let mut paced = Paced {
        t0,
        sent_ms: Vec::new(),
        lag_ms: Vec::new(),
    };
    for (i, samples) in pcm.chunks(chunk).enumerate() {
        let end = (i * chunk + samples.len()) as u64;
        let due = t0 + Duration::from_nanos(end * 1_000_000_000 / RATE as u64);
        if let Some(wait) = due.checked_duration_since(Instant::now()) {
            thread::sleep(wait);
        }
        let bytes: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
        let event = format!(
            r#"{{"type":"input_audio_buffer.append","audio":"{}"}}"#,
            base64(&bytes)
        );
        tx.send_text(&event).map_err(|e| format!("send: {e}"))?;
        let sent = Instant::now();
        paced.sent_ms.push(millis(sent - t0));
        paced
            .lag_ms
            .push(millis(sent.saturating_duration_since(due)));
        while let Ok(msg) = rx.try_recv() {
            let Some(why) = absorb(msg, t0, seen) else {
                continue;
            };
            let server = seen.iter().find_map(|s| match &s.event {
                Event::Error(m) => Some(format!(" ({m})")),
                _ => None,
            });
            return Err(format!("closed: {why}{}", server.unwrap_or_default()));
        }
    }
    Ok(paced)
}

/// Collects events until every turn completes or time is up.
fn settle(
    cfg: &Config,
    anchors: &[Anchor],
    t0: Instant,
    rx: &Receiver<Inbound>,
    seen: &mut Vec<Seen>,
) -> Option<String> {
    let deadline = Instant::now() + Duration::from_millis(cfg.timeout_ms);
    while score(anchors, seen, cfg.wait()).iter().any(|r| r.pending) {
        let left = deadline.checked_duration_since(Instant::now())?;
        let msg = rx.recv_timeout(left).ok()?;
        if let Some(why) = absorb(msg, t0, seen) {
            return Some(why);
        }
    }
    None
}

fn drive(
    cfg: &Config,
    lookahead: Option<usize>,
    (pcm, turns): (&[i16], &[Voiced]),
    tx: &WsSender,
    rx: &Receiver<Inbound>,
) -> Result<Capture, String> {
    open_session(cfg, lookahead, tx, rx)?;
    let chunk = cfg.chunk_ms * RATE / 1000;
    let mut seen = Vec::new();
    let paced = pace(pcm, chunk, tx, rx, &mut seen)?;
    let anchors = anchors(turns, &paced.sent_ms, chunk);
    let closed = settle(cfg, &anchors, paced.t0, rx, &mut seen);
    Ok(Capture {
        anchors,
        seen,
        lag_ms: paced.lag_ms,
        closed,
    })
}

/// Streams audio at real-time pace and records server events.
pub fn replay(
    cfg: &Config,
    lookahead: Option<usize>,
    audio: (&[i16], &[Voiced]),
) -> Result<Capture, String> {
    let intent = if cfg.conversation {
        "conversation"
    } else {
        "transcription"
    };
    let target = match lookahead {
        Some(n) => format!("/v1/realtime?intent={intent}&lookahead={n}"),
        None => "/v1/realtime".to_string(),
    };
    let timeout = Duration::from_millis(cfg.timeout_ms);
    let auth = ("realtime", cfg.bearer.as_ref().map(|t| t.0.as_str()));
    let ws =
        connect(&cfg.addr, &target, auth, timeout, MAX_MSG).map_err(|e| format!("connect: {e}"))?;
    let tx = ws.sender();
    let (events, rx) = channel();
    let reader = thread::spawn(move || read_loop(ws, events));
    let result = drive(cfg, lookahead, audio, &tx, &rx);
    let _ = tx.close(1000, "");
    let _ = tx.shutdown();
    let _ = reader.join();
    result
}
