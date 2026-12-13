//! Health checks and streamed completions over HTTP.

use crate::Failure;
use serde::Deserialize;
use serde::de::{Deserializer, IgnoredAny, SeqAccess, Visitor};
use std::borrow::Cow;
use std::fmt;
use std::io::{BufRead, BufReader};
use std::time::Instant;

/// One completion, from the client's side.
pub(crate) struct Sample {
    pub tokens: usize,
    pub ttft_ms: f64,
    pub latency_ms: f64,
}

/// First choice's `finish_reason`, decoded without allocating a `Vec`.
struct FirstChoice(bool);

impl<'de> Deserialize<'de> for FirstChoice {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct FirstVisitor;

        impl<'de> Visitor<'de> for FirstVisitor {
            type Value = FirstChoice;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a sequence of choices")
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let first: Option<Choice<'de>> = seq.next_element()?;
                while seq.next_element::<IgnoredAny>()?.is_some() {}
                Ok(FirstChoice(first.and_then(|c| c.finish_reason).is_some()))
            }
        }

        deserializer.deserialize_seq(FirstVisitor)
    }
}

/// One `data:` chunk. The last choice carries a reason.
#[derive(Deserialize)]
struct Piece {
    choices: FirstChoice,
}

#[derive(Deserialize)]
struct Choice<'a> {
    #[serde(borrow)]
    finish_reason: Option<Cow<'a, str>>,
}

/// Whether one SSE JSON chunk marks completion via `finish_reason`.
fn chunk_finished(data: &str) -> Result<bool, serde_json::Error> {
    let piece: Piece = serde_json::from_str(data)?;
    Ok(piece.choices.0)
}

/// The response, or its status and body as the error.
fn send(request: ureq::Request, body: Option<&str>) -> Result<ureq::Response, Failure> {
    let sent = match body {
        Some(body) => request
            .set("Content-Type", "application/json")
            .send_string(body),
        None => request.call(),
    };
    match sent {
        Ok(response) => Ok(response),
        Err(ureq::Error::Status(code, response)) => {
            let text = response.into_string().unwrap_or_default();
            Err(format!("HTTP {code}: {text}").into())
        }
        Err(e) => Err(e.into()),
    }
}

pub(crate) fn health(agent: &ureq::Agent, url: &str) -> Result<(), Failure> {
    // A status other than 200 is an error here.
    send(agent.get(&format!("{url}/health")), None)?;
    Ok(())
}

/// Streams one completion. Times the first token and the end.
pub(crate) fn complete(agent: &ureq::Agent, url: &str, body: &str) -> Result<Sample, Failure> {
    let start = Instant::now();
    let response = send(agent.post(&format!("{url}/v1/completions")), Some(body))?;
    if response.content_type() != "text/event-stream" {
        return Err("expected text/event-stream".into());
    }
    let (mut tokens, mut first, mut done) = (0, None, None);
    let mut reader = BufReader::new(response.into_reader());
    let mut line = String::with_capacity(256);
    loop {
        line.clear();
        if reader.read_line(&mut line)? == 0 {
            break;
        }
        let raw = line.strip_suffix('\n').unwrap_or(&line);
        let raw = raw.strip_suffix('\r').unwrap_or(raw);
        let Some(data) = raw.strip_prefix("data:") else {
            continue;
        };
        let data = data.trim_start();
        if data == "[DONE]" {
            break;
        }
        if done.is_some() {
            return Err("data after stream completion".into());
        }
        let finished = chunk_finished(data)?;
        let ms = start.elapsed().as_secs_f64() * 1e3;
        match finished {
            true => done = Some(ms),
            false => {
                tokens += 1;
                first.get_or_insert(ms);
            }
        }
    }
    let latency_ms = done.ok_or("stream ended without finish_reason")?;
    Ok(Sample {
        tokens,
        ttft_ms: first.unwrap_or(latency_ms),
        latency_ms,
    })
}

/// Minimal valid 1x1 RGB PNG fallback when `--image` is omitted.
pub(crate) const FALLBACK_PNG: &[u8] = &[
    0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
    0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x02, 0x00, 0x00, 0x00, 0x90, 0x77, 0x53,
    0xde, 0x00, 0x00, 0x00, 0x0c, 0x49, 0x44, 0x41, 0x54, 0x08, 0xd7, 0x63, 0xf8, 0xcf, 0xc0, 0x00,
    0x00, 0x03, 0x01, 0x01, 0x00, 0x18, 0xdd, 0x8d, 0xb0, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e,
    0x44, 0xae, 0x42, 0x60, 0x82,
];

#[derive(Deserialize)]
struct DetectOut {
    #[serde(default)]
    detections: Vec<serde_json::Value>,
}

/// Sends one `POST /v1/detect` raw image request and times it.
pub(crate) fn detect(
    agent: &ureq::Agent,
    url: &str,
    content_type: &str,
    image: &[u8],
) -> Result<Sample, Failure> {
    let start = Instant::now();
    let resp = match agent
        .post(url)
        .set("Content-Type", content_type)
        .send_bytes(image)
    {
        Ok(r) => r,
        Err(ureq::Error::Status(code, r)) => {
            let text = r.into_string().unwrap_or_default();
            return Err(format!("HTTP {code}: {text}").into());
        }
        Err(e) => return Err(e.into()),
    };
    let parsed: DetectOut = resp.into_json()?;
    let latency_ms = start.elapsed().as_secs_f64() * 1e3;
    Ok(Sample {
        tokens: parsed.detections.len(),
        ttft_ms: latency_ms,
        latency_ms,
    })
}
