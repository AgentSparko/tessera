use super::*;
use crate::api::{Diarization, Diarize, DiarizeRequest, Info, Model, Refused, Tokens};
use serde_json::{Value, json};
use std::sync::Arc;

pub(super) fn make_wav(sr: u32, n: usize) -> Vec<u8> {
    let bytes = (n * 2) as u32;
    let mut wav = b"RIFF".to_vec();
    wav.extend((36 + bytes).to_le_bytes());
    wav.extend(b"WAVEfmt \x10\0\0\0\x01\0\x01\0");
    wav.extend(sr.to_le_bytes());
    wav.extend((sr * 2).to_le_bytes());
    wav.extend(b"\x02\0\x10\0data");
    wav.extend(bytes.to_le_bytes());
    for i in 0..n {
        let s = (0.25 * (2.0 * PI * 300.0 * i as f64 / sr as f64).sin() * 32767.0) as i16;
        wav.extend_from_slice(&s.to_le_bytes());
    }
    wav
}

#[test]
fn decode_resample_split() {
    let wav = make_wav(8_000, 8_000);
    let clip = decode_audio(&wav, Some("wav"), None).unwrap();
    assert_eq!(clip.sample_rate, 8_000);
    let pcm = resample(&clip.samples, clip.sample_rate, SAMPLE_RATE);
    assert_eq!(pcm.len(), 16_000);
    let silence = vec![0.0f32; 16_000 * 65];
    assert_eq!(split_chunks(&silence, 16_000 * 30).len(), 3);
}

pub(super) fn multipart(fields: &[(&str, Option<&str>, &[u8])]) -> (String, Vec<u8>) {
    let mut body = Vec::new();
    for &(name, fname, data) in fields {
        body.extend_from_slice(b"--B\r\nContent-Disposition: form-data; ");
        if let Some(f) = fname {
            body.extend_from_slice(format!("filename=\"{f}\"; name=\"{name}\"").as_bytes());
        } else {
            body.extend_from_slice(format!("name=\"{name}\"").as_bytes());
        }
        body.extend_from_slice(b"\r\n\r\n");
        body.extend_from_slice(data);
        body.extend_from_slice(b"\r\n");
    }
    body.extend_from_slice(b"--B--\r\n");
    ("multipart/form-data; boundary=B".into(), body)
}

/// The JSON of a response body.
pub(super) fn parsed(body: Result<AudioBody, TranscribeError>) -> Value {
    serde_json::from_slice(&body.unwrap().bytes).unwrap()
}

struct StubTokens;
impl Tokens for StubTokens {
    fn encode(&self, _: &str) -> Result<Vec<u32>, Error> {
        Ok(Vec::new())
    }
    fn decode(&self, _: &[u32]) -> String {
        String::new()
    }
}

struct StubDiarizer(Option<&'static str>);
impl Diarize for StubDiarizer {
    fn diarize(&self, req: &DiarizeRequest) -> Result<Diarization, Error> {
        match self.0 {
            Some("refuse") => Err(Box::new(Refused("bad lang".into(), "language"))),
            Some("fail") => Err("boom".into()),
            _ => Ok(serde_json::from_value(json!({
                "language": req.language, "duration": req.duration, "speakers": ["SPEAKER_00"],
                "segments": [{"speaker": "SPEAKER_00", "start": 0.0, "end": req.duration, "text": "hi"}],
            }))?),
        }
    }
}

/// A model whose diarizer answers as `kind` says.
pub(super) fn diarizer(kind: Option<&'static str>) -> Model {
    stub_model(Some(Arc::new(StubDiarizer(kind))))
}

pub(crate) fn stub_model(diarize: Option<Arc<dyn Diarize>>) -> Model {
    Model {
        info: Info {
            name: "m".into(),
            context: 16,
        },
        tokens: Arc::new(StubTokens),
        chat: None,
        default_effort: None,
        default_thinking_budget: None,
        default_sampling: Default::default(),
        generator: None,
        embed: None,
        image: None,
        video: None,
        score: None,
        decide: None,
        diarize,
        speech: None,
        stream_asr: None,
        detect: None,
        strict: false,
        asks: None,
        tune: None,
        recall: None,
    }
}

#[test]
fn transcribe_dispatch() {
    let wav = make_wav(8_000, 8_000);
    let (ct, body) = multipart(&[("file", Some("a.wav"), &wav), ("language", None, b"en")]);
    let (none, ok) = (stub_model(None), diarizer(None));
    let status = |ct, body| handle_transcribe(&none, ct, body).unwrap_err().status;
    assert_eq!((status(None, &body), status(Some(&ct), &body)), (400, 400));
    let (dj_ct, dj_body) = multipart(&[
        ("file", Some("a.wav"), &wav),
        ("response_format", None, b"diarized_json"),
        ("chunking_strategy", None, br#"{"type":"server_vad"}"#),
    ]);
    assert_eq!(status(Some(&dj_ct), &dj_body), 404);
    let oai = parsed(handle_transcribe(&ok, Some(&dj_ct), &dj_body));
    assert!(oai["task"] == "transcribe" && oai["text"] == "hi");
    assert_eq!(oai["segments"][0]["type"], "transcript.text.segment");
    let (d_ct, d_body) = multipart(&[("file", Some("a.wav"), &wav), ("diarize", None, b"true")]);
    let dt = parsed(handle_transcribe(&ok, Some(&d_ct), &d_body));
    assert_eq!(dt["segments"][0]["id"], "seg_001");
}
