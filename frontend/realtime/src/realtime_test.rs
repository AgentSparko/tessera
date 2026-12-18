use crate::audio::{AudioFormat, AudioIn};
use crate::route;
use crate::vad::{EnergyVad, ServerVad, TurnManager, VadAction};
use serde_json::Value;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::Arc;
use tessera_http::{Limits, Request, Response, base64, run};
use tessera_tasks::{Error, api::*};
use tessera_testkit::{tcp_bind, tcp_connect};

pub(crate) struct Mock(pub bool);
impl Tokens for Mock {
    fn encode(&self, text: &str) -> Result<Vec<u32>, Error> {
        Ok(text.bytes().map(u32::from).collect())
    }
    fn decode(&self, _: &[u32]) -> String {
        String::new()
    }
}
struct StubVad(Arc<std::sync::Mutex<usize>>);
impl VadDetector for StubVad {
    fn frame_samples(&self) -> usize {
        512
    }
    fn step(&mut self, pcm: &[f32]) -> Result<f32, Error> {
        Ok(if pcm[0] > 0.1 { 0.9 } else { 0.05 })
    }
    fn reset(&mut self) {
        *self.0.lock().unwrap() += 1;
    }
}
fn delta(text: String, is_final: bool) -> TranscriptDelta {
    TranscriptDelta { text, is_final }
}
struct MockStream(String, usize, usize, bool);
impl AsrStream for MockStream {
    fn push_pcm_16k(&mut self, pcm: &[f32]) -> Result<Vec<TranscriptDelta>, Error> {
        self.2 += pcm.len();
        let mut out = Vec::new();
        while self.2 >= 1600 {
            self.2 -= 1600;
            self.1 += 1;
            out.push(delta(format!("{}:w{} ", self.0, self.1), false));
        }
        Ok(out)
    }
    fn flush(&mut self) -> Result<TranscriptDelta, Error> {
        let text = if self.2 > 0 { "tail" } else { "" }.into();
        self.2 = 0;
        Ok(delta(text, true))
    }
    fn reset(&mut self) -> Result<(), Error> {
        (self.1, self.2) = (0, 0);
        Ok(())
    }
    fn turn_words(&self, _: f64) -> Vec<WordTimestamp> {
        if !self.3 {
            return Vec::new();
        }
        vec![WordTimestamp {
            word: "hello".into(),
            start: 0.0,
            end: 0.1,
            speaker: None,
        }]
    }
}
impl StreamAsr for Mock {
    fn info(&self) -> StreamAsrInfo {
        StreamAsrInfo {
            model: "mock_asr",
            sample_rate: 16_000,
            frame_ms: 80,
            default_lookahead: 3,
            supported_lookaheads: vec![0, 3, 6, 13],
        }
    }
    fn open_stream(&self, cfg: &StreamAsrConfig) -> Result<Box<dyn AsrStream>, Error> {
        let lang = cfg.language.clone().unwrap_or_else(|| "auto".into());
        if lang == "xx" {
            return Err(Box::new(Refused("bad language".into(), "language")));
        }
        Ok(Box::new(MockStream(lang, 0, 0, self.0)))
    }
    fn open_diarizer(&self) -> Option<Box<dyn DiarStream>> {
        self.0.then(|| Box::new(StubDiar(0)) as Box<dyn DiarStream>)
    }
}
fn read_json(s: &mut TcpStream) -> Value {
    let mut h = [0u8; 2];
    s.read_exact(&mut h).unwrap();
    let len = match h[1] & 0x7F {
        126 => {
            let mut b = [0u8; 2];
            s.read_exact(&mut b).unwrap();
            u16::from_be_bytes(b) as usize
        }
        n => n as usize,
    };
    let mut buf = vec![0u8; len];
    s.read_exact(&mut buf).unwrap();
    serde_json::from_slice(&buf).unwrap()
}
fn send_frame(s: &mut TcpStream, op: u8, body: &[u8]) {
    let n = body.len();
    let mut h = vec![0x80 | op];
    if n < 126 {
        h.push(0x80 | n as u8);
    } else {
        h.extend_from_slice(&[0xFE, (n >> 8) as u8, n as u8]);
    }
    h.extend_from_slice(&[1, 2, 3, 4]);
    h.extend(
        body.iter()
            .enumerate()
            .map(|(i, b)| b ^ ((i & 3) as u8 + 1)),
    );
    s.write_all(&h).unwrap();
}
fn ask(s: &mut TcpStream, raw: &str) -> Value {
    send_frame(s, 0x1, raw.as_bytes());
    read_json(s)
}
fn append(s: &mut TcpStream, raw: &[u8]) {
    let m = format!(
        r#"{{"type":"input_audio_buffer.append","audio":"{}"}}"#,
        base64(raw)
    );
    send_frame(s, 0x1, m.as_bytes());
}
impl Chat for Mock {
    fn render_options(
        &self,
        messages: &[tessera_chat::Message],
        _: &tessera_chat::RenderOptions,
    ) -> Result<String, Error> {
        Ok(messages
            .iter()
            .filter_map(|m| m.content.as_deref())
            .collect())
    }
}
struct Answers(std::sync::mpsc::Sender<(Vec<u32>, Sink)>, bool);
impl Generator for Answers {
    fn generate(&self, prompt: Vec<u32>, _: Params, sink: Sink) -> Result<(), Error> {
        self.0
            .send((prompt, sink))
            .map_err(|_| "test stopped".into())
    }
    fn open_live(&self) -> Result<Option<Box<dyn LiveSequence>>, Error> {
        Ok(self
            .1
            .then(|| Box::new(crate::prefill_test::Live::with_tx(self.0.clone())) as _))
    }
}
fn handshake(
    query: &str,
    handler: impl Fn(&Request) -> Response + Send + Sync + 'static,
) -> (TcpStream, Vec<u8>) {
    let listener = tcp_bind().unwrap();
    let addr = listener.local_addr().unwrap();
    std::thread::spawn(move || run(listener, Limits::default(), handler));
    let mut s = tcp_connect(addr).unwrap();
    s.set_read_timeout(Some(std::time::Duration::from_secs(5)))
        .unwrap();
    write!(s, "GET /v1/realtime?{query} HTTP/1.1\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Version: 13\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Protocol: realtime\r\n\r\n").unwrap();
    let (mut head, mut b) = (Vec::new(), [0u8; 1]);
    while !head.ends_with(b"\r\n\r\n") {
        s.read_exact(&mut b).unwrap();
        head.push(b[0]);
    }
    (s, head)
}
fn start_ws(stub: Arc<Mock>, supplied: Option<Model>) -> TcpStream {
    let mut model = supplied.unwrap_or_else(|| model(stub.clone()));
    model.stream_asr = Some(stub);
    let (s, head) = handshake("", move |r| route(&model, r));
    assert!(head.starts_with(b"HTTP/1.1 101 "));
    s
}
fn model(stub: Arc<Mock>) -> Model {
    let info = Info {
        name: "m".into(),
        context: 1024,
    };
    Model::new(info, stub)
}
fn sine(n: usize) -> Vec<u8> {
    let sample = |i| (((i as f32 * 0.2).sin() * 12000.0) as i16).to_le_bytes();
    (0..n).flat_map(sample).collect()
}
fn tok(id: u32, text: &str) -> Step {
    Step::Token {
        id,
        text: text.into(),
    }
}
fn done_step(text: &str) -> Step {
    Step::Done {
        text: text.into(),
        finish: Finish::Stop,
        tokens: 1,
        cached: 0,
    }
}
fn audio_item(evs: &[Value]) -> String {
    find(evs, "response.output_audio.delta")["item_id"]
        .as_str()
        .unwrap()
        .to_owned()
}
#[test]
fn realtime_pipeline() {
    let mut a = AudioIn::new(AudioFormat::default());
    let tone = sine(2400);
    let n = a.decode_b64(&base64(&tone[..2400])).unwrap().len()
        + a.decode_b64(&base64(&tone[2400..])).unwrap().len()
        + a.flush().len();
    assert!(n.abs_diff(1600) <= 2 && a.decode_bytes(&[0u8; 3]).is_err());
    for (fmt, byte) in [(AudioFormat::G711Ulaw, 0xFF), (AudioFormat::G711Alaw, 0xD5)] {
        a.set_format(fmt);
        let pcm = a.decode_bytes(&[byte; 800]).unwrap();
        assert!(pcm.iter().all(|v| v.abs() < 0.01));
    }
    let mut vad = ServerVad::default();
    (vad.prefix_padding_ms, vad.silence_duration_ms) = (40, 60);
    let mut tm = TurnManager::new(Some(vad.validate().unwrap()), Box::new(EnergyVad));
    assert!(tm.push(&vec![0.0; 640]).unwrap().is_empty());
    let loud: Vec<f32> = (0..640).map(|i| 0.3 * (i as f32 * 0.2).sin()).collect();
    let mut acts = tm.push(&loud).unwrap();
    acts.extend(tm.push(&vec![0.0; 960]).unwrap());
    assert!(matches!(acts[0], VadAction::SpeechStarted { .. }));
    let stopped = |x: &VadAction| matches!(x, VadAction::SpeechStopped { .. });
    assert!(acts.iter().any(stopped));
    let resets = Arc::new(std::sync::Mutex::new(0usize));
    let mut ntm = TurnManager::new(Some(vad), Box::new(StubVad(resets.clone())));
    assert!(ntm.push(&vec![0.0; 512]).unwrap().is_empty());
    let mut nacts = ntm.push(&vec![0.5; 512]).unwrap();
    nacts.extend(ntm.push(&vec![0.0; 1024]).unwrap());
    assert!(matches!(nacts[0], VadAction::SpeechStarted { .. }) && nacts.iter().any(stopped));
    assert_eq!(*resets.lock().unwrap(), 1);
    let c = StreamAsrConfig::default();
    let got = Mock(false).transcribe(&vec![0.0; 1700], &c).unwrap();
    assert_eq!(got, "auto:w1 tail");
    let stub = Arc::new(Mock(false));
    let mut m = model(stub.clone());
    let req = Request {
        method: "GET".into(),
        path: "/v1/realtime".into(),
        ..Request::default()
    };
    assert_eq!(route(&m, &req).status, 404);
    m.stream_asr = Some(stub.clone());
    assert_eq!(route(&m, &req).status, 426);
    let mut s = start_ws(stub.clone(), None);
    let created = read_json(&mut s);
    assert_eq!(created["type"], "transcription_session.created");
    let vad = &created["session"]["turn_detection"];
    assert_eq!(vad["silence_duration_ms"], 500);
    let u1 = r#"{"type":"transcription_session.update","session":{"input_audio_format":"g711_ulaw","input_audio_transcription":{"language":"en","lookahead":3},"turn_detection":null}}"#;
    assert_eq!(ask(&mut s, u1)["type"], "transcription_session.updated");
    let bad = r#"{"type":"session.update","event_id":"e1","session":{"input_audio_transcription":{"language":"xx"}}}"#;
    assert_eq!(ask(&mut s, bad)["error"]["event_id"], "e1");
    append(&mut s, &[0xFF; 1000]);
    assert_eq!(read_json(&mut s)["delta"], "en:w1 ");
    let c = ask(&mut s, r#"{"type":"input_audio_buffer.commit"}"#);
    assert_eq!(c["delta"], "tail");
    assert_eq!(read_json(&mut s)["type"], "input_audio_buffer.committed");
    assert_eq!(read_json(&mut s)["transcript"], "en:w1 tail");
    let clr = ask(&mut s, r#"{"type":"input_audio_buffer.clear"}"#);
    assert_eq!(clr["type"], "input_audio_buffer.cleared");
    let u2 = r#"{"type":"session.update","session":{"audio":{"input":{"format":{"type":"audio/pcm","rate":16000},"turn_detection":{"type":"server_vad","threshold":0.5,"prefix_padding_ms":20,"silence_duration_ms":40}}}}}"#;
    assert_eq!(ask(&mut s, u2)["type"], "transcription_session.updated");
    let mut pcm = sine(1920);
    pcm.extend(vec![0u8; 1920]);
    append(&mut s, &pcm);
    let mut evs = String::new();
    (0..6).for_each(|_| evs += read_json(&mut s)["type"].as_str().unwrap());
    assert!(evs.contains("speech_started") && evs.contains("speech_stopped"));
    assert!(evs.contains(".completed"));
    send_frame(&mut s, 0x8, &1000u16.to_be_bytes());
    let _ = s.read_to_end(&mut Vec::new());
    let (mut s, _) = handshake("intent=conversation", move |r| route(&m, r));
    let session = &read_json(&mut s)["session"];
    assert_eq!(session["input_audio_transcription"]["lookahead"], 0);
    assert_eq!(session["turn_detection"]["silence_duration_ms"], 200);
    let up = r#"{"type":"session.update","session":{"input_audio_format":{"type":"audio/pcm","rate":16000},"input_audio_transcription":{"lookahead":6}}}"#;
    let updated = ask(&mut s, up);
    let asr = &updated["session"]["input_audio_transcription"];
    assert_eq!(asr["lookahead"], 6);
    let mut pcm = sine(960);
    pcm.extend([0; 6400]);
    append(&mut s, &pcm);
    let stopped = std::iter::repeat_with(|| read_json(&mut s)).nth(3).unwrap();
    assert_eq!(stopped["type"], "input_audio_buffer.speech_stopped");
    assert_eq!(stopped["audio_end_ms"], 260);
    conversation(model(stub.clone()), stub.clone());
    barge_in(stub);
}

fn conversation(mut model: Model, stub: Arc<Mock>) {
    let (tx, replies) = std::sync::mpsc::channel();
    model.chat = Some(stub.clone());
    model.generator = Some(Arc::new(Answers(tx, false)));
    let mut s = start_ws(stub.clone(), Some(model));
    let timeout = std::time::Duration::from_secs(5);
    assert_eq!(read_json(&mut s)["type"], "session.created");
    let config =
        r#"{"type":"session.update","session":{"instructions":"A","turn_detection":null}}"#;
    let nulls = r#"{"type":"session.update","session":{"instructions":null,"tools":null,"voice":null,"output_audio_format":null,"turn_detection":{"type":"server_vad","threshold":0.5,"silence_duration_ms":null,"create_response":null,"interrupt_response":null}}}"#;
    assert_eq!(ask(&mut s, nulls)["type"], "session.updated");
    let det = crate::output::Detection::parse(
        &serde_json::json!({"turn_detection":{"silence_duration_ms":null}}),
    );
    assert!(!det.unwrap().explicit_silence);
    let cancel_null = br#"{"type":"response.cancel","response_id":null}"#;
    send_frame(&mut s, 1, cancel_null);
    assert_eq!(ask(&mut s, config)["type"], "session.updated");
    let sys = br#"{"type":"conversation.item.create","item":{"type":"message","role":"system","content":[{"type":"input_text","text":"B"}]}}"#;
    send_frame(&mut s, 1, sys);
    append(&mut s, &[0; 5100]);
    assert_eq!(read_json(&mut s)["delta"], "auto:w1 ");
    send_frame(&mut s, 1, br#"{"type":"input_audio_buffer.commit"}"#);
    let stop = ["conversation.item.input_audio_transcription.completed"];
    let done = until(&mut s, &stop).pop().unwrap();
    let create = r#"{"type":"response.create"}"#;
    assert_eq!(ask(&mut s, create)["type"], "response.created");
    let (ids, mut first_sink) = replies.recv_timeout(timeout).unwrap();
    let tr = done["transcript"].as_str().unwrap();
    assert_eq!(prompt(ids), format!("AB{tr}"));
    send_frame(&mut s, 1, sys);
    send_frame(&mut s, 1, create.as_bytes());
    first_sink(tok(1, "ok"));
    assert_eq!(read_json(&mut s)["delta"], "ok");
    first_sink(done_step("!"));
    assert_eq!(read_json(&mut s)["delta"], "!");
    assert_eq!(read_json(&mut s)["text"], "ok!");
    assert_eq!(read_json(&mut s)["response"]["status"], "completed");
    assert_eq!(read_json(&mut s)["type"], "response.created");
    let (ids, mut second_sink) = replies.recv_timeout(timeout).unwrap();
    assert!(ids.ends_with(&[111, 107, 33, 66]));
    let c = ask(&mut s, r#"{"type":"response.cancel"}"#);
    assert_eq!(c["response"]["status"], "cancelled");
    assert!(!second_sink(tok(2, "late")));
    assert_eq!(ask(&mut s, create)["type"], "response.created");
    drop(replies.recv_timeout(timeout).unwrap());
    assert_eq!(read_json(&mut s)["type"], "error");
    assert_eq!(read_json(&mut s)["response"]["status"], "failed");
    // Speculative turn failure stays silent and unblocks commit.
    let (tx2, r2) = std::sync::mpsc::channel();
    let mut lm = crate::realtime_test::model(stub.clone());
    lm.chat = Some(Arc::new(crate::prefill_test::Bytes));
    lm.generator = Some(Arc::new(Answers(tx2, true)));
    let mut ls = start_ws(stub, Some(lm));
    assert_eq!(read_json(&mut ls)["type"], "session.created");
    let spec = r#"{"type":"session.update","session":{"input_audio_format":"pcm16_16k","turn_detection":{"type":"server_vad","threshold":0.5,"prefix_padding_ms":0,"create_response":true}}}"#;
    assert_eq!(ask(&mut ls, spec)["type"], "session.updated");
    let mut turn = sine(1600);
    turn.extend([0; 2560]);
    append(&mut ls, &turn);
    drop(r2.recv_timeout(timeout).unwrap());
    send_frame(&mut ls, 1, br#"{"type":"input_audio_buffer.commit"}"#);
    send_frame(&mut ls, 1, create.as_bytes());
    let (_, mut real_sink) = r2.recv_timeout(timeout).unwrap();
    real_sink(done_step("ok"));
    let end = until(&mut ls, &["response.done"]);
    assert!(end.iter().all(|e| e["type"] != "error"));
    assert_eq!(end.last().unwrap()["response"]["status"], "completed");
}

fn until(s: &mut TcpStream, stop: &[&str]) -> Vec<Value> {
    let mut out = Vec::new();
    loop {
        out.push(read_json(s));
        if stop.contains(&out.last().unwrap()["type"].as_str().unwrap()) {
            return out;
        }
    }
}
fn pcm_bytes(evs: &[Value]) -> usize {
    let deltas = evs
        .iter()
        .filter(|e| e["type"] == "response.output_audio.delta");
    deltas
        .map(|e| {
            let d = e["delta"].as_str().unwrap();
            d.len() / 4 * 3 - d.bytes().filter(|&b| b == b'=').count()
        })
        .sum()
}
fn truncate(s: &mut TcpStream, item: &str, ms: u64, id: &str) -> Value {
    let raw = format!(
        r#"{{"type":"conversation.item.truncate","event_id":"{id}","item_id":"{item}","content_index":0,"audio_end_ms":{ms}}}"#
    );
    send_frame(s, 1, raw.as_bytes());
    until(s, &["conversation.item.truncated", "error"])
        .pop()
        .unwrap()
}
fn user(s: &mut TcpStream, text: &str) {
    let raw = format!(
        r#"{{"type":"conversation.item.create","item":{{"type":"message","role":"user","content":[{{"type":"input_text","text":"{text}"}}]}}}}"#
    );
    send_frame(s, 1, raw.as_bytes());
    send_frame(s, 1, br#"{"type":"response.create"}"#);
}
fn find<'a>(evs: &'a [Value], ty: &str) -> &'a Value {
    evs.iter()
        .find(|e| e["type"] == ty)
        .unwrap_or_else(|| panic!("{ty} missing"))
}
fn prompt(ids: Vec<u32>) -> String {
    ids.into_iter().map(|c| c as u8 as char).collect()
}

fn barge_in(stub: Arc<Mock>) {
    let (tx, replies) = std::sync::mpsc::channel();
    let mut m = model(stub.clone());
    m.chat = Some(stub.clone());
    m.generator = Some(Arc::new(Answers(tx, false)));
    m.speech = Some(Arc::new(crate::voice_test::Engine::default()));
    let mut s = start_ws(stub, Some(m));
    let timeout = std::time::Duration::from_secs(5);
    assert_eq!(read_json(&mut s)["type"], "session.created");
    let cfg = r#"{"type":"session.update","session":{"output_modalities":["audio"],"audio":{"output":{"format":{"type":"audio/pcm","rate":16000}}},"turn_detection":null}}"#;
    assert_eq!(ask(&mut s, cfg)["type"], "session.updated");
    user(&mut s, "U1");
    let (_, mut sink) = replies.recv_timeout(timeout).unwrap();
    for text in ["Hello there, my fr", "iend. How are you"] {
        sink(tok(1, text));
    }
    sink(done_step("?"));
    let evs = until(&mut s, &["response.done"]);
    find(&evs, "response.output_audio_transcript.delta");
    find(&evs, "response.output_audio.done");
    assert!(pcm_bytes(&evs).abs_diff(9600) <= 32);
    let tr = find(&evs, "response.output_audio_transcript.done");
    assert_eq!(tr["transcript"], "Hello there, my friend. How are you?");
    let item = audio_item(&evs);
    for (item, ms, id) in [(item.as_str(), 99_999, "t1"), ("nope", 250, "t2")] {
        assert_eq!(truncate(&mut s, item, ms, id)["error"]["event_id"], id);
    }
    let ack = truncate(&mut s, &item, 250, "t3");
    assert_eq!(
        (&ack["type"], &ack["audio_end_ms"]),
        (&"conversation.item.truncated".into(), &250.into())
    );
    assert_eq!(
        truncate(&mut s, &item, 250, "t4")["error"]["event_id"],
        "t4"
    );
    user(&mut s, "U2");
    let (ids, mut sink) = replies.recv_timeout(timeout).unwrap();
    let before = prompt(ids);
    sink(tok(1, "Sure thing, one moment. Then"));
    let mut evs = Vec::new();
    while pcm_bytes(&evs) < 6380 {
        evs.push(read_json(&mut s));
    }
    let vad = r#"{"type":"session.update","session":{"audio":{"input":{"turn_detection":{"type":"server_vad","threshold":0.5,"prefix_padding_ms":20,"silence_duration_ms":40,"create_response":false}}}}}"#;
    assert_eq!(ask(&mut s, vad)["type"], "session.updated");
    let mut mic = sine(4800);
    mic.extend([0u8; 9600]);
    append(&mut s, &mic);
    let more = until(&mut s, &["response.done"]);
    let at = |t: &str| {
        more.iter()
            .position(|e| e["type"] == t)
            .unwrap_or(usize::MAX)
    };
    assert!(
        at("conversation.item.input_audio_transcription.delta")
            < at("input_audio_buffer.speech_started")
    );
    assert!(at("input_audio_buffer.speech_started") < at("response.done"));
    assert_eq!(more.last().unwrap()["response"]["status"], "cancelled");
    assert!(!sink(tok(2, "late")));
    let item = audio_item(&evs);
    assert_eq!(truncate(&mut s, &item, 100, "t5")["audio_end_ms"], 100);
    // Turn 3: history keeps only fully played clauses, marked interrupted.
    send_frame(&mut s, 1, br#"{"type":"response.create"}"#);
    let (ids, mut sink3) = replies.recv_timeout(timeout).unwrap();
    let history = prompt(ids);
    assert!(before.contains("[interrupted]") && !before.contains("How are"));
    assert_eq!(history.matches("[interrupted]").count(), 2);
    for spoken in ["Hello there, my friend.", "Sure thing,"] {
        let rest = &history[history.find(spoken).unwrap() + spoken.len()..];
        assert!(rest.trim_start().starts_with("[interrupted]"), "{spoken}");
    }
    assert!(
        !history.contains("How are")
            && !history.contains("one moment")
            && !history.contains("Then")
    );
    sink3(done_step("Third reply here."));
    let item3 = audio_item(&until(&mut s, &["response.done"]));
    user(&mut s, "U4");
    let (_, mut sink4) = replies.recv_timeout(timeout).unwrap();
    sink4(tok(1, "Fourth reply here. More"));
    until(&mut s, &["response.output_audio.delta"]);
    // Late truncate finds prior item after next Voice opens.
    assert!(truncate(&mut s, &item3, 100, "t6")["type"] == "conversation.item.truncated");
    sink4(done_step("!"));
    until(&mut s, &["response.done"]);
}

struct StubDiar(usize);
impl DiarStream for StubDiar {
    fn push_pcm_16k(&mut self, pcm: &[f32]) -> Result<Vec<DiarFrameChunk>, Error> {
        let frames = (pcm.len() / 160).max(1);
        let probs = [0.0f32, 0.92, 0.0, 0.0].repeat(frames);
        let start_frame = self.0;
        self.0 += frames;
        Ok(vec![DiarFrameChunk {
            start_frame,
            frames,
            num_speakers: 4,
            frame_ms: 10,
            probs,
        }])
    }
    fn flush(&mut self) -> Result<Vec<DiarFrameChunk>, Error> {
        Ok(Vec::new())
    }
    fn reset(&mut self) -> Result<(), Error> {
        self.0 = 0;
        Ok(())
    }
}

#[test]
fn realtime_live_speaker_tags() {
    let mut s = start_ws(Arc::new(Mock(true)), None);
    assert_eq!(read_json(&mut s)["session"]["speaker_diarization"], false);
    let upd = r#"{"type":"session.update","session":{"input_audio_format":"g711_ulaw","speaker_diarization":true,"turn_detection":null}}"#;
    assert_eq!(ask(&mut s, upd)["session"]["speaker_diarization"], true);
    append(&mut s, &[0xFF; 1000]);
    let c = r#"{"type":"input_audio_buffer.commit"}"#;
    assert_eq!(read_json(&mut s)["speaker"], "SPEAKER_01");
    assert_eq!(ask(&mut s, c)["speaker"], "SPEAKER_01");
    assert_eq!(read_json(&mut s)["type"], "input_audio_buffer.committed");
    let d = read_json(&mut s);
    assert!(d["speaker"] == "SPEAKER_01" && d["words"][0]["word"] == "hello");
    assert_eq!(d["words"][0]["speaker"], d["speaker"]);
    send_frame(&mut s, 0x8, &1000u16.to_be_bytes());
    let _ = s.read_to_end(&mut Vec::new());

    use crate::nemotron::{allowed_speakers, assemble_diarization, spans_to_diarization};
    use tessera_bundle::family::{nemotron_asr_stream::TimedWord, nemotron_diar::DiarOutput};
    use tessera_engine::nemotron_transcribe::align::DiarSpan;
    let p = [
        0.9, 0.1, 0., 0., 0.9, 0.1, 0., 0., 0.1, 0.9, 0., 0., 0., 0., 0.8, 0.,
    ];
    let sp = |speaker, start, end| DiarSpan {
        speaker,
        start,
        end,
    };
    let tw = |w: &str, start, end| TimedWord {
        word: w.into(),
        start,
        end,
    };
    let spans = [sp(0, 0.0, 0.2), sp(1, 0.2, 0.3), sp(2, 0.3, 0.4)];
    let keep = allowed_speakers(&p, 4, 4, Some(2));
    assert_eq!(keep, [true, true, false, false]);
    let solo = spans_to_diarization(&spans, &keep, 0.4, Some("en".into()));
    assert_eq!((solo.speakers.len(), solo.segments.len()), (2, 2));
    let diar = DiarOutput {
        probs: p.to_vec(),
        frames: 4,
        num_speakers: 4,
        frame_sec: 0.1,
        segments: spans.to_vec(),
    };
    let mut req = DiarizeRequest {
        pcm_16k: vec![],
        duration: 0.4,
        language: Some("en".into()),
        prompt: None,
        min_speakers: None,
        max_speakers: Some(2),
        response_format: String::new(),
        temperature: 0.0,
        timestamps: false,
    };
    let ws = vec![
        tw("hi", 0.0, 0.1),
        tw("there", 0.1, 0.2),
        tw("bob", 0.2, 0.3),
    ];
    let o = assemble_diarization(&diar, "hi there bob".into(), ws, &req);
    let (s0, s1) = (&o.segments[0], &o.segments[1]);
    let w0 = s0.words.as_ref().unwrap().len();
    assert_eq!((o.segments.len(), w0), (2, 2));
    assert!(s0.speaker == "SPEAKER_00" && s0.text.as_deref() == Some("hi there"));
    assert!(s1.speaker == "SPEAKER_01" && s1.text.as_deref() == Some("bob"));
    (req.max_speakers, req.language) = (Some(1), None);
    let e = assemble_diarization(&diar, String::new(), vec![], &req);
    assert_eq!((e.text, e.segments.len()), (None, 1));
}
