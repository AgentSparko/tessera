use crate::http::route_with;
use crate::prompt::{
    Drama3History, HistoryTurn, PromptSegment, ReferenceItem, STRUCTURAL_TOKENS, build_rows_with,
    build_segments, split_text, validate_text,
};
use crate::qwen3_tts::{Q3Audio, Q3Model, Qwen3TtsScheduler, SlotFrames};
use crate::sched::{Codec, Runner, Scheduler, max_stride, parse_strides};
use crate::voices::validate_name;
use crate::wav::{decode_wav_rate, encode_wav};
use serde_json::Value;
use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex, mpsc};
use tessera_http::{Body, Request, base64};
use tessera_tasks::Error;
use tessera_tasks::api::*;

const CB: usize = 10;
const SEM0: i32 = 248_099;

struct ByteTokens;
impl Tokens for ByteTokens {
    fn encode(&self, s: &str) -> Result<Vec<u32>, Error> {
        Ok(s.bytes().map(u32::from).collect())
    }
    fn decode(&self, ids: &[u32]) -> String {
        ids.iter().map(|&b| b as u8 as char).collect()
    }
}

struct MockSpeech(Option<(u16, &'static str)>);
impl Speech for MockSpeech {
    fn info(&self) -> SpeechInfo {
        SpeechInfo {
            sample_rate: 44_100,
            codebooks: CB,
            frame_samples: 2048,
            eos_token: 248_046,
            semantic_start: SEM0 as u32,
            max_prompt_rows: 8192,
            model: "drama-3",
        }
    }
    fn synthesize(
        &self,
        _: Vec<i32>,
        _: usize,
        p: SpeechParams,
        mut s: SpeechSink,
    ) -> Result<(), Error> {
        if let Some((status, msg)) = self.0 {
            let _ = s(SpeechStep::Error {
                status,
                message: msg.into(),
            });
            return Ok(());
        }
        let codes = if p.emit_codes { vec![7; CB] } else { vec![] };
        let chunk = SpeechChunk {
            frames: 1,
            pcm: vec![1, 0, 2, 0, 3, 0, 4, 0],
            codes,
        };
        if s(SpeechStep::Chunk(chunk)) {
            let _ = s(SpeechStep::Done {
                finish: Finish::Stop,
                frames: 1,
            });
        }
        Ok(())
    }
    fn encode_audio(&self, pcm: &[f32]) -> Result<Vec<i32>, Error> {
        assert!(!pcm.is_empty());
        Ok((0..CB as i32).collect())
    }
}

fn mock_model(speech: Option<Arc<dyn Speech>>) -> Model {
    Model {
        info: Info {
            name: "drama-3".into(),
            context: 4096,
        },
        tokens: Arc::new(ByteTokens),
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
        diarize: None,
        speech,
        stream_asr: None,
        detect: None,
        strict: false,
        asks: None,
        tune: None,
    }
}

fn call(model: &Model, dir: &Path, m: &str, p: &str, body: &str) -> (u16, Vec<u8>) {
    let req = Request {
        method: m.into(),
        path: p.into(),
        query: String::new(),
        headers: Vec::new(),
        body: body.as_bytes().to_vec(),
    };
    let resp = route_with(model, &req, dir);
    let bytes = match resp.body {
        Body::Full { bytes, .. } => bytes,
        Body::Stream { chunks, .. } => chunks.into_iter().flatten().collect(),
        Body::Events(_) | Body::Upgrade { .. } => Vec::new(),
    };
    (resp.status, bytes)
}

fn arr(v: &Value) -> &[Value] {
    v.as_array().unwrap()
}

fn txt<'a>(v: &'a Value, k: &str) -> &'a str {
    v[k].as_str().unwrap()
}

fn flat(v: &Value) -> Vec<i32> {
    let mut out = Vec::new();
    for r in arr(v) {
        for x in arr(r) {
            out.push(x.as_i64().unwrap() as i32);
        }
    }
    out
}

fn sink_once(tx: mpsc::Sender<SpeechStep>) -> SpeechSink {
    Box::new(move |s| {
        let _ = tx.send(s);
        false
    })
}

type Drained = (Vec<(usize, usize, usize)>, Option<(Finish, usize)>);

fn drain_steps(rx: mpsc::Receiver<SpeechStep>) -> Drained {
    let (mut chunks, mut fin) = (vec![], None);
    for step in rx {
        match step {
            SpeechStep::Chunk(c) => chunks.push((c.frames, c.pcm.len(), c.codes.len())),
            SpeechStep::Done { finish, frames } => {
                fin = Some((finish, frames));
                break;
            }
            SpeechStep::Error { message, .. } => panic!("{message}"),
        }
    }
    (chunks, fin)
}

#[test]
fn golden_cases() {
    let raw = include_str!("../tests/cases/drama3_golden.json");
    let cases: Vec<Value> = serde_json::from_str(raw).unwrap();
    assert_eq!(cases.len(), 50);
    let open = |d: std::path::PathBuf| {
        tessera_tokenize::hf::Hf::open_dir(&d.join("drama-3"))
            .or_else(|_| tessera_tokenize::hf::Hf::open_dir(&d))
            .ok()
    };
    let tok = tessera_frontend_settings::check_dir()
        .and_then(open)
        .filter(|t| t.id("<|semantic:0|>").is_some());
    for c in &cases {
        let (name, text, pt) = (txt(c, "name"), txt(c, "text"), txt(c, "prompt_text"));
        let mb = c["max_bytes"].as_u64().unwrap() as usize;
        let ms = c["max_speakers"].as_u64().unwrap() as usize;
        let ec = arr(&c["expected_chunks"]);
        let exp_c: Vec<_> = ec.iter().map(|v| v.as_str().unwrap()).collect();
        assert_eq!(split_text(text, mb, ms), exp_c, "{name}");
        let mut refs = Vec::new();
        for r in arr(&c["refs"]) {
            let (text, codes) = (txt(r, "text").into(), flat(&r["codes"]));
            refs.push(ReferenceItem { text, codes });
        }
        let mut hist = Vec::new();
        for h in arr(&c["history"]) {
            let (text, codes) = (txt(h, "text").into(), flat(&h["codes"]));
            hist.push(HistoryTurn { text, codes });
        }
        let segs = build_segments(pt, &refs, &hist, CB).unwrap();
        let exp_segs = arr(&c["expected_segments"]);
        assert_eq!(segs.len(), exp_segs.len(), "{name}");
        let mut map = HashMap::new();
        for (seg, exp) in segs.iter().zip(exp_segs) {
            match seg {
                PromptSegment::Text(st) => {
                    assert_eq!(st, txt(exp, "text"), "{name}");
                    let xs = arr(&exp["ids"]);
                    let ids: Vec<_> = xs.iter().map(|x| x.as_u64().unwrap() as u32).collect();
                    map.insert(st.clone(), ids);
                }
                PromptSegment::Audio(a) => assert_eq!(a, &flat(&exp["audio"])),
            }
        }
        let exp = flat(&c["expected_rows"]);
        let f = |k: &str| Ok(map[k].clone());
        let (rows, n) = build_rows_with(pt, &refs, &hist, CB, SEM0, 8192, f).unwrap();
        assert!(n * (CB + 1) == exp.len() && rows == exp, "{name}");
        if let Some(t) = &tok {
            let enc = |k: &str| t.encode(k).map_err(|e| e.to_string());
            let (real, _) = build_rows_with(pt, &refs, &hist, CB, SEM0, 8192, enc).unwrap();
            assert_eq!(real, exp, "real tok {name}");
        }
    }
    if let Some(t) = &tok {
        let ks = [
            "<|im_start|>",
            "<|im_end|>",
            "<|voice|>",
            "<|speaker:0|>",
            "<|semantic:4095|>",
        ];
        let ids = [248_045, 248_046, 248_081, 248_083, 252_194];
        for (k, id) in ks.into_iter().zip(ids) {
            assert_eq!(t.id(k), Some(id));
        }
    }
}

#[test]
fn speech_routes() {
    for tok in STRUCTURAL_TOKENS {
        assert!(validate_text(&format!("a {tok} b"), "text").is_err());
    }
    for s in ["", " \t\u{3000}", "<|speaker:16|> a", "<|speaker:01|> a"] {
        assert!(validate_text(s, "text").is_err());
    }
    assert!(validate_text("<|speaker:15|> ok", "text").is_ok());
    let mut h = Drama3History::new(1);
    for (t, v) in [("c0", 0), ("c1", 1), ("c2", 2)] {
        h.push(t.into(), vec![v; CB]);
    }
    assert!(h.candidates().len() == 3 && h.candidates()[0][1].text == "c2");
    let pcm = [16384i16, 0, -16384, 8192].map(i16::to_le_bytes).concat();
    let wav = encode_wav(&pcm, 44_100).unwrap();
    let dec = decode_wav_rate(&wav, 44_100).unwrap();
    assert!(dec.len() == 4 && (dec[0] - 0.5).abs() < 1e-3);
    let long = encode_wav(&vec![0u8; 61 * 8_000 * 2], 8_000).unwrap();
    let err = decode_wav_rate(&long, 44_100).unwrap_err();
    assert!(err.contains("exceeds maximum"));
    let dir = tessera_testkit::scratch("speech-routes");
    assert!(validate_name("default").is_err() && validate_name("../x").is_err());
    let off = mock_model(None);
    let go = |m: &Model, k: &str, p: &str, b: &str| call(m, &dir, k, p, b);
    let (p_sp, p_vc) = ("/v1/audio/speech", "/v1/audio/voices");
    assert_eq!(go(&off, "POST", p_sp, r#"{"input":"hi"}"#).0, 400);
    assert_eq!(go(&off, "GET", p_vc, "").0, 400);
    let m = mock_model(Some(Arc::new(MockSpeech(None))));
    let sp = |b: &str| go(&m, "POST", p_sp, b);
    let (st, raw) = sp(r#"{"model":"drama-3","input":"Hi!","stream":true,"top_k":30}"#);
    let (stw, w) = sp(r#"{"model":"drama-3","input":"Hi!","response_format":"wav"}"#);
    assert!(st == 200 && raw.len() == 8 && stw == 200 && &w[..4] == b"RIFF");
    let b64 = base64(&wav);
    let up = format!(r#"{{"name":"narrator","text":"Hi.","audio":"{b64}"}}"#);
    assert_eq!(go(&m, "POST", p_vc, &up).0, 200);
    let (st, ls) = go(&m, "GET", p_vc, "");
    let lv: Value = serde_json::from_slice(&ls).unwrap();
    assert!(st == 200 && lv["voices"][0]["name"] == "narrator");
    let clone = format!(
        r#"{{"input":"Hi","voice":"narrator","references":[{{"text":"R","audio":"{b64}"}}],"vq_codes":[[0],[1],[2],[3],[4],[5],[6],[7],[8],[9]],"reference_text":"V","previous_takes":[{{"text":"P","codes":[0,1,2,3,4,5,6,7,8,9]}}]}}"#
    );
    let del = format!("{p_vc}/narrator");
    assert_eq!(sp(&clone).0, 200);
    assert_eq!(go(&m, "DELETE", &del, "").0, 200);
    assert_eq!(go(&m, "DELETE", &del, "").0, 404);
    for (b, want) in [
        (r#"{"input":"hi","max_new_tokens":100000}"#, 400),
        (r#"{"model":"other","input":"hi"}"#, 404),
        (r#"{"input":"hi","speed":1.5}"#, 400),
        (r#"{"input":"hi","response_format":"mp3"}"#, 400),
    ] {
        assert_eq!(sp(b).0, want);
    }
    let fm = mock_model(Some(Arc::new(MockSpeech(Some((503, "busy"))))));
    let r = go(&fm, "POST", p_sp, r#"{"input":"hi","stream":true}"#);
    assert_eq!(r.0, 503);
}

#[derive(Default)]
struct Trace {
    off: Vec<usize>,
    dec: Vec<usize>,
    log: Vec<String>,
}

struct FakeRunner(Vec<usize>, Arc<Mutex<Trace>>, Option<usize>, usize);
impl FakeRunner {
    fn load(&mut self, kind: &str, s: usize, r: &[i32]) -> Result<(), String> {
        self.0[s] = r[0] as usize;
        let text: String = r.chunks(11).map(|c| c[0] as u8 as char).collect();
        self.1.lock().unwrap().log.push(format!("{kind}:{text}"));
        Ok(())
    }
}
impl Runner for FakeRunner {
    fn prefill_slot(
        &mut self,
        s: usize,
        r: &[i32],
        _: usize,
        _: &SpeechParams,
        _: u64,
    ) -> Result<(), String> {
        self.load("prefill", s, r)
    }
    fn append_rows(
        &mut self,
        s: usize,
        r: &[i32],
        _: usize,
        _: &SpeechParams,
        _: u64,
    ) -> Result<(), String> {
        self.load("append", s, r)
    }
    fn step_tower(&mut self, slots: &[usize]) -> Result<Vec<[i32; 11]>, String> {
        Ok(slots
            .iter()
            .map(|&s| match self.0[s] as i32 {
                0 => [248_046, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                v => {
                    self.0[s] -= 1;
                    [SEM0 + v, v, v, v, v, v, v, v, v, v, v]
                }
            })
            .collect())
    }
    fn step_backbone(&mut self, slots: &[usize]) -> Result<(), String> {
        self.3 += 1;
        self.1.lock().unwrap().log.push(format!("bb:{slots:?}"));
        if self.2 == Some(self.3) {
            return Err("backbone fault".into());
        }
        Ok(())
    }
    fn deactivate_slot(&mut self, s: usize) {
        self.1.lock().unwrap().off.push(s);
    }
}

struct FakeCodec(Arc<Mutex<Trace>>, Option<Vec<i16>>);
impl Codec for FakeCodec {
    fn reset_slot(&mut self, _: usize) -> Result<(), String> {
        self.0.lock().unwrap().log.push("reset".into());
        Ok(())
    }
    fn decode_frames(&mut self, slots: &[usize], c: &[i32], st: usize) -> Result<Vec<i16>, String> {
        assert_eq!(c.len(), slots.len() * st * CB);
        self.0.lock().unwrap().dec.push(st);
        Ok(vec![42i16; slots.len() * st * 4])
    }
    fn supports_overlap(&self) -> bool {
        true
    }
    fn launch_decode_frames(
        &mut self,
        slots: &[usize],
        c: &[i32],
        st: usize,
    ) -> Result<(), String> {
        assert!(c.len() == slots.len() * st * CB && self.1.is_none());
        let mut t = self.0.lock().unwrap();
        t.dec.push(st);
        t.log.push(format!("launch:{slots:?}:{st}"));
        self.1 = Some(vec![42i16; slots.len() * st * 4]);
        Ok(())
    }
    fn finish_decode_frames(&mut self) -> Result<Vec<i16>, String> {
        self.0.lock().unwrap().log.push("finish".into());
        self.1.take().ok_or_else(|| "no pending".into())
    }
    fn encode_audio(&mut self, pcm: &[f32]) -> Result<Vec<i32>, String> {
        Ok(vec![pcm.len() as i32; CB])
    }
}

fn spawn_fake(fail_bb: Option<usize>) -> (Scheduler, Arc<Mutex<Trace>>) {
    let tr = Arc::new(Mutex::new(Trace::default()));
    let mut info = MockSpeech(None).info();
    info.frame_samples = 4;
    info.max_prompt_rows = 600;
    let tc = tr.clone();
    let mk = move || {
        let r = FakeRunner(vec![0; 4], tc.clone(), fail_bb, 0);
        Ok((r, FakeCodec(tc, None), info))
    };
    let voices = std::path::PathBuf::from("/no-voices");
    let sc = Scheduler::spawn(4, vec![1, 1, 2, 4], Arc::new(ByteTokens), voices, mk).unwrap();
    (sc, tr)
}

fn say(c: &mut dyn SpeechClauses, text: &str) -> mpsc::Receiver<SpeechStep> {
    let (tx, rx) = mpsc::channel();
    c.say(text, Box::new(move |s| tx.send(s).is_ok())).unwrap();
    rx
}

fn clause_params(max_frames: usize) -> SpeechParams {
    SpeechParams {
        max_frames,
        temperature: 1.0,
        top_p: 0.98,
        top_k: 30,
        repetition_penalty: 1.0,
        seed: Some(1),
        emit_pcm: true,
        emit_codes: false,
    }
}

#[test]
fn clauses_keep_state() {
    let (sc, tr) = spawn_fake(None);
    let mut c = sc.open_clauses(None, clause_params(3)).unwrap();
    let (a, b) = (say(&mut *c, "one"), say(&mut *c, "two"));
    for rx in [a, b] {
        assert_eq!(drain_steps(rx).1, Some((Finish::Length, 3)));
    }
    let log = tr.lock().unwrap().log.join("|");
    assert!(log.contains("prefill:<|im_start|>system\n"));
    assert!(log.contains("append:<|im_end|>\n<|im_start|>user\n<|speaker:0|> two<|im_end|>"));
    assert_eq!(log.matches("reset").count(), 1);
}

#[test]
fn clauses_free_slots() {
    let (sc, _) = spawn_fake(None);
    let params = clause_params(8);
    let open = || sc.open_clauses(None, params).unwrap();
    let mut first = open();
    let (tx, rx) = mpsc::channel();
    first
        .say("one", Box::new(move |s| tx.send(s).is_err()))
        .unwrap();
    rx.recv().unwrap();
    let mut held: Vec<_> = (0..4).map(|_| open()).collect();
    assert!(sc.open_clauses(None, params).is_err());
    held.pop();
    let mut last = open();
    let (ok, long) = (say(&mut *last, "a"), say(&mut *last, &"b".repeat(500)));
    assert_eq!(drain_steps(ok).1, Some((Finish::Length, 8)));
    let end = long.into_iter().last();
    assert!(matches!(end, Some(SpeechStep::Error { message, .. }) if message.contains("full")));
}

#[test]
fn sched_flow() {
    assert_eq!(parse_strides(None).unwrap(), vec![1, 1, 2, 4]);
    assert_eq!(max_stride(&parse_strides(Some("2, 4")).unwrap()), 4);
    assert!(parse_strides(Some("3")).is_err() && parse_strides(Some("x")).is_err());
    let (sc, tr) = spawn_fake(None);
    assert_eq!(sc.encode_audio(&[0.0; 8]).unwrap(), vec![8; CB]);
    let p = SpeechParams {
        emit_codes: true,
        ..clause_params(10)
    };
    let (tx, rx) = mpsc::channel();
    sc.synthesize(vec![7], 1, p, Box::new(move |s| tx.send(s).is_ok()))
        .unwrap();
    let (chunks, fin) = drain_steps(rx);
    let want = vec![(1, 8, 10), (1, 8, 10), (2, 16, 20), (3, 24, 30)];
    assert_eq!((chunks, fin), (want, Some((Finish::Stop, 7))));
    let (tx2, rx2) = mpsc::channel();
    let p2 = SpeechParams {
        max_frames: 5,
        seed: None,
        ..p
    };
    sc.synthesize(vec![9], 1, p2, sink_once(tx2)).unwrap();
    assert!(matches!(rx2.recv().unwrap(), SpeechStep::Chunk(c) if c.frames == 1));
    drop(sc);
    let g = tr.lock().unwrap();
    let li = g.log.iter().position(|e| e == "launch:[0]:1").unwrap();
    assert_eq!(&g.dec[..5], &[1, 1, 2, 2, 1]);
    assert_eq!(&g.log[li..li + 3], ["launch:[0]:1", "bb:[0]", "finish"]);
    assert!(g.off.contains(&0));
    let (sc2, tr2) = spawn_fake(Some(2));
    let (tx3, rx3) = mpsc::channel();
    sc2.synthesize(vec![5], 1, p, Box::new(move |s| tx3.send(s).is_ok()))
        .unwrap();
    let err = rx3
        .into_iter()
        .any(|s| matches!(s, SpeechStep::Error { .. }));
    assert!(err);
    let g2 = tr2.lock().unwrap();
    let ei = g2.log.iter().position(|e| e == "launch:[0]:1").unwrap();
    assert_eq!(&g2.log[ei..ei + 3], ["launch:[0]:1", "bb:[0]", "finish"]);
}

const Q3_CB: usize = 16;

type Q3Gate = Arc<(Mutex<u8>, std::sync::Condvar)>;
struct FakeQ3Model(
    Vec<usize>,
    Arc<Mutex<Vec<TextSpeechReq>>>,
    Arc<Mutex<Vec<usize>>>,
    Q3Gate,
);
impl Q3Model for FakeQ3Model {
    fn prefill(&mut self, s: usize, req: &TextSpeechReq, _: u64) -> Result<(), String> {
        self.1.lock().unwrap().push(req.clone());
        if req.text == "fail" {
            return Err("bad prompt".into());
        }
        self.0[s] = req.text.parse().unwrap_or(1);
        Ok(())
    }
    fn step_active(&mut self, slots: &[usize]) -> Result<SlotFrames, String> {
        let mut g = self.3.0.lock().unwrap();
        if *g == 1 {
            *g = 2;
            self.3.1.notify_all();
        }
        while *g == 2 {
            g = self.3.1.wait(g).unwrap();
        }
        drop(g);
        let mut step = |s: usize| match self.0[s] {
            0 => (s, None),
            _ => {
                self.0[s] -= 1;
                (s, Some(vec![(s as u32) + 1; Q3_CB]))
            }
        };
        Ok(slots.iter().map(|&s| step(s)).collect())
    }
    fn deactivate(&mut self, s: usize) {
        let _g = self.3.0.lock().unwrap();
        self.2.lock().unwrap().push(s);
        self.3.1.notify_all();
    }
}

struct FakeQ3Audio(Arc<Mutex<Vec<(usize, usize, bool)>>>, Option<Vec<i16>>);
impl Q3Audio for FakeQ3Audio {
    fn reset_slot(&mut self, _: usize) -> Result<(), String> {
        assert!(self.1.is_none());
        Ok(())
    }
    fn decode_frames(&mut self, sl: &[usize], c: &[i32], st: usize) -> Result<Vec<i16>, String> {
        assert!(self.1.is_none() && c.len() == sl.len() * st * Q3_CB);
        self.0.lock().unwrap().push((sl.len(), st, false));
        Ok(vec![7i16; sl.len() * st * 4])
    }
    fn can_overlap(&self) -> bool {
        true
    }
    fn start_decode_async(&mut self, sl: &[usize], c: &[i32], st: usize) -> Result<(), String> {
        assert!(self.1.is_none() && c.len() == sl.len() * st * Q3_CB);
        self.0.lock().unwrap().push((sl.len(), st, true));
        self.1 = Some(vec![9i16; sl.len() * st * 4]);
        Ok(())
    }
    fn collect_decode_async(&mut self) -> Result<Vec<i16>, String> {
        self.1.take().ok_or_else(|| "no in-flight".into())
    }
    fn encode_audio(&mut self, pcm: &[f32]) -> Result<Vec<i32>, String> {
        Ok(vec![pcm.len() as i32; Q3_CB])
    }
    fn extract_speaker(&mut self, pcm: &[f32]) -> Result<Option<Vec<f32>>, String> {
        Ok(Some(vec![pcm.len() as f32; 3]))
    }
}

#[test]
fn qwen3_tts_flow() {
    let raw_pcm = [8192i16, -8192, 4096, 0].map(i16::to_le_bytes).concat();
    let wav24 = encode_wav(&raw_pcm, 24_000).unwrap();
    let dec24 = decode_wav_rate(&wav24, 24_000).unwrap();
    assert!(dec24.len() == 4 && (dec24[0] - 0.25).abs() < 1e-3);
    let (seen, dropped, calls): (Arc<Mutex<_>>, Arc<Mutex<_>>, Arc<Mutex<_>>) = Default::default();
    let gate: Q3Gate = Arc::default();
    let (s_c, d_c, c_c, g_c) = (seen.clone(), dropped.clone(), calls.clone(), gate.clone());
    let mk_q3 = move || {
        let mut info = MockSpeech(None).info();
        (info.sample_rate, info.codebooks, info.frame_samples) = (24_000, Q3_CB, 4);
        (info.eos_token, info.semantic_start, info.model) = (2150, 0, "qwen3-tts");
        let m = FakeQ3Model(vec![0; 4], s_c, d_c, g_c);
        Ok((m, FakeQ3Audio(c_c, None), info))
    };
    let sc = Arc::new(Qwen3TtsScheduler::spawn(4, vec![1, 1, 2, 4], mk_q3).unwrap());
    let dir = tessera_testkit::scratch("qwen3-tts-routes");
    let mut m = mock_model(Some(sc.clone()));
    m.info.name = "qwen3-tts".into();
    let post = |p: &str, b: &str| call(&m, &dir, "POST", p, b);
    let (sp, vc, b64) = ("/v1/audio/speech", "/v1/audio/voices", base64(&wav24));
    let q = r#"{"model":"qwen3-tts","input":"7","language":"english","non_streaming_mode":true}"#;
    let (st, raw) = post(sp, q);
    let (stw, w) = post(sp, r#"{"input":"1","response_format":"wav"}"#);
    let sr = u32::from_le_bytes(w[24..28].try_into().unwrap());
    assert_eq!((st, raw.len(), stw, sr), (200, 56, 200, 24_000));
    let icl = format!(r#"{{"name":"icl","text":"Ref.","audio":"{b64}"}}"#);
    let ref_d = format!(r#"{{"input":"D","references":[{{"audio":"{b64}"}}]}}"#);
    let c_req = r#"{"input":"C","voice":"icl","x_vector_only_mode":true}"#.into();
    for (p, b) in [
        (vc, format!(r#"{{"name":"xvec","audio":"{b64}"}}"#)),
        (vc, icl),
        (sp, r#"{"input":"A","voice":"xvec"}"#.into()),
        (sp, r#"{"input":"B","voice":"icl"}"#.into()),
        (sp, c_req),
        (sp, ref_d),
    ] {
        assert_eq!(post(p, &b).0, 200);
    }
    for (b, want) in [
        (r#"{"input":"fail","stream":true}"#, 500),
        (r#"{"input":"hi","max_new_tokens":100000}"#, 400),
        (r#"{"input":"hi","language":42}"#, 400),
        (r#"{"input":"hi","non_streaming_mode":"yes"}"#, 400),
        (r#"{"input":"hi","x_vector_only_mode":1}"#, 400),
    ] {
        assert_eq!(post(sp, b).0, want);
    }
    let base = {
        let r = seen.lock().unwrap();
        assert_eq!((r.len(), r[0].non_streaming_mode), (7, true));
        assert_eq!(r[0].language.as_deref(), Some("english"));
        assert!((r[0].params.temperature - 0.9).abs() < 1e-6);
        assert_eq!(r[2].speaker_embed.as_deref(), Some(&[4.0; 3][..]));
        assert_eq!(r[2].ref_text.as_deref(), None);
        assert_eq!(r[3].ref_text.as_deref(), Some("Ref."));
        assert_eq!(r[3].ref_codes.as_ref().map(Vec::len), Some(Q3_CB));
        assert!(r[4].speaker_embed.is_some() && r[4].ref_text.is_none());
        assert!(r[5].speaker_embed.is_some());
        r[0].clone()
    };
    let mk = |text: &str, max_frames: usize| {
        let mut r = base.clone();
        (r.text, r.params.max_frames) = (text.into(), max_frames);
        r
    };
    let drain = |rx| {
        let (cs, fin) = drain_steps(rx);
        (cs.into_iter().map(|(f, _, _)| f).collect::<Vec<_>>(), fin)
    };
    let send = |r: TextSpeechReq| {
        let (tx, rx) = mpsc::channel();
        sc.synthesize_text(r, Box::new(move |s| tx.send(s).is_ok()))
            .unwrap();
        rx
    };
    let (rx1, rx2) = (send(mk("7", 10)), send(mk("9", 3)));
    assert_eq!(drain(rx1), (vec![1, 1, 2, 3], Some((Finish::Stop, 7))));
    let (f2, fin2) = drain(rx2);
    assert!(f2.iter().sum::<usize>() == 3 && fin2 == Some((Finish::Length, 3)));
    let (txc, rxc) = mpsc::channel();
    sc.synthesize_text(mk("8", 8), sink_once(txc)).unwrap();
    assert!(matches!(rxc.recv().unwrap(), SpeechStep::Chunk(c) if c.frames == 1));
    let mut g = gate.0.lock().unwrap();
    while dropped.lock().unwrap().len() < 9 {
        g = gate.1.wait(g).unwrap();
    }
    calls.lock().unwrap().clear();
    *g = 1;
    drop(g);
    let r0 = send(mk("20", 30));
    let mut g = gate.0.lock().unwrap();
    while *g < 2 {
        g = gate.1.wait(g).unwrap();
    }
    drop(g);
    let rxs = [
        (r0, 20, Finish::Stop),
        (send(mk("20", 30)), 20, Finish::Stop),
        (send(mk("20", 30)), 20, Finish::Stop),
        (send(mk("20", 14)), 14, Finish::Length),
    ];
    *gate.0.lock().unwrap() = 3;
    gate.1.notify_all();
    for (rx, want, fin) in rxs {
        let (fs, got) = drain(rx);
        assert_eq!((fs.iter().sum::<usize>(), got), (want, Some((fin, want))));
    }
    let log = calls.lock().unwrap();
    let has_a = log.iter().any(|&(b, st, _)| b == 3 && st == 1);
    let has_b = log.iter().any(|&(b, st, ov)| b == 4 && st == 4 && ov);
    assert!(has_a && has_b, "{log:?}");
    drop((log, m, sc));
    assert!(dropped.lock().unwrap().contains(&0));
}
