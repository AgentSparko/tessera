use super::*;
use serde_json::json;
use std::sync::{Arc, Mutex};
use tessera_engine::VisualPrompt;
use tessera_tasks::api::{Sink as ApiSink, *};
use tessera_tasks::task::Collect;

fn parse(cmd: &str) -> Result<Transcribe, Usage> {
    let argv: Vec<String> = cmd.split_whitespace().map(Into::into).collect();
    Transcribe::parse(&argv, &|f| Some(f != "--attic"))
}

struct Stub(Mutex<Option<DiarizeRequest>>);
impl Tokens for Stub {
    fn encode(&self, _: &str) -> Result<Vec<u32>, Error> {
        Ok(vec![1])
    }
    fn decode(&self, _: &[u32]) -> String {
        String::new()
    }
}
impl Generator for Stub {
    fn generate(&self, _: Vec<u32>, _: Params, _: ApiSink) -> Result<(), Error> {
        Ok(())
    }
    fn prepare_audio(&self, p: Vec<u32>, _: &[f32]) -> Result<(Vec<u32>, VisualPrompt), Error> {
        let v = VisualPrompt {
            embeddings: vec![],
            hidden: 1,
            spans: vec![],
        };
        Ok((p, v))
    }
    fn generate_visual(
        &self,
        _: Vec<u32>,
        _: Option<VisualPrompt>,
        _: Params,
        mut s: ApiSink,
    ) -> Result<(), Error> {
        let text = "language English<asr_text>plain".into();
        s(Step::Text { token: 1, text });
        Ok(())
    }
    fn audio_codec(&self) -> Option<&'static dyn AudioCodec> {
        tessera_engine::codec::audio::find("qwen3_asr")
    }
}
impl Diarize for Stub {
    fn diarize(&self, req: &DiarizeRequest) -> Result<Diarization, Error> {
        *self.0.lock().unwrap() = Some(req.clone());
        let w = req
            .timestamps
            .then_some(json!([{"word":"hi","start":0.0,"end":0.5}]));
        let v = json!({"text":"hi","duration":req.duration,"speakers":["SPEAKER_00"],
            "segments":[{"speaker":"SPEAKER_00","start":0.0,"end":65.4,"text":"hi","words":w}]});
        Ok(serde_json::from_value(v)?)
    }
}

fn run(m: &Model, wav: &Path, extra: &str) -> Result<Collect, Error> {
    let mut s = Collect::default();
    parse(&format!("{} {extra}", wav.display()))?.run_on_model(m, &mut s)?;
    Ok(s)
}

#[test]
fn parses_and_runs() {
    let c = "clip.wav --language en --prompt hi --format json --num-speakers 2 --manifest k3";
    let t = parse(c).unwrap();
    assert!(t.audio == Path::new("clip.wav") && t.resolve_speakers() == (Some(2), Some(2)));
    assert!(t.flags == ["--manifest", "k3"] && parse("--help").unwrap_err().is_help());
    let bad = " |a.wav b.wav|a.wav --diarize --no-diarize|a.wav --format srt|a.wav --no-diarize --format rttm|a.wav --no-diarize --format diarized_json|a.wav --num-speakers 0|a.wav --min-speakers 3 --max-speakers 2|a.wav --num-speakers 2 --min-speakers 1";
    for case in bad.split('|') {
        assert!(parse(case.trim()).is_err(), "{case}");
    }
    let v = json!({"audio":"a.wav","format":"rttm","max_speakers":3});
    let a = Transcribe::from_json(&v).unwrap().args();
    assert_eq!(a, ["--format", "rttm", "--max-speakers", "3", "a.wav"]);
    let surf = &crate::surface::json()["commands"]["transcribe"];
    let flags = surf["flags"].as_array().unwrap();
    let has = |k, v| flags.iter().any(|f| f["flag"] == k && f["takes"] == v);
    assert!(surf["words"] == true && has("--no-diarize", false) && has("--manifest", true));
    assert!(format_clock(-1.0) == "00:00.00" && format_clock(59.996) == "01:00.00");
    let pid = std::process::id();
    let tmp = tessera_frontend_settings::read().temp.unwrap();
    let wav = tmp.join(format!("tr-{pid}.wav"));
    let out = tmp.join(format!("tr-{pid}.txt"));
    let hdr = b"RIFF\x64\x01\0\0WAVEfmt \x10\0\0\0\x01\0\x01\0\x80\x3e\0\0\0\x7d\0\0\x02\0\x10\0data\x40\x01\0\0";
    std::fs::write(&wav, [hdr.as_slice(), &[0; 320]].concat()).unwrap();
    let stub = Arc::new(Stub(Mutex::new(None)));
    let info = Info {
        name: "m".into(),
        context: 64,
    };
    let mut m = Model {
        info,
        tokens: stub.clone(),
        chat: None,
        default_effort: None,
        default_thinking_budget: None,
        default_sampling: Default::default(),
        generator: Some(stub.clone()),
        embed: None,
        image: None,
        video: None,
        score: None,
        decide: None,
        diarize: Some(stub.clone()),
        speech: None,
        stream_asr: None,
        detect: None,
        strict: false,
        asks: None,
        tune: None,
        recall: None,
    };
    let s = run(&m, &wav, "--num-speakers 2").unwrap();
    assert_eq!(s.text, "[00:00.00 - 01:05.40] SPEAKER_00: hi\n");
    let q = stub.0.lock().unwrap().clone().unwrap();
    assert!(q.min_speakers == Some(2) && q.max_speakers == Some(2) && !q.timestamps);
    for spec in "json:speakers diarized_json:task verbose_json:model".split(' ') {
        let (f, k) = spec.split_once(':').unwrap();
        let r = &run(&m, &wav, &format!("--format {f}")).unwrap().records[0];
        assert!(
            r[k] != Value::Null && (f != "verbose_json" || r["segments"][0]["words"].is_array())
        );
    }
    let r = run(&m, &wav, &format!("--format rttm --out {}", out.display())).unwrap();
    let body = std::fs::read_to_string(&out).unwrap();
    let ok = body.starts_with(&format!("SPEAKER tr-{pid} 1 "));
    assert!(r.files == [out.clone()] && ok);
    assert_eq!(run(&m, &wav, "--no-diarize").unwrap().text, "plain\n");
    m.diarize = None;
    assert_eq!(run(&m, &wav, "").unwrap().text, "plain\n");
    let j = run(&m, &wav, "--format json").unwrap();
    assert_eq!(j.records[0]["text"], "plain");
    let e = |x| run(&m, &wav, x).unwrap_err().to_string();
    assert!(e("--diarize").contains("diarize") && e("--format rttm").contains("diarizing"));
    assert!(run(&m, Path::new("/nonexistent/clip.wav"), "").is_err());
    let _ = (std::fs::remove_file(&wav), std::fs::remove_file(&out));
}
