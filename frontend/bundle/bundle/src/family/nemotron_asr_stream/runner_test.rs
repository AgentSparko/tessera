//! Synthetic bundle and multi-session streaming runner parity tests.

use super::worker::WorkerState;
use super::{
    AsrSessionConfig, AsrStreamError, NemotronAsrSession, NemotronAsrStreamRunner, metrics,
};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::{Mutex, PoisonError};
use std::time::Duration;
use tessera_bundle_core::Overrides;
use tessera_bundle_core::testing::{ScaledOffer, slice};
use tessera_engine::Settings;
use tessera_engine::metrics::CounterWindow;
use tessera_testkit::{Noise, Scratch, max_abs_diff};
const TINY_CFG: &str = r#"{"architectures":["Nemotron3_5AsrForRNNT"],"model_type":"nemotron3_5_asr","hidden_act":"relu","vocab_size":16,"blank_token_id":15,"decoder_hidden_size":16,"num_decoder_layers":2,"num_prompts":4,"default_prompt_id":1,"prompt_intermediate_size":32,"max_symbols_per_step":3,"encoder_config":{"hidden_size":32,"num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":2,"intermediate_size":64,"num_mel_bins":128,"subsampling_factor":8,"subsampling_conv_channels":16,"subsampling_conv_kernel_size":3,"subsampling_conv_stride":2,"conv_kernel_size":9,"sliding_window":9,"max_position_embeddings":128,"scale_input":false,"hidden_act":"silu","default_num_lookahead_tokens":3,"supported_num_lookahead_tokens":[3,0]}}"#;
/// Serializes tests that read the global `ASR_STREAM` counters.
static COUNTERS: Mutex<()> = Mutex::new(());
const NORMS: &str =
    "norm_feed_forward1 norm_self_att norm_conv conv.norm norm_feed_forward2 norm_out";
const ATTN: &str = "q_proj k_proj v_proj o_proj relative_k_proj";
struct Builder(Noise, BTreeMap<String, serde_json::Value>, Vec<u8>);
impl Builder {
    fn one(&mut self, name: String, sh: &[usize], sc: f32) {
        let s = self.2.len();
        for _ in 0..sh.iter().product::<usize>() {
            self.2
                .extend_from_slice(&(self.0.draw() * sc).to_le_bytes());
        }
        let m = serde_json::json!({"dtype":"F32","shape":sh,"data_offsets":[s,self.2.len()]});
        self.1.insert(name, m);
    }

    fn wb(&mut self, stem: &str, sh: &[usize], sc: f32) {
        self.one(format!("{stem}.weight"), sh, sc);
        self.one(format!("{stem}.bias"), &[sh[0]], 0.05);
    }
}
pub(super) fn write_tiny_model(dir: &Path) {
    fs::write(dir.join("config.json"), TINY_CFG).unwrap();
    let pdict = r#"{"prompt_dictionary":{"en":0,"auto":1,"de":2,"es":3}}"#;
    fs::write(dir.join("processor_config.json"), pdict).unwrap();
    let tv: BTreeMap<_, _> = (0..16usize).map(|i| (format!("w{i} "), i)).collect();
    let v = serde_json::to_string(&tv).unwrap();
    let tok = format!(
        r#"{{"model":{{"type":"WordLevel","vocab":{v},"unk_token":"w0 "}},"decoder":{{"type":"Fuse"}}}}"#
    );
    fs::write(dir.join("tokenizer.json"), tok).unwrap();

    let mut b = Builder(Noise(42), BTreeMap::new(), Vec::new());
    b.wb("encoder.subsampling.conv_in", &[16, 1, 3, 3], 0.1);
    b.wb("encoder.subsampling.linear", &[32, 272], 0.05);
    b.wb("prompt_projector.linear_1", &[32, 36], 0.08);
    b.wb("prompt_projector.linear_2", &[32, 32], 0.08);
    b.wb("encoder_projector", &[16, 32], 0.08);
    b.wb("decoder.decoder_projector", &[16, 16], 0.08);
    b.wb("joint.head", &[16, 16], 0.08);
    b.one("decoder.embedding.weight".into(), &[16, 16], 0.1);
    for s in 0..2 {
        let sp = format!("encoder.subsampling.layers.{s}");
        b.wb(&format!("{sp}.depthwise_conv"), &[16, 1, 3, 3], 0.1);
        b.wb(&format!("{sp}.pointwise_conv"), &[16, 16, 1, 1], 0.1);
        for k in ["ih", "hh"] {
            b.one(format!("decoder.lstm.weight_{k}_l{s}"), &[64, 16], 0.1);
            b.one(format!("decoder.lstm.bias_{k}_l{s}"), &[64], 0.05);
        }
        let p = format!("encoder.layers.{s}");
        for nm in NORMS.split_whitespace() {
            b.wb(&format!("{p}.{nm}"), &[32], 0.5);
        }
        for ff in ["feed_forward1", "feed_forward2"] {
            b.one(format!("{p}.{ff}.linear1.weight"), &[64, 32], 0.1);
            b.one(format!("{p}.{ff}.linear2.weight"), &[32, 64], 0.1);
        }
        for pr in ATTN.split_whitespace() {
            b.one(format!("{p}.self_attn.{pr}.weight"), &[32, 32], 0.1);
        }
        for k in ["bias_u", "bias_v"] {
            b.one(format!("{p}.self_attn.{k}"), &[2, 16], 0.1);
        }
        let cp = format!("{p}.conv");
        b.one(format!("{cp}.pointwise_conv1.weight"), &[64, 32, 1], 0.1);
        b.one(format!("{cp}.depthwise_conv.weight"), &[32, 1, 9], 0.1);
        b.one(format!("{cp}.pointwise_conv2.weight"), &[32, 32, 1], 0.1);
    }
    let hb = serde_json::to_vec(&b.1).unwrap();
    let mut out = (hb.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&hb);
    out.extend_from_slice(&b.2);
    fs::write(dir.join("model.safetensors"), out).unwrap();
}
#[test]
fn runner_parity() {
    let _counters = COUNTERS.lock().unwrap_or_else(PoisonError::into_inner);
    let dir = Scratch::new("nemotron_asr_stream");
    write_tiny_model(&dir);
    let sized = {
        let guard = tessera_engine::sizer::sizing();
        let _s = NemotronAsrStreamRunner::open(&dir, &Settings::default()).unwrap();
        guard.sized()
    };
    assert!(sized.weights > 0 && sized.largest > 0);
    let r = NemotronAsrStreamRunner::open(&dir, &Settings::default()).unwrap();
    assert_eq!(r.info().model, "nemotron_asr_stream");
    assert_eq!((r.info().frame_ms, r.config().encoder.layers), (80, 2));
    assert_eq!(r.devices().len(), 4);
    let win = CounterWindow::start(&metrics::ASR_STREAM);
    let (n, sum) = (metrics::CHUNK_SECONDS.count(), metrics::CHUNK_SECONDS.sum());
    let ms = Duration::from_millis;
    metrics::chunk(80_000, ms(10), ms(100));
    metrics::chunk(80_000, Duration::ZERO, ms(50));
    let d = win.finish();
    let got = |name: &str| d[name];
    assert_eq!(metrics::CHUNK_SECONDS.count() - n, 2);
    assert_eq!(metrics::CHUNK_SECONDS.sum() - sum, 150_000);
    assert_eq!(got("tessera:asr_stream_chunks_total"), 2);
    assert_eq!(got("tessera:asr_stream_chunk_us_total"), 150_000);
    assert_eq!(got("tessera:asr_stream_chunk_queue_us_total"), 10_000);
    assert_eq!(got("tessera:asr_stream_chunk_budget_us_total"), 160_000);
    assert_eq!(got("tessera:asr_stream_chunk_deadline_misses_total"), 1);
    let mk = |l: Option<&str>, lookahead| AsrSessionConfig {
        language: l.map(Into::into),
        lookahead,
    };
    for bad in [mk(Some("zz"), None), mk(None, Some(99))] {
        assert!(matches!(
            r.open_stream(&bad),
            Err(AsrStreamError::InvalidConfig { .. })
        ));
    }

    let pcm: Vec<f32> = (0..9120).map(|i| (i as f32 * 0.031).sin() * 0.25).collect();
    let scfg = mk(Some("en"), Some(3));
    let off = r.encode_offline(&pcm, &scfg).unwrap();
    assert!(off.enc_frames == 9 && off.mel_frames == 58 && off.mel.len() == 58 * 128);
    assert_eq!(r.transcribe(&pcm, &scfg).unwrap(), off.text);

    let mut s1 = r.open_stream(&scfg).unwrap();
    let mut s2 = r.open_stream(&mk(Some("de"), Some(0))).unwrap();
    let mut text = String::new();
    for c in pcm.chunks(1024) {
        for d in s1.push_pcm_16k(c).unwrap() {
            text.push_str(&d.text);
        }
        let _ = s2.push_pcm_16k(c).unwrap();
    }
    let tail = s1.flush().unwrap();
    text.push_str(&tail.text);
    let _ = s2.flush().unwrap();
    assert!(tail.is_final && s1.tokens() == off.token_ids.as_slice());
    assert_eq!((text, s1.valid_cache()), (off.text, 8));
    assert!(s1.k_cache_layer0().len() == 256 && s1.v_cache_layer0().len() == 256);
    assert!(max_abs_diff(s1.last_enc_hidden(), &off.enc_hidden[128..256]) < 1e-3);
    assert!(max_abs_diff(s1.last_enc_proj(), &off.enc_proj[64..128]) < 1e-3);
    s1.reset().unwrap();
    let _ = (s1.push_pcm_16k(&pcm).unwrap(), s1.flush().unwrap());
    assert_eq!(s1.tokens(), off.token_ids.as_slice());

    let tok_json = r#"{"model":{"type":"WordLevel","vocab":{"\u2581hel":0,"lo":1,"\u2581world":2,"\u2581a b":3},"unk_token":"lo"},"decoder":{"type":"Metaspace","replacement":"\u2581","prepend_scheme":"always"}}"#;
    fs::write(dir.join("words_tok.json"), tok_json).unwrap();
    let hf = tessera_tokenize::hf::Hf::open(&dir.join("words_tok.json")).unwrap();
    let ws = super::words::words_from_tokens(&hf, &[0, 1, 2, 3], &[1, 2, 5, 8], 0.08, 0.70);
    let names: Vec<_> = ws.iter().map(|w| w.word.as_str()).collect();
    assert_eq!(names, ["hello", "world", "a", "b"]);
    assert!((ws[0].start - 0.08).abs() < 1e-9 && (ws[0].end - 0.24).abs() < 1e-9);
    assert!(
        (ws[1].start - 0.40).abs() < 1e-9 && (ws[1].end - 0.48).abs() < 1e-9 && ws[3].end <= 0.70
    );
    assert!(super::words::words_from_tokens(&hf, &[0], &[], 0.08, 1.0).is_empty());

    let win = CounterWindow::start(&metrics::ASR_STREAM);
    let mut s3 = r.open_stream(&mk(None, Some(0))).unwrap();
    let _ = (s3.push_pcm_16k(&pcm).unwrap(), s3.flush().unwrap());
    let d = win.finish();
    let chunks = d["tessera:asr_stream_chunks_total"];
    assert!(chunks >= 2 && d["tessera:asr_stream_chunk_budget_us_total"] == chunks * 80_000);
    assert!(d["tessera:asr_stream_chunk_queue_us_total"] <= d["tessera:asr_stream_chunk_us_total"]);
    let text = tessera_engine::metrics::text();
    assert!(text.contains("# TYPE tessera:asr_stream_chunk_deadline_misses_total counter"));
    assert!(text.contains("tessera:asr_stream_chunk_seconds_bucket{le=\"0.08\"}"));
}
fn open(r: &NemotronAsrStreamRunner, lang: &str, lookahead: usize) -> NemotronAsrSession {
    let cfg = AsrSessionConfig {
        language: Some(lang.into()),
        lookahead: Some(lookahead),
    };
    r.open_stream(&cfg).unwrap()
}

fn tone(seed: usize, len: usize) -> Vec<f32> {
    let f = 0.021 + 0.007 * seed as f32;
    (0..len).map(|i| (i as f32 * f).sin() * 0.25).collect()
}
#[test]
fn batched_sessions_match() {
    let _counters = COUNTERS.lock().unwrap_or_else(PoisonError::into_inner);
    let dir = Scratch::new("nemotron_asr_batch");
    write_tiny_model(&dir);
    let (o, s) = (Overrides::default(), Settings::default());
    let r = NemotronAsrStreamRunner::open_batched(&dir, None, &o, &s, 1024, 4).unwrap();
    let mut w = WorkerState::open(&dir, None, r.config().clone(), &s).unwrap();
    let trio = || -> Vec<_> { ["en", "de", "es"].iter().map(|l| open(&r, l, 3)).collect() };
    let (mut solo, mut both) = (trio(), trio());
    let win = CounterWindow::start(&metrics::ASR_STREAM);
    for round in 0..8 {
        for i in (0..3).filter(|&i| round == if i < 2 { 0 } else { 2 }) {
            let p = tone(i, 24_000);
            solo[i].buffer_pcm(&p);
            both[i].buffer_pcm(&p);
        }
        let (mut reqs, mut flights) = (Vec::new(), Vec::new());
        for i in 0..3 {
            let Some((m, t)) = both[i].pop_mel_chunk(false) else {
                continue;
            };
            let _ = solo[i].pop_mel_chunk(false);
            let (r0, f0) = solo[i].begin_chunk(&m, t);
            w.run_chunks(vec![r0]);
            solo[i].finish_chunk(f0).unwrap();
            let (r1, f1) = both[i].begin_chunk(&m, t);
            reqs.push(r1);
            flights.push((i, f1));
        }
        w.run_chunks(reqs);
        for (i, fl) in flights {
            both[i].finish_chunk(fl).unwrap();
        }
        for (a, b) in solo.iter().zip(&both) {
            assert_eq!((a.tokens(), a.valid_cache()), (b.tokens(), b.valid_cache()));
            assert!(max_abs_diff(a.last_enc_proj(), b.last_enc_proj()) < 1e-4);
        }
    }
    let d = win.finish();
    assert!(d["tessera:asr_stream_batches_total"] < d["tessera:asr_stream_chunks_total"]);
    // Threads with mixed lookaheads share the queue.
    let run = |i: usize| {
        let mut s = open(&r, ["en", "de", "es", "auto"][i], i % 2 * 3);
        tone(i, 20_000)
            .chunks(1000)
            .for_each(|c| _ = s.push_pcm_16k(c).unwrap());
        s.tokens().to_vec()
    };
    let want: Vec<_> = (0..4).map(&run).collect();
    let got: Vec<_> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..4).map(|i| sc.spawn(move || run(i))).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    assert_eq!(want, got);
    let step = |s: &mut NemotronAsrSession, i: usize| {
        s.buffer_pcm(&tone(i, 8_000));
        let (m, t) = s.pop_mel_chunk(false).unwrap();
        s.begin_chunk(&m, t)
    };
    let ((r0, f0), (mut r1, f1)) = (step(&mut both[0], 0), step(&mut both[1], 1));
    r1.k_cache.clear();
    w.run_chunks(vec![r0, r1]);
    assert!(both[0].finish_chunk(f0).is_ok() && both[1].finish_chunk(f1).is_err());
    assert!(both[1].push_pcm_16k(&tone(1, 8_000)).is_ok());
}
#[test]
fn stream_offer_scales() {
    use tessera_checkpoint::{Offer, Stored};
    let dw = "encoder.subsampling.layers.0.depthwise_conv.weight";
    let (w, b) = ("decoder.lstm.weight_ih_l0", "decoder.lstm.bias_ih_l0");
    let (x, y) = ("decoder.lstm.bias_l0", "foo.weight");
    let sl = |n: &str, s: &[usize]| slice(n, s, Stored::F32);
    let mut v = vec![sl(dw, &[4, 1, 3, 3]), sl(w, &[8, 4]), sl(b, &[8])];
    v.push(sl(y, &[4, 4]));
    let sc = [(dw, 0.5), (w, 0.75), (b, 0.4), (x, 0.9), (y, 0.25)];
    let s = ScaledOffer::named(v, &sc);
    let o = super::offer::AsrStreamOffer::wrap(&s);
    let g = |n: &str| o.input_scale(n);
    assert_eq!([g(dw), g(x), g("missing")], [None; 3]);
    assert_eq!(g("decoder.lstm.ih_l0.weight"), Some(0.75));
    assert_eq!([g(b), g(y)], [Some(0.4), Some(0.25)]);
}
