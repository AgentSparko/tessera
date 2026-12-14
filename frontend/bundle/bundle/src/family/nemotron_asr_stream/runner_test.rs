//! Synthetic bundle and multi-session streaming runner parity tests.

use super::{AsrSessionConfig, AsrStreamError, NemotronAsrStreamRunner, metrics};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::time::Duration;
use tessera_engine::Settings;
use tessera_engine::metrics::CounterWindow;
use tessera_testkit::{Noise, Scratch, max_abs_diff};

const TINY_CFG: &str = r#"{"architectures":["Nemotron3_5AsrForRNNT"],"model_type":"nemotron3_5_asr","hidden_act":"relu","vocab_size":16,"blank_token_id":15,"decoder_hidden_size":16,"num_decoder_layers":2,"num_prompts":4,"default_prompt_id":1,"prompt_intermediate_size":32,"max_symbols_per_step":3,"encoder_config":{"hidden_size":32,"num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":2,"intermediate_size":64,"num_mel_bins":128,"subsampling_factor":8,"subsampling_conv_channels":16,"subsampling_conv_kernel_size":3,"subsampling_conv_stride":2,"conv_kernel_size":9,"sliding_window":9,"max_position_embeddings":128,"scale_input":false,"hidden_act":"silu","default_num_lookahead_tokens":3,"supported_num_lookahead_tokens":[3,0]}}"#;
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

fn write_tiny_model(dir: &Path) {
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
    metrics::chunk(
        80_000,
        Duration::from_millis(10),
        Duration::from_millis(100),
    );
    metrics::chunk(80_000, Duration::ZERO, Duration::from_millis(50));
    let d = win.finish();
    let got = |name: &str| d[name];
    assert_eq!(got("tessera:asr_stream_chunks_total"), 2);
    assert_eq!(got("tessera:asr_stream_chunk_us_total"), 150_000);
    assert_eq!(got("tessera:asr_stream_chunk_queue_us_total"), 10_000);
    assert_eq!(got("tessera:asr_stream_chunk_budget_us_total"), 160_000);
    assert_eq!(got("tessera:asr_stream_chunk_deadline_misses_total"), 1);
    let mk = |l: Option<&str>, lookahead| AsrSessionConfig {
        language: l.map(Into::into),
        lookahead,
    };
    let e1 = r.open_stream(&mk(Some("zz"), None)).err();
    let e2 = r.open_stream(&mk(None, Some(99))).err();
    assert!(matches!(e1, Some(AsrStreamError::InvalidConfig { .. })));
    assert!(matches!(e2, Some(AsrStreamError::InvalidConfig { .. })));

    let pcm: Vec<f32> = (0..9120).map(|i| (i as f32 * 0.031).sin() * 0.25).collect();
    let scfg = mk(Some("en"), Some(3));
    let off = r.encode_offline(&pcm, &scfg).unwrap();
    assert_eq!(
        (off.enc_frames, off.mel_frames, off.mel.len()),
        (9, 58, 58 * 128)
    );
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
    assert_eq!(s1.k_cache_layer0().len(), 256);
    assert_eq!(s1.v_cache_layer0().len(), 256);
    assert!(max_abs_diff(s1.last_enc_hidden(), &off.enc_hidden[128..256]) < 1e-3);
    assert!(max_abs_diff(s1.last_enc_proj(), &off.enc_proj[64..128]) < 1e-3);
    s1.reset().unwrap();
    let _ = (s1.push_pcm_16k(&pcm).unwrap(), s1.flush().unwrap());
    assert_eq!(s1.tokens(), off.token_ids.as_slice());

    let tok_json = r#"{"model":{"type":"WordLevel","vocab":{"\u2581hel":0,"lo":1,"\u2581world":2,"\u2581a b":3},"unk_token":"lo"},"decoder":{"type":"Metaspace","replacement":"\u2581","prepend_scheme":"always"}}"#;
    fs::write(dir.join("words_tok.json"), tok_json).unwrap();
    let hf = tessera_tokenize::hf::Hf::open(&dir.join("words_tok.json")).unwrap();
    let ws = super::words::words_from_tokens(&hf, &[0, 1, 2, 3], &[1, 2, 5, 8], 0.08, 0.70);
    assert_eq!(ws.len(), 4);
    assert_eq!(
        (ws[0].word.as_str(), ws[1].word.as_str()),
        ("hello", "world")
    );
    assert!((ws[0].start - 0.08).abs() < 1e-9 && (ws[0].end - 0.24).abs() < 1e-9);
    assert!((ws[1].start - 0.40).abs() < 1e-9 && (ws[1].end - 0.48).abs() < 1e-9);
    assert_eq!((ws[2].word.as_str(), ws[3].word.as_str()), ("a", "b"));
    assert!(ws[3].end <= 0.70);
    assert!(super::words::words_from_tokens(&hf, &[0], &[], 0.08, 1.0).is_empty());

    let win = CounterWindow::start(&metrics::ASR_STREAM);
    let mut s3 = r.open_stream(&mk(None, Some(0))).unwrap();
    let _ = (s3.push_pcm_16k(&pcm).unwrap(), s3.flush().unwrap());
    let d = win.finish();
    let chunks = d["tessera:asr_stream_chunks_total"];
    assert!(chunks >= 2);
    assert_eq!(
        d["tessera:asr_stream_chunk_budget_us_total"],
        chunks * 80_000
    );
    assert!(d["tessera:asr_stream_chunk_queue_us_total"] <= d["tessera:asr_stream_chunk_us_total"]);
    let text = tessera_engine::metrics::text();
    assert!(text.contains("# TYPE tessera:asr_stream_chunk_deadline_misses_total counter"));
}
