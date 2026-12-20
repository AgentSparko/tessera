//! Synthetic checkpoint tests for `NemotronDiarRunner` and `DiarOffer`.

use super::offer::{DiarOffer, diar_rules};
use super::{DiarStreamMode, NemotronDiarRunner};
use std::collections::BTreeMap;
use std::fs;
use tessera_bundle_core::pull;
use tessera_bundle_core::testing::{ScaledOffer, slice};
use tessera_checkpoint::{File, Offer, Stored};
use tessera_engine::nemotron_diar::{StandaloneConfig, program};
use tessera_engine::{Linear, Settings};
use tessera_testkit::Scratch;

const CFG: &str = r#"{"architectures":["Nemotron3DiarizationForAudioFrameClassification"],"model_type":"nemotron3_diarization","audio_config":{"hidden_act":"gelu","hidden_size":32,"intermediate_size":64,"num_attention_heads":4,"num_hidden_layers":2,"num_mel_bins":128,"rope_parameters":{"partial_rotary_factor":1.0,"rope_theta":10000.0},"subsampling_factor":8},"chunk_length":16,"chunk_right_context":4,"fifo_length":8,"head_config":{"audio_hidden_size":32,"hidden_size":16,"num_speakers":4,"subsampling_factor":8},"speaker_cache_update_period":12,"streaming_config":{"fifo_length":12,"speaker_cache_length":16,"speaker_cache_silence_frames_per_speaker":1,"speaker_cache_update_period":8,"prediction_score_threshold":0.25,"latest_frames_score_boost":0.05,"strong_boost_rate":0.75,"weak_boost_rate":1.5,"min_positive_scores_rate":0.5}}"#;
const PROC: &str = r#"{"streaming_mode":"low_latency","streaming_modes":{"low_latency":[4,2],"very_low_latency":[3,1],"ultra_low_latency":[2,1]}}"#;

fn synthetic_dir() -> Scratch {
    let dir = Scratch::new("nemotron-diar-test");
    fs::write(dir.join("config.json"), CFG).unwrap();
    fs::write(dir.join("processor_config.json"), PROC).unwrap();
    let (mut hdr, mut body) = (BTreeMap::new(), Vec::new());
    let mut add = |name: String, sh: &[usize], val: f32| {
        let s = body.len();
        for _ in 0..sh.iter().product::<usize>() {
            body.extend_from_slice(&val.to_le_bytes());
        }
        let m = serde_json::json!({"dtype":"F32","shape":sh,"data_offsets":[s,body.len()]});
        hdr.insert(name, m);
    };
    add(
        "model.audio_tower.embedder.projection.weight".into(),
        &[32, 1024],
        0.01,
    );
    add("silence_embeds".into(), &[32], 0.0);
    for (n, sh, v) in [
        ("model.audio_tower.input_layer_norm", &[32][..], 1.0),
        ("model.audio_tower.layer_norm", &[32], 1.0),
        ("model.proj", &[16, 32], 0.01),
        ("model.upsampler.conv", &[128, 16, 3], 0.01),
        ("classifier.dense", &[16, 16], 0.01),
        ("classifier.out_proj", &[4, 16], 0.01),
    ] {
        add(format!("{n}.weight"), sh, v);
        add(format!("{n}.bias"), &[sh[0]], 0.0);
    }
    for l in 0..2 {
        let p = format!("model.audio_tower.layers.{l}");
        for k in ["q_proj", "k_proj", "v_proj"] {
            add(format!("{p}.self_attn.{k}.weight"), &[32, 32], 0.01);
        }
        for (n, sh, v) in [
            ("layer_norm1", &[32][..], 1.0),
            ("layer_norm2", &[32], 1.0),
            ("self_attn.o_proj", &[32, 32], 0.01),
            ("mlp.fc1", &[64, 32], 0.01),
            ("mlp.fc2", &[32, 64], 0.01),
        ] {
            add(format!("{p}.{n}.weight"), sh, v);
            add(format!("{p}.{n}.bias"), &[sh[0]], 0.0);
        }
    }
    let hb = serde_json::to_vec(&hdr).unwrap();
    let mut out = (hb.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&hb);
    out.extend_from_slice(&body);
    fs::write(dir.join("model.safetensors"), out).unwrap();
    dir
}

#[test]
fn diar_runner_streams() {
    let dir = synthetic_dir();
    let file = File::open(&dir.join("model.safetensors")).unwrap();
    let mut cfg = StandaloneConfig::small();
    (cfg.diar.encoder.mel_bins, cfg.diar.encoder.subsampling) = (128, 8);
    assert!(
        pull(
            &program::<Linear>(&cfg),
            &DiarOffer::wrap(&file),
            2,
            &[&diar_rules(2)]
        )
        .is_ok()
    );
    let sized = {
        let guard = tessera_engine::sizer::sizing();
        let _s = NemotronDiarRunner::open(&dir, &Settings::default()).unwrap();
        guard.sized()
    };
    assert!(sized.weights > 0 && sized.largest > 0);
    let runner = NemotronDiarRunner::open(&dir, &Settings::default()).unwrap();
    assert_eq!(runner.config().diar.num_speakers, 4);
    assert!(!runner.device().is_empty());
    let pcm: Vec<f32> = (0..16_000).map(|i| 0.2 * (i as f32 * 0.05).sin()).collect();
    let off = runner.diarize_offline(&pcm).unwrap();
    assert_eq!((off.frames, off.probs.len()), (100, 400));
    assert!(
        off.probs
            .iter()
            .all(|p| p.is_finite() && (0.0..=1.0).contains(p))
    );
    let mut sess = runner.open_stream(DiarStreamMode::UltraLowLatency).unwrap();
    let mut streamed = 0usize;
    for chunk in pcm.chunks(3200) {
        streamed += sess
            .push_pcm_16k(chunk)
            .unwrap()
            .iter()
            .map(|s| s.frames)
            .sum::<usize>();
    }
    streamed += sess
        .flush()
        .unwrap()
        .iter()
        .map(|s| s.frames)
        .sum::<usize>();
    assert_eq!(streamed, 100);
}
#[test]
fn diar_offer_scales() {
    let sl = |n: &str| slice(n, [2, 2], Stored::F32);
    let (a, b) = ("model.proj.weight", "other.weight");
    let sc = [(a, 0.5), (b, 0.25)];
    let s = ScaledOffer::named(vec![sl(a), sl(b)], &sc);
    let o = DiarOffer::wrap(&s);
    let g = |n: &str| o.input_scale(n);
    assert_eq!([g(a), g(b), g("missing")], [Some(0.5), Some(0.25), None]);
}
