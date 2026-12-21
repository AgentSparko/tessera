//! Synthetic multi-slot integration tests for `Qwen3TtsRunner`.

use super::cp_offer::CpShapeOffer;
use super::sample::{Rng, codebook_sample_row, sample_codebook, sample_talker};
use super::{
    PromptInputs, Q3Sampling, Qwen3TtsMeta, Qwen3TtsRunner, VoicePrompt, code_predictor_rules,
    parse_config, talker_rules,
};
use std::collections::BTreeMap;
use tessera_checkpoint::{Error as CkptError, Offer, Slice, Stored};
use tessera_engine::form::F32_FORM;
use tessera_engine::qwen3_tts::{Config, code_predictor_stepper, talker_stepper};
use tessera_engine::shared::Stack;
use tessera_engine::storage::{Form, named};
use tessera_engine::{F16, PathSeg, Settings, trellis};
use tessera_tokenize::hf::Hf;

enum MemEntry {
    Floats(Vec<usize>, Vec<f32>),
    Packed(Vec<usize>, &'static dyn Form, Vec<u8>),
}

struct MemOffer(BTreeMap<String, MemEntry>);

impl MemOffer {
    fn insert(&mut self, name: impl Into<String>, shape: Vec<usize>, fill: f32) {
        let n: usize = shape.iter().product();
        self.0
            .insert(name.into(), MemEntry::Floats(shape, vec![fill; n]));
    }

    fn insert_packed(
        &mut self,
        name: impl Into<String>,
        shape: Vec<usize>,
        form: &'static dyn Form,
        bytes: Vec<u8>,
    ) {
        self.0
            .insert(name.into(), MemEntry::Packed(shape, form, bytes));
    }
}

impl Offer for MemOffer {
    fn slices(&self) -> Vec<Slice> {
        self.0
            .iter()
            .map(|(name, entry)| match entry {
                MemEntry::Floats(shape, _) => Slice {
                    name: name.clone(),
                    shape: shape.clone(),
                    stored: Stored::Form(F32_FORM),
                },
                MemEntry::Packed(shape, form, _) => Slice {
                    name: name.clone(),
                    shape: shape.clone(),
                    stored: Stored::Form(*form),
                },
            })
            .collect()
    }

    fn floats(&self, name: &str) -> Result<Vec<f32>, CkptError> {
        match self.0.get(name) {
            Some(MemEntry::Floats(_, d)) => Ok(d.clone()),
            Some(MemEntry::Packed(_, f, b)) => Ok(f.unpack_all(b)),
            None => Err(CkptError::Missing(name.to_string())),
        }
    }

    fn packed(&self, name: &str) -> Result<Vec<u8>, CkptError> {
        match self.0.get(name) {
            Some(MemEntry::Floats(_, data)) => {
                let mut bytes = Vec::with_capacity(data.len() * 4);
                for &v in data {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
                Ok(bytes)
            }
            Some(MemEntry::Packed(_, _, b)) => Ok(b.clone()),
            None => Err(CkptError::Missing(name.to_string())),
        }
    }
}

fn tiny_tokenizer() -> Hf {
    let raw = serde_json::json!({
        "version": "1.0",
        "model": {
            "type": "WordLevel",
            "vocab": {
                "<unk>": 0,
                "\n": 1,
                "hello": 2,
                "world": 3
            },
            "unk_token": "<unk>"
        },
        "pre_tokenizer": { "type": "WhitespaceSplit" }
    })
    .to_string();
    Hf::from_json(raw.as_bytes()).unwrap()
}

fn synthetic_offer(cfg: &Config) -> MemOffer {
    let mut offer = MemOffer(BTreeMap::new());
    let h = cfg.talker.stack.hidden as usize;
    let th = cfg.talker.text_hidden as usize;
    offer.insert(
        "talker.model.text_embedding.weight",
        vec![cfg.talker.text_vocab as usize, th],
        0.02,
    );
    offer.insert(
        "talker.model.codec_embedding.weight",
        vec![cfg.talker.stack.vocab as usize, h],
        0.01,
    );
    offer.insert(
        "talker.text_projection.linear_fc1.weight",
        vec![h, th],
        0.01,
    );
    offer.insert("talker.text_projection.linear_fc1.bias", vec![h], 0.0);
    offer.insert("talker.text_projection.linear_fc2.weight", vec![h, h], 0.01);
    offer.insert("talker.text_projection.linear_fc2.bias", vec![h], 0.0);
    for g in 0..cfg.code_predictor.groups as usize {
        offer.insert(
            format!("talker.code_predictor.model.codec_embedding.{g}.weight"),
            vec![cfg.code_predictor.vocab as usize, h],
            0.01,
        );
        offer.insert(
            format!("talker.code_predictor.lm_head.{g}.weight"),
            vec![
                cfg.code_predictor.vocab as usize,
                cfg.code_predictor.hidden as usize,
            ],
            0.01,
        );
    }

    let tg = talker_stepper(&cfg.talker);
    let tr = talker_rules(cfg.talker.stack.layers);
    insert_graph(&mut offer, &tg, &tr);

    let cg = code_predictor_stepper(&cfg.code_predictor, 2, cfg.code_predictor.max_steps());
    let cr = code_predictor_rules(&cfg.code_predictor);
    insert_graph(&mut offer, &cg, &cr);
    offer
}

fn insert_graph(offer: &mut MemOffer, g: &tessera_engine::Graph, rules: &[(String, String)]) {
    for w in &g.weights {
        let dotted = PathSeg::dotted(&w.path);
        if dotted.starts_with("lm_heads.") || dotted.starts_with("cp_embs.") {
            continue;
        }
        let shape: Vec<usize> =
            w.ty.shape
                .0
                .iter()
                .map(|d| d.value(&g.dims, &|_| None).unwrap() as usize)
                .collect();
        let target = rules
            .iter()
            .find(|(k, _)| k == &dotted)
            .map(|(_, v)| v.as_str())
            .unwrap_or(&dotted);
        let name = if target.ends_with(".bias") {
            target.to_string()
        } else {
            format!("{target}.weight")
        };
        offer.insert(name, shape, 0.01);
    }
}

#[test]
fn runner_steps() {
    let cfg = Config::small();
    let offer = synthetic_offer(&cfg);
    let tok = tiny_tokenizer();
    let mut runner =
        Qwen3TtsRunner::from_parts(cfg.clone(), tok, &offer, 2, 32, &Settings::default()).unwrap();
    let meta: Qwen3TtsMeta = runner.meta().clone();
    assert_eq!(meta.num_code_groups, cfg.talker.num_code_groups as usize);
    assert_eq!(meta.sample_rate, 24_000);
    assert!(!runner.tokenizer().encode("hello").unwrap().is_empty());

    let spk = vec![0.05f32; cfg.talker.stack.hidden as usize];
    let p_xvec: PromptInputs = runner
        .build_prompt(
            "hello world",
            Some("english"),
            &VoicePrompt {
                speaker_embed: Some(&spk),
                ..Default::default()
            },
        )
        .unwrap();
    let p_icl = runner
        .build_prompt_ids(
            &[2, 3],
            Some("auto"),
            &VoicePrompt {
                speaker_embed: Some(&spk),
                ref_text_ids: Some(&[2]),
                ref_codes: Some(&[1, 2, 3, 4, 5, 6, 7, 8]),
                non_streaming_mode: true,
            },
        )
        .unwrap();
    assert!(p_xvec.prefill_len > 0 && p_icl.prefill_len > p_xvec.prefill_len);

    // Batched 2-slot step check.
    let mut samp = Q3Sampling::greedy(3);
    samp.min_new_tokens = 2;
    runner.prefill_slot(0, p_xvec.clone(), samp).unwrap();
    runner.prefill_slot(1, p_xvec.clone(), samp).unwrap();
    assert!(runner.slot_logits(0).is_some());
    let batch = runner.step_active(&[0, 1]).unwrap();
    assert_eq!(batch.len(), 2);
    runner.deactivate_slot(0);
    runner.deactivate_slot(1);

    let frames = runner.generate(0, p_xvec, samp).unwrap();
    assert!(!frames.is_empty() && frames.len() <= 3);
    assert_eq!(frames[0].len(), meta.num_code_groups);

    // Sampling helpers check.
    let mut rng = Rng::new(7);
    let logits = vec![0.1, 2.0, 1.5, 5.0];
    let pick = sample_talker(
        &logits,
        &[1],
        (2, 4),
        3,
        0,
        &Q3Sampling::greedy(4),
        &mut rng,
    );
    assert_eq!(pick, 1);
    let sub = sample_codebook(&logits, &Q3Sampling::default(), &mut rng);
    assert!((sub as usize) < logits.len());
    let sr_greedy = codebook_sample_row(&Q3Sampling::greedy(4), &mut rng);
    assert_eq!(sr_greedy.temp, 0.0);
    let sr_stoch = codebook_sample_row(&Q3Sampling::default(), &mut rng);
    assert!(sr_stoch.temp > 0.0 && sr_stoch.top_k == 50);

    let _ = (
        Qwen3TtsRunner::open,
        Qwen3TtsRunner::open_with,
        parse_config,
    );
}

fn trellis_rot_bytes(k: usize, n: usize, k2: usize) -> Vec<u8> {
    let codes = vec![0x5Au8; n * k * k2 / 16];
    let mut bytes = trellis::packed(k, n, 0, &codes);
    bytes.extend((0..k + n).flat_map(|_| F16::from(0.5f32).0.to_le_bytes()));
    bytes
}

#[test]
fn runner_exlr8_trellis_steps() {
    let mut cfg = Config::small();
    cfg.talker.stack = Stack::sized([64, 128, 1, 2, 64, 128], 1, 32);
    cfg.talker.text_hidden = 128;
    cfg.code_predictor.hidden = 128;
    cfg.code_predictor.talker_hidden = 128;
    cfg.code_predictor.intermediate = 128;
    cfg.code_predictor.layers = 1;
    cfg.code_predictor.heads = 2;
    cfg.code_predictor.head_dim = 64;
    cfg.speaker_enc_dim = 128;
    let k4 = named("trellis_k4_mul1_rot").unwrap();
    let k3 = named("trellis_k3_mul1_rot").unwrap();
    let mut offer = synthetic_offer(&cfg);
    for (proj, form, k2) in [
        ("self_attn.q_proj", k4, 8usize),
        ("self_attn.k_proj", k4, 8),
        ("self_attn.v_proj", k4, 8),
        ("self_attn.o_proj", k4, 8),
        ("mlp.gate_proj", k3, 6),
        ("mlp.up_proj", k3, 6),
        ("mlp.down_proj", k3, 6),
    ] {
        let name = format!("talker.model.layers.0.{proj}.weight");
        offer.insert_packed(name, vec![128, 128], form, trellis_rot_bytes(128, 128, k2));
    }
    let mut runner =
        Qwen3TtsRunner::from_parts(cfg, tiny_tokenizer(), &offer, 1, 32, &Settings::default())
            .unwrap();
    let prompt = runner
        .build_prompt("hello", Some("english"), &VoicePrompt::default())
        .unwrap();
    let frames = runner.generate(0, prompt, Q3Sampling::greedy(2)).unwrap();
    assert!(!frames.is_empty() && frames.len() <= 2);
    assert_eq!(frames[0].len(), 4);
}

#[test]
fn runner_sizing_proj() {
    let cfg = Config::small();
    assert!(cfg.code_predictor.needs_proj());
    let offer = synthetic_offer(&cfg);
    let guard = tessera_engine::sizer::sizing();
    let _runner =
        Qwen3TtsRunner::from_parts(cfg, tiny_tokenizer(), &offer, 2, 32, &Settings::default())
            .unwrap();
    let sized = guard.sized();
    assert!(sized.weights > 0 && sized.largest > 0);
}

struct AlignOffer;

impl Offer for AlignOffer {
    fn slices(&self) -> Vec<Slice> {
        vec![
            Slice {
                name: "talker.code_predictor.model.codec_embedding.0.weight".into(),
                shape: vec![8, 16],
                stored: Stored::F32,
            },
            Slice {
                name: "other.weight".into(),
                shape: vec![8, 16],
                stored: Stored::F32,
            },
        ]
    }
    fn input_scale(&self, name: &str) -> Option<f32> {
        match name {
            "talker.code_predictor.model.codec_embedding.0.weight" => Some(0.25),
            "other.weight" => Some(0.5),
            _ => None,
        }
    }
    fn share_align(&self, _name: &str) -> Option<[usize; 2]> {
        Some([64, 128])
    }
    fn floats(&self, name: &str) -> Result<Vec<f32>, CkptError> {
        Err(CkptError::Missing(name.into()))
    }
    fn packed(&self, name: &str) -> Result<Vec<u8>, CkptError> {
        Err(CkptError::Missing(name.into()))
    }
}

#[test]
fn cp_align_overrides() {
    let inner = AlignOffer;
    let o = CpShapeOffer::new(&inner, 2, 32);
    let shaped = "talker.code_predictor.model.codec_embedding.0.weight";
    assert_eq!(o.share_align(shaped), None);
    assert_eq!(o.share_align("other.weight"), Some([64, 128]));
    assert_eq!(o.input_scale(shaped), None);
    assert_eq!(o.input_scale("other.weight"), Some(0.5));
    assert_eq!(o.input_scale("missing"), None);
}
