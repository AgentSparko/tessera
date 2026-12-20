//! Offer input scales flow into NVFP4 a4 lowering.

use std::path::Path;
use tessera_bundle::Overrides;
use tessera_engine::storage::Form;
use tessera_engine::{Bf16, block, draft_recipe, lower_recipe};
use tessera_graph::DimName::{Context, Seqs};
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Arg, Compute, Device, Knobs, Pins, Platform, Recipe, lower};
use tessera_testkit::Scratch;

fn write_st(dir: &Path, tensors: &[(String, &str, Vec<usize>, Vec<u8>)]) {
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for (name, dtype, shape, raw) in tensors {
        let from = data.len();
        data.extend_from_slice(raw);
        header.insert(
            name.clone(),
            serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [from, data.len()]}),
        );
    }
    let text = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
    let mut bytes = (text.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(&text);
    bytes.extend_from_slice(&data);
    std::fs::write(dir.join("model.safetensors"), bytes).unwrap();
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|v| Bf16::from(*v).0.to_le_bytes())
        .collect()
}

fn nvfp4_parts(vals: &[f32]) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let packed = block::NVFP4.pack(vals);
    let (mut scales, mut codes) = (Vec::new(), Vec::new());
    for group in packed[4..].as_chunks::<9>().0 {
        scales.extend_from_slice(&group[..1]);
        codes.extend_from_slice(&group[1..]);
    }
    (packed[..4].to_vec(), scales, codes)
}

fn stage(name: &str, calibrated: bool) -> Scratch {
    let dir = Scratch::new(name);
    let cfg = r#"{"architectures":["NemotronHForCausalLM"],"model_type":"nemotron_h","vocab_size":16,"hidden_size":64,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":32,"intermediate_size":64,"tie_word_embeddings":true,"hybrid_override_pattern":"-","rms_norm_eps":1e-5}"#;
    std::fs::write(dir.join("config.json"), cfg).unwrap();
    let algo = if calibrated { "NVFP4" } else { "W4A16_NVFP4" };
    let quant = format!(r#"{{"quantization":{{"quant_algo":"{algo}"}}}}"#);
    std::fs::write(dir.join("hf_quant_config.json"), quant).unwrap();
    let (h, v, ffn) = (64usize, 16usize, 64usize);
    let vals: Vec<f32> = (0..ffn * h)
        .map(|i| ((i * 7 % 101) as f32 - 50.0) / 100.0)
        .collect();
    let (head, scales, codes) = nvfp4_parts(&vals);
    let up = "backbone.layers.0.mixer.up_proj";
    let ws = format!("{up}.weight_scale");
    let mut tensors: Vec<(String, &str, Vec<usize>, Vec<u8>)> = vec![
        (
            "backbone.embeddings.weight".into(),
            "BF16",
            vec![v, h],
            bf16_bytes(&vec![0.02; v * h]),
        ),
        (
            "backbone.norm_f.weight".into(),
            "BF16",
            vec![h],
            bf16_bytes(&vec![1.0; h]),
        ),
        (
            "backbone.layers.0.norm.weight".into(),
            "BF16",
            vec![h],
            bf16_bytes(&vec![1.0; h]),
        ),
        (
            "backbone.layers.0.mixer.down_proj.weight".into(),
            "BF16",
            vec![h, ffn],
            bf16_bytes(&vec![0.02; h * ffn]),
        ),
        (format!("{up}.weight"), "U8", vec![ffn, h / 2], codes),
        (ws, "F8_E4M3", vec![ffn, h / 16], scales),
        (format!("{up}.weight_scale_2"), "F32", vec![1], head),
    ];
    if calibrated {
        let is = format!("{up}.input_scale");
        tensors.push((is, "F32", vec![1], f32_bytes(&[0.25])));
    }
    write_st(&dir, &tensors);
    dir
}

fn lower_checkpoint(calibrated: bool) -> (Pins, tessera_lower::Plan) {
    let name = if calibrated {
        "offer_scale_cal"
    } else {
        "offer_scale_w4a16"
    };
    let dir = stage(name, calibrated);
    let (g, _weights, pins) =
        tessera_bundle::forward(&dir, [1, 16], &Overrides::default()).unwrap();
    let recipe = lower_recipe(
        None,
        Some(pins.clone()),
        None,
        None,
        None,
        false,
        &[],
        Knobs::default(),
    );
    let mut dev = Device::default()
        .on(Platform::preset("cuda", "sm_121").unwrap())
        .pinned(recipe.pins)
        .favoring("cuda_nvfp4_mm")
        .with_compute(Compute::Bf16);
    dev.knobs.parse("nvfp4:a4=1").unwrap();
    let plan = lower(&g, 0, &[(Seqs, 1), (Context, 16)], &dev).unwrap();
    (pins, plan)
}

#[test]
fn scaled_lowering() {
    let (pins, plan) = lower_checkpoint(true);
    assert_eq!(pins.input_scales.get("layers.0.mlp.up"), Some(&0.25));
    let step = |n: &str| plan.steps.iter().find(|s| s.kernel.name() == n).expect(n);
    let pack = step("cuda_nvfp4_pack");
    let scale = pack.launches()[0].args.last().and_then(Arg::f32);
    assert_eq!(scale, Some(0.25));
    assert_eq!(
        step("cuda_nvfp4_mm").kernel.source().entry(),
        "tessera_nvfp4_a4"
    );
    let (pins, plan) = lower_checkpoint(false);
    assert!(pins.input_scales.is_empty());
    let step = |n: &str| plan.steps.iter().find(|s| s.kernel.name() == n);
    assert!(step("cuda_nvfp4_pack").is_none());
    assert_ne!(
        step("cuda_nvfp4_mm").unwrap().kernel.source().entry(),
        "tessera_nvfp4_a4"
    );
}

#[test]
fn recipes_keep_scales() {
    use std::sync::Arc;
    let mut pins = Pins::all(BF16_FORM);
    Arc::make_mut(&mut pins.input_scales).insert("w".into(), 0.25);
    let lo = |b: &Recipe| {
        let p = Some(pins.clone());
        lower_recipe(Some(b), p, None, None, None, false, &[], Knobs::default())
    };
    let branches = [Pins::all(BF16_FORM), Pins::default().pin("x", BF16_FORM)];
    for p in branches {
        let mut base = Recipe {
            pins: p,
            ..Recipe::default()
        };
        let d = draft_recipe(base.clone(), pins.clone(), None, &[], Knobs::default());
        assert_eq!(d.pins.input_scales.get("w"), Some(&0.25));
        assert_eq!(lo(&base).pins.input_scales.get("w"), Some(&0.25));
        Arc::make_mut(&mut base.pins.input_scales).insert("w".into(), 0.9);
        let d = draft_recipe(base.clone(), pins.clone(), None, &[], Knobs::default());
        assert_eq!(d.pins.input_scales.get("w"), Some(&0.9));
        assert_eq!(lo(&base).pins.input_scales.get("w"), Some(&0.9));
    }
}
