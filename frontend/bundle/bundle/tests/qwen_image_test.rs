//! A diffusers directory under the published tensor names loads whole.

use tessera_bundle::family::qwen_image_vae::{config as vae_config, decoder as vae_decoder};
use tessera_bundle_core::Overrides;
use tessera_bundle_core::parts::{Spec, open_with};
use tessera_bundle_core::testing::St;
use tessera_engine::qwen_image::vae::program as vae_program;
use tessera_engine::vae::{TAPS, neighbours};
use tessera_engine::{Model, PathSeg, Pick, Recipe, Settings, Tensor};
use tessera_testkit::{Noise, Scratch, max_abs_diff, weights_with};

const CONFIG: &str = r#"{"_class_name": "QwenImage21Transformer2DModel",
  "attention_head_dim": 8, "axes_dims_rope": [2, 2, 4], "context_in_dim": 12,
  "in_channels": 64, "num_attention_heads": 2, "num_layers": 2, "out_channels": 64,
  "patch_size": 1, "mlp_ratio": 3, "eps": 1e-06, "causal_condition": true}"#;
const GLOBAL: [(&str, [usize; 2]); 7] = [
    ("img_in", [16, 64]),
    ("modulation.1", [64, 16]),
    ("norm_out.linear", [16, 16]),
    ("proj_out", [64, 16]),
    ("time_text_embed.timestep_embedder.linear_1", [16, 256]),
    ("time_text_embed.timestep_embedder.linear_2", [16, 16]),
    ("txt_in.in_layer", [16, 12]),
];
const BLOCK: [(&str, [usize; 2]); 7] = [
    ("attn.to_q", [16, 16]),
    ("attn.to_k", [16, 16]),
    ("attn.to_v", [16, 16]),
    ("attn.to_out.0", [16, 16]),
    ("img_mlp.proj", [48, 16]),
    ("img_mlp.gate_layer", [48, 16]),
    ("img_mlp.out", [16, 48]),
];

#[test]
fn loads_published_names() {
    let dir = Scratch::new("qwen-image-names");
    let part = dir.join("transformer");
    std::fs::create_dir_all(&part).unwrap();
    std::fs::write(part.join("config.json"), CONFIG).unwrap();
    std::fs::write(dir.join("model_index.json"), "{}").unwrap();
    let mut st = St::default();
    for (name, shape) in GLOBAL {
        st.zeros(&format!("{name}.weight"), "BF16", &shape);
    }
    st.zeros("txt_in.out_layer.weight", "BF16", &[16, 16]);
    st.zeros("txt_in.text_norm.weight", "BF16", &[12]);
    for layer in 0..2 {
        let at = format!("transformer_blocks.{layer}");
        for (name, shape) in BLOCK {
            st.zeros(&format!("{at}.{name}.weight"), "BF16", &shape);
        }
        for norm in ["norm_q", "norm_k"] {
            st.zeros(&format!("{at}.attn.{norm}.weight"), "BF16", &[8]);
        }
    }
    st.write(&part.join("diffusion_pytorch_model.safetensors"));
    assert!(
        tessera_bundle::architectures()
            .iter()
            .any(|a| a.name == "qwen_image")
    );
    let overrides = Overrides::default();
    let spec = Spec {
        overrides: &overrides,
        user: &[],
        manifest: None,
        module: None,
        size: &|_| None,
    };
    let opened = open_with(&dir, "transformer", &spec).unwrap();
    let (weights, _) = opened.weights(&opened.graph).unwrap();
    assert_eq!(weights.len(), opened.graph.weights.len());
}

const VAE_CONFIG: &str = r#"{"_class_name":"AutoencoderKLQwenImage21","attn_scales":[],"decoder_base_dim":2,"dim_mult":[1,2],"is_residual":true,"latents_mean":[0.1,-0.2],"latents_std":[0.9,1.1],"num_res_blocks":1,"out_channels":4,"patch_size":null,"temperal_downsample":[true],"z_dim":2}"#;

fn swap_2d(v: &[f32], [h, w, ch]: [usize; 3]) -> Vec<f32> {
    let mut out = vec![0.0; v.len()];
    for (r, c) in (0..h).flat_map(|r| (0..w).map(move |c| (r, c))) {
        out[(c * h + r) * ch..][..ch].copy_from_slice(&v[(r * w + c) * ch..][..ch]);
    }
    out
}

#[test]
fn rectangular_vae_decodes() {
    let (base, flipped) = (Scratch::new("qwen-vae-2x3"), Scratch::new("qwen-vae-3x2"));
    for root in [&base, &flipped] {
        std::fs::create_dir_all(root.join("vae")).unwrap();
        std::fs::write(root.join("vae/config.json"), VAE_CONFIG).unwrap();
    }
    let ov = Overrides::default();
    let graph = vae_program(&vae_config(&base, [2, 3], 1, &ov).unwrap());
    let (mut st, mut st_t, mut rng) = (St::default(), St::default(), Noise(31));
    let ws = weights_with(&graph, &mut rng, |w| {
        let g = PathSeg::dotted(&w.path).ends_with(".gamma");
        (if g { 1.0 } else { 0.0 }, 0.25)
    });
    for (meta, tensor) in graph.weights.iter().zip(&ws) {
        let n = PathSeg::dotted(&meta.path);
        if n == "mean" || n == "std" {
            continue;
        }
        let (d, v) = (&tensor.shape, tensor.floats().unwrap());
        let skip = ["post_quant", "shortcut", "attentions"];
        if d.len() == 2 && n.ends_with(".weight") && !skip.iter().any(|k| n.contains(k)) {
            let t: Vec<f32> = v.chunks(9).flat_map(|k| swap_2d(k, [3, 3, 1])).collect();
            st.f32(&n, &[d[0], d[1] / 9, 3, 3], v);
            st_t.f32(&n, &[d[0], d[1] / 9, 3, 3], &t);
        } else {
            st.f32(&n, d, v);
            st_t.f32(&n, d, v);
        }
    }
    st.write(&base.join("vae/diffusion_pytorch_model.safetensors"));
    st_t.write(&flipped.join("vae/diffusion_pytorch_model.safetensors"));
    let run_grid = |dir: &std::path::Path, grid: [usize; 2], tok: Vec<f32>| {
        let (g, ws, sides) = vae_decoder(dir, grid.map(|x| x as u64), &ov).unwrap();
        assert_eq!(sides[0], grid.map(|x| x as u64));
        let cpu = Settings {
            backend: Pick::Cpu,
            ..Default::default()
        };
        let mut model = Model::open(g, &Recipe::default(), &cpu).unwrap();
        model.load(&ws).unwrap();
        let mut ins = vec![Tensor::f32(vec![1, grid[0] * grid[1], 2], tok)];
        ins.extend(sides.into_iter().map(|[h, w]| {
            let [h, w] = [h as usize, w as usize];
            Tensor::u32(vec![h * w, TAPS as usize], neighbours([h, w]))
        }));
        model.run(&ins).unwrap()[0].floats().unwrap().to_vec()
    };
    let tok: Vec<f32> = (0..12).map(|_| rng.draw()).collect();
    let y1 = run_grid(&base, [2, 3], tok.clone());
    let y2 = run_grid(&flipped, [3, 2], swap_2d(&tok, [2, 3, 2]));
    let diff = max_abs_diff(&y2, &swap_2d(&y1, [4, 6, 4]));
    assert!(y1.len() == 96 && y2.len() == 96 && y1.iter().any(|v| v.abs() > 0.05) && diff < 1e-4);
}
