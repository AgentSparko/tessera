//! A diffusers directory under the published tensor names loads whole.

use tessera_bundle_core::Overrides;
use tessera_bundle_core::parts::{Spec, open_with};
use tessera_bundle_core::testing::St;
use tessera_testkit::Scratch;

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
