use super::ernie55::{ErnieOffer, mlp_shared_layers, parse_config, rules_with};
use std::collections::{HashMap, HashSet};
use tessera_bundle_core::arch::spot;
use tessera_bundle_core::testing::{FloatOffer, ScaledOffer, slice};
use tessera_checkpoint::{Offer, Stored};
use tessera_engine::PathSeg;
use tessera_engine::ernie55::{Config, Mixing, Moe, RotatedMoe, stepper};

const SAMPLE_CFG: &str = r#"{
  "architectures": ["Ernie5_5_MoeForCausalLM"], "model_type": "ernie5_5_moe",
  "vocab_size": 201216, "hidden_size": 4096, "num_hidden_layers": 43, "num_nextn_predict_layers": 1,
  "num_attention_heads": 64, "head_dim": 512, "v_head_dim": 512, "kv_lora_rank": 512,
  "routed_scaling_factor": 3.0, "intermediate_size": 14336, "moe_intermediate_size": 2048,
  "first_k_dense_replace": 1, "n_shared_experts": 1, "moe_latent_size": 2048, "n_routed_experts": 512,
  "num_experts_per_tok": 10, "qk_nope_head_dim": 448, "qk_rope_head_dim": 64, "q_lora_rank": 1024,
  "o_groups": 8, "o_lora_rank": 1024, "sliding_window": 128, "compress_rope_theta": 160000.0,
  "hca_rope_type": "yarn",
  "rope_scaling": {"beta_fast": 32, "beta_slow": 1, "factor": 16, "original_max_position_embeddings": 65536, "type": "yarn"},
  "hybrid_mla_num_attention_heads": 64, "hybrid_mla_q_lora_rank": 1024, "hybrid_mla_kv_lora_rank": 512,
  "hybrid_mla_qk_nope_head_dim": 192, "hybrid_mla_v_head_dim": 256, "rope_theta": 8000000.0,
  "index_n_heads": 64, "index_head_dim": 128, "index_topk": 2048, "hc_mult": 4, "hc_eps": 1e-6,
  "hc_sinkhorn_iters": 20, "activation_situ_beta": 4.0, "activation_situ_linear_beta": 25.0,
  "multimax": "lm_head", "rms_norm_eps": 1e-6,
  "compress_ratios": [
    128,128,128,128,128,128,128,-2, 128,128,128,128,128,128,-2, 128,128,128,128,128,128,-2,
    128,128,128,128,128,128,-2, 128,128,128,128,128,128,-2, 128,128,128,128,128,128,-2, -2
  ]
}"#;
#[test]
fn spot_and_parse() {
    assert_eq!(spot(SAMPLE_CFG).unwrap().name, "ernie55");
    let (got, want) = (
        parse_config(SAMPLE_CFG, [2, 512]).unwrap(),
        Config::ernie55_flash(2, 512),
    );
    assert_eq!(
        (got.compress_ratio, got.hca_yarn, got.multimax),
        (128, want.hca_yarn, true)
    );
    assert_eq!(got.layers, want.layers);
    assert_eq!(
        (got.stack.vocab, got.stack.hidden, got.stack.layers),
        (want.stack.vocab, want.stack.hidden, want.stack.layers)
    );
    assert_eq!(
        (got.layers[0], got.layers[7], got.layers[42]),
        (Mixing::Hca, Mixing::Mla, Mixing::Mla)
    );
}
#[test]
fn rules_cover_graphs() {
    let c = Config::ernie55_small();
    for (rot, g) in [
        (false, stepper::<Moe>(&c)),
        (true, stepper::<RotatedMoe>(&c)),
    ] {
        let mut exp: Vec<String> = g.weights.iter().map(|w| PathSeg::dotted(&w.path)).collect();
        let mut got: Vec<String> = rules_with(&c, rot, &HashSet::new())
            .into_iter()
            .map(|(k, _)| k)
            .collect();
        exp.sort();
        got.sort();
        assert_eq!(got, exp, "rotated={rot}");
    }
    let ex = rules_with(&c, true, &HashSet::from([1usize]));
    assert!(ex.iter().any(|(k, v)| k == "layers.1.moe.shared.gate"
        && v == "model.layers.1.mlp.shared_experts.gate_proj"));
}
#[test]
fn transposes_mhc_projections() {
    let name = "model.mhc_contract.hc_head_fn";
    let data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let mock = FloatOffer {
        slices: vec![slice(name, [3, 2], Stored::F32)],
        floats: HashMap::from([(name.into(), data)]),
    };
    let offer = ErnieOffer::with_rope(Box::new(mock), &Config::ernie55_small());
    let listed = offer.slices().into_iter().find(|s| s.name == name);
    assert_eq!(listed.unwrap().shape, vec![2, 3]);
    let to_f32 = |b: Vec<u8>| -> Vec<f32> {
        b.as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect::<Vec<_>>()
    };
    let want = vec![1.0, 3.0, 5.0, 2.0, 4.0, 6.0];
    assert_eq!(offer.floats(name).unwrap(), want);
    assert_eq!(to_f32(offer.packed(name).unwrap()), want);
    assert_eq!(to_f32(offer.packed_rows(name, (0, 1)).unwrap()), want[..3]);
    assert_eq!(to_f32(offer.packed_rows(name, (1, 1)).unwrap()), want[3..]);
    assert!(offer.packed_rows(name, (1, 2)).is_err());
    assert_eq!(to_f32(offer.packed_axis(name, 1, (0, 1)).unwrap()), want);
    assert_eq!(
        to_f32(offer.packed_axes(name, (0, 1), (1, 0, 1)).unwrap()),
        want
    );
    assert_eq!(to_f32(offer.packed_share(name, (0, 1)).unwrap()), want);
    let (cos, sin) = (
        offer.floats("__ernie55.hca_cos").unwrap(),
        offer.floats("__ernie55.hca_sin").unwrap(),
    );
    assert_eq!((cos.len(), sin.len(), cos[0], sin[0]), (128, 128, 1.0, 0.0));
    assert_eq!(
        to_f32(offer.packed_rows("__ernie55.hca_cos", (1, 1)).unwrap()),
        cos[8..16]
    );
    assert!(offer.packed_rows("__ernie55.hca_cos", (15, 2)).is_err());
    assert_eq!(mlp_shared_layers(&offer.slices()), HashSet::new());
    let (c, oth) = ("__ernie55.hca_cos", "other.weight");
    let sl = |n: &str| slice(n, [3, 2], Stored::F32);
    let sc = [(name, 0.9), (c, 0.8), (oth, 0.5)];
    let v = vec![sl(name), sl(oth)];
    let e = ScaledOffer::named(v, &sc);
    let o = ErnieOffer::with_rope(Box::new(e), &Config::ernie55_small());
    let g = |n: &str| o.input_scale(n);
    assert_eq!([g(name), g(c), g("missing")], [None; 3]);
    assert_eq!(g(oth), Some(0.5));
}
