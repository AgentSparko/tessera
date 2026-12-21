use super::{ErgoOffer, host_embed, parse_config, ple, rules};
use std::collections::HashMap;
use tessera_bundle_core::arch::Ask;
use tessera_bundle_core::names::has_rotated_experts;
use tessera_bundle_core::names::resolve;
use tessera_bundle_core::testing::{St, shape_of, slice as sl};
use tessera_bundle_core::{Overrides, Weights};
use tessera_checkpoint::{Error as CpError, Offer, Slice, Stored};
use tessera_engine::PleStore;
use tessera_engine::ergo::{Config, program, program_rotated, stepper, stepper_rotated};
use tessera_engine::storage::Form;
use tessera_engine::trellis::{self, Codebook};
use tessera_engine::{PathSeg, block};

struct MemOffer {
    slices: Vec<Slice>,
    floats: HashMap<String, Vec<f32>>,
    packed: HashMap<String, Vec<u8>>,
}

impl Offer for MemOffer {
    fn slices(&self) -> Vec<Slice> {
        self.slices.clone()
    }
    fn input_scale(&self, n: &str) -> Option<f32> {
        let k = ["wqkv", "wo.", "gate"].iter().position(|s| n.contains(s))?;
        Some([0.25, 0.5, 0.75][k])
    }
    fn floats(&self, name: &str) -> Result<Vec<f32>, CpError> {
        self.floats
            .get(name)
            .cloned()
            .ok_or_else(|| CpError::Missing(name.into()))
    }
    fn packed(&self, name: &str) -> Result<Vec<u8>, CpError> {
        self.packed
            .get(name)
            .cloned()
            .ok_or_else(|| CpError::Missing(name.into()))
    }
}
fn mock_official(c: &Config, expert_stored: Stored) -> MemOffer {
    let [v, h, q, kv] = [
        c.stack.vocab,
        c.stack.hidden,
        c.stack.heads * c.stack.head_dim,
        c.kv_heads * c.stack.head_dim,
    ]
    .map(|x| x as usize);
    let [hd, df, sf, ef, e] = [
        c.stack.head_dim,
        c.dense_ffn,
        c.shared_ffn,
        c.stack.ffn,
        c.experts,
    ]
    .map(|x| x as usize);
    let mut slices = vec![
        sl("tok_embeddings.weight", vec![v, h], Stored::F32),
        sl("norm.weight", vec![h], Stored::F32),
        sl("output.weight", vec![v, h], Stored::BF16),
    ];
    let (mut floats, mut packed) = (HashMap::new(), HashMap::new());
    let mut put = |k: String, n: usize| {
        let vals: Vec<f32> = (0..n).map(|i| i as f32).collect();
        packed.insert(k.clone(), tessera_engine::storage::Bf16.pack(&vals));
        floats.insert(k, vals);
    };
    for l in 0..c.stack.layers as usize {
        let p = format!("layers.{l}");
        let wqkv = format!("{p}.attention.wqkv.weight");
        if l == 0 {
            put(wqkv.clone(), (q + 2 * kv) * h);
        }
        for (tail, sh, st) in [
            ("attention_norm.weight", vec![h], Stored::F32),
            ("attention.wqkv.weight", vec![q + 2 * kv, h], Stored::BF16),
            ("attention.q_norm.weight", vec![hd], Stored::F32),
            ("attention.k_norm.weight", vec![hd], Stored::F32),
            ("attention.wo.weight", vec![h, q], Stored::BF16),
            ("post_attention_norm.weight", vec![h], Stored::F32),
            ("post_attention_residual.scale", vec![h], Stored::F32),
            ("ffn_norm.weight", vec![h], Stored::F32),
            ("post_ffn_norm.weight", vec![h], Stored::F32),
            ("post_ffn_residual.scale", vec![h], Stored::F32),
        ] {
            slices.push(sl(format!("{p}.{tail}"), sh, st));
        }
        if (l as u64) < c.dense_layers {
            slices.push(sl(
                format!("{p}.feed_forward.up.weight"),
                vec![df, h],
                Stored::BF16,
            ));
            slices.push(sl(
                format!("{p}.feed_forward.down.weight"),
                vec![h, df],
                Stored::BF16,
            ));
            continue;
        }
        let quant = !matches!(expert_stored.name(), "bf16" | "f32" | "f16");
        let (us, ds) = if quant {
            (vec![e, ef, h], vec![e, h, ef])
        } else {
            (vec![e, h, ef], vec![e, ef, h])
        };
        if l == 1 {
            put(format!("{p}.feed_forward.gate_kernel"), h * e);
            if !quant {
                put(format!("{p}.feed_forward.up_proj.weight"), e * h * ef);
            }
        }
        for (tail, sh, st) in [
            ("feed_forward.gate_kernel", vec![h, e], Stored::BF16),
            ("feed_forward.router_bias", vec![e], Stored::F32),
            ("feed_forward.up_proj.weight", us, expert_stored),
            ("feed_forward.down_proj.weight", ds, expert_stored),
            (
                "feed_forward.expert_output_norm.scale",
                vec![e, h],
                Stored::F32,
            ),
            ("feed_forward.shared_up_proj", vec![h, sf], Stored::BF16),
            ("feed_forward.shared_down_proj", vec![sf, h], Stored::BF16),
            (
                "feed_forward.shared_expert_output_norm.scale",
                vec![h],
                Stored::F32,
            ),
        ] {
            slices.push(sl(format!("{p}.{tail}"), sh, st));
        }
    }
    MemOffer {
        slices,
        floats,
        packed,
    }
}
fn mock_exlr8(c: &Config, hf: bool) -> MemOffer {
    let g = program_rotated(c);
    let prefix = if hf { "model.layers." } else { "layers." };
    let mut seed = vec![
        sl(
            format!("{prefix}1.mlp.experts.signs_in"),
            vec![128],
            Stored::F32,
        ),
        sl(
            format!("{prefix}1.mlp.shared_experts.up_proj.weight"),
            vec![128, 128],
            Stored::F32,
        ),
    ];
    if hf {
        seed.push(sl("model.embed_tokens.weight", vec![1, 1], Stored::F32));
    }
    let r = rules(c, &seed);
    let routed = Stored::Form(trellis::form_for_half(6, Codebook::Mul1).unwrap());
    let shared = Stored::Form(trellis::turned_for_half(8, Codebook::Mul1).unwrap());
    let bare = [
        ".scale",
        "bias",
        "gate_kernel",
        "residual_gate",
        "signs_in",
        "signs_out",
        ".su",
        ".sv",
    ];
    let mut slices = Vec::new();
    for w in &g.weights {
        let dot = PathSeg::dotted(&w.path);
        let stem = &r.iter().find(|(k, _)| *k == dot).unwrap().1;
        let mut sh = shape_of(&g, &w.ty.shape);
        let (st, name) = if stem.ends_with(".mlp.experts.up") || stem.ends_with(".mlp.experts.down")
        {
            (routed, format!("{stem}.weight"))
        } else if stem.contains(".mlp.shared_experts.") && stem.ends_with("_proj") {
            (shared, format!("{stem}.weight"))
        } else if bare.iter().any(|b| stem.ends_with(b)) {
            if stem.ends_with(".gate_kernel") {
                sh.swap(0, 1);
            }
            (Stored::BF16, stem.clone())
        } else {
            (Stored::BF16, format!("{stem}.weight"))
        };
        slices.push(sl(name, sh, st));
    }
    MemOffer {
        slices,
        floats: HashMap::new(),
        packed: HashMap::new(),
    }
}
#[test]
fn release_config_parses() {
    let json = r#"{"architectures":["ErgoForCausalLM"],"first_dense_intermediate_size":32768,"global_attention_every_n_layers":4,"global_attention_scale":null,"head_dim":128,"hidden_size":8192,"intermediate_size":4096,"local_attention_window":512,"model_type":"ergo","moe_expert_output_rms_norm":true,"moe_intermediate_size":4096,"moe_latent_size":0,"moe_load_balance_strategy":"deepseek","moe_routed_scaling_factor":2.8284271247461903,"moe_routing_method":"sigmoid_topk","num_attention_heads":64,"num_dense_blocks":1,"num_experts":256,"num_experts_per_tok":8,"num_hidden_layers":64,"num_key_value_heads":8,"rms_norm_eps":1e-12,"rope_theta":1000000.0,"shared_intermediate_size":8192,"tie_word_embeddings":false,"vocab_size":262144}"#;
    let c = parse_config(json, [1, 1024]).unwrap();
    assert_eq!((c.stack.layers, c.dense_layers, c.window), (64, 1, 512));
    assert_eq!(c.full_layers.iter().filter(|&&f| f).count(), 16);
    assert!(c.full_layers[3] && !c.full_layers[0] && c.full_layers[63]);
}
#[test]
fn offer_resolves_transforms() {
    let mut c = Config::ergo_small();
    c.stack.ffn = 32;
    for stored in [
        Stored::BF16,
        Stored::Form(&block::MXFP4),
        Stored::Form(&block::MXFP8),
    ] {
        let offer = ErgoOffer::new(Box::new(mock_official(&c, stored)), &c);
        let slices = offer.slices();
        let r = rules(&c, &slices);
        for g in [program(&c), stepper(&c)] {
            assert_eq!(resolve(&g, &slices, &[&r]).unwrap().len(), g.weights.len());
        }
        if stored == Stored::BF16 {
            let (h, e, ef) = (
                c.stack.hidden as usize,
                c.experts as usize,
                c.stack.ffn as usize,
            );
            assert_eq!(
                offer.floats("layers.0.attention.wq.weight").unwrap()[0],
                0.0
            );
            let k0 = (c.stack.heads * c.stack.head_dim * c.stack.hidden) as f32;
            assert_eq!(offer.floats("layers.0.attention.wk.weight").unwrap()[0], k0);
            assert_eq!(
                offer.floats("layers.1.feed_forward.gate_kernel").unwrap()[1],
                e as f32
            );
            assert_eq!(
                offer
                    .floats("layers.1.feed_forward.up_proj.weight")
                    .unwrap()[1],
                ef as f32
            );
            let row1 = offer
                .packed_rows("layers.1.feed_forward.up_proj.weight", (1, 1))
                .unwrap();
            assert_eq!(row1.len(), ef * h * 2);
            let g = |x: &str| offer.input_scale(&format!("layers.0.attention.{x}.weight"));
            assert_eq!(["wq", "wk", "wv"].map(g), [Some(0.25); 3]);
            assert_eq!(offer.input_scale("layers.1.feed_forward.gate_kernel"), None);
            assert_eq!(offer.input_scale("layers.1.attention.wo.weight"), Some(0.5));
        }
    }
    (c.stack.hidden, c.stack.ffn, c.shared_ffn) = (128, 128, 128);
    for hf in [false, true] {
        let offer = ErgoOffer::new(Box::new(mock_exlr8(&c, hf)), &c);
        let slices = offer.slices();
        assert!(has_rotated_experts(&slices));
        let r = rules(&c, &slices);
        for g in [program_rotated(&c), stepper_rotated(&c)] {
            assert_eq!(resolve(&g, &slices, &[&r]).unwrap().len(), g.weights.len());
        }
    }
}

#[test]
fn host_embed_table() {
    let dir = tessera_testkit::Scratch::new("ergo-ple");
    let vals: Vec<f32> = (0..32).map(|i| i as f32 * 0.25).collect();
    St::default()
        .f32("tok_embeddings.weight", &[4, 8], &vals)
        .write(&dir.join("model.safetensors"));
    let mut c = Config::ergo_small();
    (c.stack.vocab, c.stack.hidden) = (4, 8);
    let ple_cfg = host_embed(&dir, None, &[], &c).unwrap().unwrap();
    let row = PleStore::open(ple_cfg)
        .unwrap()
        .fill_tokens(&[2], 1)
        .unwrap();
    assert_eq!(row.floats().unwrap(), &vals[16..24]);
    let json = r#"{"hidden_size":8,"vocab_size":4,"num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":4,"local_attention_window":4,"tie_word_embeddings":false}"#;
    let (empty, mut ov) = (Weights::Held(Vec::new()), Overrides::default());
    let ask_ple = |o: &Overrides| ple(&Ask::plain(&dir, [1, 8], o, json), &empty).unwrap();
    assert!(ask_ple(&ov).is_some());
    ov.device_embed();
    assert!(ov.under("sub").uses_device_embed() && ask_ple(&ov).is_none());
    c.tied = true;
    assert!(host_embed(&dir, None, &[], &c).unwrap().is_none());
}
