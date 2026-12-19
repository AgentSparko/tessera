use crate::family::qwen4_exp::{parse_config, ple, rules_for};
use std::collections::HashMap;
use tessera_bundle_core::arch::{Ask, spot};
use tessera_bundle_core::testing::{St, pin_form, shape_of};
use tessera_bundle_core::{Overrides, Stream, Weights};
use tessera_engine::PathSeg;
use tessera_engine::Weight;
use tessera_engine::qwen4_exp::{Moe, program as qwen4_program};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

/// A two-layer `qwen4_exp` config with PLE on the second layer.
const QWEN4_EXP: &str = r#"{
  "architectures": ["Qwen4ExpForConditionalGeneration"],
  "model_type": "qwen4_exp",
  "text_config": {
    "vocab_size": 16, "hidden_size": 16, "num_hidden_layers": 2,
    "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 8,
    "moe_intermediate_size": 8, "shared_expert_intermediate_size": 8,
    "layer_types": ["linear_attention", "full_attention"],
    "linear_num_key_heads": 2, "linear_num_value_heads": 4,
    "linear_key_head_dim": 4, "linear_value_head_dim": 4, "linear_conv_kernel_dim": 4,
    "partial_rotary_factor": 0.5,
    "rope_parameters": {"rope_theta": 10000, "partial_rotary_factor": 0.5},
    "rms_norm_eps": 1e-6, "hc_count": 4, "hc_lowrank": 8,
    "num_experts": 4, "num_experts_per_tok": 2,
    "ple_layer_ids": [2], "ple_embed_dim": 12, "ple_conv_kernel_size": 4,
    "ngram_size": 4, "heads_per_ngram": 2,
    "eos_token_id": 15, "hidden_act": "silu", "attention_bias": false,
    "output_gate_type": "sigmoid", "tie_word_embeddings": false
  }
}"#;

/// Integer tensors by name, and no weights.
struct Ints(HashMap<String, Vec<i64>>);

impl Stream for Ints {
    fn stream(
        &self,
        _: &dyn Fn(u32) -> Option<tessera_engine::WeightShare>,
        _: &mut dyn FnMut(u32, Weight) -> Result<()>,
    ) -> Result<()> {
        Ok(())
    }

    fn i64s(&self, name: &str) -> Result<Vec<i64>> {
        Ok(self.0.get(name).ok_or(name)?.clone())
    }
}

/// Writes a mixed NVFP4/MXFP8/BF16 `qwen4_exp` checkpoint with FP8 PLE.
fn write_nvfp4_qwen4(dir: &std::path::Path) {
    use tessera_engine::storage::Form;
    use tessera_engine::{Bf16, E4M3, block};

    let cfg = r#"{"model_type":"qwen4_exp","vocab_size":32,"hidden_size":32,"num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":16,"moe_intermediate_size":16,"shared_expert_intermediate_size":16,"num_experts":2,"num_experts_per_tok":1,"hc_count":4,"hc_lowrank":8,"linear_num_key_heads":2,"linear_num_value_heads":4,"linear_key_head_dim":8,"linear_value_head_dim":8,"linear_conv_kernel_dim":4,"layer_types":["linear_attention","full_attention"],"partial_rotary_factor":0.5,"rope_theta":10000.0,"rms_norm_eps":1e-6,"ple_layer_ids":[2],"ple_embed_dim":32,"ple_conv_kernel_size":4,"ngram_size":3,"heads_per_ngram":8,"eos_token_id":15,"tie_word_embeddings":false}"#;
    std::fs::write(dir.join("config.json"), cfg).unwrap();
    std::fs::write(
        dir.join("tokenizer.json"),
        r#"{"version":"1.0","model":{"type":"BPE","vocab":{"a":0,"b":1},"merges":[]}}"#,
    )
    .unwrap();
    std::fs::write(dir.join("tokenizer_config.json"), "{}").unwrap();
    let c = parse_config(cfg, [1, 8]).unwrap();
    let g = tessera_engine::qwen4_exp::stepper::<tessera_engine::qwen4_exp::Moe>(&c);
    let rules = rules_for(&c, false, "model.language_model", &Default::default());
    let mut st = St::default();
    let mut add = |k: String, dt: &str, sh: Vec<usize>, b: &[u8]| {
        st.raw(&k, dt, &sh, b);
    };
    let split_nvfp4 = |vals: &[f32]| {
        let p = block::NVFP4.pack(vals);
        let (mut s, mut q) = (Vec::new(), Vec::new());
        for blk in p[4..].as_chunks::<9>().0 {
            s.push(blk[0]);
            q.extend_from_slice(&blk[1..]);
        }
        (q, s, p[..4].to_vec())
    };
    let (mut qkv_buf, mut qkv_rows) = (Vec::new(), 0usize);
    let (mut conv_buf, mut conv_rows) = (Vec::new(), 0usize);
    for (idx, w) in g.weights.iter().enumerate() {
        let path = PathSeg::dotted(&w.path);
        let stem = rules.iter().find(|(p, _)| *p == path).unwrap().1.clone();
        let sh = shape_of(&g, &w.ty.shape);
        let len: usize = sh.iter().product();
        let vals: Vec<f32> = (0..len)
            .map(|i| (((i + idx) % 15) as f32 - 7.0) * 0.02)
            .collect();
        if stem.contains("layers.0.mlp.experts.{}.") {
            // Stacked 3D bare experts (fused gate_up_proj + bare down_proj).
            if stem.ends_with(".up_proj") {
                continue;
            }
            let is_gate = stem.ends_with(".gate_proj");
            let rows = if is_gate { sh[1] * 2 } else { sh[1] };
            let (mut all_q, mut all_s, mut all_h) = (Vec::new(), Vec::new(), Vec::new());
            for e in 0..sh[0] {
                let mut ev = vals[e * sh[1] * sh[2]..(e + 1) * sh[1] * sh[2]].to_vec();
                if is_gate {
                    ev.extend_from_slice(&vals[e * sh[1] * sh[2]..(e + 1) * sh[1] * sh[2]]);
                }
                let (q, s, h) = split_nvfp4(&ev);
                all_q.extend(q);
                all_s.extend(s);
                all_h.extend(h);
            }
            let base = stem
                .replace(".{}.gate_proj", ".gate_up_proj")
                .replace(".{}.down_proj", ".down_proj");
            add(base.clone(), "U8", vec![sh[0], rows, sh[2] / 2], &all_q);
            add(
                format!("{base}_scale"),
                "F8_E4M3",
                vec![sh[0], rows, sh[2] / 16],
                &all_s,
            );
            add(format!("{base}_scale_2"), "F32", vec![sh[0]], &all_h);
        } else if stem.contains(".mlp.experts.{}.") {
            for e in 0..sh[0] {
                let (q, s, h) = split_nvfp4(&vals[e * sh[1] * sh[2]..(e + 1) * sh[1] * sh[2]]);
                let k = stem.replace("{}", &e.to_string());
                add(format!("{k}.weight"), "U8", vec![sh[1], sh[2] / 2], &q);
                add(
                    format!("{k}.weight_scale"),
                    "F8_E4M3",
                    vec![sh[1], sh[2] / 16],
                    &s,
                );
                add(format!("{k}.weight_scale_2"), "F32", vec![], &h);
            }
        } else if stem.contains(".self_attn.") && sh.len() == 2 && sh[1].is_multiple_of(32) {
            let p = block::MXFP8.pack(&vals);
            let (mut s, mut q) = (Vec::new(), Vec::new());
            for blk in p.as_chunks::<33>().0 {
                s.push(blk[0]);
                q.extend_from_slice(&blk[1..]);
            }
            add(format!("{stem}.weight"), "F8_E4M3", sh.clone(), &q);
            add(
                format!("{stem}.weight_scale"),
                "U8",
                vec![sh[0], sh[1] / 32],
                &s,
            );
        } else {
            let b: Vec<u8> = vals
                .iter()
                .flat_map(|&v| Bf16::from(v).0.to_le_bytes())
                .collect();
            if stem.ends_with(".in_proj_q")
                || stem.ends_with(".in_proj_k")
                || stem.ends_with(".in_proj_v")
            {
                qkv_buf.extend_from_slice(&b);
                qkv_rows += sh[0];
                if stem.ends_with(".in_proj_v") {
                    let base = &stem[..stem.len() - 1];
                    add(
                        format!("{base}qkv.weight"),
                        "BF16",
                        vec![qkv_rows, sh[1]],
                        &qkv_buf,
                    );
                    qkv_buf.clear();
                    qkv_rows = 0;
                }
            } else if stem.ends_with(".conv1d_q")
                || stem.ends_with(".conv1d_k")
                || stem.ends_with(".conv1d_v")
            {
                conv_buf.extend_from_slice(&b);
                conv_rows += sh[0];
                if stem.ends_with(".conv1d_v") {
                    let base = &stem[..stem.len() - 2];
                    add(
                        format!("{base}.weight"),
                        "BF16",
                        vec![conv_rows, sh[1]],
                        &conv_buf,
                    );
                    conv_buf.clear();
                    conv_rows = 0;
                }
            } else {
                add(format!("{stem}.weight"), "BF16", sh, &b);
            }
        }
    }
    let pb = "model.language_model.layers.1.ple.ple_embedding";
    let ple_bytes: Vec<u8> = (0..256)
        .map(|i| E4M3::from((i % 9) as f32 * 0.1).0)
        .collect();
    add(
        format!("{pb}.ngram_embedding.weight"),
        "F8_E4M3",
        vec![128, 2],
        &ple_bytes,
    );
    add(
        format!("{pb}.ngram_embedding.weight_scale"),
        "BF16",
        vec![1],
        &Bf16::from(0.25).0.to_le_bytes(),
    );
    let i64b = |xs: &[i64]| xs.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>();
    add(
        format!("{pb}.layer_multipliers"),
        "I64",
        vec![3],
        &i64b(&[100003, 200003, 300007]),
    );
    let offs: Vec<i64> = (0..16).map(|h| h * 8).collect();
    add(
        format!("{pb}.ngram_heads_offsets"),
        "I64",
        vec![16],
        &i64b(&offs),
    );
    add(
        format!("{pb}.ngram_heads_vocab_sizes"),
        "I64",
        vec![16],
        &i64b(&[8; 16]),
    );
    st.write(&dir.join("model.safetensors"));
}

#[test]
fn nvfp4_qwen4_loads() {
    use tessera_engine::{Engine, Pick, PleStore, Recipe, Row, Settings};

    let dir = tessera_testkit::Scratch::new("qwen4-nvfp4");
    write_nvfp4_qwen4(&dir);
    let b = tessera_bundle_core::load(&dir, 1, 8).unwrap();
    let pins = b.pins.clone().unwrap();
    let pin = |n: &str| pin_form(&b.graph, &pins, n).unwrap();
    assert_eq!(
        (
            pin("layers.0.moe.gate"),
            pin("layers.1.moe.gate"),
            pin("layers.1.attn.q")
        ),
        ("nvfp4", "nvfp4", "mxfp8")
    );
    let ple_cfg = b.ple.unwrap();
    assert_eq!(
        ple_cfg.tables[0].format,
        tessera_engine::PleRowFormat::Fp8(0.25)
    );
    let recipe = Recipe {
        pins,
        ..Recipe::default()
    };
    let settings = Settings {
        backend: Pick::Cpu,
        ..Settings::default()
    };
    let mut eng = Engine::open(b.graph, 8, &recipe, &settings).unwrap();
    eng.set_ple(PleStore::open(ple_cfg).unwrap());
    b.weights.each(|at, w| eng.load_weight(at, w)).unwrap();
    let tok = Row {
        slot: 0,
        token: 1,
        position: 0,
    };
    assert!(eng.step(&[tok]).unwrap()[0] < 32);
}

const QWEN4_DENSE: &str = r#"{"architectures":["Qwen4ForCausalLM"],"model_type":"qwen4","vocab_size":64,"hidden_size":32,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"intermediate_size":64,"layer_types":["linear_attention","indexed_attention"],"linear_num_key_heads":2,"linear_num_value_heads":4,"linear_key_head_dim":8,"linear_value_head_dim":8,"linear_conv_kernel_dim":4,"rope_parameters":{"rope_theta":10000,"partial_rotary_factor":0.5},"rms_norm_eps":1e-6,"hc_count":4,"hc_lowrank":8,"indexer_n_heads":2,"indexer_kv_heads":1,"indexer_head_dim":16,"indexer_budget":4,"indexer_compress_ratio":2,"hidden_act":"silu","attention_bias":false,"output_gate_type":null,"tie_word_embeddings":false}"#;

const QWEN4_MOE: &str = r#"{"architectures":["Qwen4MoeForConditionalGeneration"],"model_type":"qwen4_moe","text_config":{"model_type":"qwen4_moe_text","vocab_size":64,"hidden_size":32,"num_hidden_layers":3,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"moe_intermediate_size":16,"num_experts":2,"num_experts_per_tok":1,"norm_topk_prob":false,"layer_types":["linear_attention","indexed_attention","linear_attention"],"linear_num_key_heads":2,"linear_num_value_heads":4,"linear_key_head_dim":8,"linear_value_head_dim":8,"linear_conv_kernel_dim":4,"rope_parameters":{"rope_theta":10000,"partial_rotary_factor":0.5},"rms_norm_eps":1e-6,"ple_layer_ids":[3,1,3],"eos_token_id":15,"hidden_act":"silu","attention_bias":false,"tie_word_embeddings":false}}"#;

#[test]
fn qwen4_moe_ple() {
    for probe in [
        r#"{"model_type":"qwen4_moe"}"#,
        r#"{"model_type":"qwen4_moe_text"}"#,
        r#"{"architectures":["Qwen4MoeForCausalLM"]}"#,
        r#"{"architectures":["Qwen4MoeForConditionalGeneration"]}"#,
    ] {
        assert_eq!(spot(probe).unwrap().name, "qwen4_exp");
    }
    let c = parse_config(QWEN4_MOE, [1, 16]).unwrap();
    let q = c.qsa.unwrap();
    assert!(!c.is_dense() && !c.norm_topk_prob && c.hc_rank == 320);
    assert_eq!(
        (q.heads, q.head_dim, q.budget, q.compress),
        (4, 256, 2048, 4)
    );
    let dense_qsa = parse_config(
        &QWEN4_DENSE.replace(r#""indexer_n_heads":2,"indexer_kv_heads":1,"indexer_head_dim":16,"indexer_budget":4,"indexer_compress_ratio":2,"#, ""),
        [1, 16],
    ).unwrap().qsa.unwrap();
    assert_eq!(
        (
            dense_qsa.heads,
            dense_qsa.head_dim,
            dense_qsa.budget,
            dense_qsa.compress
        ),
        (16, 256, 2048, 4)
    );
    assert!(parse_config(QWEN4_EXP, [1, 16]).unwrap().qsa.is_none());

    let p = c.ple.as_ref().unwrap();
    assert_eq!(
        (
            p.layers.as_slice(),
            p.window,
            p.dilation,
            p.heads,
            p.ngram_vocab_size_base,
            p.seed
        ),
        (&[0, 2][..], 4, 3, 16, 20_000_000, 1234)
    );
    assert!(parse_config(&QWEN4_MOE.replace("[3,1,3]", "[0]"), [1, 16]).is_err());
    assert!(parse_config(&QWEN4_MOE.replace("[3,1,3]", "[4]"), [1, 16]).is_err());

    let rules = rules_for(&c, false, "model.language_model", &Default::default());
    for layer in [0, 2] {
        assert!(
            rules
                .iter()
                .any(|(f, _)| f == &format!("layers.{layer}.ple.conv"))
        );
    }
    assert!(!rules.iter().any(|(f, _)| f.starts_with("layers.1.ple")));
    assert!(!qwen4_program::<Moe>(&c).weights.is_empty());

    let dir = tessera_testkit::Scratch::new("qwen4-moe-ple");
    std::fs::create_dir_all(dir.join("ple")).unwrap();
    for layer in [0, 2] {
        std::fs::write(dir.join(format!("ple/exlr8-ple-L{layer:03}.bin")), [0u8; 4]).unwrap();
    }
    let overrides = Overrides::default();
    let ask = Ask::plain(&dir, [1, 16], &overrides, QWEN4_MOE);
    let empty = Weights::Streamed(Box::new(Ints(HashMap::new())));
    let got = ple(&ask, &empty).unwrap().unwrap();
    assert!(got.stop_at_eos && got.tables.len() == 2 && got.row_dim == 2 && got.heads() == 32);
    assert_ne!(got.tables[0].multipliers, got.tables[1].multipliers);
    for t in &got.tables {
        assert!(t.multipliers.len() == 3 && t.multipliers.iter().all(|&m| m > 0 && m % 2 == 1));
        assert_eq!(t.offsets[0], 0);
        for w in 0..t.vocab_sizes.len() - 1 {
            assert_eq!(t.offsets[w + 1], t.offsets[w] + t.vocab_sizes[w]);
        }
    }
    assert_eq!(got.tables[0].vocab_sizes[0], 20_000_003);
    assert!(got.tables[1].vocab_sizes[0] > *got.tables[0].vocab_sizes.last().unwrap());
}

#[test]
fn gemma4_host_ple() {
    use std::sync::Arc;
    use tessera_engine::gemma4::{small, stepper, stepper_host_ple};
    use tessera_engine::trellis::{self, Codebook};
    use tessera_engine::{
        Engine, Linear, PleConfig, PleStore, Recipe, Row, Settings, Tensor, TrellisScales, sizer,
    };
    let mut c = small();
    c.stack.vocab = 512;
    c.per_layer = 256;
    let (vocab, width) = (
        c.stack.vocab as usize,
        (c.stack.layers * c.per_layer) as usize,
    );
    let (k, book) = (4u32, Codebook::Mcg);
    let rb = trellis::row_bytes(k, book, width).unwrap();
    let raw: Vec<u8> = (0..vocab * rb)
        .map(|i| (i.wrapping_mul(37) ^ 0x5A) as u8)
        .collect();
    let suh: Vec<f32> = (0..width).map(|i| 0.25 + (i % 7) as f32 * 0.05).collect();
    let svh: Vec<f32> = (0..vocab).map(|r| 0.1 + (r % 5) as f32 * 0.05).collect();
    let ple_want = trellis::rows(k, book, &raw, [&suh, &svh], |v| *v).unwrap();
    let dir = tessera_testkit::Scratch::new("gemma4-host-ple");
    let path = dir.join("ple.rows");
    std::fs::write(&path, &raw).unwrap();
    let cfg = PleConfig::row_trellis(path, 0, k, book, Arc::new(TrellisScales { suh, svh }), 32);
    let mut store = PleStore::open(cfg.clone()).unwrap();
    let check = store.fill_tokens(&[0, 5, 2, 5], 4).unwrap();
    for (p, &t) in [0usize, 5, 2, 5].iter().enumerate() {
        assert_eq!(
            &check.floats().unwrap()[p * width..(p + 1) * width],
            &ple_want[t * width..(t + 1) * width]
        );
    }
    let (dev_g, host_g) = (stepper::<Linear>(&c), stepper_host_ple::<Linear>(&c));
    let mut w_dev = tessera_testkit::weights(&dev_g, &mut tessera_testkit::Noise(7));
    let ple_idx = dev_g
        .weights
        .iter()
        .position(|w| w.path == [PathSeg::Field("ple_embed".into())])
        .unwrap();
    w_dev[ple_idx] = Tensor::f32(vec![vocab, width], ple_want);
    let w_host: Vec<_> = w_dev
        .iter()
        .enumerate()
        .filter(|&(i, _)| i != ple_idx)
        .map(|(_, t)| t.clone())
        .collect();
    let settings = Settings {
        backend: tessera_engine::Pick::Host,
        ..Settings::default()
    };
    let measure = |g: &tessera_engine::Graph| {
        let guard = sizer::sizing();
        let _e = Engine::open(g.clone(), 8, &Recipe::default(), &settings).unwrap();
        guard.sized()
    };
    let (sz_dev, sz_host) = (measure(&dev_g), measure(&host_g));
    assert!(
        sz_host.weights < sz_dev.weights && sz_host.largest < sz_dev.largest,
        "dev={sz_dev:?} host={sz_host:?}"
    );
    let open = |g, ws: &[Tensor]| {
        let mut e = Engine::open(g, 8, &Recipe::default(), &settings).unwrap();
        for (i, t) in ws.iter().enumerate() {
            e.load_weight(i as u32, &Weight::Floats(t.clone())).unwrap();
        }
        e
    };
    let (mut e_dev, mut e_host) = (open(dev_g, &w_dev), open(host_g, &w_host));
    e_host.set_ple(PleStore::open(cfg).unwrap());
    let mk = |tok, pos| Row {
        slot: 0,
        token: tok,
        position: pos,
    };
    let pre: Vec<_> = [1u32, 3, 5, 2]
        .iter()
        .enumerate()
        .map(|(p, &t)| mk(t, p as u32))
        .collect();
    assert_eq!(e_host.step(&pre).unwrap(), e_dev.step(&pre).unwrap());
    assert_eq!(
        e_host.step(&[mk(7, 4)]).unwrap(),
        e_dev.step(&[mk(7, 4)]).unwrap()
    );
}

#[test]
fn muse_glimmer_host_embed() {
    use tessera_engine::{Bf16, Engine, Pick, PleStore, Recipe, Role, Row, Settings};

    const CFG: &str = r#"{"architectures":["MuseGlimmerForConditionalGeneration"],"model_type":"muse_glimmer","text_config":{"model_type":"muse_glimmer_text","tie_word_embeddings":false,"hidden_activation":"silu","attention_bias":false,"hidden_size":16,"vocab_size":32,"intermediate_size":24,"num_hidden_layers":4,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":8,"sliding_window":3,"rms_norm_eps":1e-5,"post_norm_eps":1e-8,"output_multiplier":0.25,"final_logit_softcapping":20.0,"qk_scale_factor":3.0,"rope_parameters":{"rope_theta":500000.0},"layer_types":["sliding_attention","sliding_attention","sliding_attention","full_attention"],"layer_rope_theta":[500000,500000,500000,0]}}"#;
    let dir = tessera_testkit::Scratch::new("muse-glimmer-host-embed");
    std::fs::write(dir.join("config.json"), CFG).unwrap();
    std::fs::write(
        dir.join("tokenizer.json"),
        r#"{"version":"1.0","model":{"type":"BPE","vocab":{"a":0,"b":1},"merges":[]}}"#,
    )
    .unwrap();
    std::fs::write(dir.join("tokenizer_config.json"), "{}").unwrap();

    let arch = spot(CFG).unwrap();
    let c = Overrides::default()
        .config(&dir, |k| {
            tessera_engine::muse_glimmer::Config::read(k, 1, 8)
        })
        .unwrap();
    let g = tessera_engine::muse_glimmer::stepper(&c);
    let rules = arch.rules();
    let mut st = St::default();
    for (idx, w) in g.weights.iter().enumerate() {
        let path = PathSeg::dotted(&w.path);
        let stem = rules
            .iter()
            .find_map(|(pat, dst)| {
                if pat == &path {
                    return Some(dst.clone());
                }
                let (pre, suf) = pat.split_once('*')?;
                let mid = path.strip_prefix(pre)?.strip_suffix(suf)?;
                Some(dst.replace('*', mid))
            })
            .unwrap();
        let sh = shape_of(&g, &w.ty.shape);
        let raw: Vec<u8> = (0..sh.iter().product::<usize>())
            .flat_map(|i| {
                let v = (((i + idx * 7) % 19) as f32 - 9.0) * 0.03;
                Bf16::from(v).0.to_le_bytes()
            })
            .collect();
        st.raw(&format!("{stem}.weight"), "BF16", &sh, &raw);
    }
    st.write(&dir.join("model.safetensors"));

    let host = tessera_bundle_core::load(&dir, 1, 8).unwrap();
    assert!(
        host.graph.entries[0]
            .inputs
            .iter()
            .any(|p| p.role == Role::Ple)
    );
    assert!(
        host.graph
            .weights
            .iter()
            .all(|w| PathSeg::dotted(&w.path) != "embed")
    );

    let mut ov = Overrides::default();
    ov.device_embed();
    let dev =
        tessera_bundle_core::load_named(&dir, [1, 8], &[], tessera_engine::Steps::Plain, &ov, None)
            .unwrap();
    assert!(dev.ple.is_none());
    assert!(
        !dev.graph.entries[0]
            .inputs
            .iter()
            .any(|p| p.role == Role::Ple)
    );
    assert_eq!(host.graph.weights.len() + 1, dev.graph.weights.len());

    let settings = Settings {
        backend: Pick::Cpu,
        ..Settings::default()
    };
    let open = |b: tessera_bundle_core::Bundle| {
        let recipe = Recipe {
            pins: b.pins.unwrap_or_default(),
            ..Recipe::default()
        };
        let mut e = Engine::open(b.graph, 8, &recipe, &settings).unwrap();
        if let Some(p) = b.ple {
            e.set_ple(PleStore::open(p).unwrap());
        }
        b.weights.each(|at, w| e.load_weight(at, w)).unwrap();
        e
    };
    let (mut h_eng, mut d_eng) = (open(host), open(dev));
    let rows = [
        Row {
            slot: 0,
            token: 3,
            position: 0,
        },
        Row {
            slot: 0,
            token: 7,
            position: 1,
        },
        Row {
            slot: 0,
            token: 1,
            position: 2,
        },
    ];
    assert_eq!(h_eng.step(&rows).unwrap(), d_eng.step(&rows).unwrap());
}
