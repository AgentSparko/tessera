use serde_json::{Value, json};
use tessera_graph::{Mask, Op, Role, verify};
use tessera_interp::{Store, Tensor, run, run_kept};
use tessera_models_core::keys::{Keys, Offered, Unresolved};
use tessera_models_dense::muse_glimmer::{Config, program, stepper};
use tessera_testkit::{Noise, max_abs_diff, weights};

fn text(n: usize) -> Value {
    json!({
        "model_type": "muse_glimmer_text", "tie_word_embeddings": false,
        "hidden_activation": "silu", "attention_bias": false,
        "hidden_size": 24, "vocab_size": 64, "intermediate_size": 32,
        "num_hidden_layers": n, "num_attention_heads": 4, "num_key_value_heads": 2,
        "head_dim": 8, "sliding_window": 3, "rms_norm_eps": 1e-5, "post_norm_eps": 1e-8,
        "output_multiplier": 0.19611613513818404, "final_logit_softcapping": 20.0,
        "qk_scale_factor": 3.87, "rope_parameters": {"rope_theta": 500000.0},
        "layer_types": (["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"].repeat(n/4)),
        "layer_rope_theta": ([500000, 500000, 500000, 0].repeat(n/4))
    })
}

fn config(text: Value) -> Result<Config, Unresolved> {
    let files = [Offered::value("config.json", json!({"text_config": text}))];
    let mut keys = Keys::new(&files);
    let c = Config::read(&mut keys, 2, 16);
    keys.finish()?;
    Ok(c)
}

#[test]
fn schedule_and_taps() {
    let mut t = text(52);
    t["sliding_window"] = json!(2048);
    let mut c = config(t.clone()).unwrap();
    c.stack.taps = vec![2, 14, 26, 38, 50];
    let g = stepper(&c);
    verify(&g).unwrap();
    assert_eq!((g.weights.len(), g.kept.len()), (627, 104));
    assert_eq!(g.entries[0].outputs[2].role, Role::Taps);
    let mut masks = vec![];
    for node in &g.nodes {
        if let Op::Attend(a) = &node.op {
            masks.push(a.mask);
        }
    }
    let local = Mask::Back(2047);
    assert_eq!(masks, [local, local, local, Mask::Causal].repeat(13));
    t["layer_rope_theta"][3] = json!(500000);
    assert!(config(t).is_err());
    let mut t = text(4);
    t["layer_types"][0] = json!("full_attention");
    assert!(config(t).is_err());
}

#[test]
fn slots_cross_window() {
    let mut c = config(text(4)).unwrap();
    let g = program(&c);
    let w = weights(&g, &mut Noise(31));
    let ids = (1..=12).collect::<Vec<u32>>();
    let pos = (0..6).chain(0..6).collect::<Vec<u32>>();
    let full = [ids.clone(), pos.clone()].map(|v| Tensor::u32(vec![2, 6], v));
    let want = run(&g, &w, 0, &full).unwrap();
    c.stack.taps = vec![4, 2];
    let step = stepper(&c);
    let mut store = Store::default();
    for range in [0..2, 2..5, 5..6] {
        let n = range.len();
        let rows = |v: &[u32]| {
            let data = v
                .chunks(6)
                .flat_map(|s| s[range.clone()].to_vec())
                .collect();
            Tensor::u32(vec![2 * n], data)
        };
        let slots = Tensor::u32(vec![2 * n], [vec![0; n], vec![1; n]].concat());
        let got = run_kept(&step, &w, &mut store, 0, &[rows(&ids), rows(&pos), slots]).unwrap();
        let logits = got[1].floats().unwrap();
        let taps = got[2].floats().unwrap();
        assert_eq!(taps.len(), 2 * n * 2 * 24);
        for s in 0..2 {
            let start = (s * 6 + range.start) * 64;
            let expected = &want[0].floats().unwrap()[start..start + n * 64];
            assert!(max_abs_diff(&logits[s * n * 64..(s + 1) * n * 64], expected) < 1e-5);
        }
    }
}
