use super::*;
use tessera_bundle_core::testing::{St, slice};
use tessera_checkpoint::Error as E;

const TEXT: &str = concat!(
    r#"{"model_type":"inkling2_loop","architectures":["Inkling2LoopForConditionalGeneration"],"text_config":{"#,
    r#""hidden_size":2304,"num_hidden_layers":24,"vocab_size":201024,"num_attention_heads":24,"num_key_value_heads":8,"#,
    r#""head_dim":128,"d_rel":16,"rel_extent":1024,"log_scaling_n_floor":8192,"log_scaling_alpha":0.1,"rms_norm_eps":1e-06,"#,
    r#""qk_l2_clip_threshold":22.627416997969522,"rel_l2_clip_threshold":8.0,"sconv_kernel_size":4,"unpadded_vocab_size":200058,"#,
    r#""local_layer_ids":[0,1,2,3,4,6,7,8,9,10,12,13,14,15,16,18,19,20,21,22],"final_logit_softcapping":30.0,"#,
    r#""sliding_window_size":1024,"n_layers_per_attn_res_block":6,"n_routed_experts":128,"num_experts_per_tok":8,"#,
    r#""intermediate_size":1152,"mlp_gate_softcap":4.0,"mlp_up_softcap":25.0,"route_scale":8.0,"#,
    r#""loop_config":{"core_start":6,"core_end":18,"num_passes":3,"gate_rank":64}}}"#,
);

#[test]
fn parses_inkling2_config() {
    let cfg = parse_config(TEXT, [1, 16]).unwrap();
    assert_eq!(cfg.n_virtual_layers(), 48);
    assert_eq!(cfg.log_scaling_n_floor, 8192.0);
    assert_eq!(cfg.global.iter().filter(|g| **g).count(), 4);
    assert!(cfg.global[5] && cfg.global[23]);
    assert_eq!((cfg.loop_start, cfg.loop_end, cfg.gate_rank), (6, 18, 64));
    assert!(tessera_bundle_core::arch::find("inkling2").is_some());
}
#[test]
fn turns_lag_layouts() {
    let x: Vec<f32> = (0..6).map(|i| i as f32).collect();
    assert_eq!(Turn::Swap.apply([2, 3], &x), [0., 3., 1., 4., 2., 5.]);
    assert_eq!(Turn::SwapFlip.apply([2, 3], &x), [3., 0., 4., 1., 5., 2.]);
    assert_eq!(Turn::SwapFlip.shape(&[2, 3]), [3, 2]);
    let rows: Vec<f32> = (0..8).map(|i| i as f32).collect();
    let flipped = Turn::FlipRows(2).apply([4, 2], &rows);
    assert_eq!(flipped, [2., 3., 0., 1., 6., 7., 4., 5.]);
}

/// Needs `TESSERA_INKLING2_DIR` set to a released directory.
#[test]
#[ignore]
#[expect(
    clippy::disallowed_methods,
    reason = "the release directory comes from the caller"
)]
fn release_rules_resolve() {
    let dir = std::env::var("TESSERA_INKLING2_DIR").unwrap();
    let dir = Path::new(&dir);
    let json = std::fs::read_to_string(dir.join("config.json")).unwrap();
    let cfg = parse_config(&json, [1, 16]).unwrap();
    let manifest = std::env::var("TESSERA_INKLING2_MANIFEST").ok();
    let slices = open(dir, manifest.as_deref()).unwrap().slices();
    let g = stepper::<Coded>(&cfg);
    let claims = tessera_bundle_core::names::resolve(&g, &slices, &[&rules(&cfg, true)]).unwrap();
    assert_eq!(claims.len(), g.weights.len());
}

/// Stored slices of a small release, in checkpoint layout.
const H: usize = 256;
const F: usize = 128;

fn small_release(cfg: &Config, rotated: bool) -> Vec<Slice> {
    let mut out = Vec::new();
    let mut s = |name: String, shape: &[usize]| out.push(slice(name, shape, Stored::F32));
    let top = "model.llm";
    s(format!("{top}.embed.weight"), &[64, H]);
    s(format!("{top}.unembed.weight"), &[64, H]);
    s(format!("{top}.embed_norm.weight"), &[H]);
    s(format!("{top}.norm.weight"), &[H]);
    s(format!("{top}.attn_res.output_query"), &[H]);
    if cfg.is_looped() {
        s(format!("{top}.middle_cycle_cross_pass_queries"), &[8, H]);
        s(format!("{top}.middle_cycle_cross_pass_kv_queries"), &[8, H]);
    }
    for l in 0..cfg.stack.layers as usize {
        let at = format!("{top}.layers.{l}");
        let global = cfg.global[l];
        s(format!("{top}.attn_res.mlp_queries.{l}"), &[H]);
        if l > 0 {
            let name = format!("{top}.attn_res.attn_queries.{}", l - 1);
            s(name, if global { &[3, H] } else { &[H] });
        }
        for (name, shape) in [
            ("attn.wq_du.weight", &[16, H][..]),
            ("attn.wk_dv.weight", &[8, H]),
            ("attn.wv_dv.weight", &[8, H]),
            ("attn.wo_ud.weight", &[H, 16]),
            ("attn.wr_du.weight", &[16, H]),
            ("attn.gate_attn.weight", &[16, H]),
            ("attn.attn_sink_proj.weight", &[4, H]),
            ("attn.q_l2_clip.scale", &[4, 4]),
            ("attn.rel_l2_clip.scale", &[4, 4]),
            ("attn.rel_logits_proj.proj", &[4, 8]),
            ("attn_sconv.weight", &[H, 1, 4]),
            ("mlp_sconv.weight", &[H, 1, 4]),
            ("mlp_norm.weight", &[H]),
            ("mlp.gate.weight", &[4, H]),
            ("mlp.gate.bias", &[4]),
        ] {
            s(format!("{at}.{name}"), shape);
        }
        for kv in ["k", "v"] {
            if global {
                s(format!("{at}.{kv}_input_norm.weight"), &[H]);
                s(format!("{at}.attn.{kv}_sconv.static_w"), &[4, 8]);
                s(format!("{at}.attn.{kv}_sconv.weight_proj"), &[8, H]);
            } else {
                s(format!("{at}.attn.{kv}_sconv.weight"), &[8, 1, 4]);
            }
        }
        let norm = if global { "q_input_norm" } else { "attn_norm" };
        s(format!("{at}.{norm}.weight"), &[H]);
        if cfg.is_looped() && (cfg.loop_start..cfg.loop_end).contains(&(l as u64)) {
            for gate in ["attn", "k", "v", "mlp"] {
                let ctrl = format!("{at}.controllers.{gate}");
                s(format!("{ctrl}.down_weight"), &[4, 2 * H]);
                s(format!("{ctrl}.forget_weight"), &[H, 4]);
                s(format!("{ctrl}.gain_weight"), &[H, 4]);
            }
        }
        let experts = format!("{at}.mlp.experts");
        for (p, [rows, cols]) in [("gate", [F, H]), ("up", [F, H]), ("down", [H, F])] {
            if rotated {
                s(format!("{experts}.{p}.weight"), &[4, rows, cols]);
                s(format!("{experts}.{p}.su"), &[4, cols]);
                s(format!("{experts}.{p}.sv"), &[4, rows]);
            } else {
                for e in 0..4 {
                    s(format!("{experts}.{e}.{p}_proj.weight"), &[rows, cols]);
                }
            }
        }
        if rotated {
            s(format!("{experts}.signs_in"), &[H]);
            s(format!("{experts}.signs_out"), &[H]);
        }
    }
    out
}

/// `small_release` in the offer's turned layout.
fn small_slices(cfg: &Config, rotated: bool) -> Vec<Slice> {
    let out = small_release(cfg, rotated);
    let turned = turns(&out);
    assert_eq!(turned.len(), 8 + 4 * 4);
    turn_slices(out, &turned)
}
#[test]
fn parses_inkling2_small() {
    let mut v: serde_json::Value = serde_json::from_str(TEXT).unwrap();
    v["model_type"] = "inkling2".into();
    v["architectures"] = serde_json::json!(["Inkling2ForConditionalGeneration"]);
    let tc = v["text_config"].as_object_mut().unwrap();
    tc.insert("hidden_size".into(), 4608.into());
    tc.insert("num_hidden_layers".into(), 48.into());
    tc.insert("num_attention_heads".into(), 48.into());
    tc.insert("n_routed_experts".into(), 384.into());
    tc.insert("n_shared_experts".into(), 0.into());
    tc.insert("intermediate_size".into(), 2304.into());
    let local: Vec<u64> = (0..48).filter(|l| l % 6 != 5).collect();
    tc.insert("local_layer_ids".into(), local.into());
    tc.remove("loop_config");
    let json = v.to_string();

    assert_eq!(
        tessera_bundle_core::arch::spot(&json).unwrap().name,
        "inkling2"
    );
    assert_eq!(
        tessera_bundle_core::arch::spot(r#"{"model_type": "inkling2"}"#)
            .unwrap()
            .name,
        "inkling2"
    );
    assert_eq!(
        tessera_bundle_core::arch::spot(
            r#"{"architectures": ["Inkling2ForConditionalGeneration"]}"#
        )
        .unwrap()
        .name,
        "inkling2"
    );
    let cfg = parse_config(&json, [1, 16]).unwrap();
    assert!(!cfg.is_looped());
    assert_eq!(cfg.stack.layers, 48);
    assert_eq!(cfg.n_virtual_layers(), 48);
    assert_eq!(
        (cfg.stack.hidden, cfg.stack.ffn, cfg.n_experts),
        (4608, 2304, 384)
    );
    assert_eq!(cfg.global.iter().filter(|g| **g).count(), 8);
    for l in 0..48 {
        assert_eq!(cfg.global[l], l % 6 == 5, "layer {l}");
    }
}
#[test]
fn small_rules_resolve() {
    let mut looped = Config::small();
    (looped.stack.hidden, looped.stack.ffn) = (256, 128);
    let mut flat = looped.clone();
    (
        flat.loop_start,
        flat.loop_end,
        flat.loop_passes,
        flat.gate_rank,
    ) = (0, 0, 1, 0);
    assert!(!flat.is_looped());
    assert_eq!(flat.n_virtual_layers(), 8);
    for cfg in [looped, flat] {
        for (g, rotated) in [
            (stepper::<Coded>(&cfg), true),
            (program::<Coded>(&cfg), true),
            (stepper::<Plain>(&cfg), false),
        ] {
            let slices = small_slices(&cfg, rotated);
            let claims =
                tessera_bundle_core::names::resolve(&g, &slices, &[&rules(&cfg, rotated)]).unwrap();
            assert_eq!(claims.len(), g.weights.len());
        }
    }
}

/// A config with the weight shapes of `small_release`.
const SMALL: &str = r#"{
    "model_type": "inkling2_loop",
    "architectures": ["Inkling2LoopForConditionalGeneration"],
    "text_config": {
        "vocab_size": 64,
        "hidden_size": 256,
        "num_hidden_layers": 8,
        "num_attention_heads": 4,
        "head_dim": 4,
        "intermediate_size": 128,
        "num_key_value_heads": 2,
        "unpadded_vocab_size": 60,
        "d_rel": 4,
        "rel_extent": 8,
        "local_layer_ids": [0, 2, 4, 6],
        "sliding_window_size": 4,
        "n_layers_per_attn_res_block": 2,
        "n_routed_experts": 4,
        "num_experts_per_tok": 2,
        "loop_config": {"core_start": 2, "core_end": 6, "num_passes": 3, "gate_rank": 4}
    }
}"#;

/// Header, loaded and served pins of a written small release.
fn small_pins() -> [Pins; 3] {
    use tessera_engine::{MoeShard, Parts, Placement, WeightShare, shard_mode};
    let dir = tessera_testkit::Scratch::new("inkling2-pins");
    std::fs::write(dir.join("config.json"), SMALL).unwrap();
    let mut st = St::default();
    for s in small_release(&parse_config(SMALL, [1, 16]).unwrap(), false) {
        st.zeros(&s.name, "BF16", &s.shape);
    }
    st.write(&dir.join("model.safetensors"));
    let overrides = tessera_bundle_core::Overrides::default();
    let spec = tessera_bundle_core::parts::Spec {
        overrides: &overrides,
        user: &[],
        manifest: None,
        module: None,
        size: &|_| None,
    };
    let part = tessera_bundle_core::parts::open_with(&dir, "model", &spec).unwrap();
    let loaded = part.weights(&part.graph).unwrap().1;
    let (graph, weights, served) =
        build(&Ask::plain(&dir, [1, 16], &overrides, SMALL), true).unwrap();
    let parts = Parts::even(2);
    let sharded = shard_mode(&graph, &parts, &|_, _, _, _| true, MoeShard::Tp).unwrap();
    assert!(sharded.whole.is_empty());
    let share = |at: u32| -> Option<WeightShare> {
        let w = &sharded.graph.weights[at as usize];
        let Placement::Split { axis, groups } = w.ty.placement else {
            return None;
        };
        let full = w.ty.shape.0[axis as usize].value(&sharded.graph.dims, &|_| None)? as usize;
        let (first, len) = parts.split_part(full, groups, 1)?;
        Some(WeightShare::axis(axis, first, len))
    };
    weights
        .each_share(share, |_, _| Ok::<_, std::convert::Infallible>(()))
        .unwrap();
    [part.pins.unwrap(), loaded, served]
}
#[test]
fn keeps_bf16_kv() {
    for pins in small_pins() {
        assert_eq!(pins.kept.name(), "bf16");
    }
}
#[test]
fn turned_bf16_rows() {
    let dir = tessera_testkit::Scratch::new("inkling2-rows");
    let path = dir.join("model.safetensors");
    let (name, rows) = ("a.k_sconv.weight_proj", (0..8).collect::<Vec<u8>>());
    St::default()
        .zeros("a.k_sconv.static_w", "F32", &[2, 1])
        .raw(name, "BF16", &[4, 1], &rows)
        .write(&path);
    let offer = Inkling2Offer::new(tessera_checkpoint::open(&path, None).unwrap());
    let full = offer.packed(name).unwrap();
    assert_eq!(offer.packed_rows(name, (1, 2)).unwrap(), full[2..6]);
    assert_eq!(offer.packed_share(name, (1, 2)).unwrap(), full[2..6]);
    assert_eq!(offer.packed_axis(name, 0, (1, 2)).unwrap(), full[2..6]);
    assert!(offer.packed_axis(name, 0, (3, 2)).is_err());
    assert!(offer.packed_axis(name, 1, (0, 1)).is_err());
}

struct AlignMock;

#[rustfmt::skip]
impl Offer for AlignMock {
    fn slices(&self) -> Vec<Slice> { vec![slice("_sconv..static_w", [4, 4], Stored::F32), slice("plain.weight", [4, 4], Stored::F32)] }
    fn input_scale(&self, name: &str) -> Option<f32> { match name { "_sconv..static_w" => Some(0.25), "plain.weight" => Some(0.5), _ => None } }
    fn share_align(&self, _name: &str) -> Option<[usize; 2]> { Some([64, 128]) }
    fn floats(&self, n: &str) -> Read<Vec<f32>> { Err(E::Missing(n.into())) }
    fn packed(&self, n: &str) -> Read<Vec<u8>> { Err(E::Missing(n.into())) }
}

#[test]
fn turned_share_align() {
    let o = Inkling2Offer::new(Box::new(AlignMock));
    assert_eq!(o.share_align("_sconv..static_w"), None);
    assert_eq!(o.share_align("plain.weight"), Some([64, 128]));
    let g = |n: &str| o.input_scale(n);
    assert_eq!(g("_sconv..static_w"), None);
    assert_eq!([g("plain.weight"), g("missing")], [Some(0.5), None]);
}
