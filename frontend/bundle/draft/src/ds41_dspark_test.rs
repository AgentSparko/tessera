use crate::ds41_dspark::{DsparkOffer, is_dspark, parse_config, rules};
use std::collections::HashMap;
use std::sync::mpsc;
use tessera_bundle_core::Overrides;
use tessera_bundle_core::names::resolve;
use tessera_bundle_core::repack::{self, Repack};
use tessera_bundle_core::testing::{FloatOffer, ScaledOffer as SO, St, slice as slf};
use tessera_checkpoint::{Offer, Slice, Stored};
use tessera_engine::ds41::dspark::{Config, stepper, stepper_host_embed};
use tessera_engine::ds41::{
    Config as TargetCfg, Moe, RotatedMoe, rope_tables, stepper as ds41_stp,
};
use tessera_engine::form::{BF16_FORM, named};
use tessera_engine::testing::{collect_ids, gen_ids, host_settings, open_target, req};
use tessera_engine::{
    BatchDFlash, CostModel, Drafter, Event, Graph, PathSeg, Recipe, SpecLen, Speculate, Tensor,
    Weight,
};

const RELEASE_CFG: &str = r#"{"architectures":["DeepseekV41ForCausalLM"],"model_type":"deepseek_v41","text_config":{"model_type":"deepseek_v41_text","vocab_size":129280,"hidden_size":5120,"moe_intermediate_size":2304,"num_hidden_layers":40,"num_attention_heads":64,"head_dim":512,"qk_rope_head_dim":64,"q_lora_rank":1280,"o_lora_rank":1024,"o_groups":8,"swiglu_limit":10.0,"rms_norm_eps":1e-20,"rope_theta":10000,"n_routed_experts":384,"n_shared_experts":1,"num_experts_per_tok":6,"norm_topk_prob":true,"routed_scaling_factor":1.5,"sliding_window":128,"hc_mult":4,"hc_sinkhorn_iters":20,"hc_eps":1e-6,"num_nextn_predict_layers":3,"dspark_block_size":5,"dspark_noise_token_id":128799,"dspark_target_layer_ids":[37,38,39],"dspark_markov_rank":256,"dspark_n_routed_experts":128,"dspark_num_experts_per_tok":3}}"#;

fn checkpoint_slices(c: &Config) -> Vec<Slice> {
    let (mx8, mx4) = (
        Stored::Form(named("mxfp8").unwrap()),
        Stored::Form(named("mxfp4").unwrap()),
    );
    let (bf, f32s, u) = (Stored::BF16, Stored::F32, |x: u64| x as usize);
    let (v, h, hd, nh) = (
        u(c.stack.vocab),
        u(c.stack.hidden),
        u(c.stack.head_dim),
        u(c.stack.heads),
    );
    let (q, og, or, ffn, sf, ex, r) = (
        u(c.q_latent),
        u(c.o_groups),
        u(c.o_rank),
        u(c.stack.ffn),
        u(c.shared_ffn),
        u(c.experts),
        u(c.markov_rank),
    );
    let (o_in, hc_in, hc_map) = (
        (nh / og) * hd,
        u(c.hc_mult) * h,
        (2 + u(c.hc_mult)) * u(c.hc_mult),
    );
    let tw = u(c.tap_width());
    let mut s = vec![
        slf("embed.weight", [v, h], bf),
        slf("head.weight", [v, h], bf),
        slf("mtp.0.main_proj.weight", [h, tw], mx8),
        slf("mtp.0.main_norm.weight", [h], bf),
    ];
    let per_layer: [(&str, &[usize], Stored); 21] = [
        ("hc_attn_fn", &[hc_map, hc_in], f32s),
        ("hc_attn_scale", &[3], f32s),
        ("hc_attn_base", &[hc_map], f32s),
        ("hc_ffn_fn", &[hc_map, hc_in], f32s),
        ("hc_ffn_scale", &[3], f32s),
        ("hc_ffn_base", &[hc_map], f32s),
        ("attn_norm.weight", &[h], bf),
        ("ffn_norm.weight", &[h], bf),
        ("attn.wq_a.weight", &[q, h], mx8),
        ("attn.q_norm.weight", &[q], bf),
        ("attn.wq_b.weight", &[nh * hd, q], mx8),
        ("attn.wkv.weight", &[hd, h], mx8),
        ("attn.kv_norm.weight", &[hd], bf),
        ("attn.wo_a.weight", &[og * or, o_in], mx8),
        ("attn.wo_b.weight", &[h, og * or], mx8),
        ("attn.attn_sink", &[nh], f32s),
        ("ffn.gate.weight", &[ex, h], bf),
        ("ffn.gate.bias", &[ex], f32s),
        ("ffn.shared_experts.w1.weight", &[sf, h], mx8),
        ("ffn.shared_experts.w3.weight", &[sf, h], mx8),
        ("ffn.shared_experts.w2.weight", &[h, sf], mx8),
    ];
    for l in 0..c.stack.layers as usize {
        for &(k, sh, st) in &per_layer {
            s.push(slf(format!("mtp.{l}.{k}"), sh, st));
        }
        for e in 0..ex {
            for (k, sh) in [("w1", &[ffn, h][..]), ("w3", &[ffn, h]), ("w2", &[h, ffn])] {
                s.push(slf(format!("mtp.{l}.ffn.experts.{e}.{k}.weight"), sh, mx4));
            }
        }
    }
    let last = c.stack.layers - 1;
    for (k, sh) in [
        ("norm.weight", &[h][..]),
        ("markov_head.embed.weight", &[v, r]),
        ("markov_head.head.weight", &[v, r]),
        ("confidence_head.proj.weight", &[1, h + r]),
    ] {
        s.push(slf(format!("mtp.{last}.{k}"), sh, bf));
    }
    s
}

fn synth_weights(g: &Graph, ropes: &[(&str, Vec<f32>)], seed: u64) -> Vec<Tensor> {
    let mut ws = tessera_testkit::weights(g, &mut tessera_testkit::Noise(seed));
    for (w, t) in g.weights.iter().zip(&mut ws) {
        let name = PathSeg::dotted(&w.path);
        if let Some((_, tbl)) = ropes.iter().find(|(k, _)| *k == name) {
            *t = Tensor::f32(t.shape.clone(), tbl.clone());
        } else if name == "confidence_head.bias" {
            *t = Tensor::f32(t.shape.clone(), vec![0.0; t.len()]);
        } else if name.ends_with(".scale") {
            *t = Tensor::f32(t.shape.clone(), vec![0.1; t.len()]);
        }
    }
    ws
}

fn run_batch(batch: &mut BatchDFlash<'_>, prompts: &[&[u32]], max: usize) -> Vec<Vec<u32>> {
    let rxs: Vec<_> = prompts
        .iter()
        .map(|p| {
            let (tx, rx) = mpsc::channel();
            batch.submit(req(p, max), Box::new(move |e| tx.send(e).is_ok()));
            rx
        })
        .collect();
    while batch.step().unwrap() {}
    rxs.into_iter()
        .map(|rx| collect_ids(&rx.try_iter().collect::<Vec<_>>()))
        .collect()
}

#[test]
fn release_rules_and_offer() {
    let cfg = parse_config(RELEASE_CFG, [2, 256]).unwrap();
    assert_eq!((cfg.stack.layers, cfg.block_size), (3, 5));
    assert_eq!((cfg.noise_token, cfg.experts, cfg.top_k), (128_799, 128, 3));
    assert_eq!(
        (&cfg.target_layers[..], cfg.markov_rank),
        (&[37, 38, 39][..], 256)
    );

    // Rule bijection against traced graphs (plain + rotated, device + host embed).
    let sm = Config::small(&TargetCfg::ds41_small());
    for (rot, host, g) in [
        (false, false, stepper::<Moe>(&sm)),
        (false, true, stepper_host_embed::<Moe>(&sm)),
        (true, false, stepper::<RotatedMoe>(&sm)),
        (true, true, stepper_host_embed::<RotatedMoe>(&sm)),
    ] {
        let mut exp: Vec<String> = g.weights.iter().map(|w| PathSeg::dotted(&w.path)).collect();
        let mut got: Vec<String> = rules(&sm, rot, host).into_iter().map(|(k, _)| k).collect();
        exp.sort();
        got.sort();
        assert_eq!(got, exp, "rot={rot} host={host}");
    }

    // Real 1214 checkpoint tensor names & shapes resolve cleanly via DsparkOffer.
    let floats = HashMap::from([("mtp.0.hc_attn_scale".into(), vec![0.1f32, 0.2, 0.3])]);
    let mock = FloatOffer {
        slices: checkpoint_slices(&cfg),
        floats,
    };
    let offer = DsparkOffer::new(Box::new(mock), None, &cfg);
    assert_eq!(offer.floats("mtp.0.hc_attn_scale").unwrap().len(), 3);
    assert_eq!(
        offer.floats("mtp.2.confidence_head.proj.bias").unwrap(),
        [0.0]
    );
    assert_eq!(
        offer
            .packed_rows("__ds41_dspark.plain_cos", (1, 2))
            .unwrap()
            .len(),
        256
    );

    let (g, r) = (stepper_host_embed::<Moe>(&cfg), rules(&cfg, false, true));
    assert_eq!(
        resolve(&g, &offer.slices(), &[&r]).unwrap().len(),
        g.weights.len()
    );
    let head_repack = [Repack::int4_g32(), Repack::mxfp8()];
    let pins = repack::pins(&g, &offer, cfg.stack.layers, &[&r], |p, d| {
        matches!(p, [PathSeg::Field(f)] if f == "head")
            .then(|| Repack::first_fit(&head_repack, d))
            .flatten()
    })
    .unwrap()
    .kept(BF16_FORM);
    let fld = |s: &str| PathSeg::Field(s.into());
    assert_eq!(pins.form(&[fld("head")]).name(), "int4_g32");
    assert_eq!(
        pins.form(&[fld("markov_head"), fld("markov_w2")]).name(),
        "bf16"
    );
    assert_eq!(pins.kept.name(), "bf16");
}

#[test]
fn detect_builtin_dspark() {
    let (dir, ov) = (
        tessera_testkit::Scratch::new("ds41-dspark-detect"),
        Overrides::default(),
    );
    std::fs::write(dir.join("config.json"), RELEASE_CFG).unwrap();
    assert!(!is_dspark(&dir, &ov, None).unwrap());
    St::default()
        .zeros("mtp.0.main_norm.weight", "BF16", &[4])
        .write(&dir.join("model.safetensors"));
    assert!(is_dspark(&dir, &ov, None).unwrap());
}

#[test]
fn speculate_ds41_e2e() {
    let mut tcfg = TargetCfg::ds41_small();
    (tcfg.stack.max_seqs, tcfg.stack.max_context) = (2, 32);
    let dcfg = Config::small(&tcfg);
    tcfg.stack.taps = dcfg.target_layers.clone();
    let (tg, dg) = (ds41_stp::<Moe>(&tcfg), stepper::<Moe>(&dcfg));
    let [[pc, ps], [yc, ys], [rc, rs]] = rope_tables(&tcfg);
    let tr = [
        ("plain_cos", pc),
        ("plain_sin", ps),
        ("yarn_cos", yc),
        ("yarn_sin", ys),
        ("yarn_cos_r2", rc),
        ("yarn_sin_r2", rs),
    ];
    let [dpc, dps] = dcfg.plain_rope();
    let tw = synth_weights(&tg, &tr, 11);
    let dw: Vec<Weight> = synth_weights(&dg, &[("plain_cos", dpc), ("plain_sin", dps)], 29)
        .into_iter()
        .map(Weight::Floats)
        .collect();
    let s = host_settings();
    let mut te = open_target(&tg, &tw, 32, &s);
    let (p0, p1) = (&[3u32, 11, 27, 5, 42][..], &[7u32, 19, 2, 14][..]);
    let (w0, w1) = (gen_ids(&mut te, req(p0, 8)), gen_ids(&mut te, req(p1, 8)));

    let blk = dcfg.block_size as usize;
    let mut dr = Drafter::open(dg, 32, blk, dcfg.noise_token, &Recipe::default(), &s).unwrap();
    dr.set_causal(false);
    dr.load(&dw).unwrap();
    assert!(dr.has_conf() && dr.has_ctx_pre() && dr.draft_k() == blk);

    // `allow_zero` skips by wall-clock time. Solo must draft.
    let sl = SpecLen::adaptive(blk, CostModel::dual_dflash())
        .with_fine_levels()
        .with_conf_prior();
    let mut ev: Vec<Event> = Vec::new();
    let stats = Speculate::new(&mut te, &mut dr)
        .unwrap()
        .with_spec_len(sl.clone())
        .generate(req(p0, 8), &mut |e| {
            ev.push(e);
            true
        })
        .unwrap();
    assert_eq!(collect_ids(&ev), w0);
    assert!(stats.steps > 0);
    let mut batch = BatchDFlash::new(&mut te, &mut dr)
        .unwrap()
        .with_spec_len(sl.with_allow_zero());
    assert_eq!(run_batch(&mut batch, &[p0, p1], 8), vec![w0, w1]);
}
#[test]
fn offer_forwards_scales() {
    let s = "__ds41_dspark.plain_cos";
    let e = "embed.weight";
    let ds = [("x", 0.25), (s, 0.9)];
    let d = SO::named(vec![slf("x", [4], Stored::BF16)], &ds);
    let t = SO::named(vec![slf(e, [4, 4], Stored::BF16)], &[(e, 0.75)]);
    let c = Config::small(&TargetCfg::ds41_small());
    let o = DsparkOffer::new(Box::new(d), Some(Box::new(t)), &c);
    let g = |n: &str| o.input_scale(n);
    assert_eq!([g("x"), g(e)], [Some(0.25), Some(0.75)]);
    assert_eq!([g(s), g("missing")], [None, None]);
}
