use std::path::Path;
use tessera_bundle_core::testing::{St, pin_form};
use tessera_bundle_core::{Overrides, load_named, prepare_bundle};
use tessera_bundle_moe as _;
use tessera_engine::{Bf16, F16, MoeShard, Parts, Steps};
use tessera_testkit::Scratch;

const JSON: &str = r#"{"dim":256,"vocab_size":256,"n_heads":4,"n_kv_heads":1,"head_dim":64,"hidden_dim":256,"norm_eps":1e-5,"squared_relu_tanh_clamp_scale":16.0,"hybrid_layer_pattern":"M-*E","gdp":{"n_qk_heads":2,"n_v_heads":2,"qk_head_dim":128,"v_head_dim":64,"conv_kernel_size":4,"num_householder":3,"decay":{"lower_bound":null}},"dsa":{"n_heads":4,"head_dim":64,"topk":32,"norm_eps":1e-6},"moe":{"num_experts":4,"num_experts_per_tok":2,"routed_scale":3.16,"expert_hidden_dim":256,"num_shared_experts":1,"expert_latent_dim":256,"shortcut_moe_pos1":true,"router_bias_space":"score"},"residual":{"wide_residual":{"num_residuals":3,"retention":{"max_forget":0.1}}}}"#;
const NAT: &str = "tok_embeddings.weight:256x256:b output.weight:256x256:b norm.weight:256:f wide_residual_readout.read_logit:3:f layers.0.attention_connection.reader.read_logit:3:f layers.0.attention_connection.writer.write_logit:3:f layers.0.attention_connection.writer.discount.retention_logit:3:f layers.1.ffn_connection.reader.read_logit:3:f layers.1.ffn_connection.writer.write_logit:3:f layers.1.ffn_connection.writer.discount.retention_logit:3:f layers.2.attention_connection.reader.read_logit:3:f layers.2.attention_connection.writer.write_logit:3:f layers.2.attention_connection.writer.discount.retention_logit:3:f layers.2.ffn_connection.reader.read_logit:3:f layers.2.ffn_connection.writer.write_logit:3:f layers.2.ffn_connection.writer.discount.retention_logit:3:f layers.0.attention_norm.weight:256:f layers.0.attention.wq.weight:256x256:b layers.0.attention.wk.weight:768x256:b layers.0.attention.wv.weight:384x256:b layers.0.attention.wo_gate.weight:128x256:b layers.0.attention.wo.weight:256x128:b layers.0.attention.w_decay.weight:2x256:b layers.0.attention.w_beta.weight:6x256:b layers.0.attention.q_conv1d.weight:256x1x4:b layers.0.attention.k_conv1d.weight:768x1x4:b layers.0.attention.v_conv1d.weight:384x1x4:b layers.0.attention.decay.A_log:2:f layers.0.attention.decay.dt_bias:2:f layers.0.attention.o_norm.weight:128:f layers.1.ffn_norm.weight:256:f layers.1.ffn.ffn.w1.weight:256x256:b layers.1.ffn.ffn.w2.weight:256x256:b layers.2.attention_norm.weight:256:f layers.2.attention.wq.weight:256x256:b layers.2.attention.wk.weight:64x256:b layers.2.attention.wv.weight:64x256:b layers.2.attention.wo.weight:256x256:b layers.2.attention.indexer.q_input_norm.weight:256:f layers.2.attention.indexer.q_input_norm.bias:256:f layers.2.attention.indexer.wq_b.weight:256x256:b layers.2.attention.indexer.wk.weight:64x256:b layers.2.attention.indexer.k_norm.weight:64:f layers.2.attention.indexer.k_norm.bias:64:f layers.2.attention.indexer.weights_proj.weight:4x256:b layers.2.ffn_norm.weight:256:f layers.2.shortcut_moe_reader.read_logit:3:f layers.2.shortcut_moe_pre_norm.weight:256:f layers.2.gate.weight:4x256:b layers.2.router_biases:4:f layers.2.routed_expert_down_proj.weight:256x256:b layers.2.routed_expert_norm.weight:256:f layers.2.routed_expert_up_proj.weight:256x256:b layers.2.shared_experts.w1.weight:256x256:b layers.2.shared_experts.w2.weight:256x256:b";
const OV_BODY: &str = "dense-000|attention.wq.k3:256:256:3:1:.pmcgx,attention.wq.k4:256:256:4:1:.pmcgx,attention.wk:768:256:4:1:.pmcgx,attention.wv:384:256:4:1:.pmcgx,attention.wo_gate:128:256:4:1:.pmcgx,attention.wo:256:128:4:2:.pmcgx dense-001|ffn.ffn.w1:256:256:4:1:.mul1,ffn.ffn.w2:256:256:4:2:.mul1 dense-002|shared_experts.w1:256:256:4:1:.mul1,shared_experts.w2:256:256:4:2:.mul1";
const CHECKS: &str = "trellis_k3_pmcgx_rot=layers.0.gdp.wq trellis_k4_pmcgx_rot=layers.0.gdp.wk,layers.0.gdp.wv,layers.0.gdp.wo_gate,layers.0.gdp.wo trellis_k4_mul1_rot=layers.0.dense.w1,layers.0.dense.w2,layers.1.moe.shared.w1,layers.1.moe.shared.w2 mxfp8=layers.1.mqa.wq,layers.1.mqa.wk,layers.1.mqa.wv,layers.1.mqa.wo,layers.1.indexer.wq,layers.1.indexer.wk,layers.1.moe.down_proj,layers.1.moe.up_proj mxfp4=layers.1.moe.up,layers.1.moe.down bf16=layers.0.gdp.w_decay,layers.0.gdp.w_beta,layers.1.indexer.weights,layers.1.moe.router";
const TOK: &str = r#"{"version":"1.0","model":{"type":"BPE","vocab":{"a":0,"b":1},"merges":[]}}"#;
const MAN: &str = r#"{"dense":{"0":{"attention.wq":3},"1":{"ffn.ffn.w1":4,"ffn.ffn.w2":4},"2":{"shared_experts.w1":4,"shared_experts.w2":4}}}"#;

fn run(nat_dir: &Path, ov_dir: &Path, extra: &str, ov: &Overrides, head: Option<&str>, hw: &str) {
    let mut params: serde_json::Value = serde_json::from_str(JSON).unwrap();
    params["mxfp4_pruned_experts"] = serde_json::json!({
        "format":"ml5_mxfp4_pruned_v1", "blocks":{"1":[[4,128]]}
    });
    std::fs::write(nat_dir.join("params.json"), params.to_string()).unwrap();
    std::fs::write(nat_dir.join("tokenizer.json"), TOK).unwrap();
    std::fs::write(nat_dir.join("tokenizer_config.json"), "{}").unwrap();
    let mut nat = St::default();
    for sp in NAT.split_whitespace() {
        let p: Vec<&str> = sp.split(':').collect();
        let sh: Vec<usize> = p[1].split('x').map(|d| d.parse().unwrap()).collect();
        let n = sh.iter().product();
        if p[2] == "f" {
            nat.f32(p[0], &sh, &vec![0.5; n]);
        } else {
            let b = Bf16::from(0.25f32).0.to_le_bytes().repeat(n);
            nat.raw(p[0], "BF16", &sh, &b);
        }
    }
    let (ew, es) = (vec![0x11; 16384], vec![127; 1024]);
    for (e, w) in (0..4).flat_map(|e| ["w1", "w2"].map(|w| (e, w))) {
        let k = format!("layers.2.experts.{e}.{w}");
        let (out, input) = if w == "w1" { (128, 256) } else { (256, 128) };
        nat.raw(&format!("{k}.weight"), "U8", &[out, input / 2], &ew);
        nat.raw(&format!("{k}.weight_scale"), "U8", &[out, input / 32], &es);
    }
    nat.write(&nat_dir.join("consolidated-00001-of-00001.safetensors"));
    for item in format!("{extra}{OV_BODY}").split_whitespace() {
        let (tag, specs) = item.split_once('|').unwrap();
        let mut s = St::default();
        s.meta(serde_json::json!({"tensor_prefix": "layers."}));
        for sp in specs.split(',') {
            let p: Vec<&str> = sp.split(':').collect();
            let (o, i): (usize, usize) = (p[1].parse().unwrap(), p[2].parse().unwrap());
            let (k, sd): (i64, i64) = (p[3].parse().unwrap(), p[4].parse().unwrap());
            let r = [1, o as i64, i as i64, k, sd, 128, 0, 0];
            let rec: Vec<u8> = r.iter().flat_map(|v| v.to_le_bytes()).collect();
            let ent = if sd == 2 { i / 128 } else { o / 128 };
            let eb = (o * i * k as usize / 8) / ent;
            let c: Vec<u8> = (0..ent * eb).map(|x| ((x * 7) % 120) as u8).collect();
            let f = |n| F16::from(0.5f32).0.to_le_bytes().repeat(n);
            s.raw(&format!("{}.record", p[0]), "I64", &[8], &rec);
            s.raw(&format!("{}.trellis{}", p[0], p[5]), "U8", &[ent, eb], &c);
            s.raw(&format!("{}.suh", p[0]), "F16", &[i], &f(i));
            s.raw(&format!("{}.svh", p[0]), "F16", &[o], &f(o));
        }
        s.write(&ov_dir.join(format!("dense/exlr8-{tag}.safetensors")));
    }
    let m = ov_dir.join("manifests");
    std::fs::create_dir_all(&m).unwrap();
    std::fs::write(m.join("exlr8-manifest-beta3.json"), MAN).unwrap();
    let b = load_named(nat_dir, [2, 64], &[], Steps::Plain, ov, Some("beta3")).unwrap();
    assert!(b.ple.is_some());
    let pt = Parts::even(1);
    let b = prepare_bundle(b, vec![], Some("mxfp8"), head, &pt, MoeShard::Ep).unwrap();
    let pins = b.pins.as_ref().expect("pins");
    assert_eq!(pin_form(&b.graph, pins, "head").unwrap(), hw, "head");
    for grp in CHECKS.split_whitespace() {
        let (w, ds) = grp.split_once('=').unwrap();
        for dot in ds.split(',') {
            assert_eq!(pin_form(&b.graph, pins, dot).unwrap(), w, "{dot}");
        }
    }
    let mut n = 0usize;
    let inc = |_: u32, _: &_| -> std::io::Result<()> {
        n += 1;
        Ok(())
    };
    b.weights.each(inc).unwrap();
    assert_eq!(n, b.graph.weights.len());
}

#[test]
fn hybrid_dense_overlay() {
    let (d, mut ov) = (Scratch::new("m5-hyb"), Overrides::default());
    let v = "vocab|output:256:256:4:1:.pmcgx ";
    run(&d, &d, v, &ov, None, "trellis_k4_pmcgx_rot");
    let (base, ov_dir) = (Scratch::new("m5-base"), Scratch::new("m5-ov"));
    ov.set_dense_overlay(ov_dir.to_path_buf());
    run(&base, &ov_dir, "", &ov, Some("int4_g32"), "int4_g32");
}
