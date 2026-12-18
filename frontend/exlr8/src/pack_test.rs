use crate::testing::{Tensor, write_meta};
use std::path::Path;
use tessera_checkpoint::Offer;
use tessera_engine::{E4M3, block, storage::Form};
use tessera_testkit::Scratch;
#[test]
fn exlr8_quant_overlay() {
    let cfg = r#"{"quantization_config":{"quant_method":"fp8","weight_block_size":[32,32],"scale_fmt":"ue8m0","expert_dtype":"fp4"}}"#;
    let fp8_c: Vec<u8> = (0..4096).map(|i| (i % 60) as u8).collect();
    let fp8_s = [126u8, 127, 128, 129];
    let mut want_fp8 = Vec::with_capacity(64 * 66);
    for (r, cb) in (0..64).flat_map(|r| (0..2).map(move |cb| (r, cb))) {
        want_fp8.push(fp8_s[(r / 32) * 2 + cb]);
        want_fp8.extend_from_slice(&fp8_c[r * 64 + cb * 32..r * 64 + (cb + 1) * 32]);
    }
    let vals: Vec<f32> = (0..256).map(|i| ((i % 7) as f32 - 3.0) * 0.5).collect();
    let want_mx4 = block::MXFP4.pack(&vals);
    let (mut mx4_s, mut mx4_c) = (Vec::new(), Vec::new());
    for g in want_mx4.as_chunks::<17>().0 {
        mx4_s.push(g[0]);
        mx4_c.extend_from_slice(&g[1..]);
    }
    let emb = vec![0x80u8, 0x3F, 0x80, 0x3F, 0x80, 0x3F, 0x80, 0x3F];
    let pad = ("__pad.0", "U8", vec![8], vec![0u8; 8]);
    let (dw, ds) = ("layers.0.attn.wq_a.weight", "layers.0.attn.wq_a.scale");
    let ew = "mtp.0.ffn.experts.0.w1.weight";
    let (mw, ms) = ("mtp.0.attn.wq_a.weight", "mtp.0.attn.wq_a.scale");
    let put = |d: &Path, k: &str, m: &[(&str, &str)], xs: &[Tensor]| {
        write_meta(&d.join(format!("dense/exlr8-{k}.safetensors")), m, xs);
    };
    let w = |n| (n, "F8_E4M3", vec![64, 64], fp8_c.clone());
    let s = |n| (n, "F8_E8M0", vec![2, 2], fp8_s.to_vec());
    let me = (ew, "I8", vec![4, 32], mx4_c);
    let ms4 = ("mtp.0.ffn.experts.0.w1.scale", "F8_E8M0", vec![4, 2], mx4_s);
    let mtp = [me, ms4, w(mw), s(ms), pad.clone()];
    let stage = |tag| {
        let dir = Scratch::new(tag);
        std::fs::write(dir.join("config.json"), cfg).unwrap();
        let ev = [("embed.weight", "BF16", vec![2, 2], emb.clone())];
        put(&dir, "vocab", &[], &ev);
        put(&dir, "mtp", &[], &mtp);
        dir
    };
    let check = |dir: &Path, names: &[&str]| -> Box<dyn Offer> {
        let off = tessera_checkpoint::open(dir, None).unwrap();
        assert!(names.iter().all(|&n| off.packed(n).unwrap() == want_fp8));
        assert_eq!(off.packed(ew).unwrap(), want_mx4);
        assert!(!off.slices().iter().any(|x| x.name.ends_with(".scale")));
        off
    };
    let ex = stage("exlr8-ue8m0-mx4");
    put(&ex, "dense-000", &[], &[w(dw), s(ds), pad]);
    let off = check(&ex, &[dw, mw]);
    assert!(off.raw_span("embed.weight").unwrap().is_some());
    // Scale-only extra shard pairs with weights in exlr8-dense-000.
    let sep = stage("exlr8-sep-scales");
    put(&sep, "dense-000", &[], &[w(dw)]);
    put(&sep, "extra-scales", &[], &[s(ds)]);
    check(&sep, &[dw]);
    // Local names under `tensor_prefix` pair across layers and scales.
    let pre = stage("exlr8-tensor-prefix");
    let pm = [("tensor_prefix", "layers.")];
    let (lw, ls) = ("attn.wq_a.weight", "attn.wq_a.scale");
    put(&pre, "dense-000", &pm, &[w(lw), s(ls)]);
    put(&pre, "dense-001", &pm, &[w(lw)]);
    put(&pre, "extra-scales", &[], &[s("layers.1.attn.wq_a.scale")]);
    check(&pre, &[dw, "layers.1.attn.wq_a.weight"]);
    // Manifest overrides take precedence over base shard bytes.
    let ov_m = [("format", "exlr8-v4-manifest"), ("manifest", "{}")];
    let (c1, mf) = (E4M3::from(1.0).0, "manifests/exlr8-manifest-a.safetensors");
    let (os_n, ow_n) = ("dense.L000.attn.wq_a.scale", "dense.L000.attn.wq_a.weight");
    let os = (os_n, "F8_E8M0", vec![2, 2], vec![128u8; 4]);
    let ow = (ow_n, "F8_E4M3", vec![64, 64], vec![c1; 4096]);
    for dir in [&ex, &pre] {
        write_meta(&dir.join(mf), &ov_m, &[os.clone(), ow.clone()]);
        let mo = tessera_checkpoint::open(dir, Some("a")).unwrap();
        let p = mo.packed(dw).unwrap();
        assert_eq!((p[0], p[1], mo.floats(dw).unwrap()[0]), (128, c1, 2.0));
    }
}
