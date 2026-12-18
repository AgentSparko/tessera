use crate::testing::{
    Entry, Tensor, bf16_bytes, halves, ramp, refs, trellis_record, write, write_manifest,
    write_meta,
};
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

fn write_hybrid(nat_dir: &Path, ov_dir: &Path, vocab: bool) {
    std::fs::write(nat_dir.join("params.json"), r#"{"dim":128}"#).unwrap();
    let ns = "tok_embeddings:4 output:128 layers.0.attention.wq:128 layers.0.attention.w_decay:4 layers.5.attention.wq:128 layers.5.shared_experts.w1:128 layers.7.attention.wq:128 mtp_layers.0.shared_experts.w1:128";
    let mut nat: Vec<Entry> = Vec::new();
    for sp in ns.split_whitespace() {
        let (n, r) = sp.split_once(':').unwrap();
        let r: usize = r.parse().unwrap();
        let b = bf16_bytes(&vec![0.25; r * 128]);
        nat.push((format!("{n}.weight"), "BF16", vec![r, 128], b));
    }
    let e = "layers.5.experts.0.w1";
    nat.push((format!("{e}.weight"), "U8", vec![128, 64], ramp(8192, 7)));
    nat.push((
        format!("{e}.weight_scale"),
        "U8",
        vec![128, 4],
        vec![127; 512],
    ));
    write(
        &nat_dir.join("consolidated-00001-of-00001.safetensors"),
        &refs(&nat),
    );
    let (m, s) = ([("tensor_prefix", "layers.")], halves(&[0.5; 128]));
    let b = "dense-000|attention.wq:4:.pmcgx:12 dense-005|shared_experts.w1:4:.mul1:13 dense-007|attention.wq.k3:3:.pmcgx:14,attention.wq.k4:4:.pmcgx:15,attention.wv:3:.pmcgx:16";
    let p = if vocab {
        format!("vocab|output:4:.pmcgx:11 {b}")
    } else {
        b.into()
    };
    for item in p.split_whitespace() {
        let (tag, specs) = item.split_once('|').unwrap();
        let mut xs = Vec::new();
        for sp in specs.split(',') {
            let f: Vec<&str> = sp.split(':').collect();
            let (nm, k, sd) = (f[0], f[1].parse().unwrap(), f[3].parse().unwrap());
            let (n, tk) = (2048 * (k as usize), format!("{nm}.trellis{}", f[2]));
            xs.push((format!("{nm}.record"), "I64", vec![8], trellis_record(k)));
            xs.push((tk, "U8", vec![1, n], ramp(n, sd)));
            xs.push((format!("{nm}.suh"), "F16", vec![128], s.clone()));
            xs.push((format!("{nm}.svh"), "F16", vec![128], s.clone()));
        }
        write_meta(
            &ov_dir.join(format!("dense/exlr8-{tag}.safetensors")),
            &m,
            &refs(&xs),
        );
    }
    let man = r#"{"dense":{"5":{"shared_experts.w1":4},"7":{"attention.wq":3}}}"#;
    write_manifest(ov_dir, "mixk", man);
}

#[test]
fn dense_overlay_modes() {
    let chk = |o: &dyn Offer, spec: &str, pk: &str| {
        let sl = o.slices();
        for (n, w) in spec.split_whitespace().map(|p| p.split_once('=').unwrap()) {
            let s = sl.iter().find(|x| x.name == format!("{n}.weight")).unwrap();
            assert_eq!(s.stored.name(), w, "{n}");
        }
        assert!(o.raw_span("tok_embeddings.weight").unwrap().is_some());
        for n in pk.split_whitespace() {
            assert!(!o.packed(&format!("{n}.weight")).unwrap().is_empty());
        }
    };
    let tail = "layers.0.attention.wq=trellis_k4_pmcgx_rot layers.5.shared_experts.w1=trellis_k4_mul1_rot layers.7.attention.wq=trellis_k3_pmcgx_rot layers.7.attention.wv=trellis_k3_pmcgx_rot tok_embeddings=bf16 layers.0.attention.w_decay=bf16 layers.5.attention.wq=bf16 layers.5.experts.0.w1=mxfp4 mtp_layers.0.shared_experts.w1=bf16";
    let pk = "layers.0.attention.wq layers.5.shared_experts.w1 layers.7.attention.wq layers.5.experts.0.w1";
    let d = Scratch::new("exlr8-hybrid-mistral5");
    write_hybrid(&d, &d, true);
    let o1 = tessera_checkpoint::open(&d, Some("mixk")).unwrap();
    chk(
        &*o1,
        &format!("output=trellis_k4_pmcgx_rot {tail}"),
        &format!("output {pk}"),
    );
    let r = crate::open_manifest(&d, Some("mixk")).unwrap();
    assert!(r.raw_location("tok_embeddings.weight").unwrap().is_some());
    std::fs::remove_file(d.join("dense/exlr8-vocab.safetensors")).unwrap();
    let o2 = tessera_checkpoint::open(&d, Some("mixk")).unwrap();
    chk(&*o2, &format!("output=bf16 {tail}"), pk);
    let (base, ov) = (Scratch::new("exlr8-base"), Scratch::new("exlr8-ov"));
    let (emp, mix, vonly) = (
        Scratch::new("exlr8-emp"),
        Scratch::new("exlr8-mix"),
        Scratch::new("exlr8-vonly"),
    );
    write_hybrid(&base, &ov, false);
    assert!(!crate::is_release(&base) && crate::is_release(&ov));
    let b0 = tessera_checkpoint::open(&base, None).unwrap();
    let sep = crate::overlay_dense(b0, &ov, Some("mixk")).unwrap();
    chk(&*sep, &format!("output=bf16 {tail}"), pk);
    write_hybrid(&Scratch::new("exlr8-mix-b"), &mix, true);
    write_hybrid(&Scratch::new("exlr8-vo-b"), &vonly, true);
    for e in std::fs::read_dir(vonly.join("dense")).unwrap() {
        let p = e.unwrap().path();
        if p.file_name().unwrap() != "exlr8-vocab.safetensors" {
            std::fs::remove_file(p).unwrap();
        }
    }
    for bad in [&*emp, &base.join("missing")] {
        let b = tessera_checkpoint::open(&base, None).unwrap();
        assert!(crate::overlay_dense(b, bad, None).is_err());
    }
    for bad in [&*mix, &*vonly] {
        let b = tessera_checkpoint::open(&base, None).unwrap();
        let err = crate::overlay_dense(b, bad, Some("mixk")).err().unwrap();
        assert!(err.to_string().contains("exlr8-vocab"), "{err}");
    }
}
