use crate::testing::{
    Entry, Tensor, bf16_bytes, bf16t, e4m3, f16t, f32t, floats, halves, opened, ramp, record, refs,
    serve, trellis_record, write, write_manifest, write_meta,
};
use crate::{self as exlr8, Release};
use std::path::Path;
use tessera_checkpoint::{Offer, Stored};
use tessera_engine::block::{FP8_G128, INT4_G32, MXFP8};
use tessera_engine::storage::Form;
use tessera_engine::{Bf16, trellis};

/// Each format decodes as the release's README says.
#[test]
fn glm_dense_formats() {
    let dir = tessera_testkit::scratch(&format!("{}-glm-exlr8", std::process::id()));
    let fp8 = ramp(2 * 128, 7);
    let (e8m0, block) = (vec![126u8, 128, 127, 129], [0.5f32]);
    let (q4, s4) = (ramp(2 * 32, 11), [0.5f32, 1.0, 2.0, 4.0]);
    let q4_in = ramp(2 * 64, 13);
    let s4_in = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let tr = trellis_record(2);
    write(
        &dir.join("dense/exlr8-dense-000.safetensors"),
        &[
            ("mx.record", "I64", vec![8], record(3, 2, 64, 0)),
            ("mx.fp8", "U8", vec![2, 64], fp8[..128].to_vec()),
            ("mx.e8m0", "U8", vec![2, 2], e8m0.clone()),
            ("blk.record", "I64", vec![8], record(4, 2, 128, 0)),
            ("blk.fp8", "U8", vec![2, 128], fp8.clone()),
            ("blk.scale", "F32", vec![1, 1], floats(&block)),
            ("q.record", "I64", vec![8], record(2, 2, 64, 1)),
            ("q.q4", "U8", vec![2, 32], q4.clone()),
            ("q.s4", "F16", vec![2, 2], halves(&s4)),
            ("qi.record", "I64", vec![8], record(2, 2, 128, 2)),
            ("qi.q4", "U8", vec![1, 2, 64], q4_in.clone()),
            ("qi.s4", "F16", vec![1, 2, 4], halves(&s4_in)),
            ("tr.record", "I64", vec![8], tr),
            ("tr.trellis", "U8", vec![1, 4096], ramp(4096, 3)),
            ("tr.suh", "F16", vec![128], halves(&[0.5; 128])),
            ("tr.svh", "F16", vec![128], halves(&[2.0; 128])),
        ],
    );
    let w4 = floats(&[1.0, 2.0, 3.0, 4.0]);
    let lm = [
        ("lm_head.record", "I64", vec![8], record(7, 2, 2, 0)),
        ("lm_head.fp32", "F32", vec![2, 2], w4),
        f32t("norm.weight", &[0.5, 0.25]),
    ];
    write(&dir.join("dense/exlr8-vocab.safetensors"), &lm);
    let release = opened(&dir);
    let slices = release.slices();
    let found = |name: &str| slices.iter().find(|s| s.name == name).unwrap();
    // Each matrix comes in the most compact form tessera reads.
    let turned = Stored::Form(&tessera_engine::trellis::TRELLIS_K2_ROT);
    for (n, want) in [
        ("model.layers.0.qi.weight", Stored::Form(&INT4_G32)),
        ("model.layers.0.mx.weight", Stored::Form(&MXFP8)),
        ("model.layers.0.blk.weight", Stored::BF16),
        ("lm_head.weight", Stored::F32),
        ("model.layers.0.tr.weight", turned),
    ] {
        assert_eq!(found(n).stored, want, "{n}");
    }
    for (n, want) in [
        ("model.layers.0.mx.weight", &[2, 64][..]),
        ("model.layers.0.qi.weight", &[2, 128]),
        ("lm_head.weight", &[2, 2]),
        ("model.norm.weight", &[2]),
    ] {
        assert_eq!(found(n).shape, want, "{n}");
    }
    let read = |name: &str| release.floats(name).unwrap();
    let at = |s: &str| read(&format!("model.layers.0.{s}.weight"));
    let (mx, blk, q, qi) = (at("mx"), at("blk"), at("q"), at("qi"));
    for o in 0..2 {
        for i in 0..128 {
            let (at, nib) = (o * 128 + i, |b: u8| {
                f32::from((b >> (4 * (i % 2))) & 0xF) - 8.0
            });
            assert_eq!(blk[at], e4m3(fp8[at]) * 0.5, "block {o} {i}");
            assert_eq!(qi[at], nib(q4_in[o * 64 + i / 2]) * s4_in[o * 4 + i / 32]);
            if i < 64 {
                let sc = 2f32.powi(i32::from(e8m0[o * 2 + i / 32]) - 127);
                assert_eq!(mx[o * 64 + i], e4m3(fp8[o * 64 + i]) * sc);
                assert_eq!(q[o * 64 + i], nib(q4[o * 32 + i / 2]) * s4[o * 2 + i / 32]);
            }
        }
    }
    assert_eq!(read("lm_head.weight"), [1.0, 2.0, 3.0, 4.0]);
    assert_eq!(read("model.norm.weight"), [0.5, 0.25]);
    // Trellis stays packed, its rotations after the codes.
    let codes = trellis::packed(128, 128, 1, &ramp(4096, 3));
    let whole = [codes, halves(&[0.5; 128]), halves(&[2.0; 128])].concat();
    for cut in [None, Some((0, 128))] {
        let got = release.packed("model.layers.0.tr.weight", cut).unwrap();
        assert_eq!(got, whole, "{cut:?}");
    }
    // Block formats stay packed, whole or by row.
    let forms = [
        ("q", &q, &INT4_G32 as &dyn Form),
        ("qi", &qi, &INT4_G32),
        ("mx", &mx, &MXFP8),
    ];
    for (name, want, form) in forms {
        let name = format!("model.layers.0.{name}.weight");
        let bytes = release.packed(&name, None).unwrap();
        assert_eq!(&form.unpack_all(&bytes), want, "{name}");
        let row = release.packed(&name, Some((1, 1))).unwrap();
        assert_eq!(form.unpack_all(&row), want[want.len() / 2..], "{name} row");
    }
    std::fs::remove_dir_all(dir).unwrap();
}

/// A trellis record, codes and sides at each `(k, codes)`.
fn trellis_set(stem: &str, sets: [(i64, Vec<u8>); 2], tag: &str, side: &[u8]) -> Vec<Entry> {
    let mut out = Vec::new();
    for (k, c) in sets {
        let n = |end: &str| format!("{stem}.k{k}.{end}");
        out.extend([
            (n("record"), "I64", vec![8], trellis_record(k)),
            (n(tag), "U8", vec![1, c.len()], c),
            (n("suh"), "F16", vec![128], side.to_vec()),
            (n("svh"), "F16", vec![128], side.to_vec()),
        ]);
    }
    out
}

fn pmcgx_pair(stem: &str, k2: Vec<u8>, k3: Vec<u8>, side: &[u8]) -> Vec<Entry> {
    trellis_set(stem, [(2, k2), (3, k3)], "trellis.pmcgx", side)
}

/// v4: the manifest picks widths, and metadata gives names.
#[test]
fn v4_release() {
    let dir = tessera_testkit::scratch(&format!("{}-v4-exlr8", std::process::id()));
    let (k2, k3) = (ramp(4096, 3), ramp(6144, 5));
    let bf16 = vec![1u8, 2, 3, 4, 5, 6, 7, 8];
    let fp8 = vec![0x38, 0x40, 0x38, 0x40];
    let side = halves(&[0.5; 128]);
    let mut dense = pmcgx_pair("q", k2, k3.clone(), &side);
    dense.extend([
        ("g.record".into(), "I64", vec![8], record(6, 2, 2, 0)),
        ("g.bf16".into(), "BF16", vec![2, 2], bf16.clone()),
        ("b.record".into(), "I64", vec![8], record(4, 2, 2, 0)),
        ("b.fp8".into(), "U8", vec![2, 2], fp8),
        ("b.scale".into(), "F32", vec![1, 1], floats(&[2.0])),
        ("resid.scale".into(), "F32", vec![2], floats(&[5.0, 6.0])),
    ]);
    let prefix = [("tensor_prefix", "model.text.layers.")];
    let path = dir.join("dense/exlr8-dense-000.safetensors");
    write_meta(&path, &prefix, &refs(&dense));
    let names = r#"{"embed_tokens": "model.text.embed_tokens"}"#;
    write_meta(
        &dir.join("dense/exlr8-vocab.safetensors"),
        &[("hf_names", names)],
        &[
            ("embed_tokens.record", "I64", vec![8], record(7, 1, 2, 0)),
            ("embed_tokens.fp32", "F32", vec![1, 2], floats(&[1.0, 2.0])),
        ],
    );
    let extra = "model.text.extra.weight";
    let ts = [f32t(extra, &[3.0, 4.0])];
    write(&dir.join("dense/exlr8-extra-more.safetensors"), &ts);
    let bare = r#""k3 pmcgx""#;
    for (name, needs) in [
        ("k3", r#"["k3 pmcgx"]"#),
        ("k5", r#"["k5 pmcgx"]"#),
        ("ks", bare),
    ] {
        let body = format!(r#"{{"requires":{{"trellis":{needs}}},"dense":{{"0":{{"q":3}}}}}}"#);
        write_manifest(&dir, name, &body);
    }
    assert_eq!(opened(&dir).manifests(), ["k3", "k5", "ks"]);
    assert!(opened(&dir).manifest("k5").is_err());
    let err = opened(&dir).manifest("ks").err().unwrap();
    assert!(
        err.to_string()
            .contains(&format!("requires.trellis {bare} is not an array"))
    );
    let release = opened(&dir).manifest("k3").unwrap();
    let slices = release.slices();
    let found = |n: &str| slices.iter().find(|s| s.name == n).map(|s| s.stored);
    let at = |s: &str| format!("model.text.layers.0.{s}");
    let fl = |n: &str| release.floats(n).unwrap();
    let q = at("q.weight");
    let (rot, plain) = (&trellis::TRELLIS_K3_PMCGX_ROT, &trellis::TRELLIS_K3_PMCGX);
    for (n, want) in [
        (q.as_str(), Some(Stored::Form(rot))),
        (&at("q.codes"), Some(Stored::Form(plain))),
        (&at("b.scale"), None),
        (&at("resid.scale"), Some(Stored::F32)),
    ] {
        assert_eq!(found(n), want, "{n}");
    }
    assert!(slices.iter().all(|s| !s.name.contains(".k2")));
    assert_eq!(fl(&at("resid.scale")), [5.0, 6.0]);
    assert_eq!(fl("model.text.embed_tokens.weight"), [1.0, 2.0]);
    assert_eq!(fl(extra), [3.0, 4.0]);
    assert_eq!(Offer::packed(&release, &at("g.weight")).unwrap(), bf16);
    let fp8_all = Offer::packed(&release, &at("b.weight")).unwrap();
    let fp8_row = Offer::packed_rows(&release, &at("b.weight"), (1, 1)).unwrap();
    assert_eq!((fp8_all.len(), fp8_row.as_slice()), (8, &fp8_all[4..8]));
    let codes = trellis::TRELLIS_K3_PMCGX.unpack_all(&trellis::packed(128, 128, 1, &k3));
    let want = trellis::rotated(&codes, 128, 128, &[0.5; 128], &[0.5; 128]);
    assert_eq!(release.floats(&q).unwrap(), want);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn remote_manifest_loads() {
    let dir = tessera_testkit::scratch(&format!("{}-remote-exlr8", std::process::id()));
    let emb = [f32t("embed_tokens.weight", &[1.0, 2.0])];
    write(&dir.join("dense/exlr8-vocab.safetensors"), &emb);
    let dense = pmcgx_pair("q", ramp(4096, 3), ramp(6144, 5), &halves(&[0.5; 128]));
    let path = dir.join("dense/exlr8-dense-000.safetensors");
    write(&path, &refs(&dense));
    write_manifest(&dir, "k3", r#"{"dense": {"0": {"q": 3}}}"#);
    let (base, server) = serve(dir.clone());
    let release = Release::from_url(&base).unwrap().manifest("k3").unwrap();
    let slices = release.slices();
    let found = slices
        .iter()
        .find(|s| s.name == "model.layers.0.q.weight")
        .map(|s| s.stored);
    assert_eq!(found, Some(Stored::Form(&trellis::TRELLIS_K3_PMCGX_ROT)));
    assert!(slices.iter().all(|s| !s.name.contains(".k2")));
    let _ = ureq::get(&format!("{base}/stop")).call();
    server.join().unwrap();
    std::fs::remove_dir_all(dir).unwrap();
}

/// Builds a synthetic `qwen3_vl` multi-group exlr8 v2 release.
fn write_qwen3_vl(dir: &Path) {
    let tr4 = |side: i64| {
        let mut r = record(1, 128, 128, side);
        r[24..32].copy_from_slice(&4i64.to_le_bytes());
        r
    };
    let meta = [("format", "exlr8-v2"), ("model_profile", "qwen3_vl")];
    let side = halves(&[0.5; 128]);
    let add_tr = |dst: &mut Vec<Entry>, stem: &str, s: i64, c: Vec<u8>| {
        dst.extend([
            (format!("{stem}.record"), "I64", vec![8], tr4(s)),
            (format!("{stem}.trellis"), "U8", vec![1, 8192], c),
            (format!("{stem}.suh"), "F16", vec![128], side.clone()),
            (format!("{stem}.svh"), "F16", vec![128], side.clone()),
        ]);
    };
    let wm = |rel: &str, items: &[Tensor]| write_meta(&dir.join(rel), &meta, items);
    wm(
        "exlr8-vocab.safetensors",
        &[
            ("embed_tokens.record", "I64", vec![8], record(5, 4, 4, 1)),
            ("embed_tokens.checksum", "U64", vec![1], vec![0u8; 8]),
            ("__pad.0", "U8", vec![8], vec![0u8; 8]),
            ("embed_tokens.fp8", "U8", vec![4, 4], ramp(16, 7)),
            f32t("embed_tokens.scale", &[0.5, 1.0, 2.0, 4.0]),
            bf16t("norm.weight", &[1.0, 2.0, 3.0, 4.0]),
        ],
    );
    let s8: Vec<f32> = (1..=8).map(|i| i as f32).collect();
    let mut t0 = Vec::new();
    add_tr(&mut t0, "self_attn.q_proj", 1, ramp(8192, 3));
    add_tr(&mut t0, "self_attn.o_proj", 2, ramp(8192, 5));
    let mut t0 = refs(&t0);
    t0.push(bf16t("self_attn.q_norm.weight", &[1.5; 4]));
    wm("exlr8-dense-text-000.safetensors", &t0);
    wm(
        "exlr8-dense-text-001.safetensors",
        &[
            ("mlp.gate_proj.record", "I64", vec![8], record(2, 2, 64, 1)),
            ("mlp.gate_proj.q4", "U8", vec![2, 32], ramp(64, 11)),
            f16t("mlp.gate_proj.s4", &[2, 2], &[0.5, 1.0, 2.0, 4.0]),
            ("mlp.down_proj.record", "I64", vec![8], record(2, 2, 128, 2)),
            ("mlp.down_proj.q4", "U8", vec![1, 2, 64], ramp(128, 13)),
            f16t("mlp.down_proj.s4", &[1, 2, 4], &s8),
        ],
    );
    let mut v0 = Vec::new();
    add_tr(&mut v0, "attn.qkv", 1, ramp(8192, 9));
    let mut v0 = refs(&v0);
    v0.extend([
        ("mlp.linear_fc1.record", "I64", vec![8], record(5, 6, 4, 1)),
        ("mlp.linear_fc1.fp8", "U8", vec![6, 4], ramp(24, 5)),
        f32t("mlp.linear_fc1.scale", &[0.25; 6]),
        bf16t("norm1.bias", &[0.5; 4]),
    ]);
    wm("exlr8-dense-vision-000.safetensors", &v0);
    let mut g0 = Vec::new();
    add_tr(&mut g0, "model.visual.merger.linear_fc2", 2, ramp(8192, 11));
    let patch = "model.visual.patch_embed.proj.weight";
    let pr = "model.visual.pos_embed.record";
    let pb = "model.visual.pos_embed.bf16";
    let mut g = vec![
        (patch, "BF16", vec![2, 3, 2, 2, 2], bf16_bytes(&[0.25; 48])),
        (pr, "I64", vec![8], record(6, 4, 4, 0)),
        (pb, "BF16", vec![4, 4], bf16_bytes(&[2.0; 16])),
    ];
    g.extend(refs(&g0));
    wm("exlr8-dense-global-000.safetensors", &g);
}

fn check_qwen3_vl(release: &Release) {
    let slices = release.slices();
    let find = |n: &str| slices.iter().find(|s| s.name == n).expect(n);
    assert!(
        slices
            .iter()
            .all(|s| !s.name.contains("checksum") && !s.name.contains("__pad"))
    );
    let k4 = Stored::Form(&trellis::TRELLIS_K4_ROT);
    let i4 = Stored::Form(&INT4_G32);
    for (n, want) in [
        ("model.language_model.embed_tokens.weight", Stored::BF16),
        ("model.language_model.norm.weight", Stored::BF16),
        ("model.language_model.layers.0.self_attn.q_proj.weight", k4),
        ("model.language_model.layers.0.self_attn.o_proj.weight", k4),
        ("model.language_model.layers.1.mlp.gate_proj.weight", i4),
        ("model.language_model.layers.1.mlp.down_proj.weight", i4),
        ("model.visual.blocks.0.attn.qkv.weight", k4),
        ("model.visual.blocks.0.mlp.linear_fc1.weight", Stored::BF16),
        ("model.visual.merger.linear_fc2.weight", k4),
    ] {
        assert_eq!(find(n).stored, want, "{n}");
    }
    for (n, want) in [
        ("model.visual.blocks.0.mlp.linear_fc1.weight", &[6, 4][..]),
        ("model.visual.patch_embed.proj.weight", &[2, 3, 2, 2, 2]),
        ("model.visual.pos_embed.weight", &[4, 4]),
    ] {
        assert_eq!(find(n).shape, want, "{n}");
    }
    // Streaming FP8_ROW matches floats, whole and row-sliced.
    let emb = "model.language_model.embed_tokens.weight";
    let emb_f = release.floats(emb).unwrap();
    let emb_p = Offer::packed(release, emb).unwrap();
    let emb_r = Offer::packed_rows(release, emb, (1, 2)).unwrap();
    assert_eq!(emb_p.len(), 32);
    assert_eq!(emb_r, &emb_p[8..24]);
    assert_eq!(emb_p, bf16_bytes(&emb_f));
    let fl = |n: &str| release.floats(n).unwrap();
    assert_eq!(fl("model.language_model.norm.weight"), [1.0, 2.0, 3.0, 4.0]);
    let pp = Offer::packed(release, "model.visual.patch_embed.proj.weight").unwrap();
    assert_eq!(pp.len(), 96);
    assert_eq!(fl("model.visual.pos_embed.weight"), [2.0; 16]);
    // Side-IN trellis and int4_g32 unpack bit-exact.
    let o = "model.language_model.layers.0.self_attn.o_proj.weight";
    let d = "model.language_model.layers.1.mlp.down_proj.weight";
    for (n, form) in [(o, &trellis::TRELLIS_K4_ROT as &dyn Form), (d, &INT4_G32)] {
        assert_eq!(form.unpack_all(&Offer::packed(release, n).unwrap()), fl(n));
    }
    assert_eq!(fl("model.visual.blocks.0.norm1.bias"), [0.5; 4]);
}

fn check_fp8_lut(dir: &Path) {
    let (rows, inp) = (257usize, 384usize);
    let codes: Vec<u8> = (0..rows * inp).map(|i| ((i * 37) % 256) as u8).collect();
    let scales: Vec<f32> = (0..rows).map(|r| 0.01 * (r as f32 + 1.0)).collect();
    let pdir = dir.join("lut");
    let rec = record(5, rows, inp, 1);
    write(
        &pdir.join("dense/exlr8-vocab.safetensors"),
        &[
            ("embed_tokens.record", "I64", vec![8], rec),
            ("embed_tokens.fp8", "U8", vec![rows, inp], codes.clone()),
            ("embed_tokens.scale", "F32", vec![rows], floats(&scales)),
        ],
    );
    let packed = Offer::packed(&opened(&pdir), "model.embed_tokens.weight").unwrap();
    let want: Vec<u8> = (0..rows * inp)
        .flat_map(|i| Bf16::from(e4m3(codes[i]) * scales[i / inp]).0.to_le_bytes())
        .collect();
    assert_eq!(packed, want);
}

#[test]
fn qwen3_vl_release() {
    let dir = tessera_testkit::scratch(&format!("{}-qwen3vl-exlr8", std::process::id()));
    write_qwen3_vl(&dir);
    assert!(exlr8::is_release(&dir));
    check_qwen3_vl(&opened(&dir));
    check_fp8_lut(&dir);
    std::fs::remove_dir_all(dir).unwrap();
}

fn check_group_profiles() {
    let dir = tessera_testkit::scratch(&format!("{}-profiles", std::process::id()));
    let (asr, parse) = (dir.join("asr"), dir.join("parse"));
    let hf = r#"{"embed_tokens":"thinker.model.embed_tokens","norm.weight":"thinker.model.norm.weight"}"#;
    let am = [
        ("format", "exlr8-v2"),
        ("model_profile", "qwen3_asr"),
        ("hf_names", hf),
    ];
    let f4 = |n, v: f32| [(n, "F32", vec![4], floats(&[v; 4]))];
    for (file, meta, n, v) in [
        ("vocab", &am[..], "norm.weight", 1.0),
        ("dense-audio-000", &am[..2], "q.bias", 0.5),
        ("dense-text-000", &am[..2], "ln.weight", 2.0),
    ] {
        let path = asr.join(format!("exlr8-{file}.safetensors"));
        write_meta(&path, meta, &f4(n, v));
    }
    let r = opened(&asr);
    for (n, v) in [
        ("thinker.model.norm.weight", 1.0),
        ("thinker.audio_tower.layers.0.q.bias", 0.5),
        ("thinker.model.layers.0.ln.weight", 2.0),
    ] {
        assert_eq!(r.floats(n).unwrap(), [v; 4], "{n}");
    }
    let pm = [
        ("format", "exlr8-v2"),
        ("model_profile", "nemotron_parse"),
        ("hf_names", r#"{"embed_tokens":"decoder.embed_tokens"}"#),
    ];
    let vals: Vec<f32> = (0..8).map(|i| i as f32 + 0.25).collect();
    let emb = [("embed_tokens.weight", "F32", vec![2, 4], floats(&vals))];
    write_meta(&parse.join("exlr8-vocab.safetensors"), &pm, &emb);
    let glob = [
        ("h.record", "I64", vec![8], record(7, 2, 4, 0)),
        ("h.fp32", "F32", vec![2, 4], floats(&vals)),
    ];
    let pf = |f: &str| parse.join(format!("exlr8-dense-{f}-000.safetensors"));
    write_meta(&pf("global"), &pm[..2], &glob);
    write_meta(&pf("vision"), &pm[..2], &f4("n.weight", 3.0));
    let p = opened(&parse);
    let vis_n = "encoder.model_encoder.radio_model.model.blocks.0.n.weight";
    assert_eq!(p.floats(vis_n).unwrap(), [3.0; 4]);
    assert_eq!(Offer::packed(&p, "h.weight").unwrap(), floats(&vals));
    let row = Offer::packed_rows(&p, "h.weight", (1, 1)).unwrap();
    assert_eq!(row, floats(&vals[4..]));
    check_fp8_g128(&dir.join("g128"), &pm);
    std::fs::remove_dir_all(dir).unwrap();
}

/// Diffusion towers, shipped tensors and a shared block prefix.
fn check_dit_groups() {
    let dir = tessera_testkit::scratch(&format!("{}-dit-groups", std::process::id()));
    let side = halves(&[0.5; 128]);
    let mut tr = Vec::new();
    for end in ["suh", "svh"] {
        tr.push((format!("attn.to_q.{end}"), "F16", vec![128], side.clone()));
    }
    tr.push(("attn.to_q.record".into(), "I64", vec![8], trellis_record(4)));
    tr.push((
        "attn.to_q.trellis.mul1".into(),
        "U8",
        vec![1, 8192],
        ramp(8192, 3),
    ));
    let meta = |profile| [("format", "exlr8-dense"), ("model_profile", profile)];
    let put = |root: &str, file: &str, profile, items: &[Tensor]| {
        let path = dir.join(format!("{root}/{file}.safetensors"));
        write_meta(&path, &meta(profile), items);
    };
    let ship = |name: &str, v: f32| (name.to_string(), "BF16", vec![2], bf16_bytes(&[v; 2]));
    let rec = record(5, 2, 4, 1);
    let row = [
        ("adaln_proj.linear.record", "I64", vec![8], rec),
        ("adaln_proj.linear.fp8", "U8", vec![2, 4], ramp(8, 5)),
        f32t("adaln_proj.linear.scale", &[1.0, 2.0]),
    ];
    let cases = [
        ("flux_3_klein", "single", "single_transformer_blocks.0."),
        ("minimax_h3", "blocks", "transformer_blocks.0."),
        ("qwen_image_21", "blocks", "transformer_blocks.0."),
        ("flux_3_klein", "cond_mode", "mode_blocks.image_cond.0."),
    ];
    for (profile, tower, at) in cases {
        let root = format!("{profile}-{tower}");
        let shipped = format!("{at}attn.norm_k.weight");
        put(&root, "exlr8-vocab", profile, &[]);
        let dense = format!("exlr8-dense-{tower}-000");
        put(&root, &dense, profile, &refs(&tr));
        let extra = [ship(&shipped, 3.0)];
        put(&root, "exlr8-extra-shipped-000", profile, &refs(&extra));
        let release = opened(&dir.join(&root));
        let slices = release.slices();
        let name = format!("{at}attn.to_q.weight");
        let found = slices.iter().find(|s| s.name == name).expect(&name);
        assert_eq!(found.stored, Stored::Form(&trellis::TRELLIS_K4_MUL1_ROT));
        assert_eq!(release.floats(&shipped).unwrap(), [3.0; 2], "{shipped}");
    }
    // `adaln` shares the block prefix and has its own file.
    put(
        "minimax_h3-blocks",
        "exlr8-dense-adaln-000",
        "minimax_h3",
        &row,
    );
    let h3 = opened(&dir.join("minimax_h3-blocks"));
    let adaln = "transformer_blocks.0.adaln_proj.linear.weight";
    assert_eq!(h3.floats(adaln).unwrap().len(), 8);
    assert!(h3.floats("transformer_blocks.0.attn.to_q.weight").is_ok());
    std::fs::remove_dir_all(dir).unwrap();
}

fn check_fp8_g128(dir: &Path, meta: &[(&str, &str)]) {
    let (out, inp) = (16usize, 256usize);
    let vc: Vec<u8> = (0..out * inp).map(|i| ((i % 7) as u8) << 4).collect();
    let vs: Vec<f32> = (0..out).map(|r| 0.001 * (r as f32 + 1.0)).collect();
    let rec = record(5, out, inp, 0);
    let ts = [
        ("embed_tokens.record", "I64", vec![8], rec),
        ("embed_tokens.fp8", "U8", vec![out, inp], vc),
        ("embed_tokens.scale", "F32", vec![out], floats(&vs)),
    ];
    write_meta(&dir.join("exlr8-vocab.safetensors"), meta, &ts);
    let r = opened(dir);
    let n = "decoder.embed_tokens.weight";
    let s = r.slices().into_iter().find(|s| s.name == n).unwrap();
    assert_eq!(s.stored, Stored::Form(&FP8_G128));
    let ep = Offer::packed(&r, n).unwrap();
    assert_eq!(FP8_G128.unpack_all(&ep), r.floats(n).unwrap());
    assert_eq!(Offer::packed_rows(&r, n, (3, 4)).unwrap(), &ep[792..1848]);
}

/// Shared expert missing-code, partial-manifest, extra-projection, and routed-only cases.
pub(crate) fn check_shared_layout_diagnostics(dir: &Path) {
    use crate::experts_test::{form_name, write_dense_stubs, write_layer_projs};
    let sub = dir.join("shared");
    write_dense_stubs(&sub, 2);
    write_layer_projs(&sub, 1, &[2, 3, 4], ".mul1", false);
    let sh = |s: &str| format!(r#"{{"layers":{{"1":{{"up":2,"down":2,"shared":{{{s}}}}}}}}}"#);
    let ms = [
        ("ergo", sh(r#""up":4,"down":4"#)),
        ("partial", sh(r#""up":4"#)),
        ("gate", sh(r#""up":4,"down":4,"gate":5"#)),
    ];
    ms.iter().for_each(|(n, b)| write_manifest(&sub, n, b));
    let ok = opened(&sub).manifest("partial").unwrap();
    assert!(ok.notes().is_empty());
    for (p, k) in [("up", 4), ("down", 3)] {
        let n = format!("model.layers.1.mlp.shared_experts.{p}_proj.weight");
        assert_eq!(form_name(&ok, &n), format!("trellis_k{k}_mul1_rot"));
    }
    let expect = |r: Release, msg: &str| {
        assert!(r.slices().iter().all(|s| !s.name.contains("layers.1.mlp.")));
        assert_eq!(r.notes(), [msg]);
    };
    let no3 = "layer 1: experts/exlr8-layer-001.index.safetensors has no experts/exlr8-layer-001.k3.safetensors";
    let no4 = "layer 1: experts/exlr8-layer-001.index.safetensors has no experts/exlr8-layer-001.k4.safetensors";
    std::fs::remove_file(sub.join("experts/exlr8-layer-001.k3.safetensors")).unwrap();
    expect(opened(&sub).manifest("partial").unwrap(), no3);
    let gate = opened(&sub).manifest("gate").unwrap();
    expect(gate, "layer 1: shared.gate absent in index");
    expect(opened(&sub).width(2), no3);
    std::fs::remove_file(sub.join("experts/exlr8-layer-001.k4.safetensors")).unwrap();
    expect(opened(&sub).manifest("ergo").unwrap(), no4);
    let write_routed = |base: &Path, extra: &[Tensor]| {
        write_dense_stubs(base, 2);
        let z = halves(&vec![1.0; 256]);
        let mut idx = vec![
            ("signs.in", "I8", vec![128], vec![1u8; 128]),
            ("signs.out", "I8", vec![128], vec![1u8; 128]),
            ("k2.up.svh", "F16", vec![2, 128], z.clone()),
            ("k2.down.suh", "F16", vec![2, 128], z),
        ];
        idx.extend_from_slice(extra);
        write(
            &base.join("experts/exlr8-layer-001.index.safetensors"),
            &idx,
        );
        let c = vec![0u8; 2 * 128 * 128 * 4 / 16];
        let ts = [
            ("trellis.up.mul1", "U8", vec![c.len()], c.clone()),
            ("trellis.down.mul1", "U8", vec![c.len()], c),
        ];
        write(&base.join("experts/exlr8-layer-001.k2.safetensors"), &ts);
    };
    let ro = dir.join("routed_only");
    write_routed(&ro, &[]);
    let ro_rel = opened(&ro).width(2);
    let rs = ro_rel.slices();
    assert!(ro_rel.notes().is_empty() && rs.iter().any(|s| s.name.ends_with("experts.up.weight")));
    assert!(rs.iter().all(|s| !s.name.contains("shared_experts.")));
    // Uncoded shared experts read from `dense/`.
    let up = "mlp.shared_experts.up_proj.weight";
    let up_data = floats(&[0.5, -1.5]);
    write(
        &ro.join("dense/exlr8-dense-001.safetensors"),
        &[
            ("norm.weight", "F32", vec![1], floats(&[1.0])),
            (up, "F32", vec![2], up_data),
        ],
    );
    let ro_rel = opened(&ro).width(2);
    let up = format!("model.layers.1.{up}");
    assert_eq!(ro_rel.floats(&up).unwrap(), [0.5, -1.5]);
    let part = dir.join("partial_side");
    let (b1, z1) = (halves(&[1.0]), halves(&[1.0; 128]));
    let sh_idx = [
        ("shared.k3.up.svh", "F16", vec![1, 128], z1),
        ("shared.k3.up.su_block", "F16", vec![1, 1], b1.clone()),
        ("shared.k3.down.sv_block", "F16", vec![1, 1], b1),
    ];
    write_routed(&part, &sh_idx);
    let c3 = vec![0u8; 128 * 128 * 6 / 16];
    let sh_k3 = [
        ("shared.trellis.up.mul1", "U8", vec![c3.len()], c3.clone()),
        ("shared.trellis.down.mul1", "U8", vec![c3.len()], c3),
    ];
    write(&part.join("experts/exlr8-layer-001.k3.safetensors"), &sh_k3);
    let miss = "layer 1: experts/exlr8-layer-001.index.safetensors lacks shared.k3.down.suh";
    expect(opened(&part).width(2), miss);
}

fn check_mtp_extra() {
    let dir = tessera_testkit::scratch(&format!("{}-exlr8-mtp", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let qn = "model.language_model.layers.0.self_attn.q_norm.weight";
    let (mtp_norm, mtp_fc) = ("mtp.pre_fc_norm_embedding.weight", "mtp.fc_hidden.weight");
    let v = [f32t("embed_tokens.weight", &[1.0, 2.0])];
    let d = [f32t(qn, &[0.5, 0.5])];
    let m = [
        f32t(mtp_norm, &[-0.5, 0.25]),
        (mtp_fc, "F32", vec![2, 2], floats(&[1.0, 2.0, 3.0, 4.0])),
    ];
    write(&dir.join("dense/exlr8-vocab.safetensors"), &v);
    write(&dir.join("dense/exlr8-dense.safetensors"), &d);
    write(&dir.join("dense/exlr8-mtp.safetensors"), &m);
    let release = opened(&dir);
    let slices = release.slices();
    assert!(slices.iter().any(|s| s.name == mtp_norm) && slices.iter().any(|s| s.name == mtp_fc));
    assert_eq!(release.floats(mtp_norm).unwrap(), [-0.5, 0.25]);
    assert_eq!(release.floats(mtp_fc).unwrap(), [1.0, 2.0, 3.0, 4.0]);
    let loc = release.raw_location(mtp_norm).unwrap().unwrap();
    assert!(loc.path.ends_with("dense/exlr8-mtp.safetensors") && loc.shape == [2]);
    std::fs::remove_dir_all(dir).unwrap();
}

fn check_qwen4_groups() {
    use crate::experts_test::{form_name, write_layer_projs};
    let dir = tessera_testkit::scratch(&format!("{}-qwen4-groups", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let side = halves(&[0.5; 128]);
    let meta = [("format", "exlr8-v2"), ("model_profile", "qwen4_moe")];
    let f2 = |n, v: [f32; 2]| (n, "F32", vec![2], floats(&v));
    let sets = [(3, ramp(6144, 5)), (4, ramp(8192, 9))];
    let set = trellis_set("self_attn.q_proj", sets, "trellis.pmcgx", &side);
    let mut dense = refs(&set);
    let qn = "self_attn.q_norm.weight";
    dense.push(f32t(qn, &[0.1, 0.2]));
    let path = dir.join("dense/exlr8-dense-text-000.safetensors");
    write_meta(&path, &meta, &dense);
    let wf = |sub: &Path, prof: &str, items: &[(&str, &str, [f32; 2])]| {
        let m = [("format", "exlr8-v2"), ("model_profile", prof)];
        let mut by: std::collections::BTreeMap<&str, Vec<_>> = Default::default();
        for &(file, name, v) in items {
            by.entry(file)
                .or_default()
                .push((name, "F32", vec![2], floats(&v)));
        }
        for (file, ts) in by {
            write_meta(&sub.join(format!("{file}.safetensors")), &m, &ts);
        }
    };
    let pos = "model.visual.pos_embed.weight";
    wf(
        &dir,
        "qwen4_moe",
        &[
            ("dense/exlr8-vocab", "embed_tokens.weight", [1.0, 2.0]),
            ("dense/exlr8-vocab", "lm_head.weight", [3.0, 4.0]),
            ("dense/exlr8-dense-vision-000", "norm1.weight", [0.75, 1.25]),
            ("dense/exlr8-dense-global-000", pos, [5.0, 6.0]),
        ],
    );
    write(
        &dir.join("dense/exlr8-mtp.safetensors"),
        &[f2("mtp.pre_fc_norm_hidden.weight", [-0.25, -0.5])],
    );
    write_layer_projs(&dir, 0, &[4], ".pmcgx", true);
    write_manifest(
        &dir,
        "k4",
        r#"{"requires":{"trellis":["k4 pmcgx"]},"dense":{"0":{"self_attn.q_proj":4}},
            "layers":{"0":{"gate":4,"up":4,"down":4,"shared":{"gate":4,"up":4,"down":4}}}}"#,
    );
    let rel = exlr8::open_manifest(&dir, None).unwrap();
    assert!(rel.notes().is_empty(), "{:?}", rel.notes());
    let q_name = "model.language_model.layers.0.self_attn.q_proj.weight";
    let q_norm = "model.language_model.layers.0.self_attn.q_norm.weight";
    assert_eq!(form_name(&rel, q_name), "trellis_k4_pmcgx_rot");
    assert!(rel.slices().iter().all(|s| !s.name.contains(".k3")));
    for (n, want) in [
        ("model.language_model.embed_tokens.weight", [1.0, 2.0]),
        ("lm_head.weight", [3.0, 4.0]),
        (q_norm, [0.1, 0.2]),
        ("model.visual.blocks.0.norm1.weight", [0.75, 1.25]),
        (pos, [5.0, 6.0]),
        ("mtp.pre_fc_norm_hidden.weight", [-0.25, -0.5]),
    ] {
        assert_eq!(rel.floats(n).unwrap(), want, "{n}");
    }
    let gate = "model.language_model.layers.0.mlp.experts.gate.weight";
    let shared_gate = "model.language_model.layers.0.mlp.shared_experts.gate_proj.weight";
    assert_eq!(form_name(&rel, gate), "trellis_k4_pmcgx");
    assert_eq!(form_name(&rel, shared_gate), "trellis_k4_pmcgx_rot");
    let whole_gate = Offer::packed(&rel, gate).unwrap();
    let cut_gate = rel.packed_axes(gate, (1, 1), (1, 0, 128)).unwrap();
    let k4_form = trellis::form_for(4, trellis::Codebook::Pmcgx).unwrap();
    assert_eq!(
        Some(cut_gate),
        k4_form.share(&whole_gate, [1, 2, 128 * 128], [1, 1])
    );
    let cf = |r: &Release, want: &[(&str, [f32; 2])]| {
        assert!(r.notes().is_empty(), "{:?}", r.notes());
        for &(n, v) in want {
            assert_eq!(r.floats(n).unwrap(), v, "{n}");
        }
    };
    // Dense `qwen4` profile works without experts.
    let q4_dir = dir.join("qwen4_dense");
    wf(
        &q4_dir,
        "qwen4",
        &[
            ("exlr8-vocab", "embed_tokens.weight", [2.0, 3.0]),
            ("exlr8-dense-text-000", "mlp.gate_proj.weight", [7.0, 8.0]),
            ("exlr8-dense-vision-000", "norm1.bias", [9.0, 10.0]),
        ],
    );
    let q4_l0 = "model.language_model.layers.0.mlp.gate_proj.weight";
    cf(
        &opened(&q4_dir),
        &[
            (q4_l0, [7.0, 8.0]),
            ("model.visual.blocks.0.norm1.bias", [9.0, 10.0]),
        ],
    );
    // Text-only `qwen4_moe_text` profile uses `model.layers.` prefix.
    let qt_dir = dir.join("qwen4_text");
    wf(
        &qt_dir,
        "qwen4_moe_text",
        &[
            ("dense/exlr8-vocab", "embed_tokens.weight", [4.0, 5.0]),
            ("dense/exlr8-vocab", "lm_head.weight", [6.0, 7.0]),
            ("dense/exlr8-dense-text-000", qn, [1.5, 2.5]),
        ],
    );
    cf(
        &opened(&qt_dir),
        &[
            ("model.embed_tokens.weight", [4.0, 5.0]),
            ("lm_head.weight", [6.0, 7.0]),
            ("model.layers.0.self_attn.q_norm.weight", [1.5, 2.5]),
        ],
    );
    // Sparse `fish_omni` profile disambiguates `gdn`/`attn` and tower groups.
    let fo_dir = dir.join("fish_omni");
    let cb = "audio_decoder.codebook_embeddings.weight";
    wf(
        &fo_dir,
        "fish_omni",
        &[
            ("exlr8-vocab", "embed_tokens.weight", [1.0, 2.0]),
            ("exlr8-vocab", "lm_head.weight", [3.0, 4.0]),
            ("exlr8-vocab", "norm.weight", [0.5, 0.25]),
            ("exlr8-dense-gdn-000", "linear_attn.dt_bias", [0.1, 0.2]),
            ("exlr8-dense-attn-003", qn, [0.3, 0.4]),
            ("exlr8-dense-mtp_shared-000", "enorm.weight", [0.5, 0.6]),
            ("exlr8-dense-mtp-000", "hnorm.weight", [0.7, 0.8]),
            ("exlr8-dense-global-000", cb, [0.9, 1.1]),
        ],
    );
    write_layer_projs(&fo_dir, 0, &[4], ".pmcgx", true);
    let m = r#"{"layers":{"0":{"gate":[[4,4,4,4],[4,4,4,4]],"up":[[4,4,4,4],[4,4,4,4]],"down":[4,4],"shared":{"gate":[4,4,4,4],"up":[4,4,4,4],"down":4}}}}"#;
    write_manifest(&fo_dir, "bit400", m);
    let fo = exlr8::open_manifest(&fo_dir, Some("bit400")).unwrap();
    let g0 = "model.language_model.layers.0.linear_attn.dt_bias";
    let a3 = "model.language_model.layers.3.self_attn.q_norm.weight";
    cf(
        &fo,
        &[
            ("model.language_model.embed_tokens.weight", [1.0, 2.0]),
            ("lm_head.weight", [3.0, 4.0]),
            ("model.language_model.norm.weight", [0.5, 0.25]),
            (g0, [0.1, 0.2]),
            (a3, [0.3, 0.4]),
            ("audio_decoder_mtp_shared.layers.0.enorm.weight", [0.5, 0.6]),
            ("audio_decoder_mtp.layers.0.hnorm.weight", [0.7, 0.8]),
            (cb, [0.9, 1.1]),
        ],
    );
    assert_eq!(form_name(&fo, gate), "trellis_k4_pmcgx");
    assert_eq!(form_name(&fo, shared_gate), "trellis_k4_pmcgx_rot");
    // Dense manifest overrides fail closed on multi-group layouts.
    let bad_meta = r#"{"layers":{"0":{"gate":4,"up":4,"down":4}}}"#;
    write_meta(
        &dir.join("manifests/exlr8-manifest-badqh.safetensors"),
        &[("format", "exlr8-v4-manifest"), ("manifest", bad_meta)],
        &[("dense.L000.self_attn.q_proj.k4.suh", "F16", vec![128], side)],
    );
    let err = opened(&dir).manifest("badqh").err().unwrap();
    assert!(err.to_string().contains("multi-group"), "{err}");
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn group_profiles() {
    check_group_profiles();
    check_mtp_extra();
    check_qwen4_groups();
    check_dit_groups();
}

/// Each `want` name loads unchanged. The last is dense.
fn check_vocab_names(meta: &[(&str, &str)], want: &[(&str, [f32; 2])], extra: &[Tensor]) {
    let d = tessera_testkit::Scratch::new(&format!("exlr8-vocab-{}", want[0].0));
    let mut ts: Vec<_> = want.iter().map(|(n, v)| f32t(n, v)).collect();
    let dense = ts.pop().unwrap();
    ts.extend(extra.iter().cloned());
    write_meta(&d.join("dense/exlr8-vocab.safetensors"), meta, &ts);
    write_meta(&d.join("dense/exlr8-dense-000.safetensors"), meta, &[dense]);
    let release = opened(&d);
    let names: Vec<String> = release.slices().into_iter().map(|s| s.name).collect();
    assert!(!names.iter().any(|n| n.starts_with("model.")), "{names:?}");
    for (n, v) in want {
        assert!(names.iter().any(|x| x == n), "missing {n} in {names:?}");
        assert_eq!(release.floats(n).unwrap(), v, "{n}");
    }
}

#[test]
fn vocab_full_names() {
    let lm = [
        ("language_model.model.embed_tokens.weight", [1.0, 2.0]),
        ("language_model.model.norm.weight", [0.5, 0.25]),
        ("language_model.lm_head.weight", [3.0, 4.0]),
        (
            "language_model.model.layers.0.input_layernorm.weight",
            [1.5, 2.5],
        ),
    ];
    check_vocab_names(&[], &lm, &[]);
    let mistral5 = [
        ("mm_embeddings.tok_embeddings.weight", [1.0, 2.0]),
        ("norm.weight", [3.0, 4.0]),
        ("wide_residual_readout.0.weight", [5.0, 6.0]),
        ("output.weight", [7.0, 8.0]),
        ("layers.0.attention_norm.weight", [9.0, 10.0]),
    ];
    let rec = [("tok_embeddings.record", "U8", vec![2], vec![0, 0])];
    check_vocab_names(&[("tensor_prefix", "layers.")], &mistral5, &rec);
}

fn st<'a>(name: &'a str, dtype: &'a str, shape: &[usize], data: Vec<u8>) -> Tensor<'a> {
    (name, dtype, shape.to_vec(), data)
}

#[test]
fn exlr8_mtp_splits_3d() {
    check_exlr8_mtp_3d();
}

/// Standalone `dense/exlr8-mtp.safetensors` splits fused 3D experts.
fn check_exlr8_mtp_3d() {
    let dir = tessera_testkit::Scratch::new("exlr8_mtp_fused_3d");
    // Base EXLR8 vocab and dense shards with `model.language_model.` prefix.
    let emb: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0];
    let norm: Vec<f32> = vec![0.5, 1.5];
    let emb_name = "model.language_model.embed_tokens.weight";
    let vocab = st(emb_name, "BF16", &[2, 2], bf16_bytes(&emb));
    write(&dir.join("dense/exlr8-vocab.safetensors"), &[vocab]);
    let ln = "model.language_model.layers.0.input_layernorm.weight";
    let ln = [bf16t(ln, &norm)];
    write(&dir.join("dense/exlr8-dense.safetensors"), &ln);
    // Standalone MTP shard with fused `gate_up_proj` and bare `down_proj`.
    let fc: Vec<f32> = vec![10.0, 20.0, 30.0, 40.0];
    let gate_up: Vec<f32> = (0..16).map(|i| (i + 1) as f32).collect();
    let down: Vec<f32> = (0..8).map(|i| (i + 100) as f32).collect();
    let ex = "mtp.layers.0.mlp.experts.";
    let (gu, dn) = (format!("{ex}gate_up_proj"), format!("{ex}down_proj"));
    write(
        &dir.join("dense/exlr8-mtp.safetensors"),
        &[
            st("mtp.fc_hidden.weight", "BF16", &[2, 2], bf16_bytes(&fc)),
            st(&gu, "BF16", &[2, 4, 2], bf16_bytes(&gate_up)),
            st(&dn, "BF16", &[2, 2, 2], bf16_bytes(&down)),
        ],
    );
    let off = tessera_checkpoint::open(&dir, None).unwrap();
    let names: Vec<String> = off.slices().into_iter().map(|s| s.name).collect();
    let tv = dir.join("tv.safetensors");
    std::fs::copy(dir.join("dense/exlr8-vocab.safetensors"), &tv).unwrap();
    let vocab = exlr8::open_with_vocab(&dir, None, Some(&tv)).unwrap();
    for other in [vocab, exlr8::open_width(&dir, None, 3, None).unwrap()] {
        let got: Vec<String> = other.slices().into_iter().map(|s| s.name).collect();
        assert_eq!(got, names);
    }
    let has = |n: &str| names.iter().any(|k| k == n);
    for p in ["gate_proj", "up_proj", "down_proj"] {
        assert!(has(&format!("{ex}{p}.weight")), "{p}");
    }
    assert!(has(emb_name) && has("mtp.fc_hidden.weight") && !has(&gu) && !has(&dn));
    // Split gate (rows 0..2) and up (rows 2..4).
    let fl = |n: &str| off.floats(n).unwrap();
    let gate_w = format!("{ex}gate_proj.weight");
    assert_eq!(fl(&gate_w), [1.0, 2.0, 3.0, 4.0, 9.0, 10.0, 11.0, 12.0]);
    let up_w = format!("{ex}up_proj.weight");
    assert_eq!(fl(&up_w), [5.0, 6.0, 7.0, 8.0, 13.0, 14.0, 15.0, 16.0]);
    assert_eq!(fl(&format!("{ex}down_proj.weight")), down);
    assert_eq!(fl("mtp.fc_hidden.weight"), fc);
    assert_eq!(fl(emb_name), emb);
    // Sliced packed reads route cleanly through the Quant overlay.
    let e1_gate = off.packed_axes(&gate_w, (1, 1), (1, 1, 1)).unwrap();
    assert_eq!(e1_gate, bf16_bytes(&[11.0, 12.0]));
}
