use crate::exlr8_fixture::{Entry, Tensor, bf16_bytes, bf16t, floats, refs, write as write_st};
use crate::quant::{Quant, Scheme};
use crate::{File, Offer, Shards, Stored};
use tessera_engine::storage::Form;
use tessera_engine::{E4M3, block};
use tessera_testkit::Scratch;

fn spec<'a>(name: &'a str, dtype: &'a str, shape: &[usize], data: Vec<u8>) -> Tensor<'a> {
    (name, dtype, shape.to_vec(), data)
}

/// Builds a safetensors directory with optional `config.json`.
fn stage_dir(tag: &str, config: Option<&str>, tensors: &[Tensor<'_>]) -> Scratch {
    let dir = Scratch::new(&format!("quant_{tag}"));
    if let Some(cfg) = config {
        std::fs::write(dir.join("config.json"), cfg).unwrap();
    }
    write_st(&dir.join("model.safetensors"), tensors);
    dir
}

/// Splits interleaved block bytes into `(head, scales, codes)`.
fn split_blocks(p: &[u8], h: usize, scale: usize, code: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let (mut scales, mut codes) = (Vec::new(), Vec::new());
    for g in p[h..].chunks_exact(scale + code) {
        scales.extend_from_slice(&g[..scale]);
        codes.extend_from_slice(&g[scale..]);
    }
    (p[..h].to_vec(), scales, codes)
}

fn sample_data(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
            sign * (((i * 29 + 7) % 100) as f32 / 25.0)
        })
        .collect()
}

fn verify_block_pair(offer: &dyn Offer, name: &str, want: &[u8], row_bytes: usize, head: usize) {
    assert_eq!(offer.packed(name).unwrap(), want);
    let mut want_rows = want[..head].to_vec();
    want_rows.extend_from_slice(&want[head + row_bytes..head + 3 * row_bytes]);
    assert_eq!(offer.packed_rows(name, (1, 2)).unwrap(), want_rows);
    assert_eq!(offer.packed_axis(name, 0, (1, 2)).unwrap(), want_rows);
    assert!(offer.filed(name).is_none());
}

#[test]
fn parses_quant_schemes() {
    assert_eq!(
        Scheme::parse(
            r#"{"quantization_config":{"quant_method":"fp8","weight_block_size":[128,128]}}"#
        ),
        Some(Scheme::Fp8 {
            block: Some([128, 128])
        })
    );
    assert_eq!(
        Scheme::parse(r#"{"text_config":{"quantization_config":{"quant_method":"mxfp4"}}}"#),
        Some(Scheme::MxFp4)
    );
    assert_eq!(
        Scheme::parse(
            r#"{"quantization_config":{"quant_method":"modelopt","quant_algo":"NVFP4"}}"#
        ),
        Some(Scheme::NvFp4)
    );
    assert_eq!(
        Scheme::parse(r#"{"quantization_config":{"quant_method":"compressed-tensors"}}"#),
        Some(Scheme::Mixed)
    );
    assert_eq!(
        Scheme::parse_hf_quant(r#"{"quantization":{"quant_algo":"MIXED_PRECISION"}}"#),
        Some(Scheme::Mixed)
    );
    assert_eq!(
        Scheme::parse_hf_quant(r#"{"quantization":{"quant_algo":"NVFP4"}}"#),
        Some(Scheme::NvFp4)
    );
    assert_eq!(Scheme::parse(r#"{"hidden_size":64}"#), None);
}

#[test]
fn pairs_quant_forms() {
    let vals = sample_data(4 * 64);
    let mxfp8_want = block::MXFP8.pack(&vals);
    let (_, mx8_s, mx8_c) = split_blocks(&mxfp8_want, 0, 1, 32);
    let mxfp4_want = block::MXFP4.pack(&vals);
    let (_, mx4_s, mx4_c) = split_blocks(&mxfp4_want, 0, 1, 16);
    let nvfp4_want = block::NVFP4.pack(&vals);
    let (nv_h, nv_s, nv_c) = split_blocks(&nvfp4_want, 4, 1, 8);
    let inv_head = (1.0f32 / f32::from_le_bytes(nv_h.clone().try_into().unwrap()))
        .to_le_bytes()
        .to_vec();
    let fp8_codes: Vec<u8> = (0..4 * 4).map(|i| E4M3::from((i as f32) - 7.5).0).collect();
    let scales = [0.5f32, 2.0, 1.5, 0.25];
    let fp8_scales = floats(&scales);
    let norm = bf16_bytes(&[1.0, 2.0, 3.0, 4.0]);
    let cfg = r#"{"quantization_config":{"quant_method":"compressed-tensors"}}"#;
    let dir = stage_dir(
        "mixed",
        Some(cfg),
        &[
            spec("l0.q_proj.weight", "F8_E4M3", &[4, 64], mx8_c),
            spec("l0.q_proj.weight_scale", "U8", &[4, 2], mx8_s),
            spec("l0.k_proj_blocks", "U8", &[4, 2, 16], mx4_c),
            spec("l0.k_proj_scales", "U8", &[4, 2], mx4_s),
            spec("l0.v_proj.weight_packed", "U8", &[4, 32], nv_c.clone()),
            spec("l0.v_proj.weight_scale", "F8_E4M3", &[4, 4], nv_s.clone()),
            spec("l0.v_proj.weight_scale_2", "F32", &[1], nv_h),
            spec("l0.o_proj.weight", "U8", &[4, 32], nv_c),
            spec("l0.o_proj.weight_scale", "F8_E4M3", &[4, 4], nv_s),
            spec("l0.o_proj.weight_global_scale", "F32", &[1], inv_head),
            spec("l0.gate_proj.weight", "F8_E4M3", &[4, 4], fp8_codes.clone()),
            spec("l0.gate_proj.weight_scale_inv", "F32", &[2, 2], fp8_scales),
            spec("l0.norm.weight", "BF16", &[4], norm.clone()),
        ],
    );
    let offer = crate::open(&dir, None).unwrap();
    let slices = offer.slices();
    let find = |n: &str| slices.iter().find(|s| s.name == n).unwrap().clone();
    assert_eq!(slices.len(), 6);
    assert_eq!(find("l0.q_proj.weight").stored, Stored::Form(&block::MXFP8));
    assert_eq!(find("l0.k_proj.weight").stored, Stored::Form(&block::MXFP4));
    assert_eq!(find("l0.v_proj.weight").stored, Stored::Form(&block::NVFP4));
    assert_eq!(find("l0.o_proj.weight").stored, Stored::Form(&block::NVFP4));
    assert_eq!(find("l0.gate_proj.weight").stored, Stored::BF16);
    assert_eq!(find("l0.norm.weight").stored, Stored::BF16);
    assert_eq!(find("l0.k_proj.weight").shape, vec![4, 64]);
    assert_eq!(find("l0.v_proj.weight").shape, vec![4, 64]);
    verify_block_pair(&*offer, "l0.q_proj.weight", &mxfp8_want, 2 * 33, 0);
    verify_block_pair(&*offer, "l0.k_proj.weight", &mxfp4_want, 2 * 17, 0);
    verify_block_pair(&*offer, "l0.v_proj.weight", &nvfp4_want, 4 * 9, 4);
    assert_eq!(
        offer.floats("l0.o_proj.weight").unwrap(),
        block::NVFP4.unpack_all(&nvfp4_want)
    );
    let col_share = offer.packed_axis("l0.q_proj.weight", 1, (32, 32)).unwrap();
    let want_col = block::MXFP8
        .share(&mxfp8_want, [4, 64, 1], [32, 32])
        .unwrap();
    assert_eq!(col_share, want_col);
    let got_fp8 = offer.floats("l0.gate_proj.weight").unwrap();
    let want_fp8: Vec<f32> = (0..16)
        .map(|i| f32::from(E4M3(fp8_codes[i])) * scales[(i / 4 / 2) * 2 + (i % 4) / 2])
        .collect();
    assert_eq!(got_fp8, want_fp8);
    assert_eq!(
        offer.packed_rows("l0.gate_proj.weight", (2, 2)).unwrap(),
        bf16_bytes(&want_fp8[8..16])
    );
    assert!(offer.filed("l0.norm.weight").is_some());
    assert_eq!(offer.packed("l0.norm.weight").unwrap(), norm);
    let df = |n| offer.is_decoded_float(n);
    assert_eq!(
        (
            df("l0.gate_proj.weight"),
            df("l0.q_proj.weight"),
            df("l0.v_proj.weight"),
            df("l0.norm.weight")
        ),
        (true, false, false, false)
    );
    // Direct `Quant::new` with explicit `Scheme::Fp8`.
    let shards = Shards::from_files(vec![File::open(&dir.join("model.safetensors")).unwrap()]);
    let fp8_only = Quant::new(
        shards,
        Scheme::Fp8 {
            block: Some([2, 2]),
        },
    );
    assert_eq!(fp8_only.floats("l0.gate_proj.weight").unwrap(), want_fp8);
}

#[test]
fn pairs_split_gguf_blocks() {
    let vals = sample_data(4 * 64);
    let q4_want = block::Q4_0.pack(&vals);
    let (_, q4_s, q4_c) = split_blocks(&q4_want, 0, 2, 16);
    let q8_want = block::Q8_0.pack(&vals);
    let (_, q8_s, q8_c) = split_blocks(&q8_want, 0, 2, 32);
    let dir = stage_dir(
        "gguf_split",
        None,
        &[
            spec("l0.q_proj.weight.qs", "U8", &[4, 32], q4_c),
            spec("l0.q_proj.weight.sc", "F16", &[4, 2], q4_s),
            spec("l0.k_proj.weight.q8", "I8", &[4, 64], q8_c),
            spec("l0.k_proj.weight.sc", "F16", &[4, 2], q8_s),
        ],
    );
    let offer = crate::open(&dir, None).unwrap();
    let slices = offer.slices();
    let find = |n: &str| slices.iter().find(|s| s.name == n).unwrap().clone();
    assert_eq!(slices.len(), 2);
    assert_eq!(find("l0.q_proj.weight").stored, Stored::Form(&block::Q4_0));
    assert_eq!(find("l0.k_proj.weight").stored, Stored::Form(&block::Q8_0));
    assert_eq!(find("l0.q_proj.weight").shape, vec![4, 64]);
    verify_block_pair(&*offer, "l0.q_proj.weight", &q4_want, 2 * 18, 0);
    verify_block_pair(&*offer, "l0.k_proj.weight", &q8_want, 2 * 34, 0);
    assert_eq!(
        offer.floats("l0.q_proj.weight").unwrap(),
        block::Q4_0.unpack_all(&q4_want)
    );
}

#[test]
fn fp8_parallel_matches_scalar() {
    // Exceeds PARALLEL_ELEMS with non-multiple block edges.
    let (rows, cols, bm, bk) = (260usize, 260usize, 128usize, 128usize);
    let codes: Vec<u8> = (0..rows * cols)
        .map(|i| ((i * 53 + 17) & 0xff) as u8)
        .collect();
    let (sm, sk) = (rows.div_ceil(bm), cols.div_ceil(bk));
    let scales: Vec<f32> = (0..sm * sk).map(|i| 0.25 + (i % 7) as f32 * 0.25).collect();
    let scale_bytes = floats(&scales);
    let cfg = r#"{"quantization_config":{"quant_method":"fp8","weight_block_size":[128,128]}}"#;
    let dir = stage_dir(
        "fp8_par",
        Some(cfg),
        &[
            spec("w.weight", "F8_E4M3", &[rows, cols], codes.clone()),
            spec("w.weight_scale_inv", "F32", &[sm, sk], scale_bytes),
        ],
    );
    let offer = crate::open(&dir, None).unwrap();
    let (c_ref, s_ref) = (codes.as_slice(), scales.as_slice());
    let want: Vec<f32> = (0..rows)
        .flat_map(|r| {
            let sr = (r / bm) * sk;
            (0..cols).map(move |c| f32::from(E4M3(c_ref[r * cols + c])) * s_ref[sr + c / bk])
        })
        .collect();
    let got_f32 = offer.floats("w.weight").unwrap();
    assert_eq!(got_f32.len(), want.len());
    for (a, b) in got_f32.iter().zip(&want) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    assert_eq!(offer.packed("w.weight").unwrap(), bf16_bytes(&want));
    let sub = offer.packed_rows("w.weight", (125, 135)).unwrap();
    assert_eq!(sub, bf16_bytes(&want[125 * cols..260 * cols]));
}

/// NVFP4 `(codes, scales, heads)` of two stacked experts.
fn stack_nvfp4(e0: &[f32], e1: &[f32]) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let (h0, s0, c0) = split_blocks(&block::NVFP4.pack(e0), 4, 1, 8);
    let (h1, s1, c1) = split_blocks(&block::NVFP4.pack(e1), 4, 1, 8);
    ([c0, c1].concat(), [s0, s1].concat(), [h0, h1].concat())
}

/// Fused `gate_up_proj` and `down_proj` NVFP4 experts of `shape`.
fn nvfp4_experts(shape: [usize; 3], c: Vec<u8>, s: Vec<u8>, h: Vec<u8>) -> Vec<Entry> {
    let [e, rows, cols] = shape;
    let mut out = Vec::new();
    for p in ["m.experts.gate_up_proj", "m.experts.down_proj"] {
        out.extend([
            (p.to_string(), "U8", vec![e, rows, cols], c.clone()),
            (
                format!("{p}_scale"),
                "F8_E4M3",
                vec![e, rows, cols / 8],
                s.clone(),
            ),
            (format!("{p}_scale_2"), "F32", vec![e], h.clone()),
        ]);
    }
    out
}

/// Stages fused 3D NVFP4 experts, bare `down_proj` and aux scales.
fn stage_fused_modelopt() -> (Scratch, Vec<f32>, Vec<f32>) {
    let e0: Vec<f32> = (0..64).map(|i| (i as f32 - 20.0) * 0.04).collect();
    let e1: Vec<f32> = (0..64).map(|i| (i as f32 - 40.0) * 0.09).collect();
    let (c, s, h) = stack_nvfp4(&e0, &e1);
    let mx = block::MXFP8.pack(&e0);
    let (_, mx_s, mx_c) = split_blocks(&mx, 0, 1, 32);
    let aux = 1.0f32.to_le_bytes().to_vec();
    let cfg = r#"{"quantization_config":{"quant_method":"modelopt","quant_algo":"NVFP4"}}"#;
    let experts = nvfp4_experts([2, 4, 8], c, s, h);
    let mut tensors = refs(&experts);
    tensors.extend([
        spec("m.attn.weight", "F8_E4M3", &[2, 32], mx_c),
        spec("m.attn.weight_scale", "F8_E8M0", &[2, 1], mx_s),
        spec("m.attn.input_scale", "F32", &[], aux),
    ]);
    (stage_dir("fused_modelopt", Some(cfg), &tensors), e0, e1)
}

#[test]
fn splits_modelopt_experts() {
    let (dir, e0, e1) = stage_fused_modelopt();
    let offer = crate::open(&dir.join("model.safetensors"), None).unwrap();
    let slices = offer.slices();
    let find = |n: &str| slices.iter().find(|x| x.name == n).unwrap().clone();
    assert!(!slices.iter().any(|s| s.name == "m.attn.input_scale"));
    assert_eq!(find("m.experts.gate_proj.weight").shape, [2, 2, 16]);
    assert_eq!(find("m.experts.up_proj.weight").shape, [2, 2, 16]);
    assert_eq!(find("m.experts.down_proj.weight").shape, [2, 4, 16]);
    assert_eq!(find("m.attn.weight").stored, Stored::Form(&block::MXFP8));
    let up_e1 = offer.packed_axis("m.experts.up_proj.weight", 0, (1, 1));
    let want_e1 = block::NVFP4.unpack_all(&block::NVFP4.pack(&e1))[32..64].to_vec();
    assert_eq!(block::NVFP4.unpack_all(&up_e1.unwrap()), want_e1);
    let gate_all = offer.floats("m.experts.gate_proj.weight").unwrap();
    let want_g0 = &block::NVFP4.unpack_all(&block::NVFP4.pack(&e0))[..32];
    let want_g1 = &block::NVFP4.unpack_all(&block::NVFP4.pack(&e1))[..32];
    for (&got, &exp) in gate_all.iter().zip(want_g0.iter().chain(want_g1)) {
        assert!((got - exp).abs() <= 0.1, "{got} vs {exp}");
    }
}

#[test]
fn slices_packed_axes() {
    check_packed_axes();
}

fn check_packed_axes() {
    // BF16 fused 3D experts.
    let gate_up_vals: Vec<f32> = (0..4 * 8 * 16).map(|i| (i as f32 - 200.0) * 0.25).collect();
    let down_vals: Vec<f32> = (0..4 * 6 * 16).map(|i| (i as f32 - 150.0) * 0.5).collect();
    let (gu, dn) = (bf16_bytes(&gate_up_vals), bf16_bytes(&down_vals));
    let ts = [
        spec("m.experts.gate_up_proj", "BF16", &[4, 8, 16], gu),
        spec("m.experts.down_proj", "BF16", &[4, 6, 16], dn),
    ];
    let dir = stage_dir("packed_axes_bf16", None, &ts);
    let offer = crate::open(&dir.join("model.safetensors"), None).unwrap();
    let axes = |n: &str, outer, inner| offer.packed_axes(&format!("m.experts.{n}"), outer, inner);
    // Gate: EP experts 1..3, TP rows 1..3.
    let gate_2d = axes("gate_proj.weight", (1, 2), (1, 1, 2)).unwrap();
    let mut want_gate = Vec::new();
    for e in 1..3 {
        for r in 1..3 {
            let at = (e * 8 + r) * 16;
            want_gate.extend_from_slice(&gate_up_vals[at..at + 16]);
        }
    }
    assert_eq!(gate_2d, bf16_bytes(&want_gate));
    // Up: EP experts 2..4, TP rows 2..4.
    let up_2d = axes("up_proj.weight", (2, 2), (1, 2, 2)).unwrap();
    let mut want_up = Vec::new();
    for e in 2..4 {
        for r in 2..4 {
            let at = (e * 8 + 4 + r) * 16;
            want_up.extend_from_slice(&gate_up_vals[at..at + 16]);
        }
    }
    assert_eq!(up_2d, bf16_bytes(&want_up));
    // Down: EP experts 1..3, TP cols 4..12.
    let down_2d = axes("down_proj.weight", (1, 2), (2, 4, 8)).unwrap();
    let mut want_down = Vec::new();
    for e in 1..3 {
        for r in 0..6 {
            let at = (e * 6 + r) * 16 + 4;
            want_down.extend_from_slice(&down_vals[at..at + 8]);
        }
    }
    assert_eq!(down_2d, bf16_bytes(&want_down));
    // Out-of-bounds axis0 or inner axis fails cleanly.
    assert!(axes("gate_proj.weight", (3, 2), (1, 0, 2)).is_err());
    assert!(axes("down_proj.weight", (0, 2), (2, 12, 8)).is_err());
    // NVFP4 fused 3D experts with per-expert heads.
    let e0: Vec<f32> = (0..128).map(|i| (i as f32 - 40.0) * 0.03).collect();
    let e1: Vec<f32> = (0..128).map(|i| (i as f32 - 80.0) * 0.07).collect();
    let (c, s, h) = stack_nvfp4(&e0, &e1);
    let cfg = r#"{"quantization_config":{"quant_method":"modelopt","quant_algo":"NVFP4"}}"#;
    let experts = nvfp4_experts([2, 4, 16], c, s, h);
    let nv_dir = stage_dir("packed_axes_nvfp4", Some(cfg), &refs(&experts));
    let nv = crate::open(&nv_dir.join("model.safetensors"), None).unwrap();
    let want_e1 = block::NVFP4.unpack_all(&block::NVFP4.pack(&e1));
    let axes = |n: &str, outer, inner| nv.packed_axes(&format!("m.experts.{n}"), outer, inner);
    // Gate: expert 1, row 1..2.
    let g_cut = axes("gate_proj.weight", (1, 1), (1, 1, 1)).unwrap();
    assert_eq!(block::NVFP4.unpack_all(&g_cut), want_e1[32..64]);
    // Down: expert 1, block-aligned cols 16..32.
    let d_cut = axes("down_proj.weight", (1, 1), (2, 16, 16)).unwrap();
    let want_d: Vec<f32> = (0..4)
        .flat_map(|r| want_e1[r * 32 + 16..(r + 1) * 32].iter().copied())
        .collect();
    assert_eq!(block::NVFP4.unpack_all(&d_cut), want_d);
    // Unaligned NVFP4 inner slice returns whole bytes.
    let unaligned = axes("down_proj.weight", (1, 1), (2, 4, 8)).unwrap();
    assert_eq!(unaligned, nv.packed("m.experts.down_proj.weight").unwrap());
}

#[test]
fn exlr8_mtp_splits_3d() {
    check_exlr8_mtp_3d();
}

/// Standalone `dense/exlr8-mtp.safetensors` splits fused 3D experts.
fn check_exlr8_mtp_3d() {
    let dir = Scratch::new("exlr8_mtp_fused_3d");
    // Base EXLR8 vocab and dense shards with `model.language_model.` prefix.
    let emb: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0];
    let norm: Vec<f32> = vec![0.5, 1.5];
    let emb_name = "model.language_model.embed_tokens.weight";
    let vocab = spec(emb_name, "BF16", &[2, 2], bf16_bytes(&emb));
    write_st(&dir.join("dense/exlr8-vocab.safetensors"), &[vocab]);
    let ln = "model.language_model.layers.0.input_layernorm.weight";
    let ln = [bf16t(ln, &norm)];
    write_st(&dir.join("dense/exlr8-dense.safetensors"), &ln);
    // Standalone MTP shard with fused `gate_up_proj` and bare `down_proj`.
    let fc: Vec<f32> = vec![10.0, 20.0, 30.0, 40.0];
    let gate_up: Vec<f32> = (0..16).map(|i| (i + 1) as f32).collect();
    let down: Vec<f32> = (0..8).map(|i| (i + 100) as f32).collect();
    let ex = "mtp.layers.0.mlp.experts.";
    let (gu, dn) = (format!("{ex}gate_up_proj"), format!("{ex}down_proj"));
    write_st(
        &dir.join("dense/exlr8-mtp.safetensors"),
        &[
            spec("mtp.fc_hidden.weight", "BF16", &[2, 2], bf16_bytes(&fc)),
            spec(&gu, "BF16", &[2, 4, 2], bf16_bytes(&gate_up)),
            spec(&dn, "BF16", &[2, 2, 2], bf16_bytes(&down)),
        ],
    );
    let off = crate::open(&dir, None).unwrap();
    let names: Vec<String> = off.slices().into_iter().map(|s| s.name).collect();
    let has = |n: &str| names.iter().any(|k| k == n);
    assert!(has(emb_name));
    assert!(has("mtp.fc_hidden.weight"));
    assert!(has(&format!("{ex}gate_proj.weight")));
    assert!(has(&format!("{ex}up_proj.weight")));
    assert!(has(&format!("{ex}down_proj.weight")));
    assert!(!has(&gu));
    assert!(!has(&dn));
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

#[test]
fn pairs_ue8m0_mxfp4() {
    let cfg = r#"{"quantization_config":{"quant_method":"fp8","weight_block_size":[32,32],"scale_fmt":"ue8m0","expert_dtype":"fp4"}}"#;
    assert_eq!(
        Scheme::parse(cfg),
        Some(Scheme::MixedFp8 {
            block: Some([32, 32])
        })
    );
    let mut fp8_codes = vec![0u8; 64 * 64];
    for (i, b) in fp8_codes.iter_mut().enumerate() {
        *b = E4M3::from(((i % 13) as f32 - 6.0) * 0.5).0;
    }
    let fp8_scales = vec![126u8, 127, 128, 129];
    let vals = sample_data(4 * 64);
    let mx4_want = block::MXFP4.pack(&vals);
    let (_, mx4_s, mx4_c) = split_blocks(&mx4_want, 0, 1, 16);
    let dir = stage_dir(
        "ue8m0_mx4",
        Some(cfg),
        &[
            spec("l0.attn.weight", "F8_E4M3", &[64, 64], fp8_codes.clone()),
            spec("l0.attn.scale", "F8_E8M0", &[2, 2], fp8_scales.clone()),
            spec("l0.exp.weight", "I8", &[4, 32], mx4_c),
            spec("l0.exp.scale", "F8_E8M0", &[4, 2], mx4_s),
        ],
    );
    let offer = crate::open(&dir, None).unwrap();
    assert_eq!(offer.packed("l0.exp.weight").unwrap(), mx4_want);
    let attn = offer.packed("l0.attn.weight").unwrap();
    let row_b = 2 * 33;
    assert_eq!(attn.len(), 64 * row_b);
    let cut = offer.packed_rows("l0.attn.weight", (31, 2)).unwrap();
    assert_eq!(cut, attn[31 * row_b..33 * row_b]);
    assert_eq!(cut[0], 126);
    assert_eq!(cut[33], 127);
    assert_eq!(cut[row_b], 128);
    assert_eq!(cut[row_b + 33], 129);
}
