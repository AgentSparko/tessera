//! Tests for FITQ 1.0 container parsing, verification, and Offer.

use crate::{FitqFile, open, ple_tables};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::PathBuf;
use tessera_checkpoint::{Offer, Stored};
use tessera_engine::F16;
use tessera_engine::fitq::{FITQ_MIX, FITQ_T3P5, FitqCode};
use tessera_engine::storage::Form;

fn sha_hex(b: &[u8]) -> String {
    let mut out = String::with_capacity(64);
    for byte in Sha256::digest(b) {
        use std::fmt::Write;
        let _ = write!(&mut out, "{byte:02x}");
    }
    out
}

type TensorEntry = (Map<String, Value>, BTreeMap<String, Vec<u8>>);

fn write_fitq(
    dir: &std::path::Path,
    file_name: &str,
    tensors: BTreeMap<String, TensorEntry>,
) -> PathBuf {
    let mut payload = Vec::new();
    let mut rec_map = Map::new();
    let mut sha_map = Map::new();
    for (tname, (mut rec, parts)) in tensors {
        let mut pmap = Map::new();
        let mut concat = Vec::new();
        for (pname, data) in parts {
            let aligned = payload.len().next_multiple_of(64);
            payload.resize(aligned, 0);
            let off = payload.len() as u64;
            payload.extend_from_slice(&data);
            concat.extend_from_slice(&data);
            pmap.insert(pname, json!([off, data.len() as u64]));
        }
        rec.insert("parts".into(), Value::Object(pmap));
        rec_map.insert(tname.clone(), Value::Object(rec));
        sha_map.insert(tname, Value::String(sha_hex(&concat)));
    }
    let t_json = serde_json::to_string(&Value::Object(sha_map.clone())).unwrap();
    let r_json = serde_json::to_string(&Value::Object(rec_map.clone())).unwrap();
    let w_hash = sha_hex(format!(r#"{{"tensor_sha256":{t_json},"tensors":{r_json}}}"#).as_bytes());
    let mut meta = Map::new();
    meta.insert(
        "names".into(),
        json!({
            "embedding": "model.embed_tokens.weight",
            "experts": "mlp.experts",
            "head": "lm_head.weight",
            "layers": "model.layers."
        }),
    );
    meta.insert("partial".into(), Value::Null);
    meta.insert("signature".into(), Value::String("0".repeat(64)));
    meta.insert("snapshot".into(), json!("1.0"));
    meta.insert("tensor_sha256".into(), Value::Object(sha_map));
    meta.insert("weights_sha256".into(), Value::String(w_hash));

    let mut top = Map::new();
    top.insert("format".into(), json!("FITQ"));
    top.insert("meta".into(), Value::Object(meta));
    top.insert("tensors".into(), Value::Object(rec_map));
    top.insert("version".into(), json!(1));
    let mut hdr = serde_json::to_string(&Value::Object(top)).unwrap();
    let sig = sha_hex(hdr.as_bytes());
    let zeros = "0".repeat(64);
    hdr = hdr.replacen(
        &format!(r#""signature":"{zeros}""#),
        &format!(r#""signature":"{sig}""#),
        1,
    );

    let mut hdr_bytes = hdr.into_bytes();
    let total_h = (16 + hdr_bytes.len()).next_multiple_of(64) - 16;
    hdr_bytes.resize(total_h, b' ');

    let mut out = Vec::with_capacity(16 + total_h + payload.len());
    out.extend_from_slice(b"FITQ");
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&(total_h as u64).to_le_bytes());
    out.extend_from_slice(&hdr_bytes);
    out.extend_from_slice(&payload);
    std::fs::create_dir_all(dir).unwrap();
    let path = dir.join(file_name);
    std::fs::write(&path, out).unwrap();
    path
}

fn packed_rec(
    code: FitqCode,
    n: usize,
    k: usize,
    rot_in: usize,
    rot_out: usize,
    sign_in: Option<&str>,
) -> (Map<String, Value>, BTreeMap<String, Vec<u8>>) {
    let mut m = Map::new();
    m.insert("L".into(), json!(code.state_bits()));
    m.insert("V".into(), json!(4));
    m.insert("centre".into(), json!(code.centre256() as f64 / 256.0));
    m.insert("code".into(), json!(code.name()));
    m.insert("effort".into(), json!("e=1"));
    m.insert("kS".into(), json!(code.ks()));
    m.insert("kind".into(), json!("packed"));
    m.insert("layer".into(), json!(0));
    m.insert("role".into(), json!("attn"));
    m.insert("rot_in".into(), json!(rot_in));
    m.insert("rot_out".into(), json!(rot_out));
    m.insert("shape".into(), json!([n, k]));
    m.insert("sign_in".into(), sign_in.map_or(Value::Null, |s| json!(s)));
    m.insert("unit".into(), json!(f32::from_bits(0x3E14_F4B8) as f64));
    let mut parts = BTreeMap::new();
    let mut srow = Vec::with_capacity(n * 2);
    for _ in 0..n {
        srow.extend_from_slice(&0x3555u16.to_le_bytes());
    }
    parts.insert("s_row".into(), srow);
    parts.insert("streams".into(), vec![0u8; code.stream_bytes(n, k)]);
    if rot_out > 1 {
        parts.insert("out_signs".into(), vec![0u8; n.div_ceil(32) * 4]);
    }
    (m, parts)
}

#[test]
fn fitq_offer_roundtrip() {
    let dir = tessera_testkit::scratch(&format!("fitq-offer-{}", std::process::id()));
    let mut tensors = BTreeMap::new();

    // Signs vector for K=32, rot_in=16.
    let mut sm = Map::new();
    sm.insert("block".into(), json!(16));
    sm.insert("kind".into(), json!("signs"));
    sm.insert("layer".into(), json!(0));
    sm.insert("n".into(), json!(32));
    sm.insert("role".into(), json!("signs"));
    sm.insert("shape".into(), json!([32]));
    let mut sp = BTreeMap::new();
    sp.insert("bits".into(), 0xA5A5_5A5Au32.to_le_bytes().to_vec());
    tensors.insert("L0.in.q".into(), (sm, sp));

    // Packed linear [32, 32].
    tensors.insert(
        "model.layers.0.self_attn.q_proj.weight".into(),
        packed_rec(FitqCode::T3p5, 32, 32, 16, 16, Some("L0.in.q")),
    );

    // Two mixed experts: gate_up [32, 32].
    tensors.insert(
        "model.layers.0.mlp.experts.0.gate_up".into(),
        packed_rec(FitqCode::T3p5, 32, 32, 16, 16, Some("L0.in.q")),
    );
    tensors.insert(
        "model.layers.0.mlp.experts.1.gate_up".into(),
        packed_rec(FitqCode::T4, 32, 32, 16, 16, Some("L0.in.q")),
    );

    // int8row embedding + PLE shard.
    let mut em = Map::new();
    em.insert("kind".into(), json!("int8row"));
    em.insert("layer".into(), json!(-1));
    em.insert("role".into(), json!("table"));
    em.insert("shape".into(), json!([2, 4]));
    let mut ep = BTreeMap::new();
    let s1 = F16::from(0.5f32).0.to_le_bytes();
    ep.insert("scale".into(), [s1, s1].concat());
    ep.insert("u8".into(), vec![130, 128, 126, 129, 128, 128, 128, 128]);
    tensors.insert(
        "model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight".into(),
        (em, ep),
    );

    let path = write_fitq(&dir, "model.fitq", tensors);
    let f = FitqFile::open(&path).unwrap();
    assert_eq!(f.records.len(), 5);

    let offer = open(&dir).unwrap();
    let slices = offer.slices();
    let q = slices
        .iter()
        .find(|s| s.name == "model.layers.0.self_attn.q_proj.weight")
        .unwrap();
    assert_eq!(q.stored, Stored::Form(&FITQ_T3P5));
    let q_bytes = offer.packed(&q.name).unwrap();
    assert!(FITQ_T3P5.fits_shape(&[32, 32], &q_bytes));
    let top = offer.packed_rows(&q.name, (0, 16)).unwrap();
    assert!(FITQ_T3P5.fits_shape(&[16, 32], &top));

    let gate = slices
        .iter()
        .find(|s| s.name == "model.layers.0.mlp.experts.gate_proj.weight")
        .unwrap();
    assert_eq!(gate.shape, vec![2, 16, 32]);
    assert_eq!(gate.stored, Stored::Form(&FITQ_MIX));
    let g_bytes = offer.packed(&gate.name).unwrap();
    assert!(FITQ_MIX.fits_shape(&[2, 16, 32], &g_bytes));

    let (shards, fmt, dim) = ple_tables(&dir, "model.layers.1.ple.ple_embedding")
        .unwrap()
        .unwrap();
    assert_eq!((shards.len(), dim), (1, 4));
    assert_eq!(fmt, tessera_engine::PleRowFormat::FitqInt8Row);
}
