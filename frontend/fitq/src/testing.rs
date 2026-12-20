//! FITQ fixture builders that tests share.

use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use tessera_engine::fitq::FitqCode;

/// One tensor record and its parts.
pub type TensorEntry = (Map<String, Value>, BTreeMap<String, Vec<u8>>);

fn sha_hex(b: &[u8]) -> String {
    let mut out = String::with_capacity(64);
    for byte in Sha256::digest(b) {
        use std::fmt::Write;
        let _ = write!(&mut out, "{byte:02x}");
    }
    out
}

/// Writes FITQ tensors to a container file.
pub fn write_fitq(dir: &Path, file_name: &str, tensors: BTreeMap<String, TensorEntry>) -> PathBuf {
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

/// Builds one packed FITQ tensor record.
pub fn packed_rec(
    code: FitqCode,
    n: usize,
    k: usize,
    rot_in: usize,
    rot_out: usize,
    sign_in: Option<&str>,
) -> TensorEntry {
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
