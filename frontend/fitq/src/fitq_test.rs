//! Tests for FITQ 1.0 container parsing, verification, and Offer.

use crate::testing::{packed_rec, write_fitq};
use crate::{FitqFile, open, ple_tables};
use serde_json::{Map, Value, json};
use std::collections::BTreeMap;
use tessera_checkpoint::{Offer, Stored};
use tessera_engine::F16;
use tessera_engine::fitq::{FITQ_MIX, FITQ_T3P5, FitqCode};
use tessera_engine::storage::Form;

#[test]
fn fitq_share_align() {
    let dir = tessera_testkit::scratch(&format!("fitq-align-{}", std::process::id()));
    let (mut t, pr, t3) = (BTreeMap::new(), packed_rec, FitqCode::T3p5);
    let obj = |v: Value| v.as_object().unwrap().clone();
    let b = |p: &str, n: usize| BTreeMap::from([(p.into(), vec![0u8; n])]);
    let s = json!({"block":128,"kind":"signs","layer":0,"n":256,"role":"signs","shape":[256]});
    t.insert("S".into(), (obj(s), b("bits", 32)));
    t.insert("q".into(), pr(t3, 256, 256, 128, 128, Some("S")));
    let (mut r, mut p) = pr(FitqCode::Plain8, 256, 256, 128, 128, Some("S"));
    r.insert("kind".into(), json!("plain8"));
    let u = p.remove("streams").unwrap();
    p.insert("u8".into(), u);
    t.insert("o".into(), (r, p));
    t.insert("k".into(), pr(t3, 256, 256, 128, 16, Some("S")));
    t.insert("v".into(), pr(t3, 32, 32, 1, 1, None));
    let e = json!({"kind":"exact","dtype":"F32","layer":0,"role":"norm","shape":[16]});
    t.insert("n".into(), (obj(e), b("data", 64)));
    for i in 0..2 {
        let pre = format!("model.layers.0.mlp.experts.{i}");
        for k in ["gate_up", "down"] {
            t.insert(format!("{pre}.{k}"), pr(t3, 256, 256, 128, 128, Some("S")));
        }
    }
    write_fitq(&dir, "model.fitq", t);
    let (o, a) = (open(&dir).unwrap(), Some([128, 128]));
    for (n, w) in [("q", a), ("o", a), ("k", Some([16, 128]))] {
        assert_eq!(o.share_align(n), w, "{n}");
    }
    assert_eq!(o.share_align("v"), Some([16, 16]));
    assert!(o.share_align("n").is_none());
    for k in ["gate_proj", "up_proj", "down_proj"] {
        let n = format!("model.layers.0.mlp.experts.{k}.weight");
        assert_eq!(o.share_align(&n), a, "{n}");
    }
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
