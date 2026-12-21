use crate::dflash_ple::resolve_target_vocab as resolve;
use tessera_checkpoint::{Error, Offer, Slice, Stored};
use tessera_engine::dflash::TargetVocab;

struct Mem(Vec<(Slice, Vec<u8>)>);

impl Mem {
    fn get(&self, n: &str) -> &(Slice, Vec<u8>) {
        self.0.iter().find(|(s, _)| s.name == n).unwrap()
    }
}

impl Offer for Mem {
    fn slices(&self) -> Vec<Slice> {
        self.0.iter().map(|(s, _)| s.clone()).collect()
    }
    fn floats(&self, n: &str) -> Result<Vec<f32>, Error> {
        Ok(self.get(n).1.iter().map(|&b| b as f32).collect())
    }
    fn float_rows(&self, _: &str, _: (usize, usize)) -> Result<Vec<f32>, Error> {
        unreachable!()
    }
    fn packed(&self, n: &str) -> Result<Vec<u8>, Error> {
        Ok(self.get(n).1.clone())
    }
    fn share_align(&self, _: &str) -> Option<[usize; 2]> {
        Some([64, 128])
    }
    fn packed_axis(&self, n: &str, ax: u32, (s, c): (usize, usize)) -> Result<Vec<u8>, Error> {
        let (sl, b) = self.get(n);
        assert_eq!(ax, 1);
        let cols = sl.shape[1];
        Ok((0..sl.shape[0])
            .flat_map(|r| b[r * cols + s..r * cols + s + c].iter().copied())
            .collect())
    }
}

#[test]
fn target_vocab_resolution() {
    let d = tessera_testkit::Scratch::new("tv-res");
    let (tgt, drf, f) = (d.join("tgt"), d.join("drf"), "t/v.safetensors");
    let put = |p: std::path::PathBuf, b: &[u8]| {
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(&p, b).unwrap();
        p
    };
    let base = put(tgt.join("dense/exlr8-vocab.safetensors"), b"stock-vocab");
    let over = put(drf.join(f), b"override-vocab");
    let hb = "8cdbbb887e6604579c05941332ebc06ccea9c25e1769ed663a3db2d28015ee31";
    let ho = "5e18054ddb1d27cab7a67ac326d1f29869915398aaed33f622bb960f6bef3447";
    let sc = tgt.join("hashes/dense/exlr8-vocab.safetensors.sha256");
    put(sc, hb.as_bytes());
    let mk = |file: &str, sha256: &str, base_sha256: &str| TargetVocab {
        file: file.into(),
        sha256: sha256.into(),
        base_sha256: base_sha256.into(),
    };
    assert_eq!(resolve(&tgt, &drf, &drf, &mk(f, ho, hb)).unwrap(), over);
    assert_eq!(std::fs::read(&base).unwrap(), b"stock-vocab");
    let (sub, z) = (drf.join("drafter"), "0".repeat(64));
    put(sub.join(f), b"drafter-own-vocab");
    assert_eq!(resolve(&tgt, &sub, &drf, &mk(f, ho, hb)).unwrap(), over);
    for (tv, w) in [
        (mk(f, ho, &z), "base"),
        (mk(f, &z, hb), "override"),
        (mk("x", ho, hb), "not found"),
    ] {
        let msg = resolve(&tgt, &drf, &drf, &tv).unwrap_err().to_string();
        assert!(msg.contains(w), "{msg}");
    }
    let (h, n, dr) = (d.join("hf-headers"), "exlr8-vocab.safetensors", "drafter");
    let (v, a, b, c) = (put(h.join(n), b"h"), h.join("b"), h.join("r"), h.join("s"));
    assert_eq!(resolve(&h, &h, &h, &mk(n, &z, &z)).unwrap(), v);
    put(a.join(dr).join(f), b"d");
    for (r, w) in [
        (&a, put(a.join(f), b"r")),
        (&b, put(b.join(f), b"r")),
        (&c, put(c.join(dr).join(f), b"s")),
    ] {
        assert_eq!(resolve(&h, &r.join(dr), r, &mk(f, &z, &z)).unwrap(), w);
    }
    let e = resolve(&h, &h.join(dr), &h, &mk(n, &z, &z)).unwrap_err();
    assert!(e.to_string().contains("not found"), "{e}");
}

#[test]
fn read_d2t_checks() {
    use crate::dflash_ple::read_d2t;
    let (d, empty) = (tessera_testkit::Scratch::new("d2t"), Mem(Vec::new()));
    let put = |dt: &str, raw: &[u8]| {
        let s = format!(
            r#"{{"d2t":{{"dtype":"{dt}","shape":[3],"data_offsets":[0,{}]}}}}"#,
            raw.len()
        );
        let mut h = s.into_bytes();
        h.resize(h.len().next_multiple_of(8), b' ');
        std::fs::write(
            d.join("d2t.safetensors"),
            [(h.len() as u64).to_le_bytes().as_slice(), &h, raw].concat(),
        )
        .unwrap();
    };
    let b = |xs: &[u32]| xs.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
    let i = |xs: &[i32]| xs.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
    let l = |xs: &[i64]| xs.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
    for (dt, raw, ok) in [
        ("U32", b(&[2, 9, 15]), Some(vec![2, 9, 15])),
        ("I32", i(&[1, 4, 8]), Some(vec![1, 4, 8])),
        ("I32", i(&[1, -1, 8]), None),
        ("I64", l(&[0, 7, 14]), Some(vec![0, 7, 14])),
    ] {
        put(dt, &raw);
        assert_eq!(read_d2t(&d, &empty, 3, 16).ok(), ok);
    }
    put("U32", &b(&[2, 9, 15]));
    assert!(read_d2t(&d, &empty, 3, 15).is_err() && read_d2t(&d, &empty, 4, 16).is_err());
}

#[test]
fn overlay_d2t_head() {
    use crate::dflash::Overlay;
    let mk = |n: &str, r: usize, c: usize, k: u8| {
        let sl = Slice {
            name: n.into(),
            shape: vec![r, c],
            stored: Stored::BF16,
        };
        (sl, (0..r * c).map(|i| k + i as u8).collect())
    };
    let (h, e) = ("lm_head.weight", "embed_tokens.weight");
    let (tgt, drf) = (
        Mem(vec![mk(e, 6, 4, 100), mk(h, 6, 4, 0)]),
        Mem(vec![mk("norm.weight", 1, 4, 50)]),
    );
    let ov = Overlay::with_d2t(&drf, &tgt, Some(&[5, 1, 3]));
    let sh = |n: &str| ov.slices().into_iter().find(|s| s.name == n).unwrap().shape;
    assert_eq!((sh(h), sh(e)), (vec![3, 4], vec![6, 4]));
    assert_eq!(
        ov.floats(h).unwrap(),
        [20., 21., 22., 23., 4., 5., 6., 7., 12., 13., 14., 15.]
    );
    assert_eq!(
        ov.float_rows(h, (1, 2)).unwrap(),
        [4., 5., 6., 7., 12., 13., 14., 15.]
    );
    assert_eq!(
        ov.packed(h).unwrap(),
        [20, 21, 22, 23, 4, 5, 6, 7, 12, 13, 14, 15]
    );
    assert_eq!(
        ov.packed_rows(h, (0, 2)).unwrap(),
        [20, 21, 22, 23, 4, 5, 6, 7]
    );
    assert_eq!(
        ov.packed_axis(h, 1, (1, 2)).unwrap(),
        [21, 22, 5, 6, 13, 14]
    );
    assert_eq!(
        ov.packed_axes(h, (1, 2), (1, 2, 2)).unwrap(),
        [6, 7, 14, 15]
    );
    assert!(ov.raw_span(h).unwrap().is_none());
    let own = Mem(vec![mk(h, 3, 4, 90)]);
    assert_eq!(
        Overlay::with_d2t(&own, &tgt, Some(&[5, 1, 3]))
            .packed(h)
            .unwrap()[0],
        90
    );
    assert_eq!(ov.share_align(h), Some([1, 128]));
    assert_eq!(ov.share_align(e), Some([64, 128]));
}

#[test]
fn mistral5_target_spec() {
    use tessera_bundle_core::{Overrides, testing::slice};
    let dir = tessera_testkit::Scratch::new("dflash-mistral5-spec");
    let params = r#"{"dim":3072,"vocab_size":262144,"n_heads":16,"n_kv_heads":1,"head_dim":256,"hidden_dim":12288,"norm_eps":1e-5,"hybrid_layer_pattern":"M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-","gdp":{"n_qk_heads":24,"n_v_heads":24,"qk_head_dim":128,"v_head_dim":64},"dsa":{"n_heads":4,"head_dim":128,"topk":2048},"moe":{"num_experts":512,"num_experts_per_tok":10,"expert_hidden_dim":4096,"expert_latent_dim":768},"residual":{"wide_residual":{"num_residuals":3}}}"#;
    std::fs::write(dir.join("params.json"), params).unwrap();
    let spec = crate::dflash_ple::target_spec(&dir, &Overrides::default()).unwrap();
    assert_eq!(
        (spec.vocab, spec.hidden, spec.layers, spec.tied),
        (262_144, 3072, 40, false)
    );
    assert!(!crate::dflash_ple::target_mixes(&dir, &Overrides::default()).unwrap());
    let rules = crate::dflash_ple::shared_rules(&[
        slice(
            "mm_embeddings.tok_embeddings.weight",
            [262_144, 3072],
            Stored::BF16,
        ),
        slice("output.weight", [262_144, 3072], Stored::BF16),
    ]);
    assert!(rules.contains(&("embed".into(), "mm_embeddings.tok_embeddings".into())));
    assert!(rules.contains(&("head".into(), "output".into())));
}
