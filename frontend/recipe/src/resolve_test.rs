use serde_json::{Value, json};
use tessera_script::{Limits, Script};

#[test]
fn resolve_vectors() {
    let doc: Value = serde_json::from_str(include_str!("resolve-vectors.json")).unwrap();
    let mut s = Script::load("resolve.js", crate::RESOLVE_JS, Limits::default()).unwrap();
    let eq = |id: &str, a: &Value, b: &Value, ks: &str| {
        for k in ks.split(',') {
            assert_eq!(a[k], b[k], "{id}: {k}");
        }
    };
    let (ov, ok) = (&doc["overlays"], "variant,role,below_target,label");
    let ck = "variant,role,below_target,kv_dtype,slots,kv_cache_tokens,max_model_len,need_bytes,host_bytes,headroom_bytes,recipe";
    for v in doc["vectors"].as_array().unwrap() {
        let id = v["id"].as_str().unwrap();
        let m = &doc["models"][v["model_ref"].as_str().unwrap()];
        let rs = v["overlay_refs"].as_array().unwrap();
        let ovs: Vec<_> = rs.iter().map(|r| &ov[r.as_str().unwrap()]).collect();
        let inp = json!({"model": m, "overlays": ovs, "machine": v["machine"], "ask": v["ask"]});
        let (got, exp) = (s.call("resolve", &inp, &mut []).unwrap(), &v["expect"]);
        eq(id, &got["machine"], exp, "ram_step,class");
        let go = got["options"].as_array().unwrap();
        let eo = exp["options"].as_array().unwrap();
        assert_eq!(go.len(), eo.len(), "{id}: opts");
        go.iter().zip(eo).for_each(|(g, w)| eq(id, g, w, ok));
        let (gc, wc) = (&got["chosen"], &exp["chosen"]);
        assert_eq!(gc.is_null(), wc.is_null(), "{id}: chosen null");
        if !wc.is_null() {
            eq(id, gc, wc, ck);
            for (k, x) in wc["components"].as_object().into_iter().flatten() {
                assert_eq!(gc["components"][k]["rung"], *x, "{id}: {k}");
            }
        }
        let ns = got["notes"].as_array().unwrap();
        for k in exp["note_kinds"].as_array().into_iter().flatten() {
            assert!(ns.iter().any(|n| n["kind"] == *k), "{id}: {k}");
        }
    }
    for v in doc["synthetic_machines"].as_array().unwrap() {
        let spec: crate::v2::Synthetic = serde_json::from_value(v["input"].clone()).unwrap();
        let want: crate::v2::Machine = serde_json::from_value(v["expect"].clone()).unwrap();
        let got = crate::v2::synthetic_machine(&spec).unwrap();
        assert_eq!(got, want, "{}", v["id"]);
    }
    let bad = json!({"model": {"schema": "2.1.0", "kind": "model", "model": {"id": "x"}, "variants": []}, "overlays": [], "machine": {"backend": "cuda"}, "ask": {}});
    let err = s.call("resolve", &bad, &mut []).unwrap_err().to_string();
    assert!(err.contains("newer resolver"), "{err}");
}

#[test]
fn v2_runtime() {
    use crate::v2::{Ask, Machine, check_overlay, classify, load_overlay, open_local, resolve};
    let doc: Value = serde_json::from_str(include_str!("resolve-vectors.json")).unwrap();
    let m = Machine {
        backend: "cuda".into(),
        device_arch: "sm_121".into(),
        device: "GB10".into(),
        nodes: 2,
        fabric: Some("ring".into()),
        shares_host_memory: true,
        device_memory_bytes: 128u64 << 30,
        host_memory_bytes: 128u64 << 30,
        room_bytes: 120u64 << 30,
        host_room_bytes: 120u64 << 30,
        tesserax: Some("0.8.2".into()),
    };
    let c = classify(&m).unwrap();
    assert_eq!(
        (c.ram_step, c.class.as_str()),
        (128, "cuda.sm_121.128g.2x.ring")
    );

    let dir = tessera_testkit::scratch("v2-local");
    std::fs::create_dir_all(&dir).unwrap();
    let model = &doc["models"]["demo-llm"];
    let base_ov = &doc["overlays"]["demo-llm"];
    std::fs::write(dir.join("model.json"), model.to_string()).unwrap();
    std::fs::write(dir.join("overlays.json"), base_ov.to_string()).unwrap();
    let extra_path = dir.join("extra.json");
    let extra_ov = json!({
        "schema": "2.0.0", "kind": "overlays", "model_id": "demo-llm",
        "overlays": {"cuda": {"serve": {"reuse_prefix": false}}}
    });
    std::fs::write(&extra_path, extra_ov.to_string()).unwrap();

    let bundle = open_local(&dir).unwrap().unwrap();
    let ov = load_overlay(&extra_path.display().to_string(), Some("demo-llm"), None).unwrap();
    let mut m1 = m.clone();
    (m1.nodes, m1.fabric) = (1, None);
    let out = resolve(
        &bundle,
        &[ov],
        &m1,
        &Ask {
            slots: Some(2),
            ..Ask::default()
        },
    )
    .unwrap();
    let r = out.recipe.as_ref().unwrap();
    assert_eq!(
        r.serve.get("reuse_prefix"),
        Some(&toml::Value::Boolean(false))
    );
    assert_eq!(r.serve.get("slots"), Some(&toml::Value::Integer(2)));

    let unsafe_ov = json!({"schema": "2.0.0", "kind": "overlays", "model_id": "demo-llm", "overlays": {"cuda": {"serve": {"host": "0.0.0.0"}}}});
    assert!(check_overlay(&unsafe_ov, "git+x").is_err());

    // Pinned kindling ref resolves v2 and falls back to v1.
    let cache = tessera_testkit::scratch("v2-cache");
    let pin = "0123456789abcdef0123456789abcdef01234567";
    let root = cache.join("kindling").join(pin);
    std::fs::create_dir_all(root.join("old/cuda/1x")).unwrap();
    std::fs::write(
        root.join("index.v2.json"),
        json!({"schema": "2.0.0", "models": {"demo-llm": model}}).to_string(),
    )
    .unwrap();
    std::fs::write(
        root.join("overlays.v2.json"),
        json!({"schema": "2.0.0", "overlays": {"demo-llm": base_ov}}).to_string(),
    )
    .unwrap();
    let v1_idx = json!({"recipes": [{"path": "old/cuda/1x", "model": "old", "count": 1, "status": "stable", "kindling": {"tessera": {"backend": "cuda", "bytes": 1000, "tesserax": ">=0.1.0"}}}]});
    std::fs::write(root.join("index.json"), v1_idx.to_string()).unwrap();
    std::fs::write(
        root.join("old/cuda/1x/recipe.toml"),
        "name = \"old\"\n[weights]\nhf = \"a/b@0123456789abcdef0123456789abcdef01234567\"\n",
    )
    .unwrap();
    let km = crate::kindling::Machine {
        backend: "cuda",
        arch: "sm_121",
        version: Some("0.8.2"),
        bytes: 96u64 << 30,
    };
    assert_eq!(
        crate::kindling::open(&format!("demo-llm@{pin}"), &km, Some(&cache))
            .unwrap()
            .name,
        "demo-llm"
    );
    assert_eq!(
        crate::kindling::open(&format!("old@{pin}"), &km, Some(&cache))
            .unwrap()
            .name,
        "old"
    );

    // v2 weights propagate magnet, revision, and extra_magnets.
    let mag =
        "magnet:?xt=urn:btmh:12200123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    let (draft, clip) = (
        "magnet:?xt=urn:btih:0123456789abcdef0123456789abcdef01234567",
        "magnet:?xt=urn:btih:fedcba9876543210fedcba9876543210fedcba98",
    );
    let p2p_model = json!({
        "schema": "2.0.0", "kind": "model",
        "model": {"id": "p2p", "native_max_model_len": 131072, "min_context": 32768, "target_context": 65536, "max_slots": 4},
        "kv": {"ladder": ["fp8"], "bytes_per_token": {"fp8": 1024}},
        "components": [{"name": "spec", "ladder": [{"name": "draft", "weights": {"extra_magnets": {"draft": draft}}, "size": {"device_bytes": 1000000}}]}],
        "variants": [{"name": "k4", "default": true, "weights": {"magnet": mag, "revision": "v1", "extra_magnets": {"clip": clip}}, "size": {"device_bytes": 10000000}}]
    });
    let p2p_ov = json!({"schema": "2.0.0", "kind": "overlays", "model_id": "p2p", "overlays": {"cuda": {"weights": {"revision": "v2", "extra_magnets": {"clip": null}}}}});
    let bad_ov = json!({"schema": "2.0.0", "kind": "overlays", "model_id": "p2p", "overlays": {"cuda": {"weights": {"magnet": "http://bad"}}}});
    assert!(check_overlay(&p2p_ov, "git+x").is_ok() && check_overlay(&bad_ov, "git+x").is_err());
    let pb = crate::v2::Bundle {
        model: p2p_model,
        overlays: vec![crate::v2::OverlayDoc {
            doc: p2p_ov,
            remote: true,
        }],
        dir: dir.clone(),
        remote: true,
        source: "kindling:p2p".into(),
        spec_backend: None,
        spec_count: None,
    };
    let pr = resolve(&pb, &[], &m1, &Ask::default())
        .unwrap()
        .recipe
        .unwrap();
    assert_eq!(
        (pr.weights.magnet.as_deref(), pr.weights.revision.as_deref()),
        (Some(mag), Some("v2"))
    );
    assert!(
        !pr.weights.extra_magnets.contains_key("clip")
            && pr.weights.extra_magnets["draft"] == draft
    );
}
