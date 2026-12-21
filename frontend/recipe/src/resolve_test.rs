use serde_json::{Value, json};
use std::fs;
use tessera_script::{Limits, Script};

#[test]
fn resolve_vectors() {
    let doc: Value = serde_json::from_str(include_str!("resolve-vectors.json")).unwrap();
    let mut s = Script::load("resolve.js", crate::RESOLVE_JS, Limits::default()).unwrap();
    let eq = |id: &str, a: &Value, b: &Value, ks: &str| {
        ks.split(',')
            .for_each(|k| assert_eq!(a[k], b[k], "{id}: {k}"));
    };
    fn arr<'a>(v: &'a Value, k: &str) -> &'a [Value] {
        v[k].as_array().unwrap()
    }
    let (ov, ok) = (&doc["overlays"], "variant,role,below_target,label");
    let mk = "ram_step,class,reserve_bytes,host_room_bytes";
    let ck = "variant,role,below_target,kv_dtype,slots,kv_cache_tokens,max_model_len,need_bytes,host_bytes,headroom_bytes,recipe";
    for v in arr(&doc, "vectors") {
        let id = v["id"].as_str().unwrap();
        let m = &doc["models"][v["model_ref"].as_str().unwrap()];
        let ovs: Vec<_> = arr(v, "overlay_refs")
            .iter()
            .map(|r| &ov[r.as_str().unwrap()])
            .collect();
        let inp = json!({"model": m, "overlays": ovs, "machine": v["machine"], "ask": v["ask"]});
        let (got, exp) = (s.call("resolve", &inp, &mut []).unwrap(), &v["expect"]);
        eq(id, &got["machine"], exp, mk);
        let (go, eo) = (arr(&got, "options"), arr(exp, "options"));
        assert_eq!(go.len(), eo.len(), "{id}: opts");
        go.iter().zip(eo).for_each(|(g, w)| eq(id, g, w, ok));
        let (ga, ea) = (arr(&got, "all_options"), arr(exp, "all_options"));
        assert_eq!(ga.len(), ea.len(), "{id}: all_options");
        ga.iter()
            .zip(ea)
            .for_each(|(g, w)| eq(id, g, w, "variant,role"));
        let (gc, wc) = (&got["chosen"], &exp["chosen"]);
        assert_eq!(gc.is_null(), wc.is_null(), "{id}: chosen null");
        if !wc.is_null() {
            eq(id, gc, wc, ck);
            for (k, x) in wc["components"].as_object().into_iter().flatten() {
                assert_eq!(gc["components"][k]["rung"], *x, "{id}: {k}");
            }
        }
        let ns = arr(&got, "notes");
        for k in exp["note_kinds"].as_array().into_iter().flatten() {
            assert!(ns.iter().any(|n| n["kind"] == *k), "{id}: {k}");
        }
    }
    for v in arr(&doc, "synthetic_machines") {
        let spec: crate::v2::Synthetic = serde_json::from_value(v["input"].clone()).unwrap();
        let want: crate::v2::Machine = serde_json::from_value(v["expect"].clone()).unwrap();
        assert_eq!(crate::v2::synthetic_machine(&spec).unwrap(), want);
    }
    for bad_ver in ["0.8.2-", "0.8.2+", "0.8.2+???", "0.8.2-01"] {
        let inp = json!({"model": doc["models"]["demo-llm"], "overlays": [], "machine": {"backend": "cuda", "device_arch": "sm_121", "shares_host_memory": true, "device_memory_bytes": 137438953472u64, "host_memory_bytes": 137438953472u64, "room_bytes": 133143986176u64, "tesserax": bad_ver}, "ask": {}});
        assert!(s.call("resolve", &inp, &mut []).unwrap()["chosen"].is_null());
    }
    for (ver, want) in [
        ("2.1.0", "newer resolver"),
        ("2.0.0-rc.1", "invalid schema"),
        ("2.0.0+build", "invalid schema"),
    ] {
        let bad = json!({"model": {"schema": ver, "kind": "model", "model": {"id": "x"}, "variants": []}, "overlays": [], "machine": {"backend": "cuda"}, "ask": {}});
        assert!(
            s.call("resolve", &bad, &mut [])
                .unwrap_err()
                .to_string()
                .contains(want),
            "{ver}"
        );
    }
    for (b, a) in [
        ("metal", ""),
        ("cuda", "sm_121"),
        ("rocm", "gfx1151"),
        ("host", ""),
    ] {
        let mut prev = 0u64;
        for g in [1, 4, 7, 8, 9, 12, 16, 24, 32, 48, 64, 96, 128, 256, 512] {
            let inp = json!({"backend": b, "device_arch": a, "memory_gib": g});
            let r = s.call("syntheticMachine", &inp, &mut []).unwrap()["room_bytes"]
                .as_u64()
                .unwrap();
            assert!(r >= prev, "{b}.{a}@{g}G: {prev}->{r}");
            prev = r;
        }
    }
}

#[test]
fn v2_runtime() {
    use crate::v2::{Ask, Machine, check_overlay, classify, load_overlay, open_local, resolve};
    let doc: Value = serde_json::from_str(include_str!("resolve-vectors.json")).unwrap();
    let m: Machine = serde_json::from_value(json!({"backend": "cuda", "device_arch": "sm_121", "device": "GB10", "nodes": 2, "fabric": "ring", "shares_host_memory": true, "device_memory_bytes": 128u64 << 30, "host_memory_bytes": 128u64 << 30, "room_bytes": 120u64 << 30, "host_room_bytes": 120u64 << 30, "tesserax": "0.8.2"})).unwrap();
    let c = classify(&m).unwrap();
    assert!(c.ram_step == 128 && c.class == "cuda.sm_121.128g.2x.ring");
    let dir = tessera_testkit::scratch("v2-local");
    fs::create_dir_all(&dir).unwrap();
    let (model, base_ov) = (&doc["models"]["demo-llm"], &doc["overlays"]["demo-llm"]);
    let wf = |p, s: String| fs::write(p, s).unwrap();
    wf(dir.join("model.json"), model.to_string());
    wf(dir.join("overlays.json"), base_ov.to_string());
    let extra_path = dir.join("extra.json");
    let extra_ov = json!({"schema": "2.0.0", "kind": "overlays", "model_id": "demo-llm", "overlays": {"cuda": {"serve": {"reuse_prefix": false}}}});
    wf(extra_path.clone(), extra_ov.to_string());
    let bundle = open_local(&dir).unwrap().unwrap();
    let ov = load_overlay(&extra_path.display().to_string(), Some("demo-llm"), None).unwrap();
    let mut m1 = m.clone();
    (m1.nodes, m1.fabric) = (1, None);
    let ask = Ask {
        slots: Some(2),
        ..Ask::default()
    };
    let r = resolve(&bundle, &[ov], &m1, &ask).unwrap().recipe.unwrap();
    assert_eq!(
        r.serve.get("reuse_prefix"),
        Some(&toml::Value::Boolean(false))
    );
    assert_eq!(r.serve.get("slots"), Some(&toml::Value::Integer(2)));
    let unsafe_ov = json!({"schema": "2.0.0", "kind": "overlays", "model_id": "demo-llm", "overlays": {"cuda": {"serve": {"host": "0.0.0.0"}}}});
    assert!(check_overlay(&unsafe_ov, "git+x").is_err());
    for bad in json!([{"serve":{"host":"0.0.0.0"}},{"weights":{"path":"/tmp/w"}},{"weights":{"hf":"acme/m@main"}},{"weights":{"magnet":"http://bad"}},{"weights":{"extra":{"evil":"a/b@0123456789abcdef0123456789abcdef01234567"}}}]).as_array().unwrap() {
        let ov = json!({"schema": "2.0.0", "kind": "overlays", "model_id": "demo-llm", "overlays": {"cuda": {"scoped": [{"for": {"variant": "k4"}, "components": {"spec": {"draft": bad}}}]}}});
        assert!(check_overlay(&ov, "git+x").is_err(), "{ov}");
    }
    let ok = json!({"schema": "2.0.0", "kind": "overlays", "model_id": "demo-llm", "overlays": {"cuda": {"scoped": [{"for": {"variant": "k4"}, "components": {"spec": {"draft": {"serve": {"mtp": 2}, "weights": {"hf": "acme/d@0123456789abcdef0123456789abcdef01234567"}}}}}]}}});
    assert!(check_overlay(&ok, "git+x").is_ok());
    // Pinned kindling ref resolves v2 and lists unknown models.
    let (cache, pin) = (
        tessera_testkit::scratch("v2-cache"),
        "0123456789abcdef0123456789abcdef01234567",
    );
    let root = cache.join("kindling").join(pin);
    fs::create_dir_all(&root).unwrap();
    let idx = json!({"schema": "2.0.0", "models": {"demo-llm": model}}).to_string();
    let ovs = json!({"schema": "2.0.0", "overlays": {"demo-llm": base_ov}}).to_string();
    wf(root.join("index.v2.json"), idx);
    wf(root.join("overlays.v2.json"), ovs);
    let km = crate::kindling::Machine {
        backend: "cuda",
        arch: "sm_121",
        version: Some("0.8.2"),
        bytes: 96u64 << 30,
        host_bytes: None,
        host_free_bytes: None,
    };
    let open = |id| crate::kindling::open(&format!("{id}@{pin}"), &km, Some(&cache));
    assert_eq!(open("demo-llm").unwrap().name, "demo-llm");
    assert!(
        open("missing")
            .unwrap_err()
            .to_string()
            .contains("models are demo-llm")
    );

    // v2 weights propagate magnet, revision, and extra_magnets.
    let mag =
        "magnet:?xt=urn:btmh:12200123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    let draft = "magnet:?xt=urn:btih:0123456789abcdef0123456789abcdef01234567";
    let clip = "magnet:?xt=urn:btih:fedcba9876543210fedcba9876543210fedcba98";
    let p2p_model = json!({"schema": "2.0.0", "kind": "model", "model": {"id": "p2p", "native_max_model_len": 131072, "min_context": 32768, "target_context": 65536, "max_slots": 4}, "kv": {"ladder": ["fp8"], "bytes_per_token": {"fp8": 1024}}, "components": [{"name": "spec", "ladder": [{"name": "draft", "weights": {"extra_magnets": {"draft": draft}}, "size": {"device_bytes": 1000000}}]}], "variants": [{"name": "k4", "default": true, "weights": {"magnet": mag, "revision": "v1", "extra_magnets": {"clip": clip}}, "size": {"device_bytes": 10000000}}]});
    let p2p_ov = json!({"schema": "2.0.0", "kind": "overlays", "model_id": "p2p", "overlays": {"cuda": {"weights": {"revision": "v2", "extra_magnets": {"clip": null}}}}});
    let bad_ov = json!({"schema": "2.0.0", "kind": "overlays", "model_id": "p2p", "overlays": {"cuda": {"weights": {"magnet": "http://bad"}}}});
    assert!(check_overlay(&p2p_ov, "git+x").is_ok() && check_overlay(&bad_ov, "git+x").is_err());
    let mut pb = crate::v2::Bundle {
        model: p2p_model,
        overlays: vec![crate::v2::OverlayDoc {
            doc: p2p_ov,
            remote: true,
        }],
        dir,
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

    // Explicit ask.variant filters unrelated variant notes in require_recipe.
    (pb.model, pb.overlays) = (model.clone(), vec![]);
    pb.model["variants"][0]["min_kv"] = json!("bf16");
    let mut small = m1.clone();
    (small.device_memory_bytes, small.room_bytes) = (18 << 30, 18 << 30);
    let ask: Ask = serde_json::from_value(json!({"variant": "k4", "kv_dtype": "fp8"})).unwrap();
    let msg =
        crate::v2::require_recipe(&resolve(&pb, &[], &small, &ask).unwrap(), "demo-llm", &ask)
            .unwrap_err()
            .to_string();
    assert!(
        msg.contains("does not fit") && !msg.contains("min_kv"),
        "{msg}"
    );

    // Local overlay cannot disable remote model validation.
    let loc = [crate::v2::OverlayDoc {
        doc: json!({"schema": "2.0.0", "kind": "overlays", "model_id": "demo-llm", "overlays": {"cuda": {"serve": {"host": "0.0.0.0"}}}}),
        remote: false,
    }];
    let def = Ask::default();
    pb.model = model.clone();
    let r = resolve(&pb, &loc, &m1, &def).unwrap().recipe.unwrap();
    assert!(r.serve.get("host").and_then(|v| v.as_str()) == Some("0.0.0.0"));
    for bad in json!([{"serve":{"host":"0.0.0.0"}},{"weights":{"hf":"a/b@main"}},{"weights":{"file":"../x"}},{"config":{"../etc":{}}},{"config":{"/etc":{}}},{"config":{"a\\b":{}}},{"config":{"a\0b":{}}},{"draft":{"path":"/tmp/x"}},{"draft":{"lower":{"shape":[["spec:len",4]]}}}]).as_array().unwrap() {
        (pb.model, pb.model["base"]) = (model.clone(), bad.clone());
        assert!(resolve(&pb, &loc, &m1, &def).is_err(), "{bad}");
    }
    pb.model = model.clone();
    pb.model["base"]["draft"] = json!({"lower": {"pins": {"kept": "bf16"}}});
    pb.model["base"]["config"] = json!({"draft/config.json": {"quant": "bf16"}});
    assert!(resolve(&pb, &loc, &m1, &def).is_ok());
    // Prototype-sensitive keys, non-object draft.lower, and cross-field remote checks.
    let mut s = Script::load("resolve.js", crate::RESOLVE_JS, Limits::default()).unwrap();
    for key in ["__proto__", "constructor", "prototype"] {
        let mut bm = model.clone();
        bm["base"]["serve"] = json!({key: {"x": 1}});
        let bo = json!({"schema": "2.0.0", "kind": "overlays", "overlays": {"cuda": {"serve": {key: 1}}}});
        let inp = json!({"model": &bm, "overlays": [], "machine": &m1, "ask": {}});
        assert!(
            crate::v2::check_model(&bm, "g").is_err()
                && check_overlay(&bo, "g").is_err()
                && s.call("resolve", &inp, &mut []).is_err(),
            "{key}"
        );
    }
    let ov_doc = |doc, remote| crate::v2::OverlayDoc { doc, remote };
    let empty_loc = [ov_doc(
        json!({"schema": "2.0.0", "kind": "overlays", "model_id": "demo-llm", "overlays": {}}),
        false,
    )];
    (pb.model, pb.model["base"]) = (model.clone(), json!({"draft": {"lower": []}}));
    assert!(resolve(&pb, &loc, &m1, &def).is_err());
    for bad in [
        json!({"asr_batch": 4}),
        json!({"task": "live"}),
        json!({"max_model_len": 1024, "max-model-len": 2048}),
    ] {
        (pb.model, pb.model["base"]["serve"]) = (model.clone(), bad);
        assert!(resolve(&pb, &empty_loc, &m1, &def).is_err());
    }
    pb.model = model.clone();
    pb.model["base"]["serve"] = json!({"max_model_len": 1024});
    pb.overlays = vec![ov_doc(
        json!({"schema": "2.0.0", "kind": "overlays", "model_id": "demo-llm", "overlays": {"cuda": {"serve": {"max-model-len": 2048}}}}),
        true,
    )];
    assert!(resolve(&pb, &empty_loc, &m1, &def).is_err());
    // Explicit min_context takes precedence over allow_below_floor.
    let two_var = json!({"schema": "2.0.0", "kind": "model", "model": {"id": "two", "native_max_model_len": 131072, "min_context": 131072, "target_context": 131072, "max_slots": 4}, "kv": {"ladder": ["fp8"], "bytes_per_token": {"fp8": 1024}}, "variants": [{"name": "big", "default": true, "weights": {"hf": "a/b@0123456789abcdef0123456789abcdef01234567"}, "size": {"device_bytes": 16u64 << 20}}, {"name": "small", "weights": {"hf": "a/b@0123456789abcdef0123456789abcdef01234567"}, "size": {"device_bytes": 2u64 << 20}}]});
    let mut tight = m1.clone();
    (
        tight.device_memory_bytes,
        tight.host_memory_bytes,
        tight.room_bytes,
        tight.host_room_bytes,
        tight.reserve_bytes,
    ) = (20 << 20, 20 << 20, 20 << 20, 20 << 20, Some(0));
    let mut tb = pb.clone();
    (tb.remote, tb.model, tb.overlays) = (false, two_var, vec![]);
    let a1: Ask =
        serde_json::from_value(json!({"min_context": 8192, "allow_below_floor": true})).unwrap();
    let a2: Ask = serde_json::from_value(json!({"allow_below_floor": true})).unwrap();
    assert_eq!(
        resolve(&tb, &[], &tight, &a1).unwrap().raw["chosen"]["variant"],
        "small"
    );
    assert_eq!(
        resolve(&tb, &[], &tight, &a2).unwrap().raw["chosen"]["variant"],
        "big"
    );
    let mut bs = pb.clone();
    (bs.remote, bs.model) = (
        false,
        json!({"schema": "9.0.0", "kind": "model", "model": {"id": "x"}, "variants": []}),
    );
    assert!(resolve(&bs, &[], &m1, &def).is_err() && classify(&m1).unwrap().ram_step == 128);
    (pb.model, pb.overlays) = (model.clone(), vec![]);
    assert!(resolve(&pb, &[], &m1, &def).unwrap().recipe.is_some());

    // Remote invalid live setting and scoped component override fail.
    let ov_j =
        |o| json!({"schema": "2.0.0", "kind": "overlays", "model_id": "demo-llm", "overlays": o});
    pb.model = model.clone();
    pb.model["base"]["serve"] = json!({"asr_batch": 4});
    let mn_loc = [ov_doc(
        ov_j(
            json!({"cuda": {"scoped": [{"for": {"nodes": 2}, "size": {"device_bytes": 10000000}}]}}),
        ),
        false,
    )];
    assert!(resolve(&pb, &mn_loc, &m, &def).is_err());
    pb.model = model.clone();
    pb.overlays = vec![ov_doc(
        ov_j(
            json!({"cuda": {"scoped": [{"for": {"variant": "k4"}, "components": {"spec": {"draft": {"weights": {"extra": {"asr": "acme/asr@0123456789abcdef0123456789abcdef01234567"}}}}}}]}}),
        ),
        true,
    )];
    assert!(resolve(&pb, &empty_loc, &m1, &def).is_err());
    // Surface upgrade_tesserax, overlay_skipped_tesserax, and component errors.
    let req_err = |b: &_, mm: &Machine, a: &Ask| {
        crate::v2::require_recipe(&resolve(b, &[], mm, a).unwrap(), "demo-llm", a)
            .unwrap_err()
            .to_string()
    };
    (pb.remote, pb.model, pb.overlays) = (false, model.clone(), vec![]);
    pb.model["variants"][1]["min_tesserax"] = json!(">=9.0.0");
    let va: Ask = serde_json::from_value(json!({"variant": "k4"})).unwrap();
    assert!(req_err(&pb, &m1, &va).contains("upgrade tesserax"));
    pb.model = model.clone();
    pb.overlays = vec![ov_doc(
        ov_j(
            json!({"cuda": {"min_tesserax": ">=9.0.0", "scoped": [{"for": {"nodes": 2}, "size": {"device_bytes": 10000000}}]}}),
        ),
        false,
    )];
    assert!(req_err(&pb, &m, &def).contains("upgrade tesserax"));
    (pb.model, pb.overlays) = (model.clone(), vec![]);
    for (k, v, want) in [
        ("nope", "x", "unknown component"),
        ("spec", "nope", "has no rung"),
        ("table", "none", "is required"),
    ] {
        let mut ca = Ask::default();
        ca.components.insert(k.into(), v.into());
        assert!(req_err(&pb, &m1, &ca).contains(want), "{k}={v}");
    }
    // Non-KV models honor ask.slots and emit component ask notes.
    let nkv = json!({"schema": "2.0.0", "kind": "model", "model": {"id": "emb", "max_slots": 8}, "components": [{"name": "aux", "required": true, "ladder": [{"name": "hi", "serve": {"mtp": 2}, "size": {"device_bytes": 1u64 << 40}}, {"name": "lo", "serve": {"mtp": 1}, "size": {"device_bytes": 1000}}]}], "variants": [{"name": "fp16", "default": true, "weights": {"hf": "a/b@0123456789abcdef0123456789abcdef01234567"}, "size": {"device_bytes": 1000000}}]});
    (pb.model, pb.overlays) = (nkv, vec![]);
    let sa: Ask = serde_json::from_value(json!({"slots": 4})).unwrap();
    let out = resolve(&pb, &[], &m1, &sa).unwrap();
    assert_eq!(out.raw["chosen"]["slots"], 4);
    assert_eq!(
        out.recipe.as_ref().unwrap().serve.get("slots"),
        Some(&toml::Value::Integer(4))
    );
    let bad_s: Ask = serde_json::from_value(json!({"slots": 16})).unwrap();
    assert!(resolve(&pb, &[], &m1, &bad_s).unwrap().recipe.is_none());
    let mut c_nkv = Ask::default();
    c_nkv.components.insert("aux".into(), "hi".into());
    assert!(req_err(&pb, &m1, &c_nkv).contains("does not fit"));
}
