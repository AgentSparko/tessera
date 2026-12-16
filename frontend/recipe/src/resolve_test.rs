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
    let bad = json!({"model": {"schema": "2.1.0", "kind": "model", "model": {"id": "x"}, "variants": []}, "overlays": [], "machine": {"backend": "cuda"}, "ask": {}});
    let err = s.call("resolve", &bad, &mut []).unwrap_err().to_string();
    assert!(err.contains("newer resolver"), "{err}");
}
