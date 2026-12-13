use crate::mocks::{glm53v, json, stream};
use crate::start::Options;
use crate::task::generate::{config_with_vision, open_towers};
use crate::task::{Pick, flags_of, pick};
use serde_json::json;
use std::path::Path;
use tessera_bundle::DecoderVision;
use tessera_engine::Settings;
use tessera_tasks::api::Finish;
#[test]
fn glm53_vision_chat() {
    let slot = glm53v(&["Red square, ", "blue circle."], None);
    let img_url = "data:image/png;base64,AQID";
    let msg = |extras: serde_json::Value| {
        json!({"model": "m", "chat_template_kwargs": extras, "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": img_url}},
            {"type": "text", "text": "List the shapes."}
        ]}]})
    };
    let check_direct = |req: serde_json::Value| {
        let (st, got) = json(&slot, "/v1/chat/completions", Some(req));
        let m = &got["choices"][0]["message"];
        assert!(st == 200 && m["content"] == "Red square, blue circle.");
        assert!(m.get("reasoning_content").is_none());
        assert!(got["usage"].get("completion_tokens_details").is_none());
    };
    // Multimodal reasoning_effort=low closes <think> for whole and SSE content.
    let low_req = msg(json!({"reasoning_effort": "low"}));
    check_direct(low_req.clone());
    let (s_status, sse) = stream(&slot, "/v1/chat/completions", low_req);
    assert!(s_status == 200 && sse.contains("\"content\":\"Red square, \""));
    assert!(sse.contains("\"content\":\"blue circle.\"") && !sse.contains("reasoning_content"));
    // Explicit enable_thinking=true without </think> recovers content on clean stop.
    let forced = msg(json!({"enable_thinking": true, "reasoning_effort": "low"}));
    check_direct(forced.clone());
    // Length truncation mid-thought keeps reasoning_content instead of promoting.
    let cut = glm53v(&["Checking shapes..."], Some(Finish::Length));
    let (c_st, cut_got) = json(&cut, "/v1/chat/completions", Some(forced));
    let c0 = &cut_got["choices"][0];
    assert!(c_st == 200 && c0["finish_reason"] == "length");
    assert!(c0["message"]["content"] == "");
    assert_eq!(c0["message"]["reasoning_content"], "Checking shapes...");
    // Text-only GLM-5.3 still starts in thinking and splits </think> normally.
    let tslot = glm53v(&["2+2=4", "</think>4"], None);
    let treq = json!({"model": "m", "chat_template_kwargs": {"reasoning_effort": "low"}, "messages": [{"role": "user", "content": "2+2?"}]});
    let (t_st, t_got) = json(&tslot, "/v1/chat/completions", Some(treq));
    let tm = &t_got["choices"][0]["message"];
    assert!(t_st == 200 && tm["reasoning_content"] == "2+2=4" && tm["content"] == "4");
}
#[test]
fn vision_path_spec_flags() {
    let vp = "/models/vis.safetensors";
    let mut o = Options::default();
    o.flag("--vision-path", vp.into()).unwrap();
    assert!(matches!(pick(&o).map(|e| &e.pick), Ok(Pick::Plain)));
    o.flag("--draft", "/models/draft".into()).unwrap();
    assert!(matches!(pick(&o).map(|e| e.pick), Ok(Pick::Given(f)) if f == ["--draft"]));
    o.flag("--mtp", "2".into()).unwrap();
    assert!(matches!(pick(&o).map(|e| e.pick), Ok(Pick::Given(f)) if f == ["--draft", "--mtp"]));
    let mut mtp = Options::default();
    mtp.flag("--vision-path", vp.into()).unwrap();
    mtp.flag("--mtp", "2".into()).unwrap();
    assert!(matches!(pick(&mtp).map(|e| e.pick), Ok(Pick::Given(f)) if f == ["--mtp"]));
    // Explicit `--vision-path` overrides `TESSERA_VISION_PATH`.
    let env = Settings {
        vision_path: Some("/env/vis.safetensors".into()),
        ..Settings::default()
    };
    let (def_o, def_s) = (Options::default(), Settings::default());
    let vp_of = |a, b| config_with_vision(a, b).vision_path().map(Path::to_owned);
    assert_eq!(vp_of(&o, &env), Some(vp.into()));
    assert_eq!(vp_of(&def_o, &env), Some("/env/vis.safetensors".into()));
    assert_eq!(vp_of(&def_o, &def_s), None);
    let e = r#"{"embed.weight":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
    let m = r#"{"embed.weight":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"head.weight":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}}"#;
    let mut ov = Options::default();
    for (n, h, d, x, want) in [
        ("e", e.to_string(), 4, "", true),
        ("s", e.to_string(), 4, ",tensor=head", false),
        ("f", m.to_string(), 8, ",tensor=head", false),
        ("r", e.replace("embed", "rep"), 4, ",tensor=embed", true),
        ("q", e.replace("embed", "layers.0.q"), 4, "", false),
    ] {
        let mut b = (h.len() as u64).to_le_bytes().to_vec();
        b.extend(h.bytes().chain(std::iter::repeat_n(0, d)));
        let p = tessera_testkit::stage(&format!("{n}.safetensors"), &b);
        ov.overlays = vec![format!("path={},mode=replace{x}", p.display())];
        assert_eq!(config_with_vision(&ov, &def_s).uses_device_embed(), want);
    }
    let gf = flags_of("generate");
    assert_eq!(gf.iter().filter(|f| f.name == "--vision-path").count(), 1);
    // Follower ranks skip opening VisionTower.
    let mut follower = Options::default();
    follower.flag("--rank", "1".into()).unwrap();
    let vis = DecoderVision {
        kind: "glm53",
        dir: "/nonexistent".into(),
        vision_path: Some("/nonexistent/vision.safetensors".into()),
        manifest: None,
        json: "{}".into(),
        pos_grid: 0,
        min_pixels: 0,
        max_pixels: 0,
        image_token: 0,
        max_merged: 0,
    };
    let r = open_towers(&follower, Some(vis), None, &def_s).unwrap();
    assert!(r.0.is_none());
}
