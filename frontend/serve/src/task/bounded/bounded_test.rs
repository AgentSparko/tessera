#[test]
fn bounded_serving_budget() {
    use super::{config, parse};
    use crate::start::Options;
    let mut o = Options::default();
    assert!(config(&o).unwrap().is_none());
    assert!(o.switch("--reuse-prefix") && o.switch("--tune"));
    o.flag("--bounded-kv-prefix", "256".into()).unwrap();
    assert!(config(&o).is_err());
    o.flag("--bounded-kv", "code".into()).unwrap();
    o.flag("--bounded-kv-bias-scale", "0.5".into()).unwrap();
    let code = config(&o).unwrap().unwrap();
    assert_eq!((code.fixed(), code.merged, code.window), (320, 4096, 8192));
    assert_eq!(code.bias_scale, 0.5);
    o.task = "live";
    assert!(config(&o).is_err());
    o.task = "generate";
    o.kv_cache_tokens = Some(8192);
    assert!(config(&o).is_err());
    assert_eq!(
        parse("streaming:64,0,512,64").unwrap().unwrap().c_max(),
        640
    );
    for bad in [
        "merge:64,0,512,64",
        "code:1",
        "merge:64,64,64",
        "merge:64,64,64,64,64",
    ] {
        assert!(parse(bad).is_err());
    }
    assert!(super::parse_pool("sysmem").unwrap().is_none());
    assert!(super::parse_pool("nvme:/tmp/p").unwrap().is_some());
    assert!(super::parse_pool("gpu").is_err() && super::parse_pool("nvme:").is_err());

    let stream = parse("streaming").unwrap().unwrap();
    assert_eq!((stream.merged, stream.window), (0, 512));
}

#[test]
fn dense_frame_override() {
    use super::{dense_frame_override, parse};
    use tessera_bundle::Overrides;
    use tessera_engine::progress::Progress;
    let dir = tessera_testkit::scratch(&format!("bounded_qsa_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let cfg = parse("code").unwrap().unwrap();
    std::fs::write(
        dir.join("config.json"),
        r#"{"text_config":{"indexer_budget":2048,"indexer_compress_ratio":4}}"#,
    )
    .unwrap();
    let mut ov = Overrides::default();
    dense_frame_override(&dir, Some(cfg), &mut ov, &Progress::default());
    let want = (cfg.c_max() as u64).div_ceil(4) * 4;
    let got: u64 = ov
        .config(&dir, |k| k.need::<u64>(&["text_config.indexer_budget"]))
        .unwrap();
    assert_eq!(got, want);
    std::fs::write(dir.join("config.json"), r#"{"indexer_budget":32768}"#).unwrap();
    let mut ov2 = Overrides::default();
    dense_frame_override(&dir, Some(cfg), &mut ov2, &Progress::default());
    assert_eq!(
        ov2.config(&dir, |k| k.need::<u64>(&["indexer_budget"]))
            .unwrap(),
        32768
    );
    let _ = std::fs::remove_dir_all(&dir);
}
