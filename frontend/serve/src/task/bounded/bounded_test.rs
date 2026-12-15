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
}
