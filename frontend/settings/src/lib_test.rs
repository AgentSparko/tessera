#[test]
fn reads_variables() {
    // SAFETY: no other test in this crate reads the environment.
    unsafe {
        std::env::set_var("TESSERA_LANES", "8");
        std::env::set_var("TESSERA_EMULATE", "cuda");
        std::env::set_var("TESSERA_BACKEND", "host");
        std::env::set_var("TESSERA_CHECK", "/shared/check");
        std::env::set_var("TESSERA_MEMORY", "24G");
        std::env::set_var("TESSERA_READS", "direct");
        std::env::set_var("TESSERA_KERNEL_CACHE", "/tmp/kcache");
        std::env::set_var("TESSERA_KERNEL_PACK", "/tmp/kpack");
        std::env::set_var("TESSERA_NVRTC", "--maxrregcount=128 -use_fast_math");
        std::env::set_var("TESSERA_DUMP_SITES", "/tmp/sites.jsonl");
        std::env::set_var("TESSERA_ATTIC", "/tmp/attic.sock");
        std::env::set_var("TESSERA_ATTIC_KEY_FILE", "/tmp/attic.key");
        std::env::set_var("TESSERA_SPLIT_ROWS", "2048");
        std::env::set_var("TESSERA_OWN_ROWS", "32");
        std::env::set_var("TESSERA_ROUTER_MODEL", "qwen3-0.6b");
        std::env::set_var("TESSERA_MENTAT", "10.0.0.1:6379");
        std::env::set_var("TESSERA_MENTAT_GROUP", "gpu-cluster");
        std::env::set_var("TESSERA_MENTAT_HEAD", "10.0.0.1");
        std::env::set_var("TESSERA_MENTAT_RANKS", "4");
        std::env::set_var("TESSERA_MENTAT_SHAPE", "ring");
        std::env::set_var("TESSERA_MENTAT_PORT", "9100");
        std::env::set_var("TESSERA_MENTAT_TIMEOUT", "45");
    }
    let s = crate::read();
    assert_eq!(crate::router_model().as_deref(), Some("qwen3-0.6b"));
    let crate::MentatEnv {
        addr,
        group,
        head,
        ranks,
        shape,
        port,
        timeout,
    } = crate::mentat();
    assert_eq!(
        (addr.as_deref(), group.as_deref(), head.as_deref()),
        (Some("10.0.0.1:6379"), Some("gpu-cluster"), Some("10.0.0.1"))
    );
    assert_eq!(
        (ranks, shape.as_deref(), port, timeout),
        (Some(4), Some("ring"), Some(9100), Some(45))
    );
    assert_eq!(s.host_lanes, 8);
    assert_eq!(s.emulate, Some(tessera_engine::Backend::Cuda));
    assert_eq!(s.gpu(), None);
    assert_eq!(s.memory, tessera_engine::Memory::Bytes(24 << 30));
    assert_eq!(s.reads, tessera_engine::Reads::Direct);
    assert_eq!(crate::current_reads(), tessera_engine::Reads::Direct);
    assert!(s.legacy_knobs.contains(&("ranks:split_rows".into(), 2048)));
    assert!(s.legacy_knobs.contains(&("ranks:own_rows".into(), 32)));
    crate::set_reads(tessera_engine::Reads::Cached);
    assert_eq!(crate::current_reads(), tessera_engine::Reads::Cached);
    crate::set_reads(tessera_engine::Reads::Mmap);
    assert_eq!(crate::current_reads(), tessera_engine::Reads::Mmap);
    crate::set_reads(tessera_engine::Reads::Direct);
    assert_eq!(crate::current_reads(), tessera_engine::Reads::Direct);
    assert_eq!(crate::read_threads(), None);
    crate::set_read_threads(Some(6));
    assert_eq!(crate::read_threads(), Some(6));
    crate::set_read_threads(None);
    assert_eq!(crate::read_threads(), None);
    assert_eq!(s.check, Some(std::path::PathBuf::from("/shared/check")));
    assert_eq!(
        s.kernel_cache,
        Some(std::path::PathBuf::from("/tmp/kcache"))
    );
    assert_eq!(s.kernel_pack, Some(std::path::PathBuf::from("/tmp/kpack")));
    assert_eq!(s.nvrtc, vec!["--maxrregcount=128", "-use_fast_math"]);
    assert_eq!(
        s.dump_sites,
        Some(std::path::PathBuf::from("/tmp/sites.jsonl"))
    );
    assert_eq!(
        s.attic,
        Some(tessera_engine::Attic::spark_attic(
            std::path::PathBuf::from("/tmp/attic.sock"),
            std::path::PathBuf::from("/tmp/attic.key"),
        ))
    );
    // Knobs replace the settings until an empty list restores them.
    let set = |k: &str, v: &str| crate::knobs(&[(k.to_string(), v.to_string())]);
    assert!(set("profile", "dynamic").is_ok());
    assert!(crate::read().asks.is_some());
    assert!(set("profile", "lots").is_err());
    assert!(set("lanes", "4").is_err());
    assert!(crate::knobs(&[]).is_ok());
    assert!(crate::read().asks.is_none());
    assert_eq!(crate::read().host_lanes, 8);
    assert!(s.p2p && !s.p2p_seed);
    unsafe {
        std::env::set_var("TESSERA_NO_P2P", "1");
        std::env::set_var("TESSERA_P2P_SEED", "1");
    }
    assert!(crate::knobs(&[]).is_ok() && !crate::read().p2p && crate::read().p2p_seed);
    unsafe {
        std::env::remove_var("TESSERA_NO_P2P");
        std::env::remove_var("TESSERA_P2P_SEED");
    }
    assert!(crate::knobs(&[]).is_ok() && crate::read().p2p && !crate::read().p2p_seed);
    crate::apply_p2p(true, true);
    assert!(crate::knobs(&[]).is_ok() && !crate::read().p2p && crate::read().p2p_seed);
}

#[test]
fn decide_stops_unbuilt_gpu() {
    use crate::decide;
    use tessera_engine::{Backend, Pick};
    let cuda = || Some(Backend::Cuda);
    let err = decide(None, || None, cuda).unwrap_err();
    assert!(err.contains("--features cuda"), "{err}");
    assert_eq!(decide(Some(Pick::Host), || None, cuda), Ok(Pick::Host));
    assert_eq!(decide(Some(Pick::Cpu), || None, cuda), Ok(Pick::Cpu));
    assert_eq!(decide(None, || None, || None), Ok(Pick::Cpu));
    assert_eq!(decide(None, cuda, || None), Ok(Pick::Gpu(Backend::Cuda)));
}

#[test]
fn parses_attic_lenders() {
    use std::path::PathBuf;
    use tessera_engine::Attic;

    let none = |_: &str| None;
    let only = |name: &'static str, path: &'static str| {
        move |k: &str| (k == name).then(|| PathBuf::from(path))
    };
    let spark_def = Attic::spark_attic(
        PathBuf::from(Attic::DEFAULT_SOCKET),
        PathBuf::from(Attic::DEFAULT_KEY_FILE),
    );
    let dispram_def = Attic::dispram(PathBuf::from(Attic::DISPRAM_SOCKET));

    assert_eq!(crate::parse_attic("off", None, &none, false), None);
    assert_eq!(
        crate::parse_attic("1", None, &none, false),
        Some(spark_def.clone().then(dispram_def.clone()))
    );
    assert_eq!(
        crate::parse_attic("1", None, &none, true),
        Some(dispram_def.clone().then(spark_def))
    );
    let custom_d = only("DISPRAM_SOCKET", "/tmp/d.sock");
    assert_eq!(
        crate::parse_attic("1", None, &custom_d, false),
        Some(Attic::dispram(PathBuf::from("/tmp/d.sock")))
    );
    assert_eq!(
        crate::parse_attic("dispram", None, &custom_d, false),
        Some(Attic::dispram(PathBuf::from("/tmp/d.sock")))
    );
    assert_eq!(
        crate::parse_attic("attic", Some(PathBuf::from("/tmp/k")), &none, true),
        Some(Attic::spark_attic(
            PathBuf::from(Attic::DEFAULT_SOCKET),
            PathBuf::from("/tmp/k"),
        ))
    );
    assert_eq!(
        crate::parse_attic(Attic::DISPRAM_SOCKET, None, &none, false),
        Some(dispram_def.then(Attic::spark_attic(
            PathBuf::from(Attic::DISPRAM_SOCKET),
            PathBuf::from(Attic::DEFAULT_KEY_FILE),
        )))
    );
}

#[test]
fn parses_p2p_settings() {
    let (p, s, vars) = (crate::parse_p2p, crate::parse_p2p_seed, crate::env_vars());
    assert!(p(None, None) && p(Some("1"), None) && !p(Some("1"), Some("1")) && !s(None));
    for v in ["1", "true", "on", "yes"] {
        assert!(!p(None, Some(v)) && s(Some(v)));
    }
    for v in ["0", "false", "off"] {
        assert!(p(None, Some(v)) && !p(Some(v), None) && !s(Some(v)));
    }
    for w in ["TESSERA_NO_P2P", "TESSERA_P2P", "TESSERA_P2P_SEED"] {
        assert!(vars.iter().any(|v| v == w));
    }
}
