use crate::kindling::{Machine, Spec};

fn mach<'a>(
    b: &'a str,
    a: &'a str,
    v: Option<&'a str>,
    bytes: u64,
    h: [Option<u64>; 2],
) -> Machine<'a> {
    Machine {
        backend: b,
        arch: a,
        version: v,
        bytes,
        host_bytes: h[0],
        host_free_bytes: h[1],
    }
}

#[test]
fn parses_specs() {
    let s = Spec::parse("inkling-2-mini").unwrap();
    assert!(s.model == "inkling-2-mini" && s.reference == "main");
    assert_eq!((s.backend, s.count), (None, None));
    let t = Spec::parse("Hy4-Flash:2x:cuda@feat/x").unwrap();
    assert!(t.model == "hy4-flash" && t.reference == "feat/x");
    assert_eq!((t.backend.as_deref(), t.count), (Some("cuda"), Some(2)));
    for bad in "|:metal|m:metal:cuda|m:1x:2x|m:|m@|m@../x|m@a b".split('|') {
        assert!(Spec::parse(bad).is_err(), "{bad}");
    }
}

#[test]
fn checks_standalone_recipes() {
    let p = std::path::Path::new("/r/recipe.toml");
    let w = "[weights]\nhf=\"a/b@0123456789abcdef0123456789abcdef01234567\"\n";
    let ok = crate::Recipe::parse(&format!("name=\"k\"\n{w}"), p).unwrap();
    assert!(crate::kindling::check_standalone(&ok, "k").is_ok());
    for pair in "script=\"r.js\"^|module=\"m.wasm\"^|^[profile.p]\nscript=\"r.js\"|^[profile.p.weights]\npath=\"w\"|^[serve]\nhost=\"0.0.0.0\"|^[profile.p.serve]\ntune=true|^[config.\"../x\"]\na=1".split('|') {
        let (top, tail) = pair.split_once('^').unwrap();
        let r = crate::Recipe::parse(&format!("name=\"k\"\n{top}\n{w}{tail}\n"), p).unwrap();
        assert!(crate::kindling::check_standalone(&r, "k").is_err(), "{pair}");
    }
}

#[test]
fn v2_host_and_cache() {
    use crate::kindling::{fetch_cached as fc, load_v2, v2_machine};
    use std::{cell::Cell, fs, time::Duration};
    let (g, pin) = (1u64 << 30, "0123456789abcdef0123456789abcdef01234567");
    let cache = tessera_testkit::scratch("kc");
    let root = cache.join("kindling").join(pin);
    let _ = fs::remove_dir_all(&cache);
    fs::create_dir_all(&root).unwrap();
    let v: serde_json::Value = serde_json::from_str(include_str!("resolve-vectors.json")).unwrap();
    let idx = serde_json::json!({
        "schema": "2.0.0",
        "models": {
            "m": v["models"]["demo-llm"],
            "hidden": {"available": false}
        }
    });
    let load = |m: &str| load_v2(&format!("{m}@{pin}"), Some(&cache));
    let wf = |f, s: &str| fs::write(root.join(f), s).unwrap();
    wf("index.v2.json", "{bad");
    assert!(load("m").is_err());
    wf("index.v2.json", &idx.to_string());
    let missing_err = load("missing").unwrap_err().to_string();
    assert!(
        missing_err.contains("no recipe for missing: models are m")
            && !missing_err.contains("hidden"),
        "{missing_err}"
    );
    for bad in
        "{bad|{\"overlays\":{\"m\":\"x\"}}|{\"overlays\":{\"m\":{\"kind\":\"x\"}}}".split('|')
    {
        wf("overlays.v2.json", bad);
        assert!(load("m").is_err(), "{bad}");
    }
    wf("overlays.v2.json", r#"{"overlays":{}}"#);
    let b = load("m").unwrap();
    let mk = |bk, a, bytes, h| v2_machine(&mach(bk, a, Some("0.8.2"), bytes, h), &b);
    assert!(mk("cuda", "sm_121", 128 * g, [None; 2]).shares_host_memory);
    assert!(mk("rocm", "gfx1151", 128 * g, [None; 2]).shares_host_memory);
    let d = mk("cuda", "sm_120", 32 * g, [None; 2]);
    let d2 = mk("cuda", "sm_120", 32 * g, [Some(128 * g), Some(100 * g)]);
    assert!(!d.shares_host_memory && d.host_memory_bytes >= 64 * g);
    assert!(d2.host_memory_bytes == 128 * g && d2.host_room_bytes == 100 * g);
    let (n, ttl) = (Cell::new(0usize), Duration::from_secs(300));
    let id = |s: &str| Ok(s.to_string());
    let g1 = |s: &str, t| {
        let get = |_: &str| {
            n.set(n.get() + 1);
            Ok(Some(s.into()))
        };
        fc("main", "a", &cache, t, get, id).unwrap()
    };
    assert!(g1("v1", ttl).as_deref() == Some("v1") && g1("v2", ttl).as_deref() == Some("v1"));
    assert!(n.get() == 1 && g1("v2", Duration::ZERO).as_deref() == Some("v2") && n.get() == 2);
    let err = |_: &str| Err(crate::Error::Http("u".into(), "e".into()));
    let js = |s: &str| {
        serde_json::from_str::<serde_json::Value>(s).map_err(|e| crate::Error::V2(e.to_string()))
    };
    // Stale cache falls back offline and bad parse skips cache.
    let miss = fc("main", "m", &cache, ttl, |_| Ok(None), id).unwrap();
    assert!(miss.is_none() && fc("main", "e", &cache, ttl, err, id).is_err());
    assert_eq!(
        fc("main", "a", &cache, Duration::ZERO, err, id)
            .unwrap()
            .as_deref(),
        Some("v2")
    );
    let bad = fc("main", "b", &cache, ttl, |_| Ok(Some("{".into())), js);
    assert!(bad.is_err() && !cache.join("kindling/main/b").exists());
    // Failed atomic rename cleans up temporary file.
    fs::create_dir_all(cache.join("kindling/main/d")).unwrap();
    let dir_r = fc("main", "d", &cache, ttl, |_| Ok(Some("ok".into())), id).unwrap();
    let ents = fs::read_dir(cache.join("kindling/main")).unwrap();
    let has_tmp = ents
        .filter_map(Result::ok)
        .any(|e| e.file_name().to_string_lossy().ends_with(".tmp"));
    assert!(dir_r.as_deref() == Some("ok") && !has_tmp);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let ro = cache.join("ro");
        fs::create_dir_all(&ro).unwrap();
        let chmod = |m| fs::set_permissions(&ro, fs::Permissions::from_mode(m)).unwrap();
        chmod(0o555);
        let ok = fc("main", "x", &ro, ttl, |_| Ok(Some("ok".into())), id).unwrap();
        chmod(0o755);
        assert_eq!(ok.as_deref(), Some("ok"));
    }
}
