use crate::kindling::{Index, Machine, Spec};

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
fn picks_recipes() {
    let other = r#"{"path":"o","model":"other","count":1,"status":"stable","kindling":{}}"#;
    let mut entries = vec![other.to_string()];
    for row in [
        "ink/mac/1x/a-tessera|1|stable|metal|null|true|20|0.4.8",
        "ink/spark/1x/a-tessera|1|stable|cuda|null|true|60|0.4.8",
        "ink/gpu/1x/a-tessera|1|stable|cuda|null|true|25|0.4.8",
        "ink/old/1x/a-tessera|1|retired|cuda|null|true|90|0.4.8",
        "ink/spark/2x/a-tessera|2|stable|cuda|null|true|60|0.4.8",
        "ink/big/1x/a-tessera|1|stable|cuda|null|true|100|0.5.13",
        "new|1|stable|cuda|\"sm_120\"|true|31|0.4.8",
        "manual|1|stable|cuda|\"sm_120\"|false|31|0.4.8",
        "host/x86_64|1|stable|host|\"x86_64\"|true|2|0.4.8",
        "host/aarch64|1|stable|host|\"aarch64\"|true|2|0.4.8",
        "host/any|1|stable|host|null|true|1|0.4.8",
    ] {
        let f: Vec<&str> = row.split('|').collect();
        entries.push(format!(
            r#"{{"path":"{}","model":"ink","count":{},"status":"{}","kindling":{{"tessera":{{"backend":"{}","arch":{},"auto_select":{},"bytes":{}000000000,"tesserax":">={}"}}}}}}"#,
            f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7]
        ));
    }
    let index = Index::parse(&format!(r#"{{"recipes":[{}]}}"#, entries.join(","))).unwrap();
    let host = match std::env::consts::ARCH {
        a @ ("x86_64" | "aarch64") => a,
        _ => "any",
    };
    let (v, g) = (Some("0.4.8"), 1_000_000_000u64);
    for (spec, b, a, version, gb, want) in [
        ("ink", "metal", "", v, 32, "ink/mac/1x/a-tessera"),
        ("ink", "cuda", "sm_89", v, 32, "ink/gpu/1x/a-tessera"),
        ("ink", "cuda", "sm_86", v, 32, "ink/gpu/1x/a-tessera"),
        ("ink", "cuda", "sm_120", v, 32, "new"),
        ("ink", "cuda", "", v, 128, "needs tesserax >=0.5.13"),
        ("ink:cuda", "metal", "", v, 64, "ink/spark/1x/a-tessera"),
        ("ink:2x", "cuda", "", v, 128, "ink/spark/2x/a-tessera"),
        ("ink", "metal", "", v, 16, "needs 20.0 GB"),
        ("other", "metal", "", v, 32, "models are ink"),
        ("ink:rocm", "metal", "", v, 32, "kindling:ink:metal"),
        ("ink", "metal", "", Some("0.0.9"), 32, "0.0.9: upgrade"),
        ("ink", "host", "x86_64", v, 4, "host/x86_64"),
        ("ink", "host", "aarch64", v, 4, "host/aarch64"),
        ("ink", "host", "riscv64", v, 4, "host/any"),
        ("ink", "host", "cpu", v, 4, host),
        ("ink:host", "cuda", "sm_75", v, 4, host),
    ] {
        let m = mach(b, a, version, gb * g, [None, None]);
        let res = index.pick(&Spec::parse(spec).unwrap(), &m);
        let got = res.map_or_else(|e| e.to_string(), |e| e.path.clone());
        assert!(got.contains(want), "{spec} on {b}: {got}");
    }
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
    let idx = serde_json::json!({"schema": "2.0.0", "models": {"m": v["models"]["demo-llm"]}});
    let load = |m: &str| load_v2(&format!("{m}@{pin}"), Some(&cache));
    let wf = |f, s: &str| fs::write(root.join(f), s).unwrap();
    wf("index.v2.json", "{bad");
    assert!(load("m").is_err());
    wf("index.v2.json", &idx.to_string());
    assert!(load("missing").unwrap().is_none());
    for bad in
        "{bad|{\"overlays\":{\"m\":\"x\"}}|{\"overlays\":{\"m\":{\"kind\":\"x\"}}}".split('|')
    {
        wf("overlays.v2.json", bad);
        assert!(load("m").is_err(), "{bad}");
    }
    wf("overlays.v2.json", r#"{"overlays":{}}"#);
    let b = load("m").unwrap().unwrap();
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
    // Expired cache fails on error and bad parse skips cache.
    let miss = fc("main", "m", &cache, ttl, |_| Ok(None), id).unwrap();
    assert!(miss.is_none() && fc("main", "e", &cache, ttl, err, id).is_err());
    assert!(fc("main", "a", &cache, Duration::ZERO, err, id).is_err());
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
