use crate::kindling::{Index, Machine, Spec};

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
    let host = std::env::consts::ARCH;
    let host = if matches!(host, "x86_64" | "aarch64") {
        host
    } else {
        "any"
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
        let m = Machine {
            backend: b,
            arch: a,
            version,
            bytes: gb * g,
        };
        let res = index.pick(&Spec::parse(spec).unwrap(), &m);
        let got = res.map_or_else(|e| e.to_string(), |e| e.path.clone());
        assert!(got.contains(want), "{spec} on {b}: {got}");
    }
    let p = std::path::Path::new("/r/recipe.toml");
    let w = "[weights]\nhf=\"a/b@0123456789abcdef0123456789abcdef01234567\"\n";
    let ok = crate::Recipe::parse(&format!("name=\"k\"\n{w}"), p).unwrap();
    assert!(crate::kindling::check_standalone(&ok, "k").is_ok());
    for pair in "script=\"r.js\"^|module=\"m.wasm\"^|^[profile.p]\nscript=\"r.js\"|^[profile.p.weights]\npath=\"w\"|^[serve]\nhost=\"0.0.0.0\"|^[profile.p.serve]\ntune=true".split('|') {
        let (top, tail) = pair.split_once('^').unwrap();
        let r = crate::Recipe::parse(&format!("name=\"k\"\n{top}\n{w}{tail}\n"), p).unwrap();
        assert!(crate::kindling::check_standalone(&r, "k").is_err(), "{pair}");
    }
}
