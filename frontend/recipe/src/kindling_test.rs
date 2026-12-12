use crate::kindling::{Index, Machine, Spec};

#[test]
fn parses_specs() {
    let spec = Spec::parse("inkling-2-mini").unwrap();
    assert_eq!(spec.model, "inkling-2-mini");
    assert_eq!((spec.backend, spec.count), (None, None));
    assert_eq!(spec.reference, "main");
    let spec = Spec::parse("Hy4-Flash:2x:cuda@feat/x").unwrap();
    assert_eq!(spec.model, "hy4-flash");
    assert_eq!(spec.backend.as_deref(), Some("cuda"));
    assert_eq!(spec.count, Some(2));
    assert_eq!(spec.reference, "feat/x");
    for bad in "|:metal|m:metal:cuda|m:1x:2x|m:|m@|m@../x|m@a b".split('|') {
        assert!(Spec::parse(bad).is_err(), "{bad}");
    }
}

#[test]
fn picks_recipes() {
    let mut entries = vec![
        r#"{"path":"other/x/1x/a-gr8","model":"other","count":1,"status":"stable","kindling":{}}"#
            .to_string(),
    ];
    for (path, status, backend, gb, gate) in [
        ("ink/mac/1x/a-tessera", "stable", "metal", 20, "0.4.8"),
        ("ink/spark/1x/a-tessera", "stable", "cuda", 60, "0.4.8"),
        ("ink/gpu/1x/a-tessera", "stable", "cuda", 25, "0.4.8"),
        ("ink/old/1x/a-tessera", "retired", "cuda", 90, "0.4.8"),
        ("ink/spark/2x/a-tessera", "stable", "cuda", 60, "0.4.8"),
        ("ink/big/1x/a-tessera", "stable", "cuda", 100, "0.5.13"),
    ] {
        let count = path.split('/').nth(2).unwrap().trim_end_matches('x');
        entries.push(format!(
            r#"{{"path":"{path}","model":"ink","count":{count},"status":"{status}","kindling":
            {{"tessera":{{"backend":"{backend}","bytes":{gb}000000000,"tesserax":">={gate}"}}}}}}"#
        ));
    }
    for (path, auto_select) in [("new", true), ("manual", false)] {
        entries.push(format!(
            r#"{{"path":"{path}","model":"ink","count":1,"status":"stable","kindling":
            {{"tessera":{{"backend":"cuda","arch":"sm_120","auto_select":{auto_select},
            "bytes":31000000000,"tesserax":">=0.4.8"}}}}}}"#
        ));
    }
    let index = Index::parse(&format!(r#"{{"recipes":[{}]}}"#, entries.join(","))).unwrap();
    let v = Some("0.4.8");
    for (spec, backend, arch, version, gb, want) in [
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
    ] {
        let machine = Machine {
            backend,
            arch,
            version,
            bytes: gb * 1_000_000_000,
        };
        let got = match index.pick(&Spec::parse(spec).unwrap(), &machine) {
            Ok(entry) => entry.path.clone(),
            Err(e) => e.to_string(),
        };
        assert!(got.contains(want), "{spec} on {backend}: {got}");
    }
}
