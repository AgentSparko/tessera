use crate::{Error, Recipe};
use std::path::{Path, PathBuf};
use tessera_engine::progress::Progress;
use tessera_engine::wasm::Module;
use tessera_engine::{Compute, Site, sprite};

const TEXT: &str = r#"
name = "small"
names = "names.json"

[weights]
path = "weights"
extra = { clip = "a/b@main" }

[lower]
favor = "flash"
compute = "bf16"

[lower.pins]
weights = "bf16"
activations = "bf16"
kept = "fp8"
outputs = "f32"
sites = { norm = "f32", logits = "f32" }

[serve]
max_model_len = 2048
task = "generate"
reject_unknown_fields = true

[config."vae/config.json"]
layers_per_block = 2
"#;

#[test]
fn reads_a_recipe() {
    let mut recipe: Recipe = toml::from_str(TEXT).unwrap();
    recipe.dir = PathBuf::from("/r");
    let p = &Progress::default();
    assert_eq!(
        recipe.weights(None, None, p).unwrap(),
        Path::new("/r/weights")
    );
    assert_eq!(recipe.names(), Some(PathBuf::from("/r/names.json")));
    assert_eq!(recipe.weights.extra["clip"], "a/b@main");
    assert!(matches!(recipe.extras(None, None, p), Err(Error::NoCache)));
    let lower = recipe.lower.as_ref().unwrap();
    assert_eq!(lower.favor.as_deref(), Some("flash"));
    assert_eq!(lower.compute, Compute::Bf16);
    assert_eq!(lower.pins.weights.name(), "bf16");
    assert_eq!(lower.pins.activations.name(), "bf16");
    assert_eq!(lower.pins.kept.name(), "fp8");
    assert_eq!(lower.pins.outputs.name(), "f32");
    assert_eq!(
        lower.pins.site_form(Site::Norm).map(|f| f.name()),
        Some("f32")
    );
    assert_eq!(
        lower.pins.site_form(Site::Logits).map(|f| f.name()),
        Some("f32")
    );
    let flag = |f: &str, v: Option<&str>| (f.to_string(), v.map(String::from));
    let want = vec![
        flag("--max-model-len", Some("2048")),
        flag("--reject-unknown-fields", None),
        flag("--task", Some("generate")),
    ];
    assert_eq!(recipe.flags(), want);
    assert_eq!(recipe.overrides()["vae/config.json"]["layers_per_block"], 2);
    recipe.weights.hf = Some("a/b@main".into());
    assert!(matches!(recipe.weights(None, None, p), Err(Error::Weights)));
    assert!(toml::from_str::<Recipe>("name = \"x\"\nranks = 4\n[weights]").is_err());
}

/// A named F32 kept form differs from an unset one.
#[test]
fn names_kept_f32() {
    let b = "name = \"x\"\n[weights]\npath = \"w\"\n[lower.pins]\n";
    let parse = |k| Recipe::parse(&format!("{b}{k}"), Path::new("/r/r.toml")).unwrap();
    let (f32, nat) = (parse("kept = \"f32\"\n"), parse("kept = \"native\"\n"));
    assert!(parse("").kept().is_none() && f32.kept().map(|f| f.name()) == Some("f32"));
    assert!(nat.kept().is_none() && nat.lower.unwrap().pins.is_native_kept());
}

#[test]
fn draft_lower_checks() {
    let ok = "name=\"d\"\n[weights]\npath=\"w\"\n[draft.lower]\ncompute=\"bf16\"\nshape=[[\"p2p_sum:threads\",256]]\n";
    let r = Recipe::parse(ok, Path::new("/r/r.toml")).unwrap();
    let dl = r.draft.as_ref().and_then(|d| d.lower.as_ref()).unwrap();
    assert!(dl.compute == Compute::Bf16 && dl.shape.get("p2p_sum", "threads") == Some(256));
    let bad = "name=\"d\"\n[weights]\npath=\"w\"\n[draft.lower]\nshape=[[\"spec:suffix_max\",8]]\n";
    let err = Recipe::parse(bad, Path::new("/r/r.toml")).unwrap_err();
    assert!(matches!(err, Error::Draft(_)) && err.to_string().contains("spec:suffix_max"));
}

/// tessera-small's `model_config.json`.
const SMALL: &str = r#"{"vocab_size": 512, "grid_size": 16, "dim": 512, "n_heads": 8,
  "depth_in": 2, "depth_core": 8, "depth_out": 2, "patch": 2, "mlp_ratio": 3.0,
  "n_registers": 4, "text_dim": 512, "text_len": 24, "rope_theta": 100.0,
  "conv_ffn": true, "color_freqs": 6, "self_cond": true}"#;

#[test]
fn module_graph_matches() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/recipes/tessera-small");
    let mut recipe = Recipe::read(&dir.join("recipe.toml")).unwrap();
    assert_eq!(recipe.dir, dir);
    let cache = tessera_testkit::scratch("recipes");
    let bytes = recipe.module_bytes(Some(&cache)).unwrap().unwrap();
    recipe.remote = true;
    let err = recipe.module_bytes(None).unwrap_err();
    assert!(err.to_string().contains("remote recipe"));
    let module = Module::open(&bytes).unwrap();
    // The module builds exactly the graph the engine would.
    let config = sprite::Config::upstream(SMALL, 4).unwrap();
    let graph = module.graph(SMALL, 4, None).unwrap();
    assert_eq!(graph, Some(sprite::program(&config)));
    // Tables match to rounding: wasm's sin and cos differ.
    let got = module.tables(SMALL).unwrap();
    let want = sprite::constants(&config);
    assert_eq!(got.len(), want.len());
    for ((path, values), c) in got.iter().zip(&want) {
        assert_eq!((path, values.len()), (&c.path, c.data.len()));
        let gap = |(a, b): (&f32, &f32)| (a - b).abs();
        let worst = values.iter().zip(&c.data).map(gap).fold(0.0f32, f32::max);
        assert!(worst < 1e-6, "{path}: off by {worst:e}");
    }
}

#[test]
fn drafts_follow_serve() {
    let hf = "a/b@0123456789abcdef0123456789abcdef01234567";
    let head = format!("name = \"n\"\n[weights]\nhf = \"{hf}\"\nextra = {{ draft = \"{hf}\" }}\n");
    let at = |t: &str| Recipe::parse(&format!("{head}{t}"), Path::new("recipe.toml")).unwrap();
    let (plain, auto) = (at(""), at("[serve]\ndraft = \"auto\"\n"));
    assert!(plain.dir == Path::new(".") && !plain.drafts() && !plain.serve_sets("draft"));
    assert!(auto.drafts() && auto.serve_sets("draft"));
    let by = at("[profile.p]\nunset = [\"draft\"]\n[profile.p.serve]\ndraft = \"auto\"\n");
    assert!(by.drafts() && !by.serve_sets("draft"));
    assert!(by.apply_profile("p").unwrap().serve_sets("draft"));
    let ok = at(&format!(
        "[serve]\nslots=4\ndraft=\"auto\"\nvision_path=\"off\"\nkv_store=\"off\"\n[profile.p.weights.extra]\nclip=\"{hf}\"\ndense_overlay=\"{hf}\"\nvision-path=\"{hf}\"\n[profile.p.serve]\nkv_store=\"ram:,size=4G\"\nvision_path=\"auto\"\n"
    ));
    assert!(crate::check_remote(&ok, "git+x").is_ok());
    for pair in "script=\"x.js\"^|^[profile.p]\nscript=\"x.js\"|^[serve]\ntrust_chat_template=true|^[serve]\ntune=true|^[serve]\nhost=\"0.0.0.0\"|^[serve]\nscript=\"x.js\"|^[serve]\nport_file=\"/tmp/p\"|^[serve]\noverlay=\"local:x\"|^[serve]\ndense_overlay=\"/etc/d\"|^[serve]\nkernel_cache=\"/tmp/k\"|^[serve]\napi_key_file=\"/etc/k\"|^[serve]\nvision_path=\"/etc/v\"|^[serve]\ndraft=\"/etc/d\"|^[serve]\ndraft=\"off\"|^[serve]\ndraft=\"none\"|^[serve]\nkv_store=\"@/etc/k\"|^[serve]\nkv_store=\"ssd:/tmp,size=1G\"|^[serve]\nkv_store=\"remote:1.2.3.4:9,size=1G\"|^[profile.p.serve]\ntrust-chat-template=true".split('|') {
        let (top, tail) = pair.split_once('^').unwrap();
        let r = Recipe::parse(&format!("{top}\n{head}{tail}"), Path::new("recipe.toml")).unwrap();
        assert!(crate::check_remote(&r, "git+x").is_err(), "{pair}");
    }
    for k in ["kernel_cache", "overlay", "kernel-cache"] {
        let b = format!("name=\"n\"\n[weights]\nhf=\"{hf}\"\n[weights.extra]\n{k}=\"{hf}\"\n");
        for txt in [
            b,
            format!("{head}[profile.p.weights.extra]\n{k}=\"{hf}\"\n"),
        ] {
            let r = Recipe::parse(&txt, Path::new("recipe.toml")).unwrap();
            assert!(crate::check_remote(&r, "git+x").is_err(), "{k}");
        }
    }
    let repo = tessera_testkit::scratch("git-remote-script");
    std::fs::create_dir_all(&repo).unwrap();
    std::fs::write(repo.join("recipe.toml"), format!("script=\"x.js\"\n{head}")).unwrap();
    let run = |a: &str| {
        let mut c = std::process::Command::new("git");
        let o = c.arg("-C").arg(&repo).args(a.split(' ')).output().unwrap();
        assert!(o.status.success(), "{a}");
        String::from_utf8(o.stdout).unwrap()
    };
    let cmds = "init -q|add .|-c user.name=t -c user.email=t@t commit -qm x|rev-parse HEAD";
    let sha = cmds.split('|').fold(String::new(), |_, a| run(a));
    let src = format!("git+{}#{}", repo.display(), sha.trim());
    let err = Recipe::open(&src, Some(&repo.join("c"))).unwrap_err();
    assert!(err.to_string().contains("remote recipe"), "{err}");
    let miss = Recipe::read(Path::new("/no-such/m.toml")).unwrap_err();
    assert!(!miss.to_string().contains("m.toml/recipe.toml"), "{miss}");
}

#[test]
fn p2p_weights() {
    let mag = "magnet:?xt=urn:btmh:12200123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef&dn=demo";
    let ext = "magnet:?xt=urn:btih:0123456789abcdef0123456789abcdef01234567&dn=clip";
    let txt = format!(
        "name=\"p2p\"\n[weights]\nmagnet=\"{mag}\"\nrevision=\"v1\"\nextra_magnets={{clip=\"{ext}\"}}\n"
    );
    let r = Recipe::parse(&txt, Path::new("/r/recipe.toml")).unwrap();
    assert_eq!(
        (r.weights.magnet.as_deref(), r.weights.revision.as_deref()),
        (Some(mag), Some("v1"))
    );
    assert!(r.weights.extra_magnets["clip"] == ext && crate::check_remote(&r, "git+x").is_ok());

    let p = &Progress::default();
    let cfg = |p2p| tessera_engine::Settings {
        p2p,
        model_loader: None,
        ..Default::default()
    };
    for (p2p, want) in [
        (false, crate::magnet::P2P_DISABLED),
        (true, crate::magnet::P2P_NEEDS_LOADER),
    ] {
        let s = cfg(p2p);
        let w = r
            .weights_with_settings(crate::Files::Whole, None, None, p, Some(&s))
            .unwrap_err();
        let e = r
            .extras_with_settings(crate::Files::Whole, None, None, p, Some(&s))
            .unwrap_err();
        assert!(
            w.to_string().contains(want) && e.to_string().contains(want),
            "{w} / {e}"
        );
    }
    let mut bad = r.clone();
    bad.weights.path = Some(PathBuf::from("local"));
    assert!(matches!(
        bad.weights_with_settings(crate::Files::Whole, None, None, p, Some(&cfg(true))),
        Err(Error::Weights)
    ));
    for (k, v) in [("kernel_cache", ext), ("clip", "https://example.com/m")] {
        let mut b = r.clone();
        b.weights.extra_magnets.insert(k.into(), v.into());
        assert!(crate::check_remote(&b, "git+x").is_err(), "{k}");
    }
    let commit = "0123456789abcdef0123456789abcdef01234567";
    let cache = tessera_testkit::scratch("dual-source-hf-cache");
    let cached = cache.join("hf/org/m").join(commit);
    std::fs::create_dir_all(&cached).unwrap();
    std::fs::write(cached.join(".complete"), b"").unwrap();
    let dual = Recipe::parse(
        &format!("name=\"d\"\n[weights]\nhf=\"org/m@{commit}\"\nmagnet=\"{mag}\"\n"),
        Path::new("/r/r.toml"),
    )
    .unwrap();
    for p2p in [true, false] {
        assert_eq!(
            dual.weights_with_settings(crate::Files::Whole, Some(&cache), None, p, Some(&cfg(p2p)))
                .unwrap(),
            cached
        );
    }
}
