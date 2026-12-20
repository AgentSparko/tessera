use crate::machine::{free_bytes, peers_count, v2_ask, v2_machine};
use crate::source::{
    OpenedRecipe::V2, Origin, P2pFlags, Source, kindling_arch, kindling_bytes, open_side,
    router_origin, split, split_flags,
};
use tessera_engine::{Memory::*, progress::Progress};

const GLM53: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../examples/recipes/glm53-moe"
);

fn ws(s: &str) -> Vec<String> {
    s.split_whitespace().map(String::from).collect()
}

fn origin(value: &str) -> Option<Origin> {
    split(&ws(&format!("--model {value}"))).ok()?.0
}

#[test]
fn parses_hub_models() {
    let hub = |v| match origin(v) {
        Some(Origin::Hub(spec)) => Some(spec),
        _ => None,
    };
    assert_eq!(hub("hf:Qwen/Qwen3-0.6B").unwrap(), "Qwen/Qwen3-0.6B");
    assert_eq!(hub("hf:a/b@main").unwrap(), "a/b@main");
    assert!(matches!(origin("models/qwen"), Some(Origin::Model(_))));
    for bad in ["hf:", "hf:a", "hf:a/", "hf:a/b/c", "hf:a/b@"] {
        assert!(origin(bad).is_none(), "{bad}");
    }
    use crate::size::{check_fit, check_room};
    let f = 6 << 30;
    assert!(check_room(f, f).is_ok() && check_fit(f, f, 4 << 30, Some(5 << 30)).is_ok());
    let e1 = check_room(15_910_108_672, f).unwrap_err().to_string();
    let e2 = check_fit(f, f, f, Some(5 << 30)).unwrap_err().to_string();
    assert!(e1.contains("15.91 GB") && check_fit(f, f, f, None).is_ok());
    assert!(e2.contains("max buffer"));
}

/// Recipe module rules, default recipe, and paired `--model` override.
#[test]
fn pairs_model_override() {
    let p = Progress::default;
    let mut s = Source::open(Some(Origin::Recipe(GLM53.into())), p()).unwrap();
    s.cache = Some(tessera_testkit::scratch("recipes"));
    let opts = s.options(&[]).unwrap();
    let l = opts.lower.unwrap();
    let names: Vec<&str> = l.rules.iter().map(|r| r.name).collect();
    assert!(names == ["glm53_moe"] && l.favor.as_deref() == Some("glm53_moe"));
    assert!(opts.module.is_some());
    let src_d = Source::open_or_kind(None, None, p()).unwrap();
    let def = src_d.recipe.unwrap();
    assert!(def.weights.hf.is_some() && def.flags().iter().any(|(f, _)| f == "--manifest"));
    for cmd in
        "--recipe gemma-4-e4b --model local/weights|--model local/weights --recipe gemma-4-e4b"
            .split('|')
    {
        let (orig, rest) = split(&ws(cmd)).unwrap();
        assert!(rest.is_empty() && matches!(orig, Some(Origin::Paired(_, _))));
        let mut s = Source::open(orig, p()).unwrap();
        s.cache = None;
        let o = s.options(&[]).unwrap();
        assert_eq!(o.model, std::path::Path::new("local/weights"));
        assert!(o.name.as_deref() == Some("gemma-4-e4b") && o.kv_dtype.is_none());
    }
    let (orig, _) = split(&ws(&format!("--recipe {GLM53} --model local/weights"))).unwrap();
    let mut s = Source::open(orig, p()).unwrap();
    s.cache = Some(tessera_testkit::scratch("recipes"));
    let o = s.options(&[]).unwrap();
    assert_eq!(o.model, std::path::Path::new("local/weights"));
    assert!(o.lower.unwrap().favor.as_deref() == Some("glm53_moe") && o.module.is_some());
    assert!(split(&ws("--recipe gemma-4-e4b --recipe qwen3-0.6b")).is_err());
    assert!(split(&ws("--model a --model b")).is_err());
}

#[test]
fn parses_router_origin() {
    let ro = router_origin;
    let spk = split(&ws("--recipe kindling:inkling-2-mini:metal"));
    assert!(matches!(spk, Ok((Some(Origin::Kindling(ref s)), _)) if s == "inkling-2-mini:metal"));
    assert!(matches!(
        ro("qwen3-0.6b"),
        Ok(Origin::Builtin("qwen3-0.6b"))
    ));
    assert!(matches!(ro("catalog:qwen3"), Ok(Origin::Catalog(ref f)) if f == "qwen3"));
    assert!(matches!(ro("kindling:m:metal"), Ok(Origin::Kindling(ref s)) if s == "m:metal"));
    assert!(matches!(ro("hf:Qwen/Qwen3-0.6B"), Ok(Origin::Hub(ref s)) if s == "Qwen/Qwen3-0.6B"));
    assert!(ro("hf:bad").is_err() && matches!(ro(GLM53), Ok(Origin::Recipe(_))));
    let git_url = "git+https://x/r#0123456789abcdef0123456789abcdef01234567";
    assert!(matches!(ro(git_url), Ok(Origin::Recipe(_))));
    assert!(matches!(ro("models/qwen"), Ok(Origin::Model(_))));
    assert_eq!(peers_count(&ws("--peers a:1,b:2")), Some(2));
    assert_eq!(peers_count(&ws("--ranks 4")), Some(4));
    assert_eq!(peers_count(&ws("--ranks 0")), None);
    assert_eq!(kindling_arch("host", "cpu"), std::env::consts::ARCH);
    assert_eq!(kindling_arch("cuda", "sm_75"), "sm_75");
    let mut sp = crate::size::Specs::default();
    (sp.free, sp.host) = (Some(20 << 30), [128 << 30, 100 << 30]);
    assert_eq!(kindling_bytes("m:host", &sp), 100 << 30);
    assert_eq!(kindling_bytes("m:cuda", &sp), 20 << 30);
    (sp.backend, sp.memory) = ("cuda".into(), 24 << 30);
    let m = |mem| v2_machine(&sp, None, None, None, mem).unwrap();
    let got = [Bytes(14 << 30), Bytes(32 << 30), Device, Off]
        .map(|x| (m(x).device_memory_bytes >> 30, m(x).room_bytes >> 30));
    assert_eq!(got, [(24, 14), (24, 20), (24, 20), (24, 20)]);
}

#[test]
fn v2_flags_override() {
    let sp = |s: &str| split(&ws(s));
    let (o, r) = sp("--recipe kindling:qwen4 --recipe-overlay a.json --variant k4 --component ple=nf4_row --slots 4 serve --max-model-len 131072").unwrap();
    assert!(
        matches!(o, Some(Origin::Selected(_, _))) && r == ["serve", "--max-model-len", "131072"]
    );
    assert!(sp("--variant k4 serve").is_err() && sp("--recipe m --component bad serve").is_err());
    let mk = |n| {
        let d = tessera_testkit::scratch(n);
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    };
    let (tiny, cache, nv2, two) = (
        mk("src-v2-tiny"),
        mk("src-v2-git"),
        mk("src-nv2"),
        mk("src-v2-two"),
    );
    let doc = serde_json::json!({"schema": "2.0.0", "kind": "model", "model": {"id": "tiny", "native_max_model_len": 1048576, "min_context": 131072, "target_context": 262144, "max_slots": 16}, "kv": {"ladder": ["fp8"], "bytes_per_token": {"fp8": 1}}, "variants": [{"name": "k4", "default": true, "min_kv": "fp8", "weights": {"hf": "a/b@0123456789abcdef0123456789abcdef01234567"}, "size": {"device_bytes": 1000000}}]});
    std::fs::write(tiny.join("model.json"), doc.to_string()).unwrap();
    std::fs::write(nv2.join("model.json"), r#"{"weights":true}"#).unwrap();
    let (td, nd) = (tiny.display().to_string(), nv2.display().to_string());
    let orig = sp(&format!("--recipe {td} --model local/w")).unwrap().0;
    let src = Source::open(orig, Progress::default()).unwrap();
    let opts = src
        .options(&ws("--max-model-len 131072 --kv-cache-tokens 262144"))
        .unwrap();
    assert!(opts.max_model_len == 131072 && opts.kv_cache_tokens == Some(262144));
    assert!(matches!(router_origin(&td), Ok(Origin::Recipe(_))));
    assert!(matches!(router_origin(&nd), Ok(Origin::Model(_))));
    let a = v2_ask(&Default::default(), &ws("--max-model-len 8192")).unwrap();
    let ac = v2_ask(
        &Default::default(),
        &ws("--kv-cache-tokens 16384 --slots 2 --kv-dtype fp8"),
    )
    .unwrap();
    assert!(a.allow_below_floor.is_none() && a.min_context == Some(8192));
    assert_eq!(
        (ac.min_context, ac.slots, ac.kv_dtype.as_deref()),
        (Some(8192), Some(2), Some("fp8"))
    );
    for bad in ["--max-model-len 0", "--kv-cache-tokens 0", "--slots 0"] {
        assert!(v2_ask(&Default::default(), &ws(bad)).is_err(), "{bad}");
    }
    // Variant selection picks 16384-token variant over 4096-token variant for 8192.
    let specs = crate::size::specs(&tessera_frontend_settings::read());
    let room = crate::size::room(&specs);
    let res = (2u64 << 30).min(((room / 20).min(512 << 20)).max(room * 3 / 100));
    let u = room.saturating_sub(res);
    let bpt = (u / 32768).max(1);
    let (bsz, ssz) = (u.saturating_sub(4096 * bpt), u.saturating_sub(16384 * bpt));
    let two_doc = serde_json::json!({"schema": "2.0.0", "kind": "model", "model": {"id": "two", "native_max_model_len": 131072, "min_context": 131072, "target_context": 131072, "max_slots": 4}, "kv": {"ladder": ["fp8"], "bytes_per_token": {"fp8": bpt}}, "variants": [{"name": "big", "default": true, "serve": {"manifest": "big-m"}, "weights": {"hf": "a/b@0123456789abcdef0123456789abcdef01234567"}, "size": {"device_bytes": bsz}}, {"name": "small", "serve": {"manifest": "small-m"}, "weights": {"hf": "a/b@0123456789abcdef0123456789abcdef01234567"}, "size": {"device_bytes": ssz}}]});
    std::fs::write(two.join("model.json"), two_doc.to_string()).unwrap();
    let po = sp(&format!("--recipe {} --model hf:acme/m", two.display()))
        .unwrap()
        .0;
    let mut hub = Source::open(po, Progress::default()).unwrap();
    hub.cache = None;
    let err = hub.options(&[]).err().unwrap().to_string();
    assert!(err.contains("does not fit"), "{err}");
    let fl8 = ws("--max-model-len 8192 --slots 1 --kv-dtype fp8");
    let hm = |r| hub.hub_manifest(Some(&r), &fl8);
    assert_eq!(
        hm(hub.resolve_v2(&fl8).unwrap().unwrap()).as_deref(),
        Some("small-m")
    );
    assert!(
        hub.resolve_v2(&ws("--max-model-len 8192 --slots 4 --kv-dtype fp8"))
            .is_err()
    );
    // Shrunk machine memory invalidates cached v2 recipe.
    let mut mb = v2_machine(&specs, None, None, None, Device).unwrap();
    mb.room_bytes = bsz + 16384 * bpt + res;
    mb.device_memory_bytes = mb.room_bytes;
    let rb = hub.resolve_v2_on(&fl8, mb.clone()).unwrap().unwrap();
    mb.room_bytes = ssz + 8192 * bpt + res;
    let rs = hub.resolve_v2_on(&fl8, mb).unwrap().unwrap();
    assert_eq!(
        (hm(rb).as_deref(), hm(rs).as_deref()),
        (Some("big-m"), Some("small-m"))
    );
    let mut ms = crate::size::Specs::default();
    (ms.backend, ms.integrated, ms.memory) = ("metal".into(), true, 24 << 30);
    (ms.free, ms.host) = (Some(20 << 30), [32 << 30, 12 << 30]);
    assert!(free_bytes(&ms) == Some(20 << 30) && crate::size::room(&ms) == 20 << 30);
    ms.backend = "cuda".into();
    assert_eq!(free_bytes(&ms), Some(12 << 30));
    let git = |a: &str| {
        let mut c = std::process::Command::new("git");
        let o = c
            .arg("-C")
            .arg(&tiny)
            .args(a.split_whitespace())
            .output()
            .unwrap();
        assert!(o.status.success(), "{a}");
        String::from_utf8_lossy(&o.stdout).trim().to_string()
    };
    for c in
        "init -q|config user.email t@t|config user.name t|add model.json|commit -q -m i".split('|')
    {
        git(c);
    }
    let url = format!("git+file://{}#{}", tiny.display(), git("rev-parse HEAD"));
    let got = open_side(Some(&Origin::Recipe(url)), Some(&cache)).unwrap();
    assert!(matches!(got, Some(V2(s)) if s.bundle.remote));
    let s2 = Source::open(Some(Origin::Recipe(td)), Progress::default()).unwrap();
    assert!(s2.early_preflight(&[]).unwrap());
}

#[test]
fn splits_p2p_flags() {
    let (o, p, r) = split_flags(&ws("--no-p2p --recipe gemma-4-e4b fetch")).unwrap();
    assert!(matches!(o, Some(Origin::Builtin("gemma-4-e4b"))) && p.no_p2p && !p.p2p_seed);
    assert_eq!(r, ["fetch"]);
    let (_, p, r) = split_flags(&ws("--p2p-seed serve --no-p2p")).unwrap();
    assert!(p.no_p2p && p.p2p_seed && r == ["serve"]);
    let (_, p, r) = split_flags(&ws("serve -- --no-p2p --p2p-seed")).unwrap();
    assert!(p == P2pFlags::default() && r == ["serve", "--", "--no-p2p", "--p2p-seed"]);
}
