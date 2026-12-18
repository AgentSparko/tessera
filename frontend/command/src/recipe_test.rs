use crate::recipe::{render, render_v2};
use crate::source::{OpenedRecipe, Origin, open_any, split};
use std::path::Path;
use tessera_recipe::{Host, REMOTE_ALLOW, REMOTE_CHECKED, REMOTE_EXTRA, Recipe};

const SAMPLE: &str = concat!(
    "name = \"demo-stack\"\nabout = \"Base stack\"\n",
    "[weights]\nhf = \"org/model@0123456789abcdef0123456789abcdef01234567\"\n",
    "[lower]\ncompute = \"bf16\"\n[serve]\ntask = \"generate\"\nweight_dtype = \"mxfp8\"\nmtp = 3\n",
    "[profile.p1]\nabout = \"1x Blackwell\"\n",
    "filter = { backend = \"cuda\", arch = \"sm_120*\", gpus = 1, min_vram_gib = 80 }\n",
    "[profile.p1.serve]\nslots = 4\n[profile.p2]\nabout = \"2x GB10\"\n",
    "filter = { backend = \"cuda\", arch = \"sm_121*\", gpus = 2, min_vram_gib = 110, integrated = true }\n",
    "unset = [\"mtp\"]\n[profile.p2.serve]\nslots = 11\nmoe = \"tp\"\nsums = \"arx\"\n",
);

#[test]
fn split_parses_profile_flag() {
    let args = |s: &str| s.split(' ').map(String::from).collect::<Vec<_>>();
    let (origin, rest) = split(&args("--recipe gemma-4-e4b --profile fast recipe --json")).unwrap();
    assert!(matches!(origin, Some(Origin::Profiled(_, _))) && rest == ["recipe", "--json"]);
    assert!(split(&args("--profile fast serve")).is_err());
    let Some(OpenedRecipe::V1 { profile, .. }) = open_any(&origin.unwrap()).unwrap() else {
        panic!("expected v1");
    };
    assert_eq!(profile.as_deref(), Some("fast"));
}

#[test]
fn v2_render() {
    let dir = tessera_testkit::scratch("cmd-v2");
    std::fs::create_dir_all(&dir).unwrap();
    let vecs: serde_json::Value =
        serde_json::from_str(include_str!("../../recipe/src/resolve-vectors.json")).unwrap();
    std::fs::write(
        dir.join("model.json"),
        vecs["models"]["demo-llm"].to_string(),
    )
    .unwrap();
    std::fs::write(
        dir.join("overlays.json"),
        vecs["overlays"]["demo-llm"].to_string(),
    )
    .unwrap();
    let args = format!(
        "--recipe {} --variant k4 --component speculate=none",
        dir.display()
    );
    let (origin, _) = split(&args.split(' ').map(String::from).collect::<Vec<_>>()).unwrap();
    let Some(OpenedRecipe::V2(state)) = open_any(origin.as_ref().unwrap()).unwrap() else {
        panic!("expected v2");
    };
    let m = tessera_recipe::v2::Machine {
        backend: "cuda".into(),
        device_arch: "sm_120".into(),
        device: "RTX 5090".into(),
        nodes: 1,
        fabric: None,
        shares_host_memory: false,
        device_memory_bytes: 32u64 << 30,
        host_memory_bytes: 64u64 << 30,
        room_bytes: 31u64 << 30,
        host_room_bytes: 60u64 << 30,
        tesserax: Some("0.8.2".into()),
    };
    let out = tessera_recipe::v2::resolve(&state.bundle, &state.extra, &m, &state.ask).unwrap();
    let js: serde_json::Value =
        serde_json::from_str(&render_v2(&state.bundle, &out, &state.ask, false, true).unwrap())
            .unwrap();
    assert_eq!(
        (js["class"].as_str(), js["ram_step"].as_u64()),
        (Some("cuda.sm_120.32g.1x"), Some(32))
    );
    assert!(
        !js["options"].as_array().unwrap().is_empty()
            && !js["envelope"].as_array().unwrap().is_empty()
    );
    assert!(!js["layers"].as_array().unwrap().is_empty());
    assert!(
        render_v2(&state.bundle, &out, &state.ask, false, false)
            .unwrap()
            .contains("# class: cuda.sm_120.32g.1x")
    );
}

#[test]
fn renders_effective() {
    let raw = Recipe::parse(SAMPLE, Path::new("/demo/recipe.toml")).unwrap();
    let host_p1 = Host {
        backend: "cuda".into(),
        arch: "sm_120a".into(),
        device: "NVIDIA RTX PRO 6000".into(),
        gpus: 1,
        vram_bytes: 96u64 << 30,
        host_bytes: 256u64 << 30,
        integrated: false,
    };

    let toml_out = render(&raw, None, &host_p1, false, false).unwrap();
    for s in [
        "# profile: p1 (auto)",
        "# filter: matched",
        "slots = 4",
        "mtp = 3",
    ] {
        assert!(toml_out.contains(s), "{s}");
    }
    let json_out = render(&raw, Some("p2"), &host_p1, false, true).unwrap();
    let v: serde_json::Value = serde_json::from_str(&json_out).unwrap();
    assert!(v["profile"] == "p2" && v["selection"] == "explicit" && v["filter_matches"] == false);
    assert!(v["serve"]["slots"] == 11 && v["serve"].get("mtp").is_none());
    let list_out = render(&raw, None, &host_p1, true, false).unwrap();
    assert!(list_out.contains("* p1 [match]") && list_out.contains("  p2 [no match:"));
}

/// A recipe `mtp = "auto"` reaches `--mtp` as a valid value.
#[test]
fn mtp_auto_parses() {
    let text = SAMPLE.replace("mtp = 3", "mtp = \"auto\"");
    let recipe = Recipe::parse(&text, Path::new("/demo/recipe.toml")).unwrap();
    let flags = recipe.flags();
    let (flag, value) = flags.iter().find(|(f, _)| f == "--mtp").unwrap();
    let mut o = tessera_serve::start::Options::default();
    assert!(o.flag(flag, value.clone().unwrap()).is_some());
    assert!(o.flag("--mtp", "0".into()).is_none());
    assert!(o.flag("--mtp", "bogus".into()).is_none());
}

/// Every serve flag must be classified for remote recipes.
#[test]
fn remote_flags_classified() {
    use std::collections::BTreeSet;
    use tessera_serve::{ranks, start};
    let loc: BTreeSet<&str> = "also api_key api_key_file asr bounded_kv_pool clip codec_path \
        cors_origin dense_overlay diarizer group head host join_timeout kernel_cache lora mentat \
        mentat_shape overlay peer_port peers port port_file rank ranks recall_embed recall_lru_mb \
        recall_max_chars recall_store recall_tier recall_top_k ring script trust_chat_template \
        tts tune vad verbs"
        .split_whitespace()
        .collect();
    let allow: BTreeSet<&str> = REMOTE_ALLOW.iter().copied().collect();
    let chk: BTreeSet<&str> = REMOTE_CHECKED.iter().copied().collect();
    assert!(allow.is_disjoint(&chk) && allow.is_disjoint(&loc) && chk.is_disjoint(&loc));
    let mut known: BTreeSet<String> = tessera_serve::task::SERVE_ENTRIES
        .iter()
        .flat_map(|e| e.flags)
        .map(|f| f.name.trim_start_matches("--").replace('-', "_"))
        .collect();
    let text = format!("{} {}", start::flags(), ranks::FLAGS);
    for t in text.split(|c: char| !(c.is_ascii_alphanumeric() || c == '-')) {
        if let Some(n) = t.strip_prefix("--").filter(|n| !n.is_empty()) {
            known.insert(n.replace('-', "_"));
        }
    }
    let ok = |s: &str| allow.contains(s) || chk.contains(s) || loc.contains(s);
    for s in &known {
        assert!(ok(s), "unclassified `{s}`");
    }
    for list in [REMOTE_ALLOW, REMOTE_CHECKED, REMOTE_EXTRA] {
        assert!(list.iter().all(|s| known.contains(*s)));
    }
}
