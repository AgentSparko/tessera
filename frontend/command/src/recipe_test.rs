use crate::recipe::{RecipeCmd, machine_from, render, render_v2};
use crate::size::Specs;
use crate::source::{OpenedRecipe, Origin, open_any, split};
use std::path::Path;
use tessera_engine::Memory;
use tessera_recipe::{Host, REMOTE_ALLOW, REMOTE_CHECKED, REMOTE_EXTRA, Recipe};
use tessera_tasks::task::Task as _;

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
    let (origin, rest) = split(&argv("--recipe gemma-4-e4b --profile fast recipe --json")).unwrap();
    assert!(matches!(origin, Some(Origin::Profiled(_, _))) && rest == ["recipe", "--json"]);
    assert!(split(&argv("--profile fast serve")).is_err());
    let Some(OpenedRecipe::V1 { profile, .. }) = open_any(&origin.unwrap()).unwrap() else {
        panic!("expected v1");
    };
    assert_eq!(profile.as_deref(), Some("fast"));
}

/// `probe[:recipe backend]|flags|machine`, sizes in GiB.
const MACHINES: &str = include_str!("recipe_machines.txt");

fn argv(s: &str) -> Vec<String> {
    s.split_whitespace().map(String::from).collect()
}

fn probe(p: &str) -> Specs {
    let (b, a, i, [mem, free, h0, h1]) = match p {
        "d" => ("cuda", "sm_120", false, [32, 30, 64, 48]),
        "m" => ("metal", "applegpu_g14s", true, [24, 20, 32, 16]),
        _ => ("rocm", "gfx1151", true, [96, 80, 128, 112]),
    };
    let mut s = Specs::default();
    (s.name, s.backend, s.arch, s.integrated) = (format!("{p}-gpu"), b.into(), a.into(), i);
    (s.memory, s.free, s.host) = (mem << 30, Some(free << 30), [h0 << 30, h1 << 30]);
    s
}

#[test]
fn v2_render() {
    let dir = tessera_testkit::scratch("cmd-v2");
    std::fs::create_dir_all(&dir).unwrap();
    let vecs: serde_json::Value =
        serde_json::from_str(include_str!("../../recipe/src/resolve-vectors.json")).unwrap();
    for (file, key) in [("model.json", "models"), ("overlays.json", "overlays")] {
        std::fs::write(dir.join(file), vecs[key]["demo-llm"].to_string()).unwrap();
    }
    let d = dir.display();
    let args = format!("--recipe {d} --variant k4 --component speculate=none");
    let (origin, _) = split(&argv(&args)).unwrap();
    let Some(OpenedRecipe::V2(state)) = open_any(origin.as_ref().unwrap()).unwrap() else {
        panic!("expected v2");
    };
    let flags = |f: &str| RecipeCmd::parse(&argv(f), &|_| None).unwrap();
    for row in MACHINES.lines() {
        let (head, rest) = row.split_once('|').unwrap();
        let (f, want) = rest.split_once('|').unwrap();
        let mut bundle = state.bundle.clone();
        bundle.spec_backend = head.get(2..).map(String::from);
        let m = machine_from(&probe(&head[..1]), &flags(f), &bundle, Memory::Device).unwrap();
        let g = [m.device_memory_bytes, m.host_memory_bytes].map(|x| x >> 30);
        let r = [m.room_bytes, m.host_room_bytes].map(|x| x >> 30);
        let (b, a, d, s) = (&m.backend, &m.device_arch, &m.device, m.shares_host_memory);
        let (n, fab) = (m.nodes, m.fabric.as_deref().unwrap_or("-"));
        let got = format!("{b} {a} {d} {n} {fab} {s} {g:?} {r:?}");
        assert_eq!(got, want, "{row}");
    }
    let empty = RecipeCmd::parse(&["--backend".into(), String::new()], &|_| None).unwrap();
    let err = machine_from(&probe("d"), &empty, &state.bundle, Memory::Device).unwrap_err();
    assert!(err.to_string().contains("backend is required"), "{err}");
    let specs = "--backend cuda|--backend metal|--backend host|--arch sm_121|--arch gfx1100|--backend cuda --arch sm_121 --vram-gib 128|--backend cuda --arch sm_86 --vram-gib 24|--backend metal --vram-gib 64|--backend metal --vram-gib 16 --host-gib 24";
    for spec in specs.split('|') {
        let m = |p| machine_from(&probe(p), &flags(spec), &state.bundle, Memory::Device).unwrap();
        assert!(m("d") == m("m") && m("m") == m("r"), "{spec}");
    }
    let disc = "--backend cuda --arch sm_86 --vram-gib 24";
    for (f, mem, d, r, cls) in [
        ("", Memory::Device, 32u64, 30u64, "cuda.sm_120.32g.1x"),
        (disc, Memory::Bytes(14 << 30), 24, 14, "cuda.sm_86.24g.1x"),
        (disc, Memory::Bytes(32 << 30), 24, 24, "cuda.sm_86.24g.1x"),
    ] {
        let m = machine_from(&probe("d"), &flags(f), &state.bundle, mem).unwrap();
        let out = tessera_recipe::v2::resolve(&state.bundle, &state.extra, &m, &state.ask).unwrap();
        let json = render_v2(&state.bundle, &out, &state.ask, false, true).unwrap();
        let js: serde_json::Value = serde_json::from_str(&json).unwrap();
        let (db, rb, jm) = (d << 30, r << 30, &js["machine"]);
        assert!(m.device_memory_bytes == db && m.room_bytes == rb && js["ram_step"] == d);
        assert!(js["class"] == cls && jm["device_memory_bytes"] == db && jm["room_bytes"] == rb);
        if f.is_empty() {
            let full = |k: &str| !js[k].as_array().unwrap().is_empty();
            assert!(full("options") && full("envelope") && full("layers"));
            let toml = render_v2(&state.bundle, &out, &state.ask, false, false).unwrap();
            assert!(toml.contains("# class: cuda.sm_120.32g.1x"));
        }
    }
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
    for s in "# profile: p1 (auto)|# filter: matched|slots = 4|mtp = 3".split('|') {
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
        recall_max_chars recall_store recall_tier recall_top_k ring script tclass \
        trust_chat_template tts tune vad verbs"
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
