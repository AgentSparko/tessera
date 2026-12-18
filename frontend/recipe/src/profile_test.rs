use crate::{Error, Filter, Host, Recipe, Selection};
use std::path::Path;
use tessera_engine::Compute;

const STACK: &str = r#"
name = "hy4-flash"
about = "Hy4-flash exlr8 stack"

[weights]
hf = "kindlingai/Hy4-flash-exlr8-k2-k3-k4@e423a8517d2ea804d40bece8ec4929e6ff7f73b9"

[lower]
compute = "bf16"

[serve]
task = "generate"
weight_dtype = "mxfp8"
max_model_len = 1048576
kv_dtype = "int4"
mtp = 5
spec_len = 5

[config."config.json"]
base_only = 1
shared = "from_base"

[profile.pro6000]
about = "1x RTX PRO 6000 (96 GB)"
filter = { backend = "cuda", arch = "sm_120*", gpus = 1, min_vram_gib = 80 }

[profile.pro6000.serve]
manifest = "bit350-v3"
slots = 4
max_batch_rows = 1024
kv_cache_tokens = 3145728

[profile.gb10x1]
about = "1x GB10 (128 GB)"
filter = { backend = "cuda", arch = "sm_121*", gpus = 1, min_vram_gib = 110, integrated = true }

[profile.gb10x1.serve]
manifest = "k4"
slots = 5
kv_cache_tokens = 5242880

[profile.gb10x2]
about = "2x GB10 TP=2"
filter = { backend = "cuda", arch = "sm_121*", gpus = 2, min_vram_gib = 110, integrated = true }

[profile.gb10x2.lower]
favor = "custom_tp2"

[profile.gb10x2.serve]
manifest = "k4"
slots = 11
kv_cache_tokens = 11534336
moe = "tp"
sums = "arx"

[profile.batch]
about = "Batched serving without MTP"
unset = ["mtp", "spec-len"]

[profile.batch.serve]
slots = 16

[profile.batch.config."config.json"]
shared = "from_batch"
"#;

fn host(
    backend: &str,
    arch: &str,
    device: &str,
    gpus: u32,
    vram_gib: u64,
    integrated: bool,
) -> Host {
    Host {
        backend: backend.into(),
        arch: arch.into(),
        device: device.into(),
        gpus,
        vram_bytes: vram_gib << 30,
        host_bytes: 256u64 << 30,
        integrated,
    }
}

#[test]
fn applies_profile() {
    let base = Recipe::parse(STACK, Path::new("/r/recipe.toml")).unwrap();
    let batch = base.apply_profile("batch").unwrap();
    assert_eq!(batch.active_profile.as_deref(), Some("batch"));
    assert!(batch.profile.is_empty());
    assert_eq!(batch.about.as_deref(), Some("Batched serving without MTP"));
    assert_eq!(
        batch.serve.get("slots").and_then(|v| v.as_integer()),
        Some(16)
    );
    assert!(!batch.serve.contains_key("mtp"));
    assert!(!batch.serve.contains_key("spec_len"));
    assert_eq!(batch.overrides()["config.json"]["base_only"], 1);
    assert_eq!(batch.overrides()["config.json"]["shared"], "from_batch");

    let gb2 = base.apply_profile("gb10x2").unwrap();
    let lower = gb2.lower.as_ref().unwrap();
    assert_eq!(lower.compute, Compute::Bf16);
    assert_eq!(lower.favor.as_deref(), Some("custom_tp2"));

    let rendered = gb2.effective_toml().unwrap();
    let reparsed = Recipe::parse(&rendered, Path::new("/r/effective.toml")).unwrap();
    assert_eq!(reparsed.name, gb2.name);
    assert_eq!(reparsed.weights, gb2.weights);
    assert_eq!(reparsed.flags(), gb2.flags());
    assert_eq!(reparsed.lower.as_ref().unwrap().compute, Compute::Bf16);
    assert_eq!(
        reparsed.lower.as_ref().unwrap().favor.as_deref(),
        Some("custom_tp2")
    );
}

#[test]
fn matches_filter() {
    let base = Recipe::parse(STACK, Path::new("/r/recipe.toml")).unwrap();

    let pro = host(
        "cuda",
        "sm_120a",
        "NVIDIA RTX PRO 6000 Blackwell",
        1,
        96,
        false,
    );
    let r = base.resolve_profile(None, Some(&pro)).unwrap();
    assert_eq!(r.selection, Selection::Auto);
    assert_eq!(r.profile.as_deref(), Some("pro6000"));
    assert!(r.mismatches.is_empty());
    assert_eq!(
        r.recipe.serve.get("manifest").and_then(|v| v.as_str()),
        Some("bit350-v3")
    );

    let gb1 = host("cuda", "sm_121", "NVIDIA GB10", 1, 128, true);
    let r = base.resolve_profile(None, Some(&gb1)).unwrap();
    assert_eq!(r.selection, Selection::Auto);
    assert_eq!(r.profile.as_deref(), Some("gb10x1"));

    let gb2 = host("cuda", "sm_121a", "NVIDIA GB10", 2, 128, true);
    let r = base.resolve_profile(None, Some(&gb2)).unwrap();
    assert_eq!(r.selection, Selection::Auto);
    assert_eq!(r.profile.as_deref(), Some("gb10x2"));

    let mac = host("metal", "apple9", "Apple M4 Max", 1, 64, true);
    let err = base.resolve_profile(None, Some(&mac)).unwrap_err();
    assert!(matches!(err, Error::Profile(_)));
    let msg = err.to_string();
    assert!(msg.contains("pro6000"), "{msg}");
    assert!(msg.contains("gb10x1"), "{msg}");
    assert!(msg.contains("gb10x2"), "{msg}");

    // Explicit override succeeds even on mismatched hardware and reports mismatches.
    let forced = base.resolve_profile(Some("pro6000"), Some(&mac)).unwrap();
    assert_eq!(forced.selection, Selection::Explicit);
    assert_eq!(forced.profile.as_deref(), Some("pro6000"));
    assert!(!forced.mismatches.is_empty());
}

#[test]
fn unknown_profile() {
    let base = Recipe::parse(STACK, Path::new("/r/recipe.toml")).unwrap();
    let err = base.apply_profile("missing").unwrap_err();
    let msg = err.to_string();
    assert!(msg.contains("unknown profile"), "{msg}");
    assert!(msg.contains("pro6000"), "{msg}");
    assert!(msg.contains("gb10x2"), "{msg}");
}

#[test]
fn filter_bounds() {
    let f = Filter {
        backend: Some("CUDA".into()),
        arch: Some("sm_12*".into()),
        device: Some("*PRO 6000*".into()),
        min_gpus: Some(2),
        max_gpus: Some(4),
        min_vram_gib: Some(90.0),
        max_vram_gib: Some(128.0),
        min_host_gib: Some(128.0),
        integrated: Some(false),
        ..Filter::default()
    };
    let ok = host(
        "cuda",
        "sm_120a",
        "NVIDIA RTX PRO 6000 Blackwell Workstation",
        4,
        96,
        false,
    );
    assert!(f.matches(&ok), "{:?}", f.mismatches(&ok));

    let small_vram = host("cuda", "sm_120", "NVIDIA RTX PRO 6000", 2, 48, false);
    assert!(!f.matches(&small_vram));
    assert!(
        f.mismatches(&small_vram)
            .iter()
            .any(|m| m.starts_with("min_vram_gib:"))
    );
}

#[test]
fn profile_draft_lower() {
    let p = Path::new("/r/r.toml");
    let text = "name=\"m\"\n[weights]\npath=\"w\"\n[draft.lower]\ncompute=\"bf16\"\n\
        [profile.fast.draft.lower]\nfavor=\"flash\"\nshape=[[\"p2p_sum:threads\",256]]\n\
        [profile.bad.draft.lower]\nshape=[[\"spec:suffix_max\",8]]\n";
    let base = Recipe::parse(text, p).unwrap();
    let fast = base.apply_profile("fast").unwrap();
    let reparsed = Recipe::parse(&fast.effective_toml().unwrap(), p).unwrap();
    fn get(r: &Recipe) -> Option<&tessera_engine::Recipe> {
        r.draft.as_ref().and_then(|d| d.lower.as_ref())
    }
    for r in [&fast, &reparsed] {
        let dl = get(r).unwrap();
        assert!(dl.compute == Compute::Bf16 && dl.favor.as_deref() == Some("flash"));
        assert_eq!(dl.shape.get("p2p_sum", "threads"), Some(256));
    }
    assert!(matches!(base.apply_profile("bad"), Err(Error::Draft(_))));
    let empty = Recipe::parse("name=\"m\"\n[weights]\npath=\"w\"\n[draft.lower]\n", p).unwrap();
    let round = Recipe::parse(&empty.effective_toml().unwrap(), p).unwrap();
    assert!(get(&round).is_some());
}

const TIERS: &str = r#"
name = "q"
default_profile = "small"
[weights]
hf = "o/m@small"
[profile]
full = { filter = { min_host_gib = 56.0 }, weights = { hf = "o/m@full" } }
small = { weights = { hf = "o/m@small" } }
"#;

#[test]
fn tiers_follow_ram() {
    let base = Recipe::parse(TIERS, Path::new("/r/recipe.toml")).unwrap();
    for (gib, tier) in [(56, "full"), (55, "small")] {
        let mut on = host("cuda", "sm_120", "5090", 1, 32, false);
        on.host_bytes = gib << 30;
        let r = base.resolve_profile(None, Some(&on)).unwrap().recipe;
        assert_eq!(r.weights.hf, Some(format!("o/m@{tier}")), "{gib}");
    }
}

#[test]
fn profile_p2p_weights() {
    let m1 =
        "magnet:?xt=urn:btmh:1220aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    let m2 =
        "magnet:?xt=urn:btmh:1220bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
    let e1 = "magnet:?xt=urn:btih:1111111111111111111111111111111111111111";
    let e2 = "magnet:?xt=urn:btih:2222222222222222222222222222222222222222";
    let hf = "org/m@0123456789abcdef0123456789abcdef01234567";
    let text = format!(
        "name=\"p\"\n[weights]\nmagnet=\"{m1}\"\nrevision=\"v1\"\nextra_magnets={{clip=\"{e1}\"}}\n\
         [profile.dual.weights]\nhf=\"{hf}\"\nmagnet=\"{m2}\"\nrevision=\"v2\"\nextra_magnets={{draft=\"{e2}\"}}\n\
         [profile.local.weights]\npath=\"local/w\"\n"
    );
    let base = Recipe::parse(&text, Path::new("/r/recipe.toml")).unwrap();
    let dual = base.apply_profile("dual").unwrap();
    assert_eq!(
        (
            dual.weights.hf.as_deref(),
            dual.weights.magnet.as_deref(),
            dual.weights.revision.as_deref()
        ),
        (Some(hf), Some(m2), Some("v2"))
    );
    assert!(dual.weights.extra_magnets["clip"] == e1 && dual.weights.extra_magnets["draft"] == e2);
    let reparsed = Recipe::parse(&dual.effective_toml().unwrap(), Path::new("/r/e.toml")).unwrap();
    assert_eq!(reparsed.weights, dual.weights);
    let local = base.apply_profile("local").unwrap();
    assert!(
        local.weights.path == Some("local/w".into())
            && local.weights.hf.is_none()
            && local.weights.magnet.is_none()
    );
}
