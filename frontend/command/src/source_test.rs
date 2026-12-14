use crate::source::{
    Origin, Source, kindling_arch, kindling_bytes, peers_count, router_origin, split,
};
use tessera_engine::progress::Progress;

const GLM53: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../examples/recipes/glm53-moe"
);

fn words(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_string()).collect()
}

fn origin(value: &str) -> Option<Origin> {
    split(&words(&["--model", value])).ok()?.0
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
}

#[test]
fn recipe_room() {
    use crate::size::check_room;
    let free = 6 << 30;
    assert!(check_room(free, free).is_ok());
    let error = check_room(15_910_108_672, free).unwrap_err();
    assert!(error.to_string().contains("15.91 GB"));
}

/// A recipe's module rules ride in the serve options.
#[test]
fn options_carry_rules() {
    let mut source = Source::open(Some(Origin::Recipe(GLM53.into())), Progress::default()).unwrap();
    source.cache = Some(tessera_testkit::scratch("recipes"));
    let options = source.options(&[]).unwrap();
    let lower = options.lower.unwrap();
    let names: Vec<&str> = lower.rules.iter().map(|r| r.name).collect();
    assert_eq!(names, ["glm53_moe"]);
    assert_eq!(lower.favor.as_deref(), Some("glm53_moe"));
    assert!(options.module.is_some());
}

/// The built-in recipe reads, with its weights and a manifest.
#[test]
fn default_recipe_reads() {
    let source = Source::open_or_kind(None, None, Progress::default()).unwrap();
    let recipe = source.recipe.unwrap();
    assert!(recipe.weights.hf.is_some());
    assert!(recipe.flags().iter().any(|(flag, _)| flag == "--manifest"));
}

/// `--recipe` and `--model` pair without fetching recipe weights.
#[test]
fn pairs_model_override() {
    let forward = words(&["--recipe", "gemma-4-e4b", "--model", "local/weights"]);
    let reverse = words(&["--model", "local/weights", "--recipe", "gemma-4-e4b"]);
    for given in [forward, reverse] {
        let (origin, rest) = split(&given).expect("paired flags split");
        assert!(rest.is_empty() && matches!(origin, Some(Origin::Paired(_, _))));
        let mut source = Source::open(origin, Progress::default()).expect("source opens");
        source.cache = None;
        let options = source.options(&[]).expect("options build without cache");
        assert_eq!(options.model, std::path::Path::new("local/weights"));
        assert_eq!(options.name.as_deref(), Some("gemma-4-e4b"));
        assert_eq!(options.kv_dtype, None);
    }
    let (origin, _) = split(&words(&["--recipe", GLM53, "--model", "local/weights"])).unwrap();
    let mut source = Source::open(origin, Progress::default()).unwrap();
    source.cache = Some(tessera_testkit::scratch("recipes"));
    let options = source.options(&[]).unwrap();
    assert_eq!(options.model, std::path::Path::new("local/weights"));
    assert_eq!(options.lower.unwrap().favor.as_deref(), Some("glm53_moe"));
    assert!(options.module.is_some());
    assert!(
        split(&words(&[
            "--recipe",
            "gemma-4-e4b",
            "--recipe",
            "qwen3-0.6b"
        ]))
        .is_err()
    );
    assert!(split(&words(&["--model", "a", "--model", "b"])).is_err());
}

#[test]
fn parses_router_origin() {
    let given = words(&["--recipe", "kindling:inkling-2-mini:metal"]);
    assert!(
        matches!(split(&given), Ok((Some(Origin::Kindling(ref s)), _)) if s == "inkling-2-mini:metal")
    );
    assert!(matches!(
        router_origin("qwen3-0.6b"),
        Ok(Origin::Builtin("qwen3-0.6b"))
    ));
    assert!(matches!(router_origin("catalog:qwen3"), Ok(Origin::Catalog(ref f)) if f == "qwen3"));
    assert!(
        matches!(router_origin("kindling:m:metal"), Ok(Origin::Kindling(ref s)) if s == "m:metal")
    );
    assert!(
        matches!(router_origin("hf:Qwen/Qwen3-0.6B"), Ok(Origin::Hub(ref s)) if s == "Qwen/Qwen3-0.6B")
    );
    assert!(router_origin("hf:bad").is_err());
    assert!(matches!(
        router_origin("git+https://x/r#0123456789abcdef0123456789abcdef01234567"),
        Ok(Origin::Recipe(_))
    ));
    assert!(matches!(router_origin(GLM53), Ok(Origin::Recipe(_))));
    assert!(matches!(router_origin("models/qwen"), Ok(Origin::Model(_))));
    assert_eq!(peers_count(&words(&["--peers", "a:1,b:2"])), Some(2));
    assert_eq!(peers_count(&words(&["--ranks", "4"])), Some(4));
    assert_eq!(peers_count(&words(&["--ranks", "0"])), None);
    assert_eq!(kindling_arch("host", "cpu"), std::env::consts::ARCH);
    assert_eq!(kindling_arch("cuda", "sm_75"), "sm_75");
    let mut specs = crate::size::Specs::default();
    (specs.free, specs.host) = (Some(20 << 30), [128 << 30, 100 << 30]);
    assert_eq!(kindling_bytes("m:host", &specs), 100 << 30);
    assert_eq!(kindling_bytes("m:cuda", &specs), 20 << 30);
}
