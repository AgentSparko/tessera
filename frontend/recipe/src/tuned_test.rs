use crate::{Recipe, tuned_toml};
use serde_json::json;
use std::path::Path;

const BASE: &str = "# head\nname = \"t\"\n\n[weights]\nhf = \"a/b\"\n\n[lower]\n# keep me\ncompute = \"bf16\"\n\n[serve]\nkv_dtype = \"fp8\"\nslots = 4\n";

#[test]
fn keeps_layout() {
    let lower = json!({"shape": [["argmax:parts", 4], ["batch:rows", 64]], "favor": "r", "launch": {"graphs": true, "pdl": false}});
    let text = tuned_toml(
        Some(BASE),
        &json!({"lower": lower, "serve": {"kv_dtype": "bf16"}}),
    )
    .unwrap();
    assert!(
        text.starts_with("# head\nname = \"t\"\n\n[weights]"),
        "{text}"
    );
    assert!(text.contains("# keep me\ncompute = \"bf16\""), "{text}");
    assert!(
        text.contains("shape = [\n  [\"argmax:parts\", 4],\n  [\"batch:rows\", 64],\n]"),
        "{text}"
    );
    assert!(text.contains("kv_dtype = \"bf16\"\nslots = 4"), "{text}");
    let got = Recipe::parse(&text, Path::new("r.toml"))
        .unwrap()
        .lower
        .unwrap();
    assert_eq!(
        (got.favor.as_deref(), got.shape.get("argmax", "parts")),
        (Some("r"), Some(4))
    );
    assert!(!got.launch.pdl);
    let gone = tuned_toml(Some(BASE), &json!({"lower": {"compute": null}})).unwrap();
    assert!(!gone.contains("compute = "), "{gone}");
    let bad = json!({"shape": [["argmax:nope", 4]]});
    assert!(tuned_toml(Some(BASE), &json!({"lower": bad})).is_err());
}
