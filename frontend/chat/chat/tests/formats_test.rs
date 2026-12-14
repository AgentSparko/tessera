//! Checks which built-in reply format each chat template picks.

use std::collections::BTreeSet;
use std::path::Path;
use tessera_chat::{FORMATS, Template, pick_format as pick};
use tessera_chat_formats as _;
use tessera_chat_kimi as _;

#[test]
fn picks_builtin_format() {
    let ws = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
    let hf_cases = [
        ("deepseek", Some("deepseek")),
        ("gemma4", Some("gemma4")),
        ("glm53", Some("glm53")),
        ("granite", Some("granite")),
        ("hy4", Some("hy4")),
        ("inkling2", Some("inkling2")),
        ("qwen3", Some("qwen3")),
        ("qwen35", Some("qwen35")),
        ("smollm2", None),
    ];
    let mut tested = BTreeSet::new();
    for (fixture, want) in hf_cases {
        let dir = ws.join("fixtures/hf").join(fixture);
        let chat = Template::load(&dir).unwrap().unwrap();
        let got = pick(&chat).unwrap().map(|(name, _)| name);
        assert_eq!(got, want, "fixture {fixture}");
        if let Some(name) = want {
            tested.insert(name);
        }
    }
    for (source, want) in [
        ("{{ '<tool_call>[' }}", Some("smollm2")),
        (
            "{{ '<|open|>call tool=\"<|open|>argument key=\"' }}",
            Some("kimi_k31"),
        ),
        (
            "{{ '<｜DSML｜ calls>\\n<｜DSML｜ invoke name=\\\"$TOOL_NAME\\\">' }}",
            Some("deepseek_v41"),
        ),
        ("no tools", None),
    ] {
        let chat = Template::new(source.into()).unwrap();
        let got = pick(&chat).unwrap().map(|(n, _)| n);
        assert_eq!(got, want, "{source}");
        if let Some(name) = want {
            tested.insert(name);
        }
    }

    for format in FORMATS.iter() {
        let stem = format.name;
        assert!(
            tested.contains(stem),
            "format {stem} missing from pick test"
        );
    }
}
