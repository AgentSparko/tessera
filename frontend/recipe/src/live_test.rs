use crate::Recipe;
use std::path::Path;

const HF: &str = "a/b@0123456789abcdef0123456789abcdef01234567";
const LIVE: &str = "task=\"live\"~asr_manifest=\"k4\"~tts-manifest=\"b3\"~asr_batch=2~asr_priority=true~tts_slots=2~tts_context=4096~live_tts_ahead_ms=0";
const BOTH: &str = "asr=\"%\"~tts=\"%\"~vad=\"%\"";
/// Cases of extras, `|`, serve. `~` is a new line.
const BAD: &str = r#"
tts="%"|{live}
asr="%"|{live}
asr="a/b@main"|task="live"
asr="../b@0123456789abcdef0123456789abcdef01234567"|task="live"
asr="%"|task="live"~voc_strides="2"
{both}|task="live"~asr_manifest="../k"
{both}|task="live"~asr_batch=0
{both}|task="live"~asr_batch=4294967296
{both}|task="live"~tts_manifest=".hidden"
{both}|task="live"~tts_manifest="abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789x"
{both}|task="live"~asr_priority=1
{both}|task="live"~live_tts_ahead_ms=-1
{both}|task="live"~asr_manifest="k"~asr-manifest="j"
{both}|{live}~[profile.p.serve]~task="generate"
asr="%"|task="transcribe"
|asr_batch=2"#;

fn fill(text: &str) -> String {
    let text = text.replace("{live}", LIVE).replace("{both}", BOTH);
    text.replace('~', "\n").replace('%', HF)
}

fn ok(extra: &str, serve: &str) -> bool {
    let text = format!("[weights]\nhf=\"%\"\n[weights.extra]\n{extra}\n[serve]\n{serve}");
    let recipe = Recipe::parse(&fill(&format!("name=\"n\"\n{text}")), Path::new("r.toml"));
    crate::check_remote(&recipe.unwrap(), "git+x").is_ok()
}

#[test]
fn live_options_checked() {
    assert!(ok("{both}", "{live}") && ok("asr=\"%\"", "task=\"live\""));
    assert!(ok("vad=\"%\"", "task=\"transcribe\""));
    for line in BAD.lines().filter(|l| !l.is_empty()) {
        let (extra, serve) = line.split_once('|').unwrap();
        assert!(!ok(extra, serve), "{line}");
    }
    let text = fill(&format!("name=\"n\"\n[weights]\nhf=\"%\"\n[serve]\n{LIVE}"));
    let recipe = Recipe::parse(&text, Path::new("r.toml")).unwrap();
    let ask = |extra| recipe.companion_manifest(extra);
    assert_eq!(
        (ask("asr"), ask("tts"), ask("vad")),
        (Some("k4"), Some("b3"), None)
    );
}
