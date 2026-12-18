use crate::views;

fn args(words: &[&str]) -> Vec<String> {
    words.iter().map(|w| w.to_string()).collect()
}

#[test]
fn views_gates_non_views() {
    assert!(!views(&args(&["mcp"])));
    assert!(!views(&args(&["--version"])));
    assert!(!views(&args(&["--recipe", "x", "mcp"])));
    assert!(!views(&args(&["tune", "--help"])));
    assert!(!views(&args(&["tune", "-h"])));
    assert!(views(&args(&["tune"])));
    for flag in ["--json", "--verbose", "--profile-only", "--script=a.js"] {
        assert!(!views(&args(&["tune", flag])));
    }
    assert!(!views(&args(&["tune", "--events-jsonl"])));
    assert!(!views(&args(&["tune", "--script", "a.js"])));
    assert!(views(&args(&["tune", "--", "--verbose"])));
    assert!(!views(&args(&["teleport", "--host", "a@h", "models"])));
    assert!(views(&args(&["teleport", "a@h"])));
    assert!(views(&args(&["task", "transcribe", "a.wav"])));
    let tr = &["task", "transcribe", "a.wav", "--format", "json"];
    assert!(!views(&args(tr)));
    assert!(views(&args(&[])));
    assert!(views(&args(&["task", "ask", "hi"])));
}
