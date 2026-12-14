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
    assert!(!views(&args(&["tune", "--json"])));
    assert!(!views(&args(&["tune", "--verbose"])));
    assert!(views(&args(&["tune", "--", "--verbose"])));
    assert!(!views(&args(&["teleport", "--host", "a@h", "models"])));
    assert!(views(&args(&["teleport", "a@h"])));
    assert!(views(&args(&["transcribe", "a.wav"])));
    assert!(!views(&args(&["transcribe", "a.wav", "--format", "json"])));
    assert!(views(&args(&[])));
    assert!(views(&args(&["task", "ask", "hi"])));
}
