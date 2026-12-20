use super::chunk::{self, chunk_text};

#[test]
fn code_chunks() {
    let hdr = "--- SOURCE FILE: src/gate.rs ---";
    let src = format!(
        "{hdr}\n\n```rust\nuse crate::core::Reactor;\nuse std::fmt;\n\n/// Opens the gate.\n#[inline]\npub fn open_gate(r: &Reactor) -> u32 {{\n    r.level()\n}}\n\nimpl Gate {{\n    pub fn close(&self) {{}}\n}}\n```\n\nNotes about the gate."
    );
    let chunks = chunk_text(&src, 120);
    assert_eq!(chunks.len(), 4);
    assert!(chunks[..3].iter().all(|c| c.starts_with(hdr)));
    assert!(chunks[0].ends_with("use std::fmt;") && chunks[3] == "Notes about the gate.");
    assert!(chunks[1].contains("/// Opens the gate.\n#[inline]\npub fn open_gate"));
    assert_eq!(chunk::defs(&chunks[1]), ["open_gate"]);
    assert_eq!(chunk::defs(&chunks[2]), ["close"]);
    assert_eq!(chunk::refs(&chunks[1]), ["Reactor", "open_gate"]);
    assert!(chunk::refs(&chunks[0]).contains(&"Reactor"));
    let body = "        let v = value_a + value_b + value_c;\n".repeat(10);
    let methods: String = (0..6)
        .map(|i| format!("    pub fn step_{i}(&self) -> u32 {{\n{body}    }}\n"))
        .collect();
    let long = chunk_text(&format!("```rust\nimpl Engine {{\n{methods}}}\n```"), 120);
    assert_eq!(long.len(), 6);
    assert!(
        long.iter()
            .all(|c| c.starts_with("```rust\nimpl Engine {\n    pub fn step_"))
    );

    let diff_and_tools = concat!(
        "<tool_definitions>\n",
        r#"{"name":"fetch_metrics","inputSchema":{"type":"object","properties":{"windowSec":{"type":"integer"}}}}"#,
        "\n</tool_definitions>\n\n",
        "diff --git a/src/net.rs b/src/net.rs\n",
        "pub fn send_packet(id: u32) -> u32 {\n    id + 1\n}\n",
    );
    let parsed = chunk_text(diff_and_tools, 120);
    assert!(parsed.iter().any(|c| c.contains("\"fetch_metrics\"")));
    assert!(
        parsed
            .iter()
            .any(|c| c.starts_with("diff --git a/src/net.rs"))
    );
    let s = chunk::sanitize_recalled_unicode;
    assert_eq!(s("ok").as_ptr(), "ok".as_ptr());
    let d = "A\u{00A0}b\u{200B} ca\u{00AD} pi\u{00AD}\ntal +1\u{202F}%\u{FEFF}";
    assert_eq!(s(d), "A b capital +1 %");
}
