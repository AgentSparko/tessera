//! Unit tests for disk-backed recall and `--bounded-kv` specs.

use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};

fn run_recall(tag: &str, tweak: impl FnOnce(&mut RecallConfig), body: impl FnOnce(&DiskRecall)) {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let dir = tessera_testkit::scratch(&format!("recall_{tag}_{}_{n}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut cfg = RecallConfig::cold(dir.clone());
    tweak(&mut cfg);
    let rec = DiskRecall::open(cfg, None, &Progress::default()).unwrap();
    body(&rec);
    let _ = std::fs::remove_dir_all(&dir);
}

fn turns(spec: &str) -> Vec<Message> {
    spec.split('|')
        .enumerate()
        .map(|(i, s)| Message::text(if i % 2 == 0 { "user" } else { "assistant" }, s))
        .collect()
}

fn last_msg(msgs: &[Message]) -> &str {
    msgs.last().unwrap().content.as_deref().unwrap()
}

fn excerpt_of(text: &str) -> String {
    let s = text.find(RECALL_HEAD).expect("missing recall header");
    let e = text.find(RECALL_TAIL).expect("missing recall tail");
    text[s..e].to_string()
}

fn filler(off: usize, count: usize, tag: &str) -> String {
    (off..off + count)
        .map(|i| format!("Routine {tag} entry #{i} nominal across stations.\n\n"))
        .collect()
}

#[test]
fn parse_bounded() {
    assert!(parse_bounded_spec("off").unwrap().is_none());
    let m = parse_bounded_spec("merge").unwrap().unwrap();
    let s = parse_bounded_spec("streaming").unwrap().unwrap();
    let c = parse_bounded_spec("streaming:64,512,256,256")
        .unwrap()
        .unwrap();
    assert_eq!((m.mode, m.c_max()), (BoundedKvMode::Merge, 2112));
    assert_eq!((s.mode, s.c_max()), (BoundedKvMode::Streaming, 2112));
    assert_eq!((c.mode, c.c_max()), (BoundedKvMode::Streaming, 1088));
    assert!(
        parse_bounded_spec("merge:10,20,30,40").is_err() && parse_bounded_spec("bogus").is_err()
    );
}

#[test]
fn disk_dedup() {
    run_recall(
        "code",
        |_| {},
        |rec| {
            let mut msgs = turns(
                "--- SOURCE FILE: alpha.rs ---\n\n```rust\npub fn quantum_flux_gate() -> u32 { 42 }\n```|Ok.|Weather.|Sunny.|Lunch.|Pasta.|Return value of quantum_flux_gate?",
            );
            rec.augment_messages(&mut msgs);
            assert!(excerpt_of(last_msg(&msgs)).contains("quantum_flux_gate"));
            let st1 = rec.stats();
            assert!(st1.disk_reads >= 1 && st1.lru_bytes == 0 && st1.disk_bytes > 0);
            rec.augment_messages(&mut msgs);
            assert_eq!(
                (
                    rec.stats().records,
                    last_msg(&msgs).matches(RECALL_HEAD).count()
                ),
                (st1.records, 1)
            );
        },
    );
    run_recall(
        "gate",
        |c| c.window_turns = 2,
        |rec| {
            let mut msgs = turns(
                "Budget cap for Orion launch is $1850.|Logged.|Updated budget cap for Orion launch is $1425.|Updated.|Recent A.|Ack.|Say hello in French.",
            );
            rec.augment_messages(&mut msgs);
            assert!(!last_msg(&msgs).contains(RECALL_HEAD));
            msgs.last_mut().unwrap().content = Some("State the Orion launch budget cap?".into());
            rec.augment_messages(&mut msgs);
            let ex = excerpt_of(last_msg(&msgs));
            assert!(ex.contains("$1425") && ex.find("$1850").unwrap() < ex.find("$1425").unwrap());
        },
    );
}

#[test]
fn boilerplate_and_sessions() {
    run_recall(
        "boiler",
        |c| c.window_chars = 120,
        |rec| {
            let hdr =
                "Licensed under Apache 2.0. Standard telemetry specification header.\n".repeat(12);
            let pad = filler(0, 10, "sensor");
            let pa = format!(
                "{hdr}\nSecret vault token for Project Orion is AMBER-42.\n\n{pad}State the Orion vault token?"
            );
            let pb = format!(
                "{hdr}\nQuarterly cafeteria schedule lists pasta on Tuesday.\n\n{pad}State the Orion vault token?"
            );
            let (aa, ab) = (rec.augment_prompt(&pa), rec.augment_prompt(&pb));
            assert!(hdr.len() > 600 && excerpt_of(&aa).contains("AMBER-42"));
            assert!(!ab.contains("AMBER-42") && !ab.contains(RECALL_HEAD));
        },
    );
    run_recall(
        "late",
        |c| (c.window_turns, c.window_chars) = (2, 140),
        |rec| {
            let mut sa = turns(
                "Secret vault key for Helios is RUBY-99.|Ok.|Sky.|Clear.|A.|Ok.|Give the Helios vault key?",
            );
            let mut sb =
                turns("Favorite color is teal.|Ok.|Soup.|Nice.|B.|Ok.|Give the Helios vault key?");
            rec.augment_messages(&mut sa);
            rec.augment_messages(&mut sb);
            assert!(
                excerpt_of(last_msg(&sa)).contains("RUBY-99")
                    && !last_msg(&sb).contains(RECALL_HEAD)
            );
            let pad = filler(0, 10, "conveyor");
            let big = format!(
                "Blueprint code for Reactor Delta is KRYPTON-91.\n\n{pad}Give Reactor Delta blueprint code and prior badge id?"
            );
            let mut late = turns(&format!(
                "Prior operator badge id for Reactor Delta is BADGE-77.|Ok.|Sky.|Ok.|Live turn LIVE-SECRET-55.|Ok.|{big}"
            ));
            rec.augment_messages(&mut late);
            let ex = excerpt_of(last_msg(&late));
            assert!(
                ex.contains("KRYPTON-91")
                    && ex.contains("BADGE-77")
                    && !ex.contains("LIVE-SECRET-55")
            );
        },
    );
}

#[test]
fn updates_and_expansion() {
    run_recall(
        "upd",
        |c| (c.window_chars, c.top_k) = (120, 2),
        |rec| {
            let _ = rec.augment_prompt(&format!("{}Prior summary line?", filler(100, 40, "prior")));
            let (p0, p1, p2) = (
                filler(0, 6, "crate"),
                filler(6, 6, "crate"),
                filler(12, 6, "crate"),
            );
            let p = format!(
                "Policy quota for Meridian account is 100 units.\n\n{p0}Revised policy quota for Meridian account is 250 units.\n\n{p1}Final updated policy quota for Meridian account is 475 units.\n\n{p2}State the Meridian account policy quota?"
            );
            let ex = excerpt_of(&rec.augment_prompt(&p));
            assert!(
                ex.contains("475 units")
                    && ex
                        .find("250 units")
                        .is_none_or(|i| i < ex.find("475 units").unwrap())
            );
            let (h0, h1) = (filler(20, 8, "harbor"), filler(30, 8, "harbor"));
            let qf = format!(
                "Find the active callsign for Sector Omega.\n\n{h0}Dispatch confirms active callsign for Sector Omega is FALCON-9.\n\n{h1}Now answer the task requested at the very beginning."
            );
            assert!(excerpt_of(&rec.augment_prompt(&qf)).contains("FALCON-9"));
            assert!(excerpt_of(&rec.augment_prompt(&qf)).contains("FALCON-9"));
        },
    );
    run_recall(
        "hop",
        |c| c.window_chars = 120,
        |rec| {
            let pad_code = "let filler_var = compute_nominal_step(1, 2, 3, 4, 5, 6);\n".repeat(25);
            let big = format!(
                "--- SOURCE FILE: core/limits.py ---\n\n```python\n{pad_code}\nMAX_CHUNK = BASE_QUOTA_VAL * 2\n```"
            );
            let chunks = store::chunk_text(&big, 120);
            assert!(
                chunks.len() >= 2
                    && chunks
                        .iter()
                        .all(|c| c.starts_with("--- SOURCE FILE: core/limits.py ---"))
            );
            let pad = filler(0, 18, "daemon");
            let p = format!(
                "Module core/limits.py defines constant QUOTA_LIM_X9 from BASE_SEED_K7.\n\nConstant BASE_SEED_K7 equals 64 in config table.\n\n{pad}Give the definition of QUOTA_LIM_X9 in core/limits.py?"
            );
            let ex = excerpt_of(&rec.augment_prompt(&p));
            assert!(ex.contains("QUOTA_LIM_X9") && ex.contains("BASE_SEED_K7 equals 64"));
        },
    );
}
