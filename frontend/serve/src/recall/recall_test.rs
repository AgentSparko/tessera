//! Unit tests for disk-backed recall.

use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};

pub(super) fn run_recall(
    tag: &str,
    tweak: impl FnOnce(&mut RecallConfig),
    body: impl FnOnce(&DiskRecall),
) {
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

pub(super) fn turns(spec: &str) -> Vec<Message> {
    spec.split('|')
        .enumerate()
        .map(|(i, s)| Message::text(if i % 2 == 0 { "user" } else { "assistant" }, s))
        .collect()
}

pub(super) fn last_msg(msgs: &[Message]) -> &str {
    msgs.last().unwrap().content.as_deref().unwrap()
}

pub(super) fn excerpt_of(text: &str) -> String {
    let s = text.find(RECALL_HEAD).expect("missing recall header");
    let e = text.find(RECALL_TAIL).expect("missing recall tail");
    text[s..e].to_string()
}

pub(super) fn filler(off: usize, count: usize, tag: &str) -> String {
    (off..off + count)
        .map(|i| format!("Routine {tag} entry #{i} nominal across stations.\n\n"))
        .collect()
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
fn cross_file_deps() {
    run_recall(
        "deps",
        |c| c.window_turns = 1,
        |rec| {
            let alpha = "--- SOURCE FILE: alpha.rs ---\n\n```rust\npub fn quantum_flux_gate(x: u32) -> u32 { x * 42 }\n```";
            let beta = "--- SOURCE FILE: beta.rs ---\n\n```rust\nuse crate::alpha::quantum_flux_gate;\n\nfn calibrate_margin() -> u32 {\n    quantum_flux_gate(3)\n}\n```";
            let mut msgs = turns(&format!("{alpha}|Ok.|{beta}|Ok.|Explain calibrate_margin?"));
            rec.augment_messages(&mut msgs);
            let ex = excerpt_of(last_msg(&msgs));
            assert!(ex.contains("quantum_flux_gate(3)") && ex.contains("x * 42"));
        },
    );
}

#[test]
fn store_reopen() {
    let dir = tessera_testkit::scratch("recall_reopen");
    let open = || DiskRecall::open(RecallConfig::cold(dir.clone()), None, &Progress::default());
    let rec = open().unwrap();
    assert!(open().is_err());
    let chat = "Shared opener.|Ok.|Vault code for Vega is OMEGA-7.|Ok.|Filler one.|Ok.|Filler two.|Ok.|Give the Vega vault code?";
    rec.augment_messages(&mut turns(chat));
    let n = rec.stats().records;
    drop(rec);
    let rec = open().unwrap();
    assert_eq!(rec.stats().records, n);
    let mut msgs = turns(chat);
    rec.augment_messages(&mut msgs);
    assert!(excerpt_of(last_msg(&msgs)).contains("OMEGA-7"));
    assert_eq!(rec.stats().records, n);
    drop(rec);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn chat_isolation() {
    run_recall(
        "chains",
        |_| {},
        |rec| {
            let chat = |mid: &str| {
                let tail = "Ok.|Filler one.|Ok.|Filler two.|Ok.|Give the Vega vault code?";
                turns(&format!("Shared opener.|Ok.|{mid}|{tail}"))
            };
            let (mut a, mut b) = (
                chat("Vault code for Vega is OMEGA-7."),
                chat("Favorite snack is pretzels."),
            );
            rec.augment_messages(&mut a);
            rec.augment_messages(&mut b);
            assert!(excerpt_of(last_msg(&a)).contains("OMEGA-7"));
            assert!(!last_msg(&b).contains(RECALL_HEAD));
            // Multi-part user turns preserve parts while indexing and recalling.
            let mut mp = chat("placeholder");
            mp[2] = Message::parts(
                "user",
                vec![
                    MessagePart::Text {
                        text: "Vault code for Vega ".into(),
                    },
                    MessagePart::Text {
                        text: "is OMEGA-7.".into(),
                    },
                ],
            );
            *mp.last_mut().unwrap() = Message::parts(
                "user",
                vec![
                    MessagePart::Text {
                        text: "<reminder>be exact</reminder>".into(),
                    },
                    MessagePart::Text {
                        text: "Give the Vega vault code?".into(),
                    },
                ],
            );
            rec.augment_messages(&mut mp);
            let parts = mp.last().unwrap().parts.as_ref().unwrap();
            assert_eq!(parts.len(), 2);
            let joined = mp.last().unwrap().joined_text().unwrap();
            assert!(excerpt_of(&joined).contains("OMEGA-7"));
        },
    );
}

#[test]
fn torn_tail_truncates() {
    use std::io::Write;
    let dir = tessera_testkit::Scratch::new("recall-torn");
    let mut s = store::RecallStore::open(&dir, 0).unwrap();
    s.append(1, 0, "first surviving record").unwrap();
    drop(s);
    // Append a torn record longer than the next appended record.
    let mut f = std::fs::OpenOptions::new()
        .append(true)
        .open(dir.join("records.bin"))
        .unwrap();
    f.write_all(b"TRCL").unwrap();
    f.write_all(&500u32.to_le_bytes()).unwrap();
    f.write_all(&[b'x'; 200]).unwrap();
    drop(f);
    let mut s = store::RecallStore::open(&dir, 0).unwrap();
    assert_eq!(
        s.next_record().unwrap().unwrap().text,
        "first surviving record"
    );
    assert!(s.next_record().unwrap().is_none());
    s.append(1, 1, "short").unwrap();
    drop(s);
    let mut s = store::RecallStore::open(&dir, 0).unwrap();
    assert_eq!(
        s.next_record().unwrap().unwrap().text,
        "first surviving record"
    );
    assert_eq!(s.next_record().unwrap().unwrap().text, "short");
    assert!(s.next_record().unwrap().is_none());
}

#[test]
fn centered_mmr_recall() {
    use super::bm25::{fuse_gated_mmr, normalize_l2, unit_centroid};

    // Centered MMR picks distinct evidence over near-duplicate.
    let v0 = normalize_l2(&[0.90, 0.43, 0.0, 0.0]);
    let v1_dup = normalize_l2(&[0.89, 0.45, 0.0, 0.0]);
    let v2_distinct = normalize_l2(&[0.88, 0.0, 0.47, 0.0]);
    let v3_bg = normalize_l2(&[0.98, 0.1, 0.1, 0.0]);
    let v4_bg = normalize_l2(&[0.99, 0.05, 0.05, 0.0]);
    let vecs = vec![v0, v1_dup, v2_distinct, v3_bg, v4_bg];
    let centroid = unit_centroid(&vecs, 0..vecs.len()).unwrap();
    let dense_raw = vec![(0, 0.90), (1, 0.89), (2, 0.86)];
    let picked = fuse_gated_mmr(
        &[],
        &dense_raw,
        &dense_raw,
        &vecs,
        Some(&centroid),
        1.8,
        0.35,
        2,
    );
    assert_eq!(picked, vec![0, 2]);

    // Centroid hubness removal surfaces a zero-keyword needle.
    let mut cfg = RecallConfig::sysmem();
    cfg.window_turns = 1;
    cfg.top_k = 2;
    cfg.min_cos = 0.35;
    let emb: EmbedFn = Box::new(|text: &str| {
        if text.contains("Kiasma") {
            Some(vec![0.10, 0.99, 0.0, 0.0])
        } else if text.contains("Helsinki") {
            Some(vec![0.45, 0.35, 0.0, 0.82])
        } else {
            Some(vec![0.99, 0.05, 0.05, 0.0])
        }
    });
    let rec = DiskRecall::open(cfg, Some(emb), &Progress::default()).unwrap();
    let mut msgs = turns(
        "Afternoon weather story one.|Ok.|Afternoon weather story two.|Ok.|Afternoon weather story three.|Ok.|Afternoon weather story four.|Ok.|Mandy lives near the Kiasma art museum.|Ok.|Recent chat.|Ok.|Which person visited Helsinki?",
    );
    rec.augment_messages(&mut msgs);
    let ex = excerpt_of(last_msg(&msgs));
    assert!(ex.contains("Kiasma"));
}

#[test]
fn mmr_gate_system_tools() {
    // Budget-gated MMR stops before low-utility tail distractors.
    let bm = vec![(0, 10.0), (1, 9.5), (2, 9.0), (3, 8.5), (4, 8.0), (5, 7.5)];
    let dn = vec![
        (0, 0.90),
        (1, 0.85),
        (2, 0.80),
        (3, 0.75),
        (4, 0.70),
        (5, 0.65),
        (6, 0.36),
        (7, 0.35),
    ];
    let vecs: Vec<Vec<f32>> = (0..8)
        .map(|i| {
            let mut v = vec![0.0f32; 8];
            v[i] = 1.0;
            v
        })
        .collect();
    let picked = fuse_gated_mmr(&bm, &dn, &[], &vecs, None, 1.8, 0.35, 10);
    assert_eq!(picked.len(), 6);

    // Cold Turn-1 system `<tools>` overflow recalls atomic JSON schema.
    let mut cfg = RecallConfig::sysmem();
    cfg.window_turns = 4;
    cfg.window_chars = 200;
    let rec = DiskRecall::open(cfg, None, &Progress::default()).unwrap();
    let sys = concat!(
        "Rules.\n<tools>\n",
        r#"{"type":"function","function":{"name":"comfyui_generate","description":"Generate images via ComfyUI.","parameters":{"type":"object","properties":{"seed":{"type":"integer"}}}}}"#,
        "\n",
        r#"{"type":"function","function":{"name":"pg_readonly_query","description":"Run read-only PostgreSQL query.","parameters":{"type":"object","properties":{"sql":{"type":"string"}}}}}"#,
        "\n</tools>\n",
    );
    let mut msgs = vec![
        Message::text("system", sys),
        Message::text("user", "Generate an image via ComfyUI with seed 42."),
    ];
    rec.augment_messages(&mut msgs);
    let ex = excerpt_of(last_msg(&msgs));
    assert!(ex.contains("\"comfyui_generate\"") && ex.contains("\"seed\""));
}
