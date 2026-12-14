use super::recall_test::{excerpt_of, filler, last_msg, run_recall, turns};
use super::{RECALL_HEAD, RecallConfig, chunk_text};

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
            let chunks = chunk_text(&big, 120);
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

#[test]
fn recall_limits() {
    let tweaks: [fn(&mut RecallConfig); 2] = [|c| c.top_k = 1, |c| c.max_chars = 1];
    for tweak in tweaks {
        run_recall(
            "limit",
            |c| {
                c.window_turns = 2;
                tweak(c);
            },
            |rec| {
                let mut msgs = turns(
                    "Budget cap for Orion launch is $1850.|Logged.|Updated budget cap for Orion launch is $1425.|Updated.|Recent A.|Ack.|State the Orion launch budget cap?",
                );
                rec.augment_messages(&mut msgs);
                if rec.cfg.max_chars == 1 {
                    assert!(!last_msg(&msgs).contains(RECALL_HEAD));
                } else {
                    assert_eq!(excerpt_of(last_msg(&msgs)).matches("\n- ").count(), 1);
                }
            },
        );
    }
}
