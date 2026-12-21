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

#[test]
fn think_and_history() {
    run_recall(
        "think",
        |c| c.window_turns = 2,
        |rec| {
            let mut m1 = turns(
                "Vault token for Sirius is SAPPHIRE-WREN-7842.|<think>scratchpad ZEBRA-999</think>Noted.|Mid.|Ok.|Recent.|Ok.|Give the Sirius vault token?",
            );
            rec.augment_messages(&mut m1);
            assert!(excerpt_of(last_msg(&m1)).contains("SAPPHIRE-WREN-7842"));
            // Stripping `<think>` preserves the session chain hash.
            let mut m2 = turns(
                "Vault token for Sirius is SAPPHIRE-WREN-7842.|Noted.|Mid.|Ok.|Recent.|Ok.|What was the SAPPHIRE-WREN-7842 token?",
            );
            rec.augment_messages(&mut m2);
            let ex = excerpt_of(last_msg(&m2));
            assert!(ex.contains("SAPPHIRE-WREN-7842") && !ex.contains("ZEBRA-999"));
            let mut m3 = turns(
                "Vault token for Sirius is SAPPHIRE-WREN-7842.|Noted.|Mid.|Ok.|Recent.|Ok.|thanks!",
            );
            rec.augment_messages(&mut m3);
            assert!(!last_msg(&m3).contains(RECALL_HEAD));
        },
    );
    run_recall(
        "history",
        |c| (c.window_turns, c.top_k) = (2, 1),
        |rec| {
            let mut msgs = turns(
                "orion_budget = $1850|Logged.|Weather sunny.|Ok.|Lunch pasta.|Ok.|orion_budget = $1425|Updated.|Mid A.|Ok.|Mid B.|Ok.|Recent.|Ok.|What was orion_budget originally?",
            );
            rec.augment_messages(&mut msgs);
            let ex = excerpt_of(last_msg(&msgs));
            assert!(ex.contains("$1850") || ex.contains("$1425"));
            assert!(super::bm25::asks_history(
                "Give the orion_budget value originally?"
            ));
            assert!(!super::bm25::asks_history(
                "Give the current orion_budget value?"
            ));
        },
    );
}

#[test]
fn recall_tiers_gpu_scorer() {
    use super::{DiskRecall, RecallTier};
    use tessera_engine::{Settings, progress::Progress};
    assert_eq!(RecallTier::parse("nvme").unwrap(), RecallTier::Nvme);
    assert_eq!(RecallTier::parse("sysmem").unwrap(), RecallTier::Sysmem);
    assert_eq!(RecallTier::parse("gpu").unwrap(), RecallTier::Gpu);
    assert!(RecallTier::parse("tape").is_err());

    let mut cfg = RecallConfig::sysmem();
    cfg.window_turns = 2;
    let mem = DiskRecall::open(cfg.clone(), None, &Progress::default()).unwrap();
    let mut m1 =
        turns("Cipher key for Vega is COBALT-7.|Ok.|Mid.|Ok.|Recent.|Ok.|Vega cipher key?");
    mem.augment_messages(&mut m1);
    assert!(excerpt_of(last_msg(&m1)).contains("COBALT-7"));
    let st = mem.stats();
    assert_eq!((st.disk_bytes, st.disk_reads), (0, 0));

    cfg.tier = RecallTier::Gpu;
    let emb: super::EmbedFn = Box::new(|t| {
        Some(if t.contains("COBALT") || t.contains("secret") {
            vec![1.0, 0.0, 0.0, 0.0]
        } else {
            vec![0.0, 1.0, 0.0, 0.0]
        })
    });
    let gpu = DiskRecall::open_with_settings(
        cfg,
        Some(emb),
        Some(Settings::default()),
        &Progress::default(),
    )
    .unwrap();
    let mut m2 =
        turns("Primary vault code is COBALT-7.|Ok.|Mid.|Ok.|Recent.|Ok.|Share the secret?");
    gpu.augment_messages(&mut m2);
    assert!(excerpt_of(last_msg(&m2)).contains("COBALT-7"));
    assert!(gpu.inner.lock().unwrap().scorer.is_some());

    // Normalization, CJK bigrams, camelCase, and alternate tool tags.
    let toks = super::bm25::tokenize(
        "con\u{FB01}gure\u{00AD} getToolSchema \u{5546}\u{4E1A}\u{94F6}\u{884C}",
    );
    assert!(toks.iter().any(|t| t == "configure"));
    assert!(toks.iter().any(|t| t == "schema"));
    assert!(toks.iter().any(|t| t == "\u{94F6}\u{884C}"));

    let rec2 = DiskRecall::open(RecallConfig::sysmem(), None, &Progress::default()).unwrap();
    let alt_sys = concat!(
        "Rules.\n<available_tools>\n",
        r#"{"name":"inspectCluster","parametersJsonSchema":{"type":"object","properties":{"nodeId":{"type":"string"}}}}"#,
        "\n",
        r#"{"name":"drainQueue","parametersJsonSchema":{"type":"object","properties":{"queue":{"type":"string"}}}}"#,
        "\n</available_tools>",
    );
    let mut m3 = vec![
        tessera_chat::Message::text("system", alt_sys),
        tessera_chat::Message::text("user", "Call inspect cluster with node id."),
    ];
    rec2.augment_messages(&mut m3);
    assert!(excerpt_of(last_msg(&m3)).contains("\"inspectCluster\""));

    // Inline parenthesized enumeration splitting.
    let clauses = super::bm25::split_sub_queries(
        "Check claims: (1) Alpha paper reports 25bps cut (2) Beta paper covers housing (3) Gamma paper tests spreads",
    );
    assert_eq!(clauses.len(), 4);
    assert!(clauses[1].starts_with("(1) Alpha"));
    assert!(clauses[3].starts_with("(3) Gamma"));

    // Starved rare stem concept under opaque-code spike and multi-entity lift.
    let mut idx = super::bm25::Bm25Index::default();
    let chains = [42u64];
    let scope = super::bm25::Scope {
        chains: &chains,
        exclude_turns: None,
        max_doc: None,
    };
    for d in 0..50 {
        let text = match d {
            0..4 => "Ticket Q99124 routine audit entry",
            4..8 => "Ticket Q99125 routine audit entry",
            8 => "Wafer photolithography scanner calibration failed",
            9..19 => "Meridian cluster latency report status nominal",
            19 => "Helios backup policy confirmed",
            _ => "Nominal daily telemetry archive",
        };
        idx.add(d, 42, 0, text);
    }
    let q_code = idx.score(
        "Which photolithography issue links Q99124 and Q99125?",
        scope,
    );
    let p_code = q_code.iter().position(|&(d, _)| d == 8).unwrap();
    assert!(p_code > 0 && p_code < 6 && q_code[p_code].1 < q_code[0].1);
    let q_ent = idx.score("Compare Meridian and Helios latency report status", scope);
    let p_ent = q_ent.iter().position(|&(d, _)| d == 19).unwrap();
    assert!(p_ent > 0 && p_ent < 6 && q_ent[p_ent].1 < q_ent[0].1);
    let mut v = vec![vec![0.0f32; 24]; 24];
    (0..24).for_each(|i| v[i][i] = 1.0);
    (v[11][11], v[11][14]) = (0.9367, 0.35);
    (16..20).for_each(|d| (v[d][d], v[d][14]) = (0.76, 0.65));
    let f = |(i, d)| ((d, 10.0 - i as f32 * 0.5), (d, 0.95 - i as f32 * 0.05));
    let (g, o) = (super::bm25::fuse_gated_mmr, [10, 14, 16, 17, 18, 19, 11]);
    let (bm, dn): (Vec<_>, Vec<_>) = o.into_iter().enumerate().map(f).unzip();
    let p = g(&bm, &dn, &dn, &v, None, 1.0, 0.2, 3);
    assert!(p.contains(&10) && p.contains(&11));
    let (b2, c2): (Vec<_>, Vec<_>) = (0..10).enumerate().map(f).unzip();
    assert_eq!(g(&b2, &c2[..6], &c2, &v, None, 1.0, 0.2, 10).len(), 8);
}
