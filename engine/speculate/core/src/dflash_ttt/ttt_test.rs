//! Domain-shift falsification and codec tests for online TTT weights.

use super::*;

fn run_shift(cfg: TttCfg, total: usize) -> (Vec<u32>, usize, usize, usize) {
    let (draft_k, top_k, vocab) = (6usize, 32usize, 64u32);
    let mut slot = TttSlot::new(cfg);
    let (mut anchor, mut emitted, mut drafted, mut accepted) =
        (1u32, Vec::with_capacity(total), 0, 0);
    let next_tok = |prev: u32, pos: usize| -> u32 {
        let p = (prev.wrapping_mul(7).wrapping_add(13)) % vocab;
        if pos.is_multiple_of(5) {
            (p + 3) % vocab
        } else {
            p
        }
    };
    while emitted.len() < total {
        let (mut cands, mut logits, mut sim_prev) = (
            Vec::with_capacity(draft_k * top_k),
            Vec::with_capacity(draft_k * top_k),
            anchor,
        );
        for step in 0..draft_k {
            let truth = next_tok(sim_prev, emitted.len() + step);
            let wrong = (truth + 1) % vocab;
            cands.extend([wrong, truth]);
            logits.extend([2.4, 1.8]);
            for r in 2..top_k {
                let t = (wrong + r as u32) % vocab;
                cands.push(if t == truth { vocab + r as u32 } else { t });
                logits.push(1.2 - 0.05 * r as f32);
            }
            sim_prev = truth;
        }
        let (draft_ids, _) = slot.rerank_block(
            anchor,
            (draft_k, top_k),
            (&cands, &logits),
            None,
            (vocab + top_k as u32, false),
        );
        let (mut acc, mut prev, mut samples, mut bonus) = (0, anchor, Vec::new(), 0);
        for (step, &draft_id) in draft_ids.iter().enumerate().take(draft_k) {
            let y = next_tok(prev, emitted.len() + step);
            let base = step * top_k;
            if cfg.on() {
                samples.push(TttSample {
                    prev,
                    draft_ids: cands[base..base + top_k].to_vec(),
                    draft_logits: logits[base..base + top_k].to_vec(),
                    target_ids: vec![y],
                    target_probs: vec![1.0],
                });
            }
            if draft_id == y {
                (acc, prev) = (acc + 1, y);
            } else {
                bonus = y;
                break;
            }
        }
        if acc == draft_k {
            bonus = next_tok(prev, emitted.len() + draft_k);
        }
        (drafted, accepted) = (drafted + draft_k, accepted + acc);
        emitted.extend(draft_ids[..acc].iter().copied().take(total - emitted.len()));
        if emitted.len() < total {
            emitted.push(bonus);
        }
        anchor = bonus;
        if slot.observe_round(samples) {
            let d = slot.compute_delta();
            slot.apply_synced(&d);
        }
    }
    (emitted, drafted, accepted, slot.memory_bytes())
}

#[test]
fn domain_shift_lift() {
    let cfg_on = TttCfg {
        lr: 1.2,
        ..TttCfg::OFF
    };
    let (base_t, base_d, base_a, base_m) = run_shift(TttCfg::OFF, 2000);
    let (ttt_t, ttt_d, ttt_a, ttt_m) = run_shift(cfg_on, 2000);
    assert_eq!(base_t, ttt_t, "target sequence must be exact KL=0");
    assert_eq!(base_m, 0);
    let lift = ttt_a as f64 / ttt_d as f64 - base_a as f64 / base_d as f64;
    assert!(lift > 0.30, "expected >30% lift, got {lift:.3}");
    assert!(ttt_m < 1_000_000, "slot footprint too large: {ttt_m} B");
}

#[test]
fn delta_codec_reset() {
    let cfg = TttCfg {
        lr: 0.5,
        ..TttCfg::OFF
    };
    let (mut lead, mut peer) = (TttSlot::new(cfg), TttSlot::new(cfg));
    lead.observe_round([TttSample {
        prev: 7,
        draft_ids: vec![10, 11, 12],
        draft_logits: vec![2.5, 2.0, 0.5],
        target_ids: vec![11, 10],
        target_probs: vec![0.8, 0.2],
    }]);
    let delta = lead.compute_delta();
    assert!(!delta.is_empty());
    let mut wire = Vec::new();
    delta.encode(&mut wire);
    let mut rd = wire.as_slice();
    let decoded = TttDelta::decode(&mut rd).expect("decode");
    assert_eq!(delta, decoded);
    lead.apply_synced(&delta);
    peer.apply_synced(&decoded);
    assert_eq!(lead.delta(7, 11), peer.delta(7, 11));
    assert!(lead.delta(7, 11) > lead.delta(7, 10));
    lead.reset();
    assert_eq!(lead.delta(7, 11), 0.0);
    let (ids, probs) = extract_top(&[0.1, 3.0, -2.0, 2.5], 2);
    assert_eq!(ids, vec![1, 3]);
    assert!((probs[0] + probs[1] - 1.0).abs() < 1e-6);

    // Markov rerank stops immediately on divergence from graph base token.
    let mut mk = TttSlot::new(cfg);
    mk.observe_round([TttSample {
        prev: 1,
        draft_ids: vec![2, 3],
        draft_logits: vec![1.0, 0.9],
        target_ids: vec![3],
        target_probs: vec![1.0],
    }]);
    let d = mk.compute_delta();
    mk.apply_synced(&d);
    let (picked, lps) = mk.rerank_block(
        1,
        (3, 2),
        (&[2, 3, 4, 5, 6, 7], &[1.0, 0.9, 1.0, 0.2, 1.0, 0.2]),
        Some(&[2, 4, 6]),
        (64, true),
    );
    assert_eq!(picked, vec![3]);
    assert_eq!(lps.len(), 1);

    // Padded OOV candidate ID never beats valid negative logits.
    let (valid_pick, _) =
        mk.rerank_block(1, (1, 2), (&[5, 64], &[-3.0, 0.0]), Some(&[5]), (64, false));
    assert_eq!(valid_pick, vec![5]);

    // Non-divisible TP vocab (163840 across 6 ranks) preserves top-32.
    let mut g = Graph::new(vec![
        tessera_graph::Dim::fixed(tessera_graph::DimName::Vocab, 163_840),
        tessera_graph::Dim::fixed(tessera_graph::DimName::Rows, 6),
    ]);
    let tok_t = TensorType {
        shape: Shape(vec![tessera_graph::DimName::Rows.into()]),
        dtype: DType::U32,
        placement: Placement::Replicated,
    };
    let log_t = TensorType {
        shape: Shape(vec![
            tessera_graph::DimName::Rows.into(),
            tessera_graph::DimName::Vocab.into(),
        ]),
        dtype: DType::Bf16,
        placement: Placement::Replicated,
    };
    let tok_id = NodeId(0);
    let log_id = NodeId(1);
    g.nodes.push(Node {
        op: Op::Input { entry: 0, port: 0 },
        args: Vec::new(),
        ty: tok_t.clone(),
        numerics: None,
    });
    g.nodes.push(Node {
        op: Op::Input { entry: 0, port: 1 },
        args: Vec::new(),
        ty: log_t.clone(),
        numerics: None,
    });
    g.entries.push(tessera_graph::Entry {
        kind: tessera_graph::EntryKind::Step,
        inputs: vec![
            tessera_graph::Port {
                role: Role::Tokens,
                ty: tok_t,
            },
            tessera_graph::Port {
                role: Role::Logits,
                ty: log_t,
            },
        ],
        outputs: vec![
            Output {
                role: Role::Tokens,
                node: tok_id,
            },
            Output {
                role: Role::Logits,
                node: log_id,
            },
        ],
    });
    let out = attach_outputs(&mut g, cfg, Some(&Parts::even(6))).expect("attach");
    assert_eq!(out.k, TTT_TOP_K);
    assert_eq!(out.vocab, 163_840);
    assert_eq!(out.base_out, Some(0));

    // Oversized or truncated wire payloads fail without partial mutation.
    let mut bad_wire = Vec::new();
    push_u32(&mut bad_wire, 1);
    push_u32(&mut bad_wire, 0);
    push_u32(&mut bad_wire, (MAX_BIAS + 1) as u32);
    let mut st = TttState::new(cfg, Some(out), false, 2);
    st.apply_wire(&bad_wire);
    assert_eq!(st.stats(0).1, 0);

    // Flush cadence obeys `ttt_every` strictly even when buffer fills.
    let slow = TttCfg {
        lr: 0.5,
        every: 10,
        ..TttCfg::OFF
    };
    let mut sl = TttSlot::new(slow);
    for round in 1..=10 {
        let batch = (0..10).map(|i| TttSample {
            prev: i,
            draft_ids: vec![1, 2],
            draft_logits: vec![1.0, 0.5],
            target_ids: vec![2],
            target_probs: vec![1.0],
        });
        assert_eq!(sl.observe_round(batch), round == 10);
    }

    // Saturated tables evict weakest entries and skip no-op updates.
    let mut sat = TttSlot::new(slow);
    let fill = TttDelta {
        bias: (0..MAX_BIAS as u32)
            .map(|i| (i, 0.25 + (i as f32) * 1e-4))
            .collect(),
        pairs: Vec::new(),
        left: Vec::new(),
        right: (0..MAX_FACTORS as u32)
            .map(|i| (i, [0.2 + (i as f32) * 1e-4; TTT_RANK]))
            .collect(),
    };
    sat.apply_synced(&fill);
    assert_eq!(sat.updates, 1);
    let weak = TttDelta {
        bias: vec![99_999, 99_998]
            .into_iter()
            .map(|id| (id, 0.05))
            .collect(),
        pairs: Vec::new(),
        left: Vec::new(),
        right: vec![(99_999, [0.05; TTT_RANK])],
    };
    sat.apply_synced(&weak);
    assert_eq!(sat.updates, 1, "rejected weak delta must not bump updates");
    assert!(!sat.bias.contains_key(&99_999));
    let strong = TttDelta {
        bias: vec![(99_999, 1.5)],
        pairs: Vec::new(),
        left: Vec::new(),
        right: vec![(99_999, [1.5; TTT_RANK])],
    };
    sat.apply_synced(&strong);
    assert_eq!(sat.updates, 2);
    assert_eq!(sat.bias.len(), MAX_BIAS);
    assert!(!sat.bias.contains_key(&0), "weakest bias key 0 evicted");
    assert_eq!(sat.bias.get(&99_999), Some(&1.5));
    assert!(!sat.right.contains_key(&0), "weakest factor key 0 evicted");
    assert!(sat.right.contains_key(&99_999));
}
