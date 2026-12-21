//! Unit tests for `dflash_beam` config, planning, and tree selection.

use crate::dflash_beam::{
    BatchGeom, BeamCfg, BeamFork, BeamOutputs, BeamPlan, build_tree, decode_draft, decode_forks,
    encode_draft, encode_forks, plan_batch_pages, plan_pass2,
};

#[test]
fn rejects_empty_seeds() {
    let fork = BeamFork {
        seed: Vec::new(),
        pos_offset: 1,
        root_lp: 0.0,
        is_chain: false,
    };
    assert_eq!(decode_forks(&encode_forks(&[fork])), None);
    for is_chain in [false, true] {
        let plan = BeamPlan {
            forks: vec![BeamFork {
                seed: Vec::new(),
                pos_offset: 1,
                root_lp: 0.0,
                is_chain,
            }],
        };
        let tree = build_tree(
            1,
            &[5],
            Some(&[-0.1]),
            &plan,
            &[(vec![6], Some(vec![-0.1]))],
            2,
        );
        assert_eq!(tree.best_linear, vec![5]);
    }
}

#[test]
fn beam_plan_and_tree() {
    let off = BeamCfg::from_knob(|_, _| None);
    assert!(!off.on() && off.mode_tag() == [0; 8]);
    let on = BeamCfg::from_knob(|_, k| match k {
        "beam_passes" => Some(2),
        "beam_width" => Some(3),
        "beam_chain_conf" => Some(80),
        "beam_fork_gap" => Some(150),
        _ => None,
    });
    assert!(on.on() && on.width == 3 && on.mode_tag()[0] == 2);

    let bo = BeamOutputs {
        ids_out: 3,
        vals_out: 4,
        k: 4,
        vocab: 16,
    };
    let parsed = bo.parse_top1(&[5, 16, 2, 5], &[3.0, 9.0, 2.0, 1.0]);
    assert_eq!(parsed, vec![(5, 3.0), (2, 2.0)]);
    assert_eq!(bo.parse_top1(&[1, 2], &[f32::NAN, -1.0]), vec![(2, -1.0)]);

    // Depth-1 fork selection respects `fork_gap_cent` and `width`.
    let p1 = [5u32, 6, 7, 8];
    let lps = [-0.2f32, -0.8, -1.2, -1.5];
    let top1 = [(5u32, 4.0f32), (2, 3.9), (9, 2.7), (11, 1.0)];
    let plan = plan_pass2(on, &p1, Some(&lps), &top1, 4, 4);
    assert_eq!(plan.forks.len(), 3);
    assert!(plan.forks.iter().all(|f| !f.is_chain && f.pos_offset == 1));
    assert_eq!(
        plan.forks.iter().map(|f| f.seed[0]).collect::<Vec<_>>(),
        vec![5, 2, 9]
    );

    // Paged batch planning uses graph `lane_width` (`5`), preventing slot collisions.
    let bp = plan_batch_pages(
        BatchGeom {
            base_slot: 0,
            slots: 3,
            lane_width: 5,
            table_len: 15,
            page: 16,
            blocked: false,
            pool_pages: 15,
            base_start: 4,
            block: 5,
        },
        &plan.forks,
    )
    .expect("batchable");
    assert_eq!(bp.copies, vec![(0, 5, 5), (0, 10, 5)]);
    assert_eq!(bp.slot_pages, vec![(1, vec![5]), (2, vec![10])]);
    assert_eq!(bp.restore, vec![(1, vec![5]), (2, vec![10])]);

    // Pass 1 remains in `BeamTree.nodes` when Pass 2 skips.
    let skip_tree = build_tree(1, &p1, Some(&lps), &plan, &[], 4);
    assert_eq!(skip_tree.best_linear, p1);
    assert_eq!(skip_tree.nodes.len(), 1 + p1.len());

    // Alternative root wins when joint expected accept beats Pass 1.
    let p2_alt_wins = vec![
        (vec![10, 11, 12, 13], Some(vec![-2.0, -2.0, -2.0, -2.0])),
        (vec![20, 21, 22, 23], Some(vec![-0.02, -0.02, -0.02, -0.02])),
        (vec![30, 31, 32, 33], Some(vec![-1.5, -1.5, -1.5, -1.5])),
    ];
    let alt_tree = build_tree(1, &p1, Some(&lps), &plan, &p2_alt_wins, 4);
    assert_eq!(alt_tree.best_linear, vec![2, 20, 21, 22]);

    // Topological truncation keeps parent-before-child ordering.
    let cut = alt_tree.truncate(6);
    assert_eq!(cut.len(), 6);
    assert!(cut[0].parent.is_none());
    for (i, n) in cut.iter().enumerate().skip(1) {
        let p = n.parent.expect("child has parent");
        assert!(p < i && cut[p].depth + 1 == n.depth);
    }

    // Mask-free chain replays `p1` at offset 1 (`draft_k + 1`).
    let hi_lps = [-0.05f32; 4];
    let cplan = plan_pass2(on, &p1, Some(&hi_lps), &top1, 4, 5);
    assert_eq!(
        decode_forks(&encode_forks(&cplan.forks)),
        Some(cplan.forks.clone())
    );
    assert!(
        cplan.forks.len() == 1
            && cplan.forks[0].is_chain
            && cplan.forks[0].pos_offset == 1
            && cplan.forks[0].seed == p1
    );
    // Matching prefix accepts extension. Mismatched prefix keeps Pass 1.
    let ctree = build_tree(
        1,
        &p1,
        Some(&hi_lps),
        &cplan,
        &[(vec![6, 7, 8, 43], Some(vec![-0.1; 4]))],
        5,
    );
    assert_eq!(ctree.best_linear, vec![5, 6, 7, 8, 43]);
    assert_eq!(ctree.nodes.len(), 1 + 5);
    let mismatch = build_tree(
        1,
        &p1,
        Some(&hi_lps),
        &cplan,
        &[(vec![99, 7, 8, 43], Some(vec![-0.1; 4]))],
        5,
    );
    assert_eq!(mismatch.best_linear, p1);

    // NaN at index 0 keeps alternate roots calibrated.
    let nan_lps = [f32::NAN, -0.5, -0.5, -0.5];
    let ntree = build_tree(1, &p1, Some(&nan_lps), &plan, &p2_alt_wins, 5);
    assert_eq!(ntree.best_linear, vec![2, 20, 21, 22]);
    assert!(ntree.best_lps.as_ref().unwrap()[0] < 0.0);
    assert_eq!(
        decode_draft(&encode_draft(&ntree.best_linear, ntree.best_lps.as_deref())),
        Some((ntree.best_linear, ntree.best_lps))
    );
}
