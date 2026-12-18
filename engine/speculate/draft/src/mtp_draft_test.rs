//! TP regression tests for MTP short-taps and missing-output guards.

use crate::mtp_draft::{MtpDrafter, MtpJob, draft_mtp, draft_mtp_batch};
use crate::spec_len::SpecLen;
use crate::speculate::Drafter;
use tessera_engine::testing::{host_settings, loopback_links, open_ranked_target, two_place};
use tessera_engine::{Engine, Recipe, Weight};
use tessera_engine_hooks::{Error as HookError, Hooks, TapsBuf};
use tessera_graph::{DimExpr, Graph, Node, NodeId, Op, Role, Shape, TensorType, View};
use tessera_models::{mla, mtp};
use tessera_speculate_cases::testing::mla_cfg;
use tessera_testkit::{Noise, weights};

type Link = Box<dyn tessera_engine::comm::Transport>;

fn open_pair(tg: Graph, mg: Graph, (sums, ctl): (Link, Link)) -> (Engine, MtpDrafter) {
    let s = host_settings();
    let r = &Recipe::default();
    let tw: Vec<_> = weights(&tg, &mut Noise(151))
        .into_iter()
        .map(Weight::Floats)
        .collect();
    let mw: Vec<_> = weights(&mg, &mut Noise(157))
        .into_iter()
        .map(Weight::Floats)
        .collect();
    let [ts, ms] = Drafter::share_transport(sums);
    let t = open_ranked_target(tg, 24, &s, two_place(true), (ts, ctl), &tw);
    let mut d = MtpDrafter::open_ranked(mg, 24, (r, &s), two_place(true), ms).unwrap();
    d.load(&mw).unwrap();
    (t, d)
}

fn slice_taps_one(g: &mut Graph) {
    let outs = &mut g.entries[0].outputs;
    let at = outs.iter().position(|p| p.role == Role::Taps).unwrap();
    let src = outs[at].node;
    let n = g.node(src);
    let mut dims = n.ty.shape.0.clone();
    dims[0] = DimExpr::Const(1);
    let ty = TensorType {
        shape: Shape(dims),
        ..n.ty.clone()
    };
    let (sliced, numerics) = (NodeId(g.nodes.len() as u32), n.numerics);
    g.nodes.push(Node {
        op: Op::View(View::Slice {
            axis: 0,
            start: 0.into(),
            len: 1.into(),
        }),
        args: vec![src],
        ty,
        numerics,
    });
    g.entries[0].outputs[at].node = sliced;
}

#[test]
fn tp_mtp_short_taps() {
    let mut cfg = mla_cfg(true, 64);
    (cfg.stack.vocab, cfg.stack.max_seqs) = (128, 2);
    cfg.stack.taps = vec![cfg.stack.layers - 1];
    let tg = mla::stepper::<mla::Moe>(&cfg);
    let mut hg = mtp::stepper::<mla::Moe>(&mtp::config(&cfg, false));
    hg.entries[0].outputs.retain(|p| p.role != Role::Tokens);
    let hidden = cfg.stack.hidden as usize;
    let taps = vec![0.1f32; 2 * hidden];
    let [[s0, s1], [c0, c1]] = loopback_links();
    let (tg1, hg1, taps1) = (tg.clone(), hg.clone(), taps.clone());
    let f = std::thread::spawn(move || {
        let (mut t, mut d) = open_pair(tg1, hg1, (Box::new(s1), Box::new(c1)));
        slice_taps_one(&mut d.core.graph);
        let res = draft_mtp(
            &mut t,
            &mut d,
            &SpecLen::fixed(2),
            0,
            0,
            &[1, 2],
            &TapsBuf::Host(taps1),
            None,
            2,
            2,
            None,
        );
        t.agree_sums_prep(Ok(())).unwrap();
        res.err()
    });
    let (mut t, mut d) = open_pair(tg.clone(), hg, (Box::new(s0), Box::new(c0)));
    let e0 = draft_mtp(
        &mut t,
        &mut d,
        &SpecLen::fixed(2),
        0,
        0,
        &[1, 2],
        &TapsBuf::Host(taps),
        None,
        2,
        2,
        None,
    )
    .err();
    t.agree_sums_prep(Ok(())).unwrap();
    let e1 = f.join().unwrap();
    assert!(matches!(e1, Some(HookError::Rows)), "rank 1 got {e1:?}");
    assert!(matches!(e0, Some(HookError::RowPlace)), "rank 0 got {e0:?}");
    drop((t, d));

    // Missing headed Taps output rejects cleanly without eager indexing.
    let mg = mtp::stepper::<mla::Moe>(&mtp::config(&cfg, false));
    let taps = vec![0.1f32; hidden];
    let [[s0, s1], [c0, c1]] = loopback_links();
    let (tg1, mg1, taps1) = (tg.clone(), mg.clone(), taps.clone());
    let f = std::thread::spawn(move || {
        let (mut t, mut d) = open_pair(tg1, mg1, (Box::new(s1), Box::new(c1)));
        d.core.graph.entries[0]
            .outputs
            .retain(|p| p.role != Role::Taps);
        let job = MtpJob {
            slot: 0,
            old_start: 0,
            new_start: 1,
            tokens: &[1],
            tap_row_off: 0,
        };
        let res = draft_mtp_batch(&mut t, &mut d, &[job], &TapsBuf::Host(taps1), None, 2);
        t.agree_sums_prep(Ok(())).unwrap();
        res.err()
    });
    let (mut t, mut d) = open_pair(tg, mg, (Box::new(s0), Box::new(c0)));
    let job = MtpJob {
        slot: 0,
        old_start: 0,
        new_start: 1,
        tokens: &[1],
        tap_row_off: 0,
    };
    let e0 = draft_mtp_batch(&mut t, &mut d, &[job], &TapsBuf::Host(taps), None, 2).err();
    t.agree_sums_prep(Ok(())).unwrap();
    let e1 = f.join().unwrap();
    assert!(matches!(e1, Some(HookError::Rows)), "rank 1 got {e1:?}");
    assert!(matches!(e0, Some(HookError::RowPlace)), "rank 0 got {e0:?}");
}

#[test]
fn tp_mtp_noncontig_lp() {
    use crate::mtp_headless::draft_batch_headless;
    use tessera_engine::testing::open_engine;
    use tessera_speculate_core::spec_len::{CostModel, ProbeHold};

    let mut cfg = mla_cfg(true, 64);
    (cfg.stack.vocab, cfg.stack.max_seqs) = (128, 2);
    cfg.stack.taps = vec![cfg.stack.layers - 1];
    let mut tg = mla::stepper::<mla::Moe>(&cfg);
    // Keep only token output on unembed.
    for e in &mut tg.entries {
        if e.kind == tessera_graph::EntryKind::Forward {
            e.outputs.retain(|p| p.role != Role::Logits);
        }
    }
    let mut hg = mtp::stepper::<mla::Moe>(&mtp::config(&cfg, false));
    hg.entries[0].outputs.retain(|p| p.role != Role::Tokens);
    let (r, st) = (Recipe::default(), host_settings());
    let tw = weights(&tg, &mut Noise(161));
    let mut target = open_engine(&tg, &tw, 24, &r, &st);
    let mw: Vec<_> = weights(&hg, &mut Noise(163))
        .into_iter()
        .map(Weight::Floats)
        .collect();
    let mut drafter = MtpDrafter::open(hg, 24, &r, &st).unwrap();
    drafter.load(&mw).unwrap();
    let hidden = cfg.stack.hidden as usize;
    let taps = TapsBuf::Host(vec![0.1f32; 4 * hidden]);
    let jobs = [
        MtpJob {
            slot: 0,
            old_start: 0,
            new_start: 2,
            tokens: &[1, 2],
            tap_row_off: 0,
        },
        MtpJob {
            slot: 1,
            old_start: 0,
            new_start: 2,
            tokens: &[3, 4],
            tap_row_off: 2,
        },
    ];
    let specs = [
        SpecLen::adaptive(2, CostModel::mtp()),
        SpecLen::adaptive(2, CostModel::mtp()),
    ];
    let (drafts, lps, _) = draft_batch_headless(
        &mut target,
        &mut drafter,
        &jobs,
        (&taps, None),
        (&[2, 2], &specs, None),
        (None, ProbeHold::None),
    )
    .unwrap();
    assert_eq!((drafts[0].len(), drafts[1].len()), (2, 2));
    assert!(lps[0].is_empty() && lps[1].is_empty());
}
