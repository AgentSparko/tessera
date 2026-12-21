//! TP=2 sharding and numerical parity tests for Hy4-flash.

use tessera_graph::{Graph, NodeId, Op, Parts, PathSeg, Placement, Stage};
use tessera_graph_passes::{MoeShard, shard_mode};
use tessera_interp::{Tensor, run, run_parts};
use tessera_models_moe::hy4::{Config, PlainLatent, RotatedLatent, program, stepper};
use tessera_testkit::{Noise, max_abs_diff, weights};

fn live_all_reduces(g: &Graph) -> usize {
    let mut live = vec![false; g.nodes.len()];
    let mut stack: Vec<NodeId> = g.entries[0].outputs.iter().map(|o| o.node).collect();
    while let Some(id) = stack.pop() {
        if !std::mem::replace(&mut live[id.0 as usize], true) {
            stack.extend(g.node(id).args.iter().copied());
        }
    }
    g.nodes
        .iter()
        .enumerate()
        .filter(|(i, n)| live[*i] && matches!(&n.op, Op::Row(r) if r.0.contains(&Stage::AllReduce)))
        .count()
}

#[test]
fn hy4_tp2_shard_counts() {
    let g = stepper::<RotatedLatent>(&Config::hy4_flash(1, 2048));
    for (name, mode) in [("EP", MoeShard::Ep), ("TP", MoeShard::Tp)] {
        let sh = shard_mode(&g, &Parts::even(2), &|_, _, _, _| true, mode).unwrap();
        let split = |f: &dyn Fn(&str) -> bool| {
            sh.graph
                .weights
                .iter()
                .filter(|w| w.ty.placement != Placement::Replicated && f(&PathSeg::dotted(&w.path)))
                .count()
        };
        assert_eq!(
            split(&|p| p.contains("dsa.") && p.contains(".o")),
            12,
            "{name}"
        );
        assert_eq!(
            split(&|p| p.contains("swa.") && p.contains(".o")),
            30,
            "{name}"
        );
        assert_eq!(split(&|p| p.contains("dense.")), 3, "{name}");
        assert_eq!(live_all_reduces(&sh.graph), 84, "{name}");
    }
}

#[test]
fn hy4_tp2_parity() {
    let g = program::<PlainLatent>(&Config::hy4_small());
    let w = weights(&g, &mut Noise(4242));
    let toks = Tensor::u32(vec![1, 6], vec![1, 4, 2, 7, 5, 3]);
    let pos = Tensor::u32(vec![1, 6], vec![0, 1, 2, 3, 4, 5]);
    let want = run(&g, &w, 0, &[toks.clone(), pos.clone()]).unwrap();
    let parts = Parts::even(2);
    for mode in [MoeShard::Ep, MoeShard::Tp] {
        let sh = shard_mode(&g, &parts, &|_, _, _, _| true, mode).unwrap();
        let got = run_parts(&sh.graph, &w, 0, &[toks.clone(), pos.clone()], &parts).unwrap();
        let diff = max_abs_diff(got[0].floats().unwrap(), want[0].floats().unwrap());
        assert!(diff < 1e-4, "{mode:?} diff={diff:.3e}");
    }
}

#[test]
fn hy4_full_tp4_sharding() {
    let g = stepper::<RotatedLatent>(&Config::hy4_full(1, 2048));
    for (name, mode) in [("EP", MoeShard::Ep), ("TP", MoeShard::Tp)] {
        let sh = shard_mode(&g, &Parts::even(4), &|_, _, _, _| true, mode).unwrap();
        let split = |f: &dyn Fn(&str) -> bool| {
            sh.graph
                .weights
                .iter()
                .filter(|w| w.ty.placement != Placement::Replicated && f(&PathSeg::dotted(&w.path)))
                .count()
        };
        assert_eq!(
            split(&|p| p.contains("dsa.") && p.contains(".o")),
            78,
            "{name}"
        );
        assert_eq!(split(&|p| p.contains("dense.")), 3, "{name}");
        assert_eq!(live_all_reduces(&sh.graph), 156, "{name}");
    }
    let small = program::<PlainLatent>(&Config::hy4_full_small());
    let w = weights(&small, &mut Noise(774));
    let toks = Tensor::u32(vec![1, 8], vec![1, 4, 2, 7, 5, 3, 6, 2]);
    let pos = Tensor::u32(vec![1, 8], (0..8).collect());
    let want = run(&small, &w, 0, &[toks.clone(), pos.clone()]).unwrap();
    let parts = Parts::even(4);
    for mode in [MoeShard::Ep, MoeShard::Tp] {
        let sh = shard_mode(&small, &parts, &|_, _, _, _| true, mode).unwrap();
        let got = run_parts(&sh.graph, &w, 0, &[toks.clone(), pos.clone()], &parts).unwrap();
        let diff = max_abs_diff(got[0].floats().unwrap(), want[0].floats().unwrap());
        assert!(diff < 1e-4, "hy4_full {mode:?} diff={diff:.3e}");
    }
    let mut rot_cfg = Config::hy4_full_small();
    rot_cfg.stack.hidden = 128;
    rot_cfg.stack.ffn = 128;
    rot_cfg.routed_hidden = 128;
    rot_cfg.dense_ffn = 128;
    let rot = program::<RotatedLatent>(&rot_cfg);
    let rw = weights(&rot, &mut Noise(775));
    let rwant = run(&rot, &rw, 0, &[toks.clone(), pos.clone()]).unwrap();
    for mode in [MoeShard::Ep, MoeShard::Tp] {
        let sh = shard_mode(&rot, &parts, &|_, _, _, _| true, mode).unwrap();
        let got = run_parts(&sh.graph, &rw, 0, &[toks.clone(), pos.clone()], &parts).unwrap();
        let diff = max_abs_diff(got[0].floats().unwrap(), rwant[0].floats().unwrap());
        assert!(diff < 1e-3, "hy4_full rotated {mode:?} diff={diff:.3e}");
    }
}

#[test]
fn kimi_k31_ep_scales() {
    use tessera_graph::{EpPart, Outer};
    use tessera_models_moe::kimi_k31::{self, RotatedMoe};
    let toks = Tensor::u32(vec![1, 4], vec![1, 4, 2, 7]);
    let pos = Tensor::u32(vec![1, 4], vec![0, 1, 2, 3]);
    let place = |g: &Graph, path: &str| {
        g.weights
            .iter()
            .find(|w| PathSeg::dotted(&w.path) == path)
            .unwrap()
            .ty
            .placement
    };
    let ep14 = Placement::Split {
        axis: 0,
        groups: 14,
    };
    for (experts, ranks, moe, want_p) in [
        (8u64, 2usize, MoeShard::Ep, Placement::split(0)),
        (14, 6, MoeShard::Ep, ep14),
        (14, 6, MoeShard::EpBal(1), Placement::Overlap { extra: 1 }),
    ] {
        let mut cfg = kimi_k31::Config::kimi_k31_small();
        cfg.experts = experts;
        let g = kimi_k31::program::<RotatedMoe>(&cfg);
        let w = weights(&g, &mut Noise(3100 + experts));
        let want = run(&g, &w, 0, &[toks.clone(), pos.clone()]).unwrap();
        let parts = Parts::even(ranks);
        let sh = shard_mode(&g, &parts, &|_, _, _, _| true, moe).unwrap();
        assert_eq!(place(&sh.graph, "embed"), Placement::Replicated);
        for s in ["gate_su", "gate_sv", "up_su", "up_sv", "down_su", "down_sv"] {
            assert_eq!(place(&sh.graph, &format!("layers.1.moe.{s}")), want_p);
        }
        let got = run_parts(&sh.graph, &w, 0, &[toks.clone(), pos.clone()], &parts).unwrap();
        let diff = max_abs_diff(got[0].floats().unwrap(), want[0].floats().unwrap());
        assert!(diff < 1e-4, "{moe:?} r={ranks} diff={diff:.3e}");
    }
    let mut gcfg = kimi_k31::Config::kimi_k31_small();
    gcfg.stack.ffn = 512;
    let gg = kimi_k31::program::<RotatedMoe>(&gcfg);
    let gw = weights(&gg, &mut Noise(3199));
    let gwant = run(&gg, &gw, 0, &[toks.clone(), pos.clone()]).unwrap();
    let gparts = Parts::even(4);
    let gsh = shard_mode(&gg, &gparts, &|_, _, _, _| true, MoeShard::Grid(2)).unwrap();
    let gp = Placement::Group {
        axis: 1,
        tp: 2,
        outer: Outer::Split,
        groups: 0,
    };
    for s in ["gate_sv", "up_sv", "down_su"] {
        assert_eq!(place(&gsh.graph, &format!("layers.1.moe.{s}")), gp);
    }
    let ep_p = Placement::GroupEp {
        tp: 2,
        kind: EpPart::Split,
    };
    for s in ["gate_su", "up_su", "down_sv"] {
        assert_eq!(place(&gsh.graph, &format!("layers.1.moe.{s}")), ep_p);
    }
    let ggot = run_parts(&gsh.graph, &gw, 0, &[toks, pos], &gparts).unwrap();
    let gdiff = max_abs_diff(ggot[0].floats().unwrap(), gwant[0].floats().unwrap());
    assert!(gdiff < 1e-4, "kimi_k31 grid4 diff={gdiff:.3e}");
}

#[test]
fn int4_kept_headless() {
    use tessera_graph::DimName::*;
    use tessera_lower::{Cache, Compute, Device, Pins, Platform, Recipe, Wants, kept};
    use tessera_rules as _;

    let g = stepper::<PlainLatent>(&Config::hy4_full(4, 1_048_576));
    let sh = shard_mode(&g, &Parts::even(4), &|_, _, _, _| true, MoeShard::Ep)
        .unwrap()
        .graph;
    let plat = Platform::preset("cuda", "sm_121").unwrap();
    let r = Recipe {
        compute: Compute::Bf16,
        pins: Pins::default().kept(tessera_lower::form::named("int4").unwrap()),
        kept: kept::named("paged").unwrap(),
        kept_rows: Some(1_048_576),
        ..Default::default()
    };
    let dev = Device::stored(plat, &Default::default()).unwrap().with(&r);
    let mut cache = Cache::default();
    let s1 = [
        (Seqs, 4),
        (Rows, 1),
        (Context, 1),
        (Picks, 1),
        (Segments, 1),
    ];
    let p1 = cache.lower(&sh, 0, &s1, &dev).unwrap();
    let s32 = [
        (Seqs, 4),
        (Rows, 32),
        (Context, 32),
        (Picks, 0),
        (Segments, 1),
    ];
    let p32 = cache
        .wanting(&sh, 0, Wants::NONE, &s32, &[Context, Segments], &dev)
        .unwrap()
        .0
        .clone();
    assert_eq!(p1.kept.len(), p32.kept.len());
    for (a, b) in p1.kept.iter().zip(p32.kept.iter()) {
        assert_eq!(
            (a.0, a.1.offset, a.1.form.name()),
            (b.0, b.1.offset, b.1.form.name())
        );
    }
    assert_eq!(
        p1.buffers[p1.kept[0].1.buffer as usize],
        p32.buffers[p32.kept[0].1.buffer as usize]
    );
}

#[test]
fn pcg64_multipliers_match_hy4() {
    use tessera_models_moe::hy4::pcg64_odd_multipliers;
    for (id, want) in [
        (
            2,
            [81_853_575_799_317, 39_690_085_502_883, 24_229_915_018_165],
        ),
        (
            12,
            [19_457_948_045_719, 44_729_556_510_419, 84_779_352_922_315],
        ),
        (
            22,
            [72_974_230_057_307, 21_530_602_121_221, 55_998_057_243_097],
        ),
        (
            32,
            [29_128_509_562_787, 16_745_155_128_523, 22_474_588_302_733],
        ),
    ] {
        assert_eq!(pcg64_odd_multipliers(10_007 * id, 3, 92_620), want);
    }
}
