use crate::cpu_test::{close, eval, model, port};
use crate::*;
use tessera_trace::DType::{self, F32, I32, U32};
use tessera_trace::DimName::*;
use tessera_trace::{EntryKind, Graph, Mask, Role, TensorType};

/// One kept layer: rows write `x`, then read their slot.
fn kept() -> Graph {
    let m = model();
    let ports = [
        port([Rows, Heads, HeadDim], F32),
        port([Rows, KvHeads, HeadDim], F32),
        port([Rows], U32),
        port([Rows], U32),
    ];
    let [q, x, slots, positions] = m.entry(EntryKind::Step, ports);
    let rows = m.kept(TensorType::new([Seqs, Context, KvHeads, HeadDim], F32));
    let by = [&slots, &positions];
    let kv = x.append(&rows, by);
    m.finish([(
        Role::Logits,
        &m.attend_rows(Mask::Causal, 1.0, [&q, &kv, &kv], by, None),
    )])
}

/// Zero queries average the rows their slot sees.
fn feeds(rows: &[(u32, u32, f32)]) -> [Tensor; 4] {
    let n = rows.len();
    let mut x = Vec::new();
    for &(_, _, v) in rows {
        x.extend([v, 0.0]);
    }
    [
        Tensor::f32(vec![n, 2, 2], vec![0.0; n * 4]),
        Tensor::f32(vec![n, 1, 2], x),
        Tensor::u32(vec![n], rows.iter().map(|r| r.0).collect()),
        Tensor::u32(vec![n], rows.iter().map(|r| r.1).collect()),
    ]
}

/// Each row's first element, as one row.
fn firsts(out: Result<Vec<Tensor>, Error>) -> Tensor {
    let all = out.unwrap().remove(0);
    let v: Vec<f32> = all.floats().unwrap().iter().step_by(4).copied().collect();
    Tensor::f32(vec![v.len()], v)
}

/// The same row of floats, cast to each of `to`.
fn casts<const N: usize>(x: Tensor, to: [DType; N]) -> Result<Vec<Tensor>, Error> {
    let ports = [port([Rows, Hidden], x.dtype())];
    eval(ports, &[x], None, |_, [x]| to.map(|d| x.cast(d)))
}

#[test]
fn top_k_ties() {
    let (inf, nan) = (f32::INFINITY, f32::NAN);
    // NaN is skipped. 0.0 and -0.0 tie.
    let x = vec![2., 7., 7., -1., -inf, 3., nan, -inf, -0.0, 0.0, -0.0, inf];
    let x = Tensor::f32(vec![3, 4], x);
    let out = eval([port([Rows, Hidden], F32)], &[x], None, |_, [x]| {
        [x.top_k(TopK)]
    });
    // Ties keep the lower index. Spare slots hold the width.
    let want = [1, 2, 0, 1, 4, 4, 3, 0, 1];
    assert_eq!(out.unwrap()[0].indices().unwrap(), want);
}

#[test]
fn casts_truncate() {
    let x = Tensor::f32(vec![1, 4], vec![2.7, -2.7, -0.5, 2e9]);
    let out = casts(x, [I32]).unwrap();
    // Toward zero.
    assert_eq!(out[0].view().as_i32().unwrap(), [2, -2, 0, 2_000_000_000]);
    let x = Tensor::f32(vec![1, 4], vec![2.7, 0.0, -0.5, 3e9]);
    let out = casts(x, [U32]).unwrap();
    assert_eq!(out[0].indices().unwrap(), [2, 0, 0, 3_000_000_000]);
    let ids = Tensor::u32(vec![1, 4], vec![7, 0, 1, u32::MAX]);
    let out = casts(ids.clone(), [F32]).unwrap();
    close(&out[0], &[7., 0., 1., 4_294_967_296.]);
    // Values out of the target's range are refused.
    for (x, to) in [(3e9, I32), (-2.7, U32), (f32::NAN, I32)] {
        let x = Tensor::f32(vec![1, 4], vec![x; 4]);
        assert!(matches!(casts(x, [to]), Err(Error::Mismatch(_))));
    }
    assert!(casts(ids, [I32]).is_err());
}

#[test]
fn store_keeps_rows() {
    let (g, s) = (kept(), &mut Store::default());
    let step = |s: &mut Store, rows: &[_]| firsts(run_kept(&g, &[], s, 0, &feeds(rows)));
    close(
        &step(s, &[(0, 0, 1.), (0, 1, 3.), (1, 0, 10.)]),
        &[1., 2., 10.],
    );
    // Without a store, the earlier positions stay unwritten.
    let once = run(&g, &[], 0, &feeds(&[(0, 2, 5.)]));
    assert!(matches!(once, Err(Error::Mismatch(m)) if m.contains("position 0")));
    close(&step(s, &[(0, 2, 5.)]), &[3.]);
    // A launch shorter than the store sees its slot's rows.
    close(&step(s, &[(1, 1, 20.)]), &[15.]);
    // A position past the context bound is refused.
    assert!(run_kept(&g, &[], s, 0, &feeds(&[(0, 4, 1.)])).is_err());
    assert_eq!(s.len(0), 3);
    // A slot past `Seqs` is refused. The store keeps rows.
    assert!(run_kept(&g, &[], s, 0, &feeds(&[(2, 0, 1.)])).is_err());
    // A row past its slot's last written position is refused.
    assert!(run_kept(&g, &[], s, 0, &feeds(&[(1, 3, 1.)])).is_err());
    close(&step(s, &[(0, 3, 7.)]), &[4.]);
}

#[test]
fn store_keeps_last() {
    let (g, s) = (kept(), &mut Store::default());
    let rows = [(0, 0, 1.), (0, 1, 3.), (0, 1, 7.), (0, 1, 9.)];
    // The last of repeated rows keeps the row.
    close(
        &firsts(run_kept(&g, &[], s, 0, &feeds(&rows))),
        &[1., 5., 5., 5.],
    );
}

fn fill_seq(sh: Vec<usize>, bias: f32) -> Tensor {
    let n: usize = sh.iter().product();
    let v = (0..n)
        .map(|i| bias + ((i * 7) % 13) as f32 * 0.05)
        .collect();
    Tensor::f32(sh, v)
}

fn moe_fixture(experts: usize, hid: usize, ffn: usize, with_rms: bool) -> (Graph, Vec<Tensor>) {
    use tessera_graph::PathSeg;
    use tessera_trace::{Act, Dim, Model};
    let m = Model::new(vec![
        Dim::bounded(Rows, 80),
        Dim::fixed(Hidden, hid as u64),
        Dim::fixed(Ffn, ffn as u64),
        Dim::fixed(Experts, experts as u64),
        Dim::fixed(TopK, 4),
    ]);
    let [x] = m.entry(EntryKind::Forward, [port([Rows, Hidden], F32)]);
    let w = |i, ty| m.weight(&[PathSeg::Index(i)], ty);
    let [gate, up, dn, sc] = [
        w(0, TensorType::new([Experts, Hidden], F32)),
        w(1, TensorType::new([Experts, Ffn, Hidden], F32)),
        w(2, TensorType::new([Experts, Hidden, Ffn], F32)),
        w(3, TensorType::new([Experts, Hidden], F32)),
    ];
    let logits = x.matmul_rows(&gate);
    let ids = logits.top_k(TopK);
    let xk = x
        .reshape(vec![Rows.into(), 1u64.into(), Hidden.into()])
        .expand(1, TopK);
    let mut h = xk
        .matmul_rows(&up.gather(&ids))
        .act(Act::Relu)
        .matmul_rows(&dn.gather(&ids));
    if with_rms {
        h = h.rms(1e-6);
    }
    let out = h.mul(&sc.gather(&ids)).mix(1, &logits.take(&ids));
    let g = m.finish([(Role::Logits, &x.add(&out))]);
    let ws = vec![
        fill_seq(vec![experts, hid], -0.2),
        fill_seq(vec![experts, ffn, hid], 0.1),
        fill_seq(vec![experts, hid, ffn], -0.1),
        fill_seq(vec![experts, hid], 0.5),
    ];
    (g, ws)
}

#[test]
fn overlap_balance_parity() {
    use tessera_graph::{Parts, Placement};
    use tessera_graph_passes::{MoeShard, shard_mode};
    let p4 = Parts::even(4);
    for (experts, ranks, extra) in [(16, 4, 2), (20, 6, 1), (14, 6, 1)] {
        let ((g, ws), p) = (moe_fixture(experts, 4, 4, true), Parts::even(ranks));
        let sh = shard_mode(&g, &p, &|_, _, _, _| true, MoeShard::EpBal(extra))
            .unwrap()
            .graph;
        assert!(
            sh.weights[1..]
                .iter()
                .all(|w| w.ty.placement == Placement::Overlap { extra })
        );
        for rows in [4usize, 80] {
            let x = fill_seq(vec![rows, 4], 0.03);
            let want = run(&g, &ws, 0, std::slice::from_ref(&x)).unwrap();
            let got = run_ranks(&sh, &ws, 0, &[x], ranks).unwrap();
            close(&got[0], want[0].floats().unwrap());
        }
    }
    let sk = Tensor::u32(vec![2, 4], vec![0, 1, 2, 3, 4, 5, 0, 1]);
    let loads: Vec<usize> = (0..4)
        .map(|r| {
            let b = crate::balance::balance(&sk, 16, 2, 0, &p4, r).unwrap();
            let mut s: Vec<_> = b
                .indices()
                .unwrap()
                .into_iter()
                .filter(|&e| e < 16)
                .collect();
            s.sort_unstable();
            s.dedup();
            s.len()
        })
        .collect();
    assert!(loads.iter().sum::<usize>() == 6 && *loads.iter().max().unwrap() <= 3);
}

#[test]
fn ragged_grid_parity() {
    use tessera_graph::{EpPart, Outer, Parts, Placement};
    use tessera_graph_passes::{MoeShard, shard_mode};
    let (g, ws) = moe_fixture(14, 4, 1536, false);
    let (xi, p6) = (fill_seq(vec![2, 4], 0.03), Parts::even(6));
    let want = run(&g, &ws, 0, std::slice::from_ref(&xi)).unwrap();
    let modes = [
        MoeShard::Ep,
        MoeShard::Tp,
        MoeShard::Grid(3),
        MoeShard::Grid(2),
    ];
    for mode in modes {
        let sh = shard_mode(&g, &p6, &|_, _, _, _| true, mode).unwrap().graph;
        let got = run_ranks(&sh, &ws, 0, std::slice::from_ref(&xi), 6).unwrap();
        close(&got[0], want[0].floats().unwrap());
        if let MoeShard::Grid(tp) = mode {
            let ep = Placement::GroupEp {
                tp,
                kind: EpPart::Split,
            };
            let gp = |a| Placement::Group {
                axis: a,
                tp,
                outer: Outer::Split,
                groups: 0,
            };
            let ps: Vec<_> = sh.weights[1..].iter().map(|w| w.ty.placement).collect();
            assert_eq!(ps, vec![gp(1), gp(2), ep]);
            let one = run_parts(&sh, &ws, 0, std::slice::from_ref(&xi), &Parts::even(1)).unwrap();
            close(&one[0], want[0].floats().unwrap());
        }
    }
    let sh = shard_mode(&g, &p6, &|w, _, _, _| w != 3, MoeShard::Grid(2))
        .unwrap()
        .graph;
    assert_eq!(sh.weights[3].ty.placement, Placement::Replicated);
}

#[test]
fn grid_bal_rank_masks() {
    use tessera_graph::Parts;
    let p4 = Parts::even(4);
    // Exact ownership: TP partners match, each active expert runs once.
    for (e, extra, ids) in [
        (16usize, 4u32, vec![0u32, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 1]),
        (16, 4, vec![4, 5, 6, 7, 8, 9, 10, 11, 16, 16, 0, 15]),
        (
            512,
            64,
            vec![0, 191, 192, 255, 256, 319, 320, 511, 512, 200, 201, 202],
        ),
    ] {
        let sk = Tensor::u32(vec![3, 4], ids.clone());
        let masks: Vec<Vec<u32>> = (0..4)
            .map(|r| {
                crate::balance::balance(&sk, e, extra, 2, &p4, r)
                    .unwrap()
                    .indices()
                    .unwrap()
                    .into_iter()
                    .map(|v| v as u32)
                    .collect()
            })
            .collect();
        assert_eq!(masks[0], masks[1]);
        assert_eq!(masks[2], masks[3]);
        for (i, &orig) in ids.iter().enumerate() {
            let (m0, m1) = (masks[0][i], masks[2][i]);
            if (orig as usize) >= e {
                assert_eq!((m0, m1), (u32::MAX, u32::MAX));
            } else {
                assert!((m0 == orig && m1 == u32::MAX) ^ (m0 == u32::MAX && m1 == orig));
            }
        }
        if e == 16 && ids[0] == 0 {
            let uniq = |v: &[u32]| {
                let mut s: Vec<_> = v.iter().copied().filter(|&x| (x as usize) < e).collect();
                s.sort_unstable();
                s.dedup();
                s.len()
            };
            assert_eq!((uniq(&masks[0]), uniq(&masks[2])), (5, 5));
        }
    }
}

#[test]
fn grid_bal_parity() {
    use tessera_graph::{EpPart, Outer, Parts, Placement};
    use tessera_graph_passes::{MoeShard, shard_mode};
    let p4 = Parts::even(4);
    let trellis =
        |_: u32, _: &[usize], axis: usize, count: usize| axis == 0 || count.is_multiple_of(128);
    let (g, ws) = moe_fixture(16, 4, 1280, false);
    let sh_gb = shard_mode(&g, &p4, &trellis, MoeShard::GridBal(2, 4))
        .unwrap()
        .graph;
    let sh_g2 = shard_mode(&g, &p4, &trellis, MoeShard::Grid(2))
        .unwrap()
        .graph;
    let gp = |axis| Placement::Group {
        axis,
        tp: 2,
        outer: Outer::Overlap { extra: 4 },
        groups: 0,
    };
    assert_eq!(sh_gb.weights[1].ty.placement, gp(1));
    assert_eq!(sh_gb.weights[2].ty.placement, gp(2));
    assert_eq!(
        sh_gb.weights[3].ty.placement,
        Placement::GroupEp {
            tp: 2,
            kind: EpPart::Overlap { extra: 4 },
        }
    );
    // Tolerance-based parity: TP/EP partials reassociate binary32 sums.
    for rows in [3usize, 16] {
        let xi = fill_seq(vec![rows, 4], 0.03);
        let want = run(&g, &ws, 0, std::slice::from_ref(&xi)).unwrap();
        let got_gb = run_ranks(&sh_gb, &ws, 0, std::slice::from_ref(&xi), 4).unwrap();
        let got_g2 = run_ranks(&sh_g2, &ws, 0, std::slice::from_ref(&xi), 4).unwrap();
        close(&got_gb[0], want[0].floats().unwrap());
        close(&got_gb[0], got_g2[0].floats().unwrap());
    }
    let (gr, wsr) = moe_fixture(16, 4, 1280, true);
    let sh_r = shard_mode(&gr, &p4, &trellis, MoeShard::GridBal(2, 4))
        .unwrap()
        .graph;
    let xr = fill_seq(vec![3, 4], 0.03);
    let wr = run(&gr, &wsr, 0, std::slice::from_ref(&xr)).unwrap();
    let got_r = run_ranks(&sh_r, &wsr, 0, &[xr], 4).unwrap();
    close(&got_r[0], wr[0].floats().unwrap());
}

#[test]
fn ssm_tp_sharding_matches() {
    use tessera_graph::{Parts, PathSeg, Placement};
    use tessera_graph_passes::shard;
    use tessera_trace::{Act, Dim, Linear, Model, Port, Weights};
    let m = Model::new(vec![
        Dim::bounded(Seqs, 2),
        Dim::bounded(Rows, 4),
        Dim::fixed(Hidden, 4),
        Dim::fixed(Heads, 4),
        Dim::fixed(KvHeads, 2),
        Dim::fixed(HeadDim, 4),
    ]);
    let [h, sl, ps] = m.entry(
        EntryKind::Step,
        [
            port([Rows, Hidden], F32),
            Port {
                role: Role::Slots,
                ty: TensorType::new([Rows], U32),
            },
            Port {
                role: Role::Positions,
                ty: TensorType::new([Rows], U32),
            },
        ],
    );
    let lin = |n: &str, o: u64, k: u64| {
        let mut p = vec![PathSeg::Field(n.into())];
        Linear::declare(&m, &mut p, &[k.into(), o.into()])
    };
    let (wx, wb, wc) = (lin("x", 8, 4), lin("b", 8, 4), lin("c", 8, 4));
    let (wd, wt, wo) = (lin("d", 4, 4), lin("t", 4, 4), lin("o", 4, 8));
    let kept = m.kept(TensorType::new(
        vec![Seqs.into(), Heads.into(), HeadDim.into(), 2u64.into()],
        F32,
    ));
    let x = h
        .matmul(&wx)
        .reshape(vec![Rows.into(), Heads.into(), 2u64.into()]);
    let b = h.matmul(&wb).reshape([Rows, KvHeads, HeadDim]);
    let c = h.matmul(&wc).reshape([Rows, KvHeads, HeadDim]);
    let dec = h.matmul(&wd).act(Act::Softplus).scale(-1.0);
    let dt = h.matmul(&wt).act(Act::Softplus);
    let y = m
        .ssm_rows(&kept, [&x, &b, &c], [&dec, &dt], [&sl, &ps])
        .reshape(vec![Rows.into(), 8u64.into()])
        .matmul(&wo);
    let g = m.finish([(Role::Logits, &h.add(&y))]);
    let sh = shard(&g, &Parts::even(2)).unwrap();
    assert!(matches!(
        sh.graph.kept[0].placement,
        Placement::Split { axis: 1, .. }
    ));
    let fill = |sh: Vec<usize>, f: f32| {
        let n: usize = sh.iter().product();
        Tensor::f32(sh, (0..n).map(|i| (i as f32 * f).sin() * 0.3).collect())
    };
    let ws = [
        fill(vec![8, 4], 0.13),
        fill(vec![8, 4], 0.17),
        fill(vec![8, 4], 0.19),
        fill(vec![4, 4], 0.23),
        fill(vec![4, 4], 0.29),
        fill(vec![4, 8], 0.11),
    ];
    let ins = [
        fill(vec![4, 4], 0.37),
        Tensor::u32(vec![4], vec![0, 0, 0, 1]),
        Tensor::u32(vec![4], vec![0, 1, 1, 0]),
    ];
    let want = run(&g, &ws, 0, &ins).unwrap().remove(0);
    let got = run_parts(&sh.graph, &ws, 0, &ins, &Parts::even(2))
        .unwrap()
        .remove(0);
    let (wf, hf) = (want.floats().unwrap(), ins[0].floats().unwrap());
    for k in 0..4 {
        assert!(((wf[4 + k] - hf[4 + k]) - (wf[8 + k] - hf[8 + k])).abs() < 1e-6);
    }
    close(&got, wf);
}

#[test]
fn zero_width_append() {
    let mut held = crate::run::Held::default();
    let rows = Tensor::f32(vec![2, 0], Vec::new());
    let slots = Tensor::u32(vec![2], vec![0, 0]);
    let positions = Tensor::u32(vec![2], vec![0, 1]);
    let first = held.append(0, [&rows, &slots, &positions], 1, 2).unwrap();
    assert_eq!(first.shape, [1, 2, 0]);
    assert!(first.bytes().is_empty());
    held.append(0, [&rows, &slots, &positions], 1, 2).unwrap();
}
