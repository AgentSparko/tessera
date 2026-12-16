use crate::{Store, Tensor, run_kept};
use tessera_graph::DimName::{Context, Rows, Seqs};
use tessera_graph::{
    DType, Dim, DimName, EntryKind::Step, GroupIndex, Port, Role, TensorType, verify,
};
use tessera_trace::Model;

fn f32t(shape: &[usize], mut s: u64) -> Tensor {
    let n: usize = shape.iter().product();
    let xs = (0..n).map(|_| {
        s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        (((s >> 33) as f32 / (1u64 << 31) as f32) - 0.5) * 0.5
    });
    Tensor::f32(shape.to_vec(), xs.collect())
}

fn u32t(v: Vec<u32>) -> Tensor {
    Tensor::u32(vec![v.len()], v)
}

#[test]
fn tree_matches_linear_branches() {
    let [h, d, r, rw, gw] = ["H", "D", "R", "RW", "GW"].map(DimName::named);
    let mut dims = vec![Dim::bounded(Rows, 32), Dim::bounded(Context, 64)];
    for (n, v) in [(Seqs, 1), (h, 2), (d, 16), (r, 4), (rw, 32), (gw, 4)] {
        dims.push(Dim::fixed(n, v));
    }
    let m = Model::new(dims);
    let pt = |ds: &[DimName], dt| Port {
        role: Role::Tokens,
        ty: TensorType::new(ds.iter().copied().map(Into::into).collect::<Vec<_>>(), dt),
    };
    let raw = m.kept(TensorType::new([Seqs, r, rw], DType::F32));
    let grp = m.kept(TensorType::new([Seqs, Context, gw], DType::F32));
    let cfg = GroupIndex {
        ratio: 4,
        rope: 8,
        theta: 10_000.0,
        eps: 1e-6,
        group_topk: 4,
        candidate_topk: 16,
        raw_state: None,
        group_cache: None,
        tree: false,
    };
    let ps = || {
        [
            pt(&[Rows, h, d], DType::F32),
            pt(&[Rows, h], DType::F32),
            pt(&[Rows, d], DType::F32),
            pt(&[Rows, d], DType::F32),
            pt(&[r, d], DType::F32),
            pt(&[d], DType::F32),
        ]
    };
    let u = pt(&[Rows], DType::U32);
    let [a, b, c, e, f, k] = ps();
    let e0 = m.entry(Step, [a, b, c, e, f, k, u.clone(), u.clone()]);
    let e0i = std::array::from_fn(|i| &e0[i]);
    let o0 = m.group_index_rows(cfg, e0i, [&e0[6], &e0[7]], [&raw, &grp]);
    let _ = m.finish([(Role::Logits, &o0)]);
    let [a, b, c, e, f, k] = ps();
    let e1 = m.entry(Step, [a, b, c, e, f, k, u.clone(), u.clone(), u.clone(), u]);
    let e1i = std::array::from_fn(|i| &e1[i]);
    let e1t = std::array::from_fn(|i| &e1[6 + i]);
    let o1 = m.group_index_tree(cfg, e1i, e1t, [&raw, &grp]);
    let mut g = m.finish([(Role::Logits, &o1)]);
    verify(&g).unwrap();

    // Base 18 crosses group boundaries inside the tree.
    let (base, rows) = (18usize, 9usize);
    let (ape, kn) = (f32t(&[4, 16], 11), f32t(&[16], 13));
    let pf_in = [
        f32t(&[base, 2, 16], 1),
        f32t(&[base, 2], 2),
        f32t(&[base, 16], 3),
        f32t(&[base, 16], 4),
        ape.clone(),
        kn.clone(),
        u32t(vec![0; base]),
        u32t((0..base as u32).collect()),
    ];
    let mut st = Store::default();
    run_kept(&g, &[], &mut st, 0, &pf_in).unwrap();

    let par = [u32::MAX, 0, 1, 2, 3, 0, 5, 6, 7];
    let rpos: Vec<u32> = [0, 1, 2, 3, 4, 1, 2, 3, 4].map(|x| base as u32 + x).into();
    let kpos = [18u32, 22, 23, 24, 25, 29, 30, 31, 32];
    let (tq, thw) = (f32t(&[rows, 2, 16], 21), f32t(&[rows, 2], 22));
    let (tkv, tkg) = (f32t(&[rows, 16], 23), f32t(&[rows, 16], 24));
    let t_in = [
        tq.clone(),
        thw.clone(),
        tkv.clone(),
        tkg.clone(),
        ape.clone(),
        kn.clone(),
        u32t(vec![0; rows]),
        u32t(rpos),
        u32t(kpos.into()),
        u32t(par.into()),
    ];
    let got = run_kept(&g, &[], &mut st.clone(), 1, &t_in).unwrap()[0]
        .indices()
        .unwrap();
    let row = |t: &Tensor, i: usize| {
        let mut sh = t.shape.clone();
        sh[0] = 1;
        let n: usize = sh[1..].iter().product();
        Tensor::f32(sh, t.floats().unwrap()[i * n..(i + 1) * n].to_vec())
    };
    for br in [&[0usize, 1, 2, 3, 4][..], &[0, 5, 6, 7, 8][..]] {
        let mut ls = st.clone();
        for (dp, &nd) in br.iter().enumerate() {
            let p = base + dp;
            let ri = [
                row(&tq, nd),
                row(&thw, nd),
                row(&tkv, nd),
                row(&tkg, nd),
                ape.clone(),
                kn.clone(),
                u32t(vec![0]),
                u32t(vec![p as u32]),
            ];
            let w = run_kept(&g, &[], &mut ls, 0, &ri).unwrap()[0]
                .indices()
                .unwrap();
            let want: Vec<usize> = w
                .into_iter()
                .map(|t| match t {
                    t if t < base => t,
                    t if t <= p => kpos[br[t - base]] as usize,
                    _ => u32::MAX as usize,
                })
                .collect();
            assert_eq!(&got[nd * 16..(nd + 1) * 16], want.as_slice(), "node {nd}");
        }
    }
    // Tree mode requires kept caches.
    let node = g
        .nodes
        .iter_mut()
        .find(|n| matches!(n.op, tessera_graph::Op::GroupIndex(gi) if gi.tree))
        .unwrap();
    if let tessera_graph::Op::GroupIndex(ref mut gi) = node.op {
        (gi.raw_state, gi.group_cache) = (None, None);
    }
    assert!(verify(&g).is_err());
}
