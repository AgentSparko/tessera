//! Portable CPU/GPU parity test for tree-verify group DSA indexers.

use std::collections::BTreeSet;
use tessera_graph::DimName::{Context, HeadDim, Heads, Rows, Seqs};
use tessera_graph::{
    DType, Dim, DimName, EntryKind::Step, Graph, GroupIndex, Port, Role, TensorType,
};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::F32_FORM;
use tessera_lower::{COMMIT, Device, PEEK, Pick, Pins, Plan, Settings, View, kept, lower};
use tessera_rules as _;
use tessera_run::{Run, open};
use tessera_run_device::testing::runs;
use tessera_trace::Model;
use tessera_tree_attn::tree_meta;

fn f32t(shape: &[usize], seed: u64) -> Tensor {
    let n: usize = shape.iter().product();
    let xs = (0..n).map(|i| ((i as u64 + seed * 17) as f32 * 0.37).sin() * 0.25);
    Tensor::f32(shape.to_vec(), xs.collect())
}

fn eq(want: &Tensor, got: &Tensor, rows: usize) {
    let (w, g) = (want.indices().unwrap(), got.indices().unwrap());
    let set = |xs: &[usize], r| -> BTreeSet<_> {
        let s = &xs[r * 24..(r + 1) * 24];
        s.iter()
            .copied()
            .filter(|&x| x != u32::MAX as usize)
            .collect()
    };
    (0..rows).for_each(|r| assert_eq!(set(&w, r), set(&g, r), "row {r}"));
}

fn views(ts: &[Tensor]) -> Vec<View<'_>> {
    ts.iter().map(Tensor::view).collect()
}

fn tables(run: &mut dyn Run, plan: &Plan) {
    for t in plan.table.into_iter().chain(plan.index_table) {
        let v = Tensor::u32(vec![t.len], (0..t.len as u32).collect());
        run.write(t, v.view()).unwrap();
    }
}

fn build_graph() -> Graph {
    let [rd, rw, gw] = ["Ratio", "RawW", "GrpW"].map(DimName::named);
    let mut ds = vec![Dim::bounded(Rows, 64), Dim::bounded(Context, 128)];
    let a = [(Seqs, 1), (Heads, 4), (HeadDim, 32)];
    let b = [(rd, 4), (rw, 64), (gw, 8)];
    ds.extend(a.into_iter().chain(b).map(|(n, v)| Dim::fixed(n, v)));
    let m = Model::new(ds);
    let raw = m.kept(TensorType::new([Seqs, rd, rw], DType::F32));
    let grp = m.kept(TensorType::new([Seqs, Context, gw], DType::F32));
    let k = [&raw, &grp];
    let cfg = GroupIndex {
        ratio: 4,
        rope: 16,
        theta: 10_000.0,
        eps: 1e-6,
        group_topk: 6,
        candidate_topk: 24,
        raw_state: None,
        group_cache: None,
        tree: false,
    };
    let pt = |ds: &[DimName], dt| Port {
        role: Role::Tokens,
        ty: TensorType::new(ds.iter().copied().map(Into::into).collect::<Vec<_>>(), dt),
    };
    let mk = |n| {
        let (f, u) = (DType::F32, pt(&[Rows], DType::U32));
        let hd = pt(&[Rows, HeadDim], f);
        let ps = [
            pt(&[Rows, Heads, HeadDim], f),
            pt(&[Rows, Heads], f),
            hd.clone(),
            hd,
            pt(&[rd, HeadDim], f),
            pt(&[HeadDim], f),
        ];
        ps.into_iter()
            .chain(std::iter::repeat_n(u, n))
            .collect::<Vec<_>>()
    };
    let l = m.entry_many(Step, &mk(2));
    let o0 = m.group_index_rows(cfg, std::array::from_fn(|i| &l[i]), [&l[6], &l[7]], k);
    let _ = m.finish([(Role::Logits, &o0)]);
    let t = m.entry_many(Step, &mk(4));
    let (ti, tt) = (
        std::array::from_fn(|i| &t[i]),
        std::array::from_fn(|i| &t[6 + i]),
    );
    let o1 = m.group_index_tree(cfg, ti, tt, k);
    m.finish([(Role::Logits, &o1)])
}

#[test]
fn group_tree_parity() {
    let g = build_graph();
    let u32t = |v: Vec<u32>| Tensor::u32(vec![v.len()], v);
    let cpu = Settings {
        backend: Pick::Cpu,
        ..Default::default()
    };
    let sz = |r| [(Rows, r), (Seqs, 1), (Context, 128)];
    let sz1 = [(Rows, 40), (Seqs, 1), (Context, 128), (PEEK, 1)];
    assert!(lower(&g, 1, &sz1[..3], &Device::guess(&cpu)).is_err());
    let (mut pa, mut pi, mut dp) = (vec![u32::MAX; 40], vec![-1i32; 40], vec![0u32; 40]);
    for i in 1..40usize {
        let par = if i % 4 == 0 { i - 4 } else { i - 1 };
        (pa[i], pi[i], dp[i]) = (par as u32, par as i32, dp[par] + 1);
    }
    assert_eq!(tree_meta(30, &pi).len(), 120);
    let (ape, kn) = (f32t(&[4, 32], 11), f32t(&[32], 13));
    let mk = |n, sd, tail: Vec<Tensor>| -> Vec<Tensor> {
        let mut xs = vec![
            f32t(&[n, 4, 32], sd),
            f32t(&[n, 4], sd + 1),
            f32t(&[n, 32], sd + 2),
            f32t(&[n, 32], sd + 3),
            ape.clone(),
            kn.clone(),
            u32t(vec![0; n]),
        ];
        xs.extend(tail);
        xs
    };
    let pre = mk(30, 17, vec![u32t((0..30).collect())]);
    let rp = u32t(dp.iter().map(|&x| 30 + x).collect());
    let tin = mk(40, 31, vec![rp, u32t((30..70).collect()), u32t(pa)]);
    let dec = mk(4, 47, vec![u32t((42..46).collect())]);
    let acc = [0usize, 4, 8, 12, 16, 20, 24, 28, 32, 33, 34, 35];
    let ksl: Vec<u32> = (0..40)
        .map(|i| if acc.contains(&i) { 0 } else { u32::MAX })
        .collect();
    let kb: Vec<u8> = ksl.iter().flat_map(|x| x.to_le_bytes()).collect();
    let mut tgts = vec![(cpu, "cpu_group_tree_pool", "cpu_group_tree_pick")];
    for s in runs() {
        if s.gpu().is_some() {
            tgts.push((s, "group_tree_pool", "group_tree_pick"));
        }
    }
    for (settings, wp, wk) in tgts {
        for layout in [kept::DENSE as &dyn kept::Layout, &kept::PAGED16] {
            let mut dev = Device::guess(&settings)
                .pinned(Pins::all(F32_FORM))
                .without("fast_group_index")
                .without("fast_group_tree_index");
            dev.kept = layout;
            let p0 = lower(&g, 0, &sz(30), &dev).unwrap();
            let mut run = open(p0.clone(), &settings).unwrap();
            tables(&mut *run, &p0);
            let mut st = Store::default();
            run_kept(&g, &[], &mut st, 0, &pre).unwrap();
            run.run(&views(&pre)).unwrap();
            let p1 = lower(&g, 1, &sz1, &dev).unwrap();
            let ns: Vec<_> = p1.steps.iter().map(|s| s.kernel.name()).collect();
            assert!(ns.contains(&wp) && ns.contains(&wk), "{ns:?}");
            run.replan(&p1).unwrap();
            tables(&mut *run, &p1);
            run.feed(&views(&tin)).unwrap();
            let (fwd, os) = (run.plan().forward(), run.plan().outputs[0].clone());
            run.submit(fwd).unwrap();
            let got = run.read(os.slot).unwrap().reshaped(os.shape);
            let w1 = run_kept(&g, &[], &mut st.clone(), 1, &tin).unwrap();
            eq(&w1[0], &got, 40);
            let (ss, cs) = (run.plan().inputs[6], run.plan().commit());
            run.held_mut().upload_at(ss, 0, &kb).unwrap();
            run.bind(COMMIT, 40);
            run.submit(cs).unwrap();
            let mut cm = tin.clone();
            cm[6] = u32t(ksl.clone());
            run_kept(&g, &[], &mut st, 1, &cm).unwrap();
            let p2 = lower(&g, 0, &sz(4), &dev).unwrap();
            run.replan(&p2).unwrap();
            tables(&mut *run, &p2);
            let w2 = run_kept(&g, &[], &mut st, 0, &dec).unwrap();
            eq(&w2[0], &run.run(&views(&dec)).unwrap()[0], 4);
        }
    }
}
