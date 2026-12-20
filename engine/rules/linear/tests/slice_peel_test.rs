//! Row-prefix weight peel rejection tests.

use tessera_graph::DimName::Rows;
use tessera_graph::{DType, Dim, DimExpr, Graph, PathSeg, TensorType};
use tessera_lower::form::named;
use tessera_lower::{Device, Pins, Tree, Wants};
use tessera_trace::{EntryKind, Model, Port, Role};

fn sl(bn: u64, n: DimExpr, k: u64, ax: u32, st: u64) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 256)]);
    let (f, kd) = (DType::F32, DimExpr::Const(k));
    let wt = TensorType::new(vec![DimExpr::Const(bn), kd.clone()], f);
    let w = m.weight(&[PathSeg::Field("w".into())], wt);
    let w = w.slice(ax, st, n.clone());
    let ty = TensorType::new(vec![Rows.into(), if ax == 0 { kd } else { n }], f);
    let p = Port {
        role: Role::Logits,
        ty,
    };
    let [x] = m.entry(EntryKind::Forward, [p]);
    m.finish([(Role::Logits, &x.matmul_rows(&w))])
}

/// Negative peel checks: start>0, axis=1, planar, runtime len.
#[test]
fn slice_rejections() {
    let ok = |g: &Graph, f: &str, r: &[tessera_graph::DimName]| {
        let d = Device::default().pinned(Pins::all(named(f).unwrap()));
        let (a, v) = (&[(Rows, 4)], d.division());
        let t = Tree::upto(g, 0, Wants::ALL, a, r, &d.pins, d.kept, &v, 0).unwrap();
        let w = t.node(t.outputs[0].0).args[1];
        let s = &t.node(w).shape;
        tessera_linear::peel_row_prefix_weight(&t, w, s[0], s[1]).is_some()
    };
    let c = DimExpr::Const;
    let (g, rg) = (
        sl(1024, c(512), 512, 0, 0),
        sl(262144, Rows.into(), 256, 0, 0),
    );
    assert!(!ok(&sl(262144, c(65536), 3072, 0, 16), "int4_g32", &[]));
    assert!(ok(&sl(262144, c(65536), 3072, 0, 0), "int4_g32", &[]));
    assert!(!ok(&sl(262144, c(1024), 3072, 1, 0), "int4_g32", &[]));
    assert!(ok(&sl(262144, c(1024), 3072, 0, 0), "int4_g32", &[]));
    for f in ["mxfp8p", "mxfp4p"] {
        assert!(named(f).is_none() || !ok(&g, f, &[]));
    }
    assert!(ok(&g, "int4_g32", &[]) && !ok(&rg, "int4_g32", &[Rows]));
    assert!(ok(&rg, "int4_g32", &[]));
}
