//! Row-prefix sliced weight lowering tests.

use tessera_rules as _;

use tessera_graph::DimName::Rows;
use tessera_graph::{DType, Dim, DimExpr, Graph, PathSeg, TensorType};
use tessera_lower::form::named;
use tessera_lower::{Backend, Compute, Device, Pins, Source, lower};
use tessera_rule_cases::testing::cuda::cuda_sized;
use tessera_testkit::graphs::linear;
use tessera_trace::{EntryKind, Model, Port, Role};

fn sl(bn: u64, n: u64, k: u64, rms: bool, br: bool) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 256)]);
    let (kd, nd) = (DimExpr::Const(k), DimExpr::Const(n));
    let ty = |d| TensorType::new(d, DType::F32);
    let pt = |d| Port {
        role: Role::Logits,
        ty: ty(d),
    };
    let wf = [PathSeg::Field("w".into())];
    let w = m
        .weight(&wf, ty(vec![bn.into(), kd.clone()]))
        .slice(0, 0u64, nd.clone());
    let xd = vec![Rows.into(), kd];
    let rd = vec![Rows.into(), nd.clone()];
    let (mut x, res) = if br {
        let [x, r] = m.entry(EntryKind::Forward, [pt(xd), pt(rd)]);
        (x, Some(r))
    } else {
        let [x] = m.entry(EntryKind::Forward, [pt(xd)]);
        (x, None)
    };
    if rms {
        x = x.rms(1e-5);
    }
    let mut y = x.matmul_rows(&w);
    if let Some(r) = res {
        let b = m.weight(&[PathSeg::Field("b".into())], ty(vec![nd]));
        y = y.add(&b).add(&r);
    }
    m.finish([(Role::Logits, &y)])
}

fn dev(form: &str, units: usize, c: Compute) -> Device {
    let p = cuda_sized("sm_121", "GB10", units, 273e9, Some(true));
    let pins = Pins::all(named(form).unwrap());
    Device::default().on(p).pinned(pins).with_compute(c)
}

fn has_k(gr: &Graph, m: u64, f: &str, c: Compute, k: &str) -> bool {
    let p = lower(gr, 0, &[(Rows, m)], &dev(f, 48, c)).unwrap();
    p.steps.iter().any(|s| {
        let src = s.kernel.source();
        s.kernel.name().contains(k)
            || matches!(src, Source::Fixed { entry, .. } if entry.contains(k))
    })
}

/// Prefix-sliced int4_g32 lowers to fast_gemv/fast_mm on leaf.
#[test]
fn slice_int4_fast() {
    let d = dev("int4_g32", 48, Compute::Bf16);
    for (n, m) in [(65536, 1), (65536, 4), (180224, 1), (180224, 4), (65540, 1)] {
        let g = sl(262144, n, 3072, false, false);
        let want = ["fast_mm_int4", "fast_gemv_int4"][usize::from(m == 1)];
        let plan = lower(&g, 0, &[(Rows, m)], &d).unwrap();
        let st = &plan.steps;
        let at = st
            .iter()
            .position(|s| s.kernel.name().contains(want))
            .unwrap();
        let s = &st[at];
        let leaf = s
            .reads
            .iter()
            .any(|r| r.form.name() == "int4_g32" && r.shape[..2] == [262144, 3072]);
        let ls = s.launches();
        let arg = |v| ls.iter().any(|l| l.args.iter().any(|a| a.u32() == Some(v)));
        let ok = st[..at].iter().all(|p| {
            let nm = p.kernel.name();
            p.lane != 2 && !nm.contains("slice") && !nm.contains("copy")
        });
        assert!(leaf && arg(n as u32) && arg(3072) && ok);
        assert_eq!(s.write.shape[..2], [m as u32, n as u32]);
        if n % 16 != 0 {
            assert!(!has_k(&g, 4, "int4_g32", Compute::Bf16, "fast_mm_"));
        }
    }
}

/// Sliced RMS preservation, narrow epilogue safety, and Exact guards.
#[test]
fn slice_rms_and_exact() {
    let d1 = dev("int4_g32", 1, Compute::Bf16);
    let p = lower(&sl(262144, 32, 256, true, false), 0, &[(Rows, 1)], &d1).unwrap();
    let xb = p.steps.last().unwrap().reads[0].buffer;
    let prev = &p.steps[..p.steps.len() - 1];
    assert!(xb != p.inputs[0].buffer && prev.iter().any(|s| s.write.buffer == xb));
    let db = dev("bf16", 1, Compute::Bf16);
    let p2 = lower(&sl(262144, 32, 256, true, true), 0, &[(Rows, 4)], &db).unwrap();
    let st = &p2.steps;
    let s = st
        .iter()
        .find(|s| s.kernel.name().contains("fast_mm_bf16"))
        .unwrap();
    let Source::Fixed { entry, text, .. } = s.kernel.source() else {
        panic!()
    };
    let rb = p2.inputs[1].buffer;
    let b_ok = st
        .iter()
        .any(|t| t.reads.iter().any(|r| r.dims == 1 && r.shape[0] == 32));
    let r_ok = st.iter().any(|t| t.reads.iter().any(|r| r.buffer == rb));
    assert!(entry == "tessera_mm_bf16_narrow" && text[Backend::Cuda].contains("RMS_EPS_BITS"));
    assert!(st.len() >= 2 && b_ok && r_ok);
    let (bf, ex) = (Compute::Bf16, Compute::Exact);
    let gbf = sl(262144, 4096, 512, false, false);
    let gre = sl(262144, 32, 256, false, true);
    let gmx = sl(4096, 2048, 2048, false, false);
    let reg = linear(&[Dim::bounded(Rows, 1024)], 512, 4096);
    for (g, m, f, k, ok_bf, ok_ex) in [
        (&gbf, 128, "bf16", "fast_mm_bf16", true, false),
        (&gre, 17, "bf16", "tessera_mm_bf64", true, false),
        (&reg, 128, "bf16", "fast_mm_bf16", true, true),
        (&gmx, 128, "mxfp8", "fast_mm_mxfp8", true, false),
    ] {
        assert_eq!(has_k(g, m, f, bf, k), ok_bf);
        assert_eq!(has_k(g, m, f, ex, k), ok_ex);
    }
    assert!(has_k(&gmx, 128, "mxfp8", bf, "fast_mm_mxfp8_prep"));
}
