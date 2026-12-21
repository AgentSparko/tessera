//! Lowering and CUDA parity tests for `cuda_ds41_route`.

use tessera_cuda_ds41 as _;
use tessera_cuda_linear as _;
use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::DimName::{Experts, Rows, TopK};
use tessera_graph::{
    Act, DType, Dim, DimExpr, Entry, EntryKind, Graph, Node, NodeId, Op, Output, Port, Role, Row,
    Select, Stage, TensorType, View,
};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_lower::form::{BF16_FORM, F32_FORM, Pins};
use tessera_lower::{Device, Limits, LowerPlatform, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::Noise;

struct B(Graph);

impl B {
    fn n(&mut self, op: Op, args: Vec<NodeId>, sh: &[DimExpr], dt: DType) -> NodeId {
        let id = NodeId(self.0.nodes.len() as u32);
        let ty = TensorType::new(sh.to_vec(), dt);
        self.0.nodes.push(Node {
            op,
            args,
            ty,
            numerics: None,
        });
        id
    }
    fn f(&mut self, op: Op, args: Vec<NodeId>, sh: &[DimExpr]) -> NodeId {
        self.n(op, args, sh, DType::F32)
    }
    fn rs(&mut self, s: Vec<Stage>, a: Vec<NodeId>, sh: &[DimExpr]) -> NodeId {
        self.f(Op::Row(Row(s)), a, sh)
    }
    fn r(&mut self, s: Stage, a: Vec<NodeId>, sh: &[DimExpr]) -> NodeId {
        self.rs(vec![s], a, sh)
    }
}

fn route_graph(
    ek: (u64, u64),
    fl: (bool, bool, bool),
    temp: f32,
    bos: Option<(u32, u64)>,
) -> Graph {
    let ((e, k), (vl, fused, norm)) = (ek, fl);
    let dims = vec![
        Dim::bounded(Rows, 64),
        Dim::fixed(Experts, e),
        Dim::fixed(TopK, k),
    ];
    let (mut b, mut ins) = (B(Graph::new(dims)), Vec::new());
    let (re, rk) = ([Rows.into(), Experts.into()], [Rows.into(), TopK.into()]);
    let (ev, r1) = ([Experts.into()], [Rows.into(), 1u64.into()]);
    let off = bos.map_or(0, |(_, o)| o);
    let t_row = if off > 0 {
        DimExpr::Const(64 + off)
    } else {
        Rows.into()
    };
    let (t0, t1) = ([t_row.clone()], [t_row, 1u64.into()]);
    let mut port = |sh: &[DimExpr], dt: DType| {
        let (p, ty) = (ins.len() as u32, TensorType::new(sh.to_vec(), dt));
        ins.push(Port {
            role: Role::Tokens,
            ty,
        });
        b.n(Op::Input { entry: 0, port: p }, vec![], sh, dt)
    };
    let (raw, bt) = (port(&re, DType::F32), port(&ev, DType::F32));
    let vl_in = vl.then(|| (port(&ev, DType::F32), port(&r1, DType::F32)));
    let gd_in = bos.map(|(id, o)| (port(&ev, DType::F32), port(&t0, DType::U32), id, o));
    let mut st = Vec::new();
    if (temp - 1.0).abs() > f32::EPSILON {
        st.push(Stage::Scale(1.0 / temp));
    }
    st.extend([
        Stage::Act(Act::Softplus),
        Stage::Scale(f32::from_bits(227u32 << 23)),
        Stage::Act(Act::SignedSqrt),
        Stage::Scale(f32::from_bits(77u32 << 23)),
    ]);
    let sc = b.rs(st, vec![raw], &re);
    let exp = Op::View(View::Expand {
        axis: 1,
        to: Experts.into(),
    });
    let biased = if let Some((bv, mk)) = vl_in {
        let tm = b.f(exp.clone(), vec![mk], &re);
        let inv = b.rs(vec![Stage::Scale(-1.0), Stage::Shift(1.0)], vec![mk], &r1);
        let vm = b.f(exp.clone(), vec![inv], &re);
        if fused {
            let p1 = b.rs(vec![Stage::Add, Stage::Mul], vec![sc, bv, vm], &re);
            let s = vec![Stage::Add, Stage::Mul, Stage::Add];
            b.rs(s, vec![sc, bt, tm, p1], &re)
        } else {
            let a0 = b.r(Stage::Add, vec![sc, bt], &re);
            let a1 = b.r(Stage::Add, vec![sc, bv], &re);
            let p0 = b.r(Stage::Mul, vec![a0, tm], &re);
            let p1 = b.r(Stage::Mul, vec![a1, vm], &re);
            b.r(Stage::Add, vec![p0, p1], &re)
        }
    } else {
        b.r(Stage::Add, vec![sc, bt], &re)
    };
    let biased = if let Some((gd, tok, bos_id, tok_off)) = gd_in {
        let tf = b.f(Op::Cast(DType::F32), vec![tok], &t0);
        let d = if bos_id == 0 {
            tf
        } else {
            let s = b.r(Stage::Shift(-(bos_id as f32)), vec![tf], &t0);
            b.r(Stage::Mul, vec![s, s], &t0)
        };
        let cl = b.r(Stage::Min(1.0), vec![d], &t0);
        let mut nb = b.f(Op::View(View::Reshape(t1.to_vec().into())), vec![cl], &t1);
        if tok_off > 0 {
            let sl = View::Slice {
                axis: 0,
                start: DimExpr::Const(tok_off),
                len: Rows.into(),
            };
            nb = b.f(Op::View(sl), vec![nb], &r1);
        }
        let nbe = b.f(exp, vec![nb], &re);
        let pen = b.r(Stage::Mul, vec![nbe, gd], &re);
        b.r(Stage::Add, vec![biased, pen], &re)
    } else {
        biased
    };
    let topk = Op::Select(Select::TopK { k: TopK.into() });
    let ids = b.n(topk, vec![biased], &rk, DType::U32);
    let pk = b.f(Op::Select(Select::Take), vec![sc, ids], &rk);
    let pk = if norm {
        b.r(Stage::UnitSum, vec![pk], &rk)
    } else {
        pk
    };
    let gates = b.r(Stage::Scale(1.5), vec![pk], &rk);
    let out = |role, node| Output { role, node };
    let outputs = vec![out(Role::Logits, gates), out(Role::Tokens, ids)];
    let kind = EntryKind::Step;
    b.0.entries.push(Entry {
        kind,
        inputs: ins,
        outputs,
    });
    b.0
}

fn fill(rng: &mut Noise, n: usize, s: f32, bias: f32, bf16: bool) -> Vec<f32> {
    let v: Vec<f32> = (0..n).map(|_| rng.draw() * s + bias).collect();
    if bf16 { BF16_FORM.roundtrip(&v) } else { v }
}

fn cuda_dev(plat: LowerPlatform, bf16: bool) -> Device {
    let io = if bf16 { BF16_FORM } else { F32_FORM };
    Device::default()
        .on(plat)
        .pinned(Pins::default().activations(io).outputs(io))
}

#[test]
fn route_lowers() {
    let mut p = LowerPlatform::host(Limits::assumed());
    (p.backend, p.arch, p.units, p.bandwidth) = ("cuda".into(), "sm_121".into(), 48, 273e9);
    (p.limits.lanes, p.limits.group_bytes, p.limits.compiler) = (32, 48 * 1024, true);
    let cases = [
        (384, 6, true, true, 1.0, 1, None),
        (384, 6, true, true, 1.0, 3, Some(0)),
        (384, 6, true, true, 1.0, 48, Some(0)),
        (384, 6, false, true, 1.0, 3, Some(5)),
        (128, 3, false, true, 1.0, 5, None),
        (384, 6, true, false, 0.7, 2, None),
    ];
    for bf16 in [false, true] {
        let dev = cuda_dev(p.clone(), bf16);
        for (e, k, vl, norm, temp, rows, bos) in cases {
            let b = bos.map(|id| (id, u64::from(rows == 3 && !vl) * 3));
            let g = route_graph((e, k), (vl, false, norm), temp, b);
            let plan = lower(&g, 0, &[(Rows, rows)], &dev).unwrap();
            let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
            assert_eq!(
                names,
                ["cuda_ds41_route"],
                "e={e} vl={vl} bf16={bf16} bos={bos:?}"
            );
        }
    }
}

#[test]
fn route_parity() {
    if picked() != Some(Backend::Cuda) {
        return;
    }
    let Some(set) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let g0 = route_graph((384, 6), (true, false, true), 1.0, None);
    let p0 = lower(&g0, 0, &[(Rows, 3)], &Device::guess(&set)).unwrap();
    let plat = open(p0, &set).unwrap().platform();
    let mut rng = Noise(0x524F_5554);
    for (e, k, vl, norm, temp, bf16, rows, bos) in [
        (384usize, 6usize, true, true, 1.0f32, false, 1usize, None),
        (384, 6, true, true, 1.0, false, 4, Some(0u32)),
        (384, 6, true, true, 1.0, true, 4, Some(0u32)),
        (384, 6, false, true, 1.0, false, 4, Some(5u32)),
        (384, 6, false, true, 1.0, true, 4, Some(256u32)),
        (384, 6, true, true, 1.0, false, 32, None),
        (384, 6, true, true, 1.0, false, 40, Some(0u32)),
        (300, 6, true, true, 1.0, false, 4, None),
        (128, 3, false, true, 1.0, false, 5, None),
        (384, 6, true, false, 0.7, false, 4, None),
    ] {
        let off = u64::from(bos == Some(5)) * 3;
        let b = bos.map(|id| (id, off));
        let g = route_graph((e as u64, k as u64), (vl, false, norm), temp, b);
        let dev = cuda_dev(plat.clone().into(), bf16);
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
        assert_eq!(plan.steps.len(), 1);
        let mut rv = fill(&mut rng, rows * e, 6.0, -2.0, bf16);
        rv[0] = -40.0;
        let mut bt = if rows == 32 {
            vec![0.25; e]
        } else {
            fill(&mut rng, e, 0.5, 0.0, bf16)
        };
        if bos.is_some() {
            bt[355.min(e - 1)] = 50.0;
        }
        if rows == 32 {
            rv[..e].fill(1.0);
        }
        let mut ins = vec![Tensor::f32(vec![rows, e], rv), Tensor::f32(vec![e], bt)];
        if vl {
            let mk: Vec<f32> = (0..rows).map(|r| ((r >> 1) & 1) as f32).collect();
            let mut bv = fill(&mut rng, e, 0.5, 0.0, bf16);
            if bos.is_some() {
                bv[355.min(e - 1)] = 50.0;
            }
            ins.extend([Tensor::f32(vec![e], bv), Tensor::f32(vec![rows, 1], mk)]);
        }
        if let Some(bos_id) = bos {
            let mut gd = vec![0.0f32; e];
            gd[355.min(e - 1)] = -1.0e9;
            let ntok = if off > 0 { 64 + off as usize } else { rows };
            let f = |r| {
                if r % 2 == 0 {
                    bos_id
                } else {
                    bos_id + 1 + u32::from(r > 1) * r as u32
                }
            };
            let toks: Vec<u32> = (0..ntok).map(f).collect();
            ins.extend([Tensor::f32(vec![e], gd), Tensor::u32(vec![ntok], toks)]);
        }
        let vs: Vec<_> = ins.iter().map(Tensor::view).collect();
        let want = if bf16 {
            let base = dev.without("cuda_ds41_route");
            let bp = lower(&g, 0, &[(Rows, rows as u64)], &base).unwrap();
            open(bp, &set).unwrap().run(&vs).unwrap()
        } else {
            run(&g, &[], 0, &ins).unwrap()
        };
        let got = open(plan, &set).unwrap().run(&vs).unwrap();
        let (gi, wi) = (got[1].view(), want[1].view());
        assert_eq!(gi.as_u32().unwrap(), wi.as_u32().unwrap());
        let (tol, ga, wa) = (
            if bf16 { 2e-2 } else { 1e-5 },
            got[0].floats().unwrap(),
            want[0].floats().unwrap(),
        );
        for (a, b) in ga.iter().zip(wa) {
            let d = (a - b).abs();
            assert!(!d.is_nan() && d < tol, "e={e} vl={vl} bf16={bf16} err={d}");
        }
    }
}

#[test]
fn bf16_bos_tie_guard() {
    let cpu = runs().into_iter().find(|s| s.gpu().is_none()).unwrap();
    let dev = Device::guess(&cpu).pinned(Pins::default().activations(BF16_FORM).outputs(BF16_FORM));
    let run_ids = |g: &Graph, ins: &[Tensor]| -> Vec<u32> {
        let vs: Vec<_> = ins.iter().map(Tensor::view).collect();
        let p = lower(g, 0, &[(Rows, 2)], &dev).unwrap();
        let out = open(p, &cpu).unwrap().run(&vs).unwrap();
        out[1].view().as_u32().unwrap().to_vec()
    };
    let (e, k) = (16usize, 6usize);
    let (mut bias, raw, mut gd) = (vec![0.0f32; e], vec![0.0f32; 2 * e], vec![0.0f32; e]);
    bias[..4].fill(5.0);
    // Experts 5 and 6 tie in BF16.
    (bias[5], bias[6], bias[10], gd[10]) = (129.0 / 512.0, 130.0 / 512.0, 50.0, -1.0e9);
    let tf = |s: &[usize], v: Vec<f32>| Tensor::f32(s.into(), v);
    let rg = |vl, f, bos: Option<u32>| {
        route_graph(
            (e as u64, k as u64),
            (vl, f, true),
            1.0,
            bos.map(|id| (id, 0)),
        )
    };
    for (vl, f, mk) in [
        (false, false, 1.0f32),
        (true, false, 1.0),
        (true, false, 0.0),
        (true, true, 1.0),
        (true, true, 0.0),
    ] {
        let mut bi = vec![tf(&[2, e], raw.clone()), tf(&[e], bias.clone())];
        if vl {
            bi.extend([tf(&[e], bias.clone()), tf(&[2, 1], vec![mk, mk])]);
        }
        let mut gi = bi.clone();
        gi.extend([tf(&[e], gd.clone()), Tensor::u32(vec![2], vec![0, 7])]);
        let (b_ids, g_ids) = (
            run_ids(&rg(vl, f, None), &bi),
            run_ids(&rg(vl, f, Some(0)), &gi),
        );
        assert_eq!(&g_ids[..k], &b_ids[..k], "vl={vl} f={f} mk={mk}");
        assert!(g_ids[..k].contains(&10) && g_ids[..k].contains(&6) && !g_ids[..k].contains(&5));
        assert!(!g_ids[k..].contains(&10), "vl={vl} f={f} mk={mk}");
    }
    // Separate nonzero-BOS check: token 257 must not round to 256.
    let nz = [
        tf(&[2, e], raw),
        tf(&[e], bias),
        tf(&[e], gd),
        Tensor::u32(vec![2], vec![256, 257]),
    ];
    let nz_ids = run_ids(&rg(false, false, Some(256)), &nz);
    assert!(nz_ids[..k].contains(&10) && !nz_ids[k..].contains(&10));
}

#[test]
fn route_side_lane() {
    let (h, s_dim) = (
        tessera_graph::DimName::named("H"),
        tessera_graph::DimName::named("S"),
    );
    let dims = vec![
        Dim::bounded(Rows, 64),
        Dim::fixed(h, 128),
        Dim::fixed(s_dim, 512),
        Dim::fixed(Experts, 384),
        Dim::fixed(TopK, 6),
    ];
    let (mut b, mut ins) = (B(Graph::new(dims)), Vec::new());
    let mut port = |sh: &[DimExpr]| {
        let (p, ty) = (ins.len() as u32, TensorType::new(sh.to_vec(), DType::F32));
        ins.push(Port {
            role: Role::Tokens,
            ty,
        });
        b.n(Op::Input { entry: 0, port: p }, vec![], sh, DType::F32)
    };
    let (re, r1, rk) = (
        [Rows.into(), Experts.into()],
        [Rows.into(), 1u64.into()],
        [Rows.into(), TopK.into()],
    );
    let (x, wr) = (
        port(&[Rows.into(), h.into()]),
        port(&[Experts.into(), h.into()]),
    );
    let (bt, bv, mk) = (port(&[Experts.into()]), port(&[Experts.into()]), port(&r1));
    let (wu, wd) = (
        port(&[s_dim.into(), h.into()]),
        port(&[TopK.into(), s_dim.into()]),
    );
    let raw = b.f(Op::Matmul, vec![x, wr], &re);
    let sc = b.rs(
        vec![
            Stage::Act(Act::Softplus),
            Stage::Scale(f32::from_bits(227u32 << 23)),
            Stage::Act(Act::SignedSqrt),
            Stage::Scale(f32::from_bits(77u32 << 23)),
        ],
        vec![raw],
        &re,
    );
    let exp = Op::View(View::Expand {
        axis: 1,
        to: Experts.into(),
    });
    let tm = b.f(exp.clone(), vec![mk], &re);
    let inv = b.rs(vec![Stage::Scale(-1.0), Stage::Shift(1.0)], vec![mk], &r1);
    let vm = b.f(exp, vec![inv], &re);
    let a0 = b.r(Stage::Add, vec![sc, bt], &re);
    let a1 = b.r(Stage::Add, vec![sc, bv], &re);
    let p0 = b.r(Stage::Mul, vec![a0, tm], &re);
    let p1 = b.r(Stage::Mul, vec![a1, vm], &re);
    let biased = b.r(Stage::Add, vec![p0, p1], &re);
    let topk = Op::Select(Select::TopK { k: TopK.into() });
    let ids = b.n(topk, vec![biased], &rk, DType::U32);
    let pk = b.f(Op::Select(Select::Take), vec![sc, ids], &rk);
    let pk = b.r(Stage::UnitSum, vec![pk], &rk);
    let gates = b.r(Stage::Scale(1.5), vec![pk], &rk);
    let sh = b.f(Op::Matmul, vec![x, wu], &[Rows.into(), s_dim.into()]);
    let sd = b.f(Op::Matmul, vec![sh, wd], &rk);
    let out = b.r(Stage::Add, vec![sd, gates], &rk);
    let mk_out = |role, node| Output { role, node };
    b.0.entries.push(Entry {
        kind: EntryKind::Step,
        inputs: ins,
        outputs: vec![mk_out(Role::Logits, out), mk_out(Role::Tokens, ids)],
    });
    let mut p = LowerPlatform::host(Limits::assumed());
    (p.backend, p.arch, p.units, p.bandwidth) = ("cuda".into(), "sm_121".into(), 48, 273e9);
    (p.limits.lanes, p.limits.group_bytes, p.limits.compiler) = (32, 48 * 1024, true);
    let plan = lower(&b.0, 0, &[(Rows, 1)], &cuda_dev(p, false)).unwrap();
    let st = &plan.steps;
    let rt = st
        .iter()
        .position(|s| s.kernel.name() == "cuda_ds41_route")
        .unwrap();
    let prod = st[..rt]
        .iter()
        .rposition(|s| s.write == st[rt].reads[0])
        .unwrap();
    let outs: Vec<_> = std::iter::once(st[rt].write)
        .chain(st[rt].also.iter().copied())
        .map(|s| (s.buffer, s.offset))
        .collect();
    let join = rt
        + 1
        + st[rt + 1..]
            .iter()
            .position(|s| s.reads.iter().any(|r| outs.contains(&(r.buffer, r.offset))))
            .unwrap();
    assert_eq!((st[rt].lane, st[prod].lane), (3, 3));
    assert!(st[rt + 1..join].iter().any(|s| s.lane == 0));
    assert!(
        st.iter()
            .enumerate()
            .all(|(i, s)| i == rt || i == prod || s.lane == 0)
    );
}
