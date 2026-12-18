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
    fn r(&mut self, s: Stage, args: Vec<NodeId>, sh: &[DimExpr]) -> NodeId {
        self.n(Op::Row(Row(vec![s])), args, sh, DType::F32)
    }
}

fn route_graph(e: u64, k: u64, vl: bool, norm: bool, temp: f32, scale: f32) -> Graph {
    let dims = vec![
        Dim::bounded(Rows, 64),
        Dim::fixed(Experts, e),
        Dim::fixed(TopK, k),
    ];
    let (mut b, mut ins) = (B(Graph::new(dims)), Vec::new());
    let (re, rk) = ([Rows.into(), Experts.into()], [Rows.into(), TopK.into()]);
    let (ev, r1) = ([Experts.into()], [Rows.into(), 1u64.into()]);
    let mut port = |sh: &[DimExpr]| {
        let p = ins.len() as u32;
        ins.push(Port {
            role: Role::Tokens,
            ty: TensorType::new(sh.to_vec(), DType::F32),
        });
        b.n(Op::Input { entry: 0, port: p }, vec![], sh, DType::F32)
    };
    let (raw, bt) = (port(&re), port(&ev));
    let vl_in = vl.then(|| (port(&ev), port(&r1)));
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
    let sc = b.n(Op::Row(Row(st)), vec![raw], &re, DType::F32);
    let biased = if let Some((bv, mk)) = vl_in {
        let exp = Op::View(View::Expand {
            axis: 1,
            to: Experts.into(),
        });
        let tm = b.n(exp.clone(), vec![mk], &re, DType::F32);
        let inv_st = Row(vec![Stage::Scale(-1.0), Stage::Shift(1.0)]);
        let inv = b.n(Op::Row(inv_st), vec![mk], &r1, DType::F32);
        let vm = b.n(exp, vec![inv], &re, DType::F32);
        let a0 = b.r(Stage::Add, vec![sc, bt], &re);
        let a1 = b.r(Stage::Add, vec![sc, bv], &re);
        let p0 = b.r(Stage::Mul, vec![a0, tm], &re);
        let p1 = b.r(Stage::Mul, vec![a1, vm], &re);
        b.r(Stage::Add, vec![p0, p1], &re)
    } else {
        b.r(Stage::Add, vec![sc, bt], &re)
    };
    let ids = b.n(
        Op::Select(Select::TopK { k: TopK.into() }),
        vec![biased],
        &rk,
        DType::U32,
    );
    let pk = b.n(Op::Select(Select::Take), vec![sc, ids], &rk, DType::F32);
    let pk = if norm {
        b.r(Stage::UnitSum, vec![pk], &rk)
    } else {
        pk
    };
    let gates = b.r(Stage::Scale(scale), vec![pk], &rk);
    let outputs = vec![
        Output {
            role: Role::Logits,
            node: gates,
        },
        Output {
            role: Role::Tokens,
            node: ids,
        },
    ];
    b.0.entries.push(Entry {
        kind: EntryKind::Step,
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
        (384, 6, true, true, 1.0, 1),
        (384, 6, true, true, 1.0, 3),
        (384, 6, true, true, 1.0, 48),
        (384, 6, false, true, 1.0, 3),
        (128, 3, false, true, 1.0, 5),
        (384, 6, true, false, 0.7, 2),
    ];
    for bf16 in [false, true] {
        let dev = cuda_dev(p.clone(), bf16);
        for (e, k, vl, norm, temp, rows) in cases {
            let g = route_graph(e, k, vl, norm, temp, 1.5);
            let plan = lower(&g, 0, &[(Rows, rows)], &dev).unwrap();
            let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
            assert_eq!(names, vec!["cuda_ds41_route"], "e={e} vl={vl} bf16={bf16}");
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
    let g0 = route_graph(384, 6, true, true, 1.0, 1.5);
    let plat = open(
        lower(&g0, 0, &[(Rows, 3)], &Device::guess(&set)).unwrap(),
        &set,
    )
    .unwrap()
    .platform();
    let mut rng = Noise(0x524F_5554);
    for (e, k, vl, norm, temp, bf16, rows) in [
        (384usize, 6usize, true, true, 1.0f32, false, 1usize),
        (384, 6, true, true, 1.0, false, 3),
        (384, 6, true, true, 1.0, true, 3),
        (384, 6, true, true, 1.0, false, 32),
        (384, 6, true, true, 1.0, false, 40),
        (300, 6, true, true, 1.0, false, 4),
        (128, 3, false, true, 1.0, false, 5),
        (384, 6, true, false, 0.7, false, 4),
    ] {
        let g = route_graph(e as u64, k as u64, vl, norm, temp, 1.5);
        let dev = cuda_dev(plat.clone().into(), bf16);
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
        assert_eq!(plan.steps.len(), 1);
        let mut rv = fill(&mut rng, rows * e, 6.0, -2.0, bf16);
        rv[0] = -40.0;
        let bt_v = if rows == 32 {
            vec![0.25; e]
        } else {
            fill(&mut rng, e, 0.5, 0.0, bf16)
        };
        if rows == 32 {
            rv[..e].fill(1.0);
        }
        let bt = Tensor::f32(vec![e], bt_v);
        let mut ins = vec![Tensor::f32(vec![rows, e], rv), bt];
        if vl {
            let mk: Vec<f32> = (0..rows).map(|r| (1 - (r & 1)) as f32).collect();
            ins.push(Tensor::f32(vec![e], fill(&mut rng, e, 0.5, 0.0, bf16)));
            ins.push(Tensor::f32(vec![rows, 1], mk));
        }
        let vs: Vec<_> = ins.iter().map(Tensor::view).collect();
        let want = if bf16 {
            let base = dev.without("cuda_ds41_route");
            open(lower(&g, 0, &[(Rows, rows as u64)], &base).unwrap(), &set)
                .unwrap()
                .run(&vs)
                .unwrap()
        } else {
            run(&g, &[], 0, &ins).unwrap()
        };
        let got = open(plan, &set).unwrap().run(&vs).unwrap();
        assert_eq!(
            got[1].view().as_u32().unwrap(),
            want[1].view().as_u32().unwrap(),
            "e={e} vl={vl} bf16={bf16} rows={rows}"
        );
        let tol = if bf16 { 2e-2 } else { 1e-5 };
        let err = got[0]
            .floats()
            .unwrap()
            .iter()
            .zip(want[0].floats().unwrap())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(err < tol, "e={e} vl={vl} bf16={bf16} rows={rows} err={err}");
    }
}
