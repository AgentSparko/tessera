//! Lowering and CUDA parity tests for `fast_ds41_rope_tail`.

use tessera_cuda_ds41 as _;
use tessera_cuda_linear as _;
use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::DimName::{HeadDim, Heads, Rows};
use tessera_graph::{
    DType, Dim, DimExpr, Entry, EntryKind, Graph, Node, NodeId, Op, Output, Port, Role, Row, Stage,
    TensorType, View,
};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_lower::form::{BF16_FORM, F32_FORM, Pins};
use tessera_lower::{Device, Limits, LowerPlatform, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::Noise;

fn add(g: &mut Graph, op: Op, args: Vec<NodeId>, shape: Vec<DimExpr>) -> NodeId {
    let id = NodeId(g.nodes.len() as u32);
    let ty = TensorType::new(shape, DType::F32);
    g.nodes.push(Node {
        op,
        args,
        ty,
        numerics: None,
    });
    id
}

fn rope_graph(
    heads: Option<u64>,
    nope: u64,
    rope: u64,
    inv: bool,
    shared: bool,
    expand_slice: Option<u64>,
) -> Graph {
    let (half, dim, sg) = (rope / 2, nope + rope, if inv { 1.0f32 } else { -1.0f32 });
    let mut dims = vec![Dim::bounded(Rows, 64), Dim::fixed(HeadDim, dim)];
    if let Some(h) = heads {
        dims.push(Dim::fixed(Heads, h));
    }
    let (mut g, mut ins) = (Graph::new(dims), Vec::new());
    let mut port = |sh: Vec<DimExpr>| {
        let p = ins.len() as u32;
        ins.push(Port {
            role: Role::Tokens,
            ty: TensorType::new(sh.clone(), DType::F32),
        });
        add(&mut g, Op::Input { entry: 0, port: p }, vec![], sh)
    };
    let x_sh = match heads {
        Some(_) => vec![Rows.into(), Heads.into(), HeadDim.into()],
        None => vec![Rows.into(), HeadDim.into()],
    };
    let cs_rows: DimExpr = match expand_slice {
        Some(off) => DimExpr::Add(Box::new(Rows.into()), Box::new(off.into())),
        None => Rows.into(),
    };
    let cs_in = vec![cs_rows.clone(), half.into()];
    let (x0, cos, sin) = (port(x_sh.clone()), port(cs_in.clone()), port(cs_in));
    let x = add(
        &mut g,
        Op::Row(Row(vec![Stage::Scale(1.0)])),
        vec![x0],
        x_sh.clone(),
    );
    let perm = Op::View(View::Permute(vec![1, 0, 2]));
    let use_expand = heads.is_some() && expand_slice.is_some();
    let (xw, pre, ax) = match (heads, use_expand) {
        (Some(_), true) => (x, vec![Rows.into(), Heads.into()], 2),
        (Some(_), false) => {
            let sh = vec![Heads.into(), Rows.into(), HeadDim.into()];
            (
                add(&mut g, perm.clone(), vec![x], sh),
                vec![Heads.into(), Rows.into()],
                2,
            )
        }
        (None, _) => (x, vec![Rows.into()], 1),
    };
    let cat = |t: &[DimExpr]| {
        pre.iter()
            .cloned()
            .chain(t.iter().cloned())
            .collect::<Vec<_>>()
    };
    let sl = |axis, start: u64, len: u64| {
        Op::View(View::Slice {
            axis,
            start: start.into(),
            len: len.into(),
        })
    };
    let rsh = |sh: &Vec<DimExpr>| Op::View(View::Reshape(sh.clone().into()));
    let (last, p_sh) = (pre.len() as u32 + 1, cat(&[half.into(), 2u64.into()]));
    let (h_sh, r_sh) = (cat(&[half.into(), 1u64.into()]), cat(&[rope.into()]));
    let rsl = add(&mut g, sl(ax, nope, rope), vec![xw], r_sh.clone());
    let pairs = add(&mut g, rsh(&p_sh), vec![rsl], p_sh.clone());
    let ev = add(&mut g, sl(last, 0, 1), vec![pairs], h_sh.clone());
    let od = add(&mut g, sl(last, 1, 1), vec![pairs], h_sh.clone());
    let mut wrap_cs = |src| {
        let mut t = if use_expand {
            let s1 = vec![cs_rows.clone(), 1u64.into(), half.into()];
            let e1 = add(&mut g, rsh(&s1), vec![src], s1);
            let s2 = vec![cs_rows.clone(), Heads.into(), half.into()];
            let e2 = add(
                &mut g,
                Op::View(View::Expand {
                    axis: 1,
                    to: Heads.into(),
                }),
                vec![e1],
                s2,
            );
            let s3 = vec![cs_rows.clone(), Heads.into(), half.into(), 1u64.into()];
            add(&mut g, rsh(&s3), vec![e2], s3)
        } else {
            let cs_sh = vec![cs_rows.clone(), half.into(), 1u64.into()];
            add(&mut g, rsh(&cs_sh), vec![src], cs_sh)
        };
        if let Some(off) = expand_slice {
            let sl_sh = if use_expand {
                vec![Rows.into(), Heads.into(), half.into(), 1u64.into()]
            } else {
                vec![Rows.into(), half.into(), 1u64.into()]
            };
            t = add(
                &mut g,
                Op::View(View::Slice {
                    axis: 0,
                    start: off.into(),
                    len: Rows.into(),
                }),
                vec![t],
                sl_sh,
            );
        }
        t
    };
    let (cv, sv) = (wrap_cs(cos), wrap_cs(sin));
    let mut rot_pair = |a, b, sc| {
        let p0 = add(
            &mut g,
            Op::Row(Row(vec![Stage::Mul])),
            vec![a, cv],
            h_sh.clone(),
        );
        let p1 = add(
            &mut g,
            Op::Row(Row(vec![Stage::Mul, Stage::Scale(sc)])),
            vec![b, sv],
            h_sh.clone(),
        );
        add(
            &mut g,
            Op::Row(Row(vec![Stage::Add])),
            vec![p0, p1],
            h_sh.clone(),
        )
    };
    let (re, ro) = (rot_pair(ev, od, sg), rot_pair(od, ev, -sg));
    let rr = add(&mut g, Op::View(View::Concat), vec![re, ro], p_sh);
    let rot = add(&mut g, rsh(&r_sh), vec![rr], r_sh);
    let nsl = add(&mut g, sl(ax, 0, nope), vec![xw], cat(&[nope.into()]));
    let jn = add(
        &mut g,
        Op::View(View::Concat),
        vec![nsl, rot],
        cat(&[HeadDim.into()]),
    );
    let out = if heads.is_some() && !use_expand {
        add(&mut g, perm, vec![jn], x_sh)
    } else {
        jn
    };
    let mut outputs = vec![Output {
        role: Role::Logits,
        node: out,
    }];
    if shared {
        outputs.push(Output {
            role: Role::Logits,
            node: x,
        });
    }
    g.entries.push(Entry {
        kind: EntryKind::Step,
        inputs: ins,
        outputs,
    });
    g
}

fn find_rope(plan: &tessera_lower::Plan) -> &str {
    plan.steps
        .iter()
        .find(|s| s.rule == "fast_ds41_rope_tail")
        .unwrap()
        .kernel
        .name()
}

#[test]
fn rope_tail_lowers() {
    let mut p = LowerPlatform::host(Limits::assumed());
    (p.backend, p.arch, p.units, p.bandwidth) = ("cuda".into(), "sm_121".into(), 48, 273e9);
    (p.limits.lanes, p.limits.group_bytes, p.limits.compiler) = (32, 48 * 1024, true);
    let bf_pins = Pins::default().activations(BF16_FORM).outputs(BF16_FORM);
    let dev = Device::default().on(p.clone()).pinned(bf_pins);
    for (heads, inv, shared, sl, want) in [
        (Some(16), false, false, None, "fast_ds41_rope_tail_inplace"),
        (Some(16), true, false, None, "fast_ds41_rope_tail_inplace"),
        (None, false, false, None, "fast_ds41_rope_tail_inplace"),
        (None, false, true, None, "fast_ds41_rope_tail_copy"),
        (Some(16), true, true, None, "fast_ds41_rope_tail_copy"),
        (
            Some(32),
            false,
            false,
            Some(0),
            "fast_ds41_rope_tail_inplace",
        ),
        (
            Some(32),
            false,
            false,
            Some(3),
            "fast_ds41_rope_tail_inplace",
        ),
        (None, false, false, Some(3), "fast_ds41_rope_tail_inplace"),
        (Some(32), false, true, Some(3), "fast_ds41_rope_tail_copy"),
    ] {
        let g = rope_graph(heads, 448, 64, inv, shared, sl);
        for rows in [1, 8] {
            let plan = lower(&g, 0, &[(Rows, rows)], &dev).unwrap();
            assert_eq!(find_rope(&plan), want, "rows={rows} heads={heads:?}");
            assert!(
                plan.steps
                    .iter()
                    .all(|s| !s.kernel.name().starts_with("strided")),
                "unexpected strided copy for rows={rows} heads={heads:?} sl={sl:?}"
            );
        }
    }
    let mix = Device::default()
        .on(p)
        .pinned(Pins::default().activations(BF16_FORM));
    let g = rope_graph(Some(16), 448, 64, false, false, None);
    assert_eq!(
        find_rope(&lower(&g, 0, &[(Rows, 8)], &mix).unwrap()),
        "fast_ds41_rope_tail_copy"
    );
}

#[test]
fn rope_tail_parity() {
    if picked() != Some(Backend::Cuda) {
        return;
    }
    let Some(settings) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let g0 = rope_graph(Some(16), 448, 64, false, false, None);
    let p0 = lower(&g0, 0, &[(Rows, 4)], &Device::guess(&settings)).unwrap();
    let plat = open(p0, &settings).unwrap().platform();
    let mut rng = Noise(0x524F_5045);
    for (heads, inv, shared, bf16, rows, sl) in [
        (Some(16u64), false, false, true, 5usize, None),
        (Some(16), true, false, true, 5, None),
        (Some(16), false, false, false, 7, None),
        (None, false, false, true, 9, None),
        (None, false, true, true, 9, None),
        (Some(32), false, false, true, 3, None),
        (Some(32), false, false, true, 4, Some(3u64)),
        (Some(32), false, true, true, 4, Some(3u64)),
        (None, false, false, true, 4, Some(5u64)),
    ] {
        let (nope, rope) = if heads == Some(32) {
            (64, 64)
        } else {
            (448, 64)
        };
        let (dim, half) = ((nope + rope) as usize, (rope / 2) as usize);
        let io = if bf16 { BF16_FORM } else { F32_FORM };
        let g = rope_graph(heads, nope, rope, inv, shared, sl);
        let dev = Device::default()
            .on(plat.clone())
            .pinned(Pins::default().activations(io).outputs(io));
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
        assert!(plan.steps.iter().any(|s| s.rule == "fast_ds41_rope_tail"));
        let raw: Vec<f32> = (0..rows * heads.unwrap_or(1) as usize * dim)
            .map(|_| rng.draw())
            .collect();
        let data = if bf16 { BF16_FORM.roundtrip(&raw) } else { raw };
        let x_sh = heads.map_or_else(|| vec![rows, dim], |hh| vec![rows, hh as usize, dim]);
        let x_t = Tensor::f32(x_sh, data);
        let cs_rows = rows + sl.unwrap_or(0) as usize;
        let ang: Vec<f32> = (0..cs_rows * half).map(|_| rng.draw() * 3.0).collect();
        let c_t = Tensor::f32(vec![cs_rows, half], ang.iter().map(|a| a.cos()).collect());
        let s_t = Tensor::f32(vec![cs_rows, half], ang.iter().map(|a| a.sin()).collect());
        let want = run(&g, &[], 0, &[x_t.clone(), c_t.clone(), s_t.clone()]).unwrap();
        let got = open(plan, &settings)
            .unwrap()
            .run(&[x_t.view(), c_t.view(), s_t.view()])
            .unwrap();
        let tol = if bf16 { 2e-2 } else { 1e-5 };
        for (gv, wv) in got.iter().zip(want.iter()) {
            let err = gv
                .floats()
                .unwrap()
                .iter()
                .zip(wv.floats().unwrap())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                err < tol,
                "heads={heads:?} inv={inv} shared={shared} bf16={bf16} err={err}"
            );
        }
    }
}
