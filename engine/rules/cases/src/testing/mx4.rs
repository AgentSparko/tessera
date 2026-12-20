//! Shared MXFP4 MoE graph builders and parity helpers.

use super::cuda::pack_wt;
use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::DimName::Rows;
use tessera_graph::{
    Act, DType, Graph, NodeId, Op, PathSeg, Port, Role, Row, Select, Stage, TensorType,
    Weight as GWeight,
};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load, Pins};
use tessera_lower::{Compute, Device, LowerPlatform, Plan, Platform, Settings, lower};
use tessera_run::{Run, open};
use tessera_run_device::testing::runs;
use tessera_testkit::graphs::{picked_ffn, push_node};
use tessera_testkit::{Noise, cosine_f32};

pub fn has_entry(p: &Plan, e: &str) -> bool {
    p.steps.iter().any(|s| s.kernel.source().entry() == e)
}

pub fn cuda_env() -> Option<(Platform, Settings)> {
    if picked() != Some(Backend::Cuda) {
        return None;
    }
    let s = runs()
        .into_iter()
        .find(|s| s.gpu() == Some(Backend::Cuda))?;
    let g = moe_down_graph(16, [8, 4, 128, 128], 10.0);
    let p0 = lower(&g, 0, &[(Rows, 2)], &Device::guess(&s)).unwrap();
    let plat = open(p0, &s).unwrap().platform();
    Some((plat, s))
}

pub fn clamped_ffn(max_rows: u64, dims: [u64; 4], lim: f32) -> Graph {
    let mut g = picked_ffn(max_rows, dims, true, false);
    let mul = g.entries[0].outputs[0].node;
    let silu = g.nodes[mul.0 as usize].args[0];
    let up = g.nodes[mul.0 as usize].args[1];
    let gate = g.nodes[silu.0 as usize].args[0];
    let ty = g.nodes[gate.0 as usize].ty.clone();
    let gmin = push_node(
        &mut g,
        Op::Row(Row(vec![Stage::Min(lim)])),
        vec![gate],
        ty.clone(),
    );
    let gsilu = push_node(
        &mut g,
        Op::Row(Row(vec![Stage::Act(Act::Silu)])),
        vec![gmin],
        ty.clone(),
    );
    let umin = push_node(
        &mut g,
        Op::Row(Row(vec![Stage::Min(lim)])),
        vec![up],
        ty.clone(),
    );
    let umax = push_node(
        &mut g,
        Op::Row(Row(vec![Stage::Max(-lim)])),
        vec![umin],
        ty.clone(),
    );
    let out = push_node(
        &mut g,
        Op::Row(Row(vec![Stage::Mul])),
        vec![gsilu, umax],
        ty,
    );
    g.entries[0].outputs[0].node = out;
    g
}

pub fn attach_down_mix(mut g: Graph, [ex, tk, hid, ffn]: [u64; 4]) -> Graph {
    let mid = g.entries[0].outputs[0].node;
    let ids_node = g
        .nodes
        .iter()
        .position(|n| matches!(n.op, Op::Input { port: 1, .. }))
        .unwrap();
    let wi = g.weights.len() as u32;
    let wd_sh = vec![ex.into(), hid.into(), ffn.into()];
    g.weights.push(GWeight {
        path: vec![PathSeg::Field("wd".into())],
        ty: TensorType::new(wd_sh.clone(), DType::F32),
    });
    let wd = push_node(
        &mut g,
        Op::Weight(wi),
        vec![],
        TensorType::new(wd_sh, DType::F32),
    );
    let gp = g.entries[0].inputs.len() as u32;
    let g_ty = TensorType::new(vec![Rows.into(), tk.into()], DType::F32);
    g.entries[0].inputs.push(Port {
        role: Role::Tokens,
        ty: g_ty.clone(),
    });
    let gates = push_node(&mut g, Op::Input { entry: 0, port: gp }, vec![], g_ty);
    let pd = push_node(
        &mut g,
        Op::Select(Select::Gather),
        vec![wd, NodeId(ids_node as u32)],
        TensorType::new(
            vec![Rows.into(), tk.into(), hid.into(), ffn.into()],
            DType::F32,
        ),
    );
    let down = push_node(
        &mut g,
        Op::Matmul,
        vec![mid, pd],
        TensorType::new(vec![Rows.into(), tk.into(), hid.into()], DType::F32),
    );
    let out = push_node(
        &mut g,
        Op::Mix(1),
        vec![down, gates],
        TensorType::new(vec![Rows.into(), hid.into()], DType::F32),
    );
    g.entries[0].outputs[0].node = out;
    g
}

pub fn moe_down_graph(max_rows: u64, dims: [u64; 4], lim: f32) -> Graph {
    let g = if lim > 0.0 {
        clamped_ffn(max_rows, dims, lim)
    } else {
        picked_ffn(max_rows, dims, true, false)
    };
    attach_down_mix(g, dims)
}

fn splice_gather(mut g: Graph) -> (Graph, NodeId, NodeId) {
    use tessera_graph::{Node, Numerics};
    let (row_op, x_ty) = (|s| Op::Row(Row(vec![s])), g.nodes[1].ty.clone());
    let num = Some(Numerics {
        wire: Some(DType::Bf16),
        ..Numerics::default()
    });
    let mk_row = |s, a, numerics| Node {
        op: row_op(s),
        args: vec![NodeId(a)],
        ty: x_ty.clone(),
        numerics,
    };
    let mut nodes = vec![
        g.nodes[0].clone(),
        g.nodes[1].clone(),
        mk_row(Stage::OwnRows, 1, None),
        mk_row(Stage::GatherRows, 2, num),
    ];
    for mut n in g.nodes.into_iter().skip(2) {
        for a in &mut n.args {
            a.0 = if a.0 == 1 {
                3
            } else if a.0 >= 2 {
                a.0 + 2
            } else {
                a.0
            };
        }
        nodes.push(n);
    }
    g.nodes = nodes;
    for o in &mut g.entries[0].outputs {
        o.node = NodeId(o.node.0 + 2);
    }
    (g, NodeId(2), NodeId(3))
}

pub fn flat_gather_graph(k: usize, ns: usize, extra_bf16: bool) -> Graph {
    use tessera_graph::{DimExpr, Node, Numerics, Output};
    let (mut fg, x_own, x_all) = splice_gather(moe_down_graph(512, [8, 1, k as u64, 576], 10.0));
    let (row_op, x_ty) = (|s| Op::Row(Row(vec![s])), fg.nodes[1].ty.clone());
    let num = Some(Numerics {
        wire: Some(DType::Bf16),
        ..Numerics::default()
    });
    let mut outs = vec![fg.entries[0].outputs[0].node];
    let loc = push_node(
        &mut fg,
        row_op(Stage::Scale(0.5)),
        vec![x_own],
        x_ty.clone(),
    );
    fg.nodes.push(Node {
        op: row_op(Stage::GatherRows),
        args: vec![loc],
        ty: x_ty,
        numerics: num,
    });
    outs.push(NodeId(fg.nodes.len() as u32 - 1));
    let (kd, nd) = (DimExpr::Const(k as u64), DimExpr::Const(ns as u64));
    let mk_ty = |a, b| TensorType::new(vec![a, b], DType::F32);
    let add_mm = |fg: &mut Graph, nm: &str, m_n: DimExpr| {
        let wi = fg.weights.len() as u32;
        let wty = mk_ty(m_n.clone(), kd.clone());
        fg.weights.push(GWeight {
            path: vec![PathSeg::Field(nm.into())],
            ty: wty.clone(),
        });
        let w = push_node(fg, Op::Weight(wi), vec![], wty);
        push_node(fg, Op::Matmul, vec![x_all, w], mk_ty(Rows.into(), m_n))
    };
    let mms = ["ws0", "ws1"].map(|nm| add_mm(&mut fg, nm, nd.clone()));
    for mm in mms {
        outs.push(push_node(
            &mut fg,
            row_op(Stage::Scale(0.75)),
            vec![mm],
            mk_ty(Rows.into(), nd.clone()),
        ));
    }
    if extra_bf16 {
        outs.push(add_mm(&mut fg, "extra", 16u64.into()));
    }
    fg.entries[0].outputs = outs
        .into_iter()
        .map(|node| Output {
            role: Role::Logits,
            node,
        })
        .collect();
    fg
}

pub fn dmix_gather_graph(k: usize) -> Graph {
    let (mut g, _, _) = splice_gather(picked_ffn(512, [8, 1, k as u64, k as u64], false, false));
    let down = g.entries[0].outputs[0].node;
    let gp = g.entries[0].inputs.len() as u32;
    let g_ty = TensorType::new(vec![Rows.into(), 1u64.into()], DType::F32);
    g.entries[0].inputs.push(Port {
        role: Role::Tokens,
        ty: g_ty.clone(),
    });
    let gates = push_node(&mut g, Op::Input { entry: 0, port: gp }, vec![], g_ty);
    let out = push_node(
        &mut g,
        Op::Mix(1),
        vec![down, gates],
        TensorType::new(vec![Rows.into(), (k as u64).into()], DType::F32),
    );
    g.entries[0].outputs[0].node = out;
    g
}

pub fn with_bias_out(mut g: Graph, hid: u64) -> Graph {
    let bp = g.entries[0].inputs.len() as u32;
    let ty = TensorType::new(vec![Rows.into(), hid.into()], DType::F32);
    g.entries[0].inputs.push(Port {
        role: Role::Tokens,
        ty: ty.clone(),
    });
    let b = push_node(&mut g, Op::Input { entry: 0, port: bp }, vec![], ty.clone());
    let prev = g.entries[0].outputs[0].node;
    g.entries[0].outputs[0].node =
        push_node(&mut g, Op::Row(Row(vec![Stage::Add])), vec![prev, b], ty);
    g
}

pub struct MoeParity {
    pub dims: [usize; 5],
    pub bf16: bool,
    pub add_b: bool,
    pub hot: bool,
    pub min_cos: f32,
}

pub fn check_moe_parity(
    g: &Graph,
    exe: Box<dyn Run>,
    mx4: &'static dyn Load,
    rng: &mut Noise,
    c: MoeParity,
    label: &str,
) {
    check_mix(g, exe, mx4, rng, c, label, false)
}

pub fn check_mix(
    g: &Graph,
    mut exe: Box<dyn Run>,
    mx4: &'static dyn Load,
    rng: &mut Noise,
    c: MoeParity,
    label: &str,
    sparse: bool,
) {
    let [rows, ex, tk, hid, ffn] = c.dims;
    let (wg_r, wg) = pack_wt(mx4, vec![ex, ffn, hid], rng);
    let (wu_r, wu) = pack_wt(mx4, vec![ex, ffn, hid], rng);
    let (wd_r, wd) = pack_wt(mx4, vec![ex, hid, ffn], rng);
    let mut xr: Vec<f32> = (0..rows * hid).map(|_| rng.draw() * 0.5).collect();
    if sparse {
        xr[..hid].fill(0.0);
    }
    let xt = Tensor::f32(
        vec![rows, hid],
        if c.bf16 { BF16_FORM.roundtrip(&xr) } else { xr },
    );
    let it = Tensor::u32(
        vec![rows, tk],
        (0..rows * tk)
            .map(|i| {
                if c.hot {
                    (i % 4) as u32
                } else {
                    ((i * 7 + 3) % ex) as u32
                }
            })
            .collect(),
    );
    let gt = Tensor::f32(
        vec![rows, tk],
        (0..rows * tk)
            .map(|i| {
                if sparse && i % tk == 0 {
                    0.0
                } else {
                    0.1 + 0.05 * (i % 5) as f32
                }
            })
            .collect(),
    );
    let mut ins = vec![xt, it, gt];
    if c.add_b {
        let br: Vec<f32> = (0..rows * hid).map(|_| rng.draw() * 0.3).collect();
        ins.push(Tensor::f32(
            vec![rows, hid],
            if c.bf16 { BF16_FORM.roundtrip(&br) } else { br },
        ));
    }
    let want = run(g, &[wg_r, wu_r, wd_r], 0, &ins).unwrap();
    if sparse {
        // Invalid experts must contribute zero even with a nonzero gate.
        ins[1] = Tensor::u32(
            vec![rows, tk],
            (0..rows * tk)
                .map(|i| {
                    if i % tk == 0 {
                        ex as u32
                    } else {
                        ((i * 7 + 3) % ex) as u32
                    }
                })
                .collect(),
        );
        ins[2] = Tensor::f32(
            vec![rows, tk],
            (0..rows * tk)
                .map(|i| 0.1 + 0.05 * (i % 5) as f32)
                .collect(),
        );
    }
    for (i, w) in [&wg, &wu, &wd].into_iter().enumerate() {
        exe.load_weight(i as u32, w).unwrap();
    }
    let views: Vec<_> = ins.iter().map(Tensor::view).collect();
    let got = exe.run(&views).unwrap().remove(0);
    if sparse {
        assert!(got.floats().unwrap()[..hid].iter().all(|&x| x == 0.0));
    }
    let cos = cosine_f32(got.floats().unwrap(), want[0].floats().unwrap());
    assert!(cos > c.min_cos, "{label} cos={cos}");
}

pub fn with_knobs(mut d: Device, ks: &[&str]) -> Device {
    for k in ks {
        d.knobs.parse(k).unwrap();
    }
    d
}

/// A bf16 device on `p` with `pins` and knobs `ks`.
pub fn mx4_dev(p: &LowerPlatform, pins: Pins, ks: &[&str]) -> Device {
    let d = Device::default()
        .on(p.clone())
        .with_compute(Compute::Bf16)
        .pinned(pins);
    with_knobs(d, ks)
}

pub fn io_pins(mx4: &'static dyn Load, bf16: bool) -> Pins {
    let io = if bf16 { BF16_FORM } else { F32_FORM };
    Pins::all(mx4).activations(io).outputs(io)
}

pub fn count_entry(p: &Plan, e: &str) -> usize {
    p.steps
        .iter()
        .filter(|s| s.kernel.source().entry() == e)
        .count()
}

/// Runs `f` on a CUDA platform with MXFP8 tiles.
pub fn with_cuda(f: impl FnOnce(LowerPlatform, &dyn Fn(Plan) -> Box<dyn Run>)) {
    if let Some((cplat, s)) = cuda_env()
        && cplat.mxfp8_tile().is_some()
    {
        f(cplat.into(), &|p| open(p, &s).unwrap());
    }
}
