//! Shared MoE graph builders and parity helpers for DS4.1 tests.

use tessera_graph::DimName::Rows;
use tessera_graph::{
    Act, DType, Graph, NodeId, Op, PathSeg, Port, Role, Row, Select, Stage, TensorType,
    Weight as GWeight,
};
use tessera_interp::{Tensor, run};
use tessera_lower::Weight;
use tessera_lower::form::{BF16_FORM, Load};
use tessera_run::Run;
use tessera_testkit::graphs::{picked_ffn, push_node};
use tessera_testkit::{Noise, cosine_f32};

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

pub fn moe_down_graph(max_rows: u64, [ex, tk, hid, ffn]: [u64; 4], lim: f32) -> Graph {
    let mut g = if lim > 0.0 {
        clamped_ffn(max_rows, [ex, tk, hid, ffn], lim)
    } else {
        picked_ffn(max_rows, [ex, tk, hid, ffn], true, false)
    };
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

pub fn pack_wt(form: &'static dyn Load, shape: Vec<usize>, rng: &mut Noise) -> (Tensor, Weight) {
    let raw: Vec<f32> = (0..shape.iter().product())
        .map(|_| rng.draw() * 0.25)
        .collect();
    let bytes = form.pack(&raw);
    let t = Tensor::f32(shape, form.unpack_all(&bytes));
    (t, Weight::Packed(form, bytes))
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
    mut exe: Box<dyn Run>,
    mx4: &'static dyn Load,
    rng: &mut Noise,
    c: MoeParity,
    label: &str,
) {
    let [rows, ex, tk, hid, ffn] = c.dims;
    let (wg_r, wg) = pack_wt(mx4, vec![ex, ffn, hid], rng);
    let (wu_r, wu) = pack_wt(mx4, vec![ex, ffn, hid], rng);
    let (wd_r, wd) = pack_wt(mx4, vec![ex, hid, ffn], rng);
    let xr: Vec<f32> = (0..rows * hid).map(|_| rng.draw() * 0.5).collect();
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
            .map(|i| 0.1 + 0.05 * (i % 5) as f32)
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
    for (i, w) in [&wg, &wu, &wd].into_iter().enumerate() {
        exe.load_weight(i as u32, w).unwrap();
    }
    let views: Vec<_> = ins.iter().map(Tensor::view).collect();
    let got = exe.run(&views).unwrap().remove(0);
    let cos = cosine_f32(got.floats().unwrap(), want[0].floats().unwrap());
    assert!(cos > c.min_cos, "{label} cos={cos}");
}
