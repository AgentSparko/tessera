//! Shared ReLU^2 MoE graph, shard and device fixtures.

use tessera_graph::DimName::Rows;
use tessera_graph::{
    Act, Composite, DType, Dim, DimExpr, Entry, EntryKind, Graph, NodeId, Numerics, Op, Output,
    Parts, Port, Region, Role, Row, Select, Shape as GShape, Stage, TensorType, View, name_region,
};
use tessera_graph_passes::{MoeShard, shard_mode};
use tessera_lower::form::{BF16_FORM, named};
use tessera_lower::{Cluster, Compute, Device, Knobs, Pins, Plan, Platform, ZoneKind};
use tessera_rule_cases::testing::cuda::{find_step, push_f32_weight, step_entry};
use tessera_testkit::graphs::push_node;

#[derive(Clone, Copy)]
pub struct R2Cfg {
    pub experts: u64,
    pub top_k: u64,
    pub hidden: u64,
    pub ffn: u64,
    pub signs_in: bool,
    pub signs_out: bool,
    pub with_tail: bool,
    pub extra_relu_reader: bool,
    pub softcap: f32,
}

impl R2Cfg {
    pub const fn new(e: u64, tk: u64, h: u64, f: u64, si: bool, so: bool, tail: bool) -> Self {
        Self {
            experts: e,
            top_k: tk,
            hidden: h,
            ffn: f,
            signs_in: si,
            signs_out: so,
            with_tail: tail,
            extra_relu_reader: false,
            softcap: 0.0,
        }
    }
    pub const fn ergo() -> Self {
        Self::new(256, 8, 8192, 4096, true, true, true)
    }
    pub const fn small() -> Self {
        Self::new(8, 2, 256, 256, true, true, true)
    }
}

/// Knobs from `name` pairs under one `rule` prefix.
pub fn r2_knobs(rule: &str, pairs: &[(&str, u64)]) -> Knobs {
    let mut k = Knobs::default();
    for &(name, val) in pairs {
        k.set(&format!("{rule}:{name}"), val).unwrap();
    }
    k
}

pub fn entry_of<'a>(plan: &'a Plan, name: &str) -> &'a str {
    step_entry(find_step(plan, name))
}

fn add_row(g: &mut Graph, st: Stage, args: Vec<NodeId>, ty: TensorType) -> NodeId {
    push_node(g, Op::Row(Row(vec![st])), args, ty)
}

pub fn ergo_moe_graph(c: R2Cfg) -> Graph {
    let r = DimExpr::from(Rows);
    let [ex, tk, h, f] = [c.experts, c.top_k, c.hidden, c.ffn].map(DimExpr::Const);
    let f32t = |d: &[&DimExpr]| {
        TensorType::new(d.iter().map(|&e| e.clone()).collect::<Vec<_>>(), DType::F32)
    };
    let (x_ty, hid_ty, ffn_ty) = (f32t(&[&r, &h]), f32t(&[&r, &tk, &h]), f32t(&[&r, &tk, &f]));
    let ids_ty = TensorType::new(vec![r.clone(), tk.clone()], DType::U32);
    let port = |role, ty| Port { role, ty };
    let mut inputs = vec![
        port(Role::Logits, x_ty.clone()),
        port(Role::Tokens, ids_ty.clone()),
    ];
    let mut g = Graph::new(vec![Dim::bounded(Rows, 4096)]);
    let input = |port| Op::Input { entry: 0, port };
    let mut x = push_node(&mut g, input(0), vec![], x_ty.clone());
    let ids = push_node(&mut g, input(1), vec![], ids_ty);
    if c.signs_in {
        let sg = push_f32_weight(&mut g, &["signs_in"], vec![h.clone()]);
        x = add_row(&mut g, Stage::Mul, vec![x, sg], x_ty);
    }
    let one_ty = f32t(&[&r, &DimExpr::Const(1), &h]);
    let reshape = Op::View(View::Reshape(GShape(one_ty.shape.0.clone())));
    let x_rsh = push_node(&mut g, reshape, vec![x], one_ty);
    let expand = Op::View(View::Expand {
        axis: 1,
        to: tk.clone(),
    });
    let x_exp = push_node(&mut g, expand, vec![x_rsh], hid_ty.clone());
    let gather = Op::Select(Select::Gather);
    let turn =
        |g: &mut Graph, src: NodeId, names: [&[&str]; 3], out_d: &DimExpr, in_d: &DimExpr| {
            let w = push_f32_weight(g, names[0], vec![ex.clone(), out_d.clone(), in_d.clone()]);
            let su = push_f32_weight(g, names[1], vec![ex.clone(), in_d.clone()]);
            let sv = push_f32_weight(g, names[2], vec![ex.clone(), out_d.clone()]);
            let (in_ty, out_ty) = (f32t(&[&r, &tk, in_d]), f32t(&[&r, &tk, out_d]));
            let wp = push_node(
                g,
                gather.clone(),
                vec![w, ids],
                f32t(&[&r, &tk, out_d, in_d]),
            );
            let sup = push_node(g, gather.clone(), vec![su, ids], in_ty.clone());
            let svp = push_node(g, gather.clone(), vec![sv, ids], out_ty.clone());
            let sc = add_row(g, Stage::Mul, vec![src, sup], in_ty.clone());
            let ht = add_row(g, Stage::Hadamard { block: 128 }, vec![sc], in_ty);
            let mm = push_node(g, Op::Matmul, vec![ht, wp], out_ty.clone());
            g.nodes[mm.0 as usize].numerics = Some(Numerics::default());
            let yh = add_row(g, Stage::Hadamard { block: 128 }, vec![mm], out_ty.clone());
            add_row(g, Stage::Mul, vec![yh, svp], out_ty)
        };
    let up_y = turn(&mut g, x_exp, [&["w"], &["su"], &["sv"]], &f, &h);
    let up_y = if c.softcap > 0.0 {
        let (a, th) = (1.0 / c.softcap, Stage::Act(Act::Tanh));
        let sc = add_row(&mut g, Stage::Scale(a), vec![up_y], ffn_ty.clone());
        let y = add_row(&mut g, th, vec![sc], ffn_ty.clone());
        add_row(&mut g, Stage::Scale(c.softcap), vec![y], ffn_ty.clone())
    } else {
        up_y
    };
    let relu = add_row(&mut g, Stage::Act(Act::Relu), vec![up_y], ffn_ty.clone());
    let sq = add_row(&mut g, Stage::Mul, vec![relu, relu], ffn_ty);
    let dn_names: [&[&str]; 3] = [&["w", "down"], &["su", "down"], &["sv", "down"]];
    let mut cur = turn(&mut g, sq, dn_names, &h, &f);
    if c.signs_out {
        let sg = push_f32_weight(&mut g, &["signs_out"], vec![h.clone()]);
        cur = add_row(&mut g, Stage::Mul, vec![cur, sg], hid_ty.clone());
    }
    if c.with_tail {
        let (x_in, gty) = (cur, f32t(&[&r, &tk]));
        let en_w = push_f32_weight(&mut g, &["expert_norm"], vec![ex.clone(), h.clone()]);
        inputs.push(port(Role::Logits, gty.clone()));
        let gates = push_node(&mut g, input(2), vec![], gty);
        let start = NodeId(g.nodes.len() as u32);
        let rms = add_row(&mut g, Stage::Rms { eps: 1e-6 }, vec![x_in], hid_ty.clone());
        g.nodes[rms.0 as usize].numerics = Some(Numerics::default());
        let en = push_node(&mut g, gather.clone(), vec![en_w, ids], hid_ty.clone());
        let normed = add_row(&mut g, Stage::Mul, vec![rms, en], hid_ty);
        cur = push_node(&mut g, Op::Mix(1), vec![normed, gates], f32t(&[&r, &h]));
        g.nodes[cur.0 as usize].numerics = Some(Numerics::default());
        let end = NodeId(g.nodes.len() as u32);
        let (mut r, p) = (
            Region {
                kind: Composite::Named,
                start,
                end,
                inputs: g.reads(start, end),
                outputs: vec![cur],
                named: None,
            },
            [("x", x_in), ("table", en_w), ("ids", ids), ("gates", gates)],
        );
        let n = "rms_gather_mix";
        name_region(&g, &mut r, n, &p, &["mix"], &[("eps", rms)], &[]).unwrap();
        g.regions.push(r);
    }
    let mut outputs = vec![cur];
    if c.extra_relu_reader {
        outputs.push(relu);
    }
    let outputs = outputs.into_iter().map(|node| Output {
        node,
        role: Role::Logits,
    });
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs,
        outputs: outputs.collect(),
    });
    g
}

/// Shards `g` four ways and removes each `AllReduce` node.
pub fn shard4(g: &Graph, mode: MoeShard) -> Graph {
    let mut g = shard_mode(g, &Parts::even(4), &|_, _, _, _| true, mode)
        .unwrap()
        .graph;
    let mut keep = vec![true; g.nodes.len()];
    let mut sub: Vec<NodeId> = (0..g.nodes.len()).map(|i| NodeId(i as u32)).collect();
    for (i, n) in g.nodes.iter().enumerate() {
        if matches!(&n.op, Op::Row(r) if r.0 == [Stage::AllReduce]) {
            keep[i] = false;
            sub[i] = n.args[0];
        }
    }
    assert!(keep.contains(&false), "shard_mode should insert AllReduce");
    let mut remap = vec![NodeId(0); g.nodes.len()];
    let mut nodes = Vec::with_capacity(g.nodes.len());
    for (i, mut n) in g.nodes.into_iter().enumerate() {
        if !keep[i] {
            continue;
        }
        for a in &mut n.args {
            *a = remap[sub[a.0 as usize].0 as usize];
        }
        remap[i] = NodeId(nodes.len() as u32);
        nodes.push(n);
    }
    let map = |id: NodeId| remap[sub[id.0 as usize].0 as usize];
    let pos = |e: NodeId| NodeId(keep[..e.0 as usize].iter().filter(|&&k| k).count() as u32);
    g.entries[0]
        .outputs
        .iter_mut()
        .for_each(|o| o.node = map(o.node));
    for r in &mut g.regions {
        (r.start, r.end) = (pos(r.start), pos(r.end));
        r.inputs
            .iter_mut()
            .chain(&mut r.outputs)
            .for_each(|n| *n = map(*n));
    }
    g.nodes = nodes;
    g
}

/// Device with `w` and `w.down` forms, over `ranks` GPUs.
pub fn r2_device(
    plat: &Platform,
    [up_f, dn_f]: [&str; 2],
    bf16: bool,
    compute: Compute,
    ranks: usize,
    rank: u32,
) -> Device {
    let mut pins = Pins::default()
        .pin("w", named(up_f).unwrap())
        .pin("w.down", named(dn_f).unwrap());
    if bf16 {
        (pins.activations, pins.outputs) = (BF16_FORM, BF16_FORM);
    }
    let dev = Device::default()
        .on(plat.clone())
        .with_compute(compute)
        .pinned(pins);
    if ranks <= 1 {
        return dev;
    }
    dev.zoned(Cluster::mesh(ranks, ZoneKind::Gpu))
        .ranked((0..ranks as u32).collect())
        .as_rank(rank)
}

/// Euclidean norm of a vector.
pub fn l2(v: &[f32]) -> f32 {
    v.iter().map(|x| x * x).sum::<f32>().sqrt()
}

/// Relative L2 distance between `a` and reference `b`.
pub fn rel_l2(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let d: Vec<f32> = a.iter().zip(b).map(|(x, y)| x - y).collect();
    l2(&d) / l2(b)
}
