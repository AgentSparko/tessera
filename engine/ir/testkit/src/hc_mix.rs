//! Hyper-connection down, inject and up-mix matmul chains.

use crate::graphs::push_node;
use serde::Deserialize;
use tessera_graph::DimName::Rows;
use tessera_graph::{
    Act, Composite, DType, Dim, DimExpr, Entry, EntryKind, Graph, NodeId, Op, Output, PathSeg,
    Port, Region, Role, Row, Shape, Stage, TensorType, View, Weight, name_region,
};

/// The part of the chain in the graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HcPart {
    /// Down and inject matmuls with their row stages.
    DownInject,
    /// The up matmul, sigmoid gate and mean of four.
    UpMix,
    /// Down and inject, then up-mix.
    Pre,
}

/// One hyper-connection mix graph.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HcMix {
    pub part: HcPart,
    /// Four times this is the input width.
    pub hidden: u64,
    /// Width of the down matmul.
    pub rank: u64,
    /// Width of the inject matmul. `up_mix` needs zero.
    pub inject: u64,
    /// A leading batch dim. Zero adds none.
    pub batch: u64,
    pub bf16_down: bool,
    pub bf16_hn: bool,
    pub bf16_weights: bool,
    pub max_rows: u64,
    /// Whether the inject chain precedes the down chain.
    #[serde(default)]
    pub inject_first: bool,
}

fn dt(bf16: bool) -> DType {
    if bf16 { DType::Bf16 } else { DType::F32 }
}

/// Graph state while the chain builds.
struct Build {
    g: Graph,
    batch: Vec<DimExpr>,
    ports: Vec<Port>,
}

impl Build {
    fn with(&self, last: u64) -> Vec<DimExpr> {
        let mut dims = self.batch.clone();
        dims.push(last.into());
        dims
    }

    fn push(&mut self, op: Op, args: Vec<NodeId>, dims: Vec<DimExpr>) -> NodeId {
        push_node(&mut self.g, op, args, TensorType::new(dims, DType::F32))
    }

    fn input(&mut self, dims: Vec<DimExpr>, dt: DType) -> NodeId {
        let port = self.ports.len() as u32;
        let ty = TensorType::new(dims, dt);
        self.ports.push(Port {
            role: Role::Tokens,
            ty: ty.clone(),
        });
        push_node(&mut self.g, Op::Input { entry: 0, port }, vec![], ty)
    }

    fn weight(&mut self, dims: [u64; 2], dt: DType) -> NodeId {
        let i = self.g.weights.len() as u32;
        let ty = TensorType::new(dims.map(DimExpr::from).to_vec(), dt);
        self.g.weights.push(Weight {
            path: vec![],
            ty: ty.clone(),
        });
        push_node(&mut self.g, Op::Weight(i), vec![], ty)
    }

    fn stage(&mut self, stage: Stage, arg: NodeId, dims: &[DimExpr]) -> NodeId {
        self.push(Op::Row(Row(vec![stage])), vec![arg], dims.to_vec())
    }

    /// The down output, then its scale node.
    fn down(&mut self, hn: NodeId, w: NodeId, width: u64) -> [NodeId; 2] {
        let dd = self.with(width);
        let dn = self.push(Op::Matmul, vec![hn, w], dd.clone());
        let dn = self.stage(Stage::Scale(0.25), dn, &dd);
        [self.stage(Stage::Act(Act::Silu), dn, &dd), dn]
    }

    /// The inject output, then its first scale node.
    fn inject(&mut self, hn: NodeId, w: NodeId, width: u64) -> [NodeId; 2] {
        let id = self.with(width);
        let inj = self.push(Op::Matmul, vec![hn, w], id.clone());
        let first = self.stage(Stage::Scale(0.25), inj, &id);
        let inj = self.stage(Stage::Act(Act::Sigmoid), first, &id);
        [self.stage(Stage::Scale(2.0), inj, &id), first]
    }

    /// Down and inject outputs of `hn`, in either build order.
    fn down_inject(
        &mut self,
        hn: NodeId,
        w: [NodeId; 2],
        widths: [u64; 2],
        inject_first: bool,
    ) -> [NodeId; 2] {
        let start = NodeId(self.g.nodes.len() as u32);
        let (down, inj) = if inject_first {
            let inj = self.inject(hn, w[1], widths[1]);
            (self.down(hn, w[0], widths[0]), inj)
        } else {
            let down = self.down(hn, w[0], widths[0]);
            (down, self.inject(hn, w[1], widths[1]))
        };
        let ports = [("x", hn), ("down", w[0]), ("inject", w[1])];
        let values = [
            ("down_scale", down[1]),
            ("inject_scale", inj[1]),
            ("inject_gain", inj[0]),
        ];
        let outputs = [("down", down[0]), ("inject", inj[0])];
        self.name(start, "hc_down_inject", &ports, &outputs, &values, &[]);
        [down[0], inj[0]]
    }

    /// Names the nodes since `start` as composite `name`.
    fn name(
        &mut self,
        start: NodeId,
        name: &str,
        ports: &[(&str, NodeId)],
        outputs: &[(&str, NodeId)],
        values: &[(&str, NodeId)],
        taps: &[(&str, NodeId)],
    ) {
        let end = NodeId(self.g.nodes.len() as u32);
        let mut region = Region {
            kind: Composite::Named,
            start,
            end,
            inputs: self.g.reads(start, end),
            outputs: outputs.iter().map(|o| o.1).collect(),
            named: None,
        };
        let outputs: Vec<&str> = outputs.iter().map(|o| o.0).collect();
        name_region(&self.g, &mut region, name, ports, &outputs, values, taps)
            .expect("a well formed composite");
        self.g.regions.push(region);
    }

    /// The mean of four gated up rows.
    fn up_mix(&mut self, down: NodeId, hn: NodeId, w_up: NodeId, hidden: u64) -> NodeId {
        let start = NodeId(self.g.nodes.len() as u32);
        let hd = self.with(4 * hidden);
        let mat = self.push(Op::Matmul, vec![down, w_up], hd.clone());
        let sig = self.stage(Stage::Act(Act::Sigmoid), mat, &hd);
        let mul = self.push(Op::Row(Row(vec![Stage::Mul])), vec![hn, sig], hd);
        let mut split = self.with(4);
        split.push(hidden.into());
        let view = Op::View(View::Reshape(Shape(split.clone())));
        let rsh = self.push(view, vec![mul], split);
        let axis = self.batch.len() as u32;
        let out = self.with(hidden);
        let mix = self.push(Op::Mean(axis), vec![rsh], out);
        let ports = [("down", down), ("up", w_up), ("x", hn)];
        let taps = [
            ("gate", mat),
            ("mix_w", sig),
            ("gated", mul),
            ("streams", rsh),
        ];
        self.name(start, "hc_up_mix", &ports, &[("mix", mix)], &[], &taps);
        mix
    }
}

/// The graph `spec` names.
pub fn hc_mix(spec: &HcMix) -> Graph {
    let mut batch: Vec<DimExpr> = Vec::new();
    if spec.batch > 0 {
        batch.push(spec.batch.into());
    }
    batch.push(Rows.into());
    let mut b = Build {
        g: Graph::new(vec![Dim::bounded(Rows, spec.max_rows)]),
        batch,
        ports: Vec::new(),
    };
    let (k, rank, wt) = (4 * spec.hidden, spec.rank, dt(spec.bf16_weights));
    let outs = match spec.part {
        HcPart::UpMix => {
            assert_eq!(spec.inject, 0, "up_mix has no inject matmul");
            let down = b.input(b.with(rank), dt(spec.bf16_down));
            let hn = b.input(b.with(k), dt(spec.bf16_hn));
            let w_up = b.weight([k, rank], wt);
            vec![b.up_mix(down, hn, w_up, spec.hidden)]
        }
        HcPart::Pre => {
            assert!(!spec.bf16_down, "pre computes its down rows");
            let hn = b.input(b.with(k), dt(spec.bf16_hn));
            let w = [b.weight([rank, k], wt), b.weight([spec.inject, k], wt)];
            let w_up = b.weight([k, rank], wt);
            let [down, inj] = b.down_inject(hn, w, [rank, spec.inject], spec.inject_first);
            vec![b.up_mix(down, hn, w_up, spec.hidden), inj]
        }
        HcPart::DownInject => {
            assert!(
                !spec.bf16_down && spec.batch == 0,
                "down_inject reads one row"
            );
            let hn = b.input(b.with(k), dt(spec.bf16_hn));
            let w = [b.weight([rank, k], wt), b.weight([spec.inject, k], wt)];
            let [down, inj] = b.down_inject(hn, w, [rank, spec.inject], spec.inject_first);
            // The earlier chain's rows go through one more stage.
            match spec.inject_first {
                true => {
                    let id = b.with(spec.inject);
                    vec![down, b.stage(Stage::Act(Act::Relu), inj, &id)]
                }
                false => {
                    let dd = b.with(rank);
                    vec![b.stage(Stage::Scale(1.0), down, &dd), inj]
                }
            }
        }
    };
    let outputs = outs
        .into_iter()
        .map(|node| Output {
            role: Role::Logits,
            node,
        })
        .collect();
    b.g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs: b.ports,
        outputs,
    });
    b.g
}

/// A `DownInject` graph with weights named `down` and `inject`.
pub fn named_down_inject(
    [hidden, rank, inject]: [u64; 3],
    inject_first: bool,
    bf16_hn: bool,
    max_rows: u64,
) -> Graph {
    let mut g = hc_mix(&HcMix {
        part: HcPart::DownInject,
        hidden,
        rank,
        inject,
        batch: 0,
        bf16_down: false,
        bf16_hn,
        bf16_weights: false,
        max_rows,
        inject_first,
    });
    g.weights[0].path = vec![PathSeg::Field("down".into())];
    g.weights[1].path = vec![PathSeg::Field("inject".into())];
    g
}
