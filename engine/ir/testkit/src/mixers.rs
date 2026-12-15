//! Causal convolutions and the delta rule, for rule cases.

use crate::graphs::ragged_delta;
use serde::Deserialize;
use tessera_graph::DimName::{Context, HeadDim, Heads, Hidden, KvHeads, Picks, Rows, Seqs};
use tessera_graph::{DType, Dim, DimExpr, Graph, PathSeg, Shape, TensorType};
use tessera_trace::{Act, EntryKind, Model, Port, Role, Taps, Tensor, Weights};

fn port(role: Role, shape: impl Into<Shape>, dtype: DType) -> Port {
    Port {
        role,
        ty: TensorType::new(shape, dtype),
    }
}

fn floats(shape: impl Into<Shape>) -> Port {
    port(Role::Tokens, shape, DType::F32)
}

/// The work after a ragged convolution.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConvPost {
    Plain,
    /// `(x + y) / sqrt(5)`.
    Skip,
    /// A residual input plus the skip.
    Residual,
    /// The convolution plus the skip.
    Again,
}

/// A ragged causal convolution over kept history.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConvRows {
    pub max_rows: u64,
    pub width: u64,
    pub taps: u64,
    pub dilation: u32,
    /// Each row brings its own taps.
    pub dynamic: bool,
    /// Taps are a weight, not an input.
    pub weight: bool,
    pub post: ConvPost,
}

/// The graph `spec` names.
pub fn conv_rows(spec: &ConvRows) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Seqs, 4),
        Dim::bounded(Rows, spec.max_rows),
        Dim::fixed(Hidden, spec.width),
    ]);
    let rows: DimExpr = Rows.into();
    let mut w_shape = vec![Hidden.into(), spec.taps.into()];
    if spec.dynamic {
        w_shape.insert(0, rows.clone());
    }
    let x_port = floats(vec![rows.clone(), Hidden.into()]);
    let mut ports = vec![x_port.clone()];
    let w = if spec.weight {
        let ty = TensorType::new(w_shape, DType::F32);
        Some(m.weight(&[PathSeg::Field("w".into())], ty))
    } else {
        ports.push(floats(w_shape));
        None
    };
    ports.push(port(Role::Slots, vec![rows.clone()], DType::U32));
    ports.push(port(Role::Positions, vec![rows], DType::U32));
    if spec.post == ConvPost::Residual {
        ports.push(x_port);
    }
    let mut ins = m.entry_many(EntryKind::Step, &ports).into_iter();
    let x = ins.next().expect("x");
    let w = w.unwrap_or_else(|| ins.next().expect("taps"));
    let (slots, positions) = (ins.next().expect("slots"), ins.next().expect("positions"));
    let hist = (spec.taps - 1) * u64::from(spec.dilation);
    let state = TensorType::new(vec![Seqs.into(), hist.into(), Hidden.into()], DType::F32);
    let y = x.conv_rows_dynamic(&w, spec.dilation, &m.kept(state), [&slots, &positions]);
    let skip = || x.add(&y).scale(5f32.sqrt().recip());
    let out = match spec.post {
        ConvPost::Plain => y.clone(),
        ConvPost::Skip => skip(),
        ConvPost::Residual => ins.next().expect("residual").add(&skip()),
        ConvPost::Again => y.add(&skip()),
    };
    m.finish([(Role::Logits, &out)])
}

/// A whole-sequence causal convolution with taps per position.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConvWhole {
    pub seqs: u64,
    pub context: u64,
    pub width: u64,
    pub taps: u64,
    pub dilation: u32,
}

/// The graph `spec` names.
pub fn conv_whole(spec: &ConvWhole) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Seqs, spec.seqs),
        Dim::bounded(Context, spec.context),
        Dim::fixed(Hidden, spec.width),
    ]);
    let lead = || vec![DimExpr::from(Seqs), Context.into(), Hidden.into()];
    let mut taps = lead();
    taps.push(spec.taps.into());
    let [x, w] = m.entry(EntryKind::Forward, [floats(lead()), floats(taps)]);
    m.finish([(Role::Logits, &x.conv_dynamic(&w, spec.dilation))])
}

/// A DFlash2 grouped causal convolution over draft blocks.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DflashConv {
    pub max_picks: u64,
    pub block: u64,
    pub groups: u64,
    pub group_size: u64,
    pub taps: u64,
    /// Which of the two coefficient sides to read.
    pub side: u64,
    /// SiLU before the convolution.
    pub silu: bool,
    /// A bounded `Rows` dim, for knob row ranges.
    #[serde(deserialize_with = "Option::deserialize")]
    pub max_rows: Option<u64>,
}

/// `xg` shifted `tap` rows later in each block, zero filled.
fn shift_causal(x3: &Tensor, xg: &Tensor, tap: u64, block: u64, shape: &[DimExpr]) -> Tensor {
    if tap == 0 {
        return xg.clone();
    }
    if tap >= block {
        return xg.scale(0.0);
    }
    let swap = [0, 2, 1];
    let z = x3.slice(1, 0u64, tap).scale(0.0).permute(&swap);
    let p = x3.slice(1, 0u64, block - tap).permute(&swap);
    z.concat(&p).permute(&swap).reshape(shape.to_vec())
}

/// The graph `spec` names.
pub fn dflash_conv(spec: &DflashConv) -> Graph {
    let DflashConv {
        block: blk,
        groups: grps,
        group_size: gs,
        taps,
        side,
        ..
    } = *spec;
    let mut dims = vec![
        Dim::bounded(Picks, spec.max_picks),
        Dim::fixed(Hidden, grps * gs),
    ];
    if let Some(rows) = spec.max_rows {
        dims.push(Dim::bounded(Rows, rows));
    }
    let m = Model::new(dims);
    let pb: DimExpr = Picks * blk;
    let [x0, base, coeff] = m.entry(
        EntryKind::Forward,
        [
            floats(vec![Picks.into(), blk.into(), Hidden.into()]),
            floats(vec![2u64.into(), taps.into(), Hidden.into()]),
            floats(vec![pb.clone(), 2u64.into(), taps.into(), grps.into()]),
        ],
    );
    let x = x0.reshape(vec![pb.clone(), Hidden.into()]);
    let x = if spec.silu { x.act(Act::Silu) } else { x };
    let delta = coeff
        .slice(1, side, 1u64)
        .reshape(vec![pb.clone(), taps.into(), grps.into()]);
    let x3 = x.reshape(vec![Picks.into(), blk.into(), Hidden.into()]);
    let g4 = [Picks.into(), blk.into(), grps.into(), gs.into()];
    let xg = x.reshape(g4.to_vec());
    let base_s = base.scale(1.0);
    let mut sum: Option<Tensor> = None;
    for k in 0..taps {
        let bk = base_s.slice(0, side, 1u64).slice(1, k, 1u64);
        let bk = bk
            .reshape(vec![1u64.into(), 1u64.into(), grps.into(), gs.into()])
            .expand(0, Picks)
            .expand(1, blk);
        let dk = delta
            .slice(1, k, 1u64)
            .reshape(vec![Picks.into(), blk.into(), grps.into(), 1u64.into()])
            .expand(3, gs);
        let prod = bk.add(&dk).mul(&shift_causal(&x3, &xg, k, blk, &g4));
        sum = Some(match sum {
            Some(prev) => prev.add(&prod),
            None => prod,
        });
    }
    let sum = sum.expect("one tap or more");
    let y = sum.reshape(vec![pb, Hidden.into()]);
    m.finish([(Role::Logits, &y)])
}

/// How the delta rule's decay is shaped.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Decay {
    /// One decay per head.
    Scalar,
    /// One decay per head and key lane, as in KDA.
    Vector,
}

/// The gated delta rule, whole or over ragged rows.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DeltaRule {
    pub seqs: u64,
    pub context: u64,
    /// Ragged step rows. A null builds a whole forward.
    #[serde(deserialize_with = "Option::deserialize")]
    pub max_rows: Option<u64>,
    pub heads: u64,
    pub kv_heads: u64,
    /// Key width.
    pub dk: u64,
    /// Value width.
    pub dv: u64,
    pub decay: Decay,
    /// Taps of a value convolution. Zero has none.
    pub taps: u64,
}

/// The graph `spec` names.
pub fn delta_rule(spec: &DeltaRule) -> Graph {
    let scale = 1.0 / (spec.dk as f32).sqrt();
    let fixed = [
        Dim::fixed(KvHeads, spec.kv_heads),
        Dim::fixed(Heads, spec.heads),
        Dim::fixed(HeadDim, spec.dk),
        Dim::fixed(Hidden, spec.dv),
    ];
    let Some(max_rows) = spec.max_rows else {
        let mut dims = vec![
            Dim::bounded(Seqs, spec.seqs),
            Dim::bounded(Context, spec.context),
        ];
        dims.extend(fixed);
        return whole_delta(spec, Model::new(dims), scale);
    };
    assert_eq!(spec.taps, 0, "ragged values have no taps");
    if spec.decay == Decay::Scalar {
        let sizes = [spec.heads, spec.kv_heads, spec.dk, spec.dv];
        return ragged_delta(spec.seqs, sizes, max_rows);
    }
    let mut dims = vec![Dim::bounded(Seqs, spec.seqs), Dim::bounded(Rows, max_rows)];
    dims.extend(fixed);
    let m = Model::new(dims);
    let ports = [
        floats([Rows, KvHeads, HeadDim]),
        floats([Rows, KvHeads, HeadDim]),
        floats([Rows, Heads, Hidden]),
        floats([Rows, Heads, HeadDim]),
        floats([Rows, Heads]),
        port(Role::Slots, [Rows], DType::U32),
        port(Role::Positions, [Rows], DType::U32),
    ];
    let [q, k, v, decay, rate, slots, pos] = m.entry(EntryKind::Step, ports);
    let kept = m.kept(TensorType::new([Seqs, Heads, HeadDim, Hidden], DType::F32));
    let gates = [&decay, &rate];
    let out = m.delta_rows(scale, &kept, [&q, &k, &v], gates, [&slots, &pos]);
    m.finish([(Role::Logits, &out)])
}

fn whole_delta(spec: &DeltaRule, m: Model, scale: f32) -> Graph {
    let keys = [Seqs, Context, KvHeads, HeadDim];
    let decay: Shape = match spec.decay {
        Decay::Scalar => [Seqs, Context, Heads].into(),
        Decay::Vector => [Seqs, Context, Heads, HeadDim].into(),
    };
    let channels = spec.heads * spec.dv;
    let values: Shape = match spec.taps {
        0 => [Seqs, Context, Heads, Hidden].into(),
        _ => vec![Seqs.into(), Context.into(), channels.into()].into(),
    };
    let ports = [
        floats(keys),
        floats(keys),
        floats(values),
        floats(decay),
        floats([Seqs, Context, Heads]),
    ];
    let [q, k, x, decay, rate] = m.entry(EntryKind::Forward, ports);
    let v = match spec.taps {
        0 => x,
        taps => {
            let mut path = vec![PathSeg::Field("taps".into())];
            let w = Taps::declare(&m, &mut path, &[channels.into(), taps.into()]);
            x.conv(&w).reshape([Seqs, Context, Heads, Hidden])
        }
    };
    let out = m.delta(scale, [&q, &k, &v], [&decay, &rate]);
    m.finish([(Role::Logits, &out)])
}

/// Selective state-space recurrence, whole or over ragged rows.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SsmScan {
    pub seqs: u64,
    pub context: u64,
    /// Ragged step rows. A null builds a whole forward.
    #[serde(deserialize_with = "Option::deserialize")]
    pub max_rows: Option<u64>,
    pub heads: u64,
    pub groups: u64,
    pub state_dim: u64,
    pub head_dim: u64,
}

/// The graph `spec` names.
pub fn ssm_scan(spec: &SsmScan) -> Graph {
    let fixed = [
        Dim::fixed(KvHeads, spec.groups),
        Dim::fixed(Heads, spec.heads),
        Dim::fixed(HeadDim, spec.state_dim),
        Dim::fixed(Hidden, spec.head_dim),
    ];
    if let Some(max_rows) = spec.max_rows {
        let mut dims = vec![Dim::bounded(Seqs, spec.seqs), Dim::bounded(Rows, max_rows)];
        dims.extend(fixed);
        let m = Model::new(dims);
        let ports = [
            floats([Rows, Heads, Hidden]),
            floats([Rows, KvHeads, HeadDim]),
            floats([Rows, KvHeads, HeadDim]),
            floats([Rows, Heads]),
            floats([Rows, Heads]),
            port(Role::Slots, [Rows], DType::U32),
            port(Role::Positions, [Rows], DType::U32),
        ];
        let [x, b, c, decay, dt, slots, pos] = m.entry(EntryKind::Step, ports);
        let kept = m.kept(TensorType::new([Seqs, Heads, HeadDim, Hidden], DType::F32));
        let out = m.ssm_rows(&kept, [&x, &b, &c], [&decay, &dt], [&slots, &pos]);
        return m.finish([(Role::Logits, &out)]);
    }
    let mut dims = vec![
        Dim::bounded(Seqs, spec.seqs),
        Dim::bounded(Context, spec.context),
    ];
    dims.extend(fixed);
    let m = Model::new(dims);
    let ports = [
        floats([Seqs, Context, Heads, Hidden]),
        floats([Seqs, Context, KvHeads, HeadDim]),
        floats([Seqs, Context, KvHeads, HeadDim]),
        floats([Seqs, Context, Heads]),
        floats([Seqs, Context, Heads]),
    ];
    let [x, b, c, decay, dt] = m.entry(EntryKind::Forward, ports);
    let out = m.ssm([&x, &b, &c], [&decay, &dt]);
    m.finish([(Role::Logits, &out)])
}

/// A ragged SSM step over numeric head and state dims.
pub fn ssm_step(seqs: u64, max_rows: u64, [h, g, dk, dv]: [u64; 4]) -> Graph {
    let m = Model::new(vec![Dim::fixed(Seqs, seqs), Dim::bounded(Rows, max_rows)]);
    let rows = |tail: &[u64]| {
        let mut shape: Vec<DimExpr> = vec![Rows.into()];
        for &d in tail {
            shape.push(d.into());
        }
        floats(shape)
    };
    let ports = [
        rows(&[h, dv]),
        rows(&[g, dk]),
        rows(&[g, dk]),
        rows(&[h]),
        rows(&[h]),
        port(Role::Slots, [Rows], DType::U32),
        port(Role::Positions, [Rows], DType::U32),
    ];
    let [x, b, c, decay, dt, slots, pos] = m.entry(EntryKind::Step, ports);
    let kept = m.kept(TensorType::new(
        vec![Seqs.into(), h.into(), dk.into(), dv.into()],
        DType::F32,
    ));
    let out = m.ssm_rows(&kept, [&x, &b, &c], [&decay, &dt], [&slots, &pos]);
    m.finish([(Role::Logits, &out)])
}
