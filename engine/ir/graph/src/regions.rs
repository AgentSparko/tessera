//! Checks composite regions, and cuts them out of a graph.

use crate::dims::DimExpr;
use crate::infer::{ErrorKind, TypeError};
use crate::node::{
    Act, Attend, Composite, Conv, Delta, DualAttend, Entry, EntryKind, Graph, GroupIndex, Hca,
    Mask, Named, Node, NodeId, Op, Output, Pairs, Place, PoolKv, Port, Qsa, QsaMrope, Region, Role,
    Row, Select, SparseIndex, Ssm, View,
};
use crate::stages::Stage;
use crate::types::DType;

fn inside(r: &Region, id: NodeId) -> bool {
    r.start <= id && id < r.end
}

fn fail(i: usize, msg: String) -> Result<(), TypeError> {
    Err(ErrorKind::Region.err(format!("region {i}: {msg}")))
}

/// Checks each region's range, inputs, outputs and nesting.
pub(crate) fn check(g: &Graph) -> Result<(), TypeError> {
    if g.regions.is_empty() {
        return Ok(());
    }
    let mut last_use = vec![0u32; g.nodes.len()];
    for (idx, n) in g.nodes.iter().enumerate() {
        for &a in &n.args {
            if let Some(slot) = last_use.get_mut(a.0 as usize) {
                *slot = (*slot).max(idx as u32);
            }
        }
    }
    for o in g.entries.iter().flat_map(|e| &e.outputs) {
        if !matches!(o.role, Role::Calib(_))
            && let Some(slot) = last_use.get_mut(o.node.0 as usize)
        {
            *slot = u32::MAX;
        }
    }
    let mut reads = Vec::new();
    for (i, r) in g.regions.iter().enumerate() {
        if r.start >= r.end || r.end.0 as usize > g.nodes.len() {
            return fail(i, format!("bad range {}..{}", r.start.0, r.end.0));
        }
        reads.clear();
        for n in &g.nodes[r.start.0 as usize..r.end.0 as usize] {
            for &a in &n.args {
                if a < r.start && !reads.contains(&a) {
                    reads.push(a);
                }
            }
        }
        if r.inputs != reads {
            return fail(i, format!("inputs {:?} differ from its reads", r.inputs));
        }
        if r.outputs.is_empty() || !r.outputs.iter().all(|&o| inside(r, o)) {
            return fail(i, format!("outputs {:?} must be inside it", r.outputs));
        }
        if let Err(msg) = check_named(r) {
            return fail(i, msg);
        }
        for u in r.start.0..r.end.0 {
            if last_use[u as usize] >= r.end.0 && !r.outputs.contains(&NodeId(u)) {
                return fail(i, format!("node {u} leaks out"));
            }
        }
    }
    check_nesting(&g.regions)
}

/// A named kind has one name per input and output.
fn check_named(r: &Region) -> Result<(), String> {
    let Some(named) = &r.named else {
        return match r.kind {
            Composite::Named => Err("a named kind needs a name".into()),
            _ => Ok(()),
        };
    };
    if r.kind != Composite::Named {
        return Err(format!("a name needs kind `Named`, found {:?}", r.kind));
    }
    if named.inputs.len() != r.inputs.len() || named.outputs.len() != r.outputs.len() {
        return Err(format!("`{}` must name each port once", named.name));
    }
    Ok(())
}

/// The inside node that `p` points at.
fn place_node(g: &Graph, r: &Region, p: &Place) -> Option<NodeId> {
    let mut id = *r.outputs.get(p.output as usize)?;
    for &arg in &p.path {
        id = *g.node(id).args.get(arg as usize)?;
    }
    inside(r, id).then_some(id)
}

/// Extends `path` from `id` to `at` through inside arguments.
fn steps_to(
    g: &Graph,
    r: &Region,
    id: NodeId,
    at: NodeId,
    walk: &mut (Vec<u32>, Vec<bool>),
) -> bool {
    if id == at {
        return true;
    }
    let seen = &mut walk.1[(id.0 - r.start.0) as usize];
    if std::mem::replace(seen, true) {
        return false;
    }
    for (arg, &next) in g.node(id).args.iter().enumerate() {
        if !inside(r, next) {
            continue;
        }
        walk.0.push(arg as u32);
        if steps_to(g, r, next, at, walk) {
            return true;
        }
        walk.0.pop();
    }
    false
}

/// The first place of `at`: outputs in order, then arguments.
fn place_of(g: &Graph, r: &Region, name: &str, at: NodeId) -> Option<Place> {
    for (output, &start) in r.outputs.iter().enumerate() {
        let mut walk = (Vec::new(), vec![false; (r.end.0 - r.start.0) as usize]);
        if steps_to(g, r, start, at, &mut walk) {
            return Some(Place {
                name: name.to_string(),
                output: output as u32,
                path: walk.0,
            });
        }
    }
    None
}

/// The inside node that tap `name` of `r` names.
pub fn tap(g: &Graph, r: &Region, name: &str) -> Result<NodeId, String> {
    let named = r.named.as_ref().ok_or("the region has no name")?;
    let lost = |why: &str| format!("composite `{}`: tap `{name}` {why}", named.name);
    let p = named.taps.iter().find(|p| p.name == name);
    let p = p.ok_or_else(|| lost("is undeclared"))?;
    place_node(g, r, p).ok_or_else(|| lost("points outside the composite"))
}

/// A named value, read from its node.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Number {
    Float(f32),
    Count(u64),
}

impl Number {
    pub fn float(self) -> Option<f32> {
        match self {
            Number::Float(value) => Some(value),
            Number::Count(_) => None,
        }
    }

    pub fn count(self) -> Option<u64> {
        match self {
            Number::Count(count) => Some(count),
            Number::Float(_) => None,
        }
    }
}

/// Reads value `name` of `r` from its node.
pub fn value(g: &Graph, r: &Region, name: &str) -> Result<Number, String> {
    let named = r.named.as_ref().ok_or("the region has no name")?;
    let lost = |why: &str| format!("composite `{}`: value `{name}` {why}", named.name);
    let v = named.values.iter().find(|v| v.name == name);
    let v = v.ok_or_else(|| lost("is undeclared"))?;
    let id = place_node(g, r, v).ok_or_else(|| lost("points outside the composite"))?;
    match &g.node(id).op {
        Op::Row(Row(stages)) => match stages[..] {
            [Stage::Scale(by)] => Ok(Number::Float(by)),
            [Stage::Rms { eps } | Stage::RmsNorm { eps }] => Ok(Number::Float(eps)),
            _ => Err(lost("points at a node without one constant")),
        },
        Op::Conv(c) => Ok(Number::Count(c.dilation.into())),
        Op::Select(Select::TopK {
            k: DimExpr::Const(k),
        }) => Ok(Number::Count(*k)),
        _ => Err(lost("points at a node without one constant")),
    }
}

/// Names region `r` of `g`. Each mark gives a node.
pub fn name_region(
    g: &Graph,
    r: &mut Region,
    name: &str,
    ports: &[(&str, NodeId)],
    outputs: &[&str],
    values: &[(&str, NodeId)],
    taps: &[(&str, NodeId)],
) -> Result<(), String> {
    if ports.len() != r.inputs.len() {
        return Err(format!("`{name}` must name each value it reads"));
    }
    let mut inputs = Vec::with_capacity(ports.len());
    for id in &r.inputs {
        let port = ports.iter().find(|(_, p)| p == id);
        let port = port.ok_or_else(|| format!("`{name}` reads node {} unnamed", id.0))?;
        inputs.push(port.0.to_string());
    }
    let mut placed = [Vec::new(), Vec::new()];
    for (kind, marks, found) in [("value", values, 0), ("tap", taps, 1)] {
        for (mark, at) in marks {
            let place = place_of(g, r, mark, *at);
            let lost = || format!("`{name}`: {kind} `{mark}` is outside every output's arguments");
            placed[found].push(place.ok_or_else(lost)?);
        }
    }
    let [found, taps] = placed;
    (r.kind, r.named) = (
        Composite::Named,
        Some(Named {
            name: name.into(),
            inputs,
            outputs: outputs.iter().map(|o| o.to_string()).collect(),
            values: found,
            taps,
            body: 0,
        }),
    );
    for (value_name, _) in values {
        value(g, r, value_name)?;
    }
    let body = body_hash(g, r);
    r.named.as_mut().expect("just named").body = body;
    Ok(())
}

/// FNV-1a over bytes this file lays out.
struct Fnv(u64);

impl Fnv {
    fn write(&mut self, bytes: &[u8]) {
        for b in bytes {
            self.0 = (self.0 ^ u64::from(*b)).wrapping_mul(0x0100_0000_01b3);
        }
    }

    fn u32(&mut self, n: u32) {
        self.write(&n.to_le_bytes());
    }

    fn u64(&mut self, n: u64) {
        self.write(&n.to_le_bytes());
    }

    fn flag(&mut self, on: bool) {
        self.write(&[u8::from(on)]);
    }

    /// A name, as its length then its bytes.
    fn tag(&mut self, name: &str) {
        self.u64(name.len() as u64);
        self.write(name.as_bytes());
    }
}

/// Hashes what fixes a formula. Counts and ids stay out.
trait Keyed {
    fn key(&self, h: &mut Fnv);
}

impl Keyed for bool {
    fn key(&self, h: &mut Fnv) {
        h.flag(*self);
    }
}

impl Keyed for f32 {
    fn key(&self, _: &mut Fnv) {}
}

impl<T: Keyed> Keyed for Option<T> {
    fn key(&self, h: &mut Fnv) {
        h.flag(self.is_some());
        if let Some(inner) = self {
            inner.key(h);
        }
    }
}

/// Tags an enum of plain variants by name.
macro_rules! key_tags {
    ($ty:ident { $($variant:ident),* }) => {
        impl Keyed for $ty {
            fn key(&self, h: &mut Fnv) {
                h.tag(match self {$($ty::$variant => stringify!($variant),)*});
            }
        }
    };
}

key_tags!(Act {
    Gelu,
    GeluTanh,
    Silu,
    Sigmoid,
    Relu,
    Softplus,
    Exp,
    Tanh,
    SignedSqrt
});
key_tags!(DType {
    F32,
    Bf16,
    F16,
    Fp8,
    I32,
    U32,
    U8,
    Bool
});
key_tags!(Pairs { Adjacent, Halves });

/// Keys the first fields. `kept` fields count as set.
macro_rules! key_fields {
    ($ty:ident { $($f:ident),* } counts { $($c:ident),* } kept { $($k:ident),* }) => {
        impl Keyed for $ty {
            fn key(&self, h: &mut Fnv) {
                let $ty { $($f,)* $($c: _,)* $($k,)* } = self;
                $($f.key(h);)*
                $(h.flag($k.is_some());)*
            }
        }
    };
}

key_fields!(Attend { mask, scale, picked, ragged, sinks, rel_bias, tree, slot_bias } counts {} kept {});
key_fields!(Conv { tree } counts { dilation } kept { state });
key_fields!(Delta { scale, tree } counts { householder } kept { state });
key_fields!(Ssm {} counts {} kept { state });
key_fields!(GroupIndex { theta, eps, tree } counts { ratio, rope, group_topk, candidate_topk } kept { raw_state, group_cache });
key_fields!(Hca { scale, eps } counts { ratio, window, rope } kept { state });
key_fields!(PoolKv { eps } counts { ratio } kept { state });
key_fields!(SparseIndex { has_cand, ragged } counts { ratio, topk, cand_topk, block_size, cand_off } kept {});
key_fields!(DualAttend { scale, ragged } counts { window, ratio, topk } kept {});
key_fields!(Qsa { theta, eps, ragged, mrope } counts { compress, budget, rotary } kept { block_cache });
key_fields!(QsaMrope { interleaved } counts { sections } kept {});

/// A stage field. Integers there are counts.
trait StageField {
    fn field(&self, h: &mut Fnv);
}

macro_rules! stage_fields {
    (counts { $($c:ty),* } keyed { $($k:ty),* }) => {
        $(impl StageField for $c {
            fn field(&self, _: &mut Fnv) {}
        })*
        $(impl StageField for $k {
            fn field(&self, h: &mut Fnv) {
                self.key(h);
            }
        })*
    };
}

stage_fields!(counts { u32, [u32; 3] } keyed { f32, bool, Act, Pairs });

impl StageField for Option<u32> {
    fn field(&self, h: &mut Fnv) {
        h.flag(self.is_some());
    }
}

macro_rules! key_stages {
    ($(
        $(#[$m:meta])*
        $name:ident
        $(($tb:ident: $tty:ty = $ts:expr))?
        $({$($(#[$fm:meta])* $f:ident: $fty:ty = $fs:expr),* $(,)?})?
        $(as $method:ident)?
        => $lower:tt {$($col:tt)*}
    )*) => {
        impl Stage {
            /// The variant's name, whatever its position.
            pub(crate) fn tag(&self) -> &'static str {
                match self {$(Stage::$name { .. } => stringify!($name),)*}
            }
        }

        impl Keyed for Stage {
            fn key(&self, h: &mut Fnv) {
                h.tag(self.tag());
                match self {$(
                    Stage::$name $(($tb))? $({$($f),*})? => {
                        $($tb.field(h);)?
                        $($($f.field(h);)*)?
                    }
                )*}
            }
        }
    };
}

crate::stages!(key_stages);

impl Keyed for Mask {
    fn key(&self, h: &mut Fnv) {
        match self {
            Mask::Causal => h.tag("Causal"),
            Mask::Bidirectional => h.tag("Bidirectional"),
            // The distance is a count.
            Mask::Within(_) => h.tag("Within"),
            Mask::Back(_) => h.tag("Back"),
            Mask::Packed { causal } => {
                h.tag("Packed");
                causal.key(h);
            }
        }
    }
}

impl Keyed for Select {
    fn key(&self, h: &mut Fnv) {
        match self {
            Select::Gather => h.tag("Gather"),
            Select::Take => h.tag("Take"),
            Select::TopK { k: _ } => h.tag("TopK"),
            Select::Balance {
                experts: _,
                extra: _,
            } => h.tag("Balance"),
        }
    }
}

impl Keyed for View {
    fn key(&self, h: &mut Fnv) {
        match self {
            View::Reshape(_) => h.tag("Reshape"),
            View::Slice {
                axis,
                start: _,
                len: _,
            } => {
                h.tag("Slice");
                h.u32(*axis);
            }
            View::Permute(order) => {
                h.tag("Permute");
                h.u64(order.len() as u64);
                order.iter().for_each(|axis| h.u32(*axis));
            }
            View::Expand { axis, to: _ } => {
                h.tag("Expand");
                h.u32(*axis);
            }
            View::Concat => h.tag("Concat"),
        }
    }
}

impl Keyed for Op {
    fn key(&self, h: &mut Fnv) {
        h.tag(self.tag());
        match self {
            // Ports, weights and kept rows are ids.
            Op::Input { .. }
            | Op::Weight(_)
            | Op::Append(_)
            | Op::CacheComp(_)
            | Op::Compact(_)
            | Op::Matmul => {}
            Op::Attend(a) => a.key(h),
            Op::Delta(d) => d.key(h),
            Op::Ssm(s) => s.key(h),
            Op::Qsa(q) => q.key(h),
            Op::Conv(c) => c.key(h),
            Op::GroupIndex(g) => g.key(h),
            Op::Hca(a) => a.key(h),
            Op::PoolKv(p) => p.key(h),
            Op::SparseIndex(s) => s.key(h),
            Op::DualAttend(d) => d.key(h),
            Op::Mask(m) => m.key(h),
            Op::Row(Row(stages)) => stages.iter().for_each(|s| s.key(h)),
            Op::Select(s) => s.key(h),
            Op::View(v) => v.key(h),
            Op::Cast(to) => to.key(h),
            Op::Mean(axis) | Op::Max(axis) | Op::Mix(axis) => h.u32(*axis),
        }
    }
}

/// Hashes op kinds, wiring, ports and value places of `r`.
pub fn body_hash(g: &Graph, r: &Region) -> u64 {
    const SEED: u64 = 0xcbf2_9ce4_8422_2325;
    let named = r.named.as_ref().expect("a named region");
    let mut hashes = vec![0u64; (r.end.0 - r.start.0) as usize];
    for i in r.start.0..r.end.0 {
        let node = g.node(NodeId(i));
        let mut h = Fnv(SEED);
        node.op.key(&mut h);
        for a in &node.args {
            match r.inputs.iter().position(|p| p == a) {
                Some(port) => {
                    h.write(&[0]);
                    h.tag(&named.inputs[port]);
                }
                None => {
                    h.write(&[1]);
                    h.u64(hashes[(a.0 - r.start.0) as usize]);
                }
            }
        }
        for (kind, places) in [(2, &named.values), (3, &named.taps)] {
            for p in places {
                if place_node(g, r, p) == Some(NodeId(i)) {
                    h.write(&[kind]);
                    h.tag(&p.name);
                }
            }
        }
        hashes[(i - r.start.0) as usize] = h.0;
    }
    let mut all = Fnv(SEED);
    for (name, o) in named.outputs.iter().zip(&r.outputs) {
        all.tag(name);
        all.u64(hashes[(o.0 - r.start.0) as usize]);
    }
    all.0
}

fn check_nesting(regions: &[Region]) -> Result<(), TypeError> {
    use std::cmp::Reverse;
    if regions.len() < 2 {
        return Ok(());
    }
    let mut order: Vec<usize> = (0..regions.len()).collect();
    order.sort_unstable_by_key(|&i| (regions[i].start, Reverse(regions[i].end), i));
    let mut stack: Vec<usize> = Vec::new();
    for &i in &order {
        let r = &regions[i];
        while let Some(&top) = stack.last() {
            if regions[top].end <= r.start {
                stack.pop();
            } else {
                break;
            }
        }
        if let Some(&p) = stack.last() {
            let o = &regions[p];
            let same = o.start == r.start && o.end == r.end;
            if r.end > o.end || same {
                let (hi, lo) = (i.max(p), i.min(p));
                return fail(hi, format!("overlaps region {lo} without nesting"));
            }
        }
        stack.push(i);
    }
    Ok(())
}

/// A graph of `nodes` alone. Their reads become its inputs.
pub fn cut(g: &Graph, nodes: &[NodeId]) -> Graph {
    let last = *nodes.last().expect("nodes to cut");
    carve(g, nodes, &[last], false)
}

/// Region `r` alone, with its weights, roles and inner regions.
pub fn cut_region(g: &Graph, r: &Region) -> Graph {
    let nodes: Vec<NodeId> = (r.start.0..r.end.0).map(NodeId).collect();
    carve(g, &nodes, &r.outputs, true)
}

const UNSET: u32 = u32::MAX;
const IN_CUT: u32 = u32::MAX - 1;

/// Maps original node ids into the carved graph.
enum Map<'a> {
    Small {
        reads: &'a [NodeId],
        nodes: &'a [NodeId],
    },
    Dense {
        slots: Vec<u32>,
        base: u32,
    },
}

impl Map<'_> {
    fn moved(&self, old: &NodeId) -> NodeId {
        let at = match self {
            Map::Small { reads, nodes } => reads
                .iter()
                .position(|r| r == old)
                .or_else(|| Some(reads.len() + nodes.iter().position(|n| n == old)?)),
            Map::Dense { slots, .. } => slots
                .get(old.0 as usize)
                .copied()
                .filter(|&v| v != UNSET)
                .map(|v| v as usize),
        };
        NodeId(at.expect("an input or a cut node") as u32)
    }

    fn in_cut(&self, id: &NodeId) -> bool {
        match self {
            Map::Small { nodes, .. } => nodes.contains(id),
            Map::Dense { slots, base } => slots
                .get(id.0 as usize)
                .copied()
                .is_some_and(|v| v != UNSET && v >= *base),
        }
    }
}

/// `nodes` as a graph. `keep` keeps weights, roles and regions.
fn carve(g: &Graph, nodes: &[NodeId], outputs: &[NodeId], keep: bool) -> Graph {
    let mut out = Graph::new(g.dims.clone());
    out.kept.clone_from(&g.kept);
    let mut reads: Vec<NodeId> = Vec::new();
    let dense = nodes.len() > 16;
    let mut slots = if dense {
        let mut s = vec![UNSET; g.nodes.len()];
        for &n in nodes {
            s[n.0 as usize] = IN_CUT;
        }
        s
    } else {
        Vec::new()
    };
    for n in nodes {
        for a in &g.node(*n).args {
            if dense {
                let slot = &mut slots[a.0 as usize];
                if *slot == UNSET {
                    *slot = reads.len() as u32;
                    reads.push(*a);
                }
            } else if !nodes.contains(a) && !reads.contains(a) {
                reads.push(*a);
            }
        }
    }
    let map = if dense {
        let base = reads.len() as u32;
        for (i, &n) in nodes.iter().enumerate() {
            let slot = &mut slots[n.0 as usize];
            if *slot == IN_CUT {
                *slot = base + i as u32;
            }
        }
        Map::Dense { slots, base }
    } else {
        Map::Small {
            reads: &reads,
            nodes,
        }
    };
    out.nodes.reserve(reads.len() + nodes.len());
    let mut inputs: Vec<Port> = Vec::new();
    for id in &reads {
        let node = g.node(*id);
        let op = match node.op {
            Op::Weight(w) if keep => {
                out.weights.push(g.weights[w as usize].clone());
                Op::Weight(out.weights.len() as u32 - 1)
            }
            _ => {
                let role = match node.op {
                    Op::Input { entry, port } if keep => {
                        g.entries[entry as usize].inputs[port as usize].role
                    }
                    _ => Role::Tokens,
                };
                inputs.push(Port {
                    role,
                    ty: node.ty.clone(),
                });
                Op::Input {
                    entry: 0,
                    port: inputs.len() as u32 - 1,
                }
            }
        };
        out.nodes.push(Node {
            op,
            args: Vec::new(),
            ty: node.ty.clone(),
            numerics: None,
        });
    }
    // Where each old node now sits.
    let moved = |old: &NodeId| map.moved(old);
    for id in nodes {
        let mut node = g.node(*id).clone();
        for arg in &mut node.args {
            *arg = moved(arg);
        }
        out.nodes.push(node);
    }
    let (first, last) = (nodes[0], nodes[nodes.len() - 1]);
    for r in &g.regions {
        if !keep || r.start < first || r.end.0 > last.0 + 1 {
            continue;
        }
        out.regions.push(Region {
            kind: r.kind,
            start: moved(&r.start),
            end: NodeId(moved(&NodeId(r.end.0 - 1)).0 + 1),
            inputs: r.inputs.iter().map(moved).collect(),
            outputs: r.outputs.iter().map(moved).collect(),
            named: r.named.clone(),
        });
    }
    let mut out_list: Vec<Output> = outputs
        .iter()
        .map(|o| Output {
            role: Role::Logits,
            node: moved(o),
        })
        .collect();
    if keep && let Some(entry) = g.entries.first() {
        for o in &entry.outputs {
            if matches!(o.role, Role::Calib(_)) && map.in_cut(&o.node) {
                out_list.push(Output {
                    role: o.role,
                    node: moved(&o.node),
                });
            }
        }
    }
    out.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs,
        outputs: out_list,
    });
    out
}
