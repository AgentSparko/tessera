//! Pieces every token model's program uses.

use crate::keys::{At, Keys};
use std::cell::RefCell;
use tessera_trace::DimName::*;
use tessera_trace::hf::{FFN, HEAD_DIM, HEADS, HIDDEN, LAYERS, VOCAB};
use tessera_trace::{
    Act, CalibTap, Composite, DType, Dim, DimExpr, DimName, Embed, EntryKind, FEW, Graph, Linear,
    Linears, Model, Norm, Pairs, PathSeg, Port, Role, Shape, Tensor, TensorType, Vector, Weights,
    mask_port,
};

/// A head's width outside its rotary part.
pub const NOPE: DimName = DimName::named("Nope");
/// A head's rotary width.
pub const ROPE: DimName = DimName::named("Rope");

/// A matrix a row multiplies into, however it is stored.
pub trait Dense: Weights {
    fn apply(&self, x: &Tensor) -> Tensor;
}

impl Dense for Linear {
    fn apply(&self, x: &Tensor) -> Tensor {
        x.matmul(self)
    }
}

/// A normed row times its sigmoid gate.
const NORM_SIGMOID_GATE: &str = "norm_sigmoid_gate";
/// A normed row times its SiLU gate.
const NORM_SILU_GATE: &str = "norm_silu_gate";

/// How a model traces `norm_gate`.
pub struct NormGate<'a> {
    pub norm: &'a Norm,
    pub eps: f32,
    pub act: Act,
    /// The gate is traced before the norm.
    pub gate_first: bool,
}

/// The RMS norm of `x` times the activated `z`.
pub fn norm_gate(m: &Model, by: &NormGate, x: &Tensor, z: &Tensor, shape: Vec<DimExpr>) -> Tensor {
    let body = || {
        let z = z.reshape(shape);
        let early = by.gate_first.then(|| z.act(by.act));
        let normed = x.rms_norm(by.norm, by.eps);
        let gate = early.unwrap_or_else(|| z.act(by.act));
        let taps = vec![("norm", normed.clone()), ("gate", gate.clone())];
        ([normed.mul(&gate)], vec![("eps", normed)], taps)
    };
    let name = match by.act {
        Act::Sigmoid => NORM_SIGMOID_GATE,
        Act::Silu => NORM_SILU_GATE,
        _ => return body().0.into_iter().next().expect("one output"),
    };
    let ports = [("x", x), ("w", by.norm.stored()), ("z", z)];
    let [y] = m.tapped(name, &ports, ["y"], body);
    y
}

/// exlr8 rotates in blocks of this many channels.
pub const ROTATION: u32 = 128;

/// A matrix between two rotations.
pub struct Rotated {
    pub w: Linear,
    pub suh: Vector,
    pub svh: Vector,
}

impl Weights for Rotated {
    fn declare(m: &Model, path: &mut Vec<PathSeg>, shape: &[DimExpr]) -> Self {
        Self {
            w: part(m, path, "w", shape),
            suh: part(m, path, "suh", &shape[..1]),
            svh: part(m, path, "svh", &shape[1..]),
        }
    }
}

/// Concatenates `lead` axes with `tail`.
pub fn cat<const N: usize>(lead: &[DimExpr], tail: [DimExpr; N]) -> Vec<DimExpr> {
    lead.iter().cloned().chain(tail).collect()
}

/// `n` items at `name` and each index under `path`.
pub fn each_part<T>(
    path: &mut Vec<PathSeg>,
    name: &str,
    n: usize,
    mut make: impl FnMut(&mut Vec<PathSeg>) -> T,
) -> Vec<T> {
    let mut items = Vec::with_capacity(n);
    for i in 0..n {
        path.push(PathSeg::Field(name.into()));
        path.push(PathSeg::Index(i as u32));
        items.push(make(path));
        path.truncate(path.len() - 2);
    }
    items
}

/// `n` items of `T` under `path`, each declared with `shape`.
pub fn declare_parts<T: Weights>(
    m: &Model,
    path: &mut Vec<PathSeg>,
    name: &str,
    n: usize,
    shape: &[DimExpr],
) -> Vec<T> {
    each_part(path, name, n, |p| T::declare(m, p, shape))
}

/// Field `name` under `path`, declared with `shape`.
pub fn part<T: Weights>(m: &Model, path: &mut Vec<PathSeg>, name: &str, shape: &[DimExpr]) -> T {
    path.push(PathSeg::Field(name.into()));
    let value = T::declare(m, path, shape);
    path.pop();
    value
}

impl Dense for Rotated {
    fn apply(&self, x: &Tensor) -> Tensor {
        let turned = x.mul_vector(&self.suh).hadamard(ROTATION).matmul(&self.w);
        turned.hadamard(ROTATION).mul_vector(&self.svh)
    }
}

/// Rotated matrix whose input is already Hadamard-rotated.
pub struct PreRotated(Rotated);

impl Weights for PreRotated {
    fn declare(m: &Model, path: &mut Vec<PathSeg>, shape: &[DimExpr]) -> Self {
        Self(Rotated::declare(m, path, shape))
    }
}

impl Dense for PreRotated {
    fn apply(&self, x: &Tensor) -> Tensor {
        x.mul_vector(&self.0.suh)
            .matmul(&self.0.w)
            .hadamard(ROTATION)
            .mul_vector(&self.0.svh)
    }
}

/// Which projection a head transform is applied to.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Side {
    Query,
    Key,
    Value,
}

impl Side {
    /// The query's or the key's entry. Values have none.
    pub fn of<T>(self, [q, k]: [T; 2]) -> Option<T> {
        match self {
            Side::Query => Some(q),
            Side::Key => Some(k),
            Side::Value => None,
        }
    }
}

/// One attention block's head shape and output projection.
pub struct Attend<'a, D: Dense> {
    o: &'a D,
    /// Axes before the heads: `[Seqs, Context]`, or `[Rows]`.
    lead: Vec<DimExpr>,
    heads: DimExpr,
    kv_heads: DimExpr,
    /// A value's width. Keys match unless split by hand.
    head_dim: DimExpr,
    /// Positions, theta, pairing and pairs turned, if rotating.
    rope: Option<(&'a Tensor, f32, Pairs, Option<u32>)>,
    /// Host cos and sin rows and width, replacing `theta`.
    tables: Option<(&'a [Tensor; 2], DimExpr)>,
}

impl<'a, D: Dense> Attend<'a, D> {
    /// Projection `o` over `lead`, with `[heads, kv_heads, head_dim]`.
    pub fn new(o: &'a D, lead: Vec<DimExpr>, shape: [DimExpr; 3]) -> Self {
        let [heads, kv_heads, head_dim] = shape;
        Self {
            o,
            lead,
            heads,
            kv_heads,
            head_dim,
            rope: None,
            tables: None,
        }
    }

    /// Rotates by `lead ++ [half]` cos and sin rows, when given.
    pub fn by_tables(mut self, tables: Option<&'a [Tensor; 2]>, half: DimExpr) -> Self {
        self.tables = tables.map(|t| (t, half));
        self
    }

    /// Queries and keys rotate after their `turn`.
    pub fn rotary(mut self, positions: &'a Tensor, theta: f32, pairs: Pairs) -> Self {
        self.rope = Some((positions, theta, pairs, None));
        self
    }

    /// Rotates the first `turned` pairs, when given.
    pub fn turning(mut self, turned: Option<u32>) -> Self {
        if let Some(rope) = &mut self.rope {
            rope.3 = turned;
        }
        self
    }

    /// Heads `t`, rotated as `rotary` and `turning` set.
    pub fn rotate(&self, t: Tensor) -> Tensor {
        let Some((positions, theta, pairs, turned)) = self.rope else {
            return t;
        };
        if let Some(([cos, sin], half)) = &self.tables {
            assert!(turned.is_none(), "host rotary tables turn every pair");
            let half = half.clone();
            return crate::rope_scale::rope_by_table(&t, [cos, sin], &self.lead, (half, pairs));
        }
        match turned {
            Some(n) => t.rope_part(positions, theta, pairs, n),
            None => t.rope(positions, theta, pairs),
        }
    }

    /// `lead`, then `rest`.
    fn shape(&self, rest: impl IntoIterator<Item = DimExpr>) -> Vec<DimExpr> {
        self.lead.iter().cloned().chain(rest).collect()
    }

    /// `t` as `heads` of `width` each, over `lead`.
    pub fn split(&self, t: Tensor, heads: impl Into<DimExpr>, width: impl Into<DimExpr>) -> Tensor {
        t.reshape(self.shape([heads.into(), width.into()]))
    }

    /// `proj` as `side`'s heads, `turn`ed, then rotated.
    fn finish_side(
        &self,
        proj: Tensor,
        side: Side,
        turn: impl Fn(Tensor, Side) -> Tensor,
    ) -> Tensor {
        let heads = match side {
            Side::Query => self.heads.clone(),
            Side::Key | Side::Value => self.kv_heads.clone(),
        };
        let t = turn(self.split(proj, heads, self.head_dim.clone()), side);
        match side {
            Side::Query | Side::Key => self.rotate(t),
            Side::Value => t,
        }
    }

    /// `h` through `w` as `side`'s heads, `turn`ed, then rotated.
    pub fn side(
        &self,
        w: &D,
        h: &Tensor,
        side: Side,
        turn: impl Fn(Tensor, Side) -> Tensor,
    ) -> Tensor {
        self.finish_side(w.apply(h), side, turn)
    }

    /// Shared key/value projection split into rotated keys and values.
    pub fn tied_kv(&self, k: &D, h: &Tensor, turn: impl Fn(Tensor, Side) -> Tensor) -> [Tensor; 2] {
        let raw = self.split(k.apply(h), self.kv_heads.clone(), self.head_dim.clone());
        let key = self.rotate(turn(raw.clone(), Side::Key));
        let val = turn(raw, Side::Value);
        [key, val]
    }

    /// `h` through `[q, k, v]`, each side `turn`ed, then rotated.
    pub fn heads(
        &self,
        [q, k, v]: [&D; 3],
        h: &Tensor,
        turn: impl Fn(Tensor, Side) -> Tensor,
    ) -> [Tensor; 3] {
        let [pq, pk, pv] = [q.apply(h), k.apply(h), v.apply(h)];
        [
            self.finish_side(pq, Side::Query, &turn),
            self.finish_side(pk, Side::Key, &turn),
            self.finish_side(pv, Side::Value, &turn),
        ]
    }

    /// Heads joined back into rows before `o`.
    pub fn merge_in(&self, out: Tensor) -> Tensor {
        let width = self.heads.clone() * self.head_dim.clone();
        out.reshape(self.shape([width]))
    }

    /// Heads joined back into rows, then projected.
    pub fn merge(&self, out: Tensor) -> Tensor {
        self.o.apply(&self.merge_in(out))
    }

    /// `heads`, then `attend`, then `merge`.
    pub fn apply(
        &self,
        w: [&D; 3],
        h: &Tensor,
        turn: impl Fn(Tensor, Side) -> Tensor,
        attend: impl FnOnce([&Tensor; 3]) -> Tensor,
    ) -> Tensor {
        let [q, k, v] = self.heads(w, h, turn);
        self.merge(attend([&q, &k, &v]))
    }
}

/// The ports a step graph adds beyond its rows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Steps {
    #[default]
    Plain,
    /// A second entry scores candidate ids.
    Scored,
    /// The first entry takes masks. The second scores.
    Masked,
}

/// Sizes every decoder stack here declares.
#[derive(Clone, Debug)]
pub struct Stack {
    pub vocab: u64,
    pub hidden: u64,
    pub layers: u64,
    pub heads: u64,
    pub head_dim: u64,
    pub ffn: u64,
    /// The most sequences in one launch.
    pub max_seqs: u64,
    pub max_context: u64,
    pub steps: Steps,
    /// 1-based layers tapped during stepping.
    pub taps: Vec<u64>,
}

/// `Stack::sized`'s sizes under `at`, each required.
pub fn sizes(k: &mut Keys, at: &At) -> [u64; 6] {
    [VOCAB, HIDDEN, LAYERS, HEADS, HEAD_DIM, FFN].map(|key| k.read(at, key))
}

impl Stack {
    /// `[vocab, hidden, layers, heads, head_dim, ffn]`, then the launch bounds.
    pub fn sized(
        [vocab, hidden, layers, heads, head_dim, ffn]: [u64; 6],
        max_seqs: u64,
        max_context: u64,
    ) -> Self {
        Self {
            vocab,
            hidden,
            layers,
            heads,
            head_dim,
            ffn,
            max_seqs,
            max_context,
            steps: Steps::Plain,
            taps: Vec::new(),
        }
    }

    /// Two layers of two heads over a vocabulary of 64.
    pub fn small(hidden: u64, head_dim: u64, ffn: u64) -> Self {
        Self::sized([64, hidden, 2, 2, head_dim, ffn], 4, 16)
    }

    /// These dimensions, followed by the model's `own`.
    pub fn dims(&self, own: &[(DimName, u64)]) -> Vec<Dim> {
        let bounded = Dim::bounded;
        let fixed = |&(name, n): &(DimName, u64)| Dim::fixed(name, n);
        let shared = [
            (Vocab, self.vocab),
            (Hidden, self.hidden),
            (Layers, self.layers),
            (Heads, self.heads),
            (HeadDim, self.head_dim),
            (Ffn, self.ffn),
        ];
        let mut dims = vec![
            bounded(Seqs, self.max_seqs),
            bounded(Context, self.max_context),
        ];
        dims.extend(shared.iter().chain(own).map(fixed));
        if self.steps == Steps::Masked {
            dims.push(Dim::fixed(VocabWords, self.vocab.div_ceil(32)));
            dims.push(bounded(EditWords, 3 * self.vocab));
        }
        if self.steps != Steps::Plain {
            dims.push(bounded(Candidates, FEW));
        }
        dims
    }
}

/// Declares `W`, plus an untied output head when needed.
pub fn with_head<W: Weights>(m: &Model, tied: bool) -> (W, Option<Embed>) {
    let w = tessera_trace::declare(m);
    let mut path = vec![PathSeg::Field("head".into())];
    let shape = [Vocab.into(), Hidden.into()];
    let head = (!tied).then(|| Embed::declare(m, &mut path, &shape));
    (w, head)
}

/// `[Seqs, n, ..]` from `a` then `b`, joined on axis 1.
pub fn join(a: &Tensor, b: &Tensor) -> Tensor {
    let swap = [0, 2, 1];
    a.permute(&swap).concat(&b.permute(&swap)).permute(&swap)
}

/// `[a, width]` then `[b, width]`, joined on axis 0.
pub fn join_rows(a: &Tensor, b: &Tensor) -> Tensor {
    let swap = [1, 0];
    a.permute(&swap).concat(&b.permute(&swap)).permute(&swap)
}

/// Captures 1-based layer outputs in requested order.
pub struct TapSink<'a> {
    layers: &'a [u64],
    taken: Vec<Option<Tensor>>,
    joined: Option<Tensor>,
}

impl<'a> TapSink<'a> {
    pub fn new(layers: &'a [u64]) -> Self {
        Self {
            layers,
            taken: vec![None; layers.len()],
            joined: None,
        }
    }

    pub fn record(&mut self, at: u64, x: &Tensor) {
        let mut hit = false;
        for (slot, &want) in self.taken.iter_mut().zip(self.layers) {
            if want == at {
                *slot = Some(x.clone());
                hit = true;
            }
        }
        if hit && self.joined.is_none() && self.taken.iter().all(Option::is_some) {
            let mut iter = self.taken.iter().map(|t| t.as_ref().expect("tap"));
            let first = iter.next().expect("non-empty").clone();
            self.joined = Some(iter.fold(first, |all, t| all.concat(t)));
        }
    }

    pub fn join(self) -> Option<Tensor> {
        if self.layers.is_empty() {
            return None;
        }
        self.joined
            .or_else(|| panic!("taps {:?} past the layers", self.layers))
    }
}

/// `[Seqs, Hidden]` as `[Seqs, rows, Hidden]`.
pub fn spread(v: &Tensor, rows: impl Into<DimExpr>) -> Tensor {
    v.reshape(vec![Seqs.into(), 1u64.into(), Hidden.into()])
        .expand(1, rows)
}

/// `[Seqs, Context]` followed by `rest`.
pub fn rows<const N: usize>(rest: [DimExpr; N]) -> Vec<DimExpr> {
    let lead = [Seqs.into(), Context.into()];
    lead.into_iter().chain(rest).collect()
}

/// A SwiGLU MLP with gate, up, and down projections.
pub struct Swiglu<D: Dense = Linear> {
    pub gate: D,
    pub up: D,
    pub down: D,
}

impl<D: Dense> Weights for Swiglu<D> {
    fn declare(m: &Model, path: &mut Vec<PathSeg>, shape: &[DimExpr]) -> Self {
        let [inp, inner]: [DimExpr; 2] = match shape {
            [] => [Hidden.into(), Ffn.into()],
            [inp, inner] => [inp.clone(), inner.clone()],
            _ => panic!("{path:?}: Swiglu expects empty shape or [in, inner]"),
        };
        let wide = [inp.clone(), inner.clone()];
        let narrow = [inner, inp];
        Self {
            gate: part(m, path, "gate", &wide),
            up: part(m, path, "up", &wide),
            down: part(m, path, "down", &narrow),
        }
    }
}

impl<D: Dense> Swiglu<D> {
    pub fn eval(&self, h: &Tensor) -> Tensor {
        let [out, _] = self.eval_tapped(h);
        out
    }

    pub fn eval_tapped(&self, h: &Tensor) -> [Tensor; 2] {
        swiglu_tapped(h, [&self.gate, &self.up, &self.down])
    }
}

pub fn swiglu_tapped<D: Dense>(h: &Tensor, [gate, up, down]: [&D; 3]) -> [Tensor; 2] {
    let inner = gate.apply(h).act(Act::Silu).mul(&up.apply(h));
    [down.apply(&inner), inner]
}

/// Calibration taps a traced pass records, when asked to.
#[derive(Default)]
pub struct CalibTaps(Option<RefCell<Vec<(Role, Tensor)>>>);

impl CalibTaps {
    /// A recorder that keeps every tap.
    pub fn on() -> Self {
        Self(Some(RefCell::default()))
    }

    pub fn note(&self, tap: CalibTap, t: &Tensor) {
        if let Some(taps) = &self.0 {
            taps.borrow_mut().push((Role::Calib(tap), t.clone()));
        }
    }

    /// Finishes `m` with `logits` first, then each tap in order.
    pub fn finish(self, m: &Model, logits: &Tensor) -> Graph {
        let taps = self.0.map(RefCell::into_inner).unwrap_or_default();
        let mut outs = vec![(Role::Logits, logits)];
        for (role, t) in &taps {
            outs.push((*role, t));
        }
        m.finish_many(&outs)
    }
}

/// Routed experts, then the shared expert, with calibration taps.
pub fn routed_calib<E: ExpertSet>(
    m: &Model,
    experts: &E,
    h: &Tensor,
    [ids, gates]: [Tensor; 2],
    shared: impl FnOnce() -> [Tensor; 2],
    taps: &CalibTaps,
) -> Tensor {
    taps.note(CalibTap::RouterIds, &ids);
    taps.note(CalibTap::RouterGates, &gates);
    let (routed, inner) = experts.apply_calib(m, h, [&ids, &gates]);
    if let Some(inner) = inner {
        taps.note(CalibTap::RoutedInner, &inner);
    }
    let [shared, sh_in] = shared();
    taps.note(CalibTap::SharedDownIn, &sh_in);
    routed.add(&shared)
}

/// Joins an expert's gate and up branches.
pub type Join<'a> = dyn Fn(Tensor, Tensor) -> Tensor + 'a;

/// SwiGLU's join.
fn swish(gate: Tensor, up: Tensor) -> Tensor {
    gate.act(Act::Silu).mul(&up)
}

/// Routed experts, however they are stored.
pub trait ExpertSet: Weights {
    /// Picked experts mixed by `gates`, joined by `join`.
    fn apply_with(
        &self,
        m: &Model,
        h: &Tensor,
        picks: [&Tensor; 2],
        join: &Join,
    ) -> (Tensor, Option<Tensor>);
    /// Each row's picked experts `ids`, mixed by `gates`.
    fn apply(&self, m: &Model, h: &Tensor, picks: [&Tensor; 2]) -> Tensor {
        self.apply_with(m, h, picks, &swish).0
    }
    /// Same as `apply`, also exposing per-pick down input when plain.
    fn apply_calib(&self, m: &Model, h: &Tensor, picks: [&Tensor; 2]) -> (Tensor, Option<Tensor>) {
        self.apply_with(m, h, picks, &swish)
    }
    /// Rotates a tap into the experts' input gauge, when present.
    fn tap_gauge(&self, h: &Tensor) -> Tensor {
        h.clone()
    }
}

fn expert_dim(path: &[PathSeg], shape: &[DimExpr]) -> DimExpr {
    match shape {
        [] => Hidden.into(),
        [d] => d.clone(),
        _ => panic!("{path:?}: experts expect empty shape or [dim]"),
    }
}

/// Experts as plain matrices.
pub struct PlainExperts {
    pub gate: Linears,
    pub up: Linears,
    pub down: Linears,
}

impl Weights for PlainExperts {
    fn declare(m: &Model, p: &mut Vec<PathSeg>, s: &[DimExpr]) -> Self {
        let d = expert_dim(p, s);
        let wide = [Experts.into(), d.clone(), Ffn.into()];
        Self {
            gate: part(m, p, "gate", &wide),
            up: part(m, p, "up", &wide),
            down: part(m, p, "down", &[Experts.into(), Ffn.into(), d]),
        }
    }
}

impl ExpertSet for PlainExperts {
    fn apply_with(
        &self,
        m: &Model,
        h: &Tensor,
        [ids, gates]: [&Tensor; 2],
        join: &Join,
    ) -> (Tensor, Option<Tensor>) {
        // One output row per pick, each on its own expert.
        let on = |set: &Linears, x: &Tensor| x.matmul_rows(&m.pick(set, ids));
        let inner = join(on(&self.gate, h), on(&self.up, h));
        let picks = h.ty().rank() as u32 - 1;
        let out = on(&self.down, &inner).mix(picks, gates);
        (out, Some(inner))
    }
}

/// Experts as codes between 128-channel rotations.
pub struct CodedExperts {
    /// Signs on the stream into the experts, and out.
    pub signs_in: Vector,
    pub signs_out: Vector,
    pub gate: Linears,
    pub gate_su: Embed,
    pub gate_sv: Embed,
    pub up: Linears,
    pub up_su: Embed,
    pub up_sv: Embed,
    pub down: Linears,
    pub down_su: Embed,
    pub down_sv: Embed,
}

impl Weights for CodedExperts {
    fn declare(m: &Model, p: &mut Vec<PathSeg>, s: &[DimExpr]) -> Self {
        let d = expert_dim(p, s);
        let (e, f): (DimExpr, DimExpr) = (Experts.into(), Ffn.into());
        let wide = [e.clone(), d.clone(), f.clone()];
        let ed = [e.clone(), d.clone()];
        let ef = [e.clone(), f.clone()];
        Self {
            signs_in: part(m, p, "signs_in", std::slice::from_ref(&d)),
            signs_out: part(m, p, "signs_out", std::slice::from_ref(&d)),
            gate: part(m, p, "gate", &wide),
            gate_su: part(m, p, "gate_su", &ed),
            gate_sv: part(m, p, "gate_sv", &ef),
            up: part(m, p, "up", &wide),
            up_su: part(m, p, "up_su", &ed),
            up_sv: part(m, p, "up_sv", &ef),
            down: part(m, p, "down", &[e, f, d]),
            down_su: part(m, p, "down_su", &ef),
            down_sv: part(m, p, "down_sv", &ed),
        }
    }
}

impl ExpertSet for CodedExperts {
    fn apply_with(
        &self,
        m: &Model,
        h: &Tensor,
        [ids, gates]: [&Tensor; 2],
        join: &Join,
    ) -> (Tensor, Option<Tensor>) {
        let picks = h.ty().rank() as u32 - 1;
        // One copy of each signed row per picked expert.
        let lead = h.ty().shape.0[..picks as usize].to_vec();
        let dim = h.ty().shape.0[picks as usize].clone();
        let one = lead.into_iter().chain([DimExpr::Const(1), dim]);
        let slots = h
            .mul_vector(&self.signs_in)
            .reshape(one.collect::<Vec<_>>())
            .expand(picks, TopK);
        let on = |x: &Tensor, codes: &Linears, [su, sv]: [&Embed; 2]| {
            let turned = x.mul(&m.embed(ids, su)).hadamard(ROTATION);
            let product = turned.matmul_rows(&m.pick(codes, ids));
            product.hadamard(ROTATION).mul(&m.embed(ids, sv))
        };
        let gate = on(&slots, &self.gate, [&self.gate_su, &self.gate_sv]);
        let up = on(&slots, &self.up, [&self.up_su, &self.up_sv]);
        let inner = join(gate, up);
        let out = on(&inner, &self.down, [&self.down_su, &self.down_sv]);
        (out.mul_vector(&self.signs_out).mix(picks, gates), None)
    }

    fn tap_gauge(&self, h: &Tensor) -> Tensor {
        h.mul_vector(&self.signs_in).hadamard(ROTATION)
    }
}

/// Finishes a sparse candidate-scoring entry over `head`.
pub fn sparse_pick(m: &Model, h: &Tensor, ids: &Tensor, head: &Embed, scale: f32) -> Graph {
    let h = h.reshape(vec![Rows.into(), DimExpr::Const(1), Hidden.into()]);
    let rows = m.embed(ids, head);
    let logits = h.matmul_rows(&rows).reshape([Rows, Candidates]);
    let logits = match scale == 1.0 {
        true => logits,
        false => logits.scale(scale),
    };
    let at = logits.top_k(1u64).reshape([Rows]);
    m.finish([(Role::Tokens, &at), (Role::Logits, &logits)])
}

/// Injects residual `y` weighted by `weight` into `hyper`.
pub fn hc_post(
    hyper: &Tensor,
    y: &Tensor,
    weight: &Tensor,
    lead: &[DimExpr],
    hc: DimName,
) -> Tensor {
    let axis = lead.len() as u32;
    let y_exp = y
        .reshape(cat(lead, [1u64.into(), Hidden.into()]))
        .expand(axis, hc);
    let w_exp = weight
        .reshape(cat(lead, [hc.into(), 1u64.into()]))
        .expand(axis + 1, Hidden);
    hyper.add(&y_exp.mul(&w_exp))
}

/// Standard biased pre-norm encoder transformer block.
#[derive(Weights)]
pub struct EncoderLayer<D: Dense = Linear> {
    #[shape(Hidden)]
    pub ln1: Norm,
    #[shape(Hidden)]
    pub ln1_bias: Vector,
    #[shape(Hidden, Hidden)]
    pub q: D,
    #[shape(Hidden)]
    pub q_bias: Vector,
    #[shape(Hidden, Hidden)]
    pub k: D,
    #[shape(Hidden)]
    pub k_bias: Vector,
    #[shape(Hidden, Hidden)]
    pub v: D,
    #[shape(Hidden)]
    pub v_bias: Vector,
    #[shape(Hidden, Hidden)]
    pub o: D,
    #[shape(Hidden)]
    pub o_bias: Vector,
    #[shape(Hidden)]
    pub ln2: Norm,
    #[shape(Hidden)]
    pub ln2_bias: Vector,
    #[shape(Hidden, Ffn)]
    pub fc1: D,
    #[shape(Ffn)]
    pub fc1_bias: Vector,
    #[shape(Ffn, Hidden)]
    pub fc2: D,
    #[shape(Hidden)]
    pub fc2_bias: Vector,
}

/// Standard affine LayerNorm along the last axis.
pub fn layer_norm(x: &Tensor, w: &Norm, b: &Vector, eps: f32) -> Tensor {
    x.center().rms_norm(w, eps).add_vector(b)
}

/// Affine linear projection `w(x) + b`.
pub fn affine<D: Dense>(x: &Tensor, w: &D, b: &Vector) -> Tensor {
    w.apply(x).add_vector(b)
}

pub type Affine<'a, D> = (&'a D, &'a Vector);
pub type Ln<'a> = (&'a Norm, &'a Vector);

/// Pre-norm packed-attention and GELU MLP residual block.
pub fn packed_block<D: Dense>(
    (m, bounds, flat, scale, eps): (&Model, &Tensor, &[DimExpr], f32, f32),
    x: &Tensor,
    qkv: impl FnOnce(&Tensor) -> [Tensor; 3],
    lns: [Ln<'_>; 2],
    ws: [Affine<'_, D>; 3],
) -> Tensor {
    let [a] = m.composite(Composite::Attention, || {
        let [q, k, v] = qkv(&layer_norm(x, lns[0].0, lns[0].1, eps));
        let o = m.attend_packed(false, scale, [&q, &k, &v], bounds);
        [affine(&o.reshape(flat.to_vec()), ws[0].0, ws[0].1)]
    });
    let x = x.add(&a);
    let [f] = m.composite(Composite::Mlp, || {
        let h = affine(&layer_norm(&x, lns[1].0, lns[1].1, eps), ws[1].0, ws[1].1);
        [affine(&h.act(Act::Gelu), ws[2].0, ws[2].1)]
    });
    x.add(&f)
}

/// Shared DSA indexer weights parameterized by `[q_latent, idx_heads, idx_dim]`.
pub struct Indexer {
    pub wq: Linear,
    pub wk: Linear,
    pub k_norm: Norm,
    pub k_bias: Vector,
    pub weights: Linear,
}

impl Weights for Indexer {
    fn declare(m: &Model, p: &mut Vec<PathSeg>, s: &[DimExpr]) -> Self {
        let [ql, h, d]: [DimExpr; 3] = match s {
            [] => [
                DimName::named("QLatent").into(),
                DimName::named("IndexHeads").into(),
                DimName::named("IndexDim").into(),
            ],
            [a, b, c] => [a.clone(), b.clone(), c.clone()],
            _ => panic!("{p:?}: Indexer expects empty or [q_latent, heads, dim]"),
        };
        Self {
            wq: part(m, p, "wq", &[ql, h.clone() * d.clone()]),
            wk: part(m, p, "wk", &[Hidden.into(), d.clone()]),
            k_norm: part(m, p, "k_norm", std::slice::from_ref(&d)),
            k_bias: part(m, p, "k_bias", &[d]),
            weights: part(m, p, "weights", &[Hidden.into(), h]),
        }
    }
}

/// Shared hyper-connection projection parameterized by `[in_dim, out_dim, scale_dim]`.
pub struct HyperWeights {
    pub fn_w: Linear,
    pub base: Vector,
    pub scale: Vector,
}

impl Weights for HyperWeights {
    fn declare(m: &Model, p: &mut Vec<PathSeg>, s: &[DimExpr]) -> Self {
        Self {
            fn_w: part(m, p, "fn_w", &[s[0].clone(), s[1].clone()]),
            base: part(m, p, "base", &[s[1].clone()]),
            scale: part(m, p, "scale", &[s[2].clone()]),
        }
    }
}

/// Declares `Pass` from `Model`, `Tensor`, `DimExpr`, `Rows` in scope.
#[macro_export]
macro_rules! pass {
    ($life:lifetime, $config:ty, $step:ty) => {
        struct Pass<$life> {
            m: &$life Model,
            c: &$life $config,
            positions: &$life Tensor,
            step: Option<(&$life Tensor, $step)>,
        }

        impl Pass<'_> {
            fn lead(&self, rest: impl IntoIterator<Item = DimExpr>) -> Vec<DimExpr> {
                let lead = match self.step {
                    Some(_) => vec![Rows.into()],
                    None => $crate::shared::rows([]),
                };
                lead.into_iter().chain(rest).collect()
            }
        }
    };
}

/// Rotates the leading `rope` channels of an indexer tensor.
pub fn turn_index(
    t: Tensor,
    positions: &Tensor,
    rope: u64,
    dim: u64,
    theta: f32,
    pairs: Pairs,
    nope: DimName,
) -> Tensor {
    if rope == 0 || rope > dim {
        return t;
    }
    if rope == dim {
        return t.rope(positions, theta, pairs);
    }
    let last = t.ty().rank() as u32 - 1;
    let front = t.slice(last, 0u64, ROPE).rope(positions, theta, pairs);
    front.concat(&t.slice(last, ROPE, nope))
}

/// Builds a typed entry port.
pub fn port(role: Role, shape: impl Into<Shape>, dt: DType) -> Port {
    Port {
        role,
        ty: TensorType::new(shape, dt),
    }
}

/// Standard `[Tokens, Positions, Slots]` step entry ports.
pub fn base_step_ports() -> Vec<Port> {
    [Role::Tokens, Role::Positions, Role::Slots]
        .map(|r| port(r, [Rows], DType::U32))
        .into()
}

/// Appends multimodal visual ports (`Mrope` optional, `Visual`, `VisualMask`).
pub fn push_visual(ports: &mut Vec<Port>, lead: &[DimExpr], mrope: bool) {
    if mrope {
        ports.push(port(Role::Mrope, cat(lead, [3u64.into()]), DType::U32));
    }
    ports.push(port(Role::Visual, cat(lead, [Hidden.into()]), DType::F32));
    ports.push(port(Role::VisualMask, cat(lead, [1u64.into()]), DType::F32));
}

pub type StepPorts = (
    [Tensor; 3],
    Option<Tensor>,
    Option<(Option<Tensor>, Tensor, Tensor)>,
    Option<Tensor>,
);

/// Step ports with optional PLE, visual ports, and allowed mask.
pub fn step_ports_vis(
    m: &Model,
    masked: bool,
    ple: Option<Port>,
    multimodal: bool,
    mrope: bool,
) -> StepPorts {
    let has_ple = ple.is_some();
    let mut ports = base_step_ports();
    if let Some(p) = ple {
        ports.push(p);
    }
    if multimodal {
        push_visual(&mut ports, &[Rows.into()], mrope);
    }
    if masked {
        ports.push(mask_port());
    }
    let mut ins = m.entry_many(EntryKind::Step, &ports).into_iter();
    let mut next = || ins.next().unwrap();
    let base = [next(), next(), next()];
    let ple_in = has_ple.then(&mut next);
    let vis = multimodal.then(|| (mrope.then(&mut next), next(), next()));
    (base, ple_in, vis, ins.next())
}
