//! Generated elementwise kernels, one per chain of stages.

use crate::Kernel;
use crate::Step;
use crate::form::{F32_FORM, Load as Stored, plain, writable};
use crate::rule::Draft;
use crate::sites;
use crate::sites::After;
use crate::tree::{T, Term, Tree};
use crate::{Arg, Launch, Shape, Source};
use std::cmp::Ordering;
use std::hash::{Hash, Hasher};
use tessera_codegen::ir::{BinOp, Body, Expr, Intrinsic, Param, Stmt, Ty};
use tessera_codegen::prelude::*;
use tessera_codegen::stage::Row;
use tessera_graph::{Act, DType, Op, View};
use tessera_work::Load;

/// Adds `count` f32 operands `a0..` to `body`, at `at`.
pub fn add_operands(body: &mut Body, at: usize, count: usize) {
    let forms = vec![F32_FORM; count];
    add_operand_forms(body, at, &forms);
}

/// Adds operands `a0..` with each form to `body`, at `at`.
pub fn add_operand_forms(body: &mut Body, at: usize, forms: &[&'static dyn Stored]) {
    let operand = |(k, form): (usize, &&'static dyn Stored)| Param::Buffer {
        name: format!("a{k}"),
        form: *form,
        writes: false,
    };
    body.params
        .splice(at..at, forms.iter().enumerate().map(operand));
}

/// One thread per element. The stages follow, then the store.
#[kernel]
fn map(
    #[form(x_form)] x: Buf<Dyn>,
    #[form(out_form)] out: BufMut<Dyn>,
    len: u32,
    #[build] x_form: &'static dyn Stored,
    #[build] out_form: &'static dyn Stored,
) {
    if gid() >= len {
        return;
    }
    let mut v = x[gid() as u64];
}

/// One thread per quad. Stages follow, then wide store.
#[kernel]
fn map_x4(
    #[form(x_form)] x: Buf<Dyn>,
    #[form(out_form)] out: BufMut<Dyn>,
    len: u32,
    #[build] x_form: &'static dyn Stored,
    #[build] out_form: &'static dyn Stored,
) {
    if gid() >= len / 4 {
        return;
    }
    let base = (gid() * 4) as u64;
    let vx = x.load4(base);
    let mut v = 0.0f32;
    let mut o = F32x4::zero();
}

/// One elementwise step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MapStage {
    /// Adds the next operand.
    Add,
    /// Multiplies by the next operand.
    Mul,
    /// Squares the running value (`v * v`).
    Square,
    Scale(f32),
    Shift(f32),
    Min(f32),
    Max(f32),
    Act(Act),
    Sin,
    Cos,
    /// Multiplies by `max(min(operand, c), -c)`.
    MulClamp(f32),
}

/// `out = stages(x, operands..)`. Empty `stages` makes a copy.
#[derive(Clone, Debug, Kernel)]
#[launch(
    crate = crate,
    name = "map",
    work = len * (1 + self.0.len()),
    accepts = map_accepts,
    emits = map_emits,
    load = map_load,
    load_key = map_load_key,
    source_key = map_source_key,
    source = map_source,
    launches = map_launches,
    row_plan = (self.1.len() < 15 && self.1.iter().all(Option::is_none)).then(|| crate::RowPlan {
        rows: 0, align: if self.4 { 4 } else { 1 }, min_rows: 1,
        row_reads: (1u16 << (1 + self.1.len())) - 1, packed_reads: 0, packed_writes: 0, stream_reads: 0, stream_writes: 0,
    }),
    slice_rows = Some((crate::KernelRef::new(self.clone()), Vec::new())),
)]
pub struct Map(
    pub Vec<MapStage>,
    pub Vec<Option<usize>>,
    pub Vec<&'static dyn Stored>,
    pub &'static dyn Stored,
    pub bool,
);

impl MapStage {
    /// The host row call for this stage, and its scale.
    pub fn row(&self) -> (Row, f32) {
        match self {
            MapStage::Add => (Row::Add, 0.0),
            MapStage::Mul => (Row::Mul, 0.0),
            MapStage::Square => (Row::Square, 0.0),
            MapStage::Scale(by) => (Row::Scale, *by),
            MapStage::Shift(by) => (Row::Shift, *by),
            MapStage::Min(hi) => (Row::Min, *hi),
            MapStage::Max(lo) => (Row::Max, *lo),
            MapStage::Act(Act::Gelu) => (Row::Gelu, 0.0),
            MapStage::Act(Act::GeluTanh) => (Row::GeluTanh, 0.0),
            MapStage::Act(Act::Silu) => (Row::Silu, 0.0),
            MapStage::Act(Act::Sigmoid) => (Row::Sigmoid, 0.0),
            MapStage::Act(Act::Relu) => (Row::Relu, 0.0),
            MapStage::Act(Act::Softplus) => (Row::Softplus, 0.0),
            MapStage::Act(Act::Exp) => (Row::Exp, 0.0),
            MapStage::Act(Act::Tanh) => (Row::Tanh, 0.0),
            MapStage::Act(Act::SignedSqrt) => (Row::SignedSqrt, 0.0),
            MapStage::Sin => (Row::Sin, 0.0),
            MapStage::Cos => (Row::Cos, 0.0),
            MapStage::MulClamp(c) => (Row::MulClamp, *c),
        }
    }
}

impl Map {
    /// Stages whose operands are f32 and match input length.
    pub fn plain(stages: Vec<MapStage>) -> Self {
        let count = operands(&stages);
        Self(
            stages,
            vec![None; count],
            vec![F32_FORM; 1 + count],
            F32_FORM,
            false,
        )
    }

    /// A copy from `from` into `to`.
    pub fn copy(from: &'static dyn Stored, to: &'static dyn Stored) -> Self {
        Self(
            Vec::new(),
            Vec::new(),
            vec![plain(from)],
            writable(to),
            false,
        )
    }

    /// Scales a `from` input by `by` into f32.
    pub fn scaled(by: f32, from: &'static dyn Stored) -> Self {
        Self(
            vec![MapStage::Scale(by)],
            Vec::new(),
            vec![plain(from)],
            F32_FORM,
            false,
        )
    }
}

/// `v` through an activation, as a tree.
fn act_expr(a: Act) -> Expr {
    let (v, lit) = (|| Expr::var("v"), Expr::Float);
    let call = |i, args| Expr::Call(i, args);
    let neg = |e| Expr::Neg(Box::new(e));
    match a {
        Act::Silu => {
            let den = Expr::bin(BinOp::Add, lit(1.0), call(Intrinsic::Exp, vec![neg(v())]));
            Expr::bin(BinOp::Div, v(), den)
        }
        Act::Sigmoid => {
            let den = Expr::bin(BinOp::Add, lit(1.0), call(Intrinsic::Exp, vec![neg(v())]));
            Expr::bin(BinOp::Div, lit(1.0), den)
        }
        Act::Relu => call(Intrinsic::Max, vec![v(), lit(0.0)]),
        Act::Exp => call(Intrinsic::Exp, vec![v()]),
        Act::Tanh => {
            let clamped = call(Intrinsic::Clamp, vec![v(), lit(-8.0), lit(8.0)]);
            call(Intrinsic::Tanh, vec![clamped])
        }
        Act::Softplus => {
            let most = call(Intrinsic::Max, vec![v(), neg(v())]);
            let tail = Expr::bin(BinOp::Add, lit(1.0), call(Intrinsic::Exp, vec![neg(most)]));
            let floor = call(Intrinsic::Max, vec![v(), lit(0.0)]);
            Expr::bin(BinOp::Add, floor, call(Intrinsic::Log, vec![tail]))
        }
        Act::Gelu => {
            let scaled = Expr::bin(BinOp::Mul, v(), lit(std::f64::consts::FRAC_1_SQRT_2));
            let e = Expr::bin(BinOp::Add, lit(1.0), call(Intrinsic::Erf, vec![scaled]));
            Expr::bin(BinOp::Mul, Expr::bin(BinOp::Mul, lit(0.5), v()), e)
        }
        Act::GeluTanh => {
            let cube = Expr::bin(BinOp::Mul, Expr::bin(BinOp::Mul, v(), v()), v());
            let inner = Expr::bin(BinOp::Add, v(), Expr::bin(BinOp::Mul, lit(0.044715), cube));
            let scaled = Expr::bin(BinOp::Mul, lit(0.7978846), inner);
            let clamped = call(Intrinsic::Clamp, vec![scaled, lit(-8.0), lit(8.0)]);
            let t = Expr::bin(BinOp::Add, lit(1.0), call(Intrinsic::Tanh, vec![clamped]));
            Expr::bin(BinOp::Mul, Expr::bin(BinOp::Mul, lit(0.5), v()), t)
        }
        Act::SignedSqrt => {
            let mag = call(Intrinsic::Max, vec![v(), neg(v())]);
            let clamped = call(Intrinsic::Max, vec![mag, lit(1e-6)]);
            let root = Expr::bin(
                BinOp::Mul,
                clamped.clone(),
                call(Intrinsic::Rsqrt, vec![clamped]),
            );
            let neg_sign = Expr::select(Expr::bin(BinOp::Lt, v(), lit(0.0)), lit(-1.0), lit(0.0));
            let sign = Expr::select(Expr::bin(BinOp::Gt, v(), lit(0.0)), lit(1.0), neg_sign);
            Expr::bin(BinOp::Mul, sign, root)
        }
    }
}

/// `min(e, hi)` as a negated max. NaN gives `hi`.
fn min_expr(e: Expr, hi: f32) -> Expr {
    let neg = |e| Expr::Neg(Box::new(e));
    neg(Expr::Call(
        Intrinsic::Max,
        vec![neg(e), Expr::Float(f64::from(-hi))],
    ))
}

/// `max(e, lo)`. NaN gives `lo`.
fn max_expr(e: Expr, lo: f32) -> Expr {
    Expr::Call(Intrinsic::Max, vec![e, Expr::Float(f64::from(lo))])
}

/// Statements running `stages` on `v`. `operand` gives each read.
fn stage_stmts(stages: &[MapStage], operand: &dyn Fn(usize) -> Expr) -> Vec<Stmt> {
    let mut taken = 0;
    let assign = |value| Stmt::Assign {
        target: Expr::var("v"),
        op: None,
        value,
    };
    stages
        .iter()
        .map(|s| match s {
            MapStage::Add | MapStage::Mul => {
                let op = if *s == MapStage::Add {
                    BinOp::Add
                } else {
                    BinOp::Mul
                };
                taken += 1;
                assign(Expr::bin(op, Expr::var("v"), operand(taken - 1)))
            }
            MapStage::Square => assign(Expr::bin(BinOp::Mul, Expr::var("v"), Expr::var("v"))),
            MapStage::Scale(by) => assign(Expr::bin(
                BinOp::Mul,
                Expr::var("v"),
                Expr::Float(f64::from(*by)),
            )),
            MapStage::Shift(by) => assign(Expr::bin(
                BinOp::Add,
                Expr::var("v"),
                Expr::Float(f64::from(*by)),
            )),
            MapStage::Min(hi) => assign(min_expr(Expr::var("v"), *hi)),
            MapStage::Max(lo) => assign(max_expr(Expr::var("v"), *lo)),
            MapStage::Act(a) => assign(act_expr(*a)),
            MapStage::Sin => assign(Expr::Call(Intrinsic::Sin, vec![Expr::var("v")])),
            MapStage::Cos => assign(Expr::Call(Intrinsic::Cos, vec![Expr::var("v")])),
            MapStage::MulClamp(c) => {
                taken += 1;
                let held = max_expr(min_expr(operand(taken - 1), *c), -*c);
                assign(Expr::bin(BinOp::Mul, Expr::var("v"), held))
            }
        })
        .collect()
}

/// A sum through `after`'s stages, into `out[at]`.
pub fn finish(after: &After, sum: Expr, at: Expr) -> Vec<Stmt> {
    // Operands `a0..` sit at `at`. The sum takes its place.
    let read = |j: usize| match j.cmp(&after.sum) {
        Ordering::Equal => Expr::var("sum"),
        Ordering::Less => Expr::index(Expr::var(&format!("a{j}")), at.clone()),
        Ordering::Greater => Expr::index(Expr::var(&format!("a{}", j - 1)), at.clone()),
    };
    let mut stmts = vec![
        Stmt::Let {
            name: "sum".into(),
            init: sum,
        },
        Stmt::Let {
            name: "v".into(),
            init: read(0),
        },
    ];
    stmts.extend(stage_stmts(&after.stages, &|j| read(j + 1)));
    stmts.push(Stmt::Assign {
        target: Expr::index(Expr::var("out"), at),
        op: None,
        value: Expr::var("v"),
    });
    stmts
}

/// How many operands `stages` read, besides their input.
pub fn operands(stages: &[MapStage]) -> usize {
    let reads = |s: &&MapStage| matches!(s, MapStage::Add | MapStage::Mul | MapStage::MulClamp(_));
    stages.iter().filter(reads).count()
}

fn map_accepts(k: &Map, input: usize, form: &dyn Stored) -> bool {
    k.2.get(input).is_some_and(|f| f.name() == form.name())
}

fn map_emits(k: &Map, form: &dyn Stored) -> bool {
    k.3.name() == form.name()
}

fn stage_tag(stage: &MapStage) -> (u8, u32) {
    match *stage {
        MapStage::Add => (0, 0),
        MapStage::Mul => (1, 0),
        MapStage::Square => (7, 0),
        MapStage::Scale(v) => (2, v.to_bits()),
        MapStage::Shift(v) => (3, v.to_bits()),
        MapStage::Min(v) => (4, v.to_bits()),
        MapStage::Max(v) => (5, v.to_bits()),
        MapStage::Act(_) => (6, stage.row().0.code()),
        MapStage::Sin => (8, 0),
        MapStage::Cos => (9, 0),
        MapStage::MulClamp(v) => (10, v.to_bits()),
    }
}

/// Hashes elementwise stages into `h` for unmeasured cost caching.
pub fn hash_stages(stages: &[MapStage], h: &mut impl Hasher) {
    stages.len().hash(h);
    stages.iter().for_each(|s| stage_tag(s).hash(h));
}

/// Encodes `stages` canonically into `out` for exact identity caching.
pub fn write_stages(stages: &[MapStage], out: &mut crate::SourceKey) {
    out.push(stages.len());
    stages.iter().for_each(|s| out.push(stage_tag(s)));
}

fn map_source_key(k: &Map) -> crate::SourceKey {
    let mut key = crate::SourceKey::new();
    write_stages(&k.0, &mut key);
    key.push(k.1.as_slice());
    key.push(k.2.len());
    for form in &k.2 {
        key.push(form.name());
    }
    key.push((k.3.name(), k.4));
    key
}

fn map_load_key(k: &Map) -> u64 {
    crate::load_key(map_source_key(k))
}

/// One thread per element, each on its own lines.
fn map_load(k: &Map, len: usize) -> Option<Load> {
    let x_bytes = k.2[0].bytes(len) as f64;
    let op_bytes =
        |(s, f): (&Option<usize>, &&'static dyn Stored)| f.bytes(s.unwrap_or(len)) as f64;
    let reads = [x_bytes]
        .into_iter()
        .chain(k.1.iter().zip(&k.2[1..]).map(op_bytes));
    let mut flight: f64 = k.2.iter().map(|f| f.element_bytes()).sum();
    let threads = if k.4 {
        flight *= 4.0;
        len / 4
    } else {
        len
    };
    Some(Load {
        threads,
        group: 256,
        trips: 1.0,
        trip: k.tree().trip(),
        reads: reads.collect(),
        written: k.3.bytes(len) as f64,
        flight,
        ..Load::default()
    })
}

fn map_source(k: &Map) -> Source {
    let mut body = k.tree();
    let tag = if k.4 { "_x4" } else { "" };
    body.entry = format!("map{tag}_{:x}", body.hash());
    Source::Made(body)
}

fn map_launches(k: &Map, step: &Step) -> Vec<Launch> {
    let len = step.write.len;
    let mut args: Vec<Arg> = (0..step.reads.len()).map(|i| step.read(i)).collect();
    args.extend([step.out(), Arg::count(len)]);
    vec![Launch {
        args,
        shape: Shape::Line(if k.4 { len / 4 } else { len }),
    }]
}

impl Map {
    /// The skeleton with the stages and the store appended.
    fn tree(&self) -> tessera_codegen::ir::Body {
        if self.4 {
            return self.wide_tree();
        }
        let mut body = map_ir(self.2[0], self.3);
        // The operands sit between the input and the output.
        add_operand_forms(&mut body, 1, &self.2[1..]);
        let gid = || Expr::Call(Intrinsic::Gid, Vec::new());
        let at = || Expr::cast(Ty::U64, gid());
        // A repeating operand is read within its span.
        let read = |k: usize| {
            let at = match self.1[k] {
                Some(1) => Expr::cast(Ty::U64, Expr::Int(0)),
                Some(span) => Expr::cast(
                    Ty::U64,
                    Expr::bin(BinOp::Rem, gid(), Expr::Int(span as i64)),
                ),
                None => at(),
            };
            Expr::index(Expr::var(&format!("a{k}")), at)
        };
        body.stmts.extend(stage_stmts(&self.0, &read));
        body.stmts.push(Stmt::Assign {
            target: Expr::index(Expr::var("out"), at()),
            op: None,
            value: Expr::var("v"),
        });
        body
    }

    /// Four-wide vectorized map skeleton using `load4` and `store4`.
    fn wide_tree(&self) -> tessera_codegen::ir::Body {
        let mut body = map_x4_ir(self.2[0], self.3);
        add_operand_forms(&mut body, 1, &self.2[1..]);
        let gid = || Expr::Call(Intrinsic::Gid, Vec::new());
        for (k, span) in self.1.iter().enumerate() {
            let init = match *span {
                Some(1) => Expr::index(
                    Expr::var(&format!("a{k}")),
                    Expr::cast(Ty::U64, Expr::Int(0)),
                ),
                Some(s) => {
                    let off = Expr::bin(
                        BinOp::Rem,
                        Expr::bin(BinOp::Mul, gid(), Expr::Int(4)),
                        Expr::Int(s as i64),
                    );
                    Expr::Call(
                        Intrinsic::Load4,
                        vec![Expr::var(&format!("a{k}")), Expr::cast(Ty::U64, off)],
                    )
                }
                None => Expr::Call(
                    Intrinsic::Load4,
                    vec![Expr::var(&format!("a{k}")), Expr::var("base")],
                ),
            };
            body.stmts.push(Stmt::Let {
                name: format!("op{k}"),
                init,
            });
        }
        for ch in ['x', 'y', 'z', 'w'] {
            body.stmts.push(Stmt::Assign {
                target: Expr::var("v"),
                op: None,
                value: Expr::field(Expr::var("vx"), ch),
            });
            let read = |k: usize| match self.1[k] {
                Some(1) => Expr::var(&format!("op{k}")),
                _ => Expr::field(Expr::var(&format!("op{k}")), ch),
            };
            body.stmts.extend(stage_stmts(&self.0, &read));
            body.stmts.push(Stmt::Assign {
                target: Expr::field(Expr::var("o"), ch),
                op: None,
                value: Expr::var("v"),
            });
        }
        body.stmts.push(Stmt::Expr(Expr::Call(
            Intrinsic::Store4,
            vec![Expr::var("out"), Expr::var("base"), Expr::var("o")],
        )));
        body
    }
}

fn float_form(f: &dyn Stored) -> bool {
    matches!(
        f.dtype(),
        DType::F32 | DType::Bf16 | DType::F16 | DType::Fp8
    )
}

/// Peels leading-axis expands into a repeating operand span.
fn peel_expand(tree: &Tree, t: T, len: usize) -> Option<(T, usize)> {
    let (mut cur, mut peeled) = (t, false);
    while !tree.output(cur) && !tree.end(cur) {
        let node = tree.node(cur);
        let inner = match &node.term {
            Term::Op(Op::View(View::Reshape(_))) => node.args[0],
            Term::Op(Op::View(View::Expand { axis, .. }))
                if node.shape[..*axis as usize].iter().all(|&d| d == 1) =>
            {
                peeled = true;
                node.args[0]
            }
            _ => break,
        };
        if tree.node(inner).form.name() != node.form.name() {
            return None;
        }
        cur = inner;
    }
    let n = tree.elements(cur);
    (peeled && n > 0 && n < len && len.is_multiple_of(n)).then_some((cur, n))
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let sites::Chain {
        stages,
        mut reads,
        len,
        mut spans,
    } = tree.site(at)?;
    for (read, span) in reads[1..].iter_mut().zip(&mut spans) {
        if span.is_none()
            && let Some((inner, n)) = peel_expand(tree, *read, len)
        {
            *read = inner;
            *span = Some(n);
        }
    }
    let forms: Vec<&'static dyn Stored> = reads.iter().map(|r| plain(tree.node(*r).form)).collect();
    let out = writable(tree.node(at).form);
    let wide = len > 0
        && len.is_multiple_of(4)
        && forms.iter().all(|f| float_form(*f))
        && float_form(out)
        && spans
            .iter()
            .all(|s| matches!(s, None | Some(1)) || s.is_some_and(|n| n.is_multiple_of(4)));
    Some(vec![Draft::new(
        Map(stages, spans, forms, out, wide),
        reads,
        len,
    )])
}

crate::rule!("map", propose);
