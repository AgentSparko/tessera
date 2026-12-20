//! Fused Metal multi-stream wide-residual lowering rules.

use crate::form_bf16;
use tessera_graph::{Act, Op, Order, Stage, View};
use tessera_lower::form::{Load as Stored, writable};
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Needs, Ops, Shape, Step, T, Term, Tree, load_key,
    plan_target,
};

const MAX_STREAMS: usize = 8;
const DECODE_THREADS: usize = 64;
const DECODE_MAX_ROWS: usize = 8;

crate::metal_module! {
    kernel = "wide_residual_metal",
    file = "wide_residual_metal/wide_residual_metal.metal",
    rule = "metal_wide_residual",
    check = propose,
    define = threads: MWR_THREADS = 256, knob 32..=1024,
    entries {
        threads = 768, chip "applegpu_g17d";
    }
}

#[derive(Clone, Copy, Debug)]
struct WriteGate {
    scale: f32,
    forget: f32,
}

#[derive(Clone, Copy, Debug)]
enum OpKind {
    Mix,
    MixNorm(f32),
    Update(WriteGate),
    FusedNorm(WriteGate, f32, bool),
    FusedNorm2(WriteGate, f32, f32, bool),
}

/// Fused Metal wide-residual stream read, write, and RMSNorm kernel.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.meta().0,
    sizes = [self.rows, self.streams, self.dim],
    work = self.work_count(),
    guess = self.guess_cost(),
    order = Order::PerConfig,
    accepts = self.check_input(input, form),
    emits = self.check_output(0, form),
    emits_at = self.check_output(output, form),
    needs = Needs::metal(self.threads(), self.smem_bytes()),
    source = PORT.source(self.tune, self.meta().1),
    launches = MetalWide::build_launches,
    load = MetalWide::model_load,
    load_key = self.cache_key(),
)]
struct MetalWide {
    kind: OpKind,
    rows: usize,
    streams: usize,
    dim: usize,
    mask: u16,
    tune: base::Tune,
}

impl MetalWide {
    const TABLE: [(&'static str, &'static str, usize); 5] = [
        ("metal_wide_read", "mwr_read", 2),
        ("metal_wide_read_norm", "mwr_read_norm", 3),
        ("metal_wide_write", "mwr_write", 4),
        ("metal_wide_write_read_norm", "mwr_wr_norm", 6),
        ("metal_wide_write_read_norm2", "mwr_wr_norm2", 8),
    ];

    fn tag(&self) -> usize {
        match self.kind {
            OpKind::Mix => 0,
            OpKind::MixNorm(_) => 1,
            OpKind::Update(_) => 2,
            OpKind::FusedNorm(..) => 3,
            OpKind::FusedNorm2(..) => 4,
        }
    }

    fn meta(&self) -> (&'static str, &'static str, usize) {
        Self::TABLE[self.tag()]
    }

    fn is_norm(&self) -> bool {
        matches!(
            self.kind,
            OpKind::MixNorm(_) | OpKind::FusedNorm(..) | OpKind::FusedNorm2(..)
        )
    }

    fn emits_streams(&self) -> bool {
        matches!(
            self.kind,
            OpKind::FusedNorm(_, _, true) | OpKind::FusedNorm2(_, _, _, true)
        )
    }

    fn threads(&self) -> usize {
        let base = self.tune.threads();
        if self.is_norm() {
            base
        } else if self.rows <= DECODE_MAX_ROWS {
            DECODE_THREADS.min(base)
        } else {
            base
        }
    }

    fn smem_bytes(&self) -> usize {
        let warps = self.tune.threads().div_ceil(32);
        match self.kind {
            OpKind::FusedNorm2(..) => warps * 8,
            _ if self.is_norm() => warps * 4,
            _ => 0,
        }
    }

    fn work_count(&self) -> usize {
        let s = self.rows * self.streams * self.dim;
        match self.kind {
            OpKind::Mix => s * 2,
            OpKind::MixNorm(_) => s * 2 + self.rows * self.dim * 3,
            OpKind::Update(_) => s * 3,
            OpKind::FusedNorm(..) => s * 5 + self.rows * self.dim * 3,
            OpKind::FusedNorm2(..) => s * 7 + self.rows * self.dim * 6,
        }
    }

    fn guess_cost(&self) -> f64 {
        match self.kind {
            OpKind::FusedNorm(..) => GUESS * 0.04,
            OpKind::FusedNorm2(..) => GUESS * 0.05,
            _ => GUESS * 0.1,
        }
    }

    fn cache_key(&self) -> u64 {
        load_key((
            self.tag() as u8,
            self.rows,
            self.streams,
            self.dim,
            self.mask,
            self.emits_streams(),
            self.threads(),
            self.tune,
        ))
    }

    fn bit_bf16(&self, bit: usize) -> bool {
        ((self.mask >> bit) & 1) != 0
    }

    fn bytes(&self, bit: usize, elems: usize) -> f64 {
        let w = if self.bit_bf16(bit) { 2 } else { 4 };
        (w * elems) as f64
    }

    fn check_input(&self, idx: usize, form: &dyn Stored) -> bool {
        idx < self.meta().2 && form_bf16(form) == Some(self.bit_bf16(idx))
    }

    fn check_output(&self, idx: usize, form: &dyn Stored) -> bool {
        let valid = match self.kind {
            OpKind::FusedNorm(_, _, emit) => idx == 0 || (emit && idx == 1),
            OpKind::FusedNorm2(_, _, _, emit) => idx == 0 || idx == 1 || (emit && idx == 2),
            _ => idx == 0,
        };
        valid && form_bf16(form) == Some(self.bit_bf16(self.meta().2 + idx))
    }

    fn build_launches(&self, step: &Step) -> Vec<Launch> {
        let threads = self.threads();
        let blocks = (self.dim / 4).div_ceil(threads).max(1);
        let mask_arg = Arg::count(usize::from(self.mask));
        let (args, shape) = match self.kind {
            OpKind::Mix => (
                vec![
                    step.read(0),
                    step.read(1),
                    step.out(),
                    Arg::count(self.rows),
                    Arg::count(self.streams),
                    Arg::count(self.dim),
                    mask_arg,
                ],
                Shape::Grid {
                    across: blocks,
                    down: self.rows,
                    threads,
                },
            ),
            OpKind::MixNorm(eps) => (
                vec![
                    step.read(0),
                    step.read(1),
                    step.read(2),
                    step.out(),
                    Arg::count(self.rows),
                    Arg::count(self.streams),
                    Arg::count(self.dim),
                    Arg::value(&eps),
                    mask_arg,
                ],
                Shape::Grid {
                    across: self.rows,
                    down: 1,
                    threads,
                },
            ),
            OpKind::Update(g) => (
                vec![
                    step.read(0),
                    step.read(1),
                    step.read(2),
                    step.read(3),
                    step.out(),
                    Arg::count(self.rows),
                    Arg::count(self.streams),
                    Arg::count(self.dim),
                    Arg::value(&g.scale),
                    Arg::value(&g.forget),
                    mask_arg,
                ],
                Shape::Grid {
                    across: blocks,
                    down: self.rows,
                    threads,
                },
            ),
            OpKind::FusedNorm(g, eps, emit) => {
                let s_out = if emit { step.out_at(1) } else { step.out_at(0) };
                (
                    vec![
                        step.read(0),
                        step.read(1),
                        step.read(2),
                        step.read(3),
                        step.read(4),
                        step.read(5),
                        step.out_at(0),
                        s_out,
                        Arg::count(self.rows),
                        Arg::count(self.streams),
                        Arg::count(self.dim),
                        Arg::value(&g.scale),
                        Arg::value(&g.forget),
                        Arg::value(&eps),
                        Arg::count(usize::from(emit)),
                        mask_arg,
                    ],
                    Shape::Grid {
                        across: self.rows,
                        down: 1,
                        threads,
                    },
                )
            }
            OpKind::FusedNorm2(g, eps_a, eps_b, emit) => {
                let s_out = if emit { step.out_at(2) } else { step.out_at(0) };
                (
                    vec![
                        step.read(0),
                        step.read(1),
                        step.read(2),
                        step.read(3),
                        step.read(4),
                        step.read(5),
                        step.read(6),
                        step.read(7),
                        step.out_at(1),
                        step.out_at(0),
                        s_out,
                        Arg::count(self.rows),
                        Arg::count(self.streams),
                        Arg::count(self.dim),
                        Arg::value(&g.scale),
                        Arg::value(&g.forget),
                        Arg::value(&eps_a),
                        Arg::value(&eps_b),
                        Arg::count(usize::from(emit)),
                        mask_arg,
                    ],
                    Shape::Grid {
                        across: self.rows,
                        down: 1,
                        threads,
                    },
                )
            }
        };
        vec![Launch { args, shape }]
    }

    fn model_load(&self, _: usize) -> Option<Load> {
        let threads = self.threads();
        let blocks_x = (self.dim / 4).div_ceil(threads).max(1);
        let s_elems = self.rows * self.streams * self.dim;
        let u_elems = self.rows * self.dim;
        let rd_s = self.bytes(0, s_elems);
        let (reads, written, groups) = match self.kind {
            OpKind::Mix => (rd_s, self.bytes(2, u_elems), blocks_x * self.rows),
            OpKind::MixNorm(_) => (
                rd_s + self.bytes(2, self.dim),
                self.bytes(3, u_elems),
                self.rows,
            ),
            OpKind::Update(_) => (
                rd_s + self.bytes(1, u_elems),
                self.bytes(4, s_elems),
                blocks_x * self.rows,
            ),
            OpKind::FusedNorm(_, _, emit) => {
                let wr_s = if emit { self.bytes(7, s_elems) } else { 0.0 };
                (
                    rd_s + self.bytes(1, u_elems) + self.bytes(5, self.dim),
                    self.bytes(6, u_elems) + wr_s,
                    self.rows,
                )
            }
            OpKind::FusedNorm2(_, _, _, emit) => {
                let wr_s = if emit { self.bytes(10, s_elems) } else { 0.0 };
                (
                    rd_s + self.bytes(1, u_elems)
                        + self.bytes(5, self.dim)
                        + self.bytes(7, self.dim),
                    self.bytes(8, u_elems) + self.bytes(9, u_elems) + wr_s,
                    self.rows,
                )
            }
        };
        Some(Load {
            threads: groups * threads,
            group: threads,
            trips: blocks_x as f64,
            trip: Ops {
                float: (self.streams * 8) as f64,
                loads: (self.streams + 1) as f64,
                stores: (self.streams + 1) as f64,
                ..Ops::default()
            },
            reads: vec![reads],
            written,
            flight: 8.0,
            group_bytes: self.smem_bytes() as f64,
        })
    }
}

fn peel_broadcast(tree: &Tree, mut id: T) -> T {
    while !tree.root(id) {
        let Term::Op(Op::View(View::Reshape(_) | View::Expand { .. })) = tree.node(id).term else {
            break;
        };
        id = tree.node(id).args[0];
    }
    id
}

fn parse_shape(shape: &[usize]) -> Option<[usize; 3]> {
    let (&dim, rest) = shape.split_last()?;
    let (&streams, lead) = rest.split_last()?;
    let rows: usize = lead.iter().product();
    let valid = (2..=MAX_STREAMS).contains(&streams)
        && dim > 0
        && dim.is_multiple_of(4)
        && rows > 0
        && u32::try_from(rows).is_ok()
        && u32::try_from(dim).is_ok();
    valid.then_some([rows, streams, dim])
}

fn mask_for(tree: &Tree, inputs: &[T], outputs: &[T]) -> Option<u16> {
    let mut out = 0u16;
    for (bit, &id) in inputs.iter().enumerate() {
        if form_bf16(tree.node(id).form)? {
            out |= 1u16 << bit;
        }
    }
    for (idx, &id) in outputs.iter().enumerate() {
        if form_bf16(writable(tree.node(id).form))? {
            out |= 1u16 << (inputs.len() + idx);
        }
    }
    Some(out)
}

fn peel_sigmoid(tree: &Tree, id: T) -> Option<T> {
    if tree.root(id) || tree.node(id).term != Term::Stage(Stage::Act(Act::Sigmoid)) {
        return None;
    }
    Some(tree.node(id).args[0])
}

#[derive(Clone, Copy)]
struct ReadSite {
    streams_in: T,
    read_logit: T,
    dims: [usize; 3],
}

fn find_read(tree: &Tree, at: T) -> Option<ReadSite> {
    let node = tree.node(at);
    let Term::Op(Op::Mix(axis)) = node.term else {
        return None;
    };
    let [streams_in, weights] = node.args[..] else {
        return None;
    };
    let shape = &tree.node(streams_in).shape;
    let dims = parse_shape(shape)?;
    if axis as usize + 2 != shape.len() || tree.root(weights) {
        return None;
    }
    let sig = peel_broadcast(tree, weights);
    if tree.node(sig).shape != [dims[1]] {
        return None;
    }
    let read_logit = peel_sigmoid(tree, sig)?;
    (tree.node(read_logit).shape == [dims[1]]).then_some(ReadSite {
        streams_in,
        read_logit,
        dims,
    })
}

struct WriteSite {
    streams_in: T,
    update: T,
    write_logit: T,
    retention_logit: T,
    dims: [usize; 3],
    gate: WriteGate,
}

fn peel_ret(tree: &Tree, id: T, streams: usize) -> Option<(T, f32)> {
    let shifted = peel_broadcast(tree, id);
    if tree.root(shifted) || tree.node(shifted).shape != [streams] {
        return None;
    }
    let Term::Stage(Stage::Shift(bias)) = tree.node(shifted).term else {
        return None;
    };
    if (bias - 1.0).abs() > 1e-6 {
        return None;
    }
    let scaled = tree.node(shifted).args[0];
    if tree.root(scaled) {
        return None;
    }
    let Term::Stage(Stage::Scale(neg_forget)) = tree.node(scaled).term else {
        return None;
    };
    let neg = peel_sigmoid(tree, tree.node(scaled).args[0])?;
    if tree.root(neg) {
        return None;
    }
    let Term::Stage(Stage::Scale(sign)) = tree.node(neg).term else {
        return None;
    };
    if (sign + 1.0).abs() > 1e-6 {
        return None;
    }
    let logit = tree.node(neg).args[0];
    (tree.node(logit).shape == [streams]).then_some((logit, -neg_forget))
}

fn peel_gate(tree: &Tree, id: T, streams: usize) -> Option<(T, f32)> {
    let scaled = peel_broadcast(tree, id);
    if tree.root(scaled) || tree.node(scaled).shape != [streams] {
        return None;
    }
    let Term::Stage(Stage::Scale(w_scale)) = tree.node(scaled).term else {
        return None;
    };
    let logit = peel_sigmoid(tree, tree.node(scaled).args[0])?;
    (tree.node(logit).shape == [streams]).then_some((logit, w_scale))
}

fn peel_upd(tree: &Tree, id: T, rank: usize, rows: usize, dim: usize) -> Option<T> {
    if tree.root(id) {
        return None;
    }
    let Term::Op(Op::View(View::Expand { axis, .. })) = tree.node(id).term else {
        return None;
    };
    if axis as usize + 2 != rank {
        return None;
    }
    let reshaped = tree.node(id).args[0];
    if tree.root(reshaped)
        || !matches!(
            tree.node(reshaped).term,
            Term::Op(Op::View(View::Reshape(_)))
        )
    {
        return None;
    }
    let src = tree.node(reshaped).args[0];
    (tree.elements(src) == rows * dim && tree.node(src).shape.last() == Some(&dim)).then_some(src)
}

fn match_mul_pair<R>(tree: &Tree, id: T, mut check: impl FnMut(T, T) -> Option<R>) -> Option<R> {
    if tree.root(id) || tree.node(id).term != Term::Stage(Stage::Mul) {
        return None;
    }
    let [lhs, rhs] = tree.node(id).args[..] else {
        return None;
    };
    check(lhs, rhs).or_else(|| check(rhs, lhs))
}

fn find_write(tree: &Tree, at: T) -> Option<WriteSite> {
    let end = tree.node(at);
    if end.term != Term::Stage(Stage::Add) {
        return None;
    }
    let dims @ [rows, streams, dim] = parse_shape(&end.shape)?;
    let rank = end.shape.len();
    let [a, b] = end.args[..] else { return None };
    let try_order = |ret_term: T, upd_term: T| -> Option<WriteSite> {
        let (streams_in, retention_logit, forget) = match_mul_pair(tree, ret_term, |s, r| {
            let (logit, mf) = peel_ret(tree, r, streams)?;
            (tree.node(s).shape == end.shape).then_some((s, logit, mf))
        })?;
        let (update, write_logit, scale) = match_mul_pair(tree, upd_term, |u, w| {
            let (logit, sc) = peel_gate(tree, w, streams)?;
            let upd = peel_upd(tree, u, rank, rows, dim)?;
            Some((upd, logit, sc))
        })?;
        Some(WriteSite {
            streams_in,
            update,
            write_logit,
            retention_logit,
            dims,
            gate: WriteGate { scale, forget },
        })
    };
    try_order(a, b).or_else(|| try_order(b, a))
}

fn build_kernel(
    tree: &Tree,
    port: &'static base::Port,
    kind: OpKind,
    [rows, streams, dim]: [usize; 3],
    mask: u16,
) -> MetalWide {
    let tune = port.tune(&tree.knobs, &plan_target(tree, rows));
    MetalWide {
        kind,
        rows,
        streams,
        dim,
        mask,
        tune,
    }
}

fn propose_fused(
    tree: &Tree,
    at: T,
    rm: &ReadSite,
    (gain, eps): (T, f32),
    port: &'static base::Port,
) -> Option<Draft> {
    let wm = find_write(tree, rm.streams_in)?;
    if wm.dims != rm.dims {
        return None;
    }
    let emit = tree.root(rm.streams_in);
    let reads = [
        wm.streams_in,
        wm.update,
        wm.write_logit,
        wm.retention_logit,
        rm.read_logit,
        gain,
    ];
    let outs: &[T] = if emit { &[at, rm.streams_in] } else { &[at] };
    let mask = mask_for(tree, &reads, outs)?;
    let kind = OpKind::FusedNorm(wm.gate, eps, emit);
    let kernel = build_kernel(tree, port, kind, rm.dims, mask);
    let [rows, streams, dim] = rm.dims;
    let draft = Draft::new(kernel, reads, rows * dim).choice(1);
    Some(if emit {
        draft.also(rm.streams_in, rows * streams * dim)
    } else {
        draft
    })
}

struct SiblingRead {
    norm: T,
    read: ReadSite,
    gain: T,
    eps: f32,
}

fn find_sibling_read(tree: &Tree, at: T, mix_t: T, rm: &ReadSite) -> Option<SiblingRead> {
    let mut best: Option<SiblingRead> = None;
    for &u in tree.users(rm.streams_in) {
        if u == mix_t || u.0 >= at.0 {
            continue;
        }
        let Some(rm2) = find_read(tree, u) else {
            continue;
        };
        if rm2.streams_in != rm.streams_in || rm2.dims != rm.dims {
            continue;
        }
        for &v in tree.users(u) {
            if v.0 >= at.0 {
                continue;
            }
            let Term::Stage(Stage::RmsNorm { eps }) = tree.node(v).term else {
                continue;
            };
            if tree.node(v).args[0] != u {
                continue;
            }
            let gain = peel_broadcast(tree, tree.node(v).args[1]);
            if tree.node(gain).shape != [rm.dims[2]] {
                continue;
            }
            let cand = SiblingRead {
                norm: v,
                read: rm2,
                gain,
                eps,
            };
            if best.as_ref().is_none_or(|b| cand.norm.0 > b.norm.0) {
                best = Some(cand);
            }
        }
    }
    best
}

fn propose_fused2(
    tree: &Tree,
    at: T,
    mix_t: T,
    rm: &ReadSite,
    (gain_b, eps_b): (T, f32),
    port: &'static base::Port,
) -> Option<Draft> {
    let sib = find_sibling_read(tree, at, mix_t, rm)?;
    let wm = find_write(tree, rm.streams_in)?;
    if wm.dims != rm.dims {
        return None;
    }
    let emit = tree.root(rm.streams_in);
    let reads = [
        wm.streams_in,
        wm.update,
        wm.write_logit,
        wm.retention_logit,
        sib.read.read_logit,
        sib.gain,
        rm.read_logit,
        gain_b,
    ];
    let outs: &[T] = if emit {
        &[at, sib.norm, rm.streams_in]
    } else {
        &[at, sib.norm]
    };
    let mask = mask_for(tree, &reads, outs)?;
    let kind = OpKind::FusedNorm2(wm.gate, sib.eps, eps_b, emit);
    let kernel = build_kernel(tree, port, kind, rm.dims, mask);
    let [rows, streams, dim] = rm.dims;
    let draft = Draft::new(kernel, reads, rows * dim)
        .choice(2)
        .also(sib.norm, rows * dim);
    Some(if emit {
        draft.also(rm.streams_in, rows * streams * dim)
    } else {
        draft
    })
}

fn propose_read(tree: &Tree, at: T, port: &'static base::Port) -> Option<Vec<Draft>> {
    let end = tree.node(at);
    let (mix_t, norm) = match end.term {
        Term::Stage(Stage::RmsNorm { eps }) => {
            if tree.root(end.args[0]) {
                return None;
            }
            (end.args[0], Some((peel_broadcast(tree, end.args[1]), eps)))
        }
        _ => (at, None),
    };
    let rm = find_read(tree, mix_t)?;
    let [rows, _, dim] = rm.dims;
    if let Some((gain, eps)) = norm {
        if tree.node(gain).shape != [dim] {
            return None;
        }
        let mut drafts = Vec::with_capacity(3);
        if let Some(fused) = propose_fused(tree, at, &rm, (gain, eps), port) {
            drafts.push(fused);
        }
        if let Some(dual) = propose_fused2(tree, at, mix_t, &rm, (gain, eps), port) {
            drafts.push(dual);
        }
        let reads = [rm.streams_in, rm.read_logit, gain];
        let mask = mask_for(tree, &reads, &[at])?;
        let kernel = build_kernel(tree, port, OpKind::MixNorm(eps), rm.dims, mask);
        drafts.push(Draft::new(kernel, reads, rows * dim));
        return Some(drafts);
    }
    let reads = [rm.streams_in, rm.read_logit];
    let mask = mask_for(tree, &reads, &[at])?;
    let kernel = build_kernel(tree, port, OpKind::Mix, rm.dims, mask);
    Some(vec![Draft::new(kernel, reads, rows * dim)])
}

fn propose_write(tree: &Tree, at: T, port: &'static base::Port) -> Option<Vec<Draft>> {
    let wm = find_write(tree, at)?;
    let reads = [wm.streams_in, wm.update, wm.write_logit, wm.retention_logit];
    let mask = mask_for(tree, &reads, &[at])?;
    let kernel = build_kernel(tree, port, OpKind::Update(wm.gate), wm.dims, mask);
    let [rows, streams, dim] = wm.dims;
    Some(vec![Draft::new(kernel, reads, rows * streams * dim)])
}

fn propose(tree: &Tree, at: T, port: &'static base::Port) -> Option<Vec<Draft>> {
    propose_read(tree, at, port).or_else(|| propose_write(tree, at, port))
}
