//! Fused 4-axis adjacent-pair RoPE over contiguous last-axis slices.

use tessera_codegen::prelude::*;
use tessera_graph::{DType, Op, Pairs, Stage, View};
use tessera_lower::form::{Load as Stored, plain, writable};
use tessera_lower::{Arg, Draft, Home, Kernel, Launch, Load, Shape, Source, Step, T, Term, Tree};

const WIDE: u32 = 4;

#[kernel]
#[allow(clippy::too_many_arguments)]
fn multi_rope4(
    #[form(in_form)] x: Buf<Dyn>,
    pos0: Buf<U32>,
    pos1: Buf<U32>,
    pos2: Buf<U32>,
    pos3: Buf<U32>,
    #[form(out_form)] mut out: BufMut<Dyn>,
    positions: u32,
    heads: u32,
    w0: u32,
    w1: u32,
    w2: u32,
    w3: u32,
    log0: f32,
    log1: f32,
    log2: f32,
    log3: f32,
    #[build] in_form: &'static dyn Stored,
    #[build] out_form: &'static dyn Stored,
) {
    let total_w = w0 + w1 + w2 + w3;
    let tasks = total_w / WIDE;
    if gid() >= positions * heads * tasks {
        return;
    }
    let row_head = gid() / tasks;
    let task = gid() - row_head * tasks;
    let p = row_head / heads;
    let c = task * WIDE;
    let mut pos_f = 0.0f32;
    let mut local_c = c;
    let mut log_step = log0;
    if c < w0 {
        pos_f = pos0[p as u64] as f32;
        local_c = c;
        log_step = log0;
    } else if c < w0 + w1 {
        pos_f = pos1[p as u64] as f32;
        local_c = c - w0;
        log_step = log1;
    } else if c < w0 + w1 + w2 {
        pos_f = pos2[p as u64] as f32;
        local_c = c - (w0 + w1);
        log_step = log2;
    } else {
        pos_f = pos3[p as u64] as f32;
        local_c = c - (w0 + w1 + w2);
        log_step = log3;
    }
    let pair = local_c / 2;
    let a0 = pos_f * exp(pair as f32 * log_step);
    let a1 = pos_f * exp((pair + 1) as f32 * log_step);
    let c0 = cos(a0);
    let s0 = sin(a0);
    let c1 = cos(a1);
    let s1 = sin(a1);
    let at = row_head as u64 * total_w as u64 + c as u64;
    let v = x.load4(at);
    out.store4(
        at,
        F32x4::new(
            v.x * c0 - v.y * s0,
            v.x * s0 + v.y * c0,
            v.z * c1 - v.w * s1,
            v.z * s1 + v.w * c1,
        ),
    );
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "multi_rope4",
    sizes = [self.positions, self.heads, self.widths[0] + self.widths[1] + self.widths[2] + self.widths[3]],
    work = self.positions * self.heads * (self.widths[0] + self.widths[1] + self.widths[2] + self.widths[3]),
    accepts = mr_accepts,
    emits = form.name() == self.out_form.name(),
    source = mr_source(self),
    launches = mr_launches,
    load = mr_load,
    unproven,
)]
struct MultiRope4 {
    positions: usize,
    heads: usize,
    widths: [usize; 4],
    theta: f32,
    in_form: &'static dyn Stored,
    out_form: &'static dyn Stored,
}

fn mr_accepts(k: &MultiRope4, input: usize, form: &dyn Stored) -> bool {
    if input == 0 {
        form.name() == k.in_form.name()
    } else {
        form.name() == "u32"
    }
}

fn mr_source(k: &MultiRope4) -> Source {
    let body = multi_rope4_ir(k.in_form, k.out_form);
    let entry = format!(
        "plan_multi_rope4_{}_{}",
        k.in_form.name(),
        k.out_form.name()
    );
    Source::named(body, entry)
}

fn mr_threads(k: &MultiRope4) -> usize {
    let total_w: usize = k.widths.iter().sum();
    k.positions * k.heads * (total_w / WIDE as usize)
}

fn mr_launches(k: &MultiRope4, step: &Step) -> Vec<Launch> {
    let mut args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.read(3),
        step.read(4),
        step.out(),
        Arg::count(k.positions),
        Arg::count(k.heads),
    ];
    for w in k.widths {
        args.push(Arg::count(w));
    }
    for w in k.widths {
        let log_step = (-2.0 * (k.theta as f64).ln() / w as f64) as f32;
        args.push(Arg::value(&log_step));
    }
    vec![Launch {
        args,
        shape: Shape::Line(mr_threads(k)),
    }]
}

fn mr_load(k: &MultiRope4, len: usize) -> Option<Load> {
    let x_b = k.in_form.bytes(len) as f64;
    let pos_b = (k.positions * 4) as f64;
    let out_b = k.out_form.bytes(len) as f64;
    let mut load = Load {
        threads: mr_threads(k),
        group: 256,
        trips: 1.0,
        reads: vec![x_b, pos_b, pos_b, pos_b, pos_b],
        written: out_b,
        ..Default::default()
    };
    load.trip.float = 16.0;
    load.trip.special = 6.0;
    Some(load)
}

fn plain_float(tree: &Tree, t: T) -> bool {
    let n = tree.node(t);
    n.form.dtype().is_float()
        && !matches!(
            n.term,
            Term::Leaf(Home::Weight(_) | Home::Part(..)) | Term::Op(Op::Append(_))
        )
}

/// Parses `rope(slice(src, last_axis, off, w), pos)` with adjacent pairs.
fn parse_arm(tree: &Tree, t: T) -> Option<(T, T, usize, usize, f32)> {
    if tree.root(t) {
        return None;
    }
    let rope_node = tree.node(t);
    let Term::Stage(Stage::Rope {
        theta,
        pairs: Pairs::Adjacent,
        turned,
    }) = rope_node.term
    else {
        return None;
    };
    let [rot_in, pos_t] = rope_node.args[..] else {
        return None;
    };
    if tree.node(pos_t).form.dtype() != DType::U32 || tree.root(rot_in) {
        return None;
    }
    let w = *rope_node.shape.last()?;
    if w == 0 || !w.is_multiple_of(WIDE as usize) {
        return None;
    }
    if turned.is_some_and(|t| t as usize != w / 2) {
        return None;
    }
    let Term::Op(Op::View(View::Slice { axis, start, .. })) = &tree.node(rot_in).term else {
        return None;
    };
    let parent = tree.node(rot_in).args[0];
    let rank = tree.node(parent).shape.len();
    if *axis as usize + 1 != rank || !plain_float(tree, parent) {
        return None;
    }
    let off = start.value(&tree.g.dims, &|n| tree.size(n))? as usize;
    Some((parent, pos_t, off, w, theta))
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    if node.term != Term::Op(Op::View(View::Concat)) || !node.form.dtype().is_float() {
        return None;
    }
    let [c2, r3] = node.args[..] else {
        return None;
    };
    if tree.root(c2) || tree.node(c2).term != Term::Op(Op::View(View::Concat)) {
        return None;
    }
    let [c1, r2] = tree.node(c2).args[..] else {
        return None;
    };
    if tree.root(c1) || tree.node(c1).term != Term::Op(Op::View(View::Concat)) {
        return None;
    }
    let [r0, r1] = tree.node(c1).args[..] else {
        return None;
    };
    let a0 = parse_arm(tree, r0)?;
    let a1 = parse_arm(tree, r1)?;
    let a2 = parse_arm(tree, r2)?;
    let a3 = parse_arm(tree, r3)?;
    let src = a0.0;
    let theta = a0.4;
    if a1.0 != src || a2.0 != src || a3.0 != src {
        return None;
    }
    if a1.4 != theta || a2.4 != theta || a3.4 != theta {
        return None;
    }
    let widths = [a0.3, a1.3, a2.3, a3.3];
    if a0.2 != 0
        || a1.2 != widths[0]
        || a2.2 != widths[0] + widths[1]
        || a3.2 != widths[0] + widths[1] + widths[2]
    {
        return None;
    }
    let total_w: usize = widths.iter().sum();
    if *tree.node(src).shape.last()? != total_w || *node.shape.last()? != total_w {
        return None;
    }
    let positions = tree.elements(a0.1);
    if positions == 0
        || tree.elements(a1.1) != positions
        || tree.elements(a2.1) != positions
        || tree.elements(a3.1) != positions
    {
        return None;
    }
    let len = tree.elements(at);
    if len == 0 || tree.elements(src) != len || !len.is_multiple_of(positions * total_w) {
        return None;
    }
    let heads = len / (positions * total_w);
    let kernel = MultiRope4 {
        positions,
        heads,
        widths,
        theta,
        in_form: plain(tree.node(src).form),
        out_form: writable(node.form),
    };
    Some(vec![Draft::new(kernel, [src, a0.1, a1.1, a2.1, a3.1], len)])
}

tessera_lower::rule!("multi_rope4", propose);
