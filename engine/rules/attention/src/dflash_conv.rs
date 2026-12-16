//! Fused dynamic grouped causal convolution for DFlash2.

use tessera_codegen::prelude::*;
use tessera_graph::{Op, Stage, View};
use tessera_lower::form::{Load as Stored, plain, writable};
use tessera_lower::{Draft, Extent, Kernel, Source, T, Term, Tree};

const WIDE: u32 = 4;

tessera_kernel_registry::knob_table! {
    kernel "dflash_conv";
    vec = WIDE as usize, knob 1..=4;
}

/// One thread per channel or quad across `(picks, block, hidden)`.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn dflash_conv(
    #[form(x_form)] x: Buf<Dyn>,
    #[form(b_form)] base: Buf<Dyn>,
    #[form(d_form)] delta: Buf<Dyn>,
    #[form(out_form)] mut out: BufMut<Dyn>,
    picks: u32,
    block: u32,
    groups: u32,
    gs: u32,
    taps: u32,
    base_off: u32,
    delta_stride: u32,
    delta_off: u32,
    #[build] x_form: &'static dyn Stored,
    #[build] b_form: &'static dyn Stored,
    #[build] d_form: &'static dyn Stored,
    #[build] out_form: &'static dyn Stored,
    #[build] wide: bool,
) {
    let hidden = groups * gs;
    if wide {
        let h4 = hidden / WIDE;
        if gid() >= picks * block * h4 {
            return;
        }
        let c4 = gid() % h4;
        let pb = gid() / h4;
        let t = pb % block;
        let p = pb / block;
        let c = c4 * WIDE;
        let g = c / gs;
        let d_base = pb * delta_stride + delta_off + g;
        let b_base = base_off + c;
        let x_p = p * block * hidden + c;
        let mut max_tap = t + 1;
        if taps < max_tap {
            max_tap = taps;
        }
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        let mut s3 = 0.0f32;
        for tap in 0..max_tap {
            let dv = delta[(d_base + tap * groups) as u64];
            let bv = base.load4((b_base + tap * hidden) as u64);
            let xv = x.load4((x_p + (t - tap) * hidden) as u64);
            s0 += (bv.x + dv) * xv.x;
            s1 += (bv.y + dv) * xv.y;
            s2 += (bv.z + dv) * xv.z;
            s3 += (bv.w + dv) * xv.w;
        }
        let mut o = F32x4::zero();
        o.x = s0;
        o.y = s1;
        o.z = s2;
        o.w = s3;
        out.store4((gid() * WIDE) as u64, o);
    } else {
        if gid() >= picks * block * hidden {
            return;
        }
        let c = gid() % hidden;
        let pb = gid() / hidden;
        let t = pb % block;
        let p = pb / block;
        let g = c / gs;
        let d_base = pb * delta_stride + delta_off + g;
        let b_base = base_off + c;
        let x_p = p * block * hidden + c;
        let mut max_tap = t + 1;
        if taps < max_tap {
            max_tap = taps;
        }
        let mut s = 0.0f32;
        for tap in 0..max_tap {
            let dv = delta[(d_base + tap * groups) as u64];
            let bv = base[(b_base + tap * hidden) as u64];
            let xv = x[(x_p + (t - tap) * hidden) as u64];
            s += (bv + dv) * xv;
        }
        out[gid() as u64] = s;
    }
}

/// Fused grouped causal conv over `[picks, block, groups, gs]`.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    dflash_conv(self.x_form, self.b_form, self.d_form, self.out_form, self.wide),
    name = "dflash_conv",
    threads = if self.wide {
        self.picks.times(self.block * self.groups * (self.gs / WIDE as usize))
    } else {
        self.picks.times(self.block * self.groups * self.gs)
    },
    work = self.picks.most() * self.block * self.groups * self.gs * self.taps * 2,
    accepts = conv_accepts,
    emits = form.name() == self.out_form.name(),
    source = conv_source,
)]
struct DFlashConv {
    picks: Extent,
    block: usize,
    groups: usize,
    gs: usize,
    taps: usize,
    base_off: usize,
    delta_stride: usize,
    delta_off: usize,
    x_form: &'static dyn Stored,
    b_form: &'static dyn Stored,
    d_form: &'static dyn Stored,
    out_form: &'static dyn Stored,
    wide: bool,
}

fn conv_accepts(k: &DFlashConv, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == k.x_form.name(),
        1 => form.name() == k.b_form.name(),
        2 => form.name() == k.d_form.name(),
        _ => false,
    }
}

fn conv_source(k: &DFlashConv) -> Source {
    let body = dflash_conv_ir(k.x_form, k.b_form, k.d_form, k.out_form, k.wide);
    let tag = if k.wide { "_x4" } else { "" };
    let names = (
        k.x_form.name(),
        k.b_form.name(),
        k.d_form.name(),
        k.out_form.name(),
    );
    let entry = match names {
        ("f32", "f32", "f32", "f32") => format!("plan_dflash_conv{tag}"),
        (xf, bf, df, of) => format!("plan_dflash_conv{tag}_{xf}_{bf}_{df}_{of}"),
    };
    Source::named(body, entry)
}

fn strip_reshapes(tree: &Tree, mut id: T) -> T {
    while matches!(tree.node(id).term, Term::Op(Op::View(View::Reshape(_)))) {
        id = tree.node(id).args[0];
    }
    id
}

fn match_slice(tree: &Tree, id: T, axis: u32, start: usize, len: usize) -> Option<T> {
    let Term::Op(Op::View(View::Slice {
        axis: a,
        start: s,
        len: l,
    })) = &tree.node(id).term
    else {
        return None;
    };
    if *a == axis && tree.eval(s) == Some(start as u64) && tree.eval(l) == Some(len as u64) {
        Some(tree.node(id).args[0])
    } else {
        None
    }
}

fn match_expand(tree: &Tree, id: T, axis: u32) -> Option<T> {
    match &tree.node(id).term {
        Term::Op(Op::View(View::Expand { axis: a, .. })) if *a == axis => {
            Some(tree.node(id).args[0])
        }
        _ => None,
    }
}

fn match_permute(tree: &Tree, id: T, expect: &[u32]) -> Option<T> {
    match &tree.node(id).term {
        Term::Op(Op::View(View::Permute(order))) if order == expect => Some(tree.node(id).args[0]),
        _ => None,
    }
}

fn match_base(tree: &Tree, id: T, tap: usize) -> Option<(T, usize)> {
    let cur = match_expand(tree, id, 1)?;
    let cur = match_expand(tree, cur, 0)?;
    let cur = strip_reshapes(tree, cur);
    let cur = match_slice(tree, cur, 1, tap, 1)?;
    let Term::Op(Op::View(View::Slice {
        axis: 0,
        start,
        len,
    })) = &tree.node(cur).term
    else {
        return None;
    };
    if tree.eval(len) != Some(1) {
        return None;
    }
    let side = tree.eval(start)? as usize;
    Some((tree.node(cur).args[0], side))
}

fn match_delta(tree: &Tree, id: T, tap: usize) -> Option<T> {
    let cur = match_expand(tree, id, 3)?;
    let cur = strip_reshapes(tree, cur);
    match_slice(tree, cur, 1, tap, 1)
}

fn match_shifted(tree: &Tree, id: T, tap: usize, block: usize, x_src: T) -> bool {
    let cur = strip_reshapes(tree, id);
    if tap == 0 {
        return cur == x_src;
    }
    if tap >= block {
        return matches!(tree.node(cur).term, Term::Stage(Stage::Scale(s)) if s == 0.0)
            && strip_reshapes(tree, tree.node(cur).args[0]) == x_src;
    }
    let Some(cat) = match_permute(tree, cur, &[0, 2, 1]) else {
        return false;
    };
    if tree.node(cat).term != Term::Op(Op::View(View::Concat)) {
        return false;
    }
    let [left, right] = tree.node(cat).args[..] else {
        return false;
    };
    let Some(zeros) = match_permute(tree, left, &[0, 2, 1]) else {
        return false;
    };
    if !matches!(tree.node(zeros).term, Term::Stage(Stage::Scale(s)) if s == 0.0) {
        return false;
    }
    let Some(z_x) = match_slice(tree, tree.node(zeros).args[0], 1, 0, tap) else {
        return false;
    };
    let Some(prev) = match_permute(tree, right, &[0, 2, 1]) else {
        return false;
    };
    let Some(p_x) = match_slice(tree, prev, 1, 0, block - tap) else {
        return false;
    };
    strip_reshapes(tree, z_x) == x_src && strip_reshapes(tree, p_x) == x_src
}

fn peel_base(tree: &Tree, id: T) -> T {
    if matches!(tree.node(id).term, Term::Stage(Stage::Scale(s)) if s == 1.0) {
        let src = tree.node(id).args[0];
        if matches!(tree.node(src).form.name(), "f32" | "bf16") {
            return src;
        }
    }
    id
}

fn peel_delta(tree: &Tree, id: T, pb_max: usize, taps: usize, groups: usize) -> (T, usize, usize) {
    let cur = strip_reshapes(tree, id);
    if let Term::Op(Op::View(View::Slice {
        axis: 1,
        start,
        len,
    })) = &tree.node(cur).term
        && tree.eval(len) == Some(1)
        && let Some(side) = tree.eval(start)
    {
        let coeff = tree.node(cur).args[0];
        let c_shape = &tree.node(coeff).shape;
        if c_shape.len() == 4
            && c_shape[0] == pb_max
            && c_shape[2] == taps
            && c_shape[3] == groups
            && (side as usize) < c_shape[1]
            && matches!(tree.node(coeff).form.name(), "f32" | "bf16")
        {
            return (coeff, c_shape[1], side as usize);
        }
    }
    (id, 1, 0)
}

fn collect_terms(tree: &Tree, at: T) -> Option<Vec<T>> {
    let mut terms = Vec::new();
    let mut cur = at;
    loop {
        let node = tree.node(cur);
        match node.term {
            Term::Stage(Stage::Add) => {
                let [lhs, rhs] = node.args[..] else {
                    return None;
                };
                terms.push(rhs);
                cur = lhs;
            }
            Term::Stage(Stage::Mul) => {
                terms.push(cur);
                break;
            }
            _ => return None,
        }
    }
    terms.reverse();
    Some(terms)
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    if !matches!(node.term, Term::Stage(Stage::Add | Stage::Mul)) || node.shape.len() != 4 {
        return None;
    }
    let [
        picks,
        Extent::Fixed(block),
        Extent::Fixed(groups),
        Extent::Fixed(gs),
    ] = node.extents[..]
    else {
        return None;
    };
    let hidden = groups.checked_mul(gs)?;
    if block == 0 || hidden == 0 {
        return None;
    }
    let terms = collect_terms(tree, at)?;
    let taps = terms.len();
    let mut base_in = None;
    let mut base_side = 0usize;
    let mut delta_in = None;
    let mut x_src = None;
    for (tap, &term) in terms.iter().enumerate() {
        let tn = tree.node(term);
        if tn.term != Term::Stage(Stage::Mul) {
            return None;
        }
        let [bd, shifted] = tn.args[..] else {
            return None;
        };
        if tree.node(bd).term != Term::Stage(Stage::Add) {
            return None;
        }
        let [b_id, d_id] = tree.node(bd).args[..] else {
            return None;
        };
        let (b_src, side) = match_base(tree, b_id, tap)?;
        let d_src = match_delta(tree, d_id, tap)?;
        if tap == 0 {
            let x0 = strip_reshapes(tree, shifted);
            if tree.elements(x0) != picks.most() * block * hidden {
                return None;
            }
            base_in = Some(b_src);
            base_side = side;
            delta_in = Some(d_src);
            x_src = Some(x0);
        } else {
            if base_in != Some(b_src) || base_side != side || delta_in != Some(d_src) {
                return None;
            }
            if !match_shifted(tree, shifted, tap, block, x_src?) {
                return None;
            }
        }
    }
    let (x_src, base_raw, delta_raw) = (x_src?, base_in?, delta_in?);
    let b_shape = &tree.node(base_raw).shape;
    let d_shape = &tree.node(delta_raw).shape;
    let pb_max = picks.most() * block;
    if b_shape.len() != 3
        || base_side >= b_shape[0]
        || b_shape[1] != taps
        || b_shape[2] != hidden
        || d_shape != &[pb_max, taps, groups]
    {
        return None;
    }
    let base_src = peel_base(tree, base_raw);
    let (delta_src, delta_sides, delta_side) = peel_delta(tree, delta_raw, pb_max, taps, groups);
    let target = crate::plan_target(tree, pb_max);
    let wide =
        Tune::at(&tree.knobs, target).vec() == WIDE as usize && gs.is_multiple_of(WIDE as usize);
    let kernel = DFlashConv {
        picks,
        block,
        groups,
        gs,
        taps,
        base_off: base_side * taps * hidden,
        delta_stride: delta_sides * taps * groups,
        delta_off: delta_side * taps * groups,
        x_form: plain(tree.node(x_src).form),
        b_form: plain(tree.node(base_src).form),
        d_form: plain(tree.node(delta_src).form),
        out_form: writable(node.form),
        wide,
    };
    let out_len = pb_max * hidden;
    Some(vec![
        Draft::new(kernel, [x_src, base_src, delta_src], out_len).choice(0),
    ])
}

tessera_lower::rule!("dflash_conv", propose);
