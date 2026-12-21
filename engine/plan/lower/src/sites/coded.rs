//! A picked matmul on coded matrices, between optional rotations.

use super::Rotated;
use crate::form::Load as Stored;
use crate::tree::{T, Term, Tree};
use crate::{Arg, Launch, Load, Read, Shape, Step};
use tessera_graph::{Act, Op, Select, Stage, View};

/// Each output row multiplies by the coded matrix it picks.
#[derive(Clone, Copy, Debug)]
pub struct Coded {
    pub rows: usize,
    pub n: usize,
    pub k: usize,
    /// Matrices in the set.
    pub count: usize,
    /// Output rows that share one `x` row.
    pub repeat: usize,
    /// This rank's first matrix id.
    pub first: usize,
    /// Row offset for local expert 0 in `su`/`sv`.
    pub su_first: usize,
    pub sv_first: usize,
    /// Whether per-matrix scales and rotations wrap the product.
    pub turned: bool,
    /// Post op: 1..4/7 gated/cap, 5/8 ReLU^2, 6 clamp.
    pub post: u32,
    /// Softcap or clamp ceiling when `post` uses `cap`.
    pub cap: f32,
    pub form: &'static dyn Stored,
    /// Whether `x` is stored as bf16.
    pub x_bf16: bool,
    /// Whether the output is stored as bf16.
    pub y_bf16: bool,
    /// Whether the `post` operand is stored as bf16.
    pub o_bf16: bool,
}

fn f32_or_bf16(tree: &Tree, t: T) -> Option<bool> {
    match tree.node(t).form.name() {
        "f32" => Some(false),
        "bf16" => Some(true),
        _ => None,
    }
}

fn elem(bf16: bool) -> usize {
    if bf16 { 2 } else { 4 }
}

fn named(bf16: bool, form: &dyn Stored) -> bool {
    form.name() == if bf16 { "bf16" } else { "f32" }
}

fn gather_of(tree: &Tree, t: T) -> Option<(T, T)> {
    let node = tree.node(t);
    if node.term != Term::Op(Op::Select(Select::Gather)) || tree.root(t) {
        return None;
    }
    Some((node.args[0], node.args[1]))
}

/// `clamp(x, -hi, hi)` at `at`, as `x` and `hi`.
pub(super) fn match_clamp(tree: &Tree, at: T) -> Option<(T, f32)> {
    let outer = tree.node(at);
    let inner_n = *outer.args.first()?;
    if tree.root(inner_n) {
        return None;
    }
    let (hi, lo) = match (outer.term.clone(), tree.node(inner_n).term.clone()) {
        (Term::Stage(Stage::Max(lo)), Term::Stage(Stage::Min(hi)))
        | (Term::Stage(Stage::Min(hi)), Term::Stage(Stage::Max(lo))) => (hi, lo),
        _ => return None,
    };
    if !(hi > 0.0 && hi.is_finite()) || (lo + hi).abs() > 1e-5 {
        return None;
    }
    Some((*tree.node(inner_n).args.first()?, hi))
}

/// `x` and `inv` of an unshared `tanh(x * inv)` at `t`.
fn tanh_scale(tree: &Tree, t: T) -> Option<(T, f32)> {
    let &[s] = tree.inner(t, &Term::Stage(Stage::Act(Act::Tanh)))? else {
        return None;
    };
    let Term::Stage(Stage::Scale(inv)) = tree.node(s).term else {
        return None;
    };
    (!tree.root(s)).then(|| (tree.node(s).args[0], inv))
}

fn match_softcap(tree: &Tree, at: T) -> Option<(T, f32)> {
    let Term::Stage(Stage::Scale(cap)) = tree.node(at).term else {
        return None;
    };
    let (x, inv) = tanh_scale(tree, tree.node(at).args[0])?;
    let ok = cap > 0.0 && cap.is_finite() && (inv * cap - 1.0).abs() <= 1e-5;
    ok.then_some((x, cap))
}

impl Coded {
    /// Unwraps an unshared f32/bf16 `cap * tanh(x / cap)` softcap at `at`.
    pub fn softcap(tree: &Tree, at: T) -> Option<(T, f32)> {
        if tree.root(at) {
            return None;
        }
        let (x, cap) = match_softcap(tree, at)?;
        let t = tree.node(at).args[0];
        let s = tree.node(t).args[0];
        for n in [at, t, s] {
            f32_or_bf16(tree, n)?;
        }
        Some((x, cap))
    }
}

fn match_half_softcap(tree: &Tree, at: T) -> Option<(T, f32)> {
    let Term::Stage(Stage::Scale(s)) = tree.node(at).term else {
        return None;
    };
    let prev = tree.node(at).args[0];
    if (s - 0.5).abs() < 1e-6 && !tree.root(prev) {
        return match_softcap(tree, prev);
    }
    if !(s > 0.0 && s.is_finite()) {
        return None;
    }
    let (x, inv) = tanh_scale(tree, prev)?;
    if (s * inv - 0.5).abs() > 1e-5 {
        return None;
    }
    Some((x, s * 2.0))
}

fn match_softcap_swiglu(tree: &Tree, at: T) -> Option<(T, f32)> {
    let node = tree.node(at);
    if node.term != Term::Stage(Stage::Add) {
        return None;
    }
    let (a, b) = (node.args[0], *node.args.get(1)?);
    let mul = Term::Stage(Stage::Mul);
    for (half, swung) in [(a, b), (b, a)] {
        let Some(&[m0, m1]) = tree.inner(swung, &mul) else {
            continue;
        };
        for (h_arg, t_arg) in [(m0, m1), (m1, m0)] {
            if h_arg != half {
                continue;
            }
            let Some((gate, s)) = tanh_scale(tree, t_arg) else {
                continue;
            };
            if (s - 0.5).abs() > 1e-6 {
                continue;
            }
            if let Some((g2, cap)) = match_half_softcap(tree, half)
                && g2 == gate
            {
                return Some((gate, cap));
            }
        }
    }
    None
}

impl Coded {
    fn peel_expand(tree: &Tree, x: T, k: usize) -> T {
        if tree.output(x) || tree.end(x) {
            return x;
        }
        let node = tree.node(x);
        let Term::Op(Op::View(View::Expand { axis, .. })) = node.term else {
            return x;
        };
        let exp = axis as usize;
        if node.shape.len() < 2 || exp != node.shape.len() - 2 || node.shape.last() != Some(&k) {
            return x;
        }
        let mut src = node.args[0];
        while !tree.output(src)
            && !tree.end(src)
            && matches!(tree.node(src).term, Term::Op(Op::View(View::Reshape(_))))
            && tree.node(src).shape.last() == Some(&k)
        {
            src = tree.node(src).args[0];
        }
        let rep = node.shape[exp];
        if rep > 0
            && tree.elements(src) * rep == tree.elements(x)
            && tree.node(src).form.name() == node.form.name()
            && matches!(tree.node(src).form.name(), "f32" | "bf16")
        {
            src
        } else {
            x
        }
    }

    fn pick(
        tree: &Tree,
        [orig_x, pick]: [T; 2],
        turned: bool,
        block: usize,
    ) -> Option<(Self, [T; 3])> {
        let (codes, ids) = gather_of(tree, pick)?;
        let named = |t: T, name: &str| tree.node(t).form.name() == name;
        let &[count, n, k] = tree.node(codes).shape.as_slice() else {
            return None;
        };
        let (orig_bf16, x_bf16);
        orig_bf16 = named(orig_x, "bf16");
        if !tree.leaf(codes)
            || !(orig_bf16 || named(orig_x, "f32"))
            || !named(ids, "u32")
            || !n.is_multiple_of(block)
            || !k.is_multiple_of(block)
        {
            return None;
        }
        let rows = tree.elements(ids);
        let check_rows = |t: T| {
            let (e, r) = (tree.elements(t), tree.elements(t) / k);
            (rows > 0 && e.is_multiple_of(k) && r > 0 && rows.is_multiple_of(r)).then_some(r)
        };
        check_rows(orig_x)?;
        let x = Self::peel_expand(tree, orig_x, k);
        let x_rows = check_rows(x)?;
        x_bf16 = named(x, "bf16");
        let first = tree.share(codes).and_then(|s| s.first_axis0()).unwrap_or(0);
        let site = Self {
            rows,
            n,
            k,
            count,
            repeat: rows / x_rows,
            first,
            su_first: 0,
            sv_first: 0,
            turned,
            post: 0,
            cap: 0.0,
            form: tree.node(codes).form,
            x_bf16,
            y_bf16: false,
            o_bf16: false,
        };
        Some((site, [x, codes, ids]))
    }

    fn rotated(tree: &Tree, at: T, block: usize) -> Option<(Self, Vec<T>)> {
        f32_or_bf16(tree, at)?;
        let r = tree.site::<Rotated>(at)?;
        if r.block as usize != block {
            return None;
        }
        let (su, su_ids) = gather_of(tree, r.suh)?;
        let (sv, sv_ids) = gather_of(tree, r.svh)?;
        let (mut site, [x, codes, ids]) = Self::pick(tree, [r.x, r.w], true, block)?;
        let scale = |t: T, width: usize| -> Option<usize> {
            let node = tree.node(t);
            if !tree.leaf(t)
                || node.shape.len() != 2
                || node.shape[1] != width
                || !matches!(node.form.name(), "f32" | "f16" | "b128_f16")
            {
                return None;
            }
            match tree.share(t).and_then(|s| s.first_axis0()) {
                Some(first) => (first == site.first && node.shape[0] == site.count).then_some(0),
                None => (node.shape[0] >= site.first + site.count).then_some(site.first),
            }
        };
        if su_ids != ids || sv_ids != ids {
            return None;
        }
        site.su_first = scale(su, site.k)?;
        site.sv_first = scale(sv, site.n)?;
        Some((site, vec![x, codes, ids, su, sv]))
    }

    /// The site at `at` and its reads, rotating `block` channels.
    pub fn find(tree: &Tree, at: T, block: usize) -> Option<(Self, Vec<T>)> {
        Self::find_with(tree, at, block, false)
    }

    /// Like `find`, also fusing softcap and clamp SwiGLU post-ops.
    pub fn find_capped(tree: &Tree, at: T, block: usize) -> Option<(Self, Vec<T>)> {
        Self::find_with(tree, at, block, true)
    }

    fn find_with(tree: &Tree, at: T, block: usize, softcap: bool) -> Option<(Self, Vec<T>)> {
        let y_bf16 = f32_or_bf16(tree, at)?;
        let (mut site, reads) = Self::find_any(tree, at, block, softcap)?;
        site.y_bf16 = y_bf16;
        Some((site, reads))
    }

    fn find_any(tree: &Tree, at: T, block: usize, softcap: bool) -> Option<(Self, Vec<T>)> {
        let node = tree.node(at);
        if node.term == Term::Op(Op::Matmul) {
            let (site, [x, codes, ids]) =
                Self::pick(tree, [node.args[0], node.args[1]], false, block)?;
            return Some((site, vec![x, codes, ids]));
        }
        if softcap
            && let Some((inner, cap, post)) = match_softcap(tree, at)
                .map(|(i, c)| (i, c, 3))
                .or_else(|| match_clamp(tree, at).map(|(i, c)| (i, c, 6)))
            && !tree.root(inner)
            && let Some((mut site, reads)) = Self::rotated(tree, inner, block)
        {
            site.post = post;
            site.cap = cap;
            return Some((site, reads));
        }
        if node.term != Term::Stage(Stage::Mul) {
            return None;
        }
        if let Some(found) = Self::rotated(tree, at, block) {
            return Some(found);
        }
        let (a, b) = (node.args[0], *node.args.get(1)?);
        if softcap
            && a == b
            && tree.joins_square(a)
            && tree.node(a).term == Term::Stage(Stage::Act(Act::Relu))
            && let &[inner] = tree.node(a).args.as_slice()
            && !tree.root(inner)
        {
            if let Some((mut site, reads)) = Self::rotated(tree, inner, block) {
                site.post = 5;
                return Some((site, reads));
            }
            if let Some((src, cap)) = Self::softcap(tree, inner)
                && !tree.root(src)
                && let Some((mut site, reads)) = Self::rotated(tree, src, block)
            {
                site.post = 8;
                site.cap = cap;
                return Some((site, reads));
            }
        }
        let silu = Term::Stage(Stage::Act(Act::Silu));
        for (cand, other) in [(a, b), (b, a)] {
            if cand == other || tree.root(cand) {
                continue;
            }
            let Some(o_bf16) = f32_or_bf16(tree, other) else {
                continue;
            };
            // A gated product scales by whole rows.
            let gated = tree.inner(cand, &silu).filter(|i| !tree.root(i[0]));
            let (inner, post, cap) = match gated {
                Some(&[mid]) => {
                    if softcap
                        && let Term::Stage(Stage::Min(cap)) = tree.node(mid).term
                        && cap.is_finite()
                        && let Some(&inner) = tree.node(mid).args.first()
                        && !tree.root(inner)
                    {
                        (inner, 7, cap)
                    } else {
                        (mid, 2, 0.0)
                    }
                }
                _ if softcap => match match_softcap_swiglu(tree, cand) {
                    Some((inner, cap)) => (inner, 4, cap),
                    None => (cand, 1, 0.0),
                },
                _ => (cand, 1, 0.0),
            };
            let Some((mut site, mut reads)) = Self::rotated(tree, inner, block) else {
                continue;
            };
            let want = if matches!(post, 2 | 4 | 7) {
                site.rows * site.n
            } else {
                site.n
            };
            if tree.elements(other) == want {
                site.post = post;
                site.cap = cap;
                site.o_bf16 = o_bf16;
                reads.push(other);
                return Some((site, reads));
            }
        }
        None
    }

    /// Whether this post-op reads an extra tensor (`reads[5]`).
    pub fn has_extra(self) -> bool {
        matches!(self.post, 1 | 2 | 4 | 7)
    }

    /// Reads for a prefill prep draft and its consumer draft.
    pub fn prep_pf_reads(self, reads: &[T]) -> [Vec<Read>; 2] {
        let mut prep = vec![Read::Node(reads[0]), Read::Draft(0)];
        let mut pf = vec![Read::Draft(1), Read::Node(reads[1]), Read::Draft(0)];
        if self.turned {
            prep.push(Read::Node(reads[3]));
            pf.push(Read::Node(reads[4]));
        }
        if self.has_extra() {
            pf.push(Read::Node(reads[5]));
        }
        [prep, pf]
    }

    /// Whether `input` may be stored as `form`.
    pub fn accepts(&self, input: usize, form: &dyn Stored) -> bool {
        match input {
            0 => named(self.x_bf16, form),
            1 => form.name() == self.form.name(),
            2 => form.name() == "u32",
            5 => named(self.o_bf16, form),
            _ => form.name() == "f32",
        }
    }

    /// Whether the output may be stored as `form`.
    pub fn emits(&self, form: &dyn Stored) -> bool {
        named(self.y_bf16, form)
    }

    /// Whether any activation is stored as bf16.
    pub fn any_bf16(&self) -> bool {
        self.x_bf16 || self.y_bf16 || self.o_bf16
    }

    /// `su` buffer argument, offset to local expert 0 when whole.
    pub fn su_arg(&self, step: &Step, i: usize) -> Arg {
        Arg::at(step.reads[i], self.su_first * self.k)
    }

    /// `sv` buffer argument, offset to local expert 0 when whole.
    pub fn sv_arg(&self, step: &Step, i: usize) -> Arg {
        Arg::at(step.reads[i], self.sv_first * self.n)
    }

    /// Optional `su` buffer argument, falling back to `x` when unturned.
    pub fn read_su(&self, step: &Step, i: usize) -> Arg {
        if self.turned {
            self.su_arg(step, i)
        } else {
            step.read(0)
        }
    }

    /// Optional `sv` buffer argument, falling back to `x` when unturned.
    pub fn read_sv(&self, step: &Step, i: usize) -> Arg {
        if self.turned {
            self.sv_arg(step, i)
        } else {
            step.read(0)
        }
    }

    /// The launch arguments, absent reads standing in as `x`.
    pub fn args(&self, step: &Step, bits: u32, book: u32) -> Vec<Arg> {
        let read = |on: bool, i: usize| step.read(if on { i } else { 0 });
        vec![
            step.read(0),
            step.read(1),
            step.read(2),
            self.read_su(step, 3),
            self.read_sv(step, 4),
            read(self.has_extra(), 5),
            step.out(),
            Arg::count(self.rows),
            Arg::count(self.n),
            Arg::count(self.k),
            Arg::count(self.count),
            Arg::count(self.repeat),
            Arg::count(self.first),
            Arg::value(&bits),
            Arg::value(&book),
            Arg::count(usize::from(self.turned)),
            Arg::value(&self.post),
        ]
    }

    /// The work of one group of `threads` per output block.
    pub fn load(&self, block: usize, threads: usize) -> Load {
        let out = self.rows * self.n;
        let mut reads = vec![
            self.form.bytes(out * self.k) as f64,
            (elem(self.x_bf16) * (self.rows / self.repeat) * self.k) as f64,
            (4 * self.rows) as f64,
        ];
        if self.turned {
            reads.extend([(4 * self.rows * self.k) as f64, (4 * out) as f64]);
        }
        match self.post {
            1 => reads.push((elem(self.o_bf16) * self.n) as f64),
            2 | 4 | 7 => reads.push((elem(self.o_bf16) * out) as f64),
            _ => {}
        }
        let mut load = Load {
            threads: out / block * threads,
            group: threads,
            trips: (self.k / block) as f64,
            reads,
            written: (elem(self.y_bf16) * out) as f64,
            flight: 1024.0,
            ..Load::default()
        };
        load.trip.fresh = 1.0;
        load
    }
}

/// The work to sort picked row ids into expert tiles.
pub fn group_load(rows: usize, tiles: usize, threads: usize, group_bytes: usize) -> Load {
    Load {
        threads,
        group: threads,
        trips: rows.div_ceil(threads) as f64,
        reads: vec![(4 * rows) as f64],
        written: (4 * (1 + 3 * tiles + rows)) as f64,
        flight: 64.0,
        group_bytes: group_bytes as f64,
        ..Load::default()
    }
}

/// The launch of [`group_load`], from `[rows, count, first, bm]`.
pub fn group_launch(step: &Step, counts: [usize; 4], threads: usize) -> Vec<Launch> {
    let shape = Shape::Grid {
        across: 1,
        down: 1,
        threads,
    };
    let mut args = vec![step.read(0), step.out()];
    for c in counts {
        args.push(Arg::count(c));
    }
    vec![Launch { args, shape }]
}
