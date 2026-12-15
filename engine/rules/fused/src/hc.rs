//! Fused hyper-connection pre-mix and post-inject kernels.

fn strip_reshapes(tree: &Tree, mut t: T) -> T {
    while !tree.root(t) && matches!(tree.node(t).term, Term::Op(Op::View(View::Reshape(_)))) {
        t = tree.node(t).args[0];
    }
    t
}
use tessera_codegen::prelude::*;
use tessera_graph::{Act, Op, Stage, View};
use tessera_lower::form::{Load as Stored, plain, writable};
use tessera_lower::{Draft, Extent, Kernel, Load, Source, T, Term, Tree};

/// Vectorized elements handled per thread.
const WIDE: usize = 4;

fn hc_threads(outer: Extent, inner: usize) -> Extent {
    if inner.is_multiple_of(WIDE) {
        outer.times(inner / WIDE)
    } else {
        outer.times(inner)
    }
}

fn hc_accepts(want: &[&'static dyn Stored], input: usize, form: &dyn Stored) -> bool {
    want.get(input).is_some_and(|w| form.name() == w.name())
}

fn hc_entry(stem: &str, wide: bool, forms: &[&str]) -> String {
    let tag = if wide { "_x4" } else { "" };
    if forms.iter().all(|&f| f == "f32") {
        format!("plan_{stem}{tag}")
    } else {
        format!("plan_{stem}{tag}_{}", forms.join("_"))
    }
}

/// Fused iHC pre-mix and post-weight kernel.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn hc_pre_mix(
    #[form(x_form)] hyper: Buf<Dyn>,
    #[form(m_form)] mixes: Buf<Dyn>,
    #[form(s_form)] scale: Buf<Dyn>,
    #[form(b_form)] base: Buf<Dyn>,
    #[form(out_form)] mut out: BufMut<Dyn>,
    #[form(post_form)] mut post_out: BufMut<Dyn>,
    outer: u32,
    count: u32,
    inner: u32,
    pre_eps: f32,
    post_mag: f32,
    post_eps: f32,
    #[build] x_form: &'static dyn Stored,
    #[build] m_form: &'static dyn Stored,
    #[build] s_form: &'static dyn Stored,
    #[build] b_form: &'static dyn Stored,
    #[build] out_form: &'static dyn Stored,
    #[build] post_form: &'static dyn Stored,
    #[build] wide: bool,
) {
    let inner_step = if wide { inner / 4 } else { inner };
    if gid() >= outer * inner_step {
        return;
    }
    let o = gid() / inner_step;
    let i = if wide {
        (gid() % inner_step) * 4
    } else {
        gid() % inner_step
    };
    let m_off = o * count * 2;
    let s0 = scale[0u64];
    let mut a = F32x4::zero();
    for t in 0..count {
        let z = mixes[(m_off + t) as u64] * s0 + base[t as u64];
        let wt = 1.0f32 / (1.0f32 + exp(-z)) + pre_eps;
        let off = ((o * count + t) * inner + i) as u64;
        if wide {
            let v = hyper.load4(off);
            a.x += v.x * wt;
            a.y += v.y * wt;
            a.z += v.z * wt;
            a.w += v.w * wt;
        } else {
            a.x += hyper[off] * wt;
        }
    }
    if wide {
        out.store4((gid() * 4) as u64, a);
    } else {
        out[gid() as u64] = a.x;
    }
    if i == 0 {
        let s1 = scale[1u64];
        for t in 0..count {
            let idx = count + t;
            let z = mixes[(m_off + idx) as u64] * s1 + base[idx as u64];
            post_out[(o * count + t) as u64] = 1.0f32 / (1.0f32 + exp(-z)) * post_mag + post_eps;
        }
    }
}

/// Fused final iHC head collapse kernel.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn hc_head_mix(
    #[form(x_form)] hyper: Buf<Dyn>,
    #[form(m_form)] mixes: Buf<Dyn>,
    #[form(s_form)] scale: Buf<Dyn>,
    #[form(b_form)] base: Buf<Dyn>,
    #[form(out_form)] mut out: BufMut<Dyn>,
    outer: u32,
    count: u32,
    inner: u32,
    pre_eps: f32,
    #[build] x_form: &'static dyn Stored,
    #[build] m_form: &'static dyn Stored,
    #[build] s_form: &'static dyn Stored,
    #[build] b_form: &'static dyn Stored,
    #[build] out_form: &'static dyn Stored,
    #[build] wide: bool,
) {
    let lanes = if wide { inner / 4 } else { inner };
    if gid() >= outer * lanes {
        return;
    }
    let outer_idx = gid() / lanes;
    let elem_idx = (gid() % lanes) * if wide { 4 } else { 1 };
    let mix_base = outer_idx * count;
    let mix_scale = scale[0u64];
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;
    for slot in 0..count {
        let gate = 1.0f32
            / (1.0f32 + exp(-(mixes[(mix_base + slot) as u64] * mix_scale + base[slot as u64])))
            + pre_eps;
        let ptr = ((outer_idx * count + slot) * inner + elem_idx) as u64;
        if wide {
            let chunk = hyper.load4(ptr);
            acc0 += chunk.x * gate;
            acc1 += chunk.y * gate;
            acc2 += chunk.z * gate;
            acc3 += chunk.w * gate;
        } else {
            acc0 += hyper[ptr] * gate;
        }
    }
    if wide {
        let mut pack = F32x4::zero();
        pack.x = acc0;
        pack.y = acc1;
        pack.z = acc2;
        pack.w = acc3;
        out.store4((gid() * 4) as u64, pack);
    } else {
        out[gid() as u64] = acc0;
    }
}

/// Fused hyper-connection residual injection: `hyper + y * w`.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn hc_post(
    #[form(h_form)] hyper: Buf<Dyn>,
    #[form(y_form)] y: Buf<Dyn>,
    #[form(w_form)] w: Buf<Dyn>,
    #[form(out_form)] mut out: BufMut<Dyn>,
    outer: u32,
    count: u32,
    inner: u32,
    #[build] h_form: &'static dyn Stored,
    #[build] y_form: &'static dyn Stored,
    #[build] w_form: &'static dyn Stored,
    #[build] out_form: &'static dyn Stored,
    #[build] wide: bool,
) {
    let lanes = if wide { inner / 4 } else { inner };
    if gid() >= outer * lanes {
        return;
    }
    let o = gid() / lanes;
    let i = if wide {
        (gid() % lanes) * 4
    } else {
        gid() % lanes
    };
    if wide {
        let yv = y.load4((o * inner + i) as u64);
        for t in 0..count {
            let wt = w[(o * count + t) as u64];
            let off = ((o * count + t) * inner + i) as u64;
            let hv = hyper.load4(off);
            let mut out4 = F32x4::zero();
            out4.x = hv.x + yv.x * wt;
            out4.y = hv.y + yv.y * wt;
            out4.z = hv.z + yv.z * wt;
            out4.w = hv.w + yv.w * wt;
            out.store4(off, out4);
        }
    } else {
        let yv = y[(o * inner + i) as u64];
        for t in 0..count {
            let wt = w[(o * count + t) as u64];
            let off = ((o * count + t) * inner + i) as u64;
            out[off] = hyper[off] + yv * wt;
        }
    }
}

/// Fused pre-mix producing mixed residual and post weights.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    hc_pre_mix(
        self.x_form,
        self.m_form,
        self.s_form,
        self.b_form,
        self.out_form,
        self.post_form,
        self.inner.is_multiple_of(WIDE),
    ),
    name = "hc_pre_mix",
    threads = hc_threads(self.outer, self.inner),
    work = self.outer.most() * self.count * self.inner,
    accepts = hc_pre_accepts,
    emits = hc_pre_emits,
    emits_at = hc_pre_emits_at,
    load = Some(gated_load(
        self.outer.most(),
        [self.count, self.inner, 2],
        [self.x_form, self.m_form, self.out_form],
    )),
    load_key = tessera_lower::load_key((
        (self.outer.most(), self.count, self.inner),
        (self.x_form.name(), self.out_form.name()),
    )),
    source = hc_pre_source,
)]
struct HcPreMix {
    pub outer: Extent,
    pub count: usize,
    pub inner: usize,
    pub pre_eps: f32,
    pub post_mag: f32,
    pub post_eps: f32,
    pub x_form: &'static dyn Stored,
    pub m_form: &'static dyn Stored,
    pub s_form: &'static dyn Stored,
    pub b_form: &'static dyn Stored,
    pub out_form: &'static dyn Stored,
    pub post_form: &'static dyn Stored,
}

fn hc_pre_accepts(k: &HcPreMix, input: usize, form: &dyn Stored) -> bool {
    hc_accepts(&[k.x_form, k.m_form, k.s_form, k.b_form], input, form)
}

fn hc_pre_emits(k: &HcPreMix, form: &dyn Stored) -> bool {
    form.name() == k.out_form.name()
}

fn hc_pre_emits_at(k: &HcPreMix, output: usize, form: &dyn Stored) -> bool {
    [k.out_form, k.post_form]
        .get(output)
        .is_some_and(|w| form.name() == w.name())
}

fn hc_pre_source(k: &HcPreMix) -> Source {
    let wide = k.inner.is_multiple_of(WIDE);
    let f = [
        k.x_form,
        k.m_form,
        k.s_form,
        k.b_form,
        k.out_form,
        k.post_form,
    ];
    let body = hc_pre_mix_ir(f[0], f[1], f[2], f[3], f[4], f[5], wide);
    Source::named(body, hc_entry("hc_pre_mix", wide, &f.map(|x| x.name())))
}

/// Fused final iHC head collapse.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    hc_head_mix(
        self.x_form,
        self.m_form,
        self.s_form,
        self.b_form,
        self.out_form,
        self.inner.is_multiple_of(WIDE),
    ),
    name = "hc_head_mix",
    threads = hc_threads(self.outer, self.inner),
    work = self.outer.most() * self.count * self.inner,
    accepts = hc_head_accepts,
    emits = hc_head_emits,
    source = hc_head_source,
    load = Some(gated_load(
        self.outer.most(),
        [self.count, self.inner, 1],
        [self.x_form, self.m_form, self.out_form],
    )),
    load_key = tessera_lower::load_key((
        (self.outer.most(), self.count, self.inner),
        (self.x_form.name(), self.out_form.name()),
    )),
)]
struct HcHeadMix {
    pub outer: Extent,
    pub count: usize,
    pub inner: usize,
    pub pre_eps: f32,
    pub x_form: &'static dyn Stored,
    pub m_form: &'static dyn Stored,
    pub s_form: &'static dyn Stored,
    pub b_form: &'static dyn Stored,
    pub out_form: &'static dyn Stored,
}

/// A gated sum over `count` slots, `gates` gates each.
fn gated_load(
    outer: usize,
    [count, inner, gates]: [usize; 3],
    [x, m, out]: [&dyn Stored; 3],
) -> Load {
    let wide = if inner.is_multiple_of(WIDE) { WIDE } else { 1 };
    let mut load = tessera_kernels::mean::sweep(outer * inner / wide, 256, count as f64, wide);
    (load.trip.float, load.trip.special) = ((wide + 2) as f64, 2.0);
    (load.trip.width, load.flight) = (x.bytes(wide) as f64, x.bytes(wide) as f64);
    let slots = outer * count;
    load.reads = vec![x.bytes(slots * inner) as f64, m.bytes(slots * gates) as f64];
    load.written = out.bytes(outer * inner) as f64;
    load
}

fn hc_head_accepts(k: &HcHeadMix, input: usize, form: &dyn Stored) -> bool {
    hc_accepts(&[k.x_form, k.m_form, k.s_form, k.b_form], input, form)
}

fn hc_head_emits(k: &HcHeadMix, form: &dyn Stored) -> bool {
    form.name() == k.out_form.name()
}

fn hc_head_source(k: &HcHeadMix) -> Source {
    let wide = k.inner.is_multiple_of(WIDE);
    let f = [k.x_form, k.m_form, k.s_form, k.b_form, k.out_form];
    let body = hc_head_mix_ir(f[0], f[1], f[2], f[3], f[4], wide);
    Source::named(body, hc_entry("hc_head_mix", wide, &f.map(|x| x.name())))
}

/// Fused residual injection `hyper + expand(y) * expand(w)`.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    hc_post(
        self.h_form,
        self.y_form,
        self.w_form,
        self.out_form,
        self.inner.is_multiple_of(WIDE),
    ),
    name = "hc_post",
    threads = hc_threads(self.outer, self.inner),
    work = self.outer.most() * self.count * self.inner,
    accepts = hc_post_accepts,
    emits = hc_post_emits,
    source = hc_post_source,
)]
struct HcPost {
    pub outer: Extent,
    pub count: usize,
    pub inner: usize,
    pub h_form: &'static dyn Stored,
    pub y_form: &'static dyn Stored,
    pub w_form: &'static dyn Stored,
    pub out_form: &'static dyn Stored,
}

fn hc_post_accepts(k: &HcPost, input: usize, form: &dyn Stored) -> bool {
    hc_accepts(&[k.h_form, k.y_form, k.w_form], input, form)
}

fn hc_post_emits(k: &HcPost, form: &dyn Stored) -> bool {
    form.name() == k.out_form.name()
}

fn hc_post_source(k: &HcPost) -> Source {
    let wide = k.inner.is_multiple_of(WIDE);
    let body = hc_post_ir(k.h_form, k.y_form, k.w_form, k.out_form, wide);
    let forms = [
        k.h_form.name(),
        k.y_form.name(),
        k.w_form.name(),
        k.out_form.name(),
    ];
    Source::named(body, hc_entry("hc_post", wide, &forms))
}

/// Matched iHC pre-mix and sibling post-weight chain feeding `Op::Mix`.
#[derive(Clone, Copy, Debug)]
pub struct HcPreMatch {
    pub mixes: T,
    pub scale: T,
    pub base: T,
    pub post: T,
    pub pre_eps: f32,
    pub post_mag: f32,
    pub post_eps: f32,
}

/// Matched final `HyperHead` weight chain feeding `Op::Mix`.
#[derive(Clone, Copy, Debug)]
pub struct HcHeadMatch {
    pub mixes: T,
    pub scale: T,
    pub base: T,
    pub pre_eps: f32,
}

/// Checks whether `order` swaps `axis` and `axis + 1` alone.
fn is_swap_last2(order: &[u32], axis: usize) -> bool {
    order.len() == axis + 2
        && (0..axis).all(|i| order[i] == i as u32)
        && order[axis] == (axis + 1) as u32
        && order[axis + 1] == axis as u32
}

/// Splits a binary stage into `(main, vector)` by vector length.
fn split_vec(tree: &Tree, args: &[T], vec_len: usize) -> Option<(T, T)> {
    let &[a, b] = args else {
        return None;
    };
    for (main, vec) in [(a, b), (b, a)] {
        let vn = tree.node(vec);
        if vn.shape.as_slice() == [vec_len] {
            return Some((main, vec));
        }
    }
    None
}

/// Unique child in `(parent.0 + 1 .. before.0)` reading `parent`.
fn only_child(tree: &Tree, parent: T, before: T, want: &Term) -> Option<T> {
    let mut found = None;
    for id in (parent.0 + 1)..before.0 {
        let t = T(id);
        let n = tree.node(t);
        if n.args.contains(&parent) {
            if found.is_some() || n.term != *want {
                return None;
            }
            found = Some(t);
        }
    }
    found
}

/// Matches the dual `pre` + `post` weight chain feeding `Op::Mix`.
pub fn match_hc_pre(
    tree: &Tree,
    at: T,
    pre_w: T,
    axis: usize,
    outer_len: usize,
    count: usize,
) -> Option<HcPreMatch> {
    if tree.root(pre_w) {
        return None;
    }
    let Term::Stage(Stage::Shift(pre_eps)) = tree.node(pre_w).term else {
        return None;
    };
    let pre_sig = tree.node(pre_w).args[0];
    let pre_slice = tree.inner(pre_sig, &Term::Stage(Stage::Act(Act::Sigmoid)))?[0];
    if tree.root(pre_slice) {
        return None;
    }
    let Term::Op(Op::View(View::Slice {
        axis: sa, start, ..
    })) = &tree.node(pre_slice).term
    else {
        return None;
    };
    if *sa as usize != axis || tree.eval(start) != Some(0) {
        return None;
    }
    let scaled = tree.node(pre_slice).args[0];
    let stride = count * 2;
    let sc_node = tree.node(scaled);
    if sc_node.term != Term::Stage(Stage::Add)
        || tree.elements(scaled) != outer_len * stride
        || sc_node.shape.get(axis).copied() != Some(stride)
    {
        return None;
    }
    let (unscaled, base) = split_vec(tree, &sc_node.args, stride)?;
    if tree.root(unscaled) {
        return None;
    }
    let Term::Op(Op::View(View::Reshape(_))) = tree.node(unscaled).term else {
        return None;
    };
    let perm2 = tree.node(unscaled).args[0];
    if tree.root(perm2) {
        return None;
    }
    let Term::Op(Op::View(View::Permute(ref p2))) = tree.node(perm2).term else {
        return None;
    };
    if !is_swap_last2(p2, axis) {
        return None;
    }
    let mul_s = tree.node(perm2).args[0];
    let mul_args = tree.inner(mul_s, &Term::Stage(Stage::Mul))?;
    let (perm1, scale) = split_vec(tree, mul_args, 2)?;
    if tree.root(perm1) {
        return None;
    }
    let Term::Op(Op::View(View::Permute(ref p1))) = tree.node(perm1).term else {
        return None;
    };
    if p1 != p2 {
        return None;
    }
    let resh1 = tree.node(perm1).args[0];
    if tree.root(resh1) {
        return None;
    }
    let Term::Op(Op::View(View::Reshape(_))) = tree.node(resh1).term else {
        return None;
    };
    let mixes = tree.node(resh1).args[0];
    if tree.elements(mixes) != outer_len * stride {
        return None;
    }
    // Locate sibling `post` branch between `scaled` and `at`.
    let mut post_slice = None;
    for id in (scaled.0 + 1)..at.0 {
        let t = T(id);
        if t == pre_slice {
            continue;
        }
        let n = tree.node(t);
        if !n.args.contains(&scaled) {
            continue;
        }
        if post_slice.is_some() || tree.root(t) {
            return None;
        }
        let Term::Op(Op::View(View::Slice {
            axis: pa, start, ..
        })) = &n.term
        else {
            return None;
        };
        if *pa as usize != axis
            || tree.eval(start) != Some(count as u64)
            || tree.elements(t) != outer_len * count
        {
            return None;
        }
        post_slice = Some(t);
    }
    let post_slice = post_slice?;
    let post_sig = only_child(tree, post_slice, at, &Term::Stage(Stage::Act(Act::Sigmoid)))?;
    if tree.root(post_sig) {
        return None;
    }
    let mut post_sc = None;
    for id in (post_sig.0 + 1)..at.0 {
        let t = T(id);
        let n = tree.node(t);
        if n.args.contains(&post_sig) {
            if post_sc.is_some() || tree.root(t) {
                return None;
            }
            if let Term::Stage(Stage::Scale(mag)) = n.term {
                post_sc = Some((t, mag));
            } else {
                return None;
            }
        }
    }
    let (post_sc, post_mag) = post_sc?;
    let mut post = None;
    for id in (post_sc.0 + 1)..at.0 {
        let t = T(id);
        let n = tree.node(t);
        if n.args.contains(&post_sc) {
            if post.is_some() {
                return None;
            }
            if let Term::Stage(Stage::Shift(eps)) = n.term {
                post = Some((t, eps));
            } else {
                return None;
            }
        }
    }
    let (post, post_eps) = post?;
    Some(HcPreMatch {
        mixes,
        scale,
        base,
        post,
        pre_eps,
        post_mag,
        post_eps,
    })
}

/// Matches the final `HyperHead` weight chain feeding `Op::Mix`.
pub fn match_hc_head(tree: &Tree, pre_w: T, outer_len: usize, count: usize) -> Option<HcHeadMatch> {
    if tree.root(pre_w) {
        return None;
    }
    let Term::Stage(Stage::Shift(pre_eps)) = tree.node(pre_w).term else {
        return None;
    };
    let pre_sig = tree.node(pre_w).args[0];
    let added = tree.inner(pre_sig, &Term::Stage(Stage::Act(Act::Sigmoid)))?[0];
    let add_args = tree.inner(added, &Term::Stage(Stage::Add))?;
    let (unscaled, base) = split_vec(tree, add_args, count)?;
    if tree.root(unscaled) {
        return None;
    }
    let Term::Op(Op::View(View::Reshape(_))) = tree.node(unscaled).term else {
        return None;
    };
    let mul_s = tree.node(unscaled).args[0];
    let mul_args = tree.inner(mul_s, &Term::Stage(Stage::Mul))?;
    let (resh1, scale) = split_vec(tree, mul_args, 1)?;
    if tree.root(resh1) {
        return None;
    }
    let Term::Op(Op::View(View::Reshape(_))) = tree.node(resh1).term else {
        return None;
    };
    let mixes = tree.node(resh1).args[0];
    if tree.elements(mixes) != outer_len * count {
        return None;
    }
    Some(HcHeadMatch {
        mixes,
        scale,
        base,
        pre_eps,
    })
}

/// Proposes fused hyper-connection pre-mix or head-mix.
fn propose_hc_mix(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    let Term::Op(Op::Mix(axis)) = node.term else {
        return None;
    };
    let (hyper, pre_w) = (node.args[0], *node.args.get(1)?);
    let axis = axis as usize;
    let x = tree.node(hyper);
    let Extent::Fixed(count) = x.extents[axis] else {
        return None;
    };
    let outer_len: usize = x.shape[..axis].iter().product();
    let inner: usize = x.shape[axis + 1..].iter().product();
    if count == 0 || inner == 0 {
        return None;
    }
    let outer = match &x.extents[..axis] {
        [one] => *one,
        _ => Extent::Fixed(outer_len),
    };
    let x_form = plain(x.form);
    let out_form = writable(node.form);
    if let Some(m) = match_hc_pre(tree, at, pre_w, axis, outer_len, count) {
        let kernel = HcPreMix {
            outer,
            count,
            inner,
            pre_eps: m.pre_eps,
            post_mag: m.post_mag,
            post_eps: m.post_eps,
            x_form,
            m_form: plain(tree.node(m.mixes).form),
            s_form: plain(tree.node(m.scale).form),
            b_form: plain(tree.node(m.base).form),
            out_form,
            post_form: writable(tree.node(m.post).form),
        };
        let draft = Draft::new(
            kernel,
            [hyper, m.mixes, m.scale, m.base],
            outer.most() * inner,
        )
        .also(m.post, outer.most() * count)
        .choice(0);
        return Some(vec![draft]);
    }
    if let Some(m) = match_hc_head(tree, pre_w, outer_len, count) {
        let kernel = HcHeadMix {
            outer,
            count,
            inner,
            pre_eps: m.pre_eps,
            x_form,
            m_form: plain(tree.node(m.mixes).form),
            s_form: plain(tree.node(m.scale).form),
            b_form: plain(tree.node(m.base).form),
            out_form,
        };
        return Some(vec![
            Draft::new(
                kernel,
                [hyper, m.mixes, m.scale, m.base],
                outer.most() * inner,
            )
            .choice(0),
        ]);
    }
    None
}

/// Proposes fused hyper-connection residual injection.
fn propose_hc_post(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    if node.term != Term::Stage(Stage::Add) || node.args.len() != 2 {
        return None;
    }
    let rank = node.shape.len();
    if rank < 2 {
        return None;
    }
    let axis = rank - 2;
    let Extent::Fixed(count) = node.extents[axis] else {
        return None;
    };
    let outer_len: usize = node.shape[..axis].iter().product();
    let inner = node.shape[axis + 1];
    if count == 0 || inner == 0 {
        return None;
    }
    let outer = match &node.extents[..axis] {
        [one] => *one,
        _ => Extent::Fixed(outer_len),
    };
    let [a, b] = [node.args[0], node.args[1]];
    for (hyper, prod) in [(a, b), (b, a)] {
        if tree.node(hyper).shape != node.shape || tree.root(prod) {
            continue;
        }
        let Some(mul_args) = tree.inner(prod, &Term::Stage(Stage::Mul)) else {
            continue;
        };
        if mul_args.len() != 2 || tree.node(prod).shape != node.shape {
            continue;
        }
        for (y_exp, w_exp) in [(mul_args[0], mul_args[1]), (mul_args[1], mul_args[0])] {
            if tree.root(y_exp) || tree.root(w_exp) {
                continue;
            }
            let (yn, wn) = (tree.node(y_exp), tree.node(w_exp));
            if yn.shape != node.shape || wn.shape != node.shape {
                continue;
            }
            let Term::Op(Op::View(View::Expand { axis: ya, .. })) = yn.term else {
                continue;
            };
            let Term::Op(Op::View(View::Expand { axis: wa, .. })) = wn.term else {
                continue;
            };
            if ya as usize != axis || wa as usize != axis + 1 {
                continue;
            }
            let y_in = yn.args[0];
            let w_in = wn.args[0];
            if tree.node(y_in).shape.get(axis).copied() != Some(1)
                || tree.node(w_in).shape.get(axis + 1).copied() != Some(1)
            {
                continue;
            }
            let y = strip_reshapes(tree, y_in);
            let w = strip_reshapes(tree, w_in);
            if tree.elements(y) != outer_len * inner || tree.elements(w) != outer_len * count {
                continue;
            }
            let kernel = HcPost {
                outer,
                count,
                inner,
                h_form: plain(tree.node(hyper).form),
                y_form: plain(tree.node(y).form),
                w_form: plain(tree.node(w).form),
                out_form: writable(node.form),
            };
            return Some(vec![
                Draft::new(kernel, [hyper, y, w], outer.most() * count * inner).choice(0),
            ]);
        }
    }
    None
}

tessera_lower::rule!("hc_mix", propose_hc_mix);
tessera_lower::rule!("hc_post", propose_hc_post);
