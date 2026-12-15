use super::Pattern;
use crate::select::Home;
use crate::tree::{T, Term, Tree};
use tessera_graph::{DimExpr, Op, Select, View};

/// A matmul input of each pixel's neighbours, gathered by id.
#[derive(Clone, Copy, Debug)]
pub struct Near {
    /// The activations, `[.., in_pixels, cin]`.
    pub src: T,
    /// Neighbour ids, `[pixels, taps]`. Past `in_pixels` reads zero.
    pub ids: T,
    pub in_pixels: usize,
    pub pixels: usize,
    pub cin: usize,
    pub taps: usize,
}

impl Near {
    /// Peels a `reshape(concat(pre, body))` activation source into `(pre, body, pre_pixels)`.
    pub fn peel_concat(&self, tree: &Tree) -> Option<(T, T, usize)> {
        let is_reshape = |t: T| matches!(tree.node(t).term, Term::Op(Op::View(View::Reshape(_))));
        let mut cur = self.src;
        while !tree.root(cur) && is_reshape(cur) {
            cur = tree.node(cur).args[0];
        }
        let cat = tree.node(cur);
        if cat.term != Term::Op(Op::View(View::Concat)) || cat.args.len() != 2 || tree.root(cur) {
            return None;
        }
        let (mut pre, mut body) = (cat.args[0], cat.args[1]);
        let (form, batch) = (tree.node(self.src).form, tree.node(self.src).shape[0]);
        let px = |t: T| {
            let c = *tree.node(t).shape.last()?;
            let ok = tree.node(t).form == form
                && batch > 0
                && tree.elements(t) == batch * c
                && c.is_multiple_of(self.cin);
            ok.then_some(c / self.cin).filter(|&p| p > 0)
        };
        let (pp, bp) = (px(pre)?, px(body)?);
        if pp + bp != self.in_pixels {
            return None;
        }
        for slot in [&mut pre, &mut body] {
            while !tree.root(*slot) && is_reshape(*slot) {
                let inner = tree.node(*slot).args[0];
                if tree.node(inner).form != form {
                    break;
                }
                *slot = inner;
            }
            if matches!(
                tree.node(*slot).term,
                Term::Leaf(Home::Weight(_) | Home::Part(..))
            ) {
                return None;
            }
        }
        Some((pre, body, pp))
    }

    /// Peels `permute(gather(permute(src), ids))`. `inner` rejects root nodes.
    pub fn peel(tree: &Tree, at: T, inner: bool) -> Option<Self> {
        let near = view(tree, at, &View::Permute(vec![2, 0, 1, 3]))?;
        let g = tree.node(near);
        if g.term != Term::Op(Op::Select(Select::Gather))
            || (inner && (tree.root(near) || tree.root(g.args[0])))
        {
            return None;
        }
        let src = view(tree, g.args[0], &View::Permute(vec![1, 0, 2]))?;
        let mut ids = g.args[1];
        let [_, in_pixels, cin] = tree.node(src).shape[..] else {
            return None;
        };
        let [pixels, taps] = tree.node(ids).shape[..] else {
            return None;
        };
        if !tree.root(ids)
            && matches!(
                &tree.node(ids).term,
                Term::Op(Op::View(View::Slice { axis: 0, start, .. })) if *start == DimExpr::Const(0)
            )
            && let base = tree.node(ids).args[0]
            && let [cap, bt] = tree.node(base).shape[..]
            && bt == taps
            && cap >= pixels
        {
            ids = base;
        }
        let form = tree.node(src).form;
        let ok =
            pixels > 0 && in_pixels > 0 && taps > 0 && form.dtype().is_float() && form.block() == 1;
        ok.then_some(Self {
            src,
            ids,
            in_pixels,
            pixels,
            cin,
            taps,
        })
    }
}

/// `t`'s one argument, if `t` is the view `want`.
fn view(tree: &Tree, t: T, want: &View) -> Option<T> {
    let n = tree.node(t);
    (n.term == Term::Op(Op::View(want.clone()))).then(|| n.args[0])
}

impl Pattern for Near {
    /// `reshape(permute(gather(permute(src), ids)))`, the shape models trace.
    fn find(tree: &Tree, at: T) -> Option<Self> {
        let reshape = matches!(&tree.node(at).term, Term::Op(Op::View(View::Reshape(_))));
        reshape.then(|| Self::peel(tree, tree.node(at).args[0], false))?
    }
}
