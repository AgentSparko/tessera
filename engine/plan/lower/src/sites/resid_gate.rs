//! The Ergo residual gate, read from nodes.

use tessera_graph::{Act, Stage};
use crate::tree::{T, Term, Tree};

fn unary(tree: &Tree, t: T, stage: Stage) -> Option<T> {
    let n = tree.node(t);
    (n.term == Term::Stage(stage) && n.args.len() == 1).then(|| n.args[0])
}

fn mul_vec(tree: &Tree, t: T, shape: &[usize], width: usize) -> Option<(T, T)> {
    let n = tree.node(t);
    if n.term != Term::Stage(Stage::Mul) || n.args.len() != 2 {
        return None;
    }
    let [a, b] = [n.args[0], n.args[1]];
    if tree.node(a).shape == shape && tree.node(b).shape == [width] {
        Some((a, b))
    } else if tree.node(b).shape == shape && tree.node(a).shape == [width] {
        Some((b, a))
    } else {
        None
    }
}

fn matches_r(tree: &Tree, r: T, b: T, w: T) -> bool {
    let n = tree.node(r);
    if n.term != Term::Stage(Stage::Mul) || n.args.len() != 2 {
        return false;
    }
    let is_p = |t| {
        unary(tree, t, Stage::Act(Act::SignedSqrt)).and_then(|s| unary(tree, s, Stage::Shift(1.0)))
            == Some(b)
    };
    let is_q = |t| {
        unary(tree, t, Stage::Act(Act::Exp))
            .and_then(|s| unary(tree, s, Stage::Scale(-0.5)))
            .and_then(|s| unary(tree, s, Stage::Act(Act::Softplus)))
            == Some(w)
    };
    let [a, c] = [n.args[0], n.args[1]];
    (is_p(a) && is_q(c)) || (is_p(c) && is_q(a))
}

pub fn match_pair(tree: &Tree, bmul: T, rmul: T, shape: &[usize], width: usize) -> Option<[T; 3]> {
    let (branch, b) = mul_vec(tree, bmul, shape, width)?;
    let w = unary(tree, b, Stage::Act(Act::Sigmoid))?;
    let (resid, r) = mul_vec(tree, rmul, shape, width)?;
    matches_r(tree, r, b, w).then_some([branch, resid, w])
}

/// Matches a residual gate, returning `[branch, resid, gate]`.
pub fn match_resid_gate(tree: &Tree, at: T) -> Option<[T; 3]> {
    let node = tree.node(at);
    if node.term != Term::Stage(Stage::Add) || node.args.len() != 2 {
        return None;
    }
    let width = *node.shape.last()?;
    let [a, b] = [node.args[0], node.args[1]];
    match_pair(tree, a, b, &node.shape, width)
        .or_else(|| match_pair(tree, b, a, &node.shape, width))
}
