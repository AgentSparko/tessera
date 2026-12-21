//! Epilogue site matcher for streaming narrow BF16 matmul.

use tessera_device::form_bf16;
use tessera_graph::{Act, Op, Stage};
use tessera_lower::{T, Term, Tree};

pub(super) struct Site {
    pub mat: T,
    pub mode: u32,
    pub a: f32,
    pub b: f32,
    pub other: Option<T>,
    pub round_flags: u32,
}

fn unwrap_scale(tree: &Tree, id: T) -> (T, f32) {
    let node = tree.node(id);
    if let Term::Stage(Stage::Scale(s)) = node.term {
        return (node.args[0], s);
    }
    (id, 1.0)
}

fn match_add(tree: &Tree, at: T) -> Option<Site> {
    let node = tree.node(at);
    if node.term != Term::Stage(Stage::Add) {
        return None;
    }
    let [a, b] = node.args[..] else {
        return None;
    };
    for (cand, other) in [(a, b), (b, a)] {
        if cand == other || tree.root(cand) {
            continue;
        }
        let cn = tree.node(cand);
        let Some(mat_bf16) = form_bf16(cn.form) else {
            continue;
        };
        if cn.term != Term::Op(Op::Matmul) {
            continue;
        }
        let on = tree.node(other);
        if form_bf16(on.form).is_none() {
            continue;
        }
        let Some(&cols) = node.shape.last() else {
            continue;
        };
        let mode = if on.shape == [cols] {
            5
        } else if on.shape == node.shape {
            6
        } else {
            continue;
        };
        return Some(Site {
            mat: cand,
            mode,
            a: 1.0,
            b: 1.0,
            other: Some(other),
            round_flags: u32::from(mat_bf16) << 1,
        });
    }
    None
}

pub(super) fn match_site(tree: &Tree, at: T) -> Option<Site> {
    if let Some(site) = match_add(tree, at) {
        return Some(site);
    }
    let (inner, b) = unwrap_scale(tree, at);
    let inner_bf16 = form_bf16(tree.node(inner).form)?;
    if inner != at && tree.root(inner) {
        return None;
    }
    let (mode, src) = match tree.node(inner).term {
        Term::Op(Op::Matmul) => {
            let round_mat = inner != at && inner_bf16;
            return Some(Site {
                mat: inner,
                mode: 0,
                a: b,
                b: 1.0,
                other: None,
                round_flags: u32::from(round_mat) << 1,
            });
        }
        Term::Stage(Stage::Act(Act::Silu)) => (1, tree.node(inner).args[0]),
        Term::Stage(Stage::Act(Act::Sigmoid)) => (2, tree.node(inner).args[0]),
        Term::Stage(Stage::Act(Act::Tanh)) => (3, tree.node(inner).args[0]),
        Term::Stage(Stage::Act(Act::Relu)) => (4, tree.node(inner).args[0]),
        _ => return None,
    };
    let src_bf16 = form_bf16(tree.node(src).form)?;
    if tree.root(src) {
        return None;
    }
    let (mat, a) = unwrap_scale(tree, src);
    let mat_bf16 = form_bf16(tree.node(mat).form)?;
    if mat != src && tree.root(mat) {
        return None;
    }
    if tree.node(mat).term != Term::Op(Op::Matmul) {
        return None;
    }
    let round_mat = mat_bf16;
    let round_sc1 = mat != src && src_bf16;
    let round_act = inner != at && inner_bf16;
    let round_flags =
        (u32::from(round_mat) << 1) | (u32::from(round_sc1) << 2) | (u32::from(round_act) << 3);
    Some(Site {
        mat,
        mode,
        a,
        b,
        other: None,
        round_flags,
    })
}
