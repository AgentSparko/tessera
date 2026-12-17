//! Shared matcher for HyperConn post-norm wrappers.

use tessera_graph::{Op, Stage, View};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored};
use tessera_lower::{T, Term, Tree};

/// Matched `rms + rms * gain` wrapper above a post root.
#[derive(Clone, Copy, Debug)]
pub struct PostNormSite {
    pub post_id: T,
    pub rms_id: T,
    pub gain_id: T,
    pub eps: f32,
    pub gain_bf16: bool,
    pub out_bf16: bool,
}

fn plain_bf16(form: &dyn Stored) -> Option<bool> {
    let n = form.name();
    (n == BF16_FORM.name())
        .then_some(true)
        .or_else(|| (n == F32_FORM.name()).then_some(false))
}

/// Strips consecutive reshape views from `id`.
pub fn peel_reshape(tree: &Tree, mut id: T) -> T {
    while let Term::Op(Op::View(View::Reshape(_))) = tree.node(id).term {
        id = tree.node(id).args[0];
    }
    id
}

/// Checks whether a gain tensor fits `(hc, hidden)`.
pub fn gain_shape_ok(shape: &[usize], hc: usize, hidden: usize) -> bool {
    let trimmed: Vec<usize> = shape.iter().copied().skip_while(|&d| d == 1).collect();
    trimmed == [hc * hidden] || trimmed == [hc, hidden]
}

/// Finds a `rms + rms * gain` wrapper matching `check`.
pub fn match_post_norm<P>(
    tree: &Tree,
    at: T,
    allow_bf16_out: bool,
    mut check: impl FnMut(PostNormSite) -> Option<P>,
) -> Option<(PostNormSite, P)> {
    let add = tree.node(at);
    if add.term != Term::Stage(Stage::Add) {
        return None;
    }
    let out_bf16 = plain_bf16(add.form)?;
    if out_bf16 && !allow_bf16_out {
        return None;
    }
    let [a, b] = add.args[..] else { return None };
    for (r_id, m_id) in [(a, b), (b, a)] {
        if tree.root(m_id) {
            continue;
        }
        let mn = tree.node(m_id);
        let [ma, mb] = mn.args[..] else { continue };
        if mn.term != Term::Stage(Stage::Mul)
            || mn.shape != add.shape
            || tree.node(r_id).shape != add.shape
        {
            continue;
        }
        let gain_id = if ma == r_id {
            mb
        } else if mb == r_id {
            ma
        } else {
            continue;
        };
        let Some(gain_bf16) = plain_bf16(tree.node(gain_id).form) else {
            continue;
        };
        let rms_id = peel_reshape(tree, r_id);
        let Term::Stage(Stage::Rms { eps }) = tree.node(rms_id).term else {
            continue;
        };
        if tree.root(rms_id) || !eps.is_finite() || eps < 0.0 {
            continue;
        }
        let post_id = tree.node(rms_id).args[0];
        if !tree.root(post_id)
            || post_id.0 >= at.0
            || tree.node(rms_id).shape != tree.node(post_id).shape
            || ((post_id.0 + 1)..at.0)
                .map(T)
                .any(|u| u != rms_id && tree.node(u).args.contains(&post_id))
        {
            continue;
        }
        let site = PostNormSite {
            post_id,
            rms_id,
            gain_id,
            eps,
            gain_bf16,
            out_bf16,
        };
        if let Some(post) = check(site) {
            return Some((site, post));
        }
    }
    None
}
