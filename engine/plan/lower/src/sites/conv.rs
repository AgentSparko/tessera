//! Matched causal conv sites and fused post-ops.

use crate::tree::{T, Term, Tree};
use tessera_graph::{Act, Op, Stage, View};

/// A fused conv site: node, post mode, scale, residual.
pub struct ConvSite {
    pub conv: T,
    pub post: u8,
    pub scale: f32,
    pub res: Option<T>,
    /// Intermediate BF16 flags: bit0=conv, bit1=mid, bit2=scale/rms.
    pub mid_flags: u8,
    pub rms_dim: usize,
    pub eps: f32,
}

fn site_of(conv: T, post: u8, scale: f32, res: Option<T>, mid_flags: u8) -> ConvSite {
    ConvSite {
        conv,
        post,
        scale,
        res,
        mid_flags,
        rms_dim: 0,
        eps: 0.0,
    }
}

fn f32_or_bf16(name: &str) -> bool {
    matches!(name, "f32" | "bf16")
}

/// Unpacks `(x + conv(x)) * scale` on a stateful conv.
fn scaled_conv(tree: &Tree, at: T) -> Option<(T, f32, u8)> {
    let node = tree.node(at);
    let Term::Stage(Stage::Scale(scale)) = node.term else {
        return None;
    };
    let add = node.args[0];
    let add_form = tree.node(add).form.name();
    if !f32_or_bf16(node.form.name()) || !f32_or_bf16(add_form) {
        return None;
    }
    let [left, right] = *tree.inner(add, &Term::Stage(Stage::Add))? else {
        return None;
    };
    for (x, cid) in [(left, right), (right, left)] {
        let cn = tree.node(cid);
        let Term::Op(Op::Conv(c)) = cn.term else {
            continue;
        };
        if f32_or_bf16(cn.form.name()) && c.state.is_some() && cn.args.first() == Some(&x) {
            let mid = u8::from(cn.form.name() == "bf16") | (u8::from(add_form == "bf16") << 1);
            return Some((cid, scale, mid));
        }
    }
    None
}

/// Unpacks `silu(conv)` (peeling an optional reshape) on a stateful conv.
fn silu_conv(tree: &Tree, at: T, allow_root: bool) -> Option<(T, u8)> {
    let (mut cur, mut silu_bf) = (at, false);
    while let Term::Op(Op::View(View::Reshape(_))) = tree.node(cur).term {
        let form = tree.node(cur).form.name();
        if ((!allow_root || cur != at) && tree.root(cur)) || !f32_or_bf16(form) {
            return None;
        }
        silu_bf |= form == "bf16";
        cur = tree.node(cur).args[0];
    }
    let sn = tree.node(cur);
    if ((!allow_root || cur != at) && tree.root(cur))
        || sn.term != Term::Stage(Stage::Act(Act::Silu))
        || !f32_or_bf16(sn.form.name())
    {
        return None;
    }
    silu_bf |= sn.form.name() == "bf16";
    let cid = sn.args[0];
    let conv_form = tree.node(cid).form.name();
    let Term::Op(Op::Conv(c)) = tree.node(cid).term else {
        return None;
    };
    if !f32_or_bf16(conv_form) || c.state.is_none() {
        return None;
    }
    let mid = u8::from(conv_form == "bf16") | (u8::from(!allow_root && silu_bf) << 1);
    Some((cid, mid))
}

/// Unpacks `rms(silu(conv)) [* scale]` on a stateful conv.
fn rms_silu_conv(tree: &Tree, at: T) -> Option<ConvSite> {
    let node = tree.node(at);
    if !f32_or_bf16(node.form.name()) {
        return None;
    }
    let (scale, rms_t, rms_bf) = match (&node.term, &node.args[..]) {
        (Term::Stage(Stage::Scale(s)), &[u]) if !tree.root(u) => {
            (*s, u, tree.node(u).form.name() == "bf16")
        }
        (Term::Stage(Stage::Rms { .. }), _) => (1.0, at, false),
        _ => return None,
    };
    let rms = tree.node(rms_t);
    let Term::Stage(Stage::Rms { eps }) = rms.term else {
        return None;
    };
    let rms_dim = *rms.shape.last()?;
    if !f32_or_bf16(rms.form.name())
        || !eps.is_finite()
        || eps < 0.0
        || !scale.is_finite()
        || !(4..=128).contains(&rms_dim)
        || !rms_dim.is_power_of_two()
    {
        return None;
    }
    let [mid] = rms.args[..] else {
        return None;
    };
    let (conv, silu_mid) = silu_conv(tree, mid, false)?;
    if tree.elements(at) != tree.elements(conv) {
        return None;
    }
    Some(ConvSite {
        conv,
        post: 5,
        scale,
        res: None,
        mid_flags: silu_mid | (u8::from(rms_bf) << 2),
        rms_dim,
        eps,
    })
}

/// Matches conv, skip, silu, silu+rms, or residual conv sites.
pub fn match_conv_site(tree: &Tree, at: T) -> Option<ConvSite> {
    let node = tree.node(at);
    if matches!(node.term, Term::Op(Op::Conv(_))) {
        return Some(site_of(at, 0, 1.0, None, 0));
    }
    if node.term == Term::Stage(Stage::Act(Act::Silu))
        && f32_or_bf16(node.form.name())
        && let Some((conv, mid)) = silu_conv(tree, at, true)
    {
        return Some(site_of(conv, 4, 1.0, None, mid));
    }
    if let Some(site) = rms_silu_conv(tree, at) {
        return Some(site);
    }
    if let Some((conv, scale, mid)) = scaled_conv(tree, at) {
        return Some(site_of(conv, 1, scale, None, mid));
    }
    if node.term != Term::Stage(Stage::Add) || !f32_or_bf16(node.form.name()) {
        return None;
    }
    let [left, right] = node.args[..] else {
        return None;
    };
    for (res, inner) in [(left, right), (right, left)] {
        let rn = tree.node(res);
        if tree.root(inner)
            || !f32_or_bf16(rn.form.name())
            || rn.shape != node.shape
            || rn.extents != node.extents
        {
            continue;
        }
        if let Some((conv, scale, mid)) = scaled_conv(tree, inner)
            && res != conv
        {
            let sbf = u8::from(tree.node(inner).form.name() == "bf16") << 2;
            return Some(site_of(conv, 2, scale, Some(res), mid | sbf));
        }
        if let Some((conv, mid)) = silu_conv(tree, inner, false)
            && res != conv
            && tree.elements(conv) == tree.elements(at)
        {
            return Some(site_of(conv, 3, 1.0, Some(res), mid));
        }
    }
    None
}
