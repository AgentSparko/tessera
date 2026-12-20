//! Fused SwiGLU activation + TMA-swizzled MXFP8 prefill prep matcher.

use super::{CudaMxfp8Prep, PrefillSite, pre_len};
use tessera_device::form_bf16;
use tessera_graph::{Act, Stage};
use tessera_linear::io::PrepSpec;
use tessera_lower::{Draft, Read, T, Term, Tree};

fn match_clamp(tree: &Tree, t: T, lim: f32) -> Option<T> {
    let inner = (!tree.root(t)).then(|| tree.node(t).args[0])?;
    let ok = !tree.root(inner)
        && matches!(
            (&tree.node(t).term, &tree.node(inner).term),
            (Term::Stage(Stage::Max(lo)), Term::Stage(Stage::Min(hi)))
                | (Term::Stage(Stage::Min(hi)), Term::Stage(Stage::Max(lo)))
                if *lo == -lim && *hi == lim
        );
    ok.then_some(tree.node(inner).args[0])
}

fn match_swiglu(tree: &Tree, x: T, m: usize, k: usize) -> Option<(T, T, bool, f32)> {
    let &[a, b] = tree.inner(x, &Term::Stage(Stage::Mul))? else {
        return None;
    };
    let elems = m.checked_mul(k)?;
    for (g_silu, u_val) in [(a, b), (b, a)] {
        let Some(&[g_in]) = tree.inner(g_silu, &Term::Stage(Stage::Act(Act::Silu))) else {
            continue;
        };
        let (gate, up, lim) = match tree.node(g_in).term {
            Term::Stage(Stage::Min(lim)) if !tree.root(g_in) && lim.is_finite() && lim > 0.0 => {
                let Some(up) = match_clamp(tree, u_val, lim) else {
                    continue;
                };
                (tree.node(g_in).args[0], up, lim)
            }
            _ => (g_in, u_val, 0.0f32),
        };
        let same_sz = tree.elements(gate) == elems
            && tree.elements(up) == elems
            && tree.node(gate).shape == tree.node(up).shape;
        if let (true, Some(g_bf), Some(u_bf)) = (
            same_sz,
            form_bf16(tree.node(gate).form),
            form_bf16(tree.node(up).form),
        ) && g_bf == u_bf
        {
            return Some((gate, up, g_bf, lim));
        }
    }
    None
}

/// Reports whether `x` matches a fusible SwiGLU producer.
pub(super) fn has_swiglu(tree: &Tree, x: T, m: usize, k: usize) -> bool {
    match_swiglu(tree, x, m, k).is_some()
}

/// Fuses upstream SwiGLU into the TMA-swizzled MXFP8 prep launch.
pub(super) fn swiglu_draft(tree: &Tree, s: &PrefillSite) -> Option<Draft> {
    let (gate, up, x_bf16, limit) = match_swiglu(tree, s.b.x, s.b.m, s.b.k)?;
    let (m, k, evict, min_blocks) = (s.b.m, s.b.k, s.evict, s.prep_blk);
    let spec = PrepSpec {
        m,
        k,
        x_bf16,
        evict,
        min_blocks,
    };
    let kernel = CudaMxfp8Prep {
        spec,
        flat: 3,
        limit: limit.to_bits(),
    };
    Some(Draft::new(
        kernel,
        [Read::Node(gate), Read::Node(up)],
        pre_len(m, k),
    ))
}
