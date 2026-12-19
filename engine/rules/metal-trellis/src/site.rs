//! Dense trellis site matching.

use crate::trellis_metal::{EPI_BIAS, EPI_GELU, EPI_GELU_TANH};
use tessera_graph::{Act, Stage};
use tessera_linear::Dense;
use tessera_linear::io::BLOCK;
use tessera_lower::form::Load as Stored;
use tessera_lower::sites::Unscaled;
use tessera_lower::{Read, T, Term, Tree};
use tessera_mem::trellis::parse_form_half;

#[derive(Clone, Copy)]
pub(crate) struct MetalSite {
    pub(crate) shape: [usize; 3],
    pub(crate) bits: u32,
    pub(crate) book: u32,
    pub(crate) form: &'static dyn Stored,
    pub(crate) xw: [T; 2],
    pub(crate) turn: [Option<T>; 2],
    pub(crate) x_bf16: bool,
    pub(crate) y_bf16: bool,
    pub(crate) bias_bf16: bool,
    pub(crate) epi: u32,
    pub(crate) bias: Option<T>,
}

/// Matches an unshared `Mul(Act::GeluTanh(gate), up)` feeding `x`.
pub(crate) fn find_geglu(tree: &Tree, x: T) -> Option<([T; 2], [bool; 2])> {
    let &[a, b] = tree.inner(x, &Term::Stage(Stage::Mul))? else {
        return None;
    };
    let shape = &tree.node(x).shape;
    let act = Term::Stage(Stage::Act(Act::GeluTanh));
    for (g_node, up) in [(a, b), (b, a)] {
        let Some(&[gate]) = tree.inner(g_node, &act) else {
            continue;
        };
        if &tree.node(gate).shape != shape || &tree.node(up).shape != shape {
            continue;
        }
        let g_bf16 = bf16_flag(tree.node(gate).form.name())?;
        let u_bf16 = bf16_flag(tree.node(up).form.name())?;
        return Some(([gate, up], [g_bf16, u_bf16]));
    }
    None
}

/// Input read lists for plain or GeGLU turn-in.
pub(crate) fn turn_in_reads(
    x: T,
    suh: Option<T>,
    geglu: Option<([T; 2], [bool; 2])>,
) -> (Vec<Read>, Vec<Read>, Option<[bool; 2]>) {
    let plain: Vec<Read> = [Some(x), suh]
        .into_iter()
        .flatten()
        .map(Read::Node)
        .collect();
    match geglu {
        Some(([g, u], fl)) => {
            let fused = [Some(g), Some(u), suh]
                .into_iter()
                .flatten()
                .map(Read::Node)
                .collect();
            (plain, fused, Some(fl))
        }
        None => (plain.clone(), plain, None),
    }
}

/// The f32 or bf16 form name.
pub(crate) fn io(bf16: bool) -> &'static str {
    if bf16 { "bf16" } else { "f32" }
}

pub(crate) fn bf16_flag(name: &str) -> Option<bool> {
    [false, true].into_iter().find(|&b| io(b) == name)
}

/// Matches `Hadamard(Matmul(Hadamard(Mul(x, suh)), w))` without trailing `svh`.
pub(crate) fn find_unscaled(
    tree: &Tree,
    at: T,
    epi: u32,
    bias: Option<(T, bool)>,
    out_bf16: Option<bool>,
) -> Option<Result<MetalSite, String>> {
    let Unscaled { x, w, suh, block } = tree.site::<Unscaled>(at)?;
    let form = tree.node(w).form;
    if block != BLOCK as u32 || !form.name().starts_with("trellis") {
        return None;
    }
    let Some(mid_bf16) = bf16_flag(tree.node(at).form.name()) else {
        return Some(Err(format!("output form {}", tree.node(at).form.name())));
    };
    let Some((bits, book)) = parse_form_half(form.name()) else {
        return Some(Err(format!("unsupported trellis form {}", form.name())));
    };
    let [n, k] = tree.node(w).shape[..] else {
        return Some(Err("trellis weight is not 2D".into()));
    };
    if !tree.leaf(w) {
        return Some(Err("trellis weight is not a direct leaf".into()));
    }
    if !n.is_multiple_of(BLOCK) || !k.is_multiple_of(BLOCK) {
        return Some(Err(format!("shape {n}x{k} must divide by {BLOCK}")));
    }
    let Some(x_bf16) = bf16_flag(tree.node(x).form.name()) else {
        return Some(Err(format!("input form {}", tree.node(x).form.name())));
    };
    let m = tree.elements(x) / k;
    if m == 0 {
        return Some(Err("m=0".into()));
    }
    if tree.elements(suh) != k || tree.node(suh).form.name() != "f32" {
        return Some(Err("rotation scale mismatch".into()));
    }
    let (bias_t, bias_bf16) = bias.map_or((None, false), |(t, b)| (Some(t), b));
    Some(Ok(MetalSite {
        shape: [m, n, k],
        bits,
        book,
        form,
        xw: [x, w],
        turn: [Some(suh), None],
        x_bf16,
        y_bf16: out_bf16.unwrap_or(mid_bf16),
        bias_bf16,
        epi,
        bias: bias_t,
    }))
}

fn find_base(
    tree: &Tree,
    at: T,
    epi: u32,
    bias: Option<(T, bool)>,
    out_bf16: Option<bool>,
) -> Option<Result<MetalSite, String>> {
    if let Some(res) = Dense::find_half(tree, at, BLOCK, true) {
        return Some(res.map(|d| {
            let (bias_t, bias_bf16) = bias.map_or((None, false), |(t, b)| (Some(t), b));
            MetalSite {
                shape: [d.m, d.n, d.k],
                bits: d.k2,
                book: d.book,
                form: d.form,
                xw: [d.x, d.w],
                turn: d.turn.map_or([None, None], |[u, v]| [Some(u), Some(v)]),
                x_bf16: d.x_bf16,
                y_bf16: out_bf16.unwrap_or(d.y_bf16),
                bias_bf16,
                epi,
                bias: bias_t,
            }
        }));
    }
    find_unscaled(tree, at, epi, bias, out_bf16)
}

fn find_add(tree: &Tree, add: T, act: u32, out_bf16: bool) -> Option<MetalSite> {
    let node = tree.node(add);
    if node.term != Term::Stage(Stage::Add) || bf16_flag(node.form.name()).is_none() {
        return None;
    }
    let (&a, &b) = (node.args.first()?, node.args.get(1)?);
    let n = *node.shape.last()?;
    for (mm, bias) in [(a, b), (b, a)] {
        let bn = tree.node(bias);
        let Some(b_bf16) = bf16_flag(bn.form.name()) else {
            continue;
        };
        let ok = mm != bias
            && !tree.root(mm)
            && tree.node(mm).shape == node.shape
            && bn.shape != node.shape
            && tree.elements(bias) == n
            && bn.shape.last() == Some(&n);
        if ok
            && let Some(Ok(s)) = find_base(
                tree,
                mm,
                act | EPI_BIAS,
                Some((bias, b_bf16)),
                Some(out_bf16),
            )
        {
            return Some(s);
        }
    }
    None
}

fn find_epi(tree: &Tree, at: T) -> Option<MetalSite> {
    let node = tree.node(at);
    let out_bf16 = bf16_flag(node.form.name())?;
    let bits = match node.term {
        Term::Stage(Stage::Act(Act::Gelu)) => EPI_GELU,
        Term::Stage(Stage::Act(Act::GeluTanh)) => EPI_GELU_TANH,
        Term::Stage(Stage::Add) => return find_add(tree, at, 0, out_bf16),
        _ => return None,
    };
    let inner = *node.args.first()?;
    if tree.root(inner) {
        return None;
    }
    find_add(tree, inner, bits, out_bf16)
        .or_else(|| find_base(tree, inner, bits, None, Some(out_bf16))?.ok())
}

pub(crate) fn find_site(tree: &Tree, at: T) -> Option<Result<MetalSite, String>> {
    find_base(tree, at, 0, None, None).or_else(|| find_epi(tree, at).map(Ok))
}
