//! Generated matmul kernels, registered as lowering rules.

mod balance;
mod dense;
mod dwconv;
pub mod io;
mod lanes;
mod picked;
mod product;
#[cfg(test)]
mod product_test;
mod site;
mod stacked;
mod thin;
mod tiled;
pub mod trellis_form;
mod turned;

pub use dense::{Dense, launch_args};
pub use dwconv::{DwSpec, dwconv_spec, find_dwconv};
pub use product::{Product, Variant};
pub use site::{
    BatchedSite, Epi, MatmulBase, MmDims, check_mm_base, check_mm_base_f16, check_mm_base_with,
    epi_mid_bf16, gemv_epilogue, is_io, match_batched, match_cuda_site, match_epi_site,
    match_f16_site, match_mm_site, match_trellis_site,
};
pub use stacked::blocks;
pub use tiled::{BF16, PARTS, SCHEDULES, Schedule, Tiled};
pub use turned::Turned;

use tessera_graph::DimName;
use tessera_lower::Tree;
use tessera_lower::module::Target;

/// Knob target resolved against plan `Rows`, falling back to `fallback`.
pub fn plan_target<'a>(tree: &'a Tree<'_>, fallback: usize) -> Target<'a> {
    Target {
        rows: tree.size(DimName::Rows).unwrap_or(fallback as u64),
        chip: &tree.chip,
    }
}

/// True when `t` feeds a single fusible elementwise consumer.
fn has_fused_reader(tree: &tessera_lower::Tree, t: tessera_lower::T) -> bool {
    if tree.root(t) {
        return false;
    }
    let mut reader = None;
    for u in ((t.0 + 1)..tree.len() as u32).map(tessera_lower::T) {
        if tree.node(u).args.contains(&t) {
            if reader.is_some() {
                return false;
            }
            reader = Some(u);
        }
    }
    reader.is_some_and(|u| {
        matches!(
            tree.node(u).term,
            tessera_lower::Term::Stage(
                tessera_graph::Stage::Add
                    | tessera_graph::Stage::Mul
                    | tessera_graph::Stage::Act(_)
            )
        )
    })
}

/// Sibling MXFP8 matmuls sharing one input.
pub type SiblingGroup = (
    MatmulBase,
    Vec<(tessera_lower::T, tessera_lower::T, usize)>,
    bool,
);

/// Collects up to three sibling MXFP8 matmuls ending at `at`.
pub fn find_mxfp8_siblings(
    tree: &tessera_lower::Tree,
    at: tessera_lower::T,
    min_n: usize,
    k_align: usize,
) -> Option<SiblingGroup> {
    use tessera_lower::T;
    let first = check_mm_base_with(tree, at, true, false)?.ok()?;
    if !io::mx8_weight(first.form)
        || first.x_mx8
        || first.n < min_n
        || !first.n.is_multiple_of(16)
        || !first.k.is_multiple_of(k_align)
        || has_fused_reader(tree, at)
    {
        return None;
    }
    let y_form = tree.node(at).form.name();
    let y_bf16 = matches!(y_form, "bf16");
    if !y_bf16 && y_form != "f32" {
        return None;
    }
    let want_c = tree.compute_at(at);
    let mut group = Vec::with_capacity(3);
    group.push((at, first.w, first.n));
    for i in ((first.x.0 + 1)..at.0).rev() {
        let t = T(i);
        let Some(Ok(s)) = check_mm_base_with(tree, t, true, false) else {
            continue;
        };
        if s.x == first.x
            && s.m == first.m
            && s.k == first.k
            && s.x_bf16 == first.x_bf16
            && s.form.name() == first.form.name()
            && !s.x_mx8
            && s.n >= min_n
            && s.n.is_multiple_of(16)
            && tree.node(t).form.name() == y_form
            && tree.compute_at(t) == want_c
            && !tree.outputs.iter().any(|(o, _)| *o == t)
            && !((t.0 + 1)..at.0)
                .map(T)
                .any(|u| tree.node(u).args.contains(&t))
            && !has_fused_reader(tree, t)
        {
            group.push((t, s.w, s.n));
            if group.len() == 3 {
                break;
            }
        }
    }
    (group.len() >= 2).then_some((first, group, y_bf16))
}
