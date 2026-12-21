//! Attention rules for the CPU and GPU. Linking registers them.

tessera_automod::dir!(
    "src",
    private,
    skip = [
        "conv",
        "flash",
        "group_index",
        "group_plan",
        "hand",
        "indexer",
        "listed",
        "qsa"
    ]
);
pub mod conv;
pub mod flash;
pub mod group_index;
pub mod group_plan;
pub mod hand;
pub mod indexer;
pub mod listed;
pub mod qsa;

use tessera_graph::DimName;
use tessera_lower::form::Load as Stored;
use tessera_lower::kept::Layout;
use tessera_lower::kernels::Map;
use tessera_lower::module::Target;
use tessera_lower::{Arg, Draft, T, Tree, sites};

/// The scalars of `kept` over `seqs` and `context`, as counts.
pub(crate) fn kept_args(
    kept: &dyn Layout,
    seqs: usize,
    context: usize,
) -> impl Iterator<Item = Arg> {
    let values = kept.values(seqs, context);
    values.into_iter().map(|v| Arg::count(v as usize))
}

/// Knob target resolved against plan `Rows`, falling back to `fallback`.
pub fn plan_target<'a>(tree: &'a Tree<'_>, fallback: usize) -> Target<'a> {
    Target {
        rows: tree.size(DimName::Rows).unwrap_or(fallback as u64),
        chip: &tree.chip,
    }
}

/// Checks a two-float-input kernel's accepted input forms.
pub(crate) fn pair_accepts(forms: [&dyn Stored; 2], input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == forms[0].name(),
        1 => form.name() == forms[1].name(),
        _ => !form.narrow(),
    }
}

/// A listed site with all keys present, and its picks.
fn fixed_list(tree: &Tree, (site, ids): (sites::Attend, T)) -> Option<(sites::Attend, T, usize)> {
    if site.sizes.keys.runtime() {
        return None;
    }
    Some((site, ids, *tree.node(ids).shape.last()?))
}

/// GPU whole sequences: scaled queries and the output length.
fn scaled(site: &sites::Attend) -> Option<(Draft, usize)> {
    let a = &site.sizes;
    // Sequences would sit at moving offsets as the keys grow.
    if a.keys.runtime() && a.seqs > 1 {
        return None;
    }
    let out = a.seqs * site.out();
    let scale = Map::scaled(site.scale, site.q_form);
    Some((Draft::new(scale, [site.q], out), out))
}
