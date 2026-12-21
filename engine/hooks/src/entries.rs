//! Step and unembed entry discovery by port roles.

use crate::Error;
use crate::visual::fillable;
use tessera_graph::{EntryKind, Graph, Role};

/// Top-k confidence width for unembed `Candidates` and `Picks`.
pub fn conf_k(graph: &Graph, entry: usize) -> Option<usize> {
    let outs = &graph.entries.get(entry)?.outputs;
    let cands = outs.iter().find(|o| o.role == Role::Candidates)?;
    let _picks = outs.iter().find(|o| o.role == Role::Picks)?;
    let k = graph
        .node(cands.node)
        .ty
        .shape
        .0
        .get(1)?
        .value(&graph.dims, &|_| None)? as usize;
    (k > 0).then_some(k)
}

/// Discovered step entries: full, sparse, tree-verify, and KV compact.
#[derive(Default)]
pub struct StepEntries {
    pub full: Option<usize>,
    pub sparse: Option<usize>,
    pub tree: Option<usize>,
    pub compact: Option<usize>,
}

fn tree_fillable(role: Role) -> bool {
    (fillable(role) && role != Role::Candidates)
        || matches!(
            role,
            Role::RopePositions | Role::TreeMeta | Role::TreeParents
        )
}

fn compact_fillable(role: Role) -> bool {
    matches!(role, Role::Slots | Role::CompactSrc | Role::CompactDst)
}

/// Finds plain, candidate-scored, tree-verify, and compact step entries.
pub fn step_entries(g: &Graph) -> Result<StepEntries, Error> {
    let mut out = StepEntries::default();
    for (at, e) in g.entries.iter().enumerate() {
        if e.kind != EntryKind::Step {
            continue;
        }
        let has = |role| e.inputs.iter().any(|p| p.role == role);
        let (slot, ok): (&mut Option<usize>, fn(Role) -> bool) = if has(Role::CompactSrc) {
            (&mut out.compact, compact_fillable)
        } else if has(Role::TreeMeta) {
            (&mut out.tree, tree_fillable)
        } else if has(Role::Candidates) {
            (&mut out.sparse, fillable)
        } else {
            (&mut out.full, fillable)
        };
        if slot.is_some() {
            continue;
        }
        if let Some(p) = e.inputs.iter().find(|p| !ok(p.role)) {
            return Err(Error::Port {
                entry: at,
                role: p.role,
            });
        }
        *slot = Some(at);
    }
    Ok(out)
}
