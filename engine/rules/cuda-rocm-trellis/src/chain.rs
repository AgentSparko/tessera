//! Site matchers for gated trellis MoE chains.

use super::moe::{coded_compute, parse_trellis};
use tessera_linear::io::BLOCK;
use tessera_lower::sites::Coded;
use tessera_lower::{Compute, T, Tree};

/// Coded down, gate and up of a gated MoE chain.
pub struct CodedChain {
    pub down: Coded,
    pub down_reads: Vec<T>,
    pub dk2: u32,
    pub dbook: u32,
    pub gate: Coded,
    pub gate_reads: Vec<T>,
    pub gk2: u32,
    pub gbook: u32,
    pub up: Coded,
    pub up_reads: Vec<T>,
    pub uk2: u32,
    pub ubook: u32,
    /// The compute all three projections share.
    pub compute: Compute,
}

/// Walks the rotated trellis down, gate and up below `down_at`.
pub fn walk_chain(tree: &Tree, down_at: T) -> Option<CodedChain> {
    let (down, down_reads) = Coded::find_capped(tree, down_at, BLOCK)?;
    let (dk2, dbook) = parse_trellis(&down)?;
    if !down.turned || !matches!(down.post, 0 | 1) || down.repeat != 1 {
        return None;
    }

    let gate_t = down_reads[0];
    let (gate, gate_reads) = (!tree.root(gate_t))
        .then(|| Coded::find_capped(tree, gate_t, BLOCK))
        .flatten()?;
    let (gk2, gbook) = parse_trellis(&gate)?;
    let gate_ok = gate.turned
        && matches!(gate.post, 2 | 4 | 7)
        && (gate.rows, gate.n, gate.count, gate.first, gate_reads[2])
            == (down.rows, down.k, down.count, down.first, down_reads[2]);
    if !gate_ok {
        return None;
    }

    let up_t = *gate_reads.get(5)?;
    let (up, up_reads) = (!tree.root(up_t))
        .then(|| Coded::find_capped(tree, up_t, BLOCK))
        .flatten()?;
    let (uk2, ubook) = parse_trellis(&up)?;
    let key = |c: &Coded, r: &[T]| (c.rows, c.n, c.k, c.count, c.first, c.repeat, r[0], r[2]);
    let up_ok =
        up.turned && matches!(up.post, 0 | 3 | 6) && key(&up, &up_reads) == key(&gate, &gate_reads);
    if !up_ok {
        return None;
    }

    let compute = coded_compute(tree, down_at, down_reads.get(5).copied())?;
    let shared = [(gate_t, Some(up_t)), (up_t, None)]
        .into_iter()
        .all(|(node_t, skip)| coded_compute(tree, node_t, skip) == Some(compute));
    shared.then_some(CodedChain {
        down,
        down_reads,
        dk2,
        dbook,
        gate,
        gate_reads,
        gk2,
        gbook,
        up,
        up_reads,
        uk2,
        ubook,
        compute,
    })
}
