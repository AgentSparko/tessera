//! Tree-topology attention, tree-causal mask, and KV compaction rules.

mod common;
mod cpu;
mod cuda_compact;
mod cuda_gqa;
mod cuda_indexer;
mod cuda_mla;
mod group_tree;
mod metal_compact;
mod metal_gqa;

/// Builds `[Rows, 3]` tree masks `[base, lo, hi]` from parents.
pub fn tree_meta(base: u32, parents: &[i32]) -> Vec<u32> {
    assert!(
        parents.len() <= 64,
        "tree metadata supports at most 64 nodes"
    );
    let mut masks = vec![0u64; parents.len()];
    for (i, &p) in parents.iter().enumerate() {
        let anc = if p >= 0 { masks[p as usize] } else { 0 };
        masks[i] = (1u64 << i) | anc;
    }
    masks
        .into_iter()
        .flat_map(|v| [base, v as u32, (v >> 32) as u32])
        .collect()
}
