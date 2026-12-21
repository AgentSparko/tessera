//! Tree-topology KDA and causal conv verification lowering rules.

mod cpu;
mod cuda_conv;
mod cuda_kda;
pub mod lazy_commit;

use tessera_graph::{DType, Math, Op, Order};
use tessera_lower::form::{Load as Stored, writable};
use tessera_lower::{Extent, Keeping, Read, T, Term, Tree};

/// Max tree nodes (`u64` ancestor mask width).
pub(crate) const MAX_NODES: usize = u64::BITS as usize;
/// Maximum key width per KDA head.
pub(crate) const MAX_KEY: usize = 128;
/// Maximum causal conv history depth (`taps - 1`).
pub(crate) const MAX_HIST: usize = 8;

/// Names of all tree-topology KDA and conv lowering rules.
pub const RULES: &[&str] = &[
    "cpu_tree_kda_rows",
    "tree_kda_rows",
    "cpu_tree_conv_rows",
    "tree_conv_rows",
    "cuda_tree_kda_rows",
    "cuda_tree_conv_rows",
];

/// Matched tree-KDA op parameters and input read list.
pub(crate) struct KdaSpec {
    pub scale: f32,
    pub seqs: usize,
    pub rows: Extent,
    pub heads: usize,
    pub kv_heads: usize,
    pub key_width: usize,
    pub width: usize,
    pub householder: usize,
    pub vector_decay: bool,
    pub fast_math: bool,
    pub keeping: Keeping,
    pub bf16_mask: u32,
    pub reads: Vec<Read>,
}

/// Matched tree-conv op parameters and input read list.
pub(crate) struct ConvSpec {
    pub seqs: usize,
    pub rows: Extent,
    pub width: usize,
    pub taps: usize,
    pub fast_math: bool,
    pub keeping: Keeping,
    pub bf16_mask: u32,
    pub reads: Vec<Read>,
}

pub(crate) fn plain_bf16(form: &dyn Stored) -> Option<bool> {
    match form.name() {
        "f32" => Some(false),
        "bf16" => Some(true),
        _ => None,
    }
}

pub(crate) fn io_match(bf16: bool, form: &dyn Stored) -> bool {
    form.name() == if bf16 { "bf16" } else { "f32" }
}

pub(crate) fn match_kda(tree: &Tree, at: T, flat_jobs: bool) -> Option<KdaSpec> {
    let node = tree.node(at);
    let Term::Op(Op::Delta(d)) = &node.term else {
        return None;
    };
    if !d.tree || d.householder == 0 {
        return None;
    }
    let householder = d.householder as usize;
    let num = tree.g.node(node.from).numerics.unwrap_or_default();
    if num.accumulate != DType::F32 {
        return None;
    }
    let idx = d.state?;
    let [q_t, k_t, v_t, dec_t, rate_t, slots, positions, parents] = node.args[..] else {
        return None;
    };
    let (q, k, v, rate) = (
        tree.node(q_t),
        tree.node(k_t),
        tree.node(v_t),
        tree.node(rate_t),
    );
    let &[row_n, kv_heads, key_width] = &q.shape[..] else {
        return None;
    };
    let (heads, width) = if householder == 1 {
        let (&[_, k_h, k_d], &[_, heads, width], &[_, r_h]) =
            (&k.shape[..], &v.shape[..], &rate.shape[..])
        else {
            return None;
        };
        if k_h != kv_heads || k_d != key_width || r_h != heads {
            return None;
        }
        (heads, width)
    } else {
        let (&[_, k_h, k_hh, k_d], &[_, heads, v_hh, width], &[_, r_h, r_hh]) =
            (&k.shape[..], &v.shape[..], &rate.shape[..])
        else {
            return None;
        };
        if k_h != kv_heads
            || k_hh != householder
            || k_d != key_width
            || v_hh != householder
            || r_h != heads
            || r_hh != householder
        {
            return None;
        }
        (heads, width)
    };
    let seqs = *tree.fixed_kept(idx)?.first()?;
    let rows = q.extents[0];
    let ids_ok = [slots, positions, parents]
        .into_iter()
        .all(|id| tree.node(id).shape.as_slice() == [row_n]);
    let sh_ok = seqs
        .checked_mul(heads)
        .is_some_and(|n| n <= i32::MAX as usize);
    let jobs_ok = !flat_jobs
        || seqs
            .checked_mul(heads)
            .and_then(|n| n.checked_mul(width))
            .is_some_and(|n| n <= u32::MAX as usize);
    let out_ok = rows
        .most()
        .checked_mul(heads)
        .and_then(|n| n.checked_mul(householder))
        .and_then(|n| n.checked_mul(width))
        .is_some();
    let key_ok = rows
        .most()
        .checked_mul(kv_heads)
        .and_then(|n| n.checked_mul(householder))
        .and_then(|n| n.checked_mul(key_width))
        .is_some();
    if !ids_ok
        || !sh_ok
        || !jobs_ok
        || !out_ok
        || !key_ok
        || seqs == 0
        || heads == 0
        || kv_heads == 0
        || !heads.is_multiple_of(kv_heads)
        || key_width == 0
        || key_width > MAX_KEY
        || width == 0
        || width > u32::MAX as usize
        || rows.most() == 0
        || rows.most() > MAX_NODES
    {
        return None;
    }
    let mut bf16_mask = 0u32;
    for (i, r) in [q_t, k_t, v_t, dec_t, rate_t].into_iter().enumerate() {
        if plain_bf16(tree.node(r).form).unwrap_or(false) {
            bf16_mask |= 1u32 << i;
        }
    }
    if plain_bf16(writable(node.form)).unwrap_or(false) {
        bf16_mask |= 1u32 << 5;
    }
    let reads = vec![
        Read::Node(q_t),
        Read::Node(k_t),
        Read::Node(v_t),
        Read::Node(dec_t),
        Read::Node(rate_t),
        Read::Node(slots),
        Read::Node(positions),
        Read::Node(parents),
        Read::Kept(idx),
    ];
    Some(KdaSpec {
        scale: d.scale,
        seqs,
        rows,
        heads,
        kv_heads,
        key_width,
        width,
        householder,
        vector_decay: tree.node(dec_t).shape.len() == 3,
        fast_math: num.math == Math::Approx && num.order != Order::Fixed,
        keeping: tree.keeping(),
        bf16_mask,
        reads,
    })
}

pub(crate) fn match_conv(tree: &Tree, at: T, flat_jobs: bool) -> Option<ConvSpec> {
    let node = tree.node(at);
    let Term::Op(Op::Conv(c)) = node.term else {
        return None;
    };
    if !c.tree || c.dilation != 1 {
        return None;
    }
    let num = tree.g.node(node.from).numerics.unwrap_or_default();
    let idx = c.state?;
    let [x, w, slots, positions, parents] = node.args[..] else {
        return None;
    };
    if tree.node(w).shape.len() != 2 {
        return None;
    }
    let seqs = *tree.fixed_kept(idx)?.first()?;
    let rows = tree.node(x).extents[0];
    let row_n = *tree.node(x).shape.first()?;
    let width = *node.shape.last()?;
    let taps = *tree.node(w).shape.last()?;
    let hist = taps.checked_sub(1)?;
    let ids_ok = [slots, positions, parents]
        .into_iter()
        .all(|id| tree.node(id).shape.as_slice() == [row_n]);
    let jobs_ok = !flat_jobs
        || seqs
            .checked_mul(width)
            .is_some_and(|n| n <= u32::MAX as usize);
    let out_ok = rows.most().checked_mul(width).is_some();
    if !ids_ok
        || !jobs_ok
        || !out_ok
        || seqs == 0
        || seqs > u32::MAX as usize
        || rows.most() == 0
        || rows.most() > MAX_NODES
        || width == 0
        || width > u32::MAX as usize
        || hist == 0
        || hist > MAX_HIST
    {
        return None;
    }
    let mut bf16_mask = 0u32;
    if plain_bf16(tree.node(x).form).unwrap_or(false) {
        bf16_mask |= 1;
    }
    if plain_bf16(tree.node(w).form).unwrap_or(false) {
        bf16_mask |= 2;
    }
    if plain_bf16(writable(node.form)).unwrap_or(false) {
        bf16_mask |= 4;
    }
    let reads = vec![
        Read::Node(x),
        Read::Node(w),
        Read::Node(slots),
        Read::Node(positions),
        Read::Node(parents),
        Read::Kept(idx),
    ];
    Some(ConvSpec {
        seqs,
        rows,
        width,
        taps,
        fast_math: num.math == Math::Approx,
        keeping: tree.keeping(),
        bf16_mask,
        reads,
    })
}
