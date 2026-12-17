//! CUDA Blackwell rules for DeepSeek-V4.1 pooling, indexing, and attention.

use tessera_cuda_attention::MLA_COMMON_CUH;
use tessera_graph::Op;
use tessera_lower::form::{Load as Stored, kv_read};
use tessera_lower::kept::Layout;
use tessera_lower::{Read, T, Term, Tree};

pub(crate) const LOCAL: &[(&str, &str)] = &[("mla_common.cuh", MLA_COMMON_CUH)];

pub(crate) fn fmt_code(name: &str) -> Option<u8> {
    match name {
        "f32" => Some(0),
        "bf16" => Some(1),
        "fp8" => Some(2),
        "nvfp4_g16" => Some(4),
        _ => None,
    }
}

pub(crate) struct KeptCache {
    pub(crate) layout: &'static dyn Layout,
    pub(crate) context: usize,
    pub(crate) sparse: bool,
    pub(crate) read: Read,
    pub(crate) dep: Option<Read>,
    pub(crate) form: &'static dyn Stored,
}

pub(crate) fn resolve_cache(tree: &Tree, id: T) -> Option<KeptCache> {
    let node = tree.node(id);
    let (ki, read, dep, form) = match node.term {
        Term::Op(Op::Append(ki)) => (ki, Read::Node(id), None, kv_read(node.form)),
        Term::Op(Op::CacheComp(c)) => (
            c.kept,
            Read::Kept(c.kept),
            Some(Read::Node(id)),
            kv_read(tree.kept_row_form(c.kept)),
        ),
        _ => return None,
    };
    let (_, layout, context) = tree.kept_layout(ki)?;
    Some(KeptCache {
        layout,
        context,
        sparse: tree.is_sparse_kept(ki),
        read,
        dep,
        form,
    })
}

mod attend;
mod grouped_mx4;
mod grouped_mx4_prep;
mod index;
mod picked_mx4;
mod pool;
mod rope_tail;
mod route;
mod stacked_mx8;
