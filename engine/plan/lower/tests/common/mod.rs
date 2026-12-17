//! Graph and rule helpers shared by the lowering tests.
#![allow(dead_code)]

use tessera_graph::{
    DType, DimExpr, Entry, EntryKind, Graph, NodeId, Output, Port, Role, TensorType,
};
use tessera_lower::Rule;
use tessera_lower::rule::ProposeFn;

/// An f32 tensor of `shape`.
pub fn f32t(shape: Vec<DimExpr>) -> TensorType {
    TensorType::new(shape, DType::F32)
}

/// Pushes an entry reading `ins` and returning `outs` as logits.
pub fn push_entry(g: &mut Graph, kind: EntryKind, ins: &[(Role, &TensorType)], outs: &[NodeId]) {
    let port = |&(role, ty): &(Role, &TensorType)| Port {
        role,
        ty: ty.clone(),
    };
    let output = |&node: &NodeId| Output {
        role: Role::Logits,
        node,
    };
    let inputs = ins.iter().map(port).collect();
    let outputs = outs.iter().map(output).collect();
    g.entries.push(Entry {
        kind,
        inputs,
        outputs,
    });
}

/// A rule made at run time by a test.
pub fn made(name: &'static str, f: ProposeFn) -> &'static Rule {
    Rule::made(name, module_path!(), f)
}
