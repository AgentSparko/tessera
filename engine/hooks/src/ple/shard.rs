//! Row-owned and head-sharded PLE feeds across ranks.

use std::io;
use tessera_graph::{Graph, NodeId, Op, Stage};
use tessera_mem::Tensor;

/// Native-endian bytes of `vals`.
pub fn pack_f32_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_ne_bytes());
    }
    out
}

/// Reassembles per-rank head-shard bytes into full PLE rows.
pub fn scatter_head_shards(
    tables: &[(usize, usize)],
    parts: &[Vec<u8>],
    filled: usize,
    embed_dim: usize,
    world: usize,
) -> io::Result<Tensor> {
    let my_dim = embed_dim / world;
    let expect = filled * my_dim * 4;
    if parts.len() != world || parts.iter().any(|p| p.len() != expect) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "PLE head-shard exchange size mismatch",
        ));
    }
    let mut out = vec![0.0f32; filled * embed_dim];
    for (rk, bytes) in parts.iter().enumerate() {
        for r in 0..filled {
            let mut src_f = r * my_dim;
            let mut col_off = 0usize;
            for &(heads, dim) in tables {
                for h in (rk..heads).step_by(world) {
                    let dst = &mut out[r * embed_dim + col_off + h * dim..][..dim];
                    let (quads, _) = bytes[src_f * 4..(src_f + dim) * 4].as_chunks::<4>();
                    for (o, b) in dst.iter_mut().zip(quads) {
                        *o = f32::from_ne_bytes(*b);
                    }
                    src_f += dim;
                }
                col_off += heads * dim;
            }
        }
    }
    Ok(Tensor::f32(vec![filled, embed_dim], out))
}

/// Whether every consumer of `entry`'s `port` slices it with `Stage::OwnRows`.
pub fn ple_is_owned(graph: &Graph, entry: usize, port: usize) -> bool {
    let want = Op::Input {
        entry: entry as u32,
        port: port as u32,
    };
    let Some(pos) = graph.nodes.iter().position(|n| n.op == want) else {
        return false;
    };
    let id = NodeId(pos as u32);
    let mut seen = false;
    for n in &graph.nodes[pos + 1..] {
        if !n.args.contains(&id) {
            continue;
        }
        seen = true;
        if !matches!(&n.op, Op::Row(r) if r.0.as_slice() == [Stage::OwnRows]) {
            return false;
        }
    }
    seen
}

/// Returns this rank's row range when `ple_feeds` are all owned.
pub fn owned_slice(
    dev: &tessera_lower::Device,
    graph: &Graph,
    entry: usize,
    ple_feeds: &[usize],
    filled: usize,
) -> Option<(usize, usize)> {
    (dev.ranks() > 1
        && !ple_feeds.is_empty()
        && ple_feeds.iter().all(|&p| ple_is_owned(graph, entry, p)))
    .then(|| {
        let (first, count) = dev.division().rows(filled, dev.rank as usize);
        (first, first + count)
    })
    .filter(|&(lo, hi)| lo > 0 || hi < filled)
}
