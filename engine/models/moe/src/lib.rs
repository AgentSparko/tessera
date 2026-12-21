//! Latent-attention and routed-expert models, with their vision towers.

tessera_automod::dir!("src", skip = ["kda"]);
mod kda;

/// Opens a tree-verify entry with optional PLE and mask.
pub(crate) fn tree_verify_entry(
    m: &tessera_trace::Model,
    host_embed: bool,
    masked: bool,
) -> (
    [tessera_trace::Tensor; 6],
    Option<tessera_trace::Tensor>,
    Option<tessera_trace::Tensor>,
) {
    use tessera_models_core::shared::port;
    use tessera_trace::DimName::{Hidden, Rows};
    use tessera_trace::{DType, EntryKind, Role, mask_port};
    let mut ports = vec![
        port(Role::Tokens, [Rows], DType::U32),
        port(Role::Positions, [Rows], DType::U32),
        port(Role::Slots, [Rows], DType::U32),
        port(Role::RopePositions, [Rows], DType::U32),
        port(Role::TreeMeta, vec![Rows.into(), 3u64.into()], DType::U32),
        port(Role::TreeParents, [Rows], DType::U32),
    ];
    if host_embed {
        ports.push(port(Role::Ple, [Rows, Hidden], DType::F32));
    }
    if masked {
        ports.push(mask_port());
    }
    let mut ins = m.entry_many(EntryKind::Step, &ports).into_iter();
    let mut next = || ins.next().unwrap();
    let base = [next(), next(), next(), next(), next(), next()];
    let ple = host_embed.then(&mut next);
    (base, ple, ins.next())
}

/// Finishes a snapshot KV compaction entry across `kept` caches.
pub(crate) fn compact_kv_entry<'a>(
    m: &tessera_trace::Model,
    kept: impl IntoIterator<Item = &'a tessera_trace::Kept>,
) -> tessera_trace::Graph {
    use tessera_models_core::shared::port;
    use tessera_trace::DimName::Rows;
    use tessera_trace::{DType, EntryKind, Role, Tensor};
    let [cs, csrc, cdst] = m.entry(
        EntryKind::Step,
        [
            port(Role::Slots, [Rows], DType::U32),
            port(Role::CompactSrc, [Rows], DType::U32),
            port(Role::CompactDst, [Rows], DType::U32),
        ],
    );
    let compacts: Vec<Tensor> = kept
        .into_iter()
        .map(|k| m.compact_kept(k, &cs, &csrc, &cdst))
        .collect();
    let outs: Vec<(Role, &Tensor)> = compacts.iter().map(|t| (Role::CompactDst, t)).collect();
    m.finish_many(&outs)
}
