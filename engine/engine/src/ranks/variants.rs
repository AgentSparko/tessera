//! Graph-sharding variants and causal zigzag ordering across ranks.

use crate::Asks;
use tessera_graph::Graph;
use tessera_lower::{Device, Wants};
use tessera_run::Ranks;

/// Builds the two-microbatch overlap graph and its row threshold.
pub(crate) fn build_split(graph: &Graph, entry: usize, min: usize) -> Option<(Graph, usize)> {
    tessera_graph::split_batch(graph, entry)
        .ok()
        .map(|g| (g, min))
}

/// Builds the row-owned graph and its minimum row threshold.
pub(crate) fn build_owned(graph: &Graph, min: usize, attn: bool) -> Option<(Graph, usize)> {
    let has_sum = graph.nodes.iter().any(|n| {
        matches!(
            &n.op,
            tessera_graph::Op::Row(r) if r.0.contains(&tessera_graph::Stage::AllReduce)
        )
    });
    if !has_sum {
        return None;
    }
    let out = if attn {
        tessera_graph::own_rows_attn(graph)
    } else {
        tessera_graph::own_rows(graph)
    };
    out.ok().map(|g| (g, min))
}

/// Optional transformed graph paired with its minimum row count.
pub(crate) type Variant = Option<(Graph, usize)>;

/// Graph variants selected per launch: base, owned, split, split-owned.
pub(crate) type Variants<'a> = (&'a Graph, &'a Variant, &'a Variant, &'a Variant);

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

fn lcm(a: usize, b: usize) -> usize {
    a / gcd(a, b) * b
}

/// Rounds launch rows up to rank-aligned buckets above 64.
pub(crate) fn row_bucket_for(n: usize, ranks: usize) -> usize {
    if ranks <= 1
        || ranks.is_power_of_two()
        || ranks > 24
        || (ranks >> ranks.trailing_zeros()) != 3
        || n <= 64
    {
        return crate::row_bucket(n);
    }
    let s32 = lcm(32, ranks);
    let lim32 = 256usize.div_ceil(s32) * s32;
    if n <= lim32 {
        return n.div_ceil(s32) * s32;
    }
    let s64 = lcm(64, ranks);
    let lim64 = (768 / s64) * s64;
    if n <= lim64 {
        return n.div_ceil(s64) * s64;
    }
    let s128 = lcm(128, ranks);
    let lim128 = tessera_engine_settings::FAST_MAX_ROWS.div_ceil(s128) * s128;
    if n <= lim128 {
        return n.div_ceil(s128) * s128;
    }
    let s256 = lcm(256, ranks);
    n.div_ceil(s256)
        .checked_next_power_of_two()
        .and_then(|p| p.checked_mul(s256))
        .unwrap_or(n)
}

/// Rank alignment and own-rows floor (`1` legacy).
pub(crate) fn bucket_ranks(device: &Device) -> (usize, usize) {
    let r = device.ranks();
    let min_own = device.knobs.rank_thresholds().0;
    if r <= 1 || r.is_power_of_two() || r > 24 || (r >> r.trailing_zeros()) != 3 || min_own == 0 {
        return (1, 0);
    }
    let w = device.division().0;
    if w.first().copied().unwrap_or(0) > 0 && w.windows(2).all(|p| p[0] == p[1]) {
        (r, crate::row_bucket(min_own))
    } else {
        (1, 0)
    }
}

/// Launch row cap from slots, context, ring, graph.
pub(crate) fn graph_row_cap(
    graph: &Graph,
    slots: usize,
    context: usize,
    ring_chunk: usize,
) -> usize {
    let base = slots.max(1).saturating_mul(context.max(1));
    let ring = (ring_chunk > 0).then_some(ring_chunk);
    let g = graph
        .dims
        .iter()
        .find(|d| d.name == tessera_graph::DimName::Rows);
    base.min(ring.unwrap_or(usize::MAX))
        .min(g.map_or(usize::MAX, |d| d.size.max() as usize))
}

/// Rank-aligned bucket up to `cap`, else legacy `row_bucket`.
pub(crate) fn row_bucket_capped(n: usize, (ranks, floor): (usize, usize), cap: usize) -> usize {
    let b = row_bucket_for(n, ranks);
    if b >= floor && b <= cap {
        b
    } else {
        crate::row_bucket(n)
    }
}

fn even_rows(device: &Device, rows: usize) -> bool {
    let parts = device.division();
    let ranks = parts.ranks();
    let each = parts.rows(rows, 0).1;
    ranks > 1 && each > 0 && (1..ranks).all(|r| parts.rows(rows, r).1 == each)
}

/// Picks split-owned, split, owned, or base graph for `filled` rows.
pub(crate) fn pick_graph<'a>(
    (base, owned, split, split_owned): Variants<'a>,
    device: &Device,
    allow_split: bool,
    filled: usize,
    sizes: &mut Vec<(tessera_graph::DimName, u64)>,
) -> &'a Graph {
    if let Some((g, min)) = split
        && allow_split
        && *min > 0
        && filled >= *min
        && filled.is_multiple_of(2)
    {
        let half = filled / 2;
        sizes.push((tessera_graph::HALF_ROWS, half as u64));
        if let Some((sg, _)) = split_owned
            && owned.as_ref().is_some_and(|(_, om)| *om > 0 && half >= *om)
            && even_rows(device, half)
        {
            return sg;
        }
        return g;
    }
    if let Some((g, min)) = owned
        && *min > 0
        && filled >= *min
        && even_rows(device, filled)
    {
        return g;
    }
    base
}

/// Whether every wanted output of `entry` is indexed by `Picks`.
pub(crate) fn order_free(graph: &Graph, entry: usize, wants: Wants) -> bool {
    let e = &graph.entries[entry];
    let has_picks = e
        .inputs
        .iter()
        .any(|p| p.role == tessera_graph::Role::Picks);
    let picks_dim = tessera_graph::DimExpr::Dim(tessera_graph::DimName::Picks);
    e.outputs.iter().enumerate().all(|(i, o)| {
        !wants.has(i) || (has_picks && graph.node(o.node).ty.shape.0.first() == Some(&picks_dim))
    })
}

/// Block-zigzag permutation `(perm, inv)` balancing causal lengths across ranks.
pub(crate) fn zigzag_order(
    filled: usize,
    chunks: usize,
    ranks: usize,
    page: usize,
) -> Option<(Vec<usize>, Vec<u32>)> {
    if ranks <= 1 || chunks == 0 || !filled.is_multiple_of(chunks) {
        return None;
    }
    let len = filled / chunks;
    if !len.is_multiple_of(ranks) {
        return None;
    }
    let per = len / ranks;
    if per < 2 || !per.is_multiple_of(2) {
        return None;
    }
    let half_per = per / 2;
    let mut block = 1usize;
    while block * 2 <= page && half_per.is_multiple_of(block * 2) {
        block *= 2;
    }
    let pairs = half_per / block;
    let stride = 2 * ranks * block;
    let mut perm = vec![0usize; filled];
    let mut inv = vec![0u32; filled];
    for c in 0..chunks {
        let base = c * len;
        for p in 0..pairs {
            let cycle = base + p * stride;
            for r in 0..ranks {
                let dst = base + r * per + 2 * p * block;
                let fwd = cycle + r * block;
                let rev = cycle + (2 * ranks - 1 - r) * block;
                for k in 0..block {
                    perm[dst + k] = fwd + k;
                    inv[fwd + k] = (dst + k) as u32;
                    perm[dst + block + k] = rev + k;
                    inv[rev + k] = (dst + block + k) as u32;
                }
            }
        }
    }
    Some((perm, inv))
}

/// Profile state preserved across engine eviction or reload.
pub struct ParkedProfile {
    pub(crate) carried: Option<Ranks>,
    pub(crate) epoch: u64,
    pub(crate) periodic: Option<(u64, Option<Ranks>)>,
    pub(crate) asks: Option<Asks>,
    pub(crate) sink: Option<Box<dyn FnMut(Ranks) + Send>>,
}

impl Drop for ParkedProfile {
    fn drop(&mut self) {
        self.flush();
    }
}

impl ParkedProfile {
    /// Emits any carried profile if never resumed.
    pub(crate) fn flush(&mut self) {
        if let Some(ranks) = self.carried.take() {
            match &mut self.sink {
                Some(sink) => sink(ranks),
                None => eprintln!("profile of {} launches:\n{ranks}", ranks.launches),
            }
        }
        if let Some((_, Some(ranks))) = self.periodic.take() {
            eprintln!("profile of {} launches:\n{ranks}", ranks.launches);
        }
    }
}

/// Active profiling mode: dynamic or periodic.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ProfileMode {
    Dynamic(u64),
    Periodic { every: u64, done: u64, since: u64 },
}

impl ProfileMode {
    pub(super) fn same_on(prev: Option<Self>, next: Self) -> bool {
        match (prev, next) {
            (Some(Self::Dynamic(_)), Self::Dynamic(_)) => true,
            (Some(a), b) => a == b,
            _ => false,
        }
    }

    pub(super) fn keep_on_stop(self, has_asks: bool) -> Option<u64> {
        match self {
            Self::Dynamic(launches) => Some(launches),
            Self::Periodic { since, .. } if !has_asks && since > 0 => Some(since),
            Self::Periodic { .. } => None,
        }
    }
}

/// Separate dynamic and periodic carried profile state.
#[derive(Default)]
pub(crate) struct ProfileCarry {
    pub(crate) dynamic: Option<tessera_run::Ranks>,
    pub(crate) periodic: Option<tessera_run::Ranks>,
    pub(crate) carrying: bool,
    pub(crate) epoch: u64,
    pub(crate) sync_periodic: bool,
}

pub(super) fn decode_profile_mode(payload: &[u8]) -> ProfileMode {
    match payload.split_first_chunk::<16>() {
        Some((b, _)) => ProfileMode::Periodic {
            every: u64::from_le_bytes(b[..8].try_into().expect("8")),
            done: u64::from_le_bytes(b[8..].try_into().expect("8")),
            since: 0,
        },
        None => ProfileMode::Dynamic(0),
    }
}

pub(super) fn encode_periodic_on(tag: u32, every: u64, done: u64) -> [u8; 20] {
    let mut buf = [0u8; 20];
    buf[..4].copy_from_slice(&tag.to_le_bytes());
    buf[4..12].copy_from_slice(&every.to_le_bytes());
    buf[12..20].copy_from_slice(&done.to_le_bytes());
    buf
}

pub(super) fn emit_ranks(
    profiled: &mut Option<Box<dyn FnMut(Ranks) + Send>>,
    alone: bool,
    ranks: &Ranks,
) {
    match profiled {
        Some(sink) => sink(ranks.clone()),
        None if alone && ranks.profiles.len() == 1 => {
            if let Some(p) = &ranks.profiles[0] {
                eprintln!(
                    "profile of {} launches:\n{}",
                    ranks.launches,
                    p.report(ranks.launches)
                );
            }
        }
        None => eprintln!("profile of {} launches:\n{ranks}", ranks.launches),
    }
}

pub(super) fn single_rank(launches: u64, profile: tessera_run::Profile) -> tessera_run::Ranks {
    tessera_run::Ranks {
        launches,
        profiles: vec![Some(profile)],
    }
}

pub(super) fn merge_ranks(
    carried: Option<tessera_run::Ranks>,
    now: Option<tessera_run::Ranks>,
) -> Option<tessera_run::Ranks> {
    match (carried, now) {
        (Some(mut a), Some(b)) => {
            a.launches += b.launches;
            let len = a.profiles.len().max(b.profiles.len());
            a.profiles.resize_with(len, || None);
            for (slot, next) in a.profiles.iter_mut().zip(b.profiles) {
                match (slot.as_mut(), next) {
                    (Some(p0), Some(p1)) => p0.merge(p1),
                    (None, Some(p1)) => *slot = Some(p1),
                    _ => {}
                }
            }
            Some(a)
        }
        (a, b) => a.or(b),
    }
}

/// Encodes COW page copies for follower ranks.
pub(super) fn encode_copies(
    words: &mut tessera_engine_comm::Writer,
    copies: &[(usize, tessera_kv::PageCopy, Option<bool>)],
) {
    words.u32(copies.len() as u32);
    for &(page, c, sparse) in copies {
        let sp = match sparse {
            None => 0u32,
            Some(false) => 1,
            Some(true) => 2,
        };
        words
            .u32(page as u32)
            .u32(c.from)
            .u32(c.to)
            .u32(c.rows as u32)
            .u32(sp);
    }
}

/// Decodes COW page copies from `words`.
pub(super) fn decode_copies(
    words: &mut tessera_engine_comm::Reader<'_>,
) -> Option<Vec<(usize, tessera_kv::PageCopy, Option<bool>)>> {
    let n = words.u32()? as usize;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let page = words.u32()? as usize;
        let from = words.u32()?;
        let to = words.u32()?;
        let rows = words.u32()? as usize;
        let sparse = match words.u32()? {
            0 => None,
            1 => Some(false),
            2 => Some(true),
            _ => return None,
        };
        out.push((page, tessera_kv::PageCopy { from, to, rows }, sparse));
    }
    Some(out)
}
