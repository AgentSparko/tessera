//! Graph-sharding variants and causal zigzag ordering across ranks.

use tessera_engine_hooks::{Row, row_bucket};
use tessera_engine_settings::Asks;
use tessera_graph::Graph;
use tessera_lower::{Device, Wants};
use tessera_run::Ranks;

/// Builds the two-microbatch overlap graph and its row threshold.
pub(crate) fn build_split(graph: &Graph, entry: usize, min: usize) -> Option<(Graph, usize)> {
    crate::split_batch(graph, entry).ok().map(|g| (g, min))
}

/// Builds the row-owned graph and its minimum row threshold.
pub(crate) fn build_owned(
    graph: &Graph,
    min: usize,
    attn: bool,
    max_unshard: usize,
) -> Option<(Graph, usize)> {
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
        tessera_graph_passes::own_rows_attn_with(graph, max_unshard)
    } else {
        tessera_graph_passes::own_rows(graph)
    };
    out.ok().map(|g| (g, min))
}

/// Optional transformed graph paired with its minimum row count.
pub type Variant = Option<(Graph, usize)>;

/// Graph variants selected per launch: base, owned, split, split-owned.
pub type Variants<'a> = (&'a Graph, &'a Variant, &'a Variant, &'a Variant);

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
pub fn row_bucket_for(n: usize, ranks: usize) -> usize {
    if ranks <= 1 || ranks.is_power_of_two() || ranks > 24 || n <= 64 {
        return row_bucket(n);
    }
    if (ranks >> ranks.trailing_zeros()) != 3 {
        let mut s0 = lcm(2, ranks);
        while s0 * 2 <= 64 {
            s0 *= 2;
        }
        let lim0 = 4 * s0;
        if n <= lim0 {
            return n.div_ceil(s0) * s0;
        }
        let (s1, lim1) = (2 * s0, 8 * s0);
        if n <= lim1 {
            return n.div_ceil(s1) * s1;
        }
        let s2 = 4 * s0;
        let lim2 = tessera_engine_settings::FAST_MAX_ROWS.div_ceil(s2) * s2;
        if n <= lim2 {
            return n.div_ceil(s2) * s2;
        }
        let s3 = 8 * s0;
        return n
            .div_ceil(s3)
            .checked_next_power_of_two()
            .and_then(|p| p.checked_mul(s3))
            .unwrap_or(n);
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
pub fn bucket_ranks(device: &Device) -> (usize, usize) {
    let r = device.ranks();
    let min_own = device.knobs.rank_thresholds().0;
    if r <= 1 || r.is_power_of_two() || r > 24 || min_own == 0 {
        return (1, 0);
    }
    let w = device.division().0;
    if w.first().copied().unwrap_or(0) > 0 && w.windows(2).all(|p| p[0] == p[1]) {
        (r, row_bucket(min_own))
    } else {
        (1, 0)
    }
}

/// Launch row cap from slots, context, ring, graph.
pub fn graph_row_cap(graph: &Graph, slots: usize, context: usize, ring_chunk: usize) -> usize {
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
pub fn row_bucket_capped(n: usize, (ranks, floor): (usize, usize), cap: usize) -> usize {
    let b = row_bucket_for(n, ranks);
    if b >= floor && b <= cap {
        b
    } else {
        row_bucket(n)
    }
}

/// Launch row buckets: rank alignment, row cap, one-rank steps.
#[derive(Clone, Copy, Debug)]
pub struct Buckets {
    pub ranks: (usize, usize),
    pub cap: usize,
    /// 128-row steps for 257-2048 prompt rows.
    pub fine: bool,
}

impl Buckets {
    /// Legacy buckets without a row cap.
    pub const PLAIN: Self = Self {
        ranks: (1, 0),
        cap: usize::MAX,
        fine: false,
    };

    /// Padded launch rows for `n` rows.
    pub fn rows(&self, n: usize) -> usize {
        row_bucket_capped(n, self.ranks, self.cap)
    }

    /// Padded launch rows for `n` prompt rows.
    pub fn prompt(&self, n: usize) -> usize {
        let b = self.rows(n);
        if self.fine && (257..=tessera_engine_settings::FAST_MAX_ROWS).contains(&n) {
            b.min(n.div_ceil(128) * 128)
        } else {
            b
        }
    }

    /// Padded rows when `picks` of `n` rows return logits.
    pub fn fill(&self, n: usize, picks: usize) -> usize {
        if picks < n {
            self.prompt(n)
        } else {
            self.rows(n)
        }
    }
}

/// Launch row buckets for `device` up to `cap` rows.
pub fn buckets(device: &Device, cap: usize) -> Buckets {
    let chip = device.platform.arch.as_str();
    let t = tessera_lower::module::Target { rows: 0, chip };
    let def = usize::from(chip == "sm_121");
    let fine = device.ranks() <= 1 && device.knobs.at("batch", "fine_rows", &t).unwrap_or(def) == 1;
    Buckets {
        ranks: bucket_ranks(device),
        cap,
        fine,
    }
}

fn even_rows(device: &Device, rows: usize) -> bool {
    let parts = device.division();
    let ranks = parts.ranks();
    let each = parts.rows(rows, 0).1;
    ranks > 1 && each > 0 && (1..ranks).all(|r| parts.rows(rows, r).1 == each)
}

/// Picks split-owned, split, owned, or base graph for `filled` rows.
pub fn pick_graph<'a>(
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
        sizes.push((crate::HALF_ROWS, half as u64));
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
pub fn order_free(graph: &Graph, entry: usize, wants: Wants) -> bool {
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

/// Required row alignment for zigzag ordering, or `0` if disallowed.
pub fn zigzag_pool_ratio(graph: &Graph) -> usize {
    let mut ratio = 1usize;
    for n in &graph.nodes {
        match n.op {
            tessera_graph::Op::PoolKv(p) if p.state.is_some() => {
                ratio = lcm(ratio, p.ratio.max(1) as usize);
            }
            ref op if op.recurrent() => return 0,
            _ => {}
        }
    }
    ratio
}

/// Whether `owned` shards causal indexer or dual-attention work across ranks.
pub fn has_owned_causal(owned: &Variant) -> bool {
    owned.as_ref().is_some_and(|(g, _)| {
        g.nodes.iter().any(|n| {
            matches!(
                &n.op,
                tessera_graph::Op::SparseIndex(_) | tessera_graph::Op::DualAttend(_)
            )
        })
    })
}

/// Checks whether `rows` preserves aligned `ratio`-tuples for `Op::PoolKv`.
pub fn pool_aligned(rows: &[Row], ratio: usize) -> bool {
    ratio <= 1
        || (rows.len().is_multiple_of(ratio)
            && rows.chunks_exact(ratio).all(|c| {
                (c[0].position as usize).is_multiple_of(ratio)
                    && c[1..].iter().enumerate().all(|(i, r)| {
                        r.slot == c[0].slot && r.position == c[0].position + i as u32 + 1
                    })
            }))
}

/// Block-zigzag permutation `(perm, inv)` balancing causal lengths across ranks.
pub fn zigzag_order(
    filled: usize,
    chunks: usize,
    ranks: usize,
    page: usize,
    min_block: usize,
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
    let base_blk = min_block.max(1);
    if !half_per.is_multiple_of(base_blk) {
        return None;
    }
    let mut block = base_blk;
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
    pub carried: Option<Ranks>,
    pub epoch: u64,
    pub periodic: Option<(u64, Option<Ranks>)>,
    pub asks: Option<Asks>,
    pub sink: Option<Box<dyn FnMut(Ranks) + Send>>,
}

impl Drop for ParkedProfile {
    fn drop(&mut self) {
        self.flush();
    }
}

impl ParkedProfile {
    /// Emits any carried profile if never resumed.
    pub fn flush(&mut self) {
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
pub enum ProfileMode {
    Dynamic(u64),
    Periodic { every: u64, done: u64, since: u64 },
}

impl ProfileMode {
    pub fn same_on(prev: Option<Self>, next: Self) -> bool {
        match (prev, next) {
            (Some(Self::Dynamic(_)), Self::Dynamic(_)) => true,
            (Some(a), b) => a == b,
            _ => false,
        }
    }

    pub fn keep_on_stop(self, has_asks: bool) -> Option<u64> {
        match self {
            Self::Dynamic(launches) => Some(launches),
            Self::Periodic { since, .. } if !has_asks && since > 0 => Some(since),
            Self::Periodic { .. } => None,
        }
    }
}

/// Separate dynamic and periodic carried profile state.
#[derive(Default)]
pub struct ProfileCarry {
    pub dynamic: Option<tessera_run::Ranks>,
    pub periodic: Option<tessera_run::Ranks>,
    pub carrying: bool,
    pub epoch: u64,
    pub sync_periodic: bool,
}

pub fn decode_profile_mode(payload: &[u8]) -> ProfileMode {
    match payload.split_first_chunk::<16>() {
        Some((b, _)) => ProfileMode::Periodic {
            every: u64::from_le_bytes(b[..8].try_into().expect("8")),
            done: u64::from_le_bytes(b[8..].try_into().expect("8")),
            since: 0,
        },
        _ => ProfileMode::Dynamic(0),
    }
}

pub fn encode_periodic_on(tag: u32, every: u64, done: u64) -> [u8; 20] {
    let mut buf = [0u8; 20];
    buf[..4].copy_from_slice(&tag.to_le_bytes());
    buf[4..12].copy_from_slice(&every.to_le_bytes());
    buf[12..20].copy_from_slice(&done.to_le_bytes());
    buf
}

pub fn emit_ranks(profiled: &mut Option<Box<dyn FnMut(Ranks) + Send>>, alone: bool, ranks: &Ranks) {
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

pub fn single_rank(launches: u64, profile: tessera_run::Profile) -> tessera_run::Ranks {
    tessera_run::Ranks {
        launches,
        profiles: vec![Some(profile)],
    }
}

pub fn merge_ranks(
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
