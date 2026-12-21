//! Host plans the CUDA and Metal group index rules share.

pub use crate::group_index::{pool_load, pool_source_of, score_load};
pub use crate::indexer::{Sizes as IndexerSizes, find_site as find_indexer_site};
use tessera_lower::kept::Layout;
use tessera_lower::{
    Arg, Draft, Extent, Keeping, Kernel, Launch, Load, Ops, Read, Shape, Step, T, ZoneKind, sites,
    small,
};

/// Score scratch floats that one batch of rows may fill.
const SCRATCH_FLOATS: usize = 2 * 1024 * 1024;
/// Wide loads each pool thread moves per row.
const ROW_VECTORS: f64 = 4.0;
/// Exponentials each pool thread owes per row.
const ROW_EXPONENTS: f64 = 2.0;
/// Lanes of one untiled score block.
const SCORE_LANES: usize = 128;

/// One pool thread's work for each row.
pub(crate) fn pool_trip() -> Ops {
    Ops {
        loads: ROW_VECTORS,
        stores: ROW_VECTORS,
        special: ROW_EXPONENTS,
        fresh: 1.0,
        width: 16.0,
        ..Ops::default()
    }
}

/// Pooling geometry: per-slot raw state into the group cache.
#[derive(Clone, Copy, Debug)]
pub struct GroupPool {
    pub seqs: usize,
    pub keeping: Keeping,
    pub rows: Extent,
    pub context: usize,
    pub max_groups: usize,
    pub ratio: usize,
    pub dim: usize,
    pub rope: usize,
    pub eps: f32,
    pub theta: f32,
    pub kept: &'static dyn Layout,
}

impl GroupPool {
    /// The pool for `site` over `context` kept rows.
    pub fn of(
        site: &sites::GroupIndex,
        keeping: Keeping,
        context: usize,
        kept: &'static dyn Layout,
    ) -> Self {
        let ratio = site.cfg.ratio as usize;
        Self {
            seqs: site.seqs,
            keeping,
            rows: site.rows,
            context,
            max_groups: (site.context / ratio).max(1),
            ratio,
            dim: site.dim,
            rope: site.cfg.rope as usize,
            eps: site.cfg.eps,
            theta: site.cfg.theta,
            kept,
        }
    }

    /// Traffic with `g_bytes` per group element and `threads` per block.
    pub fn load(&self, g_bytes: usize, threads: usize) -> Load {
        let most = self.rows.most();
        let par = most > 1;
        let lanes = if par { most.max(1) } else { self.seqs.max(1) };
        let trips = if par { 1.0 } else { most.max(1) as f64 };
        let raw = (self.seqs.max(1) * most.max(1) * self.ratio * 2 * self.dim * 4) as f64;
        let group_rows = (most.div_ceil(self.ratio.max(1)) * self.dim * g_bytes) as f64;
        Load {
            threads: lanes * threads,
            group: threads,
            trips,
            trip: pool_trip(),
            reads: vec![raw, raw],
            written: group_rows,
            flight: 16.0,
            ..Load::default()
        }
    }

    /// Row then slot launches, or one slot launch.
    pub fn launches(&self, step: &Step, tail: &[Arg], threads: usize) -> Vec<Launch> {
        let table = step
            .kept_for(self.kept, true)
            .unwrap_or_else(|| step.read(4));
        let launch = |mode: usize, across: usize| {
            let mut args = vec![
                step.read(0),
                step.read(1),
                step.read(2),
                step.read(3),
                step.read(4),
                step.read(5),
                step.read(7),
                self.keeping.keep(step),
                step.read(6),
                table.clone(),
                Arg::count(mode),
                Arg::count(self.seqs),
                Arg::size(self.keeping.rows(self.rows)),
                Arg::count(self.max_groups),
                Arg::count(self.ratio),
                Arg::count(self.dim),
                Arg::count(self.rope),
            ];
            args.extend_from_slice(tail);
            Launch {
                args,
                shape: Shape::Grid {
                    across,
                    down: 1,
                    threads,
                },
            }
        };
        if self.rows.most() > 1 {
            vec![
                launch(1, self.rows.most().max(1)),
                launch(2, self.seqs.max(1)),
            ]
        } else {
            vec![launch(0, self.seqs.max(1))]
        }
    }
}

/// Batched group scoring and top-k selection geometry.
#[derive(Clone, Copy, Debug)]
pub struct GroupPick {
    pub batch: usize,
    pub rows: usize,
    pub max_groups: usize,
    pub tile_groups: usize,
    pub context: usize,
    pub ratio: usize,
    pub heads: usize,
    pub dim: usize,
    pub group_topk: usize,
    pub cand_topk: usize,
    pub kept: &'static dyn Layout,
}

/// A score grid: mode, rows per block down, threads.
#[derive(Clone, Copy, Debug)]
pub struct ScoreGrid {
    pub mode: usize,
    pub per_down: usize,
    pub threads: usize,
}

impl GroupPick {
    /// The pick for `pool`, `batch` rows and `tile_groups`.
    pub fn of(
        site: &sites::GroupIndex,
        pool: &GroupPool,
        batch: usize,
        tile_groups: usize,
    ) -> Self {
        Self {
            batch,
            rows: site.rows.most(),
            max_groups: pool.max_groups,
            tile_groups,
            context: pool.context,
            ratio: pool.ratio,
            heads: site.heads,
            dim: site.dim,
            group_topk: site.cfg.group_topk as usize,
            cand_topk: site.cfg.candidate_topk as usize,
            kept: pool.kept,
        }
    }

    /// Score blocks across groups: tiles, or untiled lanes.
    pub fn score_blocks(&self, tiled: bool) -> usize {
        if tiled {
            self.max_groups.div_ceil(self.tile_groups)
        } else {
            self.max_groups.div_ceil(SCORE_LANES)
        }
    }

    /// A score then select launch for each batch of rows.
    pub fn launches(
        &self,
        step: &Step,
        tail: &[Arg],
        score: ScoreGrid,
        select: usize,
    ) -> Vec<Launch> {
        let table = step
            .kept_for(self.kept, true)
            .unwrap_or_else(|| step.read(3));
        let tiled = score.mode == 0;
        let score_bx = self.score_blocks(tiled).max(1);
        let mut out = Vec::new();
        let mut m0 = 0usize;
        while m0 < self.rows {
            let nm = (self.rows - m0).min(self.batch);
            let mk_args = |mode: usize| {
                let mut args = vec![
                    step.read(0),
                    step.read(1),
                    step.read(2),
                    step.read(3),
                    step.read(4),
                    step.read(5),
                    step.out(),
                    table.clone(),
                    Arg::count(mode),
                    Arg::count(m0),
                    Arg::count(nm),
                    Arg::count(self.max_groups),
                    Arg::count(self.ratio),
                    Arg::count(self.heads),
                    Arg::count(self.dim),
                    Arg::count(self.group_topk),
                    Arg::count(self.cand_topk),
                    Arg::count(self.tile_groups),
                ];
                args.extend_from_slice(tail);
                args
            };
            out.push(Launch {
                args: mk_args(score.mode),
                shape: Shape::Grid {
                    across: score_bx,
                    down: nm.div_ceil(score.per_down),
                    threads: score.threads,
                },
            });
            out.push(Launch {
                args: mk_args(2),
                shape: Shape::Grid {
                    across: nm,
                    down: 1,
                    threads: select,
                },
            });
            m0 += nm;
        }
        out
    }
}

/// Rows per score batch, rounded down to `per_down`.
pub fn auto_batch(rows: usize, max_groups: usize, per_down: usize) -> usize {
    let b = (SCRATCH_FLOATS / max_groups).clamp(1, rows);
    if b >= per_down {
        (b / per_down) * per_down
    } else {
        b
    }
}

/// Groups per score tile, aiming for `blocks` score blocks.
pub fn auto_tiles(max_groups: usize, batch: usize, per_down: usize, blocks: usize) -> usize {
    let down = batch.div_ceil(per_down).max(1);
    max_groups
        .div_ceil(blocks.div_ceil(down).max(1))
        .next_multiple_of(32)
        .clamp(32, 2048)
}

/// Launch shape for one portable CPU or GPU rule.
pub fn zone_shape(zone: ZoneKind, total: usize) -> Shape {
    if zone == ZoneKind::Cpu {
        small(total)
    } else {
        Shape::Line(total)
    }
}

fn pool_reads(s: &sites::GroupIndex, ([rk, gk], sl): ([u32; 2], T)) -> Vec<Read> {
    let [_, _, kv, kg, ape, kn] = s.reads;
    [kv, kg, ape, kn, sl, s.positions]
        .into_iter()
        .map(Read::Node)
        .chain([Read::Kept(gk), Read::Kept(rk)])
        .collect()
}

/// The pool draft, then the pick draft reading its scratch.
pub fn group_drafts(
    s: &sites::GroupIndex,
    st @ ([_, gk], sl): ([u32; 2], T),
    pool: impl Kernel + 'static,
    pick: impl Kernel + 'static,
    scratch: usize,
) -> Vec<Draft> {
    let [q, hw, ..] = s.reads;
    let r1 = vec![
        Read::Node(q),
        Read::Node(hw),
        Read::Kept(gk),
        Read::Node(sl),
        Read::Node(s.positions),
        Read::Draft(0),
    ];
    vec![
        Draft::new(pool, pool_reads(s, st), scratch),
        Draft::new(pick, r1, s.out()),
    ]
}

/// Tree-verify pool and pick drafts reading scratch and tree inputs.
pub fn tree_drafts(
    s: &sites::GroupIndex,
    st @ ([rk, gk], sl): ([u32; 2], T),
    [kv_pos, pa]: [T; 2],
    pool: impl Kernel + 'static,
    pick: impl Kernel + 'static,
    scratch: usize,
) -> Vec<Draft> {
    let mut r1: Vec<Read> = s.reads.into_iter().map(Read::Node).collect();
    r1.extend([
        Read::Kept(gk),
        Read::Kept(rk),
        Read::Node(sl),
        Read::Node(s.positions),
        Read::Node(kv_pos),
        Read::Node(pa),
        Read::Draft(0),
    ]);
    vec![
        Draft::new(pool, pool_reads(s, st), scratch),
        Draft::new(pick, r1, s.out()),
    ]
}
