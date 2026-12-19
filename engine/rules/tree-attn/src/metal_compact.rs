//! Metal snapshot KV compaction (1-launch <=64, 2-stage >64).

use crate::common::{
    CompactSpec, MAX_COMPACT_ROWS, compact_accepts, compact_args, compact_drafts, compact_emits,
    match_compact,
};
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Backend, Draft, GUESS, Kernel, Launch, Load, Needs, Shape, Source, Step, T, Tree, load_key,
};

const LACKS: &[Backend] = Backend::Metal.others();
const THREADS: usize = 128;
const WARPS: usize = 4;
const TILE: usize = 64;
const SMEM: usize = MAX_COMPACT_ROWS * (TILE + 16 + 1);
const SOURCE: &str = include_str!("tree_compact_metal.metal");

fn mtc_name(stage: u8) -> &'static str {
    match stage {
        0 => "metal_kv_compact",
        1 => "metal_kv_compact_read",
        _ => "metal_kv_compact_write",
    }
}

fn mtc_entry(stage: u8) -> &'static str {
    match stage {
        0 => "mt_kv_compact",
        1 => "mt_kv_compact_read",
        _ => "mt_kv_compact_write",
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = mtc_name(self.stage),
    sizes = [self.s.rows, self.s.row_bytes],
    work = self.s.rows * self.s.row_bytes * if self.stage == 0 { 2 } else { 1 },
    guess = GUESS * if self.stage == 0 { 0.10 } else { 0.12 },
    accepts = mtc_accepts,
    emits = mtc_emits,
    needs = Needs::metal(THREADS, if self.stage == 0 { SMEM } else { 0 }),
    order = Order::PerConfig,
    source = Source::metal(SOURCE, mtc_entry(self.stage)),
    launches = mtc_launches,
    load = mtc_load,
    load_key = load_key((
        self.s.rows,
        self.s.context,
        self.s.row_bytes,
        self.s.kept.name(),
        self.s.sparse,
        self.s.kept_form.name(),
        self.stage,
    )),
)]
struct MetalKvCompact {
    s: CompactSpec,
    /// 0: in-place, 1: read scratch, 2: write scratch.
    stage: u8,
}

impl MetalKvCompact {
    fn grid(&self) -> (usize, usize) {
        if self.stage == 0 {
            (self.s.row_bytes.div_ceil(TILE).max(1), 1)
        } else {
            (
                self.s.row_bytes.div_ceil(512).max(1),
                self.s.rows.div_ceil(WARPS).max(1),
            )
        }
    }
}

fn mtc_accepts(k: &MetalKvCompact, input: usize, form: &dyn Stored) -> bool {
    compact_accepts(&k.s, k.stage, input, form)
}

fn mtc_emits(k: &MetalKvCompact, form: &dyn Stored) -> bool {
    compact_emits(k.stage, form)
}

fn mtc_load(k: &MetalKvCompact, _: usize) -> Option<Load> {
    let bytes = (k.s.rows * k.s.row_bytes) as f64;
    let (across, down) = k.grid();
    let trips = if k.stage == 0 { k.s.rows as f64 } else { 1.0 };
    Some(Load {
        threads: across * down * THREADS,
        group: THREADS,
        trips,
        reads: vec![bytes],
        written: bytes,
        flight: 256.0,
        group_bytes: if k.stage == 0 { SMEM as f64 } else { 0.0 },
        ..Load::default()
    })
}

fn mtc_launches(k: &MetalKvCompact, step: &Step) -> Vec<Launch> {
    let (across, down) = k.grid();
    vec![Launch {
        args: compact_args(&k.s, step, k.stage, false),
        shape: Shape::Grid {
            across,
            down,
            threads: THREADS,
        },
    }]
}

fn propose_compact(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let m = match_compact(tree, at, true)?;
    Some(compact_drafts(m, |s, stage| MetalKvCompact { s, stage }))
}

tessera_lower::rule!("metal_kv_compact", propose_compact, lacks = LACKS);
