//! GEMM-tiled FlashAttention CPU rule for multi-query attention.

use std::sync::OnceLock;
use tessera_codegen::prelude::*;
use tessera_lower::{
    Arg, Attn, Draft, GUESS, Kernel, Launch, Shape, Source, Step, T, Tree, ZoneKind, sites,
};

/// Native CPU entry signature for GEMM-tiled FlashAttention.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn cpu_attend_tiled(
    q: Buf<F32>,
    k: Buf<F32>,
    v: Buf<F32>,
    ids: Buf<U32>,
    out: BufMut<F32>,
    scale: f32,
    seqs: u32,
    queries: u32,
    keys: u32,
    heads: u32,
    kv_heads: u32,
    width: u32,
    before: u32,
    after: u32,
    q_tile: u32,
    k_tile: u32,
    picks: u32,
) {
    if gid()
        >= seqs * queries * heads * width
            + keys
            + kv_heads
            + before
            + after
            + q_tile
            + k_tile
            + picks
            + ids[0]
            + (q[0] + k[0] + v[0] + out[0] + scale) as u32
    {
        return;
    }
}

tessera_lower::knob_table! {
    kernel "cpu_attend_tiled" as AttendTune;
    q_tile = 0, knob 0..=128;
    k_tile = 128, knob 32..=256;
    min_q = 4, knob 1..=32;
}

/// Host hardware thread count, queried once.
fn host_threads() -> usize {
    static THREADS: OnceLock<usize> = OnceLock::new();
    *THREADS.get_or_init(|| std::thread::available_parallelism().map_or(16, |n| n.get()))
}

/// Picks a Q-tile balancing K/V reuse against thread count.
fn pick_q_tile(knob: usize, seqs: usize, kv_heads: usize, q_per_kv: usize) -> usize {
    if knob > 0 {
        return knob;
    }
    let outer = (seqs * kv_heads).max(1);
    let want_q_blks = (host_threads() * 2).div_ceil(outer);
    let raw = q_per_kv.div_ceil(want_q_blks);
    raw.clamp(24, 60).next_multiple_of(12).min(60)
}

/// GEMM-tiled FlashAttention over `[seqs, queries, heads, width]` tensors.
#[derive(Clone, Debug, Kernel)]
#[launch(
    crate = tessera_lower,
    name = "cpu_attend_tiled",
    sizes = self.sizes.sizes(),
    work = self.sizes.seqs * self.sizes.heads * self.sizes.queries * self.sizes.keys.most() * self.sizes.width,
    guess = GUESS / 8.0,
    runs_on = ZoneKind::Cpu,
    accepts = input == 3 || form.name() == "f32",
    source = Source::named(cpu_attend_tiled_ir(), "cpu_attend_tiled"),
    launches = tiled_launches,
)]
struct AttendTiled {
    scale: f32,
    sizes: Attn,
    q_tile: usize,
    k_tile: usize,
    picks: usize,
}

fn tiled_launches(k: &AttendTiled, step: &Step) -> Vec<Launch> {
    let a = &k.sizes;
    let keys = a.keys.most();
    let (before, after) = a.mask.window(keys);
    let gqa = a.heads / a.kv_heads;
    let q_blks = (a.queries * gqa).div_ceil(k.q_tile.max(1));
    let tiles = a.seqs * a.kv_heads * q_blks;
    let shape = Shape::Grid {
        across: tiles,
        down: 1,
        threads: 1,
    };
    let ids = if k.picks > 0 {
        step.read(3)
    } else {
        step.read(1)
    };
    let args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        ids,
        step.out(),
        Arg::value(&k.scale),
        Arg::count(a.seqs),
        Arg::count(a.queries),
        Arg::count(keys),
        Arg::count(a.heads),
        Arg::count(a.kv_heads),
        Arg::count(a.width),
        Arg::count(before),
        Arg::count(after),
        Arg::count(k.q_tile),
        Arg::count(k.k_tile),
        Arg::count(k.picks),
    ];
    vec![Launch { args, shape }]
}

fn propose_site(
    tree: &Tree,
    at: T,
    site: sites::Attend,
    ids: Option<T>,
    picks: usize,
) -> Option<Vec<Draft>> {
    if site.packed.is_some() || site.rows.is_some() || site.sizes.keys.runtime() {
        return None;
    }
    let a = &site.sizes;
    if tree.node(at).form.name() != "f32"
        || site.q_form.name() != "f32"
        || a.k_form.name() != "f32"
        || a.v_form.name() != "f32"
    {
        return None;
    }
    if a.kv_heads == 0 || !a.heads.is_multiple_of(a.kv_heads) || a.keys.most() == 0 {
        return None;
    }
    let target = tessera_lower::module::Target {
        rows: a.queries as u64,
        chip: &tree.chip,
    };
    let tune = AttendTune::at(&tree.knobs, target);
    let q_per_kv = a.queries * (a.heads / a.kv_heads);
    if q_per_kv < tune.min_q() {
        return None;
    }
    let q_tile = pick_q_tile(tune.q_tile(), a.seqs, a.kv_heads, q_per_kv);
    let out = a.seqs * site.out();
    let kernel = AttendTiled {
        scale: site.scale,
        sizes: site.sizes,
        q_tile,
        k_tile: tune.k_tile().div_ceil(32) * 32,
        picks,
    };
    let mut reads = vec![site.q, site.k, site.v];
    if let Some(id_node) = ids {
        reads.push(id_node);
    }
    Some(vec![Draft::new(kernel, reads, out)])
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let site: sites::Attend = tree.site(at)?;
    propose_site(tree, at, site, None, 0)
}

fn propose_listed(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (site, ids) = sites::Attend::listed(tree, at)?;
    let picks = *tree.node(ids).shape.last()?;
    if picks == 0 {
        return None;
    }
    propose_site(tree, at, site, Some(ids), picks)
}

tessera_lower::rule!("cpu_attend_tiled", propose);
tessera_lower::rule!("cpu_attend_tiled_listed", propose_listed);
