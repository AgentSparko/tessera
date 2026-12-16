//! Metal shared-KV split-K multi-row decode attention with sinks.

use crate::sunk_metal::{peel_rel, sunk_kept_params, sunk_kv_fmt};
use tessera_attention::flash::sunk::{GUESS, sited};
use tessera_attention::listed::Sizes;
use tessera_graph::Order;
use tessera_lower::Backend;
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored};
use tessera_lower::{
    Arg, Draft, Kernel, Launch, Load, Needs, Ops, Read, Shape, Source, Step, T, Tree,
};

tessera_kernel_registry::knob_table! {
    kernel "sunk_dec_metal";
    splits, knob 1..=32, unset;
    min_keys = MIN_KEYS, knob 64..=4096;
    bq32, knob 0..=1, unset;
}

const LACKS: &[Backend] = Backend::Metal.others();
const WIDTH: usize = 128;
const PART_STRIDE: usize = WIDTH + 4;
const MIN_ROWS: usize = 1;
const MAX_ROWS: usize = 32;
const MIN_KEYS: usize = 256;
const REDUCE_THREADS: usize = WIDTH;
/// Keys one tile stages.
const BK: usize = 32;
const SOURCE: &str = concat!(
    include_str!("kv.metal"),
    include_str!("sunk_dec_metal.metal")
);

#[derive(Clone, Copy, Debug)]
struct Spec {
    sizes: Sizes,
    bq: usize,
    q_step: usize,
    /// Slots one block may visit, each in its own pass.
    passes: usize,
    splits: usize,
    rel_mode: u32,
    kv_fmt: u32,
}

/// Power-of-two row group aligned to whole rows.
fn q_step_for(bq: usize, gqa: usize) -> usize {
    if gqa <= bq {
        (1usize << (bq / gqa).ilog2()) * gqa
    } else {
        bq
    }
}

impl Spec {
    fn lists(&self) -> usize {
        self.sizes.len / self.sizes.width
    }

    fn rows(&self) -> usize {
        self.lists() / self.sizes.heads
    }

    fn q_blocks(&self) -> usize {
        let gqa = self.sizes.heads / self.sizes.kv_heads;
        (self.rows() * gqa).div_ceil(self.q_step)
    }

    fn threads(&self) -> usize {
        (self.bq / 4) * 32
    }

    fn smem(&self) -> usize {
        let bq = self.bq;
        (bq * WIDTH + 32 * WIDTH + bq * 32) * 2 + (bq * 32 + bq * 16 + 48 * 16 + bq * 9 + 8) * 4
    }

    fn entry(&self) -> &'static str {
        if self.bq == 16 {
            "sunk_dec_metal_q16"
        } else {
            "sunk_dec_metal_q32"
        }
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "sunk_dec_metal",
    order = Order::PerConfig,
    sizes = [
        self.0.sizes.len,
        self.0.sizes.keys.most(),
        self.0.splits,
        self.0.bq,
        self.0.q_step,
        self.0.passes,
    ],
    work = self.0.sizes.len * self.0.sizes.keys.most(),
    guess = GUESS,
    needs = dec_needs(&self.0),
    accepts = dec_accepts,
    emits = f32_only,
    source = Source::metal(SOURCE, self.0.entry()),
    launches = dec_launches,
    load = dec_load,
)]
struct SunkDecMetal(Spec);

fn f32_only<K>(_: &K, form: &dyn Stored) -> bool {
    form.name() == F32_FORM.name()
}

fn dec_accepts(k: &SunkDecMetal, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == F32_FORM.name(),
        1 => form.name() == k.0.sizes.k_form.name(),
        2 => form.name() == k.0.sizes.v_form.name(),
        5 if k.0.sizes.sink_mode == 0 => true,
        6 if k.0.sizes.rel_win == 0 => true,
        7 => match k.0.rel_mode {
            1 => form.name() == BF16_FORM.name(),
            2 => !form.narrow(),
            _ => true,
        },
        _ => !form.narrow(),
    }
}

fn dec_needs(s: &Spec) -> Needs {
    Needs {
        lanes: 32,
        group_bytes: s.smem(),
        group_threads: s.threads(),
        tile: true,
        compiler: true,
        msl_bfloat: true,
        lacks: LACKS,
        ..Needs::default()
    }
}

/// One thread's share of a tile: staging, softmax, two products.
fn tile_ops(s: &Spec) -> Ops {
    // Four f32 or eight narrow elements per staging load.
    let per_load = if s.kv_fmt == 0 { 4 } else { 8 };
    let staged = (BK * WIDTH / s.threads()).div_ceil(per_load);
    // Score steps load three 8x8 tiles, value steps nine.
    let (score_steps, value_steps) = (WIDTH / 8, BK / 8);
    let per_lane = 8.0 * 8.0 / 32.0;
    let shared = per_lane * (3 * score_steps + 9 * value_steps) as f64;
    let flops = 2.0 * 8.0 * per_lane * (2 * score_steps + 8 * value_steps) as f64;
    // Each SIMD group: softmax of four rows, three special ops.
    let rows = 4.0;
    Ops {
        float: 22.0 * rows,
        special: 3.0 * rows,
        loads: (2 * staged) as f64,
        stores: (2 * staged) as f64,
        fresh: 1.0,
        width: per_load as f64 * s.sizes.k_form.element_bytes(),
        shared,
        bf16_flops: flops,
        ..Ops::default()
    }
}

fn dec_load(k: &SunkDecMetal, _: usize) -> Option<Load> {
    let s = &k.0;
    let sz = &s.sizes;
    let keys = sz.seen() as f64;
    let kv_eb = sz.k_form.element_bytes();
    let groups = sz.kv_heads * s.q_blocks() * s.splits;
    let blocks = (s.q_blocks() * s.passes) as f64;
    let kv_bytes = 2.0 * kv_eb * keys * (sz.kv_heads * WIDTH) as f64 * blocks;
    let out_bytes = if s.splits == 1 {
        (4 * sz.len) as f64
    } else {
        (4 * s.lists() * s.splits * PART_STRIDE) as f64
    };
    let tiles = (sz.seen().div_ceil(BK).div_ceil(s.splits)).max(1) as f64;
    Some(Load {
        threads: groups * s.threads(),
        group: s.threads(),
        trips: s.passes as f64 * tiles,
        trip: tile_ops(s),
        reads: vec![(4 * sz.len) as f64, kv_bytes],
        written: out_bytes,
        flight: 256.0,
        group_bytes: s.smem() as f64,
    })
}

fn dec_launches(k: &SunkDecMetal, step: &Step) -> Vec<Launch> {
    let s = &k.0;
    let sz = &s.sizes;
    let across = sz.kv_heads * s.q_blocks() * s.splits;
    let (back, ahead) = sz.window;
    let (kept_mode, kept_param, page_shift, page_mask) =
        sunk_kept_params(sz.kept, sz.context).expect("checked kept layout");
    let page_table = step
        .kept(sz.kept)
        .into_iter()
        .next()
        .unwrap_or_else(|| step.read(3));
    let mut args: Vec<Arg> = (0..8).map(|i| step.read(i)).collect();
    args.push(step.out());
    args.push(Arg::value(&sz.scale));
    args.push(Arg::count(s.rows()));
    args.push(Arg::size(sz.keys));
    let counts = [
        sz.heads,
        sz.kv_heads,
        back,
        ahead,
        sz.sink_mode,
        sz.rel_win,
        sz.context,
        s.rel_mode as usize,
        s.splits,
        s.kv_fmt as usize,
        s.q_step,
    ];
    args.extend(counts.into_iter().map(Arg::count));
    args.push(page_table);
    args.extend(
        [kept_mode, kept_param, page_shift, page_mask]
            .into_iter()
            .map(Arg::count),
    );
    vec![Launch {
        args,
        shape: Shape::Grid {
            across,
            down: 1,
            threads: s.threads(),
        },
    }]
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "sunk_dec_metal_reduce",
    order = Order::PerConfig,
    sizes = [self.lists, self.splits, WIDTH],
    work = self.lists * self.splits * WIDTH,
    guess = GUESS,
    needs = reduce_needs(),
    accepts = reduce_accepts,
    emits = f32_only,
    source = Source::metal(SOURCE, "sunk_dec_metal_reduce"),
    launches = reduce_launches,
    load = reduce_load,
)]
struct SunkDecReduce {
    lists: usize,
    heads: usize,
    splits: usize,
    sink_mode: usize,
}

fn reduce_needs() -> Needs {
    Needs {
        lanes: 32,
        group_threads: REDUCE_THREADS,
        compiler: true,
        msl_bfloat: true,
        lacks: LACKS,
        ..Needs::default()
    }
}

fn reduce_accepts(k: &SunkDecReduce, input: usize, form: &dyn Stored) -> bool {
    match input {
        1 if k.sink_mode == 0 => true,
        _ => form.name() == F32_FORM.name(),
    }
}

fn reduce_load(k: &SunkDecReduce, _: usize) -> Option<Load> {
    Some(Load {
        threads: k.lists * REDUCE_THREADS,
        group: REDUCE_THREADS,
        // Passes for the peak, the sum, then the output.
        trips: (3 * k.splits) as f64,
        trip: Ops {
            float: 3.0,
            special: 1.0,
            loads: 2.0,
            ..Ops::default()
        },
        reads: vec![(4 * k.lists * k.splits * PART_STRIDE) as f64],
        written: (4 * k.lists * WIDTH) as f64,
        flight: 128.0,
        ..Load::default()
    })
}

fn reduce_launches(k: &SunkDecReduce, step: &Step) -> Vec<Launch> {
    vec![Launch {
        args: vec![
            step.read(0),
            step.read(1),
            step.out(),
            Arg::count(k.lists),
            Arg::count(k.heads),
            Arg::count(k.splits),
            Arg::count(k.sink_mode),
        ],
        shape: Shape::Grid {
            across: k.lists,
            down: 1,
            threads: REDUCE_THREADS,
        },
    }]
}

fn fits(s: &Sizes, min_keys: usize) -> Option<u32> {
    if !s.ragged || s.from_list || s.width != WIDTH {
        return None;
    }
    sunk_kept_params(s.kept, s.context)?;
    if s.heads == 0 || s.kv_heads == 0 || !s.heads.is_multiple_of(s.kv_heads) {
        return None;
    }
    let rows = (s.len / s.width) / s.heads;
    if !(MIN_ROWS..=MAX_ROWS).contains(&rows) || s.keys.most() < min_keys {
        return None;
    }
    if s.q_form.name() != F32_FORM.name() || s.out_form.name() != F32_FORM.name() {
        return None;
    }
    if s.k_form.name() != s.v_form.name() {
        return None;
    }
    sunk_kv_fmt(s.k_form)
}

pub(crate) fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (sunk, reads) = sited(tree, at, |s| fits(s, 64).is_some())?;
    let sizes = sunk.0;
    let lists = sizes.len / sizes.width;
    let rows = lists / sizes.heads;
    let tune = Tune::at(&tree.knobs, tessera_lower::plan_target(tree, rows));
    let kv_fmt = fits(&sizes, tune.min_keys())?;
    let [q, k, v, slots, pos, sinks, rel] = reads;
    let (rel_a, rel_b, rel_mode) = match rel {
        Read::Node(t) => match peel_rel(tree, &sizes, t) {
            Some((qr, kr, mode)) => (Read::Node(qr), Read::Node(kr), mode),
            None => (rel, rel, 0),
        },
        _ => (rel, rel, 0),
    };
    let gqa = sizes.heads / sizes.kv_heads;
    let q_tot = rows * gqa;
    let bq = match tune.bq32() {
        Some(0) => 16,
        Some(_) => 32,
        None if q_tot <= 16 || (sizes.seqs > 1 && rows > 8 && rows <= 16 && 4 * gqa <= 16) => 16,
        None => 32,
    };
    // Blocks share one slot's keys. Other slots take extra passes.
    let shared = q_step_for(bq, gqa);
    let slot_rows = 1 << (rows / sunk.1).max(1).ilog2();
    let mut steps = vec![shared];
    if gqa <= bq && slot_rows * gqa < shared {
        steps.push(slot_rows * gqa);
    }
    // Each split keeps a tile. The cost model picks one.
    let tiles = sizes.seen().div_ceil(BK);
    let counts: Vec<usize> = match tune.splits() {
        Some(s) => vec![s.clamp(1, tiles)],
        None => (0..usize::BITS)
            .map(|i| 1 << i)
            .take_while(|s| *s <= tiles)
            .collect(),
    };
    let dec_reads = [q, k, v, slots, pos, sinks, rel_a, rel_b];
    let mut drafts = Vec::new();
    let mut choice = 0;
    for q_step in steps {
        let block_rows = (q_step / gqa).clamp(1, rows);
        let passes = (block_rows * sunk.1).div_ceil(rows).clamp(1, block_rows);
        for &splits in &counts {
            let spec = Spec {
                sizes,
                bq,
                q_step,
                passes,
                splits,
                rel_mode,
                kv_fmt,
            };
            if splits == 1 {
                let whole = Draft::new(SunkDecMetal(spec), dec_reads, sizes.len);
                drafts.push(whole.choice(choice));
            } else {
                let parts_len = lists * splits * PART_STRIDE;
                let reduce = SunkDecReduce {
                    lists,
                    heads: sizes.heads,
                    splits,
                    sink_mode: sizes.sink_mode,
                };
                let dec = Draft::new(SunkDecMetal(spec), dec_reads, parts_len);
                drafts.push(dec.choice(choice));
                let fold = Draft::new(reduce, [Read::Draft(0), sinks], sizes.len);
                drafts.push(fold.choice(choice));
            }
            choice += 1;
        }
    }
    Some(drafts)
}
