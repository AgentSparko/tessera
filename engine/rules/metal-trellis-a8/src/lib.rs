//! Int8 activation prefill for rotated pmul1x-f16 on Metal tensor ops.

use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::{Arg, Kernel, Launch, Load, Needs, Shape, Source, Step};

/// Kernel text, placed after the trellis and tensor-op text.
pub const A8_METAL: &str = include_str!("a8.metal");

/// The pmul1x-f16 codebook index.
const PMUL1X_F16: u32 = 3;

/// Inputs of one rotation block.
const BLOCK: usize = 128;

/// Rows of one tensor-op tile, as `TM_TX_ROWS`.
const ROWS: usize = 64;

/// Rows of one block-scaled A8 tile, halving accumulator registers.
const BLK_ROWS: usize = 32;

const THREADS: usize = 256;

/// Matmul group bytes: two int8 tiles and staged row scales.
pub const SMEM: usize = 2 * 128 * 72 + ROWS * 4;

/// Matmul tile rows for A8 `mode`.
pub fn tile_rows(mode: u32) -> usize {
    if mode == 2 { BLK_ROWS } else { ROWS }
}

/// The largest int8 product, weights and activations both.
const MAX_PRODUCT: usize = 127 * 127;

/// A8 mode: 0 off, 1 row scales, 2 block scales.
pub fn mode([on, block]: [usize; 2], [k2, book]: [u32; 2], turned: bool, k: usize) -> u32 {
    // Row scales hold one int32 sum over all of `k`.
    let fits = block != 0 || k.saturating_mul(MAX_PRODUCT) <= i32::MAX as usize;
    let form = book == PMUL1X_F16 && matches!(k2, 3..=6 | 8);
    if on == 0 || !turned || !form || !fits {
        return 0;
    }
    1 + u32::from(block != 0)
}

/// The matmul entry of a nonzero `mode`.
pub fn entry(mode: u32) -> &'static str {
    match mode {
        1 => "tm_densetx_a8_tok",
        2 => "tm_densetx_a8_blk",
        _ => panic!("no A8 entry for mode {mode}"),
    }
}

/// Prep words: int8 rows padded to tiles, then scales.
pub fn prep_words(m: usize, k: usize, mode: u32) -> usize {
    let rows = m.next_multiple_of(ROWS);
    let scales = if mode == 2 { rows * (k / BLOCK) } else { rows };
    rows * k / 4 + scales
}

/// Rotates rows and quantizes them to int8 with their scales.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "trellis_prep_a8",
    sizes = [self.m, self.k],
    work = self.m * self.k,
    accepts = f32_reads,
    emits = f32_only,
    // Group memory: one row amax per simdgroup for token-scale mode.
    needs = Needs::metal(THREADS, if self.mode == 2 { 0 } else { (THREADS / 32) * 4 }),
    order = Order::PerConfig,
    source = Source::metal(self.text, prep_entry(self.k, self.mode)),
    launches = prep_launches,
    load = prep_load,
    load_key = tessera_lower::load_key((self.m, self.k, self.mode)),
)]
pub struct A8Prep {
    pub m: usize,
    pub k: usize,
    pub mode: u32,
    /// The library text that holds `A8_METAL`.
    pub text: &'static str,
}

fn f32_reads(_: &A8Prep, _: usize, form: &dyn Stored) -> bool {
    form.name() == "f32"
}

fn f32_only(_: &A8Prep, form: &dyn Stored) -> bool {
    form.name() == "f32"
}

fn prep_entry(k: usize, mode: u32) -> &'static str {
    if mode == 2 {
        "tm_a8_prep_blk"
    } else if k / BLOCK <= 8 {
        "tm_a8_prep_tok8"
    } else {
        "tm_a8_prep"
    }
}

fn prep_grid(m: usize, k: usize, mode: u32) -> (usize, usize) {
    let rows = m.next_multiple_of(ROWS);
    let kb = k / BLOCK;
    if mode == 2 {
        (kb, rows.div_ceil(8))
    } else {
        let sh = if kb <= 1 {
            0
        } else if kb <= 2 {
            1
        } else if kb <= 4 {
            2
        } else {
            3
        };
        let rpt = 8 >> sh;
        (1, rows.div_ceil(rpt))
    }
}

fn prep_load(p: &A8Prep, _: usize) -> Option<Load> {
    let kb = p.k / BLOCK;
    let passes = if p.mode == 1 && kb > 16 { 2.0 } else { 1.0 };
    let (across, down) = prep_grid(p.m, p.k, p.mode);
    let trips = if p.mode == 2 {
        1.0
    } else {
        kb.div_ceil(THREADS / 32) as f64 * passes
    };
    Some(Load {
        threads: across * down * THREADS,
        group: THREADS,
        trips,
        reads: vec![(4 * p.m * p.k) as f64 * passes, (4 * p.k) as f64 * passes],
        written: (4 * prep_words(p.m, p.k, p.mode)) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn prep_launches(p: &A8Prep, step: &Step) -> Vec<Launch> {
    let (across, down) = prep_grid(p.m, p.k, p.mode);
    let args = vec![
        step.read(0),
        step.read(1),
        step.out(),
        Arg::count(p.m),
        Arg::count(p.k),
    ];
    let shape = Shape::Grid {
        across,
        down,
        threads: THREADS,
    };
    vec![Launch { args, shape }]
}
