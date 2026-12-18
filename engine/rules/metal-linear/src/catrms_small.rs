//! Small-M fused K-concat RMS-norm matmul on Metal.

use tessera_linear::Product;
use tessera_lower::names;
use tessera_lower::{Draft, Load, Needs, Read, Source, Tree};

use crate::tiled_metal::{cat_rms_drafts, peel_concat_k, peel_rms, tiled_post};

const MAX_M: usize = 16;
const MAX_N: usize = 128;
const WIDE_GRID_LIMIT: usize = 128;
const SOURCE: &str = concat!(
    include_str!("dense.metal"),
    "\n",
    include_str!("catrms_small.metal")
);

/// Needs of the single-pass small-M kernel.
pub(crate) fn small_needs(threads: usize) -> Needs {
    Needs {
        msl_bfloat: true,
        ..Needs::metal(threads, 6 * (threads / 32) * 4)
    }
}

pub(crate) fn small_source(threads: usize) -> Source {
    const ENTRIES: [&str; 2] = names!(["tiled_metal_catrms_small_"] "64" "128");
    Source::metal(SOURCE, ENTRIES[usize::from(threads == 128)])
}

pub(crate) fn small_load([m, n, k, ka]: [usize; 4], threads: usize) -> Option<Load> {
    let (kb, w) = (k - ka, (2 * n * k) as f64);
    let mut load = Load {
        threads: m * n * threads,
        group: threads,
        trips: (ka.div_ceil(threads * 4) + kb.div_ceil(threads * 4)) as f64,
        reads: vec![(4 * m * ka) as f64, (4 * m * kb) as f64, w],
        written: (4 * m * n) as f64,
        flight: 32.0,
        ..Load::default()
    };
    load.trip.loads = 2.0;
    load.trip.width = 12.0;
    load.trip.fresh = 1.0;
    Some(load)
}

/// Matches small-M K-concat RMS-norm matmul patterns.
pub(crate) fn match_small(tree: &Tree, product: &Product, reads: &[Read]) -> Option<Vec<Draft>> {
    if product.m == 0
        || product.m > MAX_M
        || product.n == 0
        || product.n > MAX_N
        || product.k == 0
        || !product.k.is_multiple_of(8)
    {
        return None;
    }
    let post = tiled_post(product)?;
    if post.has_other() {
        return None;
    }
    let Read::Node(x_node) = reads[0] else {
        return None;
    };
    let (a, b, ka) = peel_concat_k(tree, x_node, product.m, product.k)?;
    let (xa, eps_a) = peel_rms(tree, a)?;
    let (xb, eps_b) = peel_rms(tree, b)?;
    if eps_a.to_bits() != eps_b.to_bits() {
        return None;
    }
    let threads = if product.m * product.n <= WIDE_GRID_LIMIT {
        128
    } else {
        64
    };
    let way = (ka, post, eps_a, Some(threads));
    Some(cat_rms_drafts(tree, product, [xa, xb], reads[1], way, 0))
}
