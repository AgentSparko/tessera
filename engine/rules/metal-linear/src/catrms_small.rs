//! Small-M fused K-concat RMS-norm matmul on Metal.

use tessera_graph::Order;
use tessera_linear::Product;
use tessera_lower::form::F32_FORM;
use tessera_lower::{Draft, GUESS, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, Tree};

use crate::tiled_metal::{
    LACKS, PostOp, cat_accepts, cat_rms_args, cat_rms_drafts, peel_concat_k, peel_rms,
};

const MAX_M: usize = 16;
const MAX_N: usize = 128;
const WIDE_GRID_LIMIT: usize = 128;
const SOURCE: &str = include_str!("catrms_small.metal");

/// Single-pass small-M K-concat RMS-norm matmul via linearity.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "tiled_metal_cat_rms_bf16",
    sizes = [self.m, self.n, self.k, self.ka],
    work = self.m * self.n * self.k,
    guess = GUESS,
    accepts = cat_accepts(input, form),
    emits = form.name() == F32_FORM.name(),
    needs = small_needs(self),
    order = Order::PerConfig,
    source = small_source(self),
    launches = small_launches,
    load = small_load,
    load_key = tessera_lower::load_key((
        self.m,
        self.n,
        self.k,
        self.ka,
        self.post,
        self.eps.to_bits(),
        self.a_off != 0 || self.a_stride != self.ka,
        self.b_off != 0 || self.b_stride != (self.k - self.ka),
        self.threads,
    )),
)]
struct CatRmsSmall {
    m: usize,
    n: usize,
    k: usize,
    ka: usize,
    post: PostOp,
    eps: f32,
    a_off: usize,
    a_stride: usize,
    b_off: usize,
    b_stride: usize,
    threads: usize,
}

fn small_needs(t: &CatRmsSmall) -> Needs {
    Needs {
        lanes: 32,
        group_bytes: 6 * (t.threads / 32) * 4,
        group_threads: t.threads,
        compiler: true,
        msl_bfloat: true,
        lacks: LACKS,
        ..Needs::default()
    }
}

fn small_source(t: &CatRmsSmall) -> Source {
    let entry = if t.threads == 128 {
        "tiled_metal_catrms_small_128"
    } else {
        "tiled_metal_catrms_small_64"
    };
    Source::metal(SOURCE, entry)
}

fn small_load(t: &CatRmsSmall, _: usize) -> Option<Load> {
    let kb = t.k - t.ka;
    let mut load = Load {
        threads: t.m * t.n * t.threads,
        group: t.threads,
        trips: (t.ka.div_ceil(t.threads * 4) + kb.div_ceil(t.threads * 4)) as f64,
        reads: vec![
            (4 * t.m * t.ka) as f64,
            (4 * t.m * kb) as f64,
            (2 * t.n * t.k) as f64,
        ],
        written: (4 * t.m * t.n) as f64,
        flight: 32.0,
        group_bytes: (6 * (t.threads / 32) * 4) as f64,
        ..Load::default()
    };
    load.trip.loads = 2.0;
    load.trip.width = 12.0;
    load.trip.fresh = 1.0;
    Some(load)
}

fn small_launches(t: &CatRmsSmall, step: &Step) -> Vec<Launch> {
    let shape = Shape::grid((t.n, t.m), t.threads);
    let args = cat_rms_args(
        step,
        [t.m, t.n, t.k, t.ka],
        t.post,
        t.eps,
        [t.a_off, t.a_stride, t.b_off, t.b_stride],
    );
    vec![Launch { args, shape }]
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
    let post = PostOp::from_product(product)?;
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
    let kb = product.k - ka;
    let threads = if product.m * product.n <= WIDE_GRID_LIMIT {
        128
    } else {
        64
    };
    let make = |[a_off, a_stride, b_off, b_stride]: [usize; 4]| CatRmsSmall {
        m: product.m,
        n: product.n,
        k: product.k,
        ka,
        post,
        eps: eps_a,
        a_off,
        a_stride,
        b_off,
        b_stride,
        threads,
    };
    let sizes = [product.m, ka, kb, product.outputs(), 0];
    Some(cat_rms_drafts(tree, [xa, xb], reads[1], sizes, make))
}
