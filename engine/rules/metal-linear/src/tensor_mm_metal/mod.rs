//! Metal 4 tensor-op (`matmul2d`) dense BF16 prefill matmul.

use crate::post::Post;
use crate::tiled_metal::matmul_node;
use tessera_graph::Order;
use tessera_linear::Product;
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{
    Arg, Backend, Compute, Draft, GUESS, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T,
    Tree,
};

const BLOCK_64X128: (usize, usize, usize) = (64, 128, 64);
const BLOCK_64X64: (usize, usize, usize) = (64, 64, 64);
const BLOCK_32X64: (usize, usize, usize) = (32, 64, 64);
const THREADS: usize = 128;
const CAST_THREADS: usize = 128;
const CAST_MIN_ITERS: usize = 4;
const CAST_MAX_GROUPS: usize = 256;
const BAND: usize = 8;
const MIN_ROWS: usize = 64;
const MIN_N: usize = 16;
const MIN_K: usize = 64;
const LACKS: &[Backend] = Backend::Metal.others();
const SOURCE: &str = concat!(
    include_str!("../dense.metal"),
    "\n",
    include_str!("tensor_mm_metal.metal")
);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Tile {
    T32x64,
    T64x64,
    T64x128,
}

impl Tile {
    fn pick(m: usize, n: usize) -> Self {
        if m >= BLOCK_64X128.0
            && n >= BLOCK_64X128.1
            && m.div_ceil(BLOCK_64X128.0) * n.div_ceil(BLOCK_64X128.1) >= 384
        {
            Self::T64x128
        } else if m >= BLOCK_64X64.0
            && n >= BLOCK_64X64.1
            && m.div_ceil(BLOCK_64X64.0) * n.div_ceil(BLOCK_64X64.1) >= 64
        {
            Self::T64x64
        } else {
            Self::T32x64
        }
    }

    fn block(self) -> (usize, usize, usize) {
        match self {
            Self::T32x64 => BLOCK_32X64,
            Self::T64x64 => BLOCK_64X64,
            Self::T64x128 => BLOCK_64X128,
        }
    }
}

/// Zero-SMEM MSL 4.0 `matmul2d` for `x * w^T`.
#[derive(Clone, Debug, Kernel)]
#[launch(
    name = self.product.form.suffixed("tensor_mm_metal"),
    sizes = self.product.sizes(),
    work = self.product.work(),
    guess = GUESS,
    accepts = (self.raw_bf16 && input == 1 && form.name() == "f32")
        || self.product.accepts(input, form),
    emits = self.product.emits(form),
    needs = needs(),
    order = Order::PerConfig,
    source = source(self),
    launches = launches,
    load = load,
    load_key = self.product.key_with((self.post, self.tile, self.raw_bf16)),
)]
struct TensorMmMetal {
    product: Product,
    post: Post,
    tile: Tile,
    raw_bf16: bool,
}

/// Casts F32 activations to packed BF16 for native BF16×BF16 `matmul2d`.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "tmm_cast_bf16",
    sizes = [self.m, self.k],
    work = self.m * self.k,
    guess = GUESS,
    accepts = form.name() == "f32",
    emits = tessera_linear::f32_only,
    needs = Needs { msl_bfloat: true, tensor_ops: true, ..Needs::metal(CAST_THREADS, 0) },
    order = Order::PerConfig,
    source = Source::metal(SOURCE, "tmm_cast_bf16"),
    launches = cast_launches,
    load = cast_load,
    shared,
)]
struct TmmCastBf16 {
    m: usize,
    k: usize,
}

fn cast_groups(c: &TmmCastBf16) -> usize {
    (c.m * c.k)
        .div_ceil(4)
        .div_ceil(CAST_THREADS * CAST_MIN_ITERS)
        .clamp(1, CAST_MAX_GROUPS)
}

fn cast_load(c: &TmmCastBf16, _: usize) -> Option<Load> {
    let total = c.m * c.k;
    let groups = cast_groups(c);
    let trips = total.div_ceil(4).div_ceil(groups * CAST_THREADS) as f64;
    let mut load = Load {
        threads: groups * CAST_THREADS,
        group: CAST_THREADS,
        trips,
        reads: vec![(4 * total) as f64],
        written: (2 * total) as f64,
        flight: 512.0,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    Some(load)
}

fn cast_launches(c: &TmmCastBf16, step: &Step) -> Vec<Launch> {
    let shape = Shape::grid((cast_groups(c), 1), CAST_THREADS);
    let args = vec![step.read(0), step.out(), Arg::count(c.m * c.k)];
    vec![Launch { args, shape }]
}

pub(crate) fn cast_draft(m: usize, k: usize, x: Read) -> Draft {
    Draft::new(TmmCastBf16 { m, k }, [x], (m * k).div_ceil(2))
}

fn strides_fit(tile: Tile, m: usize, n: usize, k: usize) -> bool {
    let (bm, bn, _) = tile.block();
    m >= MIN_ROWS
        && n >= MIN_N
        && k >= MIN_K
        && k.is_multiple_of(8)
        && u32::try_from(m.saturating_mul(k)).is_ok()
        && i32::try_from(bm.max(bn).saturating_mul(k)).is_ok()
        && i32::try_from(m.min(bm).saturating_mul(n)).is_ok()
}

/// Plain Metal 4 BF16 matmul reading raw BF16 draft bytes.
pub(crate) fn draft_raw(
    m: usize,
    n: usize,
    k: usize,
    x: Read,
    w: Read,
    post: Post,
) -> Option<Draft> {
    let tile = Tile::pick(m, n);
    if !strides_fit(tile, m, n, k) || post.has_other() {
        return None;
    }
    let product = Product {
        m,
        n,
        k,
        form: BF16_FORM,
        x_form: F32_FORM,
        out_form: F32_FORM,
        other_forms: Vec::new(),
        after: Default::default(),
        picked: None,
        near: None,
    };
    let kernel = TensorMmMetal {
        product,
        post,
        tile,
        raw_bf16: true,
    };
    Some(Draft::new(kernel, [x, w], m * n))
}

fn source(k: &TensorMmMetal) -> Source {
    let entry = match k.tile {
        Tile::T64x128 => "tmm_bf16_64x128",
        Tile::T64x64 => "tmm_bf16_64x64",
        Tile::T32x64 => "tmm_bf16_32x64",
    };
    Source::metal(SOURCE, entry)
}

fn needs() -> Needs {
    Needs {
        msl_bfloat: true,
        tensor_ops: true,
        ..Needs::metal(THREADS, 0)
    }
}

fn load(t: &TensorMmMetal, _: usize) -> Option<Load> {
    let Product { m, n, k, .. } = t.product;
    let (bm, bn, bk) = t.tile.block();
    let (gm, gn) = (m.div_ceil(bm), n.div_ceil(bn));
    let band = if n >= 2 * m { gm } else { BAND.min(gm) };
    let mut reads = vec![(2 * m * k) as f64];
    reads.extend((0..gm.div_ceil(band)).map(|_| (2 * n * k) as f64));
    if t.post.has_other() {
        reads.push((4 * m * n) as f64);
    }
    let x_loads = (bm * bk) as f64 / (8 * THREADS) as f64;
    let w_loads = (bn * bk) as f64 / (8 * THREADS) as f64;
    let mut load = Load {
        threads: gm * gn * THREADS,
        group: THREADS,
        trips: k.div_ceil(bk) as f64,
        reads,
        written: (4 * m * n) as f64,
        flight: 512.0,
        ..Load::default()
    };
    load.trip.tensor_flops = (2 * bm * bn * bk / THREADS) as f64;
    load.trip.loads = x_loads + w_loads;
    load.trip.width = 16.0;
    load.trip.fresh = 1.0;
    load.trip.held = (bm * bn / THREADS) as f64;
    Some(load)
}

fn launches(t: &TensorMmMetal, step: &Step) -> Vec<Launch> {
    let Product { m, n, k, .. } = t.product;
    let (bm, bn, _) = t.tile.block();
    let shape = Shape::grid((m.div_ceil(bm) * n.div_ceil(bn), 1), THREADS);
    t.post.launch(step, &[m, n, k], shape)
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (product, reads) = Product::find(tree, at)?;
    if product.picked.is_some()
        || product.x_form.name() != F32_FORM.name()
        || product.out_form.name() != F32_FORM.name()
        || product.form.name() != BF16_FORM.name()
    {
        return None;
    }
    let mm = matmul_node(tree, at)?;
    let tile = Tile::pick(product.m, product.n);
    if tree.compute_at(mm) != Compute::Bf16 || !strides_fit(tile, product.m, product.n, product.k) {
        return None;
    }
    let post = Post::from_product(&product, true)?;
    let (m, k, outputs) = (product.m, product.k, product.outputs());
    let mut tmm_reads = reads;
    let x_node = tmm_reads[0];
    tmm_reads[0] = Read::Draft(0);
    let kernel = TensorMmMetal {
        product,
        post,
        tile,
        raw_bf16: false,
    };
    Some(vec![
        cast_draft(m, k, x_node),
        Draft::new(kernel, tmm_reads, outputs),
    ])
}

tessera_lower::rule!("tensor_mm_metal", propose, lacks = LACKS);
