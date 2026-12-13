//! Metal 4 tensor-op (`matmul2d`) dense BF16 prefill matmul.

use crate::tiled_metal::matmul_node;
use tessera_graph::{Act, Order};
use tessera_linear::Product;
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::kernels::MapStage;
use tessera_lower::{
    Arg, Backend, Compute, Draft, GUESS, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T,
    Tree,
};

const BLOCK_64X128: (usize, usize, usize) = (64, 128, 64);
const BLOCK_32X64: (usize, usize, usize) = (32, 64, 64);
const THREADS: usize = 128;
const CAST_THREADS: usize = 256;
const CAST_ITERS: usize = 16;
const BAND: usize = 8;
const MIN_ROWS: usize = 64;
const MIN_N: usize = 16;
const MIN_K: usize = 64;
const LACKS: &[Backend] = Backend::Metal.others();
const SOURCE: &str = include_str!("tensor_mm_metal.metal");

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Tile {
    T32x64,
    T64x128,
}

impl Tile {
    fn pick(m: usize, n: usize) -> Self {
        if m >= BLOCK_64X128.0
            && n >= BLOCK_64X128.1
            && m.div_ceil(BLOCK_64X128.0) * n.div_ceil(BLOCK_64X128.1) >= 64
        {
            Self::T64x128
        } else {
            Self::T32x64
        }
    }

    fn block(self) -> (usize, usize, usize) {
        match self {
            Self::T32x64 => BLOCK_32X64,
            Self::T64x128 => BLOCK_64X128,
        }
    }
}

/// Elementwise post-op fused into `TensorMmMetal`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Post {
    None,
    Tanh,
    Sigmoid,
    SigmoidMul,
    TanhMul,
    ScaleSilu(u32),
    ScaleSigmoidScale(u32, u32),
    SiluMul,
    Add,
    Mul,
}

impl Post {
    fn from_product(product: &Product) -> Option<Self> {
        let f32_o =
            product.other_forms.len() == 1 && product.other_forms[0].name() == F32_FORM.name();
        let sum0 = product.after.sum == 0;
        use MapStage as S;
        match (
            product.other_forms.as_slice(),
            product.after.stages.as_slice(),
        ) {
            ([], []) => Some(Self::None),
            ([], [S::Act(Act::Tanh)]) => Some(Self::Tanh),
            ([], [S::Act(Act::Sigmoid)]) => Some(Self::Sigmoid),
            ([], [S::Scale(s), S::Act(Act::Silu)]) => Some(Self::ScaleSilu(s.to_bits())),
            ([], [S::Act(Act::Silu)]) => Some(Self::ScaleSilu(1.0f32.to_bits())),
            ([], [S::Scale(a), S::Act(Act::Sigmoid), S::Scale(b)]) => {
                Some(Self::ScaleSigmoidScale(a.to_bits(), b.to_bits()))
            }
            (_, [S::Act(Act::Sigmoid), S::Mul]) if f32_o && sum0 => Some(Self::SigmoidMul),
            (_, [S::Act(Act::Tanh), S::Mul]) if f32_o && sum0 => Some(Self::TanhMul),
            (_, [S::Act(Act::Silu), S::Mul]) if f32_o && sum0 => Some(Self::SiluMul),
            (_, [S::Add]) if f32_o => Some(Self::Add),
            (_, [S::Mul]) if f32_o => Some(Self::Mul),
            _ => None,
        }
    }

    fn code(self) -> u32 {
        match self {
            Self::None => 0,
            Self::Tanh => 1,
            Self::Sigmoid => 2,
            Self::SigmoidMul => 3,
            Self::TanhMul => 4,
            Self::ScaleSilu(_) => 5,
            Self::ScaleSigmoidScale(_, _) => 6,
            Self::SiluMul => 7,
            Self::Add => 8,
            Self::Mul => 9,
        }
    }

    fn scales(self) -> (f32, f32) {
        match self {
            Self::ScaleSilu(a) => (f32::from_bits(a), 1.0),
            Self::ScaleSigmoidScale(a, b) => (f32::from_bits(a), f32::from_bits(b)),
            _ => (1.0, 1.0),
        }
    }

    fn has_other(self) -> bool {
        matches!(
            self,
            Self::SigmoidMul | Self::TanhMul | Self::SiluMul | Self::Add | Self::Mul
        )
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
    emits = crate::f32_only,
    needs = Needs { msl_bfloat: true, tensor_ops: true, ..Needs::metal(CAST_THREADS, 0) },
    order = Order::PerConfig,
    source = Source::metal(SOURCE, "tmm_cast_bf16"),
    launches = cast_launches,
    load = cast_load,
)]
struct TmmCastBf16 {
    m: usize,
    k: usize,
}

fn cast_groups(c: &TmmCastBf16) -> usize {
    (c.m * c.k).div_ceil(4).div_ceil(CAST_THREADS * CAST_ITERS)
}

fn cast_load(c: &TmmCastBf16, _: usize) -> Option<Load> {
    let total = c.m * c.k;
    let groups = cast_groups(c);
    let mut load = Load {
        threads: groups * CAST_THREADS,
        group: CAST_THREADS,
        trips: CAST_ITERS as f64,
        reads: vec![(4 * total) as f64],
        written: (2 * total) as f64,
        flight: 512.0,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    Some(load)
}

fn cast_launches(c: &TmmCastBf16, step: &Step) -> Vec<Launch> {
    let total = c.m * c.k;
    let shape = Shape::grid((cast_groups(c), 1), CAST_THREADS);
    vec![Launch {
        args: vec![step.read(0), step.out(), Arg::count(total)],
        shape,
    }]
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
pub(crate) fn draft_raw(m: usize, n: usize, k: usize, x: Read, w: Read) -> Option<Draft> {
    let tile = Tile::pick(m, n);
    if !strides_fit(tile, m, n, k) {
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
        post: Post::None,
        tile,
        raw_bf16: true,
    };
    Some(Draft::new(kernel, [x, w], m * n))
}

fn source(k: &TensorMmMetal) -> Source {
    let entry = match (k.tile, k.post.has_other()) {
        (Tile::T64x128, true) => "tmm_bf16_64x128_gate",
        (Tile::T64x128, false) => "tmm_bf16_64x128",
        (Tile::T32x64, true) => "tmm_bf16_32x64_gate",
        (Tile::T32x64, false) => "tmm_bf16_32x64",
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
    let (s0, s1) = t.post.scales();
    let shape = Shape::grid((m.div_ceil(bm) * n.div_ceil(bn), 1), THREADS);
    let mut args = vec![step.read(0), step.read(1)];
    if t.post.has_other() {
        args.push(step.read(2));
    }
    args.push(step.out());
    args.push(Arg::count(m));
    args.push(Arg::count(n));
    args.push(Arg::count(k));
    args.push(Arg::value(&t.post.code()));
    args.push(Arg::value(&s0));
    args.push(Arg::value(&s1));
    vec![Launch { args, shape }]
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (product, reads) = Product::find(tree, at)?;
    let plain = product.picked.is_none() && product.near.is_none();
    if !plain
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
    let post = Post::from_product(&product)?;
    let (m, k, outputs) = (product.m, product.k, product.outputs());
    let mut tmm_reads = reads;
    let x_node = tmm_reads[0];
    tmm_reads[0] = Read::Draft(0);
    Some(vec![
        cast_draft(m, k, x_node),
        Draft::new(
            TensorMmMetal {
                product,
                post,
                tile,
                raw_bf16: false,
            },
            tmm_reads,
            outputs,
        ),
    ])
}

tessera_lower::rule!("tensor_mm_metal", propose, lacks = LACKS);
