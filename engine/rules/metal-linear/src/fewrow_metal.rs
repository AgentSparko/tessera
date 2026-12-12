//! Few-row Metal matmul on F32 simdgroup matrices, depth split.

use crate::lanes_metal::Post;
use tessera_graph::Order;
use tessera_linear::Product;
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{
    Backend, Draft, GUESS, Kernel, Launch, Load, Needs, Shape, Source, Step, T, Tree, plan_target,
};

tessera_registry::knob_table! {
    kernel "fewrow_metal";
    min_rows = MIN_ROWS, knob 8..=32;
    cols = COLS, knob 16..=32;
    splits = SPLITS, knob 4..=8;
}

const LACKS: &[Backend] = Backend::Metal.others();
const SOURCE: &str = concat!(
    include_str!("post.metal"),
    "\n",
    include_str!("fewrow_metal.metal")
);
/// Default schedule constants (`lanes_metal` wins below `MIN_ROWS`).
const MIN_ROWS: usize = 8;
const DEPTH: usize = 32;
const MAX_ROWS: usize = DEPTH;
const COLS: usize = 16;
const SPLITS: usize = 8;
const LANES: usize = 32;

macro_rules! tile_entries {
    ($m:literal) => {
        [
            names!(["fewrow_metal_" $m "_16_4"] "" "_p"),
            names!(["fewrow_metal_" $m "_16_8"] "" "_p"),
            names!(["fewrow_metal_" $m "_32_4"] "" "_p"),
            names!(["fewrow_metal_" $m "_32_8"] "" "_p"),
        ]
    };
}
const ENTRIES: [[[&str; 2]; 4]; 4] = [
    tile_entries!(8),
    tile_entries!(16),
    tile_entries!(24),
    tile_entries!(32),
];

/// A few F32 rows times BF16 weights, F32 sums.
#[derive(Clone, Debug, Kernel)]
#[launch(
    name = self.product.form.suffixed("fewrow_metal"),
    sizes = self.product.sizes(),
    work = self.product.work(),
    guess = GUESS,
    accepts = self.product.accepts(input, form),
    emits = self.product.emits(form),
    needs = fewrow_needs(self),
    order = Order::PerConfig,
    source = fewrow_source(self),
    launches = fewrow_launches,
    load = fewrow_load,
    load_key = self.product.key_with((self.cols, self.splits, self.post)),
)]
struct FewRowMetal {
    product: Product,
    cols: usize,
    splits: usize,
    post: Post,
}

impl FewRowMetal {
    fn tile_rows(&self) -> usize {
        self.product.m.next_multiple_of(8)
    }
}

fn fewrow_source(f: &FewRowMetal) -> Source {
    let entry = ENTRIES[f.tile_rows() / 8 - 1][f.cols / 32 * 2 + f.splits / 8]
        [usize::from(f.post.code != 0)];
    Source::metal(SOURCE, entry)
}

fn fewrow_needs(f: &FewRowMetal) -> Needs {
    Needs {
        lanes: LANES,
        group_bytes: 4 * f.splits * f.cols * DEPTH,
        group_threads: f.splits * LANES,
        compiler: true,
        tile: true,
        lacks: LACKS,
        ..Needs::default()
    }
}

fn fewrow_load(f: &FewRowMetal, _: usize) -> Option<Load> {
    let Product { m, n, k, form, .. } = f.product;
    let (rows, cols, group) = (f.tile_rows(), f.cols, f.splits * LANES);
    let widened = cols * DEPTH / LANES;
    let mut load = Load {
        threads: n.div_ceil(cols) * group,
        group,
        trips: k.div_ceil(f.splits * DEPTH) as f64,
        reads: f.product.read_bytes(),
        written: (4 * m * n) as f64,
        flight: form.bytes(widened) as f64,
        group_bytes: (4 * f.splits * cols * DEPTH) as f64,
        ..Load::default()
    };
    load.trip.loads = (widened / 4 + rows * DEPTH / LANES / 2) as f64;
    load.trip.width = 8.0;
    load.trip.fresh = 1.0;
    load.trip.stores = widened as f64;
    load.trip.int = (2 * widened) as f64;
    load.trip.shared = (cols * DEPTH / LANES) as f64;
    load.trip.tile_flops = (2 * rows * cols * DEPTH / LANES) as f64;
    load.trip.held = (rows * cols / LANES + (rows + cols) * 8 / LANES) as f64;
    Some(load)
}

fn fewrow_launches(f: &FewRowMetal, step: &Step) -> Vec<Launch> {
    let Product { m, n, k, .. } = f.product;
    let shape = Shape::grid((n.div_ceil(f.cols), 1), f.splits * LANES);
    f.post.launch(step, &[m, n, k], shape)
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (product, reads) = Product::find(tree, at)?;
    let tune = Tune::at(&tree.knobs, plan_target(tree, product.m));
    let (cols, splits) = (tune.cols(), tune.splits());
    let post = Post::from_product(&product, true)?;
    let forms = product.picked.is_none()
        && product.near.is_none()
        && product.form.name() == BF16_FORM.name()
        && product.x_form.name() == F32_FORM.name()
        && product.out_form.name() == F32_FORM.name();
    let fits = (tune.min_rows()..=MAX_ROWS).contains(&product.m)
        && product.k.is_multiple_of(DEPTH)
        && matches!(cols, 16 | 32)
        && matches!(splits, 4 | 8)
        && u32::try_from(product.n).is_ok()
        && u32::try_from(product.k).is_ok();
    if !(forms && fits) {
        return None;
    }
    let len = product.outputs();
    Some(vec![Draft::new(
        FewRowMetal {
            product,
            cols,
            splits,
            post,
        },
        reads,
        len,
    )])
}

tessera_lower::rule!("fewrow_metal", propose, lacks = LACKS);
