//! Native MSL 3.1 multi-row BF16 GEMV for `lanes_metal`.

use super::Tune;
use crate::post::Post;
use tessera_graph::Order;
use tessera_linear::Product;
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::names;
use tessera_lower::{Draft, GUESS, Kernel, Launch, Load, Needs, Read, Shape, Source, Step};

const SOURCE: &str = concat!(
    include_str!("../dense.metal"),
    "\n",
    include_str!("lanes_bf16.metal")
);

#[derive(Clone, Debug, Kernel)]
#[launch(
    name = "lanes_metal_bf16",
    sizes = self.product.sizes(),
    work = self.product.work(),
    guess = GUESS,
    accepts = self.product.accepts(input, form),
    emits = self.product.emits(form),
    needs = Needs { msl_bfloat: true, ..Needs::metal(self.simds * 32, 0) },
    order = Order::PerConfig,
    source = native_source(self),
    launches = native_launches,
    load = native_load,
    load_key = self.product.key_with((self.simds, self.post)),
)]
struct NativeBf16Mrow {
    product: Product,
    simds: usize,
    post: Post,
}

fn native_source(k: &NativeBf16Mrow) -> Source {
    const ENTRIES: [&str; 8] = names!(["lm_mrow"] "2" "3" "4" "5" "6" "7" "8" "9");
    Source::metal(SOURCE, ENTRIES[k.product.m - 2])
}

fn native_load(k: &NativeBf16Mrow, _: usize) -> Option<Load> {
    let Product { m, n, k: depth, .. } = k.product;
    let group = k.simds * 32;
    let threads = n.div_ceil(k.simds * 2) * group;
    let mut load = Load {
        threads,
        group,
        trips: depth.div_ceil(256) as f64,
        reads: k.product.read_bytes(),
        written: (4 * m * n) as f64,
        flight: 64.0,
        ..Load::default()
    };
    load.trip.loads = 1.5;
    load.trip.width = 16.0;
    load.trip.fresh = 1.0;
    load.trip.float = 8.0;
    Some(load)
}

fn native_launches(k: &NativeBf16Mrow, step: &Step) -> Vec<Launch> {
    let Product { n, k: depth, .. } = k.product;
    k.post.launch(
        step,
        &[n, depth],
        Shape::grid((n.div_ceil(k.simds * 2), 1), k.simds * 32),
    )
}

/// Optional native MSL 3.1 2-col/SIMD multi-row BF16 GEMV.
pub(super) fn native_draft(product: &Product, reads: &[Read], tune: Tune<'_>) -> Option<Draft> {
    if product.form.name() != BF16_FORM.name()
        || product.x_form.name() != F32_FORM.name()
        || product.out_form.name() != F32_FORM.name()
        || !matches!(product.m, 2..=9)
        || product.k <= tune.small_k()
        || product.n <= tune.small_n()
        || !product.k.is_multiple_of(8)
    {
        return None;
    }
    let post = Post::from_product(product, false)?;
    Some(Draft::new(
        NativeBf16Mrow {
            product: product.clone(),
            simds: tune.mrow_simds(),
            post,
        },
        reads.to_vec(),
        product.outputs(),
    ))
}
