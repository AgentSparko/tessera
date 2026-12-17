//! Native MSL 3.1 multi-row BF16 GEMV for `lanes_metal`.

use super::Tune;
use tessera_graph::{Act, Order};
use tessera_kernel_registry::names;
use tessera_linear::Product;
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::kernels::MapStage;
use tessera_lower::{Arg, Draft, GUESS, Kernel, Launch, Load, Needs, Read, Shape, Source, Step};

const SOURCE: &str = concat!(
    include_str!("../post.metal"),
    "\n",
    include_str!("lanes_bf16.metal")
);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Post {
    pub(crate) code: u32,
    pub(crate) s0: u32,
    pub(crate) s1: u32,
}

impl Post {
    pub(crate) fn from_product(p: &Product, allow_bin: bool) -> Option<Self> {
        let f32_o = p.other_forms.len() == 1 && p.other_forms[0].name() == F32_FORM.name();
        use MapStage as S;
        let (code, s0, s1): (u32, f32, f32) = match (
            p.after.sum,
            p.other_forms.as_slice(),
            p.after.stages.as_slice(),
        ) {
            (0, [], []) => (0, 1.0, 1.0),
            (0, [], [S::Act(Act::Tanh)]) => (1, 1.0, 1.0),
            (0, [], [S::Act(Act::Sigmoid)]) => (2, 1.0, 1.0),
            (0, _, [S::Act(Act::Sigmoid), S::Mul]) if f32_o => (3, 1.0, 1.0),
            (0, _, [S::Act(Act::Tanh), S::Mul]) if f32_o => (4, 1.0, 1.0),
            (0, [], [S::Act(Act::Silu)]) => (5, 1.0, 1.0),
            (0, [], [S::Scale(s), S::Act(Act::Silu)]) => (5, *s, 1.0),
            (0, [], [S::Scale(a), S::Act(Act::Sigmoid), S::Scale(b)]) => (6, *a, *b),
            (0, _, [S::Act(Act::Silu), S::Mul]) if f32_o => (7, 1.0, 1.0),
            (0 | 1, _, [S::Add]) if allow_bin && f32_o => (8, 1.0, 1.0),
            (0 | 1, _, [S::Mul]) if allow_bin && f32_o => (9, 1.0, 1.0),
            _ => return None,
        };
        Some(Self {
            code,
            s0: s0.to_bits(),
            s1: s1.to_bits(),
        })
    }

    pub(crate) fn has_other(self) -> bool {
        matches!(self.code, 3 | 4 | 7 | 8 | 9)
    }

    pub(crate) fn launch(self, step: &Step, dims: &[usize], shape: Shape) -> Vec<Launch> {
        let (s0, s1) = (f32::from_bits(self.s0), f32::from_bits(self.s1));
        let other = if self.has_other() {
            step.read(2)
        } else {
            step.read(0)
        };
        let mut args = vec![step.read(0), step.read(1), other, step.out()];
        args.extend(dims.iter().map(|&d| Arg::count(d)));
        args.extend([Arg::value(&self.code), Arg::value(&s0), Arg::value(&s1)]);
        vec![Launch { args, shape }]
    }
}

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
    macro_rules! mrow {
        ($($n:literal)+) => {
            [$(names!(["lm_mrow" $n] "" "_g")),+]
        };
    }
    const ENTRIES: [[&str; 2]; 8] = mrow!(2 3 4 5 6 7 8 9);
    Source::metal(
        SOURCE,
        ENTRIES[k.product.m - 2][usize::from(k.post.has_other())],
    )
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
