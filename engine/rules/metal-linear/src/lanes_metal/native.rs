//! Native MSL 3.1 BF16 GEMV for `lanes_metal` (`M=1..9`).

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

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Kind {
    /// Wide-N: `cols` columns per SIMD group, `simds` groups per TG.
    Wide { cols: usize, simds: usize },
    /// Cooperative TG-per-column: `simds` groups reduce one column.
    Coop { simds: usize },
}

impl Kind {
    fn simds(self) -> usize {
        match self {
            Self::Wide { simds, .. } | Self::Coop { simds } => simds,
        }
    }

    fn group_bytes(self, m: usize) -> usize {
        match self {
            Self::Coop { .. } => 32 * m,
            Self::Wide { .. } => 0,
        }
    }

    fn groups(self, n: usize) -> usize {
        match self {
            Self::Wide { cols, simds } => n.div_ceil(simds * cols),
            Self::Coop { .. } => n,
        }
    }

    fn k_step(self, m: usize) -> usize {
        match self {
            Self::Wide { .. } if m == 1 => 512,
            Self::Wide { .. } => 256,
            Self::Coop { simds } => simds * 256,
        }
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
    needs = Needs {
        msl_bfloat: true,
        ..Needs::metal(self.kind.simds() * 32, self.kind.group_bytes(self.product.m))
    },
    order = Order::PerConfig,
    source = native_source(self),
    launches = native_launches,
    load = native_load,
    load_key = self.product.key_with((self.kind, self.post)),
)]
struct NativeBf16 {
    product: Product,
    kind: Kind,
    post: Post,
}

fn native_source(k: &NativeBf16) -> Source {
    const MROW2: [&str; 8] = names!(["lm_mrow"] "2" "3" "4" "5" "6" "7" "8" "9");
    const MROW2_O: [&str; 8] = names!(["lm_mrow"] "2_o" "3_o" "4_o" "5_o" "6_o" "7_o" "8_o" "9_o");
    const SN: [&str; 9] = names!(["lm_sn"] "1" "2" "3" "4" "5" "6" "7" "8" "9");
    let m = k.product.m;
    let entry = match k.kind {
        Kind::Coop { .. } => SN[m - 1],
        Kind::Wide { cols: 1, .. } => "lm_m1_1c",
        Kind::Wide { cols: 2, .. } if m == 1 => "lm_m1_2c",
        Kind::Wide { cols: 4, .. } if m == 1 => "lm_m1_4c",
        Kind::Wide { .. } if k.post.has_other() => MROW2_O[m - 2],
        Kind::Wide { .. } => MROW2[m - 2],
    };
    Source::metal(SOURCE, entry)
}

fn native_load(k: &NativeBf16, _: usize) -> Option<Load> {
    let Product { m, n, k: depth, .. } = k.product;
    let group = k.kind.simds() * 32;
    let threads = k.kind.groups(n) * group;
    let flight = match k.kind {
        Kind::Wide { cols, .. } if m == 1 => (32 * cols * 2) as f64,
        Kind::Wide { cols, .. } => (16 * cols * 2) as f64,
        Kind::Coop { .. } => 256.0,
    };
    let mut load = Load {
        threads,
        group,
        trips: depth.div_ceil(k.kind.k_step(m)) as f64,
        reads: k.product.read_bytes(),
        written: (4 * m * n) as f64,
        flight,
        group_bytes: k.kind.group_bytes(m) as f64,
        ..Load::default()
    };
    load.trip.loads = match k.kind {
        Kind::Coop { .. } => 0.25,
        Kind::Wide { .. } if m == 1 => 2.0,
        Kind::Wide { .. } => 1.0,
    };
    load.trip.width = 16.0;
    load.trip.fresh = 1.0;
    load.trip.float = match k.kind {
        Kind::Coop { .. } => 2.0,
        Kind::Wide { .. } => 4.0,
    };
    Some(load)
}

fn native_launches(k: &NativeBf16, step: &Step) -> Vec<Launch> {
    let Product { n, k: depth, .. } = k.product;
    let shape = Shape::grid((k.kind.groups(n), 1), k.kind.simds() * 32);
    k.post.launch(step, &[n, depth], shape)
}

/// Optional native MSL 3.1 BF16 GEMV draft for `M=1..9`.
pub(super) fn native_draft(product: &Product, reads: &[Read], tune: Tune<'_>) -> Option<Draft> {
    if product.form.name() != BF16_FORM.name()
        || product.x_form.name() != F32_FORM.name()
        || product.out_form.name() != F32_FORM.name()
        || !matches!(product.m, 1..=9)
        || product.k <= tune.small_k()
        || !product.k.is_multiple_of(8)
    {
        return None;
    }
    let post = Post::from_product(product, true)?;
    let kind = if product.n <= tune.small_n() {
        let simds = if product.n <= 128 || (product.m == 1 && product.n <= tune.native_coop8_n()) {
            8
        } else {
            4
        };
        Kind::Coop { simds }
    } else if product.m == 1 {
        let simds = tune.wide_simds();
        let forced = tune.m1_cols();
        if tune.wide_single() != 0 || forced == 1 {
            Kind::Wide { cols: 1, simds }
        } else if forced == 2 || forced == 4 {
            Kind::Wide {
                cols: forced,
                simds,
            }
        } else if product.n <= tune.native_coop_n() && product.k >= 1024 {
            Kind::Coop { simds: 4 }
        } else {
            Kind::Wide { cols: 2, simds }
        }
    } else if product.m <= 4 && product.n <= tune.native_coop_n() && product.k >= 1024 {
        Kind::Coop { simds: 4 }
    } else {
        Kind::Wide {
            cols: 2,
            simds: tune.mrow_simds(),
        }
    };
    Some(Draft::new(
        NativeBf16 {
            product: product.clone(),
            kind,
            post,
        },
        reads.to_vec(),
        product.outputs(),
    ))
}
