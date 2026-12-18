//! Native Metal coalesced matmul for picked MoE experts.

mod tensor;

use tensor::{MoeTxShape, tensor_way};
use tessera_graph::Order;
use tessera_lower::Backend;
use tessera_lower::form::{BF16_FORM, Load as Stored};
use tessera_lower::sites::{Matmul, Picked};
use tessera_lower::{Compute, Draft, Kernel, Launch, Load, Needs, Shape, Step, T, Tree};

const THREADS: usize = 128;
const COLS_PER_TG: usize = 16;
const BLOCK: usize = 32;
const LACKS: &[Backend] = Backend::Metal.others();
const SOURCE: &str = concat!(
    include_str!("../rocmfpx.metal"),
    include_str!("moe_metal.metal")
);
/// Low default guess so Metal prefers coalesced MoE matmul.
const GUESS: f64 = 1.0e-12;

const ENTRIES: &[(&str, &str, bool)] = &[
    ("f32", "pm_f32", false),
    ("bf16", "pm_bf16", false),
    ("f16", "pm_f16", false),
    ("fp8", "pm_fp8", false),
    ("mxfp8", "pm_mxfp8", true),
    ("q8_0", "pm_q8_0", true),
    ("int4_g32", "pm_int4_g32", true),
    ("q4_0", "pm_q4_0", true),
    ("rocmfp4", "pm_rocmfp4", true),
    ("rocmfp4_fast", "pm_rocmfp4_fast", true),
    ("rocmfp2", "pm_rocmfp2", true),
];

fn lookup(form: &str) -> Option<(&'static str, bool)> {
    ENTRIES
        .iter()
        .find(|(name, _, _)| *name == form)
        .map(|(_, entry, block)| (*entry, *block))
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.form.suffixed("moe_metal"),
    sizes = [self.shape.rows, self.shape.n, self.shape.k],
    work = self.shape.rows * self.shape.n * self.shape.k,
    guess = GUESS,
    accepts = moe_accepts,
    emits = tessera_linear::f32_only,
    needs = Needs::metal(THREADS, 0),
    order = Order::PerConfig,
    source = tessera_lower::Source::metal(SOURCE, self.entry),
    launches = moe_launches,
    load = moe_load,
)]
struct MetalMoe {
    shape: MoeTxShape,
    form: &'static dyn Stored,
    entry: &'static str,
}

fn moe_accepts(k: &MetalMoe, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == "f32",
        1 => form.name() == k.form.name(),
        2 => !form.narrow(),
        _ => false,
    }
}

fn moe_load(k: &MetalMoe, _: usize) -> Option<Load> {
    let s = k.shape;
    let groups = s.n.div_ceil(COLS_PER_TG) * s.rows;
    let mut l = Load {
        threads: groups * THREADS,
        group: THREADS,
        trips: s.k.div_ceil(128) as f64,
        reads: vec![
            k.form.bytes(s.rows * s.n * s.k) as f64,
            (4 * s.rows * s.k) as f64,
        ],
        written: (4 * s.rows * s.n) as f64,
        flight: 512.0,
        ..Load::default()
    };
    // Thirty-two lanes read contiguous stretches along `k`.
    l.trip.fresh = 1.0;
    Some(l)
}

fn moe_launches(k: &MetalMoe, step: &Step) -> Vec<Launch> {
    let s = k.shape;
    let shape = Shape::grid((s.n.div_ceil(COLS_PER_TG), s.rows), THREADS);
    let args = s.args(step);
    vec![Launch { args, shape }]
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let site: Matmul = tree.site(at)?;
    let Picked {
        count,
        stride,
        offset,
        repeat,
        first,
        ..
    } = site.picked?;
    if site.m == 0 || site.n == 0 || site.k == 0 {
        return None;
    }
    if tree.node(site.x).form.name() != "f32" || tree.node(at).form.name() != "f32" {
        return None;
    }
    let (entry, block) = lookup(site.form.name())?;
    if block && !site.k.is_multiple_of(BLOCK) {
        return None;
    }
    let shape = MoeTxShape {
        rows: site.m,
        n: site.n,
        k: site.k,
        count,
        stride,
        offset,
        repeat,
        first: first.unwrap_or(0),
    };
    let kernel = MetalMoe {
        shape,
        form: site.form,
        entry,
    };
    let reads = site.reads();
    let mut drafts = vec![Draft::new(kernel, reads.clone(), site.m * site.n).choice(0)];
    if site.form.name() == BF16_FORM.name() && tree.compute_at(at) == Compute::Bf16 {
        drafts.extend(tensor_way(shape, &reads));
    }
    Some(drafts)
}

tessera_lower::rule!("moe_metal", propose, lacks = LACKS);
