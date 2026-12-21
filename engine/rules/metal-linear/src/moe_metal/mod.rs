//! Native Metal coalesced matmul for picked MoE experts.

mod tensor;

use tensor::{MoeTxShape, mxfp4_pf_way, tensor_way};
use tessera_graph::Order;
use tessera_lower::Backend;
use tessera_lower::form::{BF16_FORM, Load as Stored};
use tessera_lower::sites::{Matmul, Picked};
use tessera_lower::{
    Compute, Draft, Kernel, Launch, Load, Needs, Shape, Step, T, Tree, load_key, plan_target,
};

pub(crate) const THREADS: usize = 128;
const COLS_PER_TG: usize = 16;
const BLOCK: usize = 32;
const LACKS: &[Backend] = Backend::Metal.others();
pub(crate) const SOURCE: &str = concat!(
    include_str!("../rocmfpx.metal"),
    include_str!("../mxfp4.metal"),
    include_str!("../mma.metal"),
    include_str!("moe_metal.metal")
);
/// Low default guess so Metal prefers coalesced MoE matmul.
const GUESS: f64 = 1.0e-12;

tessera_lower::knob_table! {
    kernel "moe_metal" as MoeTune;
    pf_min_rows = 16, knob 8..=4096;
    pf_min_rpe_x10 = 10, knob 1..=1000;
    bm8_max_rpe = 6, knob 1..=64;
    bm16_max_rpe = 14, knob 1..=128;
    bm32_max_rpe = 28, knob 1..=256;
    force_bm, knob 8..=64, unset;
}

const ENTRIES: &[(&str, &str, bool)] = &[
    ("f32", "pm_f32", false),
    ("bf16", "pm_bf16", false),
    ("f16", "pm_f16", false),
    ("fp8", "pm_fp8", false),
    ("mxfp8", "pm_mxfp8", true),
    ("mxfp4", "pm_mxfp4", true),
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
    load_key = load_key((self.shape, self.form.name(), self.entry)),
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
    if tree.node(at).form.name() != "f32" {
        return None;
    }
    let (mat, post, cap) = crate::post::match_relu2(tree, at).unwrap_or((at, 0, 0.0));
    let site: Matmul = tree.site(mat)?;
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
    if tree.node(site.x).form.name() != "f32" || tree.node(mat).form.name() != "f32" {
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
        post,
        cap_bits: cap.to_bits(),
    };
    let kernel = MetalMoe {
        shape,
        form: site.form,
        entry,
    };
    let reads = site.reads();
    let tune = MoeTune::at(&tree.knobs, plan_target(tree, site.m / repeat.max(1)));
    let mut drafts = vec![Draft::new(kernel, reads.clone(), site.m * site.n).choice(0)];
    let compute = tree.compute_at(mat);
    if site.form.name() == "mxfp4" {
        drafts.extend(mxfp4_pf_way(shape, site.form, &reads, tune, 1));
        if compute == Compute::Bf16 {
            drafts.extend(tensor_way(shape, site.form, &reads, tune, 2));
        }
    } else if site.form.name() == BF16_FORM.name() && compute == Compute::Bf16 {
        drafts.extend(tensor_way(shape, site.form, &reads, tune, 1));
    }
    Some(drafts)
}

tessera_lower::rule!("moe_metal", propose, lacks = LACKS);
