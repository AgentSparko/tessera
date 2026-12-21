//! Named composites of a trace, lowered with one favored rule.

use tessera_lower::form::{BF16_FORM, named};
use tessera_lower::{
    Cluster, Compute, Device, Pins, Platform, Recipe, Settings, ZoneKind, explain, lower,
};
use tessera_trace::{DimName, Graph};

/// A GB10 preset with `pins` that favors `rule`.
fn favoring(rule: &str, pins: Pins) -> Device {
    let platform = Platform::preset("cuda", "sm_121").expect("a GB10 preset");
    let recipe = Recipe {
        pins,
        compute: Compute::Bf16,
        favor: Some(rule.into()),
        ..Recipe::default()
    };
    let dev = Device::guess(&Settings::default());
    dev.on(platform).with(&recipe)
}

/// Steps of `rule` in `g`'s plan, and declined bodies.
pub fn fused(g: &Graph, sizes: &[(DimName, u64)], rule: &str) -> (usize, Vec<String>) {
    fused_on(g, sizes, &favoring(rule, Pins::all(BF16_FORM)), rule)
}

/// `fused`, with MXFP8 weights where the rows hold whole blocks.
pub fn fused_mxfp8(g: &Graph, sizes: &[(DimName, u64)], rule: &str) -> (usize, Vec<String>) {
    let pins = crate::fitted(g, named("mxfp8").expect("the mxfp8 form"));
    fused_on(g, sizes, &favoring(rule, pins), rule)
}

/// KDA gates fuse at given rows under BF16.
pub fn kda_gates_lower(g: &Graph, ab_rows: &[u64], decay_rows: &[u64], ab: usize, decay: usize) {
    for &r in ab_rows {
        let sizes = [
            (DimName::Seqs, 1),
            (DimName::Rows, r),
            (DimName::Context, 64),
        ];
        assert_eq!(fused(g, &sizes, "cuda_kda_ab"), (ab, vec![]));
    }
    for &r in decay_rows {
        let sizes = [
            (DimName::Seqs, 1),
            (DimName::Rows, r),
            (DimName::Context, 64),
        ];
        assert_eq!(fused(g, &sizes, "cuda_kda_decay"), (decay, vec![]));
    }
}

/// Kernel names of `rule` steps on one rank.
pub fn fused_rank(
    g: &Graph,
    sizes: &[(DimName, u64)],
    rule: &str,
    ranks: usize,
    rank: u32,
) -> (Vec<&'static str>, Vec<String>) {
    let dev = favoring(rule, Pins::all(BF16_FORM))
        .zoned(Cluster::mesh(ranks, ZoneKind::Gpu))
        .ranked((0..ranks as u32).collect())
        .as_rank(rank);
    let (plan, declined) = lower_explain(g, sizes, &dev);
    let kernels = plan
        .steps
        .iter()
        .filter(|s| s.rule == rule)
        .map(|s| s.kernel.name())
        .collect();
    (kernels, declined)
}

/// Lowers and explains, asserting every declined body is printed.
fn lower_explain(
    g: &Graph,
    sizes: &[(DimName, u64)],
    device: &Device,
) -> (tessera_lower::Plan, Vec<String>) {
    let plan = lower(g, 0, sizes, device).unwrap();
    let report = explain(g, 0, sizes, device).unwrap();
    let printed = report.format(0);
    for line in &report.declined {
        assert!(printed.contains(line), "{printed}");
    }
    (plan, report.declined)
}

fn fused_on(
    g: &Graph,
    sizes: &[(DimName, u64)],
    device: &Device,
    rule: &str,
) -> (usize, Vec<String>) {
    let (plan, declined) = lower_explain(g, sizes, device);
    let steps = plan.steps.iter().filter(|s| s.rule == rule);
    (steps.count(), declined)
}

/// Counts small step graphs whose `names` regions all fuse.
pub fn steppers_fuse(names: &[&str], rule: &str, sizes: &[Vec<(DimName, u64)>]) -> usize {
    let mut models = 0;
    for spec in crate::SPECS.iter() {
        let Some(stepper) = &spec.stepper else {
            continue;
        };
        let g = (stepper.small)();
        let held = |r: &&tessera_graph::Region| {
            let named = r.named.as_ref();
            named.is_some_and(|n| names.iter().any(|name| n.name == *name))
        };
        let sites = g.regions.iter().filter(held).count();
        if sites == 0 {
            continue;
        }
        models += 1;
        for at in sizes {
            assert_eq!(fused(&g, at, rule), (sites, vec![]), "{}", spec.name);
        }
    }
    models
}

/// Swaps each `name` region's first output op. `stamp` rehashes.
pub fn swapped(
    mut g: Graph,
    name: &str,
    [from, to]: [&tessera_graph::Op; 2],
    stamp: bool,
) -> Graph {
    for i in 0..g.regions.len() {
        if g.regions[i].named.as_ref().is_none_or(|n| n.name != name) {
            continue;
        }
        let at = g.regions[i].outputs[0].0 as usize;
        assert_eq!(&g.nodes[at].op, from);
        g.nodes[at].op = to.clone();
        if stamp {
            let body = tessera_graph::body_hash(&g, &g.regions[i]);
            g.regions[i].named.as_mut().expect("a named region").body = body;
        }
    }
    g
}
