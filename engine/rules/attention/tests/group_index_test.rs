//! The group index rule's cost model on a GB10.

use tessera_attention as _;
use tessera_kernels as _;

use tessera_graph::DimName::{Context, Rows, Seqs};
use tessera_graph::Graph;
use tessera_lower::sites::GroupIndex as Site;
use tessera_lower::{Device, Plan, Tree, Wants, lower};
use tessera_testkit::graphs::{GroupStep, group_step};

/// One ragged Hy4-flash `GroupIndex` step over kept caches.
fn index_graph(seqs: u64, capacity: u64) -> Graph {
    group_step(&GroupStep {
        heads: 16,
        dim: 128,
        seqs,
        max_rows: 4096,
        context: capacity,
        ratio: 4,
        rope: 64,
        group_topk: 512,
        cand_topk: 2048,
    })
}

/// One GB10.
fn gb10() -> Device {
    Device::default().on(tessera_lower::Platform {
        name: "NVIDIA GB10".into(),
        backend: "cuda".into(),
        arch: "sm_121".into(),
        units: 48,
        bandwidth: 273e9,
        ..Default::default()
    })
}

/// One step of `rows` rows over a `context`-row group cache.
fn plan(g: &Graph, rows: u64, context: u64, device: &Device) -> Plan {
    let sizes = [(Rows, rows), (Seqs, 4), (Context, context)];
    lower(g, 0, &sizes, device).unwrap_or_else(|e| panic!("lower {rows}x{context}: {e:?}"))
}

/// The estimated milliseconds of one plan.
fn seconds(device: &Device, plan: &Plan) -> f64 {
    device.cost(plan).seconds * 1e3
}

/// The portable rule alone, with the CUDA rule barred.
fn portable() -> Device {
    gb10().without("fast_group_index")
}

/// The site reports the launch context, not the cache size.
#[test]
fn index_site_context() {
    let g = index_graph(4, 262144);
    let dev = gb10();
    let tree = Tree::upto(
        &g,
        0,
        Wants::ALL,
        &[(Rows, 512), (Seqs, 4), (Context, 2048)],
        &[],
        &dev.pins,
        dev.kept,
        &dev.division(),
        0,
    )
    .unwrap();
    let site: Site = tree.site(tree.outputs[0].0).expect("site");
    assert_eq!(site.context, 2048);
}

/// More rows score more groups, so they must cost more.
#[test]
fn fallback_costs_rows() {
    let g = index_graph(4, 8192);
    let dev = portable();
    let one = seconds(&dev, &plan(&g, 1, 8192, &dev));
    let many = seconds(&dev, &plan(&g, 512, 8192, &dev));
    println!("portable: 1 row {one:.4} ms, 512 rows {many:.4} ms");
    assert!(
        many > 4.0 * one,
        "512 rows must cost over 4x one row: {one} vs {many}"
    );
}

/// More groups per row must cost more too.
#[test]
fn fallback_costs_groups() {
    let dev = portable();
    let mut costs = Vec::new();
    for context in [2048u64, 8192, 32768] {
        let g = index_graph(4, context);
        let ms = seconds(&dev, &plan(&g, 512, context, &dev));
        println!("  context {context:>6}: {ms:>9.4} ms");
        costs.push(ms);
    }
    assert!(
        costs[1] > 2.0 * costs[0] && costs[2] > 2.0 * costs[1],
        "more groups must cost more: {costs:?}"
    );
}

/// Compact KV stores compressed group cache in FP8 or BF16.
#[test]
fn group_cache_forms() {
    let g = index_graph(4, 8192);
    let f32_dev = portable();
    let mut bf16_dev = portable();
    bf16_dev.pins = bf16_dev.pins.kept(tessera_lower::form::BF16_FORM);
    let mut fp8_dev = portable();
    fp8_dev.pins = fp8_dev.pins.kept(tessera_lower::form::FP8_FORM);
    assert_eq!(plan(&g, 16, 8192, &f32_dev).kept[1].1.form.name(), "f32");
    assert_eq!(plan(&g, 16, 8192, &bf16_dev).kept[1].1.form.name(), "bf16");
    assert_eq!(plan(&g, 16, 8192, &fp8_dev).kept[1].1.form.name(), "fp8");
}
