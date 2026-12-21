//! Plans for recipes whose step runs as one resident grid.

use tessera_engine::Row;
use tessera_graph::DimName::{Context, EditWords, Picks, Rows, Segments, Seqs};
use tessera_graph::{Graph, Parts, trim};
use tessera_graph_passes::shard_aligned;
use tessera_lower::{Cluster, Device, Limits, Plan, Platform, Recipe, lower};

/// Rank `rank` of `ranks`' plan of `g` for two rows.
pub fn rank_plan(g: &Graph, recipe: &Recipe, ranks: u32, rank: u32) -> Plan {
    let mut g = trim(g, 0).unwrap();
    // A device with a compiler, so the kernel text fits.
    let mut device = Device::default().with(recipe);
    device.platform = Platform::assumed(Limits::assumed()).into();
    if ranks > 1 {
        let parts = Parts::even(ranks as usize);
        let sharded = shard_aligned(&g, &parts, &recipe.pins.shares(&g));
        g = sharded.unwrap().graph.wired(tessera_graph::DType::F32);
        device = device.zoned(Cluster::two("a", "b"));
        device = device.ranked((0..ranks).collect()).as_rank(rank);
    }
    let sizes = [
        (Seqs, 4),
        (Rows, 2),
        (Context, 16),
        (Segments, 1),
        (Picks, 2),
        (EditWords, 0),
    ];
    lower(&g, 0, &sizes, &device).unwrap()
}

/// The plan's resident rules, its sums outside them, and zoning.
pub fn taken(plan: &Plan) -> (Vec<&'static str>, usize, bool) {
    let sums = plan
        .steps
        .iter()
        .filter(|s| s.kernel.name() == "all_reduce");
    let resident = plan.steps.iter().filter(|s| s.kernel.resident().is_some());
    let rules = resident.map(|s| s.rule).collect();
    (rules, sums.count(), plan.zoned())
}

/// A `prompt` of rows, then `steps` launches over two slots.
pub fn launches(prompt: u32, steps: u32) -> Vec<Vec<Row>> {
    let row = |slot, token, position| Row {
        slot,
        token,
        position,
    };
    let mut all = vec![(0..prompt).map(|p| row(0, (p * 7 + 3) % 64, p)).collect()];
    all.push(vec![row(1, 5, 0), row(1, 9, 1)]);
    for p in 0..steps {
        all.push(vec![row(0, p + 11, prompt + p), row(1, p + 2, 2 + p)]);
    }
    all
}

/// Checks CUDA L2 row-strip lowering and sm_12x parity.
pub fn check_l2_strip(g: &Graph) {
    use tessera_lower::{Compute, Pins, Step, form::*};
    use tessera_testkit::{Noise, cosine_f32, max_abs_diff, weights};
    let cnt = |p: &Plan, k: &str| p.steps.iter().filter(|s| s.kernel.name() == k).count();
    let k = |s: &Step| (s.kernel.name() == "cuda_mm_mxfp8_reduce").then(|| s.kernel.sizes()[2]);
    let ks = |p: &Plan| p.steps.iter().filter_map(k).max();
    let m = named("mxfp8").unwrap();
    let pins = Pins::all(BF16_FORM)
        .activations(F32_FORM)
        .pin("*a_log*", F32_FORM)
        .pin("*hc.down", m)
        .pin("*hc.up", m)
        .pin("*.out", m);
    let mut p0 = Platform::preset("cuda", "sm_121").unwrap();
    p0.name = "NVIDIA GB10".into();
    let mut dev = Device::guess(&Default::default())
        .on(p0)
        .pinned(pins.clone())
        .with_compute(Compute::Bf16);
    let s2 = [(Seqs, 1), (Rows, 2048), (Context, 2048)];
    let p2 = lower(g, 0, &s2, &dev).unwrap();
    let p1 = lower(g, 0, &[(Seqs, 1), (Rows, 1024), (Context, 1024)], &dev).unwrap();
    dev.knobs.parse("l2_strip:budget_mib=0").unwrap();
    let pb = lower(g, 0, &s2, &dev).unwrap();
    let (hc, ng) = ("cuda_hc_post_norm_inject", "norm_gate_cuda_wbf16");
    assert_eq!([cnt(&pb, hc), cnt(&p2, hc), cnt(&p1, hc)], [1, 8, 4]);
    assert!(ks(&p2) > ks(&pb) && [cnt(&pb, ng), cnt(&p2, ng), cnt(&p1, ng)] == [1, 2, 1]);
    for set in tessera_run_device::testing::runs() {
        let mut d = Device::guess(&set).pinned(pins.clone());
        if d.platform.backend == "cuda" && d.platform.arch.starts_with("sm_12") {
            let (ws, t) = (weights(g, &mut Noise(2048)), tessera_interp::Tensor::u32);
            let u = |f: fn(u32) -> u32| t(vec![2048], (0..2048).map(f).collect());
            let ins = [u(|i| i % 16), u(|i| i), u(|_| 0)];
            let vs: Vec<_> = ins.iter().map(tessera_interp::Tensor::view).collect();
            d = d.with_compute(Compute::Bf16);
            d.knobs.parse("l2_strip:budget_mib=22").unwrap();
            let ps = lower(g, 0, &s2, &d).unwrap();
            d.knobs.parse("l2_strip:budget_mib=0").unwrap();
            let pb = lower(g, 0, &s2, &d).unwrap();
            assert!(cnt(&ps, hc) > 1 && ks(&ps) > ks(&pb));
            let run = |p: Plan| {
                let mut rt = tessera_run::open(p, &set).unwrap();
                for (i, w) in ws.iter().enumerate() {
                    rt.load(i as u32, w.view()).unwrap();
                }
                rt.run(&vs).unwrap()[1].view().to_f32().unwrap()
            };
            let (os, ob) = (run(ps), run(pb));
            assert!(cosine_f32(&os, &ob) > 0.999999 && max_abs_diff(&os, &ob) < 1e-4);
        }
    }
}

/// Verifies `layer_live` covers stripped residual reads across layers.
pub fn check_l2_strip_live(g: &Graph) {
    use tessera_lower::{Compute, Pins, form::*};
    let m = named("mxfp8").unwrap();
    let pins = Pins::all(BF16_FORM)
        .activations(F32_FORM)
        .pin("*a_log*", F32_FORM)
        .pin("*hc.down", m)
        .pin("*hc.up", m)
        .pin("*.out", m);
    let mut p0 = Platform::preset("cuda", "sm_121").unwrap();
    p0.name = "NVIDIA GB10".into();
    let dev = Device::guess(&Default::default())
        .on(p0)
        .pinned(pins)
        .with_compute(Compute::Bf16);
    let plan = lower(g, 0, &[(Seqs, 1), (Rows, 512), (Context, 512)], &dev).unwrap();
    let hc = plan
        .steps
        .iter()
        .filter(|s| s.kernel.name() == "cuda_hc_post_norm_inject")
        .count();
    assert!(hc > 2, "expected strip_l2 on cuda_hc_post_norm_inject");
    assert_eq!(plan.layer_live.len(), 1);
    let mut non_tr = vec![false; plan.buffers.len()];
    for l in &plan.weights {
        non_tr[l.slot.buffer as usize] = true;
    }
    for &(_, s) in &plan.kept {
        non_tr[s.buffer as usize] = true;
    }
    for s in [plan.table, plan.index_table, plan.counters]
        .into_iter()
        .flatten()
    {
        non_tr[s.buffer as usize] = true;
    }
    let (cut, spans) = &plan.layer_live[0];
    let mut covered = 0usize;
    for &r in &plan.steps[*cut].reads {
        if non_tr[r.buffer as usize] || r.bytes() == 0 {
            continue;
        }
        let (lo, hi) = (r.offset, r.offset + r.bytes());
        assert!(
            spans
                .iter()
                .any(|&(b, s, n)| b == r.buffer && s <= lo && s + n >= hi),
            "layer_live misses transient read {r:?}"
        );
        covered += 1;
    }
    assert!(covered >= 3);
}
