use crate::cache::{
    CRITICAL_FLOOR_MAX, GraphKey, GraphSet, LARGE_GRAPH_STEPS, LARGE_MAX_GRAPHS, LARGE_MEM_BYTES,
    Lru, MAX_GRAPH_STEPS, MAX_GRAPHS, MAX_PREPARED_STEPS, MAX_UNIFIED_PLAN_STEPS,
    PRESSURE_FLOOR_MAX, UNIFIED_GRAPH_STEPS, UNIFIED_MAX_GRAPHS, UNIFIED_PREPARED_STEPS,
    discrete_plan_budget, graph_budget, host_excess, prepared_budget, store_graph, unified_budget,
    unified_excess, unified_pressure_level,
};
use tessera_graph::DimName;
use tessera_run::CacheTrim;

#[test]
fn graph_budget_memory() {
    assert_eq!(graph_budget(0, false), (MAX_GRAPHS, MAX_GRAPH_STEPS));
    assert_eq!(
        graph_budget(LARGE_MEM_BYTES - 1, false),
        (MAX_GRAPHS, MAX_GRAPH_STEPS)
    );
    assert_eq!(
        graph_budget(LARGE_MEM_BYTES, false),
        (LARGE_MAX_GRAPHS, LARGE_GRAPH_STEPS)
    );
    assert_eq!(
        graph_budget(LARGE_MEM_BYTES * 2, true),
        (UNIFIED_MAX_GRAPHS, UNIFIED_GRAPH_STEPS)
    );
    assert_eq!(prepared_budget(false), MAX_PREPARED_STEPS);
    assert_eq!(prepared_budget(true), UNIFIED_PREPARED_STEPS);
    const { assert!(UNIFIED_PREPARED_STEPS < MAX_PREPARED_STEPS) };
    // GB10 is integrated without pinned-memory support.
    let gb10 = tessera_gpukit::Platform::preset("cuda", "sm_121").unwrap();
    assert!(gb10.integrated && !gb10.row.as_ref().unwrap().pinned);
    assert_eq!(
        graph_budget(128 << 30, gb10.integrated),
        (UNIFIED_MAX_GRAPHS, UNIFIED_GRAPH_STEPS)
    );
    assert_eq!(prepared_budget(gb10.integrated), UNIFIED_PREPARED_STEPS);
    // Moderate pressure trims, critical headroom wipes caches.
    for (tot, avail, want) in [
        (0, Some(0), CacheTrim::None),
        (128 << 30, None, CacheTrim::None),
        (128 << 30, Some(PRESSURE_FLOOR_MAX), CacheTrim::None),
        (128 << 30, Some(PRESSURE_FLOOR_MAX - 1), CacheTrim::Partial),
        (128 << 30, Some(CRITICAL_FLOOR_MAX), CacheTrim::Partial),
        (128 << 30, Some(CRITICAL_FLOOR_MAX - 1), CacheTrim::Full),
        (64 << 30, Some(512 << 20), CacheTrim::Partial),
        (64 << 30, Some((512 << 20) - 1), CacheTrim::Full),
    ] {
        assert_eq!(unified_pressure_level(tot, avail), want);
    }
    // Headroom-scaled unified budget preserves tight floors and caps growth.
    assert_eq!(unified_excess(0, Some(64 << 30)), 0);
    assert_eq!(unified_excess(128 << 30, None), 0);
    assert_eq!(unified_excess(128 << 30, Some(PRESSURE_FLOOR_MAX)), 0);
    let (ug, us, up) = (
        UNIFIED_MAX_GRAPHS,
        UNIFIED_GRAPH_STEPS,
        UNIFIED_PREPARED_STEPS,
    );
    let (mg, ms, mp, pf) = (
        MAX_GRAPHS,
        MAX_GRAPH_STEPS,
        MAX_UNIFIED_PLAN_STEPS,
        PRESSURE_FLOOR_MAX,
    );
    let (g8, d0) = (8 << 30, MAX_PREPARED_STEPS);
    assert_eq!(unified_excess(128 << 30, Some(pf + g8)), g8);
    for (ex, want, disc) in [
        (0, (ug, us, up), d0),
        (256 << 20, (ug, us, up), d0),
        (2 << 30, (ug, us, 786_432), d0),
        (4 << 30, (mg, ms, 1_572_864), 524_288),
        (g8, (mg, ms, 3_145_728), 1_048_576),
        (32 << 30, (mg, ms, mp), mp),
        (64 << 30, (mg, ms, mp), mp),
    ] {
        assert_eq!((unified_budget(ex), discrete_plan_budget(ex)), (want, disc));
    }
    let t = 128 << 30;
    assert_eq!(host_excess(0, Some(64 << 30), false), None);
    assert_eq!(host_excess(t, None, false), None);
    assert_eq!(host_excess(t, None, true), Some(0));
    assert_eq!(host_excess(t, Some(pf), false), Some(0));
    assert_eq!(host_excess(t, Some(pf + g8), false), Some(g8));
}

#[test]
fn graph_step_eviction() {
    let mut graphs: Lru<GraphKey, GraphSet<u32>> = Lru::bounded(16, 100);
    let k1: GraphKey = (1, vec![(DimName::Context, 256)]);
    let k2: GraphKey = (2, vec![(DimName::Context, 256)]);
    let k3: GraphKey = (3, vec![(DimName::Context, 256)]);

    assert!(store_graph(&mut graphs, k1.clone(), (0, 60, false, 0, 0), &[10], 101).is_empty());
    // Stale ptrs replace the old graph and reset weight.
    let stale = store_graph(&mut graphs, k1.clone(), (0, 40, false, 0, 0), &[20], 102);
    assert_eq!(stale, vec![101]);

    // Total weight is now 40 + 40 = 80 <= 100.
    assert!(store_graph(&mut graphs, k2.clone(), (0, 40, false, 0, 0), &[20], 201).is_empty());
    // Adding k3 (50 steps) exceeds 100 and evicts k1.
    let evicted = store_graph(&mut graphs, k3.clone(), (0, 50, false, 0, 0), &[20], 301);
    assert_eq!(evicted, vec![102]);
    assert!(graphs.get(&k1).is_none());
    assert!(graphs.get(&k2).is_some());
    assert!(graphs.get(&k3).is_some());

    // One graph set trims older ranges to stay bounded.
    let single_ev = store_graph(&mut graphs, k3.clone(), (50, 120, false, 0, 0), &[20], 302);
    assert_eq!(single_ev, vec![301, 201]);
    let set = graphs.get(&k3).expect("k3 resident");
    assert_eq!(set.steps, 70);
    assert!(set.ranges.contains_key(&(50, 120, false, 0, 0)));
    assert!(!set.ranges.contains_key(&(0, 50, false, 0, 0)));

    // Draining all entries returns every key and resets total weight.
    let mut plans: Lru<u64, u64> = Lru::bounded(usize::MAX, 100);
    assert!(plans.insert_weighted(1, 10, 60).is_empty());
    assert!(plans.insert_weighted(2, 20, 40).is_empty());
    let mut drained = plans.drain_if(|_| true);
    drained.sort_unstable();
    assert_eq!(drained, vec![10, 20]);
    assert!(plans.is_empty());
    assert!(plans.insert_weighted(3, 30, 90).is_empty());

    // Partial LRU trim preserves hottest keys and exact weight accounting.
    let mut hot: Lru<u64, u64> = Lru::bounded(16, 1000);
    for i in 1..=4 {
        assert!(hot.insert_weighted(i, i * 10, 40).is_empty());
    }
    assert_eq!(hot.get_mut(&1), Some(&mut 10)); // touch 1 so {4, 1} are MRU
    assert_eq!(hot.trim_to(2, 80), vec![20, 30]);
    assert_eq!((hot.len(), hot.total_weight()), (2, 80));
    assert_eq!((hot.get(&1), hot.get(&4)), (Some(&10), Some(&40)));
    assert_eq!(hot.drain_if_key(|k| *k == 4), vec![40]);
    assert_eq!((hot.len(), hot.total_weight()), (1, 40));
}
