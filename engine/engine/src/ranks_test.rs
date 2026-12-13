use crate::probe::{Launch, Picked};
use crate::ranks::zigzag_order;
use crate::testing::{float_weights, host_settings, loopback_links, row, two_place};
use crate::{Engine, VisualPrompt, VisualSpan};
use tessera_engine_comm::Transport;
use tessera_lower::Recipe;
use tessera_models::hy4::{Config, PlainLatent, stepper};

#[test]
fn zigzag_balances_chunks() {
    for (filled, chunks, ranks, page) in [(4096, 2, 4, 64), (2048, 1, 4, 64), (16, 2, 2, 8)] {
        let (perm, inv) = zigzag_order(filled, chunks, ranks, page).expect("order");
        assert_eq!(perm.len(), filled);
        assert_eq!(inv.len(), filled);
        for i in 0..filled {
            assert_eq!(perm[inv[i] as usize], i);
            assert_eq!(inv[perm[i]] as usize, i);
        }
        let len = filled / chunks;
        let per = len / ranks;
        for c in 0..chunks {
            let base = c * len;
            let mut sums = Vec::with_capacity(ranks);
            for r in 0..ranks {
                let slice = &perm[base + r * per..base + (r + 1) * per];
                assert!(slice.iter().all(|&i| i >= base && i < base + len));
                assert!(slice.windows(2).all(|w| w[0] < w[1]));
                sums.push(slice.iter().sum::<usize>());
            }
            assert!(sums.iter().all(|&s| s == sums[0]), "imbalanced: {sums:?}");
        }
    }
    assert!(zigzag_order(4, 2, 2, 8).is_none());
    assert!(zigzag_order(16, 1, 1, 8).is_none());
}

#[test]
fn buckets_under_double() {
    // A split second half starts with a real row.
    for ranks in 1..=24 {
        for n in 1..=4 * tessera_engine_settings::FAST_MAX_ROWS {
            let filled = crate::ranks::row_bucket_for(n, ranks);
            assert!(
                n <= filled && filled < 2 * n,
                "n={n} ranks={ranks}: {filled}"
            );
        }
    }
}

fn open_vis(
    g: tessera_graph::Graph,
    links: Option<[tessera_engine_comm::Sockets; 2]>,
    periodic: Option<u64>,
) -> Engine {
    let mut settings = host_settings();
    settings.profile = periodic;
    let stored = float_weights(&g, 13);
    let mut eng = match links {
        Some([sums, ctrl]) => Engine::open_ranked(
            g,
            16,
            (&Recipe::default(), &settings),
            two_place(false),
            sums,
            Box::new(ctrl) as Box<dyn Transport>,
        ),
        None => Engine::open(g, 16, &Recipe::default(), &settings),
    }
    .unwrap();
    eng.load(&stored).unwrap();
    eng
}

#[test]
fn ranks_sync_visual() {
    let mut cfg = Config::hy4_small();
    (cfg.mrope_section, cfg.multimodal) = ([1, 1, 0], true);
    let hidden = cfg.stack.hidden as usize;
    let g = stepper::<PlainLatent>(&cfg);
    let [[s0, s1], [c0, c1]] = loopback_links();
    let g1 = g.clone();
    let follower = std::thread::spawn(move || open_vis(g1, Some([s1, c1]), None).follow().unwrap());
    let mut lead = open_vis(g.clone(), Some([s0, c0]), None);
    let mut alone = open_vis(g, None, None);

    let vis = VisualPrompt {
        embeddings: (0..2 * hidden)
            .map(|i| if i % 2 == 0 { 2.5 } else { -1.5 })
            .collect(),
        hidden,
        spans: vec![VisualSpan {
            pos: 1,
            len: 2,
            embed_off: 0,
            grid_h: 1,
            grid_w: 2,
            row_stride: 2,
        }],
    };
    let rows = vec![row(0, 2, 0), row(0, 9, 1), row(0, 9, 2), row(0, 4, 3)];
    lead.set_slot_visual(0, Some(vis.clone()));
    alone.set_slot_visual(0, Some(vis));
    let (got_vis, want_vis) = (lead.step(&rows).unwrap(), alone.step(&rows).unwrap());
    assert_eq!(got_vis, want_vis);

    lead.set_slot_visual(0, None);
    alone.set_slot_visual(0, None);
    let (got_txt, want_txt) = (lead.step(&rows).unwrap(), alone.step(&rows).unwrap());
    assert_eq!(got_txt, want_txt);
    assert_ne!(got_vis, got_txt);
    lead.dismiss().unwrap();
    follower.join().unwrap();
}

#[test]
fn multimodal_mla_ranks() {
    use tessera_models::mla;
    let mut c = mla::Config::glm53_small();
    (c.stack.ffn, c.stack.max_context, c.multimodal) = (512, 64, true);
    let hidden = c.stack.hidden as usize;
    let g = mla::stepper::<mla::RotatedMoe>(&c);
    let open = |g: tessera_graph::Graph, links: Option<[tessera_engine_comm::Sockets; 2]>, on| {
        let settings = host_settings();
        let mut recipe = Recipe::default();
        if on {
            recipe.shape.parse("ranks:own_rows=4").unwrap();
            recipe.shape.parse("ranks:split_rows=8").unwrap();
        }
        let stored = float_weights(&g, 3);
        let mut eng = match links {
            Some([s, c]) => Engine::open_ranked(
                g,
                64,
                (&recipe, &settings),
                two_place(true),
                s,
                Box::new(c) as Box<dyn Transport>,
            ),
            None => Engine::open(g, 64, &recipe, &settings),
        }
        .unwrap();
        eng.load(&stored).unwrap();
        eng
    };
    let [[s0, s1], [c0, c1]] = loopback_links();
    let g1 = g.clone();
    let follower = std::thread::spawn(move || open(g1, Some([s1, c1]), true).follow().unwrap());
    let (mut lead, mut alone) = (open(g.clone(), Some([s0, c0]), true), open(g, None, false));
    let vis = VisualPrompt {
        embeddings: (0..12 * hidden)
            .map(|i| (((i * 37 + 11) % 29) as f32 - 14.0) * 0.25)
            .collect(),
        hidden,
        spans: vec![VisualSpan {
            pos: 3,
            len: 12,
            embed_off: 0,
            grid_h: 3,
            grid_w: 3,
            row_stride: 4,
        }],
    };
    lead.set_slot_visual(0, Some(vis.clone()));
    alone.set_slot_visual(0, Some(vis));
    let rows: Vec<_> = (0..28u32).map(|p| row(0, (p * 5 + 3) % 32, p)).collect();
    let (got, want) = (
        lead.last_logits(&rows).unwrap().0,
        alone.last_logits(&rows).unwrap().0,
    );
    let norm = want.iter().map(|x| x * x).sum::<f32>().sqrt();
    let diff = got
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b).powi(2))
        .sum::<f32>()
        .sqrt();
    assert!(diff / norm < 1e-4, "rel diff {}", diff / norm);
    assert_eq!(
        lead.last(&[row(0, 7, 28)]).unwrap(),
        alone.last(&[row(0, 7, 28)]).unwrap()
    );
    // Sixteen rows split in halves of eight, each owned.
    let probe = lead.probe();
    let lowered = probe.explain(&Recipe::default(), Launch::Prefill(16));
    let lowered = lowered.unwrap();
    assert_eq!(lowered.picked, Picked::SplitOwned);
    let graph = probe.graph_of(&lowered);
    assert!(!std::ptr::eq(graph, probe.graph()));
    let covered = lowered.plan.steps.iter().flat_map(|s| &s.covers);
    assert!(covered.clone().all(|c| (c.0 as usize) < graph.nodes.len()));
    lead.dismiss().unwrap();
    follower.join().unwrap();
}

fn wide_glm53() -> tessera_graph::Graph {
    let mut c = tessera_models::mla::Config::glm53_small();
    c.stack.ffn = 512;
    tessera_models::mla::stepper::<tessera_models::mla::RotatedMoe>(&c)
}

#[test]
fn split_batch_overlaps_glm53() {
    use tessera_graph::{DimName, HALF_ROWS, Parts, shard, split_batch, trim};
    use tessera_lower::{Cluster, Device, lower};
    use tessera_run_device::testing::host;

    let base = trim(&wide_glm53(), 0).unwrap();
    let parts = Parts::even(2);
    let mut sharded = shard(&base, &parts).unwrap().graph;
    for node in &mut sharded.nodes {
        if let tessera_graph::Op::Row(r) = &node.op
            && r.0.contains(&tessera_graph::Stage::AllReduce)
        {
            node.numerics.get_or_insert_default().wire = Some(tessera_graph::DType::F32);
        }
    }
    let split = split_batch(&sharded, 0).unwrap();
    let device = Device::guess(&host())
        .zoned(Cluster::two("a", "b"))
        .ranked(vec![0, 1])
        .as_rank(0);
    let sizes = [
        (DimName::Seqs, 2),
        (DimName::Rows, 8),
        (HALF_ROWS, 4),
        (DimName::Context, 16),
        (DimName::Picks, 1),
    ];
    let plan = lower(&split, 0, &sizes, &device).unwrap();
    let comm_steps: Vec<usize> = plan
        .steps
        .iter()
        .enumerate()
        .filter(|(_, s)| s.lane == 1)
        .map(|(i, _)| i)
        .collect();
    assert!(
        comm_steps.len() >= 4,
        "expected >= 4 lane-1 comm steps, got {}",
        comm_steps.len()
    );
    // Count lane-1 comms overlapped with independent lane-0 compute.
    let mut overlapped = 0usize;
    for &ci in &comm_steps {
        let out = plan.steps[ci].write;
        let reader = plan.steps[ci + 1..]
            .iter()
            .position(|s| {
                s.reads
                    .iter()
                    .any(|r| r.buffer == out.buffer && r.offset == out.offset)
            })
            .map(|d| ci + 1 + d);
        let hidden = reader
            .map(|ri| {
                plan.steps[ci + 1..ri]
                    .iter()
                    .filter(|s| s.lane == 0)
                    .count()
            })
            .unwrap_or(0);
        if hidden >= 4 {
            overlapped += 1;
        }
    }
    // Every body comm except the final half-B join overlaps compute.
    assert!(
        overlapped >= 9,
        "expected >= 9 overlapped body comms, got {overlapped} of {}",
        comm_steps.len()
    );
}

#[test]
fn ranks_park_profile_carries() {
    let g = stepper::<PlainLatent>(&Config::hy4_small());
    let [[s0, s1], [c0, c1]] = loopback_links();
    let g1 = g.clone();
    let follower =
        std::thread::spawn(move || open_vis(g1, Some([s1, c1]), Some(2)).follow().unwrap());
    let mut lead = open_vis(g.clone(), Some([s0, c0]), Some(2));
    // Pure periodic=2 keeps cadence across park and reports 2.
    let p = lead.park_profile().unwrap().unwrap();
    assert!(lead.ranks().is_none());
    lead.resume_profile(p);
    lead.step(&[row(0, 2, 0)]).unwrap();
    let p = lead.park_profile().unwrap().unwrap();
    assert!(lead.ranks().is_none());
    lead.resume_profile(p);
    lead.step(&[row(0, 3, 1)]).unwrap();
    lead.step(&[row(0, 4, 2)]).unwrap();
    let p = lead.park_profile().unwrap().unwrap();
    let ok2 = |r: &tessera_run::Ranks, n| {
        r.launches == n && r.profiles.len() == 2 && r.profiles.iter().all(Option::is_some)
    };
    assert!(lead.ranks().is_some_and(|r| ok2(r, 2)));
    lead.resume_profile(p);
    lead.step(&[row(0, 5, 3)]).unwrap();
    let (asks, (tx, rx)) = (crate::Asks::default(), std::sync::mpsc::channel());
    // Attach after periodic carry discards stale periodic state.
    lead.profile_into(asks.clone(), Box::new(move |r| _ = tx.send(r)));
    let ticket = asks.hold();
    let p = lead.park_profile().unwrap().unwrap();
    assert!(rx.try_recv().is_err());
    lead.resume_profile(p);
    lead.settle().unwrap();
    lead.step(&[row(0, 2, 4)]).unwrap();
    let _ = (drop(ticket), lead.settle().unwrap());
    let got = rx.try_recv().unwrap();
    assert!(ok2(&got, 1) && rx.try_recv().is_err());
    // Mid-window park carries ranked profiles until ticket release.
    let ticket = asks.hold();
    lead.settle().unwrap();
    lead.step(&[row(0, 3, 5)]).unwrap();
    let parked = lead.park_profile().unwrap().unwrap();
    assert!(rx.try_recv().is_err());
    lead.resume_profile(parked);
    lead.settle().unwrap();
    lead.step(&[row(0, 4, 6)]).unwrap();
    drop(ticket);
    lead.settle().unwrap();
    let got = rx.try_recv().expect("merged ranked profile");
    assert!(ok2(&got, 2) && rx.try_recv().is_err());
    // Pre-launch and raced park never emit early.
    for i in 0..8u32 {
        let bar = std::sync::Arc::new(std::sync::Barrier::new(2));
        let (b2, a2) = (bar.clone(), asks.clone());
        let h = (i > 0).then(|| std::thread::spawn(move || (b2.wait(), a2.hold()).1));
        let pre = h.is_none().then(|| asks.hold());
        let _ = h.is_some().then(|| bar.wait());
        let parked = lead.park_profile().unwrap().unwrap();
        let ticket = pre.unwrap_or_else(|| h.unwrap().join().unwrap());
        assert!(rx.try_recv().is_err(), "early emit on iter {i}");
        lead.resume_profile(parked);
        lead.settle().unwrap();
        lead.step(&[row(0, 2 + (i % 4), 2 + (i % 4))]).unwrap();
        let _ = (drop(ticket), lead.settle().unwrap());
        let got = rx.try_recv().unwrap();
        assert!(ok2(&got, 1) && rx.try_recv().is_err());
    }
    assert!(lead.dismiss().is_ok() && follower.join().is_ok());
    // Periodic `u64::MAX` never collides with dynamic mode.
    let mut max_eng = open_vis(g, None, Some(u64::MAX));
    let parked = max_eng.park_profile().unwrap().unwrap();
    assert!(parked.carried.is_none() && matches!(parked.periodic, Some((u64::MAX, None))));
    drop(parked);
}
