use crate::testing::{float_weights, host_settings, loopback_links, row, two_place};
use crate::{Engine, VisualPrompt, VisualSpan};
use tessera_engine_comm::Transport;
use tessera_engine_forward::probe::{Launch, Picked};
use tessera_lower::Recipe;
use tessera_models::hy4::{Config, PlainLatent, stepper};

type Links = Option<[tessera_engine_comm::Sockets; 2]>;

fn open_vis(g: tessera_graph::Graph, links: Links, periodic: Option<u64>) -> Engine {
    let mut settings = host_settings();
    settings.profile = periodic;
    open_on(g, links, (16, &Recipe::default(), &settings), (13, false))
}

/// A float-weight engine, a rank over `links` if any.
fn open_on(
    g: tessera_graph::Graph,
    links: Links,
    (ctx, recipe, settings): (usize, &Recipe, &tessera_lower::Settings),
    (seed, moe_tp): (u64, bool),
) -> Engine {
    let stored = float_weights(&g, seed);
    let mut eng = match links {
        Some([sums, ctrl]) => Engine::open_ranked(
            g,
            ctx,
            (recipe, settings),
            two_place(moe_tp),
            sums,
            Box::new(ctrl) as Box<dyn Transport>,
        ),
        None => Engine::open(g, ctx, recipe, settings),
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
    let pixels = (0..2 * hidden).map(|i| if i % 2 == 0 { 2.5 } else { -1.5 });
    let vis = crate::testing::image(1, [1, 2], pixels.collect());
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
    let open = |g: tessera_graph::Graph, links: Links, on| {
        let mut recipe = Recipe::default();
        if on {
            recipe.shape.parse("ranks:own_rows=4").unwrap();
            recipe.shape.parse("ranks:split_rows=8").unwrap();
        }
        open_on(g, links, (64, &recipe, &host_settings()), (3, true))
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
