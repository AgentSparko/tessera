//! Ranked recurrent state, PLE, and host-tier KV replay tests.

#[test]
fn ranks_replay_snaps() {
    tessera_speculate_cases::testing::ranks_state::ranks_replay_snaps();
}

#[test]
fn ranks_replay_ple() {
    tessera_speculate_cases::testing::ranks_state::ranks_replay_ple();
}

#[test]
fn ranks_replay_paged() {
    tessera_speculate_cases::testing::ranks_state::ranks_replay_paged();
}

#[test]
fn tp_host_kv_replay() {
    use tessera_speculate_cases::testing::tp_host_kv::run_all;
    run_all();
}

#[test]
fn ranks_ernie_warm_replay() {
    tessera_speculate_cases::testing::ranks_state::ranks_ernie_warm_replay();
}

fn rank_eng(
    g: tessera_graph::Graph,
    links: Option<[tessera_engine::comm::Sockets; 2]>,
    knobs: &[&str],
    ctx: usize,
) -> tessera_engine::Engine {
    use tessera_engine::testing::{float_weights, two_place};
    let mut shape = tessera_lower::Knobs::default();
    for k in knobs {
        shape.parse(k).unwrap();
    }
    let r = tessera_lower::Recipe {
        shape,
        ..Default::default()
    };
    let st = tessera_engine::testing::host_settings();
    let w = float_weights(&g, 3);
    let mut e = match links {
        Some([s, c]) => {
            tessera_engine::Engine::open_ranked(g, ctx, (&r, &st), two_place(false), s, Box::new(c))
                .unwrap()
        }
        None => tessera_engine::Engine::open(g, ctx, &r, &st).unwrap(),
    };
    e.load(&w).unwrap();
    e
}

#[test]
fn ranks_coalesce_and_snaps() {
    use tessera_engine::testing::{collect_ids, loopback_links, req};
    use tessera_engine::{Batch, Fair};
    use tessera_engine_hooks::{Hooks, Kept, SlotSnaps, release_snaps};
    use tessera_models::hy4::{Config, PlainLatent, stepper};
    use tessera_models::qwen4_exp;
    let hy = || {
        let mut c = Config::hy4_small();
        c.stack.max_seqs = 4;
        stepper::<PlainLatent>(&c)
    };
    let pfx: Vec<u32> = (0..12).map(|i| (i * 3) % 29 + 1).collect();
    let run = |e: &mut tessera_engine::Engine| {
        let mut b = Batch::new(e, Box::new(Fair));
        b.reuse();
        let rx: Vec<_> = [40u32, 45]
            .into_iter()
            .map(|t| {
                let mut toks = pfx.clone();
                toks.extend([t, t + 1]);
                let (tx, rx) = std::sync::mpsc::channel();
                b.submit(req(&toks, 3), Box::new(move |ev| tx.send(ev).is_ok()));
                rx
            })
            .collect();
        while b.step().unwrap() {}
        rx.into_iter()
            .map(|r| collect_ids(&r.try_iter().collect::<Vec<_>>()))
            .collect::<Vec<_>>()
    };
    let (k, [[s0, s1], [c0, c1]]) = (["batch:rows=4", "coalesce:min_prefix=4"], loopback_links());
    let fol = std::thread::spawn(move || rank_eng(hy(), Some([s1, c1]), &k, 32).follow().unwrap());
    let mut lead = rank_eng(hy(), Some([s0, c0]), &k, 32);
    let mut alone = rank_eng(hy(), None, &k, 32);
    let got = run(&mut lead);
    assert_eq!(got, run(&mut alone));
    assert_eq!((got[0].len(), got[1].len()), (3, 3));
    lead.dismiss().unwrap();
    fol.join().unwrap();
    let p: Vec<u32> = (1..=6).collect();
    for (f0, f1, want) in [
        (u32::MAX, u32::MAX, false),
        (u32::MAX, 0, false),
        (0, u32::MAX, false),
        (0, 0, true),
    ] {
        let [[s0, s1], [c0, c1]] = loopback_links();
        let step = |links, f: u32, p: &[u32]| {
            let g = qwen4_exp::stepper::<qwen4_exp::Moe>(&qwen4_exp::Config::tiny());
            let mut e = rank_eng(g, Some(links), &[&format!("kv:snap_floor_mib={f}")], 16);
            let flags = [
                Hooks::copy_state(&mut e, 0, 4, true).unwrap(),
                Hooks::copy_state(&mut e, 0, 4, false).unwrap(),
                Hooks::copy_state(&mut e, 0, 2, true).unwrap(),
            ];
            let (mut snaps, mut kept) = (SlotSnaps::new(1), Kept::new(1, 16));
            snaps.save(true, &mut e, 0, (p.len(), p.len())).unwrap();
            kept.finish_exact_snaps(0, p.to_vec(), snaps.take(0), p.len());
            release_snaps(&mut e, Some(&mut kept), 0);
            let a = kept.admit_any(p, p.len() - 1, (true, 0)).unwrap();
            (flags, a.slot, a.skip)
        };
        let p1 = p.clone();
        let fol = std::thread::spawn(move || step([s1, c1], f1, &p1));
        let res = step([s0, c0], f0, &p);
        assert_eq!(res, fol.join().unwrap());
        assert_eq!(res.0, [want, want, true]);
    }
}
