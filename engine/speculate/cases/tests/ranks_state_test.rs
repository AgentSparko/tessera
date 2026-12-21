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

#[test]
fn ranks_max_tp4() {
    use tessera_engine::comm::{Blocking, Memory, exchange_regions, maxed, unpack_max_f64};
    use tessera_engine_hooks::gumbel::{
        ShardMap as SM, exchange_shard_pick as pick, noise, reduce_gumbel_id as rg,
        reduce_max_id as rm, shard_gumbel_keys as sg, shard_max_keys as sm,
    };
    let (per, g_cfg, st) = (64usize, (0.7f32, 42u64, 17u64), 16usize);
    let mut ls: Vec<f32> = (0..4 * per)
        .map(|i| (((i * 29) % 101) as f32 - 50.) * 0.125)
        .collect();
    (ls[per + 7], ls[3 * per + 2]) = (9.5, 9.5);
    let (rng, sl) = (
        |r| SM::Range((r * per) as u32),
        |r| &ls[r * per..(r + 1) * per],
    );
    let ks: Vec<_> = (0..4).map(|r| sm(sl(r), 1, rng(r)).unwrap()[0]).collect();
    assert!(
        rm(&ks, 0) == tessera_engine_hooks::sample::argmax(&ls, None)
            && rm(&ks, 0) == (per + 7) as u32
    );
    let (inf, ninf, nan) = (f32::INFINITY, f32::NEG_INFINITY, f32::NAN);
    for c in [
        [1., inf, -1., 0.5],
        [inf, 1., nan, ninf],
        [inf, inf, nan, ninf],
        [nan, ninf, inf, 2.],
        [nan, ninf, -0., 0.],
    ] {
        let want = tessera_engine_hooks::sample::argmax(&c, None);
        let tp4: Vec<_> = (0..4)
            .map(|r| sm(&c[r..r + 1], 1, SM::Range(r as u32)).unwrap()[0])
            .collect();
        assert!(rm(&sm(&c, 1, SM::Range(0)).unwrap(), 0) == want && rm(&tp4, 0) == want);
    }
    let ref_noise = |s: u64, p: u64, id: u32| -> f64 {
        let (mut c, mut k) = (
            [id, p as u32, (p >> 32) as u32, 0],
            [s as u32, (s >> 32) as u32],
        );
        for _ in 0..10 {
            let (p0, p1) = (
                0xD251_1F53u64 * u64::from(c[0]),
                0xCD9E_8D57u64 * u64::from(c[2]),
            );
            c = [
                ((p1 >> 32) as u32) ^ c[1] ^ k[0],
                p1 as u32,
                ((p0 >> 32) as u32) ^ c[3] ^ k[1],
                p0 as u32,
            ];
            (k[0], k[1]) = (
                k[0].wrapping_add(0x9E37_79B9),
                k[1].wrapping_add(0xBB67_AE85),
            );
        }
        let bits = (u64::from(c[0]) << 20) ^ (u64::from(c[1]) >> 12);
        let u = ((bits & ((1u64 << 52) - 1)) as f64 + 0.5) / ((1u64 << 52) as f64);
        -(-u.ln()).ln()
    };
    assert!(ref_noise(0, 0, 0) == noise(0, 0, 0) && ref_noise(0, 0, 1) == noise(0, 0, 1));
    assert!(ref_noise(0, 0, 1) > ref_noise(0, 0, 0));
    let draw = |row: &[f32], (t, s, p)| {
        tessera_engine_hooks::sample::Sampler::new(tessera_engine::Sampling::default())
            .weights_with_temp(t, &mut row.to_vec(), None, &[])
            .draw_gumbel(s, p)
    };
    type Sh<'a> = (&'a [f32], SM);
    type Step<'a> = (&'a [Sh<'a>], Option<(f32, u64, u64)>);
    let run_cap = |cap: usize, rows: usize, seq: &[Step<'_>]| -> Vec<Vec<_>> {
        let (rks, regs) = (
            seq[0].0.len() as u32,
            exchange_regions(seq[0].0.len() as u32, cap),
        );
        std::thread::scope(|s| {
            let hs: Vec<_> = Memory::ranks(rks, &regs)
                .into_iter()
                .enumerate()
                .map(|(r, l)| {
                    s.spawn(move || {
                        let mut tr = Blocking::new(l, cap, std::time::Duration::from_secs(2));
                        seq.iter()
                            .map(|&(ps, g)| pick(&mut tr, ps[r].0, rows, ps[r].1, g))
                            .collect()
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        })
    };
    let run_ex = |ps: &[Sh<'_>], g| {
        let got: Vec<_> = run_cap(64, 1, &[(ps, g)])
            .into_iter()
            .map(|mut v| v.pop().unwrap().unwrap())
            .collect();
        assert!(got.iter().all(|x| x == &got[0]));
        got[0].clone()
    };
    let (r0, r1) = (SM::Range(0), SM::Range(1));
    let pair = |a: &[f32], g| run_ex(&[(&a[..1], r0), (&a[1..], r1)], g);
    let (m28, m60, g0, g2) = (
        (1u32 << 28) as f32,
        (1u64 << 60) as f32,
        (1., 0, 0),
        (1., 2, 0),
    );
    for v in [0., m28, m60, f32::MAX, -f32::MAX] {
        let (ce, want) = ([v, v], draw(&[v, v], g0));
        assert!(want == 1 && pair(&ce, Some(g0)) == [want]);
    }
    for (ce, t) in [
        ([1., inf], 1.),
        ([nan, ninf], 1.),
        ([1., 2.], inf),
        ([1., 2.], 0.),
    ] {
        assert_eq!(pair(&ce, Some((t, 0, 0))), [draw(&ce, (t, 0, 0))]);
    }
    assert!(draw(&[0.; 3], g2) == 2 && pair(&[0.; 3], Some(g2)) == [2]);
    let max_ls = ls[tessera_engine_hooks::sample::argmax(&ls, None) as usize];
    let pr: Vec<_> = (0..4)
        .map(|r| {
            sg(
                &[sl(r), sl(r)].concat(),
                2,
                rng(r),
                &[max_ls; 2],
                4 * per,
                g_cfg,
            )
            .unwrap()
        })
        .collect();
    let red = maxed(pr.iter().map(Vec::as_slice));
    let w1 = draw(&ls, (g_cfg.0, g_cfg.1, g_cfg.2 + 1));
    assert!(red.len() == 2 && unpack_max_f64(red[0], 0) == draw(&ls, g_cfg));
    assert_eq!(unpack_max_f64(red[1], 0), w1);
    let cm = |r, s| SM::Cyclic {
        rank: r as u32,
        ranks: 4,
        stripe: s as u32,
    };
    let csplit = |row: &[f32], s: usize| {
        let mut out = vec![Vec::new(); 4];
        for (i, c) in row.chunks(s).enumerate() {
            out[i % 4].extend_from_slice(c);
        }
        out
    };
    let csh = csplit(&ls, st);
    let cg: Vec<_> = csh
        .iter()
        .enumerate()
        .map(|(r, sh)| sm(sh, 1, cm(r, st)).unwrap()[0])
        .collect();
    let cs: Vec<_> = csh
        .iter()
        .enumerate()
        .map(|(r, sh)| sg(sh, 1, cm(r, st), &[max_ls], 4 * per, g_cfg).unwrap()[0])
        .collect();
    let want_g = draw(&ls, g_cfg);
    assert!(rm(&cg, 0) == tessera_engine_hooks::sample::argmax(&ls, None) && rg(&cs, 0) == want_g);
    for (row, exp) in [(&[0.0f32; 20][..], Some(0u32)), (&ls[..20], None)] {
        let shs = csplit(row, 4);
        let ps: Vec<_> = (0..4).map(|r| (shs[r].as_slice(), cm(r, 4))).collect();
        let want = draw(row, (1.0, 1, 0));
        assert!(exp.is_none_or(|e| want == e) && run_ex(&ps, Some((1.0, 1, 0))) == [want]);
    }
    let fit = |r: &Result<_, _>| matches!(r, Err(tessera_engine::comm::Error::Fit(_)));
    let w2 = vec![1, draw(&[0., 0.], (1., 0, 1))];
    for (cap, rows, z, want) in [(20, 1, &[0.][..], vec![1]), (32, 2, &[0., 0.][..], w2)] {
        let bad = SM::Cyclic {
            rank: 1,
            ranks: 1,
            stripe: 1,
        };
        let (b1, b2, ok) = (
            [(z, r0), (z, bad)],
            [(z, r0), (z, SM::Range(2))],
            [(z, r0), (z, r1)],
        );
        let steps = [
            (&b1[..], Some(g0)),
            (&b1[..], None),
            (&b2[..], Some(g0)),
            (&ok[..], Some(g0)),
        ];
        let seq = run_cap(cap, rows, &steps);
        assert!(
            seq.iter()
                .all(|v| v[..3].iter().all(fit) && v[3].as_ref().ok() == Some(&want))
        );
    }
    assert!(sm(&[1., 2., 3.], 2, r0).is_err() && sm(&[1., 2.], 0, r0).is_err());
    assert!(sm(&[1., 2.], 1, SM::Range(u32::MAX)).is_err() && sm(&[1.], 1, cm(4, st)).is_err());
    let bg = |m, mx: &[f32], tv, t| sg(&[1.], 1, m, mx, tv, (t, 0, 0)).is_err();
    assert!(
        bg(r0, &[], 1, 1.) && bg(r0, &[1.], 0, 1.) && bg(r1, &[1.], 1, 1.) && bg(r0, &[1.], 1, 0.)
    );
    let p4: Vec<_> = (0..4).map(|r| (sl(r), rng(r))).collect();
    assert!(run_ex(&p4, None) == [per as u32 + 7] && run_ex(&p4, Some(g_cfg)) == [want_g]);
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
