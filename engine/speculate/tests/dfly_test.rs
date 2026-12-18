//! Hy4 DFly2 speculative decoding and batch parity tests.

mod common;

use common::{
    collect_ids, float_weights, gen_ids, greedy_answers, host_settings, kept_count, loopback_links,
    req, two_place,
};
use std::sync::mpsc::channel;
use tessera_engine::comm::Sockets;
use tessera_engine::{Engine, Event, Graph, Recipe, Request, Settings, ThinkLimit, Weight};
use tessera_engine_hooks::Hooks;
use tessera_models::hy4::{self, PlainLatent, dfly};
use tessera_speculate::{BatchDfly, DflyDrafter, DflySpeculate, SlotDraft, SpecLen};

fn dfly_pair_win(
    mut cfg: hy4::Config,
    max_context: u64,
    (window, slots): (u64, u64),
) -> (Graph, Graph, Graph, dfly::DflyConfig) {
    (cfg.stack.max_seqs, cfg.stack.max_context) = (slots, max_context);
    let dcfg = dfly::DflyConfig {
        layers: 1,
        vocab: cfg.stack.vocab,
        hidden: cfg.stack.hidden,
        heads: cfg.stack.heads,
        q_lora: cfg.q_latent,
        kv_lora: cfg.latent,
        nope: cfg.nope,
        rope: cfg.rope,
        v_head: cfg.stack.head_dim,
        intermediate: 48,
        hc_intermediate: cfg.stack.hidden,
        rope_theta: cfg.rope_theta_dsa,
        eps: cfg.eps,
        mask_token: (cfg.stack.vocab - 1) as u32,
        target_kv_layers: vec![1],
        draft_k: 3,
        slots,
        max_context,
        window,
        post_proj_norm: cfg.post_proj_norm,
        kfly_hid_ffn: 0,
        kfly_kv_ffn: 0,
    };
    let mut plain_cfg = cfg.clone();
    plain_cfg.stack.taps.clear();
    let plain_g = hy4::stepper::<PlainLatent>(&plain_cfg);
    cfg.stack.taps = dcfg.target_taps(cfg.stack.layers);
    (
        plain_g,
        hy4::stepper::<PlainLatent>(&cfg),
        dfly::stepper(&dcfg),
        dcfg,
    )
}

fn load_drafter(drafter: &mut DflyDrafter, weights: &[Weight]) {
    for (at, w) in weights.iter().enumerate() {
        drafter.load_weight(at as u32, w).unwrap();
    }
}

fn open_loaded(g: Graph, ctx: usize, recipe: &Recipe, settings: &Settings, w: &[Weight]) -> Engine {
    let mut e = Engine::open(g, ctx, recipe, settings).unwrap();
    e.load(w).unwrap();
    e
}

fn collect_spec(spec: &mut DflySpeculate<'_>, max_tokens: usize) -> Vec<u32> {
    let mut out = Vec::new();
    spec.generate(req(&[1, 3, 5, 7, 9, 11], max_tokens), &mut |ev| {
        if let Event::Token(t) = ev {
            out.push(t);
        }
        true
    })
    .unwrap();
    spec.settle().unwrap();
    out
}

#[test]
fn dfly_matches_target() {
    let (plain_g, tapped_g, dfly_g, dcfg) = dfly_pair_win(hy4::Config::hy4_small(), 32, (2048, 1));
    let (target_w, dfly_w) = (float_weights(&plain_g, 7), float_weights(&dfly_g, 19));
    let (settings, recipe) = (Settings::default(), Recipe::default());
    let ref_toks = gen_ids(
        &mut open_loaded(plain_g, 32, &recipe, &settings, &target_w),
        req(&[1, 3, 5, 7, 9, 11], 10),
    );
    let mut target = open_loaded(tapped_g, 32, &recipe, &settings, &target_w);
    let mut drafter = DflyDrafter::open(dfly_g, 32, dcfg.mask_token, &recipe, &settings).unwrap();
    assert_eq!(drafter.weight_count() as usize, dfly_w.len());
    assert!(drafter.share(0).is_none());
    load_drafter(&mut drafter, &dfly_w);
    let mut spec = DflySpeculate::new(&mut target, &mut drafter)
        .unwrap()
        .with_spec_len(SpecLen::fixed(dcfg.draft_k as usize))
        .with_prefill_chunk(4);
    assert_eq!(collect_spec(&mut spec, 10), ref_toks);
}

fn open_ranked_dfly(
    (tg, dg): (Graph, Graph),
    mask: u32,
    cfg: (&Recipe, &Settings),
    links: [Sockets; 3],
) -> (Engine, DflyDrafter) {
    let [ts, tc, ds] = links;
    let (tw, dw) = (float_weights(&tg, 7), float_weights(&dg, 19));
    let mut te = Engine::open_ranked(tg, 32, cfg, two_place(false), ts, Box::new(tc)).unwrap();
    te.load(&tw).unwrap();
    let mut dr = DflyDrafter::open_ranked(dg, 32, mask, cfg, two_place(false), ds).unwrap();
    load_drafter(&mut dr, &dw);
    (te, dr)
}

fn with_tp_dfly<R>(
    graphs: (Graph, Graph),
    mask: u32,
    recipe: &Recipe,
    settings: &Settings,
    follow_fn: impl FnOnce(&mut Engine, &mut DflyDrafter) + Send + 'static,
    lead_fn: impl FnOnce(&mut Engine, &mut DflyDrafter) -> R,
) -> R {
    let [[ts0, ts1], [tc0, tc1]] = loopback_links();
    let [[ds0, ds1], _] = loopback_links();
    let (fg, s_f, r_f) = (graphs.clone(), settings.clone(), recipe.clone());
    let follower = std::thread::spawn(move || {
        let (mut te, mut dr) = open_ranked_dfly(fg, mask, (&r_f, &s_f), [ts1, tc1, ds1]);
        follow_fn(&mut te, &mut dr);
    });
    let (mut target, mut drafter) =
        open_ranked_dfly(graphs, mask, (recipe, settings), [ts0, tc0, ds0]);
    assert!((0..drafter.weight_count()).any(|at| drafter.share(at).is_some()));
    let res = lead_fn(&mut target, &mut drafter);
    target.dismiss().unwrap();
    follower.join().unwrap();
    res
}

/// The target and the drafter both wrap sliding rings.
#[test]
fn dfly_self_ring_parity() {
    let steps = 20;
    let (plain_g, tapped_g, dfly_g, dcfg) =
        dfly_pair_win(hy4::Config::hy4_small_sparse(), 4096, (8, 1));
    assert!(tessera_lower::sliding_ring(&dfly_g, 0).is_some());
    let (target_w, dfly_w) = (float_weights(&plain_g, 11), float_weights(&dfly_g, 29));
    let (settings, recipe) = (Settings::default(), Recipe::default());
    let mut base = open_loaded(plain_g, 4096, &recipe, &settings, &target_w);
    assert!(
        base.stateful(),
        "hy4_small at ctx=4096 must use a sliding ring"
    );
    let ref_toks = gen_ids(&mut base, req(&[1, 3, 5, 7, 9, 11], steps));
    let mut target = open_loaded(tapped_g, 4096, &recipe, &settings, &target_w);
    assert!(target.stateful());
    let mut drafter = DflyDrafter::open(dfly_g, 4096, dcfg.mask_token, &recipe, &settings).unwrap();
    load_drafter(&mut drafter, &dfly_w);
    let mut spec = DflySpeculate::new(&mut target, &mut drafter)
        .unwrap()
        .with_spec_len(SpecLen::fixed(dcfg.draft_k as usize))
        .with_prefill_chunk(4);
    assert_eq!(collect_spec(&mut spec, steps), ref_toks);
}

fn dfly_pair_evs(batch: &mut BatchDfly<'_>, requests: [Request; 2]) -> [Vec<Event>; 2] {
    let rxs = requests.map(|request| {
        let (tx, rx) = channel();
        batch.submit(request, Box::new(move |ev| tx.send(ev).is_ok()));
        rx
    });
    while batch.step().unwrap() {}
    rxs.map(|rx| rx.try_iter().collect())
}

fn open_batch_dfly<'a>(t: &'a mut Engine, d: &'a mut DflyDrafter, k: usize) -> BatchDfly<'a> {
    BatchDfly::new(t, d)
        .unwrap()
        .with_spec_len(SpecLen::fixed(k))
        .with_prefill_chunk(4)
}

#[test]
fn dfly_batch_matches_single() {
    let (plain_g, tapped_g, dfly_g, dcfg) = dfly_pair_win(hy4::Config::hy4_small(), 32, (2048, 2));
    let (target_w, dfly_w) = (float_weights(&plain_g, 7), float_weights(&dfly_g, 19));
    let (recipe, settings) = (paged(), Settings::default());
    let mut base = open_loaded(plain_g, 32, &Recipe::default(), &settings, &target_w);
    let (p0, p1, p2) = ([1, 3, 5, 7, 9, 11], [2, 4, 6, 8], [7]);
    let [want0, want1] = [p0.as_slice(), p1.as_slice()].map(|p| gen_ids(&mut base, req(p, 8)));
    // A zero budget bans the first greedy id.
    let think = Some(ThinkLimit {
        open: tessera_engine::TokenSeq::one(want0[0]),
        close: tessera_engine::TokenSeq::one(want0[1]),
        budget: 0,
        inside: false,
    });
    let ask = || Request {
        think,
        ..req(&p0, 8)
    };
    let limited = gen_ids(&mut base, ask());
    assert!(!limited.contains(&want0[0]), "{limited:?}");
    let mut target = open_loaded(tapped_g, 32, &recipe, &settings, &target_w);
    let mut drafter = DflyDrafter::open(dfly_g, 32, dcfg.mask_token, &recipe, &settings).unwrap();
    load_drafter(&mut drafter, &dfly_w);
    let mut batch = open_batch_dfly(&mut target, &mut drafter, dcfg.draft_k as usize);
    assert!(batch.reuse());
    let g = dfly_pair_evs(&mut batch, [req(&p0, 8), req(&p1, 8)]).map(|e| collect_ids(&e));
    assert_eq!(g, [want0.clone(), want1.clone()]);
    let t = dfly_pair_evs(&mut batch, [ask(), req(&p1, 8)]).map(|e| collect_ids(&e));
    assert_eq!(t, [limited, want1.clone()]);
    let r = |(p, t, l): (&[u32], f32, usize)| {
        let mut q = req(p, 4);
        (q.sampling.temperature, q.sampling.seed, q.logprobs) = (t, Some(3), Some(l));
        q
    };
    let cs = [(&p0[..], 2.0, 3), (&p1[..], 0.0, 2), (&p2[..], 2.0, 3)];
    let [bs0, bg1, bs2] = cs.map(|c| {
        let mut e = Vec::new();
        base.generate(r(c), &mut |x| e.push(x)).unwrap();
        first_ev(&e)
    });
    assert!(bs0.0 != want0[0] && bs2.0 != gen_ids(&mut base, req(&p2, 1))[0]);
    let [se, ge] = dfly_pair_evs(&mut batch, [r(cs[0]), r(cs[1])]);
    let [me, pe] = dfly_pair_evs(&mut batch.with_prefill_chunk(8), [r(cs[2]), req(&p1, 4)]);
    let (f, w4) = (first_ev, &want1[..4]);
    assert_eq!((f(&se), f(&ge), f(&me), f(&pe).1), (bs0, bg1, bs2, 0));
    assert_eq!((&collect_ids(&ge)[..], &collect_ids(&pe)[..]), (w4, w4));
}

/// Turns two and four reuse turns one and three.
#[test]
fn dfly_batch_reuses() {
    let (plain_g, tapped_g, dfly_g, dcfg) =
        dfly_pair_win(hy4::Config::hy4_small_sparse(), 4096, (8, 2));
    let (target_w, dfly_w) = (float_weights(&plain_g, 11), float_weights(&dfly_g, 38));
    let settings = Settings::default();
    let mut base = open_loaded(plain_g, 4096, &Recipe::default(), &settings, &target_w);
    let first = [1, 3, 5, 7, 9, 11];
    let ids = gen_ids(&mut base, req(&first, 12));
    let mut asks = vec![(first.to_vec(), 12), ([&first[..], &ids, &[9]].concat(), 4)];
    let mut want = greedy_answers(&mut base, &asks);
    let cut = want[0][..5].to_vec();
    let next = ([&first[..], &cut, &[9]].concat(), 4);
    want.extend([cut, gen_ids(&mut base, req(&next.0, 4))]);
    asks.extend([(first.to_vec(), 12), next]);
    for (is_paged, recipe) in [(false, Recipe::default()), (true, paged())] {
        let mut target = open_loaded(tapped_g.clone(), 4096, &recipe, &settings, &target_w);
        let mut drafter =
            DflyDrafter::open(dfly_g.clone(), 4096, dcfg.mask_token, &recipe, &settings).unwrap();
        load_drafter(&mut drafter, &dfly_w);
        assert_eq!(target.lanes().is_some(), is_paged);
        assert!(drafter.lanes().is_none());
        assert!(tessera_speculate::dfly_ring_slack(&drafter) < usize::MAX);
        let mut batch = open_batch_dfly(&mut target, &mut drafter, dcfg.draft_k as usize);
        assert!(batch.reuse());
        let mut kept_rows = Vec::new();
        for (n, ((p, max), w)) in asks.iter().zip(&want).enumerate() {
            let (tx, rx) = channel();
            let stop = want[0][5..6].repeat(usize::from(n == 2));
            let ask = Request {
                stop,
                ..req(p, *max)
            };
            batch.submit(ask, Box::new(move |e| tx.send(e).is_ok()));
            while batch.step().unwrap() {}
            let evs: Vec<_> = rx.try_iter().collect();
            assert_eq!(&collect_ids(&evs), w);
            kept_rows.push(kept_count(&evs));
            if n == 2 {
                // Turn three stops mid-block after an accepted draft.
                let last = &evs[evs.len() - 2];
                assert!(matches!(last, Event::Spec { accepted: 1.., .. }), "{evs:?}");
            }
        }
        // Turn one leaves its last token unwritten.
        assert_eq!(kept_rows, [0, 6 + 12 - 1, 4, 6 + 5]);
        if is_paged {
            let other = [2, 4, 6, 8, 10, 12];
            let ow = gen_ids(&mut base, req(&other, 6));
            let oe = dfly_pair_evs(&mut batch, [req(&other, 6), req(&asks[1].0, 4)]);
            assert_eq!(
                [collect_ids(&oe[0]), collect_ids(&oe[1])],
                [ow, want[1].clone()]
            );
            assert!(kept_count(&oe[1]) >= 4);
        }
    }
}

#[test]
fn dfly_batch_tp_matches() {
    let (plain_g, tapped_g, dfly_g, dcfg) = dfly_pair_win(hy4::Config::hy4_small(), 32, (2048, 1));
    let (target_w, recipe, settings) = (float_weights(&plain_g, 7), paged(), host_settings());
    let (p0, p1) = ([1, 3, 5, 7, 9, 11], [2, 4, 6, 8]);
    let mut base = open_loaded(plain_g, 32, &Recipe::default(), &settings, &target_w);
    let [want0, want1] = [p0.as_slice(), p1.as_slice()].map(|p| gen_ids(&mut base, req(p, 6)));
    let k = dcfg.draft_k as usize;
    let got = with_tp_dfly(
        (tapped_g, dfly_g),
        dcfg.mask_token,
        &recipe,
        &settings,
        move |te, dr| open_batch_dfly(te, dr, k).follow().unwrap(),
        move |target, drafter| {
            let mut batch = open_batch_dfly(target, drafter, k);
            dfly_pair_evs(&mut batch, [req(&p0, 6), req(&p1, 6)]).map(|e| collect_ids(&e))
        },
    );
    assert_eq!(got, [want0, want1]);
}

/// A follower whose kept pool picks another slot fails.
#[test]
fn dfly_follower_slot_err() {
    let (_, tapped_g, dfly_g, dcfg) = dfly_pair_win(hy4::Config::hy4_small(), 32, (2048, 2));
    let (recipe, settings) = (paged(), Settings::default());
    let w = float_weights(&tapped_g, 7);
    let mut target = open_loaded(tapped_g, 32, &recipe, &settings, &w);
    let mut drafter = DflyDrafter::open(dfly_g, 32, dcfg.mask_token, &recipe, &settings).unwrap();
    let mut batch = open_batch_dfly(&mut target, &mut drafter, dcfg.draft_k as usize);
    batch.submit(req(&[1, 3, 5], 4), Box::new(|_| true));
    // Rank 0 holds one slot. The follower picks the other.
    let admitted = SlotDraft::admit_local(&mut batch, false).unwrap();
    let res = SlotDraft::admit(&mut batch, admitted, true);
    assert!(
        matches!(res, Err(tessera_engine::Error::RowPlace)),
        "{res:?}"
    );
    // A dense drafter with a paged target refuses reuse.
    let dense_g = dfly_pair_win(hy4::Config::hy4_small(), 32, (2048, 2)).2;
    let dense = DflyDrafter::open(dense_g, 32, dcfg.mask_token, &Recipe::default(), &settings);
    let mut dense = dense.unwrap();
    assert!(!open_batch_dfly(&mut target, &mut dense, dcfg.draft_k as usize).reuse());
}

fn paged() -> Recipe {
    Recipe {
        kept: Engine::paged_layout(),
        ..Recipe::default()
    }
}

fn first_ev(evs: &[Event]) -> (u32, usize, Option<tessera_engine_hooks::TokenLogprob>) {
    let mut lps = Vec::new();
    for e in evs {
        if let Event::Logprob(l) = e {
            lps.push(l.clone());
        }
    }
    (collect_ids(evs)[0], lps.len(), lps.into_iter().next())
}

#[test]
fn dfly_prompt_lp() {
    let (plain_g, tapped_g, dfly_g, dcfg) = dfly_pair_win(hy4::Config::hy4_small(), 32, (2048, 2));
    let (target_w, dfly_w) = (float_weights(&plain_g, 7), float_weights(&dfly_g, 19));
    let (recipe, settings) = (paged(), Settings::default());
    let prompt = [1, 3, 5, 7, 9, 11];
    let mk = |max_tokens| Request {
        logprobs: Some(1),
        prompt_logprobs: Some(1),
        ..req(&prompt, max_tokens)
    };
    let run = |batch: &mut BatchDfly<'_>, q: Request| {
        let (tx, rx) = channel();
        batch.submit(q, Box::new(move |e| tx.send(e).is_ok()));
        while batch.step().unwrap() {}
        rx.try_iter().collect::<Vec<_>>()
    };
    let plps = |evs: &[Event]| -> Vec<f32> {
        evs.iter()
            .filter_map(|e| match e {
                Event::PromptLogprobs(v) => Some(v.iter().map(|x| x.logprob)),
                _ => None,
            })
            .flatten()
            .collect()
    };
    let mut base = open_loaded(plain_g, 32, &Recipe::default(), &settings, &target_w);
    let mut ref_batch = tessera_engine::Batch::new(&mut base, Box::new(tessera_engine::Fair));
    let ref_evs: Vec<Vec<Event>> = [0, 1, 2]
        .into_iter()
        .map(|max| {
            let (tx, rx) = channel();
            ref_batch.submit(mk(max), Box::new(move |e| tx.send(e).is_ok()));
            while ref_batch.step().unwrap() {}
            rx.try_iter().collect()
        })
        .collect();
    let mut target = open_loaded(tapped_g, 32, &recipe, &settings, &target_w);
    let mut drafter = DflyDrafter::open(dfly_g, 32, dcfg.mask_token, &recipe, &settings).unwrap();
    load_drafter(&mut drafter, &dfly_w);
    let mut batch = open_batch_dfly(&mut target, &mut drafter, dcfg.draft_k as usize);
    assert!(batch.reuse());
    for (max, want) in [0, 1, 2].into_iter().zip(&ref_evs) {
        let got = run(&mut batch, mk(max));
        assert_eq!(collect_ids(&got), collect_ids(want));
        assert_eq!(kept_count(&got), 0);
        let (gp, wp) = (plps(&got), plps(want));
        assert_eq!((gp.len(), wp.len()), (prompt.len() - 1, prompt.len() - 1));
        for (g, w) in gp.iter().zip(&wp) {
            assert!((g - w).abs() < 1e-4, "max={max} got {g} want {w}");
        }
        if max == 1 {
            let after = run(&mut batch, req(&prompt, 4));
            assert_eq!(kept_count(&after), 0);
            assert_eq!(collect_ids(&after), gen_ids(&mut base, req(&prompt, 4)));
        }
    }
}
