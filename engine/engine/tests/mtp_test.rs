//! Stateful MTP batch reuse parity.

use std::sync::mpsc::{Receiver, channel};

use tessera_engine::comm::Sockets;
use tessera_engine::qwen4_exp::{Config, Moe, mtp_config, mtp_stepper, mtp_tap_layer, stepper};
use tessera_engine::testing::{
    collect_ids, float_weights, gen_ids, host_settings, kept_k, loopback_links, ple_table, req,
    two_place,
};
use tessera_engine::{Engine, Event, PleStore, Recipe, qwen35};
use tessera_speculate::{BatchMtp, Drafter, MtpDrafter};

fn paged_recipe(paged: bool) -> Recipe {
    let mut recipe = Recipe::default();
    if paged {
        recipe.kept = Engine::paged_layout();
    }
    recipe
}

/// Prompts with their max token counts.
type Asks = Vec<(Vec<u32>, usize)>;

fn cat(a: &[u32], b: &[u32]) -> Vec<u32> {
    [a, b].concat()
}

/// A tiny PLE target and MTP drafter, ranked over `links`.
fn mtp_pair(recipe: &Recipe, links: Option<[Sockets; 2]>) -> (Engine, MtpDrafter) {
    let mut c = Config::tiny();
    (c.stack.max_seqs, c.stack.max_context) = (3, 48);
    c.stack.taps = vec![mtp_tap_layer(&c)];
    let (g, mg) = (stepper::<Moe>(&c), mtp_stepper::<Moe>(&mtp_config(&c)));
    let (hs, ts, ms) = (host_settings(), float_weights(&g, 5), float_weights(&mg, 7));
    let (mut e, mut d) = match links {
        Some([sums, ctl]) => {
            let [t, m] = Drafter::share_transport(Box::new(sums));
            let at = (recipe, &hs);
            (
                Engine::open_ranked(g, 48, at, two_place(false), t, Box::new(ctl)).unwrap(),
                MtpDrafter::open_ranked(mg, 48, at, two_place(false), m).unwrap(),
            )
        }
        None => (
            Engine::open(g, 48, recipe, &hs).unwrap(),
            MtpDrafter::open(mg, 48, recipe, &hs).unwrap(),
        ),
    };
    e.load(&ts).unwrap();
    d.load(&ms).unwrap();
    e.set_ple(PleStore::open(ple_table().1).unwrap());
    (e, d)
}

fn batch<'a>(t: &'a mut Engine, d: &'a mut MtpDrafter, reuse: bool) -> BatchMtp<'a> {
    let mut b = BatchMtp::new(t, d, 3).unwrap().with_prefill_chunk(6);
    reuse.then(|| assert!(b.reuse()));
    b.with_knobs(|k, n| (k == "spec" && n == "depth_probe").then_some(0))
}

fn submit(b: &mut BatchMtp<'_>, p: &[u32], max: usize) -> Receiver<Event> {
    let (tx, rx) = channel();
    b.submit(req(p, max), Box::new(move |e| tx.send(e).is_ok()));
    rx
}

/// Runs `asks` in order. Returns kept rows per request.
fn run(b: &mut BatchMtp<'_>, asks: &[(Vec<u32>, usize)], want: &[Vec<u32>]) -> Vec<usize> {
    let mut out = Vec::new();
    for ((p, max), w) in asks.iter().zip(want) {
        let rx = submit(b, p, *max);
        while b.step().unwrap() {}
        let evs: Vec<_> = rx.try_iter().collect();
        assert_eq!(&collect_ids(&evs), w, "{p:?}");
        out.push(kept_k(&evs).unwrap_or(0));
    }
    out
}

/// Answers each ask alone on a plain target.
fn answers(base: &mut Engine, asks: &[(Vec<u32>, usize)]) -> Vec<Vec<u32>> {
    asks.iter()
        .map(|(p, m)| gen_ids(base, req(p, *m)))
        .collect()
}

/// Turn two continues turn one. Returns asks and answers.
fn turns(base: &mut Engine, first: &[u32], max: usize) -> (Asks, Vec<Vec<u32>>) {
    let ids = gen_ids(base, req(first, max));
    let asks = vec![(first.to_vec(), max), (cat(&cat(first, &ids), &[9]), 4)];
    let want = answers(base, &asks);
    (asks, want)
}

/// Runs `asks` with and without reuse. Returns reuse kept rows.
fn both(recipe: &Recipe, asks: &[(Vec<u32>, usize)], want: &[Vec<u32>]) -> Vec<usize> {
    let [(k0, d0), (k1, d1)] = [false, true].map(|reuse| {
        let (mut t, mut d) = mtp_pair(recipe, None);
        let mut b = batch(&mut t, &mut d, reuse);
        let k = run(&mut b, asks, want);
        (k, b.digest())
    });
    assert!(k0.iter().all(|&k| k == 0), "{k0:?}");
    assert_eq!(d0, d1, "drafts diverge {asks:?}");
    k1
}

/// PLE `BatchMtp` reuse matches fresh tokens and drafts, ranked too.
#[test]
fn ple_mtp_reuses() {
    let mut base = mtp_pair(&Recipe::default(), None).0;
    assert!(base.stateful() && base.exact_tail_reusable());
    let first = vec![1u32, 3, 5, 2, 7];
    let ids = gen_ids(&mut base, req(&first, 4));
    let doc: Vec<u32> = (0..13).map(|i| (i % 7) + 1).collect();
    let asks: Vec<_> = [
        first.clone(),
        cat(&cat(&first, &ids), &[9]),
        vec![1, 3, 11, 2, 7],
        cat(&doc, &[4, 5]),
        cat(&doc, &[6, 7]),
        cat(&doc[..7], &[9, 8, 7]),
        cat(&doc[..6], &[9, 8, 7]),
    ]
    .into_iter()
    .map(|p| (p, 4))
    .collect();
    let want = answers(&mut base, &asks);
    let full = vec![0, first.len() + ids.len() - 1, 0, 0, 12, 6, 0];
    for paged in [false, true] {
        let recipe = paged_recipe(paged);
        assert_eq!(both(&recipe, &asks, &want), full, "paged={paged}");
    }
    // Followers adopt the same rows. Rank hashes cover drafts.
    let [[s0, s1], [c0, c1]] = loopback_links();
    let follower = std::thread::spawn(move || {
        let (mut te, mut dr) = mtp_pair(&Recipe::default(), Some([s1, c1]));
        batch(&mut te, &mut dr, true).follow().unwrap();
    });
    let (mut target, mut drafter) = mtp_pair(&Recipe::default(), Some([s0, c0]));
    let mut b = batch(&mut target, &mut drafter, true);
    assert_eq!(run(&mut b, &asks, &want), full);
    drop(b);
    target.dismiss().unwrap();
    follower.join().unwrap();
}

/// Short answers keep prompts. Shared pools keep tails past drafts.
#[test]
fn short_mtp_keeps() {
    let mut base = mtp_pair(&Recipe::default(), None).0;
    let mut shared = Recipe::default();
    shared.share_kept(32);
    let cases: [(Recipe, &[usize]); 3] = [
        (paged_recipe(false), &[1, 2, 3]),
        (paged_recipe(true), &[1, 2, 3]),
        (shared, &[1, 3, 4, 5]),
    ];
    for (recipe, maxes) in &cases {
        for &max in *maxes {
            let (asks, want) = turns(&mut base, &[1, 3, 5, 2, 7], max);
            let k = both(recipe, &asks, &want);
            assert_eq!(k, [0, 5 + max - 1], "{:?} max={max}", recipe.kept);
        }
    }
}

/// One lane ends while the other drafts. Both keep rows.
#[test]
fn mixed_mtp_keeps() {
    let mut base = mtp_pair(&Recipe::default(), None).0;
    // Lane b ends during verify while lane a drafts.
    let (a, b) = (vec![1u32], vec![4u32]);
    let (ia, ib) = (
        gen_ids(&mut base, req(&a, 16)),
        gen_ids(&mut base, req(&b, 2)),
    );
    let next: Vec<_> = [cat(&cat(&a, &ia), &[9]), cat(&cat(&b, &ib), &[9])]
        .into_iter()
        .map(|p| (p, 4))
        .collect();
    let want = answers(&mut base, &next);
    let rows = [a.len() + ia.len() - 1, b.len() + ib.len() - 1];
    for paged in [false, true] {
        let recipe = paged_recipe(paged);
        let digests = [false, true].map(|reuse| {
            let (mut t, mut d) = mtp_pair(&recipe, None);
            let mut bt = batch(&mut t, &mut d, reuse);
            let (ra, rb) = (submit(&mut bt, &a, 16), submit(&mut bt, &b, 2));
            while bt.step().unwrap() {}
            assert_eq!(collect_ids(&ra.try_iter().collect::<Vec<_>>()), ia);
            assert_eq!(collect_ids(&rb.try_iter().collect::<Vec<_>>()), ib);
            // Sequential turns keep the digest order fixed.
            let k = run(&mut bt, &next, &want);
            assert_eq!(k, rows.map(|r| r * usize::from(reuse)), "paged={paged}");
            bt.digest()
        });
        assert_eq!(digests[0], digests[1], "drafts diverge, paged={paged}");
    }
}

/// `BatchMtp::new` rejects paged/dense layout mismatches between target and drafter.
#[test]
fn paged_mismatch_err() {
    let mut c = qwen35::small();
    (c.stack.max_seqs, c.stack.max_context) = (2, 48);
    c.stack.taps = vec![qwen35::mtp_tap_layer(&c)];
    let (tg, mg) = (
        qwen35::stepper(&c),
        qwen35::mtp_stepper(&qwen35::mtp_config(&c)),
    );
    let (tw, mw) = (float_weights(&tg, 89), float_weights(&mg, 97));
    let (hs, dense) = (host_settings(), Recipe::default());
    let mut paged = Recipe::default();
    paged.share_kept(32);
    let open = |tr: &Recipe, mr: &Recipe| {
        let mut t = Engine::open(tg.clone(), 48, tr, &hs).unwrap();
        t.load(&tw).unwrap();
        let mut d = MtpDrafter::open(mg.clone(), 48, mr, &hs).unwrap();
        d.load(&mw).unwrap();
        (t, d)
    };
    for (tr, mr) in [(&paged, &dense), (&dense, &paged)] {
        let (mut t, mut d) = open(tr, mr);
        let refused = BatchMtp::new(&mut t, &mut d, 2);
        assert!(matches!(refused, Err(tessera_engine::Error::Rows)));
    }
    let (mut t_ok, mut d_ok) = open(&paged, &paged);
    assert!(BatchMtp::new(&mut t_ok, &mut d_ok, 2).is_ok());
}
