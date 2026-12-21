//! Native MTP speculative decoding tests (single-rank and TP).

use tessera_engine::qwen4_exp::{Config, Moe, mtp_config, mtp_stepper, mtp_tap_layer, stepper};
use tessera_engine::testing::{
    collect_ids, gen_ids, host_settings, open_target, ple_table, req, zero_last,
};
use tessera_engine::{Event, PleStore, Request};
use tessera_graph::DimName::{Context, Picks, Rows, Segments, Seqs};
use tessera_graph::{DType, Graph, Parts, Role, trim};
use tessera_graph_passes::shard_mode;
use tessera_interp::Tensor;
use tessera_lower::form::{BF16_FORM, named};
use tessera_lower::{Cache, Cluster, Device, Limits, Pins, Platform, Settings, Wants, ZoneKind};
use tessera_models::{mla, mtp};
use tessera_run_device::testing::runs;
use tessera_speculate::{BatchMtp, MtpSpeculate};
use tessera_speculate_cases::testing::{
    asks, greedy_answers, ids_of, kept_count, mla_cfg, open_mtp, run_all, run_each, sink,
    spec_events,
};
use tessera_testkit::{Noise, weights};

/// Active decode steps interleave with a new prompt's prefill chunks.
#[test]
fn chunked_prefill_interleaves() {
    let settings = host_settings();
    let mut t_cfg = mla_cfg(false, 16);
    (t_cfg.stack.max_seqs, t_cfg.stack.max_context) = (2, 32);
    let t_graph = mla::stepper::<mla::Moe>(&t_cfg);
    let m_graph = mtp::stepper::<mla::Moe>(&mtp::config(&t_cfg, false));
    let t_weights = weights(&t_graph, &mut Noise(131));
    let m_weights = weights(&m_graph, &mut Noise(137));
    let mut baseline = open_target(&t_graph, &t_weights, 32, &settings);
    let short = [2u32, 5];
    let long = [1u32, 3, 4, 6, 7, 8, 9, 10, 11];
    let want_short = gen_ids(&mut baseline, req(&short, 10));
    let want_long = gen_ids(&mut baseline, req(&long, 5));
    let mut target = open_target(&t_graph, &t_weights, 32, &settings);
    let mut drafter = open_mtp(&m_graph, &m_weights, 32, &settings);
    let mut batch = BatchMtp::new(&mut target, &mut drafter, 2)
        .unwrap()
        .with_prefill_chunk(3);
    batch.reuse();
    let (s0, rx0) = sink();
    batch.submit(req(&short, 10), s0);
    assert!(batch.step().unwrap());
    let before: Vec<_> = rx0.try_iter().collect();
    let (s1, rx1) = sink();
    batch.submit(req(&long, 5), s1);
    // One step runs one chunk plus active decode.
    assert!(batch.step().unwrap());
    let mid0: Vec<_> = rx0.try_iter().collect();
    let mid1: Vec<_> = rx1.try_iter().collect();
    assert!(!mid0.is_empty(), "active decode stalled during prefill");
    assert!(mid1.is_empty(), "long prompt finished in one chunk");
    while batch.step().unwrap() {}
    let mut all0 = before;
    all0.extend(mid0);
    all0.extend(rx0.try_iter());
    assert_eq!(collect_ids(&all0), want_short);
    assert_eq!(collect_ids(&rx1.try_iter().collect::<Vec<_>>()), want_long);
    // Follow-up prompts reuse full and partial prefixes identically to baseline.
    for (prompt, min_kept) in [
        (&[1u32, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13][..], 8usize),
        (&[1u32, 3, 4, 6, 14, 15][..], 3usize),
    ] {
        let want = gen_ids(&mut baseline, req(prompt, 5));
        let got = run_all(&mut batch, vec![req(prompt, 5)]).remove(0);
        assert!(kept_count(&got) >= min_kept, "got={got:?}");
        assert_eq!(collect_ids(&got), want);
    }
}

/// Two-slot MLA and MTP graphs on 80 words.
fn toy80((ts, ms): (u64, u64)) -> (Graph, Graph, Vec<Tensor>, Vec<Tensor>) {
    let mut c = mla_cfg(false, 16);
    (c.stack.vocab, c.stack.max_seqs) = (80, 2);
    let g = mla::stepper::<mla::Moe>(&c);
    let m = mtp::stepper::<mla::Moe>(&mtp::config(&c, false));
    let (tw, mw) = (weights(&g, &mut Noise(ts)), weights(&m, &mut Noise(ms)));
    (g, m, tw, mw)
}

/// Host settings that profile every launch.
fn profiled() -> Settings {
    let mut ps = host_settings();
    ps.profile = Some(u64::MAX);
    ps
}

/// Head and argmax launches in `prof` on an 80-word vocab.
fn head_counts(prof: &tessera_run::Profile) -> (u64, u64) {
    let cnt = |f: fn(&str) -> bool| -> u64 {
        prof.spent
            .iter()
            .filter(|(k, _)| f(k))
            .map(|(_, v)| v.count)
            .sum()
    };
    let total: u64 = prof.spent.values().map(|v| v.count).sum();
    assert!(total > 0, "expected profiled kernels");
    (
        cnt(|k| k.contains("x80x64")),
        cnt(|k| k.starts_with("argmax ")),
    )
}

#[test]
fn glm53_tp4_skips_head() {
    // Full 78-layer GLM-5.3 TP=4 32K prefill on GB10 CUDA platform.
    let mut cfg = mla::Config::glm53(4, 32_768);
    cfg.stack.taps = vec![mtp::tap_layer(&cfg)];
    let vocab = cfg.stack.vocab as usize;
    let tg = mla::stepper::<mla::RotatedMoe>(&cfg);
    let mut gpu = Platform::assumed(Limits::assumed());
    (gpu.backend, gpu.name, gpu.units, gpu.bandwidth) =
        ("cuda".into(), "NVIDIA GB10".into(), 48, 273e9);
    gpu.row.as_mut().unwrap().bf16_tile = Some([16, 8, 16]);
    let bf16 = "embed head *.norm *.q_norm *.kv_norm *.k_norm *.k_bias *.mlp_norm.* norm *.router *.router_bias *.weights";
    let mxfp8 = named("mxfp8").unwrap();
    let pins = bf16
        .split_whitespace()
        .fold(Pins::all(mxfp8), |p, k| p.pin(k, BF16_FORM));
    let (parts, trimmed) = (Parts::even(4), trim(&tg, 0).unwrap());
    let has_picks = trimmed.entries[0]
        .inputs
        .iter()
        .any(|i| i.role == Role::Picks);
    assert!(has_picks);
    let sh = shard_mode(&trimmed, &parts, &pins.shares(&trimmed), false)
        .unwrap()
        .graph;
    let sharded = sh.wired(DType::F32);
    let dev = Device::default()
        .on(gpu)
        .pinned(pins)
        .zoned(Cluster::mesh(4, ZoneKind::Gpu));
    let dev = dev.ranked(vec![0, 1, 2, 3]).uneven(parts.0).as_rank(0);
    let dims = [
        (Seqs, 4),
        (Rows, 1024),
        (Context, 32_768),
        (Segments, 1),
        (Picks, 1),
    ];
    let mut cache = Cache::default();
    let mut stats = |w| {
        let p = cache
            .wanting(&sharded, 0, w, &dims, &[Context, Segments], &dev)
            .unwrap()
            .0;
        assert_eq!(p.ranks, 4);
        let h = p
            .steps
            .iter()
            .filter(|s| s.kernel.name() != "all_gather" && s.write.len == vocab / 4)
            .count();
        let g: Vec<_> = p
            .steps
            .iter()
            .filter(|s| s.kernel.name() == "all_gather")
            .map(|s| s.write.len)
            .collect();
        let has_win = p
            .steps
            .iter()
            .any(|s| s.kernel.name() == "cuda_dspark_winner");
        (p.steps.len(), h, g, has_win)
    };
    let (ts, th, tg_g, tw) = stats(Wants::role(&sharded, 0, Role::Taps));
    let (bs, bh, bg_g, bw) = stats(Wants::roles(&sharded, 0, &[Role::Tokens, Role::Taps]));
    let (_, lh, lg_g, lw) = stats(Wants::roles(&sharded, 0, &[Role::Logits, Role::Taps]));
    // Proves spec_loop whole-step fallback (taps > both) never triggers.
    assert!(
        ts < bs
            && th == 0
            && bh >= 1
            && lh >= 1
            && !tw
            && bw
            && !lw
            && !tg_g.contains(&vocab)
            && !bg_g.contains(&vocab)
            && bg_g.contains(&8)
            && lg_g.contains(&vocab)
    );
}

#[test]
fn mtp_prefill_skips_head() {
    let ((g1, m1, tw, mw), hs) = (toy80((193, 197)), host_settings());
    // Plan check: Wants::NONE drops the vocab-sized head write.
    let dev = Device::guess(&hs);
    let dims = [(Seqs, 1), (Rows, 4), (Context, 4), (Segments, 1)];
    let mut cache = Cache::default();
    let mut has_head = |w| {
        let p = cache
            .wanting(&m1, 0, w, &dims, &[Context, Segments], &dev)
            .unwrap()
            .0;
        (p.steps.len(), p.steps.iter().any(|s| s.write.len == 4 * 80))
    };
    let (ns, nv) = has_head(Wants::NONE);
    let (bs, bv) = has_head(Wants::roles(&m1, 0, &[Role::Tokens, Role::Taps]));
    assert!(ns < bs && bv && !nv);
    // Non-final prefill chunks run zero head or argmax ops.
    let mut base = open_target(&g1, &tw, 24, &hs);
    let prompt = [1u32, 3, 5, 7, 2, 4, 6, 8];
    let (mut target, mut drafter) = (
        open_target(&g1, &tw, 24, &profiled()),
        open_mtp(&m1, &mw, 24, &profiled()),
    );
    for max in [1, 6] {
        let want = greedy_answers(&mut base, &[(&prompt, max)]);
        let mut batch = BatchMtp::new(&mut target, &mut drafter, 2)
            .unwrap()
            .with_prefill_chunk(2);
        assert_eq!(ids_of(&run_all(&mut batch, asks(&[(&prompt, max)]))), want);
        drop(batch);
        let (prof, t_prof) = (drafter.take_profile(), target.take_profile());
        assert!(max > 1 || head_counts(&prof.unwrap()) == (0, 0));
        if max == 1 {
            // The target runs its head once, on the final chunk.
            let t_prof = t_prof.expect("profile active");
            assert_eq!(t_prof.spent.get("engine: launch").map_or(0, |v| v.count), 4);
            assert_eq!(head_counts(&t_prof), (1, 1));
        }
    }
    let prompt2 = [8u32, 6, 4, 2, 7, 5, 3, 1];
    let (mut target2, mut drafter2) = (
        open_target(&g1, &tw, 24, &hs),
        open_mtp(&m1, &mw, 24, &profiled()),
    );
    for max in [2, 6] {
        let want = greedy_answers(&mut base, &[(&prompt2, max)]);
        let mut sp = MtpSpeculate::new(&mut target2, &mut drafter2, 2)
            .unwrap()
            .with_prefill_chunk(2);
        let (got, _) = spec_events(|e| sp.generate(req(&prompt2, max), e));
        assert_eq!(collect_ids(&got), want[0]);
        drop(sp);
        // Non-final prefill chunks run KV fill only.
        let prof = drafter2.take_profile();
        assert!(max > 2 || head_counts(&prof.unwrap()) == (0, 0));
    }
}

/// Runs one answer. The sink refuses event number `cut`.
fn cut_turn(b: &mut BatchMtp<'_>, r: Request, cut: usize) -> (Vec<u32>, usize) {
    let (tx, rx) = std::sync::mpsc::channel();
    let mut n = 0;
    let sink = move |e: Event| (n += 1, tx.send(e).is_ok() && n != cut).1;
    b.submit(r, Box::new(sink));
    while b.step().unwrap() {}
    let evs: Vec<_> = rx.try_iter().collect();
    (collect_ids(&evs), kept_count(&evs))
}

/// An answer's exact tail ends at its last delivered token.
#[test]
fn mtp_keeps_delivered_tail() {
    use tessera_engine::qwen35;
    let mut c = qwen35::small();
    (c.stack.max_seqs, c.stack.max_context) = (2, 48);
    c.stack.taps = vec![qwen35::mtp_tap_layer(&c)];
    let g = qwen35::stepper(&c);
    let mg = qwen35::mtp_stepper(&qwen35::mtp_config(&c));
    let (mut tw, mut mw) = (weights(&g, &mut Noise(211)), weights(&mg, &mut Noise(223)));
    zero_last(&mut tw);
    zero_last(&mut mw);
    let (hs, p) = (host_settings(), vec![1u32, 3, 5, 2, 7, 4]);
    let (mut lps, mut stop, mut late) = (req(&p, 10), req(&p, 10), req(&p, 5));
    (lps.logprobs, stop.stop, stop.min_tokens) = (Some(1), vec![0], 4);
    (late.stop, late.min_tokens) = (vec![0], 4);
    // Token cancel, logprob cancel, and stops that send nothing.
    for (first, cut) in [(req(&p, 10), 2), (lps, 5), (stop, 0), (late, 0)] {
        let (mut t, mut d) = (open_target(&g, &tw, 48, &hs), open_mtp(&mg, &mw, 48, &hs));
        let mut b = BatchMtp::new(&mut t, &mut d, 2).unwrap();
        b.reuse();
        let (got, _) = cut_turn(&mut b, first, cut);
        let (_, kept) = cut_turn(&mut b, req(&[&p[..], &got, &[5]].concat(), 2), 0);
        assert_eq!(kept, p.len() + got.len() - 1);
    }
    let (mut t, mut d) = (open_target(&g, &tw, 48, &hs), open_mtp(&mg, &mw, 48, &hs));
    let mut b = BatchMtp::new(&mut t, &mut d, 2).unwrap();
    let (c, mut r) = (tessera_engine::Cancel::default(), req(&p, 4));
    (b, r.cancel) = (b.with_prefill_chunk(2), Some(c.clone()));
    b.reuse();
    b.submit(r, Box::new(|_| panic!("cancelled")));
    assert!(b.step().unwrap() && b.busy());
    c.set();
    assert!(b.step().unwrap() && !b.busy() && !b.step().unwrap());
}

/// Mixed verify keeps host logits and the device top 1.
#[test]
fn verify_rows_mixed() {
    use tessera_engine_hooks::{Hooks, Pick, Row, VerifyOut};
    let mut t_cfg = mla_cfg(true, 16);
    t_cfg.stack.max_seqs = 3;
    let t_graph = mla::stepper::<mla::Moe>(&t_cfg);
    let t_weights = weights(&t_graph, &mut Noise(83));
    let mut rows = Vec::new();
    for (slot, n) in [(0u32, 4u32), (1, 3), (2, 2)] {
        rows.extend((0..n).map(|p| Row {
            slot,
            token: p + 3 + slot,
            position: p,
        }));
    }
    // Host blocks apart, with greedy rows between.
    let host = [false, true, false, false, true, true, true, false, false];
    let picks = host.map(|h| if h { Pick::Host } else { Pick::Top });
    for settings in runs() {
        let mut target = open_target(&t_graph, &t_weights, 24, &settings);
        let (VerifyOut::Logits(all, vocab), _) = target.step_verify_local(&rows, true).unwrap()
        else {
            panic!("host logits")
        };
        let (
            VerifyOut::Mixed {
                ids,
                logits: part,
                lo,
                ..
            },
            _,
        ) = target.step_verify_rows(&rows, &picks).unwrap()
        else {
            panic!("mixed rows")
        };
        assert_eq!((lo, &part[..]), (1, &all[vocab..7 * vocab]));
        let top = |r: &[f32]| (0..r.len()).fold(0, |b, i| if r[i] > r[b] { i } else { b });
        let want: Vec<u32> = all.chunks(vocab).map(|r| top(r) as u32).collect();
        assert_eq!(ids, want);
    }
}

/// Qwen4 MoE target and MTP graphs with weights.
fn qwen4_pair(ctx: u64, (ts, ms): (u64, u64)) -> (Graph, Graph, Vec<Tensor>, Vec<Tensor>) {
    let mut c = Config::tiny();
    (c.stack.max_seqs, c.stack.max_context) = (4, ctx);
    c.stack.taps = vec![mtp_tap_layer(&c)];
    let (tg, mg) = (stepper::<Moe>(&c), mtp_stepper::<Moe>(&mtp_config(&c)));
    let (tw, mw) = (weights(&tg, &mut Noise(ts)), weights(&mg, &mut Noise(ms)));
    (tg, mg, tw, mw)
}

/// A host target on `g` with the toy PLE table.
fn ple_target(g: &Graph, w: &[Tensor], ctx: usize) -> tessera_engine::Engine {
    let mut target = open_target(g, w, ctx, &host_settings());
    target.set_ple(PleStore::open(ple_table().1).unwrap());
    target
}

/// One round prefills several prompts, as each would alone.
#[test]
fn qwen4_mtp_packs_prefill() {
    let (tg, mg, tw, mw) = qwen4_pair(32, (51, 53));
    let prompts: [(&[u32], usize); 4] = [
        (&[1, 3, 5, 2, 7], 6),
        (&[4, 2, 6], 6),
        (&[9, 8, 7, 6, 5, 4, 3], 6),
        (&[9], 1),
    ];
    let ask = || {
        let mut rs = asks(&prompts);
        // Only the anchor, which the host samples inside the pack.
        let p = &mut rs[3].sampling;
        (p.temperature, p.top_k, p.seed) = (0.7, 4, Some(3));
        rs
    };
    let run = |pack: usize, each: bool| {
        let mut target = ple_target(&tg, &tw, 32);
        let mut drafter = open_mtp(&mg, &mw, 32, &host_settings());
        let knob = move |k: &str, n: &str| (k, n) == ("spec", "pack_prefill");
        let batch = BatchMtp::new(&mut target, &mut drafter, 2).unwrap();
        let mut batch = batch.with_knobs(move |k, n| knob(k, n).then_some(pack));
        if each {
            return ids_of(&run_each(&mut batch, ask()));
        }
        let mut rxs = Vec::new();
        for r in ask() {
            let (tx, rx) = sink();
            batch.submit(r, tx);
            rxs.push(rx);
        }
        let take = || ids_of(&Vec::from_iter(rxs.iter().map(|r| r.try_iter().collect())));
        assert!(batch.step().unwrap());
        let first = take();
        // With packing off only the oldest prompt starts.
        let started = first.iter().filter(|g| !g.is_empty()).count();
        assert_eq!(started, 1 + 3 * pack, "one round: {first:?}");
        while batch.step().unwrap() {}
        let rest = first.into_iter().zip(take());
        rest.map(|(a, b)| [a, b].concat()).collect::<Vec<_>>()
    };
    let alone = run(1, true);
    assert_eq!(run(1, false), alone);
    assert_eq!(run(0, false), alone);
}

/// Packed chunks under exact reuse restore as a cold prefill.
#[test]
fn qwen4_mtp_packs_reuse() {
    let (tg, mg, tw, mw) = qwen4_pair(48, (61, 67));
    let open_t = || ple_target(&tg, &tw, 48);
    let (mut target, mut drafter) = (open_t(), open_mtp(&mg, &mw, 48, &host_settings()));
    let mut batch = BatchMtp::new(&mut target, &mut drafter, 2)
        .unwrap()
        .with_prefill_chunk(3);
    batch.reuse();
    let firsts = [
        vec![1, 3, 5, 2, 7, 4, 6, 8, 2],
        vec![4, 2, 6, 8, 1, 3, 5, 7],
        vec![9, 8, 7, 6, 5, 4, 3, 2, 1, 6],
    ];
    // Each prompt leaves its first turn one token early.
    let cut = |p: Vec<u32>| [&p[..p.len() - 1], &[5, 9]].concat();
    let seconds = firsts.clone().map(cut);
    for (turn, ps) in [firsts, seconds].into_iter().enumerate() {
        let ps = ps.map(|p| (p, 4));
        // All prompts prefill together, three rows a round.
        let got = run_all(&mut batch, asks(&ps));
        let kept = got.iter().all(|e| kept_count(e) > 0);
        assert!(turn == 0 || kept, "no reuse: {got:?}");
        assert_eq!(ids_of(&got), greedy_answers(&mut open_t(), &ps));
    }
}

/// `spec:draft_mode=1` bypasses MTP drafting on solo and batched paths.
#[test]
fn mtp_draft_mode_off() {
    tessera_speculate_cases::testing::guided::mtp_draft_off();
}

/// Opens a Mistral 5 target and MTP drafter.
fn mistral5_pair(
    seqs: u64,
    ctx: u64,
    seed: u64,
    shape: &str,
) -> impl Fn() -> (tessera_engine::Engine, tessera_engine::MtpDrafter) + use<> {
    use tessera_models::mistral5::{self, Moe};
    let mut c = mistral5::Config::mistral5_small();
    (c.stack.max_seqs, c.stack.max_context) = (seqs, ctx);
    c.stack.taps = vec![mistral5::mtp_tap_layer(&c)];
    let tg = mistral5::stepper::<Moe>(&c);
    let mg = mistral5::mtp_stepper::<Moe>(&mistral5::mtp_config(&c));
    let (tw, mw) = (
        weights(&tg, &mut Noise(seed)),
        weights(&mg, &mut Noise(seed + 17)),
    );
    let mut recipe = tessera_engine::Recipe::default();
    if !shape.is_empty() {
        recipe.shape.parse(shape).unwrap();
    }
    move || {
        let hs = host_settings();
        let t = tessera_engine::testing::open_engine(&tg, &tw, ctx as usize, &recipe, &hs);
        let d = open_mtp(&mg, &mw, ctx as usize, &hs);
        (t, d)
    }
}

/// Fresh unmarked MTP answer for `prompt`.
fn fresh_mtp(
    open: &impl Fn() -> (tessera_engine::Engine, tessera_engine::MtpDrafter),
    prompt: &[u32],
    max: usize,
) -> Vec<u32> {
    let (mut t, mut d) = open();
    let mut b = BatchMtp::new(&mut t, &mut d, 2).unwrap();
    collect_ids(&run_all(&mut b, vec![req(prompt, max)]).remove(0))
}

/// Mistral 5 MTP saves and restores cross-slot prefixes and tails.
#[test]
fn mistral5_mtp_prefix_marks() {
    let open = mistral5_pair(3, 32, 43, "marks:grain=4");
    let head: Vec<u32> = (0..8).map(|i| (i * 7 + 3) % 50 + 1).collect();
    let ask = |tail: [u32; 3]| [&head[..], &tail[..]].concat();
    let (mut t, mut d) = open();
    let mut b = BatchMtp::new(&mut t, &mut d, 2).unwrap();
    assert!(b.reuse() && b.mark_prefixes(1 << 30));
    let _ = run_all(&mut b, vec![req(&ask([4, 9, 2]), 4)]);
    let (tx, rx) = sink();
    b.submit(req(&ask([5, 1, 7]), 4), tx);
    // Second answer still decodes while the third restores the mark.
    while !rx.try_iter().any(|e| matches!(e, Event::Token(_))) {
        assert!(b.step().unwrap());
    }
    let third = ask([8, 3, 6]);
    let ev = run_all(&mut b, vec![req(&third, 4)]).remove(0);
    assert_eq!(kept_count(&ev), 7);
    assert_eq!(collect_ids(&ev), fresh_mtp(&open, &third, 4));
    let short = [&head[..4], &[40, 41, 42][..]].concat();
    let ev = run_all(&mut b, vec![req(&short, 4)]).remove(0);
    assert_eq!(kept_count(&ev), 3);
    assert_eq!(collect_ids(&ev), fresh_mtp(&open, &short, 4));
    // Tight budget restores a mark before saving its displaced tail.
    let solo = mistral5_pair(1, 32, 61, "");
    let talk = |k: u32| -> Vec<u32> { (0..8).map(|i| (i * 5 + k * 11) % 50 + 1).collect() };
    let room = {
        let (mut t, mut d) = solo();
        let mut b = BatchMtp::new(&mut t, &mut d, 2).unwrap();
        assert!(b.reuse() && b.mark_prefixes(1 << 30));
        let _ = run_all(&mut b, vec![req(&talk(0), 4)]);
        let _ = run_all(&mut b, vec![req(&talk(1), 4)]);
        b.marks_held()
    };
    assert!(room > 0);
    let (mut t, mut d) = solo();
    let mut b = BatchMtp::new(&mut t, &mut d, 2).unwrap();
    assert!(b.reuse() && b.mark_prefixes(room));
    let first = collect_ids(&run_all(&mut b, vec![req(&talk(0), 4)]).remove(0));
    let _ = run_all(&mut b, vec![req(&talk(1), 4)]);
    let more = [&talk(0)[..], &first[..], &[9]].concat();
    let ev = run_all(&mut b, vec![req(&more, 4)]).remove(0);
    assert_eq!(kept_count(&ev), 8 + first.len() - 1);
    assert_eq!(collect_ids(&ev), fresh_mtp(&solo, &more, 4));
    assert_eq!(b.marks_held(), room);
}

/// Qwen 3.5 MTP covers simultaneous eviction, max_tokens=1, images and rejection.
#[test]
fn qwen35_mtp_marks_edges() {
    use tessera_engine::qwen35;
    let open = |seqs: u64, shape: &str| {
        let mut c = qwen35::small();
        (c.stack.max_seqs, c.stack.max_context) = (seqs, 32);
        c.stack.taps = vec![qwen35::mtp_tap_layer(&c)];
        let tg = qwen35::stepper(&c);
        let mg = qwen35::mtp_stepper(&qwen35::mtp_config(&c));
        let (mut tw, mut mw) = (weights(&tg, &mut Noise(71)), weights(&mg, &mut Noise(79)));
        zero_last(&mut tw);
        zero_last(&mut mw);
        let mut recipe = tessera_engine::Recipe::default();
        if !shape.is_empty() {
            recipe.shape.parse(shape).unwrap();
        }
        move || {
            let hs = host_settings();
            let t = tessera_engine::testing::open_engine(&tg, &tw, 32, &recipe, &hs);
            let d = open_mtp(&mg, &mw, 32, &hs);
            (t, d)
        }
    };
    let talk = |k: u32| -> Vec<u32> { (0..8).map(|i| (i * 5 + k * 11) % 24 + 1).collect() };
    // Two simultaneous misses evict both slots without dropping either tail.
    let p2 = open(2, "");
    let (mut t, mut d) = p2();
    let mut b = BatchMtp::new(&mut t, &mut d, 2).unwrap();
    assert!(b.reuse() && b.mark_prefixes(1 << 30));
    let f0 = collect_ids(&run_all(&mut b, vec![req(&talk(0), 3)]).remove(0));
    let f1 = collect_ids(&run_all(&mut b, vec![req(&talk(1), 3)]).remove(0));
    let _ = run_all(&mut b, vec![req(&talk(2), 3), req(&talk(3), 3)]);
    for (k, first) in [(0u32, &f0), (1, &f1)] {
        let more = [&talk(k)[..], &first[..], &[9]].concat();
        let ev = run_all(&mut b, vec![req(&more, 3)]).remove(0);
        assert_eq!(kept_count(&ev), 8 + first.len() - 1);
        assert_eq!(collect_ids(&ev), fresh_mtp(&p2, &more, 3));
    }
    // Prompt-end boundary saves even when max_tokens == 1.
    let p_end = open(2, "marks:grain=8");
    let head: Vec<u32> = (0..8).map(|i| (i * 3 + 5) % 24 + 1).collect();
    let longer = [&head[..], &[1]].concat();
    let held = |most| {
        let (mut t, mut d) = p_end();
        let mut b = BatchMtp::new(&mut t, &mut d, 2).unwrap();
        assert!(b.reuse() && b.mark_prefixes(1 << 30));
        let _ = run_all(&mut b, vec![req(&longer, 1)]);
        let _ = run_all(&mut b, vec![req(&head, most)]);
        b.marks_held()
    };
    let (h1, h3) = (held(1), held(3));
    assert!(h1 > 0 && h1 == h3, "h1={h1} h3={h3}");
    // Image prompt marks stop before the first visual span.
    let p_vis = open(1, "marks:grain=4");
    let hidden = qwen35::small().stack.hidden as usize;
    let img = || tessera_engine::testing::image(4, [1, 2], vec![0.1; 2 * hidden]);
    let ask = |tail: [u32; 3]| [&head[..], &tail[..]].concat();
    let (mut t, mut d) = p_vis();
    let mut b = BatchMtp::new(&mut t, &mut d, 2).unwrap();
    assert!(b.reuse() && b.mark_prefixes(1 << 30));
    for tail in [[4, 9, 2], [5, 1, 7]] {
        let mut r = req(&ask(tail), 3);
        r.visual = Some(img());
        assert!(!collect_ids(&run_all(&mut b, vec![r]).remove(0)).is_empty());
    }
    let text = ask([8, 3, 6]);
    let ev = run_all(&mut b, vec![req(&text, 3)]).remove(0);
    assert_eq!(kept_count(&ev), 3);
    assert_eq!(collect_ids(&ev), fresh_mtp(&p_vis, &text, 3));
    // Non-stateful MLA target refuses prefix marks cleanly.
    let (g, m, tw, mw) = toy80((101, 103));
    let hs = host_settings();
    let (mut t, mut d) = (open_target(&g, &tw, 16, &hs), open_mtp(&m, &mw, 16, &hs));
    let mut b = BatchMtp::new(&mut t, &mut d, 2).unwrap();
    b.reuse();
    assert!(!b.mark_prefixes(1 << 20));
}

/// One-slot sampled MTP matches plain, by launch.
#[test]
fn solo_sampled_launches() {
    tessera_speculate_cases::testing::solo_sampled_launches();
}

/// `spec:exact_sampled` off keeps the answers from before it.
#[test]
fn knob_off_answers() {
    tessera_speculate_cases::testing::knob_off_answers();
}
