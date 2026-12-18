//! BatchMtp preemption and tiered SSD KV restore tests.

mod common;

use common::{
    asks, collect_ids, gen_events, gen_ids, greedy_answers, host_settings, ids_of, kept_count,
    mla_cfg, open_drafter, open_engine, open_mtp_on, open_mtp_pair, open_target, req, run_all,
    run_each, sink, ssd_stores, target_spec, tight_paged,
};
use tessera_engine::kv::KvConfig;
use tessera_engine::{
    Event, Penalties, Prefix, Recipe, Request, Sampling, Settings, Steps, VisualPrompt, VisualSpan,
};
use tessera_graph::{Bf16, Graph};
use tessera_models::dflash;
use tessera_models::{mla, mtp};
use tessera_speculate::{BatchMtp, CostModel, DualSelector, SpecLen};
use tessera_testkit::{Noise, weights};

/// `len` ids from `i * mul + add`, modulo 16.
fn ramp(len: usize, mul: u32, add: u32) -> Vec<u32> {
    (0..len as u32).map(|i| (i * mul + add) % 16).collect()
}

/// Two short prompts and one of `p2_len` ids.
fn preempt_prompts(page: usize, p2_len: usize, lens: [usize; 3]) -> [(Vec<u32>, usize); 3] {
    [
        (ramp(page - 2, 3, 1), lens[0]),
        (ramp(page - 2, 5, 2), lens[1]),
        (ramp(p2_len, 7, 4), lens[2]),
    ]
}

/// Masked indexed MLA target and MTP graphs.
fn masked_pair(ctx: usize, slots: u64) -> (Graph, Graph) {
    let mut t_cfg = mla_cfg(true, 16);
    t_cfg.stack.steps = Steps::Masked;
    (t_cfg.stack.max_seqs, t_cfg.stack.max_context) = (slots, ctx as u64);
    let m_cfg = mtp::config(&t_cfg, true);
    (
        mla::stepper::<mla::Moe>(&t_cfg),
        mtp::stepper::<mla::Moe>(&m_cfg),
    )
}

fn run_and_check(
    batch: &mut BatchMtp<'_>,
    prompts: &[(Vec<u32>, usize)],
    expected: &[Vec<u32>],
    tag: &str,
) {
    assert_eq!(ids_of(&run_all(batch, asks(prompts))), expected, "{tag}");
}

#[test]
fn batch_mtp_preempts() {
    // Pool holds two pages, smaller than two active runs.
    let (paged, page, ctx) = tight_paged(2, 3);
    let (t_graph, m_graph) = masked_pair(ctx, 3);
    let t_weights = weights(&t_graph, &mut Noise(211));
    let m_weights = weights(&m_graph, &mut Noise(223));
    let settings = host_settings();
    let mut baseline = open_target(&t_graph, &t_weights, ctx, &settings);

    // Two prompts admit at headroom=0 then preempt during decode.
    let prompts = preempt_prompts(page, page + 2, [10, 10, 8]);
    let expected = greedy_answers(&mut baseline, &prompts);

    for headroom in [0usize, 2048] {
        let mut target = open_engine(&t_graph, &t_weights, ctx, &paged, &settings);
        let mut drafter = open_mtp_on(&m_graph, &m_weights, ctx, (&paged, &settings));
        let mut batch = BatchMtp::new(&mut target, &mut drafter, 2)
            .unwrap()
            .with_prefill_chunk(page / 2 + 1)
            .with_admit_headroom(headroom);
        batch.reuse();
        let tag = format!("headroom={headroom}");
        run_and_check(&mut batch, &prompts, &expected, &tag);
        if headroom == 0 {
            let (mut sp, mut pen) = (Sampling::default(), Penalties::default());
            (sp.temperature, sp.top_p, sp.top_k, sp.seed, pen.presence) =
                (0.7, 0.95, 8, Some(7), 3.0);
            let p = &prompts[0].0;
            let mk = || {
                let mut r0 = req(p, 14);
                r0.guide = Some(Box::new(Prefix(vec![1; 10])));
                let mut r1 = req(&prompts[1].0, 10);
                (r1.guide, r1.sampling, r1.logprobs) = (pen.guide(&prompts[1].0), sp, Some(2));
                vec![r0, r1, req(p, 8)]
            };
            let wants: Vec<_> = mk()
                .into_iter()
                .map(|r| gen_events(&mut baseline, r))
                .collect();
            let k = |e: &Event| !matches!(e, Event::Kept(_) | Event::Spec { .. });
            for (got, w) in run_all(&mut batch, mk()).into_iter().zip(wants) {
                let g: Vec<_> = got.into_iter().filter(k).collect();
                assert_eq!(
                    (collect_ids(&g), g.len(), g.last()),
                    (collect_ids(&w), w.len(), w.last())
                );
            }
            // Prompt logprobs survives mid-prompt preemption without duplicates.
            let p1 = &prompts[1].0;
            let rows: Vec<_> = p1
                .iter()
                .enumerate()
                .map(|(i, &token)| tessera_engine::Row {
                    slot: 0,
                    token,
                    position: i as u32,
                })
                .collect();
            let picks: Vec<u32> = (0..p1.len() as u32).collect();
            let (logits, v) = baseline.logits_for(&rows, &picks).unwrap();
            let want_lp: Vec<f32> = (0..p1.len() - 1)
                .map(|i| {
                    tessera_engine_hooks::sample::top_logprobs(
                        &logits[i * v..(i + 1) * v],
                        p1[i + 1],
                        1,
                    )
                    .0
                })
                .collect();
            let mut r1 = req(p1, 10);
            r1.prompt_logprobs = Some(1);
            let got = run_all(&mut batch, vec![req(&prompts[0].0, 10), r1]);
            assert_eq!(
                (collect_ids(&got[0]), collect_ids(&got[1])),
                (expected[0].clone(), expected[1].clone())
            );
            let plps: Vec<_> = got[1]
                .iter()
                .filter_map(|e| match e {
                    Event::PromptLogprobs(v) => Some(v.as_slice()),
                    _ => None,
                })
                .flatten()
                .collect();
            assert_eq!(plps.len(), want_lp.len());
            for (g, &w) in plps.iter().zip(&want_lp) {
                assert!((g.logprob - w).abs() < 1e-4, "got {} want {w}", g.logprob);
            }
        }
    }
}

#[test]
fn batch_mtp_ssd_restore() {
    let (paged, page, ctx) = tight_paged(3, 3);
    let (t_graph, m_graph) = common::ssd_pair(ctx);
    let settings = host_settings();
    let (_tmp, t_kv, m_kv) = ssd_stores("mtp-ssd");
    let t_weights = weights(&t_graph, &mut Noise(227));
    let mut baseline = open_target(&t_graph, &t_weights, ctx, &settings);

    // A spills, B evicts RAM, A2 restores, A_diff0 misses.
    let (a, b) = common::spill_prompts(page);
    let mut a2 = a.clone();
    a2.extend_from_slice(&[9, 13, 17]);
    let mut a_diff0 = a2.clone();
    a_diff0[0] = (a_diff0[0] + 7) % 64;
    let prompts = [(a, 4usize), (b, 4), (a2, 6), (a_diff0, 6)];
    let expected = greedy_answers(&mut baseline, &prompts);

    run_tp_preempt(
        (t_graph, m_graph, ctx, page + 3),
        (&paged, &settings),
        (227, 229),
        (Some((&t_kv, &m_kv)), true),
        None,
        |batch| {
            let got = run_each(batch, asks(&prompts));
            assert_eq!(ids_of(&got), expected);
            let kepts: Vec<_> = got.iter().map(|evs| kept_count(evs)).collect();
            assert_eq!(kepts[0], 0);
            assert_eq!(kepts[1], 0);
            assert_eq!(
                kepts[2],
                page * 2,
                "expected SSD KV restore of 2 full pages after RAM eviction"
            );
            assert_eq!(
                kepts[3], 0,
                "distinct token 0 must not restore companion or target pages"
            );
        },
    );
}

/// Runs `run_lead` on rank 0 as rank 1 follows.
fn run_tp_preempt(
    (tg, mg, ctx, chunk): (Graph, Graph, usize, usize),
    (paged, settings): (&Recipe, &Settings),
    seeds: (u64, u64),
    (lead_kv, shared): (Option<(&KvConfig, &KvConfig)>, bool),
    headroom: Option<usize>,
    run_lead: impl FnOnce(&mut BatchMtp<'_>),
) {
    let [[s0, s1], [c0, c1]] = common::loopback_links();
    let (tg_f, mg_f, r_f, s_f) = (tg.clone(), mg.clone(), paged.clone(), settings.clone());
    let follow_kv = lead_kv
        .filter(|_| shared)
        .map(|(t, m)| (t.clone(), m.clone()));
    fn setup(b: BatchMtp<'_>, chunk: usize, headroom: Option<usize>) -> BatchMtp<'_> {
        let mut b = b.with_prefill_chunk(chunk);
        if let Some(rows) = headroom {
            b = b.with_admit_headroom(rows);
        }
        b.reuse();
        b
    }
    let follower = std::thread::spawn(move || {
        let kv = follow_kv.as_ref().map(|(t, m)| (t, m));
        let links = (Box::new(s1) as _, Box::new(c1) as _);
        let (mut te, mut dr) = open_mtp_pair((tg_f, mg_f, ctx), (&r_f, &s_f), seeds, kv, links);
        setup(BatchMtp::new(&mut te, &mut dr, 2).unwrap(), chunk, headroom)
            .follow()
            .unwrap();
    });
    let links = (Box::new(s0) as _, Box::new(c0) as _);
    let (mut target, mut drafter) =
        open_mtp_pair((tg, mg, ctx), (paged, settings), seeds, lead_kv, links);
    let mut batch = setup(
        BatchMtp::new(&mut target, &mut drafter, 2).unwrap(),
        chunk,
        headroom,
    );
    run_lead(&mut batch);
    drop(batch);
    target.dismiss().unwrap();
    follower.join().unwrap();
}

#[test]
fn tp_asym_store_preempt() {
    let (paged, page, ctx) = tight_paged(2, 3);
    let (t_graph, m_graph) = masked_pair(ctx, 3);
    let settings = host_settings();
    let (_tmp, t_kv, m_kv) = ssd_stores("mtp-tp-asym");

    let t_weights = weights(&t_graph, &mut Noise(233));
    let mut baseline = open_target(&t_graph, &t_weights, ctx, &settings);
    let prompts = preempt_prompts(page, page + 2, [10, 10, 8]);
    let expected = greedy_answers(&mut baseline, &prompts);

    // Follower has no store while lead uses SSD.
    run_tp_preempt(
        (t_graph, m_graph, ctx, page / 2 + 1),
        (&paged, &settings),
        (233, 239),
        (Some((&t_kv, &m_kv)), false),
        Some(0),
        |batch| run_and_check(batch, &prompts, &expected, "tp asym preempt"),
    );
}

type Check = fn(&mut BatchMtp<'_>, &[(Vec<u32>, usize)], &[Vec<u32>], &str);

/// Steps `prompts` and checks drafts in rounds with two answers.
fn step_shared(
    batch: &mut BatchMtp<'_>,
    prompts: &[(Vec<u32>, usize)],
    expected: &[Vec<u32>],
    tag: &str,
) {
    let rxs = submit_all(batch, asks(prompts));
    let mut got = vec![Vec::new(); rxs.len()];
    while batch.step().unwrap() {
        let (mut writers, mut drafted) = (0, 0);
        for (rx, out) in rxs.iter().zip(&mut got) {
            let mut wrote = false;
            for e in rx.try_iter() {
                match e {
                    Event::Spec { drafted: n, .. } => drafted = drafted.max(n),
                    Event::Token(_) => wrote = true,
                    _ => {}
                }
                out.push(e);
            }
            writers += usize::from(wrote);
        }
        // A shared round drafts at most the MTP depth.
        assert!(
            writers < 2 || drafted <= 2,
            "{tag}: shared round drafted {drafted}"
        );
    }
    assert_eq!(ids_of(&got), expected, "{tag}");
}

fn run_dual_preempt(
    d_seqs: u64,
    ctx_pages: usize,
    window: Option<u64>,
    (p2_len, lens): (usize, [usize; 3]),
    tag: &str,
    check: Check,
) -> (u64, usize) {
    let (paged, page, ctx) = tight_paged(2, ctx_pages);
    let settings = host_settings();
    let prompts = preempt_prompts(page, p2_len, lens);
    let mut t_cfg = mla_cfg(false, 16);
    (t_cfg.stack.max_seqs, t_cfg.stack.max_context) = (3, ctx as u64);
    let spec = target_spec(
        t_cfg.stack.vocab,
        t_cfg.stack.hidden,
        t_cfg.stack.layers,
        false,
    );
    let mut d_cfg = dflash::Config::toy(&spec, 4, 0, d_seqs, ctx as u64);
    d_cfg.sliding_window = window;
    t_cfg.stack.taps = d_cfg
        .tap_layers()
        .into_iter()
        .chain([mtp::tap_layer(&t_cfg)])
        .collect();
    let t_graph = mla::stepper::<mla::Moe>(&t_cfg);
    let d_graph = dflash::stepper::<()>(&d_cfg);
    let m_graph = mtp::stepper::<mla::Moe>(&mtp::config(&t_cfg, false));
    let t_w = weights(&t_graph, &mut Noise(241));
    let d_w = weights(&d_graph, &mut Noise(251));
    let m_w = weights(&m_graph, &mut Noise(257));
    let mut baseline = open_target(&t_graph, &t_w, ctx, &settings);
    let expected = greedy_answers(&mut baseline, &prompts);

    let mut target = open_engine(&t_graph, &t_w, ctx, &paged, &settings);
    let mut dflash_dr = open_drafter(&d_graph, &d_w, ctx, 4, 0, &settings);
    let mut mtp_dr = open_mtp_on(&m_graph, &m_w, ctx, (&paged, &settings));
    let sel = DualSelector::new(
        SpecLen::adaptive(3, CostModel::dual_dflash()),
        SpecLen::adaptive(2, CostModel::dual_mtp()).with_mtp_seeds(),
    );
    let mut batch = BatchMtp::new_dual(&mut target, &mut dflash_dr, &mut mtp_dr, 2, sel)
        .unwrap()
        .with_prefill_chunk(page / 2 + 1)
        .with_admit_headroom(0);
    batch.reuse();
    check(&mut batch, &prompts, &expected, tag);
    dflash_dr.tap_stats()
}

type DualRow = (u64, usize, Option<u64>, (usize, [usize; 3]), Check);

/// Dual preemption resumes beside solo and in a window.
#[test]
fn dual_preempt() {
    let (_, page, _) = tight_paged(2, 3);
    let (two, beside) = ((page + 2, [10, 10, 8]), (page + 2, [20, 6, 8]));
    let slide = ((tight_paged(2, 4).1 * 2 - 2).max(28), [8, 8, 6]);
    let rows: [DualRow; 4] = [
        (1, 3, None, two, run_and_check),
        (3, 3, None, two, run_and_check),
        (1, 3, None, beside, step_shared),
        (3, 4, Some(6), slide, run_and_check),
    ];
    for (i, (d_seqs, pages, window, lens, check)) in rows.into_iter().enumerate() {
        let tag = format!("dual row {i}");
        let (tap_rows, max_tap_end) = run_dual_preempt(d_seqs, pages, window, lens, &tag, check);
        assert!(
            window.is_none() || (max_tap_end <= 6 + 8 && tap_rows <= 18 + 22),
            "{tag}: resume must keep the window, got taps={tap_rows} max_tap_end={max_tap_end}"
        );
    }
}

fn visual_fixture() -> (Recipe, usize, usize, Graph, Graph, Vec<u32>, VisualPrompt) {
    let (paged, page, ctx) = tight_paged(2, 3);
    let mut t_cfg = mla_cfg(true, 16);
    (t_cfg.stack.max_seqs, t_cfg.stack.max_context) = (2, ctx as u64);
    t_cfg.multimodal = true;
    let hidden = t_cfg.stack.hidden as usize;
    let t_graph = mla::stepper::<mla::Moe>(&t_cfg);
    let m_graph = mtp::stepper::<mla::Moe>(&mtp::config(&t_cfg, true));
    let p_vis = ramp(page - 2, 3, 1);
    let emb: Vec<f32> = (0..2 * hidden)
        .map(|i| f32::from(Bf16::from(((i % 13) as f32 - 6.0) * 0.1)))
        .collect();
    let vis = VisualPrompt {
        spans: vec![VisualSpan {
            pos: 2,
            len: 2,
            embed_off: 0,
            grid_h: 1,
            grid_w: 2,
            row_stride: 2,
        }],
        embeddings: emb,
        hidden,
    };
    (paged, page, ctx, t_graph, m_graph, p_vis, vis)
}

/// An 8-token request for `p` with the image `vis`.
fn vis_req(p: &[u32], vis: &VisualPrompt) -> Request {
    let mut r = req(p, 8);
    r.visual = Some(vis.clone());
    r
}

/// Settings, then target-only answers for the image and `next`.
fn vis_wants(
    t_graph: &Graph,
    ctx: usize,
    (p_vis, vis): (&[u32], &VisualPrompt),
    next: &[u32],
) -> (Settings, Vec<u32>, Vec<u32>) {
    let t_w = weights(t_graph, &mut Noise(263));
    let settings = host_settings();
    let mut baseline = open_target(t_graph, &t_w, ctx, &settings);
    let want_vis = gen_ids(&mut baseline, vis_req(p_vis, vis));
    let want_next = gen_ids(&mut baseline, req(next, 8));
    (settings, want_vis, want_next)
}

#[test]
fn visual_skip_preempt() {
    let (paged, page, ctx, t_graph, m_graph, p_vis, vis) = visual_fixture();
    let p_txt = ramp(page - 2, 5, 2);
    let (settings, want_vis, want_txt) = vis_wants(&t_graph, ctx, (&p_vis, &vis), &p_txt);
    let mk_vis = || vis_req(&p_vis, &vis);

    run_tp_preempt(
        (t_graph, m_graph, ctx, page / 2 + 1),
        (&paged, &settings),
        (263, 269),
        (None, false),
        Some(0),
        |batch| {
            let got = ids_of(&run_all(batch, vec![mk_vis(), req(&p_txt, 8)]));
            assert_eq!(got, [want_vis, want_txt]);
        },
    );
}

fn count_kv_files(dir: &std::path::Path) -> usize {
    let mut n = 0;
    for p in std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
    {
        n += match p.is_dir() {
            true => count_kv_files(&p),
            false => usize::from(p.extension().is_some_and(|e| e == "kv")),
        };
    }
    n
}

#[test]
fn two_visual_preempt() {
    let (paged, page, ctx, t_graph, m_graph, p_vis, vis) = visual_fixture();
    let (settings, want_vis, want_txt_same) = vis_wants(&t_graph, ctx, (&p_vis, &vis), &p_vis);
    let mk_vis = || vis_req(&p_vis, &vis);
    let (tmp, tk, mk) = ssd_stores("mtp-two-vis");

    run_tp_preempt(
        (t_graph, m_graph, ctx, page / 2 + 1),
        (&paged, &settings),
        (263, 269),
        (Some((&tk, &mk)), false),
        Some(0),
        |batch| {
            let got = ids_of(&run_all(batch, vec![mk_vis(), mk_vis()]));
            assert_eq!(got, [want_vis.clone(), want_vis]);
            // Neither target nor MTP companion may spill visual-derived pages.
            assert_eq!(count_kv_files(&tmp.join("target")), 0);
            assert_eq!(count_kv_files(&tmp.join("mtp")), 0);
            // A later text prompt with the same prefix stays clean.
            let got = ids_of(&run_all(batch, vec![req(&p_vis, 8)]));
            assert_eq!(got, [want_txt_same]);
        },
    );
}

#[test]
fn mtp_headless_spill() {
    let (paged, page, ctx) = tight_paged(3, 3);
    let mut t_cfg = mla_cfg(true, 128);
    (t_cfg.stack.max_seqs, t_cfg.stack.max_context) = (3, ctx as u64);
    let t_graph = mla::stepper::<mla::Moe>(&t_cfg);
    let m_graph = mtp::headless_stepper::<mla::Moe>(&mtp::config(&t_cfg, true));
    let settings = host_settings();
    let t_w = weights(&t_graph, &mut Noise(271));
    let m_w = weights(&m_graph, &mut Noise(277));
    let mut baseline = open_target(&t_graph, &t_w, ctx, &settings);

    // Shared sub-page prefixes force COW copies after headless unembed.
    let make = |salt: u32| -> Vec<u32> {
        let mut v = vec![7, 11, 13];
        v.extend((0..(page - 1) as u32).map(|i| (i * salt + 19 + salt) % 120));
        v
    };
    let (p0, p1, p2) = (make(3), make(5), make(7));
    let evict: Vec<u32> = (0..(page * 2 + 2) as u32)
        .map(|i| (i * 11 + 61) % 120)
        .collect();
    let mut p0_ext = p0.clone();
    p0_ext.extend_from_slice(&[23, 29]);
    let conc = [(p0, 8usize), (p1, 8), (p2, 8)];
    let expected = greedy_answers(&mut baseline, &conc);
    let want_ext = gen_ids(&mut baseline, req(&p0_ext, 6));

    let (tmp, tk, mk) = ssd_stores("headless-preempt");
    let mut target = open_engine(&t_graph, &t_w, ctx, &paged, &settings);
    target.set_kv_store(&tk).unwrap();
    let mut drafter = open_mtp_on(&m_graph, &m_w, ctx, (&paged, &settings));
    drafter.set_kv_store(&mk).unwrap();

    let mut batch = BatchMtp::new(&mut target, &mut drafter, 2)
        .unwrap()
        .with_prefill_chunk(page / 2 + 1)
        .with_admit_headroom(0);
    batch.reuse();
    run_and_check(&mut batch, &conc, &expected, "headless shared preempt");

    let target_files = count_kv_files(&tmp.join("target"));
    let mtp_files = count_kv_files(&tmp.join("mtp"));
    assert!(
        target_files >= 3,
        "expected target SSD spills for all prompts, got {target_files}"
    );
    assert_eq!(
        target_files, mtp_files,
        "target ({target_files}) and MTP ({mtp_files}) SSD page counts must match"
    );

    // Flush RAM, then restore p0_ext from SSD.
    let evs = run_each(&mut batch, vec![req(&evict, 2), req(&p0_ext, 6)]).remove(1);
    assert!(kept_count(&evs) >= page, "expected SSD restore for p0_ext");
    assert_eq!(collect_ids(&evs), want_ext);
}

fn submit_all(
    batch: &mut BatchMtp<'_>,
    reqs: Vec<Request>,
) -> Vec<std::sync::mpsc::Receiver<Event>> {
    let mut rxs = Vec::new();
    for r in reqs {
        let (s, rx) = sink();
        batch.submit(r, s);
        rxs.push(rx);
    }
    rxs
}

#[test]
fn batch_mtp_depth_resume() {
    let (tg, mg) = masked_pair(64, 4);
    let (tw, mw) = (weights(&tg, &mut Noise(211)), weights(&mg, &mut Noise(223)));
    let settings = host_settings();
    let prompts = [0, 1, 2, 3].map(|i| ([i, 3, 6, 9, 12, 15, 2], if i == 0 { 10 } else { 24 }));
    let expected = greedy_answers(&mut open_target(&tg, &tw, 64, &settings), &prompts);
    for (pack, policy) in [(0, 1), (0, 2), (1, 1), (1, 2)] {
        let mut te = open_target(&tg, &tw, 64, &settings);
        let mut dr = common::open_mtp(&mg, &mw, 64, &settings);
        let mut batch = BatchMtp::new(&mut te, &mut dr, 2)
            .unwrap()
            .with_knobs(|k, n| match (k, n) {
                ("spec", "pack_prefill") => Some(pack),
                ("spec", "batch_depth") => Some(policy),
                _ => None,
            });
        let answers = submit_all(&mut batch, asks(&prompts));
        for (n, depth) in [(4, policy - 1), (3, 1)] {
            while batch.active.len() != n {
                assert!(batch.step().unwrap(), "pack={pack} policy={policy} n={n}");
            }
            let last = &batch.active.last().unwrap().seq;
            assert_eq!(last.drafts.len(), depth, "pack={pack} n={n}");
        }
        while batch.step().unwrap() {}
        for (rx, want) in answers.into_iter().zip(&expected) {
            assert_eq!(&collect_ids(&rx.try_iter().collect::<Vec<_>>()), want);
        }
    }
}
