use crate::speculate::TapJob;
use crate::speculate_test::{loaded, spec};
use tessera_engine::Settings;
use tessera_engine_hooks::TapsIn;
use tessera_graph::DimName::{Context, Picks, Rows, Segments, Seqs};
use tessera_graph::Role;
use tessera_interp::Tensor;
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Cache, Device, Slot, Wants};
use tessera_models::dflash;
use tessera_models::{decoder, shared::Swiglu};

fn wave(len: usize, m: usize, bias: f32, scale: f32) -> Vec<f32> {
    (0..len).map(|i| ((i % m) as f32 - bias) * scale).collect()
}

fn open_graph(g: &tessera_graph::Graph, seed: u64, causal: bool) -> crate::Drafter {
    let mut d = loaded(g, 32, 4, seed, &Settings::default());
    d.set_causal(causal);
    d
}

fn batch_eq(r: &mut crate::Drafter, o: &mut crate::Drafter, jobs: &[TapJob<'_>], w: Wants) {
    let rs = r.run_taps_batch(jobs, w).unwrap();
    let os = o.run_taps_batch(jobs, w).unwrap();
    assert_eq!(r.read_draft_coupled(&rs, &[None, None]).unwrap(), o.read_draft_coupled(&os, &[None, None]).unwrap());
}

#[test]
fn ctx_pre_matches_entry0() {
    let mut cfg = dflash::Config::toy(&spec(24, 16, 4, false), 4, 0, 1, 32);
    (cfg.causal, cfg.target_layers) = (true, vec![1, 2]);
    let g = dflash::stepper::<()>(&cfg);
    let d0 = open_graph(&g, 77, true);
    let (tw, wants) = (d0.tap_width(), d0.draft_wants());
    let seed = wave(4 * tw, 13, 6.0, 0.05);
    let mut fcfg = cfg.clone();
    fcfg.sample_from_anchor = true;
    let fg = dflash::stepper::<()>(&fcfg);
    let mut bcfg = cfg.clone();
    let cv = dflash::ConvConfig { taps: 2, group_size: 4 };
    (bcfg.causal, bcfg.conv) = (false, Some(cv));
    let bg = dflash::stepper::<()>(&bcfg);
    assert_eq!(bg.entries.len(), 3);
    let p4 = tessera_graph::Parts::even(4);
    assert!(tessera_models::dflash_shard::shard(&bg, &p4, &|_, _, _, _| true).is_ok());
    let cases = [(&g, true, 4usize, 2usize), (&fg, true, 5, 5), (&fg, true, 5, 1), (&bg, false, 4, 2)];
    for (graph, causal, cap, commit) in cases {
        let (mut r, mut o) = (open_graph(graph, 77, causal), open_graph(graph, 77, causal));
        assert_eq!(o.overlap_rows(), cap);
        let r0 = r.run_taps(0, 3, 4, 0, TapsIn::Host(&seed), wants).unwrap();
        let o0 = o.run_taps(0, 3, 4, 0, TapsIn::Host(&seed), wants).unwrap();
        assert_eq!(r.read_draft(&r0).unwrap(), o.read_draft(&o0).unwrap());
        let blk = wave(cap * tw, 17, 8.0, 0.04);
        let h = TapsIn::Host(&blk[..commit * tw]);
        let r1 = r.run_taps(0, 7, 4 + commit, 4, h, wants).unwrap();
        let pre = [
            Some(Tensor::f32(vec![cap, tw], blk)),
            Some(Tensor::u32(vec![cap], (4..4 + cap as u32).collect())),
            Some(Tensor::u32(vec![cap], vec![0; cap])),
        ];
        let sz = o.ctx_pre_sizes(4 + cap);
        o.core
            .exec_entry(2, &pre, &[], &sz, Wants::NONE, true)
            .unwrap();
        let o1 = o.run_cached_query(0, 7, 4 + commit, wants).unwrap();
        assert_eq!(r.read_draft(&r1).unwrap(), o.read_draft(&o1).unwrap());
    }

    // Intermediate prefill ingestion uses Entry-2 and matches Entry-0 KV.
    let (mut pr, mut po) = (open_graph(&g, 77, true), open_graph(&g, 77, true));
    let chunk = wave(6 * tw, 19, 9.0, 0.04);
    let c_in = TapsIn::Host(&chunk);
    pr.run_taps(0, 5, 6, 0, c_in, wants).unwrap();
    po.ingest_prefill_taps(0, 5, 6, 0, c_in).unwrap();
    assert_eq!(po.last_entry, 2);
    let sh = TapsIn::Host(&seed[..3 * tw]);
    let pr1 = pr.run_taps(0, 9, 9, 6, sh, wants).unwrap();
    let po1 = po.run_taps(0, 9, 9, 6, sh, wants).unwrap();
    assert_eq!(pr.read_draft(&pr1).unwrap(), po.read_draft(&po1).unwrap());

    let mut t_cfg = decoder::Config::toy(1, 32);
    (t_cfg.stack.layers, t_cfg.stack.taps) = (4, vec![1, 2]);
    let tg = decoder::stepper::<(), Swiglu>(&t_cfg);
    let tw = Wants::roles(&tg, 0, &[Role::Tokens, Role::Taps]);
    let ts = [
        (Seqs, 1),
        (Rows, 4),
        (Context, 32),
        (Segments, 1),
        (Picks, 4),
    ];
    let mut cache = Cache::default();
    let (tp, _) = cache
        .wanting(&tg, 0, tw, &ts, &[], &Device::default())
        .unwrap();
    let ti = tg.entries[0]
        .outputs
        .iter()
        .filter(|o| matches!(o.role, Role::Tokens | Role::Taps))
        .position(|o| o.role == Role::Taps)
        .unwrap();
    let sp = tessera_run::slice::tap_split(tp, tp.outputs[ti].slot);
    assert!(sp.is_some_and(|s| s < tp.forward().end));
}

#[test]
fn cached_batch_gumbel_entry1() {
    use tessera_engine_hooks::gumbel::GumbelKey;
    use tessera_engine_hooks::sample::Sampling;
    use tessera_graph::{DType, Port, TensorType};
    use tessera_models::dflash::MarkovConfig;

    let mut cfg = dflash::Config::toy(&spec(64, 32, 2, false), 4, 0, 4, 32);
    (cfg.causal, cfg.sample_from_anchor, cfg.markov_shortlist) = (true, true, 16);
    cfg.markov = Some(MarkovConfig {
        rank: 8,
        confidence: Some(true),
    });
    let g = dflash::stepper::<()>(&cfg);
    let mut dr = open_graph(&g, 77, true);
    // attach_shortlist_gumbel fails verify on main. Wire the Keys port.
    if !dr.gumbel_port {
        dr.core.graph.entries[1].inputs.push(Port {
            role: Role::Keys,
            ty: TensorType::new(vec![Picks.into(), 8u64.into()], DType::U32),
        });
        dr.gumbel_port = true;
    }
    dr.has_shortlist_gumbel = true;
    let mut sc = Sampling::default();
    (sc.temperature, sc.top_p, sc.seed) = (0.9, 0.95, Some(77));
    let key = GumbelKey { sampling: sc, think_phase: None, seed: 77, pos: 5, draft_temp_cap: None };
    let gumbels = [Some(key), Some(key)];
    assert!(dr.device_gumbel_ok(&gumbels));
    let graph = dr.core.graph.clone();
    let host_wants = Wants::roles(&graph, 1, &[Role::Tokens, Role::Taps, Role::Logits]);
    let dev_wants = Wants::roles(&graph, 1, &[Role::Tokens, Role::Taps]);
    assert!(dr.entry_wants_role(1, host_wants, Role::Logits));
    assert!(!dr.entry_wants_role(2, host_wants, Role::Logits));
    let jobs = [(0u32, 3u32, 6usize), (2, 5, 7)];
    let params = |dr: &mut crate::Drafter, wants: Wants| -> Vec<u32> {
        let outs = dr.run_cached_batch_coupled(&jobs, &gumbels, wants).unwrap();
        assert!(!outs.is_empty());
        let slot = *dr.core.runner.plan().inputs.last().unwrap();
        dr.core.runner.ids(slot).unwrap()
    };
    let (host, dev) = (params(&mut dr, host_wants), params(&mut dr, dev_wants));
    assert!(host.len() == 16 && host.iter().all(|&v| v == 0));
    assert!(dev.len() == 16 && dev.iter().any(|&v| v != 0));
}

#[test]
fn ctx_pre_batch_parity() {
    let mut cfg = dflash::Config::toy(&spec(24, 16, 4, false), 4, 0, 4, 32);
    (cfg.causal, cfg.target_layers) = (true, vec![1, 2]);
    let g = dflash::stepper::<()>(&cfg);
    let (mut r, mut o) = (open_graph(&g, 91, true), open_graph(&g, 91, true));
    let (tw, w) = (r.tap_width(), r.draft_wants());
    let (s0, s1) = (wave(4 * tw, 13, 6.0, 0.05), wave(4 * tw, 11, 5.0, 0.06));
    let j = |slot, anchor, start, ctx_pos, t| TapJob {
        slot,
        anchor,
        start,
        ctx_pos,
        taps: TapsIn::Host(t),
        gumbel: None,
    };
    batch_eq(&mut r, &mut o, &[j(0, 3, 4, 0, &s0), j(2, 5, 4, 0, &s1)], w);
    // Slot 0 accepts 2, slot 2 accepts 3.
    let (b0, b1) = (wave(4 * tw, 17, 8.0, 0.04), wave(4 * tw, 19, 9.0, 0.03));
    let next = [j(0, 7, 6, 4, &b0[..2 * tw]), j(2, 11, 7, 4, &b1[..3 * tw])];
    let r1 = r.run_taps_batch(&next, w).unwrap();
    let cat = [b0.as_slice(), b1.as_slice()].concat();
    let pre = [
        Some(Tensor::f32(vec![8, tw], cat)),
        Some(Tensor::u32(vec![8], vec![4, 5, 6, 7, 4, 5, 6, 7])),
        Some(Tensor::u32(vec![8], vec![0, 0, 0, 0, 2, 2, 2, 2])),
    ];
    let sz = o.ctx_pre_sizes_rows(8, 11);
    o.core.exec_entry(2, &pre, &[], &sz, Wants::NONE, true).unwrap();
    let o1 = o.run_cached_query_batch(&[(0, 7, 6), (2, 11, 7)], w).unwrap();
    let gk = [None, None];
    assert_eq!(r.read_draft_coupled(&r1, &gk).unwrap(), o.read_draft_coupled(&o1, &gk).unwrap());
    // Width mismatch declines overlap and falls back cleanly.
    for (form, elem) in [(F32_FORM, 2usize), (BF16_FORM, 4usize)] {
        let mut s = Slot::floats(0, 8 * tw);
        s.form = form;
        o.arm_tap_slot(s, 8, 8);
        o.queue_ctx_pre(0x1000, elem).unwrap();
        assert!(!o.take_overlap_launched());
    }
    let fb = [j(0, 9, 8, 6, &s0[..2 * tw]), j(2, 12, 9, 7, &s1[..2 * tw])];
    batch_eq(&mut r, &mut o, &fb, w);
}

