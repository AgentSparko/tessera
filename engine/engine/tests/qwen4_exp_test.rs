//! End-to-end parity between qwen4_exp forward and ragged stepper.

use std::collections::{BTreeMap, BTreeSet};

use tessera_engine::Stack;
use tessera_engine::p2p::sum_plan;
use tessera_engine::qwen4_exp::{
    self, Config, DenseMlp, Index, Moe, Ple, RotatedMoe, program, stepper, stepper_host_embed,
};
use tessera_engine::testing::{
    answer, argmax_rows, batch_events, collect_ids, float_weights, host_settings, image, kept_k,
    open_target, ple_table, req, row,
};
use tessera_engine::{Batch, Engine, Event, Fair, PleConfig, PleStore, Request, Row, Tensor};
use tessera_gpukit::backend::Backend as Gpu;
use tessera_graph::DimName::{Context, Picks, Rows, Segments, Seqs};
use tessera_graph::{DType, DimName, Graph, MoeShard, Parts, shard_mode};
use tessera_lower::form::{BF16_FORM, F32_FORM, named};
use tessera_lower::kernels::AllReduce;
use tessera_lower::{Cluster, Compute, Device, Pins, Platform, Recipe, ZoneKind, lower};
use tessera_rules as _;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, max_abs_diff, weights};

fn push_rows(out: &mut Vec<Row>, slot: u32, seq: &[u32], range: std::ops::Range<usize>) {
    for (t, &token) in seq[range.clone()].iter().enumerate() {
        out.push(row(slot, token, (range.start + t) as u32));
    }
}

fn check_chunked(engine: &mut Engine, [seq0, seq1]: [&[u32]; 2], logits: &[f32], vocab: usize) {
    let ctx = seq0.len();
    let want = argmax_rows(logits, vocab);
    let mut chunk1 = Vec::new();
    push_rows(&mut chunk1, 0, seq0, 0..5);
    push_rows(&mut chunk1, 1, seq1, 0..3);
    let want1 = [&want[..5], &want[ctx..ctx + 3]].concat();
    assert_eq!(engine.step(&chunk1).unwrap(), want1, "chunk1");
    let mut chunk2 = Vec::new();
    push_rows(&mut chunk2, 0, seq0, 5..9);
    push_rows(&mut chunk2, 1, seq1, 3..ctx);
    let want2 = [&want[5..9], &want[ctx + 3..]].concat();
    assert_eq!(engine.step(&chunk2).unwrap(), want2, "chunk2");
    for (t, &token) in seq0.iter().enumerate().skip(9) {
        let got = engine.step(&[row(0, token, t as u32)]).unwrap();
        assert_eq!(got[0], want[t], "slot 0 decode pos {t}");
    }
    let mut reset_rows = Vec::new();
    push_rows(&mut reset_rows, 0, seq0, 0..ctx);
    let got_reset = engine.last(&reset_rows).unwrap();
    assert_eq!(got_reset[0], want[ctx - 1], "slot 0 reset parity");
}

fn check_moe_parity(c: &Config, ple_cfg: PleConfig) -> Vec<f32> {
    let fwd = program::<Moe>(c);
    let step = stepper::<Moe>(c);
    let w = weights(&fwd, &mut Noise(7));
    let seq0 = [1u32, 3, 5, 2, 7, 4, 9, 6, 15, 2, 8];
    let seq1 = [4u32, 0, 11, 13, 2, 1, 6, 3, 5, 7, 10];
    let ctx = seq0.len();
    let ple_width = ple_cfg.embed_dim();
    let mut ref_ple = PleStore::open(ple_cfg.clone()).unwrap();
    let mut all_rows = Vec::new();
    for (s, seq) in [seq0, seq1].iter().enumerate() {
        push_rows(&mut all_rows, s as u32, seq, 0..ctx);
    }
    let ple_flat = ref_ple.fill(&all_rows, all_rows.len()).unwrap();
    let ple_fwd = Tensor::f32(vec![2, ctx, ple_width], ple_flat.floats().unwrap().to_vec());
    let toks = [seq0, seq1].concat();
    let pos: Vec<u32> = (0..2).flat_map(|_| 0..ctx as u32).collect();
    let fwd_out = tessera_interp::run(
        &fwd,
        &w,
        0,
        &[
            Tensor::u32(vec![2, ctx], toks),
            Tensor::u32(vec![2, ctx], pos),
            ple_fwd,
        ],
    )
    .unwrap();
    let ref_logits = fwd_out[0].floats().unwrap().to_vec();
    let mut engine = open_target(&step, &w, 16, &host_settings());
    engine.set_ple(PleStore::open(ple_cfg).unwrap());
    check_chunked(
        &mut engine,
        [&seq0, &seq1],
        &ref_logits,
        c.stack.vocab as usize,
    );
    ref_logits
}

#[test]
fn step_matches_forward() {
    let c = Config::tiny();
    let (ple_path, ple_cfg) = ple_table();
    let norm_logits = check_moe_parity(&c, ple_cfg.clone());
    let mut unnorm = c.clone();
    unnorm.norm_topk_prob = false;
    let raw_logits = check_moe_parity(&unnorm, ple_cfg.clone());
    assert_ne!(norm_logits, raw_logits, "norm_topk_prob=false must differ");
    let (ple_path2, mut ple_cfg2) = ple_table();
    ple_cfg2.tables[0].multipliers = vec![400_009, 500_009, 600_011];
    let multi_ple = PleConfig {
        tables: vec![ple_cfg.tables[0].clone(), ple_cfg2.tables[0].clone()],
        ..ple_cfg
    };
    let mut multi = unnorm;
    multi.ple.as_mut().unwrap().layers = vec![0, 1];
    check_moe_parity(&multi, multi_ple);
    let _ = std::fs::remove_file(ple_path);
    let _ = std::fs::remove_file(ple_path2);
}

/// Stateful sconv+SWA models reuse exact tails and prompt snapshots.
#[test]
fn exact_tail_reuses() {
    use tessera_lower::kept as layout;
    use tessera_models::inkling2::{self, Plain};
    let c = inkling2::Config::small();
    let g = inkling2::stepper::<Plain>(&c);
    let w = float_weights(&g, 41);
    let settings = host_settings();
    let layouts: [&'static dyn layout::Layout; 2] = [layout::DENSE, &layout::PAGED16];
    for kept in layouts {
        let recipe = tessera_engine::Recipe {
            kept,
            ..tessera_engine::Recipe::default()
        };
        let open = || {
            let mut e = Engine::open(g.clone(), 16, &recipe, &settings).unwrap();
            e.load(&w).unwrap();
            e
        };
        let fresh = |t: Vec<u32>| {
            collect_ids(&batch_events(
                &mut Batch::new(&mut open(), Box::new(Fair)),
                &t,
                3,
            ))
        };
        let mut engine = open();
        assert!(engine.stateful());
        assert!(engine.exact_tail_reusable());
        let mut batch = Batch::new(&mut engine, Box::new(Fair));
        batch.reuse();
        let base = vec![1u32, 3, 5, 2, 7];
        let first = collect_ids(&batch_events(&mut batch, &base, 3));
        let fed_len = base.len() + first.len() - 1;
        let mut longer = [&base[..], &first[..]].concat();
        longer.push(9);
        let events = batch_events(&mut batch, &longer, 3);
        assert_eq!(kept_k(&events), Some(fed_len));
        assert_eq!(batch.totals().unwrap().hits, 1);
        assert_eq!(collect_ids(&events), fresh(longer.clone()));
        // A reply that diverges rewinds to the prompt boundary.
        let mut alt = [&longer[..], &collect_ids(&events)[..]].concat();
        alt[longer.len()] = (alt[longer.len()] + 1) % 50 + 1;
        let snap = batch_events(&mut batch, &alt, 3);
        assert_eq!(kept_k(&snap), Some(longer.len()));
        assert_eq!(batch.totals().unwrap().hits, 2);
        assert_eq!(collect_ids(&snap), fresh(alt));
        // Modified prefix safely misses without corrupting output.
        let mut diverged = base.clone();
        diverged[2] = 11;
        let miss = batch_events(&mut batch, &diverged, 3);
        assert_eq!(kept_k(&miss), None);
        assert_eq!(batch.totals().unwrap().hits, 2);
        assert_eq!(collect_ids(&miss), fresh(diverged));
    }
}

fn bits(floats: &[f32]) -> Vec<u32> {
    floats.iter().map(|x| x.to_bits()).collect()
}

/// Equal bits when `exact`, else within 1e-5.
fn same_floats(got: &[f32], want: &[f32], exact: bool) {
    if exact {
        assert_eq!(bits(got), bits(want));
        return;
    }
    // A GPU may pick another matmul kernel per row count.
    let diff = tessera_testkit::max_abs_diff(got, want);
    assert!(diff < 1e-5, "diff {diff:e}");
}

/// Multi-slot `commit_rows` keeps per-slot counts and preserves idle slots.
#[test]
fn commit_rows_multi() {
    let mut c = Config::tiny();
    (c.stack.max_seqs, c.stack.max_context, c.stack.taps) = (5, 24, vec![1, 2]);
    let (g, ple) = (stepper::<Moe>(&c), ple_table().1);
    let w = weights(&g, &mut Noise(7));
    let (mut prompt, mut drafts, mut plain_rows, mut keep) = (vec![], vec![], vec![], vec![]);
    // Four active slots (32 rows hits `conv_span`) plus idle slot.
    for (s, k) in [(0, 1), (1, 4), (2, 8), (3, 2), (4, 0)] {
        let base: Vec<u32> = (0..12).map(|i| (s * 3 + i + 1) % 15 + 1).collect();
        push_rows(&mut prompt, s, &base, 0..4);
        if k > 0 {
            push_rows(&mut drafts, s, &base, 4..12);
            push_rows(&mut plain_rows, s, &base, 4..4 + k);
            keep.extend((0..8).map(|i| i < k));
        }
    }
    for settings in runs() {
        let open = || {
            let mut e = open_target(&g, &w, 24, &settings);
            e.set_ple(PleStore::open(ple.clone()).unwrap());
            e.step_taps(&prompt).unwrap();
            e
        };
        let (mut spec, mut plain) = (open(), open());
        let before = bits(&spec.recurrent_state().unwrap());
        spec.verify(&drafts).unwrap();
        assert_eq!(bits(&spec.recurrent_state().unwrap()), before);
        spec.commit_rows(&keep).unwrap();
        plain.step_taps(&plain_rows).unwrap();
        let diff = max_abs_diff(
            &spec.recurrent_state().unwrap(),
            &plain.recurrent_state().unwrap(),
        );
        assert!(diff < 1e-5, "recurrent state diff {diff}");
    }
}

/// Dense Qwen4 with QSA (text and multimodal) matches forward.
#[test]
fn dense_qsa_matches_forward() {
    let plain_cfg = Config::dense_tiny();
    let mut mm_cfg = plain_cfg.clone();
    mm_cfg.multimodal = true;
    let (fwd, step) = (
        program::<DenseMlp>(&plain_cfg),
        stepper::<DenseMlp>(&plain_cfg),
    );
    let (mm_fwd, mm_step) = (program::<DenseMlp>(&mm_cfg), stepper::<DenseMlp>(&mm_cfg));
    let mut moe_mm = Config::tiny();
    moe_mm.multimodal = true;
    moe_mm.qsa = Some(Index {
        heads: 2,
        head_dim: 8,
        budget: 4,
        compress: 2,
    });
    tessera_graph::verify(&stepper::<Moe>(&moe_mm)).unwrap();
    tessera_graph::verify(&mm_fwd).unwrap();
    tessera_graph::verify(&mm_step).unwrap();
    let w = weights(&fwd, &mut Noise(11));
    let seq0 = [1u32, 17, 5, 22, 7, 41, 9, 6, 33, 2, 58];
    let seq1 = [4u32, 0, 11, 53, 2, 19, 6, 31, 5, 47, 10];
    let (ctx, hidden, vocab) = (
        seq0.len(),
        plain_cfg.stack.hidden as usize,
        plain_cfg.stack.vocab as usize,
    );
    let toks = [seq0, seq1].concat();
    let pos: Vec<u32> = (0..2).flat_map(|_| 0..ctx as u32).collect();
    let plain_out = tessera_interp::run(
        &fwd,
        &w,
        0,
        &[
            Tensor::u32(vec![2, ctx], toks.clone()),
            Tensor::u32(vec![2, ctx], pos.clone()),
        ],
    )
    .unwrap();
    let plain_logits = plain_out[0].floats().unwrap();
    for settings in runs() {
        let mut engine = open_target(&step, &w, 16, &settings);
        check_chunked(&mut engine, [&seq0, &seq1], plain_logits, vocab);
    }
    // Diagonal 1D M-RoPE with mask=1 matches text-only forward.
    let diag_mr: Vec<u32> = pos.iter().flat_map(|&p| [p, p, p]).collect();
    let run_mm = |tok_in: Vec<u32>, mr_in: Vec<u32>, emb: Vec<f32>, mk: Vec<f32>| {
        tessera_interp::run(
            &mm_fwd,
            &w,
            0,
            &[
                Tensor::u32(vec![2, ctx], tok_in),
                Tensor::u32(vec![2, ctx], pos.clone()),
                Tensor::u32(vec![2, ctx, 3], mr_in),
                Tensor::f32(vec![2, ctx, hidden], emb),
                Tensor::f32(vec![2, ctx, 1], mk),
            ],
        )
        .unwrap()[0]
            .floats()
            .unwrap()
            .to_vec()
    };
    let diag = run_mm(
        toks.clone(),
        diag_mr.clone(),
        vec![0.0; 2 * ctx * hidden],
        vec![1.0; 2 * ctx],
    );
    let max_diag = max_abs_diff(plain_logits, &diag);
    assert!(max_diag < 1e-5, "diagonal mrope parity diff {max_diag}");
    // Visual span in slot 0 tests 3D M-RoPE and QSA.
    let embeddings = (0..4 * hidden).map(|i| ((i % 23) as f32 - 11.0) * 0.08);
    let vis = image(2, [2, 2], embeddings.collect());
    let mut mrope = Vec::with_capacity(2 * ctx * 3);
    let mut embeds = vec![0.0f32; 2 * ctx * hidden];
    let mut mask = vec![1.0f32; 2 * ctx];
    for s in 0..2 {
        for p in 0..ctx {
            let sv = (s == 0).then_some(&vis);
            mrope.extend_from_slice(&sv.map_or([p as u32; 3], |v| v.mrope_at(p as u32)));
            if let Some(e) = sv.and_then(|v| v.embed_at(p as u32)) {
                let row_idx = s * ctx + p;
                embeds[row_idx * hidden..(row_idx + 1) * hidden].copy_from_slice(e);
                mask[row_idx] = 0.0;
            }
        }
    }
    let mm_logits = run_mm(toks.clone(), mrope.clone(), embeds.clone(), mask.clone());
    let mut alt_toks = toks.clone();
    alt_toks[2..6].copy_from_slice(&[61, 62, 63, 60]);
    assert_eq!(
        bits(&run_mm(alt_toks, mrope, embeds.clone(), mask.clone())),
        bits(&mm_logits)
    );
    let flat = run_mm(toks, diag_mr, embeds, mask);
    let shift = max_abs_diff(&mm_logits, &flat);
    assert!(shift > 1e-3, "3D M-RoPE should shift logits");
    for settings in runs() {
        let mut engine = open_target(&mm_step, &w, 16, &settings);
        engine.set_slot_visual(0, Some(vis.clone()));
        check_chunked(&mut engine, [&seq0, &seq1], &mm_logits, vocab);
    }
}

/// Rejects visual state under a text continuation.
#[test]
fn visual_cut_clears() {
    use tessera_engine::Recipe;
    use tessera_models::inkling2::{self, Plain};
    let mut c = inkling2::Config::small();
    c.stack.max_context = 48;
    let g = inkling2::stepper::<Plain>(&c);
    let w = float_weights(&g, 53);
    let settings = host_settings();
    let vis_prompt = || image(4, [1, 2], vec![0.1; 2 * c.stack.hidden as usize]);
    // Out-of-range snapshot IDs are rejected without allocation.
    let mut probe = Engine::open(g.clone(), 48, &Recipe::default(), &settings).unwrap();
    probe.load(&w).unwrap();
    assert!(!probe.copy_state(0, 4, false).unwrap());
    assert!(!probe.copy_state(0, u32::MAX, true).unwrap());
    assert!(!probe.copy_state(0, u32::MAX, false).unwrap());
    // Only rows before the image match.
    let mut recipe = Recipe::default();
    recipe.share_kept(1);
    let page = recipe.kept.page().expect("paged layout");
    recipe.share_kept(page * 2);
    let open = || {
        let mut e = Engine::open(g.clone(), 48, &recipe, &settings).unwrap();
        e.load(&w).unwrap();
        e
    };
    let mut e1 = open();
    let mut b1 = Batch::new(&mut e1, Box::new(Fair));
    b1.reuse();
    b1.budget(2);
    let vis_toks: Vec<u32> = (1..=10).collect();
    let vr = Request {
        visual: Some(vis_prompt()),
        ..req(&vis_toks, 3)
    };
    assert!(!collect_ids(&answer(&mut b1, vr)).is_empty());
    let text_q = || req(&[1, 2, 3, 4, 20, 21], 3);
    let ev = answer(&mut b1, text_q());
    assert!(kept_k(&ev).unwrap_or(0) <= 4);
    let exp = collect_ids(&answer(
        &mut Batch::new(&mut open(), Box::new(Fair)),
        text_q(),
    ));
    assert_eq!(collect_ids(&ev), exp);
    // Pause and resume isolate visual state from text keys.
    let mut e2 = open();
    let mut b2 = Batch::new(&mut e2, Box::new(Fair));
    b2.reuse();
    b2.budget(8);
    let long_vis: Vec<u32> = (1..=20).collect();
    let filler: Vec<u32> = (30..50).collect();
    let mut vr2 = req(&long_vis, 2);
    vr2.visual = Some(vis_prompt());
    let (txa, rxa) = std::sync::mpsc::channel();
    let (txb, rxb) = std::sync::mpsc::channel();
    b2.submit(vr2, Box::new(move |ev| txa.send(ev).is_ok()));
    b2.submit(req(&filler, 2), Box::new(move |ev| txb.send(ev).is_ok()));
    while b2.step().unwrap() {}
    assert!(!collect_ids(&rxa.try_iter().collect::<Vec<_>>()).is_empty());
    assert!(!collect_ids(&rxb.try_iter().collect::<Vec<_>>()).is_empty());
    let ev2 = answer(&mut b2, text_q());
    assert!(kept_k(&ev2).unwrap_or(0) <= 4);
    assert_eq!(collect_ids(&ev2), exp);
}

#[test]
fn host_embed_parity() {
    use tessera_engine::{PleRowFormat, PleShard, PleTable};
    let dir = tessera_testkit::Scratch::new("qwen4-host-embed");
    for with_ple in [true, false] {
        let mut c = Config::tiny();
        if !with_ple {
            c.ple = None;
        }
        let (dev_step, host_step) = (stepper::<Moe>(&c), stepper_host_embed::<Moe>(&c));
        let w_dev = weights(&dev_step, &mut Noise(19));
        let path = dir.join(format!("embed_{with_ple}.bin"));
        let raw: Vec<u8> = w_dev[0]
            .floats()
            .unwrap()
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        std::fs::write(&path, &raw).unwrap();
        let (vocab, hidden) = (c.stack.vocab, c.stack.hidden as usize);
        let embed = PleTable {
            shards: vec![PleShard::new(path, 0, vocab)],
            format: PleRowFormat::F32,
            multipliers: Vec::new(),
            offsets: vec![0],
            vocab_sizes: vec![vocab as i64],
            token_map: None,
            row_dim: Some(hidden),
            cache_rows: Some(64),
            trellis: None,
        };
        let mut e_dev = open_target(&dev_step, &w_dev, 16, &host_settings());
        let (ple_path, ple_cfg) = if with_ple {
            let (p, mut cfg) = ple_table();
            e_dev.set_ple(PleStore::open(cfg.clone()).unwrap());
            cfg.tables.push(embed);
            (Some(p), cfg)
        } else {
            (None, PleConfig::single(embed, -1, hidden, 64))
        };
        let mut e_host = open_target(&host_step, &w_dev[1..], 16, &host_settings());
        e_host.set_ple(PleStore::open(ple_cfg).unwrap());
        let seq = [1u32, 3, 5, 2, 7, 4, 9, 6];
        let prefill: Vec<_> = (0..5).map(|t| row(0, seq[t], t as u32)).collect();
        assert_eq!(
            e_host.step(&prefill).unwrap(),
            e_dev.step(&prefill).unwrap()
        );
        for (pos, &tok) in seq.iter().enumerate().skip(5) {
            let r = [row(0, tok, pos as u32)];
            assert_eq!(e_host.step(&r).unwrap(), e_dev.step(&r).unwrap());
        }
        ple_path.map(std::fs::remove_file);
    }
}

#[test]
fn metal_lower() {
    use tessera_engine::{form::named, qwen35::Mixing::*};
    use tessera_graph::{DimName, PathSeg};
    use tessera_lower::{Device, Pins, Settings as LowerSettings, lower};
    let mut c = Config::qwen4_35b_a3b(2, 65_536);
    c.stack.layers = 4;
    c.layers = vec![Linear, Linear, Linear, Full];
    let graph = stepper_host_embed::<RotatedMoe>(&c);
    let [int4, q4, bf16, fp8, k2] =
        ["int4_g32", "q4_0", "bf16", "fp8", "trellis_k2_mul1"].map(|s| named(s).unwrap());
    let mut pins = Pins::all(bf16).kept(fp8);
    for w in &graph.weights {
        let mut name = String::new();
        for s in &w.path {
            if !name.is_empty() {
                name.push('.');
            }
            match s {
                PathSeg::Field(f) => name.push_str(f),
                PathSeg::Index(i) => name.push_str(&i.to_string()),
            }
        }
        let dim = |i: usize| w.ty.shape.0[i].value(&graph.dims, &|_| None).unwrap_or(0);
        let form = match () {
            _ if name.contains(".moe.")
                && !name.contains(".shared.")
                && ["gate", "up", "down"].iter().any(|k| name.ends_with(k)) =>
            {
                k2
            }
            _ if name == "head" => q4,
            _ if w.ty.shape.0.len() == 2
                && !name.ends_with(".router")
                && dim(0) % 16 == 0
                && dim(1) % 256 == 0 =>
            {
                int4
            }
            _ => bf16,
        };
        pins = pins.pin(&name, form);
    }
    for (arch, want_bf16) in [("applegpu_g14g", false), ("applegpu_g16g", true)] {
        let plat = tessera_gpukit::Platform::preset("metal", arch).unwrap();
        assert_eq!(plat.limits.msl_bfloat, want_bf16, "preset {arch}");
        let dev = Device::guess(&LowerSettings::default())
            .on(plat)
            .pinned(pins.clone());
        for rows in [1u64, 64] {
            let dims = [
                (DimName::Rows, rows),
                (DimName::Seqs, 2),
                (DimName::Context, 4096),
            ];
            assert!(!lower(&graph, 0, &dims, &dev).unwrap().steps.is_empty());
        }
    }
}

/// Multi-chunk `fill` (`Wants::NONE`) populates final full-QSA `block_cache`.
#[test]
fn qsa_fill_blocks() {
    let mut c = Config::dense_tiny();
    c.stack.max_context = 24;
    let step = stepper::<DenseMlp>(&c);
    let w = weights(&step, &mut Noise(29));
    let prompt = vec![1u32, 17, 5, 22, 7, 41, 9, 6, 33, 2, 58, 13];
    let mut rows = Vec::new();
    push_rows(&mut rows, 0, &prompt, 0..prompt.len());
    for s in runs() {
        let mut ch = open_target(&step, &w, 24, &s);
        for chunk in rows[..8].chunks(4) {
            ch.fill(chunk).unwrap();
        }
        let got = ch.last_logits(&rows[8..]).unwrap().0;
        let want = open_target(&step, &w, 24, &s).last_logits(&rows).unwrap().0;
        same_floats(&got, &want, s.gpu().is_none());
        let decode = |cap| {
            let mut e = open_target(&step, &w, 24, &s);
            let mut b = Batch::new(&mut e, Box::new(Fair));
            b.budget(cap);
            collect_ids(&batch_events(&mut b, &prompt, 6))
        };
        assert_eq!(decode(4), decode(24));
    }
}

#[test]
fn image_chat_parity() {
    let mut c = Config::tiny();
    c.multimodal = true;
    c.stack.max_context = 48;
    let graph = stepper::<Moe>(&c);
    let w = weights(&graph, &mut Noise(3));
    let open = || {
        let mut e = open_target(&graph, &w, 48, &host_settings());
        e.set_ple(PleStore::open(ple_table().1).unwrap());
        e
    };
    let mut prompt = vec![1, 3, 2, 2, 2, 2, 7, 4, 5, 6];
    let pixels = (0..4 * c.stack.hidden as usize).map(|i| i as f32 * 0.0001);
    let pic = image(2, [2, 2], pixels.collect());
    let (mut warm, mut cold) = (open(), open());
    let (mut warm, mut cold) = (
        Batch::new(&mut warm, Box::new(Fair)),
        Batch::new(&mut cold, Box::new(Fair)),
    );
    warm.reuse();
    warm.budget(2);
    cold.budget(2);
    for turn in 0..3 {
        let request = || Request {
            visual: Some(pic.clone()),
            ..req(&prompt, 3)
        };
        let reused = answer(&mut warm, request());
        let fresh = answer(&mut cold, request());
        let got = collect_ids(&reused);
        assert_eq!(got.len(), 3);
        assert_eq!(got, collect_ids(&fresh));
        if turn > 0 {
            assert!(reused.iter().any(|e| matches!(e, Event::Kept(n) if *n > 6)));
        }
        prompt.extend(got);
        prompt.extend([9, 10]);
    }
}

fn fn_tp4_graph() -> (Graph, Parts) {
    let mut cfg = qwen4_exp::Config::qwen4_27b(1, 2048);
    cfg.stack = Stack::sized([248_320, 2560, 48, 16, 256, 512], 1, 2048);
    cfg.kv_heads = 2;
    cfg.hc_rank = 320;
    cfg.experts = 512;
    cfg.top_k = 10;
    cfg.shared_ffn = 512;
    cfg.linear.value_heads = 32;
    cfg.layers = cfg.layers[..48].to_vec();
    cfg.ple = Some(Ple {
        layers: vec![1],
        dim: 256,
        window: 4,
        dilation: 3,
        heads: 16,
        ngram_vocab_size_base: 20_000_000,
        seed: 1234,
    });
    cfg.eos_token = 151_645;
    let g = qwen4_exp::stepper::<RotatedMoe>(&cfg);
    let parts = Parts::even(4);
    let sharded = shard_mode(&g, &parts, &|_, _, _, _| true, MoeShard::Tp).unwrap();
    (sharded.graph.wired(DType::Bf16), parts)
}

fn fn_tp4_device(parts: &Parts) -> Device {
    let k3 = named("trellis_k3_pmcgx").expect("k3 pmcgx form");
    let k4 = named("trellis_k4_pmcgx_rot").expect("k4 pmcgx rot form");
    let mut pins = Pins::all(BF16_FORM);
    for k in ["*.moe.gate", "*.moe.up", "*.moe.down"] {
        pins = pins.pin(k, k3);
    }
    for k in ["*.moe.shared.gate", "*.moe.shared.up", "*.moe.shared.down"] {
        pins = pins.pin(k, k4);
    }
    for k in ["*_su", "*_sv", "*signs*"] {
        pins = pins.pin(k, F32_FORM);
    }
    let mut r = Recipe {
        pins: pins.activations(BF16_FORM).kept(BF16_FORM),
        compute: Compute::Bf16,
        ..Recipe::default()
    };
    r.settle();
    let b70 = Platform::preset("intel", "0xe223").expect("B70 preset");
    Device::default()
        .on(b70)
        .with(&r)
        .zoned(Cluster::mesh(4, ZoneKind::Gpu))
        .ranked(vec![0, 1, 2, 3])
        .uneven(parts.0.clone())
        .as_rank(0)
}

type Entries = BTreeMap<String, BTreeSet<String>>;

fn fn_tp4_audit(g: &Graph, dev: &Device, rows: u64) -> (Entries, Entries) {
    let all = [
        (Seqs, 1u64),
        (Rows, rows),
        (Context, 2048),
        (Segments, 1),
        (Picks, rows),
    ];
    let dims: Vec<(DimName, u64)> = all
        .into_iter()
        .filter(|(d, _)| g.dims.iter().any(|x| x.name == *d))
        .collect();
    let plan = lower(g, 0, &dims, dev).unwrap_or_else(|e| panic!("lower {rows}: {e}"));
    let (mut entries, mut sums) = (Entries::new(), Entries::new());
    let arch = dev.platform.arch.as_str();
    for s in &plan.steps {
        let site = s.site.clone().unwrap_or_default();
        entries
            .entry(site.clone())
            .or_default()
            .insert(s.kernel.entry().to_string());
        if s.kernel.name() == AllReduce::NAME {
            let wire = s.kernel.wire().expect("all_reduce wire");
            let bf16 = s.reads[0].form.name() == "bf16" && s.write.form.name() == "bf16";
            let (sched, grid) = sum_plan(&dev.knobs, arch, Gpu::Intel, 4, s.write.len, wire, bf16);
            sums.entry(site)
                .or_default()
                .insert(format!("sched={sched} grid={grid}"));
        }
    }
    (entries, sums)
}

/// Row-dependent families the plan may switch on.
fn allowed(site: &str, a: &BTreeSet<String>, b: &BTreeSet<String>) -> bool {
    let all: BTreeSet<&str> = a.iter().chain(b.iter()).map(String::as_str).collect();
    let every = |p: &str| all.iter().all(|e| e.starts_with(p));
    let moe = site.contains(".moe@") && !site.contains(".shared.");
    let dense = site.contains(".shared.") && every("intel_trellis_k8_b2_r");
    let picked = moe && every("intel_trellis_picked_");
    let view = moe
        && all
            .iter()
            .all(|e| e.starts_with("plan_strided") || e.starts_with("map_x4_"));
    let maps =
        (site.contains(".attention@") || site.contains(".moe.signs_in@")) && every("map_x4_");
    let tail = site.starts_with("tail@")
        && all
            .iter()
            .all(|e| e.starts_with("plan_cast") || e.starts_with("map_"));
    dense || picked || view || maps || tail
}

fn diff(base: &Entries, cur: &Entries) -> Vec<String> {
    let keys: BTreeSet<&String> = base.keys().chain(cur.keys()).collect();
    let mut out = Vec::new();
    for site in keys {
        let a = base.get(site).cloned().unwrap_or_default();
        let b = cur.get(site).cloned().unwrap_or_default();
        if a != b && !allowed(site, &a, &b) {
            out.push(format!("{site}: {a:?} / {b:?}"));
        }
    }
    out
}

#[test]
fn fn_tp4_row_parity() {
    let (g, parts) = fn_tp4_graph();
    let dev = fn_tp4_device(&parts);
    let (eb, sb) = fn_tp4_audit(&g, &dev, 1);
    assert_eq!(sb.len(), 84, "all_reduce sites");
    assert!(
        sb.values().flatten().all(|x| x == "sched=4 grid=1"),
        "{sb:?}"
    );
    for r in [2u64, 4, 8, 16] {
        let (ec, sc) = fn_tp4_audit(&g, &dev, r);
        let bad = diff(&eb, &ec);
        assert!(bad.is_empty(), "rows={r} sites:\n{}", bad.join("\n"));
        assert_eq!(sb, sc, "rows={r}");
    }
}

#[test]
fn fn_tp4_gates_off() {
    let (g, parts) = fn_tp4_graph();
    let mut dev = fn_tp4_device(&parts);
    dev.knobs.parse("intel_mm_bf16_narrow:min_m=1").unwrap();
    dev.knobs.parse("p2p_sum:one_shot_max_bytes=16384").unwrap();
    let (eb, sb) = fn_tp4_audit(&g, &dev, 1);
    for r in [2u64, 4, 8, 16] {
        let (ec, sc) = fn_tp4_audit(&g, &dev, r);
        assert_eq!(diff(&eb, &ec).len(), 192, "rows={r} entries");
        let switched = sb.iter().filter(|(k, a)| sc.get(*k) != Some(*a)).count();
        assert_eq!(switched, if r == 2 { 0 } else { 84 }, "rows={r} sums");
    }
}
