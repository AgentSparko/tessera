//! Host `Role::Ple` DFlash/DSpark GPU, TP, and DualSpeculate parity tests.

use super::ranks;
use crate::testing::{dspark_cfg, open_mtp, spec_events, stored};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};
use tessera_engine::comm::{Error as CommError, Sockets, Transport};
use tessera_engine::testing::{
    collect_ids, float_weights, gen_ids, host_settings, open_ranked_target, open_target, req,
    two_place,
};
use tessera_engine::{Engine, Event, Recipe};
use tessera_graph::DimName::{Context, Picks, Rows, Segments, Seqs};
use tessera_graph::Graph;
use tessera_interp::Tensor;
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Cache, Device, Pins, Wants, Weight};
use tessera_models::{dflash, mla};
use tessera_run_device::testing::runs;
use tessera_speculate::{Drafter, Speculate};
use tessera_testkit::{Noise, weights};
use tessera_trace::Norm;

/// DFlash weights with non-BF16-exact F32 embeddings.
fn odd_embed(gd: &Graph) -> Vec<Tensor> {
    let mut dw = weights(gd, &mut Noise(73));
    let emb = dw[0].floats().unwrap().iter().enumerate();
    let emb = emb.map(|(i, &v)| v + (257.0 - 322.0 * (i & 1) as f32) / 256.0);
    dw[0] = Tensor::f32(dw[0].shape.clone(), emb.collect());
    dw
}

pub fn host_embed_tp_dual() {
    use tessera_engine_hooks::{PleConfig, PleRowFormat, PleStore};
    use tessera_models::mtp;
    use tessera_speculate::DualSpeculate;

    let mut t_cfg = mla::Config::deepseek_small();
    (
        t_cfg.stack.vocab,
        t_cfg.stack.max_seqs,
        t_cfg.stack.max_context,
    ) = (64, 1, 32);
    t_cfg.stack.taps = vec![1, 2];
    let t_graph = mla::stepper::<mla::Moe>(&t_cfg);
    let t_weights = weights(&t_graph, &mut Noise(71));
    let spec = dflash::TargetSpec {
        vocab: t_cfg.stack.vocab,
        hidden: t_cfg.stack.hidden,
        layers: t_cfg.stack.layers,
        tied: false,
    };
    let mut d_cfg = dspark_cfg(&spec, 32);
    d_cfg.target_layers = vec![0, 1];
    d_cfg.sliding_window = Some(4);
    let (block, mask) = (d_cfg.block_size as usize, d_cfg.mask_token);
    let gd = dflash::stepper::<Norm>(&d_cfg);
    let gh = dflash::stepper_host_embed::<Norm>(&d_cfg);
    let dw = odd_embed(&gd);
    let emb = dw[0].floats().unwrap();
    let emb_bytes: Vec<u8> = emb.iter().flat_map(|v| v.to_le_bytes()).collect();
    let dir = tessera_testkit::Scratch::new("dflash-ple-tp");
    let emb_path = dir.join("embed.f32");
    std::fs::write(&emb_path, &emb_bytes).unwrap();
    let ple_cfg = PleConfig::direct(
        emb_path.clone(),
        0,
        PleRowFormat::F32,
        spec.vocab as usize,
        spec.hidden as usize,
        32,
    );
    let recipe = Recipe {
        pins: Pins::default().activations(BF16_FORM),
        ..Recipe::default()
    };
    let dw_load = stored(&dw);
    let prompt = [3u32, 7, 1, 9, 4, 2];
    let want_ids = gen_ids(
        &mut open_target(&t_graph, &t_weights, 32, &host_settings()),
        req(&prompt, 8),
    );

    // Single-rank parity across CPU and GPU backends with BF16 activations.
    for settings in runs() {
        let mut t1 = open_target(&t_graph, &t_weights, 32, &settings);
        let mut dd = Drafter::open(gd.clone(), 32, block, mask, &recipe, &settings).unwrap();
        dd.set_causal(true);
        dd.load(&dw_load).unwrap();
        let (dev_ids, dev_stats) = spec_events(|e| {
            Speculate::new(&mut t1, &mut dd)
                .unwrap()
                .generate(req(&prompt, 8), e)
        });
        let mut t2 = open_target(&t_graph, &t_weights, 32, &settings);
        let mut dh = Drafter::open(gh.clone(), 32, block, mask, &recipe, &settings).unwrap();
        dh.set_causal(true);
        dh.set_ple(PleStore::open(ple_cfg.clone()).unwrap())
            .unwrap();
        dh.load(&dw_load[1..]).unwrap();
        let (host_ids, host_stats) = spec_events(|e| {
            Speculate::new(&mut t2, &mut dh)
                .unwrap()
                .generate(req(&prompt, 8), e)
        });
        assert_eq!(host_ids, dev_ids);
        assert_eq!(host_stats.drafted, dev_stats.drafted);
        assert_eq!(host_stats.accepted, dev_stats.accepted);
        assert_eq!(host_stats.dflash_steps, dev_stats.dflash_steps);
        assert_eq!(collect_ids(&host_ids), want_ids);
    }

    // Dual MTP + host-embed DFlash speculative decoding matches target.
    let mut dual_cfg = t_cfg.clone();
    dual_cfg.stack.taps = vec![1, 2, mtp::tap_layer(&dual_cfg)];
    let dual_graph = mla::stepper::<mla::Moe>(&dual_cfg);
    let dual_weights = weights(&dual_graph, &mut Noise(71));
    let m_graph = mtp::stepper::<mla::Moe>(&mtp::config(&dual_cfg, false));
    let m_weights = weights(&m_graph, &mut Noise(79));
    let hs = host_settings();
    let mut target = open_target(&dual_graph, &dual_weights, 32, &hs);
    let mut dh = Drafter::open(gh.clone(), 32, block, mask, &recipe, &hs).unwrap();
    dh.set_causal(true);
    dh.set_ple(PleStore::open(ple_cfg.clone()).unwrap())
        .unwrap();
    dh.load(&dw_load[1..]).unwrap();
    let mut mtp_dr = open_mtp(&m_graph, &m_weights, 32, &hs);
    let (dual_ids, _) = spec_events(|e| {
        DualSpeculate::new(&mut target, &mut dh, &mut mtp_dr, 2)
            .unwrap()
            .generate(req(&prompt, 8), e)
    });
    assert_eq!(collect_ids(&dual_ids), want_ids);

    // TP=2 host vs device parity, warm hits, and error sync.
    let run_tp = |host_mode: bool, bad_rank1: bool| {
        struct CountTr(Box<dyn Transport>, Arc<AtomicUsize>);
        impl Transport for CountTr {
            fn rank(&self) -> u32 {
                self.0.rank()
            }
            fn ranks(&self) -> u32 {
                self.0.ranks()
            }
            fn exchange(&mut self, mine: &[u8]) -> Result<Vec<Vec<u8>>, CommError> {
                self.1.fetch_add(1, Ordering::Relaxed);
                self.0.exchange(mine)
            }
        }
        let bad_path = dir.join("embed-short.f32");
        let p1_cfg = if bad_rank1 {
            std::fs::write(&bad_path, &emb_bytes).unwrap();
            let (v, h) = (spec.vocab as usize, spec.hidden as usize);
            PleConfig::direct(bad_path.clone(), 0, PleRowFormat::F32, v, h, 32)
        } else {
            ple_cfg.clone()
        };
        let ds_ex = Arc::new(AtomicUsize::new(0));
        let open = |rank: u32, s, c| {
            let [ts, ds] = Drafter::share_transport(Box::new(s));
            let (tw, dw) = (float_weights(&t_graph, 71), odd_embed(&gd));
            let te = open_ranked_target(t_graph.clone(), 32, &hs, two_place(false), (ts, c), &tw);
            let ds: Box<dyn Transport> = match rank {
                0 => Box::new(CountTr(ds, ds_ex.clone())),
                _ => ds,
            };
            let g = if host_mode { gh.clone() } else { gd.clone() };
            let (r, p) = ((&recipe, &hs), two_place(false));
            let mut dr = Drafter::open_ranked(g, 32, block, mask, r, p, ds, None).unwrap();
            dr.set_causal(true);
            if !host_mode {
                dr.load(&stored(&dw)).unwrap();
                return (te, dr);
            }
            let cfg = if rank == 0 { &ple_cfg } else { &p1_cfg };
            dr.set_ple(PleStore::open(cfg.clone()).unwrap()).unwrap();
            if rank == 0 {
                // Reject replacing an already-attached PLE store on TP ranks.
                assert!(
                    dr.set_ple(PleStore::open(ple_cfg.clone()).unwrap())
                        .is_err()
                );
            } else if bad_rank1 {
                std::fs::write(&bad_path, []).unwrap();
            }
            dr.load(&stored(&dw[1..])).unwrap();
            (te, dr)
        };
        let lead = |(te0, dr0): &mut (Engine, Drafter)| {
            let mut out = Vec::new();
            let res0 = Speculate::new(te0, dr0)
                .unwrap()
                .generate(req(&prompt, 8), &mut |ev| {
                    if let Event::Token(id) = ev {
                        out.push(id);
                    }
                    true
                });
            // Repeat request to confirm zero PLE votes on warm hits.
            let warm_ex = if res0.is_ok() {
                ds_ex.store(0, Ordering::Relaxed);
                Speculate::new(te0, dr0)
                    .unwrap()
                    .generate(req(&prompt, 8), &mut |_| true)
                    .unwrap();
                let n = ds_ex.load(Ordering::Relaxed);
                te0.dismiss().unwrap();
                n
            } else {
                0
            };
            (res0, out, warm_ex)
        };
        let follow = |(te, dr): &mut (Engine, Drafter)| Speculate::new(te, dr).unwrap().follow();
        let ((res0, out, warm_ex), res1) = ranks(open, lead, follow);
        (res0, res1, out, warm_ex)
    };
    let (rd0, rd1, dev_tp_ids, dev_warm_ex) = run_tp(false, false);
    let (rh0, rh1, host_tp_ids, host_warm_ex) = run_tp(true, false);
    let (ds, hs_st) = (rd0.unwrap(), rh0.unwrap());
    assert!(rd1.is_ok() && rh1.is_ok());
    assert_eq!(host_tp_ids, dev_tp_ids);
    assert_eq!(host_tp_ids, want_ids);
    assert_eq!(
        (hs_st.drafted, hs_st.accepted, hs_st.dflash_steps),
        (ds.drafted, ds.accepted, ds.dflash_steps)
    );
    // Warm host cache adds zero transport exchanges over device mode.
    assert_eq!(host_warm_ex, dev_warm_ex);

    // Short read returns Ple on rank 1, OutputsDisagree on peer.
    let (e0, e1, _, _) = run_tp(true, true);
    assert!(
        matches!(
            e0,
            Err(tessera_engine_hooks::Error::Run(
                tessera_run::Error::OutputsDisagree
            ))
        ),
        "e0={e0:?}"
    );
    assert!(
        matches!(e1, Err(tessera_engine_hooks::Error::Ple(_))),
        "e1={e1:?}"
    );

    // Startup mode mismatch (host vs device) fails immediately in open_ranked.
    let open = |rank, s: Sockets, _| {
        let g = if rank == 0 { gh.clone() } else { gd.clone() };
        let (r, p) = ((&recipe, &hs), two_place(false));
        Drafter::open_ranked(g, 32, block, mask, r, p, s, None).err()
    };
    let (me0, me1) = ranks(open, Option::take, Option::take);
    for me in [me0, me1] {
        assert!(matches!(
            me,
            Some(tessera_engine_hooks::Error::Run(
                tessera_run::Error::OutputsDisagree
            ))
        ));
    }
}

pub fn host_embed_gpu_variants() {
    use tessera_engine_hooks::{PleConfig, PleRowFormat, PleStore};
    use tessera_lower::form::F32_FORM;
    use tessera_models::dflash::{BridgeConfig, ConvConfig, SelectorConfig, TieredHeadConfig};

    let spec = dflash::TargetSpec {
        vocab: 32,
        hidden: 16,
        layers: 2,
        tied: false,
    };
    let mut bridged = dflash::Config::toy(&spec, 4, 31, 1, 32);
    bridged.bridge = Some(BridgeConfig {
        code_size: 4,
        rank: 8,
        top_k: 4,
        eps: 1e-5,
    });
    let mut tiered = dflash::Config::toy(&spec, 4, 31, 1, 32);
    tiered.tiered_head = Some(TieredHeadConfig {
        hi_dim: 8,
        lo_dim: 8,
    });
    let mut sel = dflash::Config::toy(&spec, 4, 31, 1, 32);
    sel.embed_norm = true;
    sel.conv = Some(ConvConfig {
        taps: 2,
        group_size: 4,
    });
    sel.selector = Some(SelectorConfig {
        rank: 8,
        top_k: 4,
        svd_rank: None,
    });
    let rot_spec = dflash::TargetSpec {
        vocab: 32,
        hidden: 128,
        layers: 2,
        tied: false,
    };
    let mut rot = dflash::Config::toy(&rot_spec, 4, 31, 1, 32);
    (
        rot.stack.heads,
        rot.kv_heads,
        rot.stack.head_dim,
        rot.stack.ffn,
    ) = (4, 4, 32, 256);
    let mut ring = dflash::Config::toy(&spec, 4, 31, 1, 2176);
    ring.sliding_window = Some(4);
    ring.causal = true;

    let cases: [(&str, &dflash::Config, Graph, Graph, usize, bool); 5] = [
        (
            "bridge",
            &bridged,
            dflash::stepper::<Norm>(&bridged),
            dflash::stepper_host_embed::<Norm>(&bridged),
            4,
            true,
        ),
        (
            "tiered",
            &tiered,
            dflash::stepper::<Norm>(&tiered),
            dflash::stepper_host_embed::<Norm>(&tiered),
            4,
            false,
        ),
        (
            "selector",
            &sel,
            dflash::stepper::<Norm>(&sel),
            dflash::stepper_host_embed::<Norm>(&sel),
            4,
            false,
        ),
        (
            "rotated",
            &rot,
            dflash::stepper_rotated::<Norm>(&rot),
            dflash::stepper_rotated_host_embed::<Norm>(&rot),
            4,
            false,
        ),
        (
            "ring",
            &ring,
            dflash::stepper::<Norm>(&ring),
            dflash::stepper_host_embed::<Norm>(&ring),
            2116,
            true,
        ),
    ];
    // Verify the ring case allocates a smaller physical sliding ring.
    assert_eq!(tessera_lower::sliding_ring(&cases[4].3, 0), Some(2112));

    let dir = tessera_testkit::Scratch::new("dflash-ple-variants");
    for settings in runs() {
        for (name, c, gd, gh, ctx_rows, use_bf16) in &cases {
            let raw = weights(gd, &mut Noise(83));
            let (b, h, tw) = (
                c.block_size as usize,
                c.stack.hidden as usize,
                c.tap_width() as usize,
            );
            let emb_path = dir.join(format!("{name}.emb"));
            let (ple_cfg, w0, dev_pins) = if *use_bf16 {
                let packed = BF16_FORM.pack(raw[0].floats().unwrap());
                std::fs::write(&emb_path, &packed).unwrap();
                let p = Pins::all(F32_FORM)
                    .pin("embed", BF16_FORM)
                    .activations(BF16_FORM);
                (
                    PleConfig::direct(emb_path, 0, PleRowFormat::Bf16, 32, h, 32),
                    Weight::Packed(BF16_FORM, packed),
                    p,
                )
            } else {
                let bytes: Vec<u8> = raw[0]
                    .floats()
                    .unwrap()
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect();
                std::fs::write(&emb_path, &bytes).unwrap();
                let p = Pins::all(F32_FORM).activations(F32_FORM);
                (
                    PleConfig::direct(emb_path, 0, PleRowFormat::F32, 32, h, 32),
                    Weight::Floats(raw[0].clone()),
                    p,
                )
            };
            let host_pins = Pins::all(F32_FORM).activations(dev_pins.activations);
            let mut toks = vec![5u32];
            toks.extend(std::iter::repeat_n(c.mask_token, b - 1));
            let ple_t = PleStore::open(ple_cfg)
                .unwrap()
                .fill_tokens(&toks, b)
                .unwrap();
            let chunks: &[(usize, usize)] = if *ctx_rows > 1024 {
                &[(0, 1060), (1060, 1060)]
            } else {
                &[(0, *ctx_rows)]
            };
            let dev_d = Device::guess(&settings).pinned(dev_pins);
            let dev_h = Device::guess(&settings).pinned(host_pins);
            let wants = Wants::ALL;
            let (mut cd, mut ch) = (Cache::default(), Cache::default());
            let mut rd: Option<Box<dyn tessera_run::Run>> = None;
            let mut rh: Option<Box<dyn tessera_run::Run>> = None;
            for &(start, n_new) in chunks {
                let end = start + n_new;
                let bp: Vec<u32> = (end..end + b).map(|x| x as u32).collect();
                let mut kp: Vec<u32> = (start..end).map(|x| x as u32).collect();
                kp.extend_from_slice(&bp);
                let taps: Vec<f32> = (start * tw..end * tw)
                    .map(|i| (i as f32 * 0.03).sin())
                    .collect();
                let mut feeds = vec![
                    Tensor::u32(vec![b], toks.clone()),
                    Tensor::u32(vec![b], bp.clone()),
                    Tensor::u32(vec![b], vec![0; b]),
                    Tensor::u32(vec![b], bp),
                    Tensor::f32(vec![n_new, tw], taps),
                    Tensor::u32(vec![n_new + b], kp),
                    Tensor::u32(vec![n_new + b], vec![0; n_new + b]),
                ];
                let dims = [
                    (Seqs, 1),
                    (Rows, n_new as u64),
                    (Context, (end + b) as u64),
                    (Segments, 1),
                    (Picks, 1),
                ];
                let (pd, bd) = cd.wanting(gd, 0, wants, &dims, &[Context], &dev_d).unwrap();
                let (ph, bh) = ch.wanting(gh, 0, wants, &dims, &[Context], &dev_h).unwrap();
                let (rd_r, rh_r) = match (&mut rd, &mut rh) {
                    (Some(a), Some(b)) => {
                        a.replan(pd).unwrap();
                        b.replan(ph).unwrap();
                        (a, b)
                    }
                    _ => {
                        let mut a = tessera_run::open(pd.clone(), &settings).unwrap();
                        let mut b = tessera_run::open(ph.clone(), &settings).unwrap();
                        a.load_weight(0, &w0).unwrap();
                        for (i, t) in raw.iter().enumerate().skip(1) {
                            let w = Weight::Floats(t.clone());
                            a.load_weight(i as u32, &w).unwrap();
                            b.load_weight((i - 1) as u32, &w).unwrap();
                        }
                        (rd.insert(a), rh.insert(b))
                    }
                };
                rd_r.bind_all(&bd);
                rh_r.bind_all(&bh);
                let vd: Vec<_> = feeds.iter().map(Tensor::view).collect();
                let od = rd_r.run(&vd).unwrap();
                feeds.push(ple_t.clone());
                let vh: Vec<_> = feeds.iter().map(Tensor::view).collect();
                let oh = rh_r.run(&vh).unwrap();
                assert_eq!(oh.len(), od.len(), "{name}");
                for (a, b) in oh.iter().zip(&od) {
                    assert_eq!(a.bytes(), b.bytes(), "{name} output parity");
                }
            }
        }
    }
}
