use tessera_graph::{Op, Pairs, Role, Stage};
use tessera_interp::{Store, Tensor, run, run_kept};
use tessera_models_core::Stack;
use tessera_models_moe::mla::{Config, Index, Moe, program, stepper};
use tessera_testkit::{Noise, weights};

/// Indexer RoPE distinguishes keys by position.
#[test]
fn indexer_rotates_prefix() {
    let mut cfg = Config {
        stack: Stack::sized([4, 8, 1, 1, 4, 4], 1, 6),
        dense_layers: 1,
        nope: 4,
        rope: 4,
        rope_theta: 10.0,
        rope_scale: None,
        q_latent: 4,
        latent: 4,
        dense_ffn: 4,
        experts: 2,
        top_k: 1,
        route_scale: 1.0,
        index: Some(Index {
            heads: 1,
            dim: 8,
            keep: 1,
            every: 1,
            rope_interleave: true,
        }),
        eps: 1e-5,
        multimodal: false,
        tree_verify: false,
    };
    let g = program::<Moe>(&cfg);
    let ropes = |g: &tessera_graph::Graph, want: Pairs| {
        g.nodes
            .iter()
            .filter(|n| {
                matches!(
                    &n.op,
                    Op::Row(r) if r.0.iter().any(|s| matches!(s, Stage::Rope { pairs, .. } if *pairs == want))
                )
            })
            .count()
    };
    // Attention and indexer each rotate queries and keys.
    assert_eq!(ropes(&g, Pairs::Adjacent), 4);
    cfg.index.as_mut().unwrap().rope_interleave = false;
    assert_eq!(ropes(&program::<Moe>(&cfg), Pairs::Halves), 2);

    // Every position shares the same unrotated index key.
    let mut ws = Vec::with_capacity(g.weights.len());
    for w in &g.weights {
        let shape: Vec<usize> =
            w.ty.shape
                .0
                .iter()
                .map(|e| e.value(&g.dims, &|_| None).unwrap() as usize)
                .collect();
        let n: usize = shape.iter().product();
        let mut data = vec![0.0f32; n];
        let last = w.path.last().map(|s| format!("{s:?}")).unwrap_or_default();
        let full = format!("{:?}", w.path);
        if full.contains("embed") {
            for t in 0..4 {
                data[t * 8] = 1.0;
                if t == 1 {
                    data[t * 8 + 1] = 1.0;
                }
            }
        } else if full.contains("k_bias") {
            data[0] = 1.0;
        } else if last.contains("norm") && !full.contains("k_norm") {
            data.fill(1.0);
        } else if full.contains("q_a") || full.contains("wq") || full.contains("weights") {
            data[0] = 1.0;
        } else if full.contains("kv_a") {
            data[1] = 1.0;
        } else if full.contains("kv_b") {
            data[4 * 4] = 1.0;
        } else if full.contains("head") {
            data[8 + 2] = 1.0;
        } else if full.contains("\"o\"") {
            data[2 * 4] = 1.0;
        }
        ws.push(Tensor::f32(shape, data));
    }
    let toks = Tensor::u32(vec![1, 6], vec![0, 0, 0, 0, 0, 1]);
    let pos = Tensor::u32(vec![1, 6], vec![0, 1, 2, 3, 4, 5]);
    let out = run(&g, &ws, 0, &[toks, pos]).unwrap();
    let logits = out[0].floats().unwrap();
    // Position 5 must attend to position 5, not position 0.
    let pos5_tok1 = logits[5 * 4 + 1];
    assert!(
        pos5_tok1 > 0.5,
        "expected RoPE indexer to pick pos 5, got logit {pos5_tok1}"
    );
}

/// Multimodal MLA splices visual rows in forward and stepper.
#[test]
fn multimodal_splices_visual() {
    let mut cfg = Config::glm53_small();
    let plain = program::<Moe>(&cfg);
    cfg.multimodal = true;
    let fwd = program::<Moe>(&cfg);
    let step = stepper::<Moe>(&cfg);
    let roles: Vec<Role> = step.entries[0].inputs.iter().map(|p| p.role).collect();
    assert_eq!(
        roles,
        [
            Role::Tokens,
            Role::Positions,
            Role::Slots,
            Role::Visual,
            Role::VisualMask
        ]
    );
    let ws = weights(&fwd, &mut Noise(7));
    let hidden = cfg.stack.hidden as usize;
    let ctx = 4usize;
    let pos: Vec<u32> = (0..ctx as u32).collect();
    let base = run(
        &plain,
        &ws,
        0,
        &[
            Tensor::u32(vec![1, ctx], vec![1, 2, 3, 4]),
            Tensor::u32(vec![1, ctx], pos.clone()),
        ],
    )
    .unwrap();
    let zeros = Tensor::f32(vec![1, ctx, hidden], vec![0.0; ctx * hidden]);
    let ones = Tensor::f32(vec![1, ctx, 1], vec![1.0; ctx]);
    let same = run(
        &fwd,
        &ws,
        0,
        &[
            Tensor::u32(vec![1, ctx], vec![1, 2, 3, 4]),
            Tensor::u32(vec![1, ctx], pos.clone()),
            zeros,
            ones,
        ],
    )
    .unwrap();
    assert_eq!(same[0].floats().unwrap(), base[0].floats().unwrap());

    let mut vis = vec![0.0f32; ctx * hidden];
    vis[hidden..2 * hidden].fill(1.5);
    let mask = vec![1.0f32, 0.0, 1.0, 1.0];
    let a = run(
        &fwd,
        &ws,
        0,
        &[
            Tensor::u32(vec![1, ctx], vec![1, 2, 3, 4]),
            Tensor::u32(vec![1, ctx], pos.clone()),
            Tensor::f32(vec![1, ctx, hidden], vis.clone()),
            Tensor::f32(vec![1, ctx, 1], mask.clone()),
        ],
    )
    .unwrap();
    let b = run(
        &fwd,
        &ws,
        0,
        &[
            Tensor::u32(vec![1, ctx], vec![1, 9, 3, 4]),
            Tensor::u32(vec![1, ctx], pos.clone()),
            Tensor::f32(vec![1, ctx, hidden], vis.clone()),
            Tensor::f32(vec![1, ctx, 1], mask.clone()),
        ],
    )
    .unwrap();
    assert_eq!(a[0].floats().unwrap(), b[0].floats().unwrap());
    assert_ne!(a[0].floats().unwrap(), base[0].floats().unwrap());

    let mut store = Store::default();
    let s = run_kept(
        &step,
        &ws,
        &mut store,
        0,
        &[
            Tensor::u32(vec![ctx], vec![1, 2, 3, 4]),
            Tensor::u32(vec![ctx], pos),
            Tensor::u32(vec![ctx], vec![0; ctx]),
            Tensor::f32(vec![ctx, hidden], vis),
            Tensor::f32(vec![ctx, 1], mask),
        ],
    )
    .unwrap();
    let (fl, sl) = (a[0].floats().unwrap(), s[1].floats().unwrap());
    for (x, y) in fl.iter().zip(sl) {
        assert!((x - y).abs() < 1e-4, "fwd {x} != step {y}");
    }
}

/// DFly2 config parsing and TP=2 sharding.
#[test]
fn dfly_shards() {
    use tessera_graph::{Parts, verify};
    use tessera_models_core::keys::{Keys, Offered};
    use tessera_models_moe::hy4::Config as Hy4Config;
    use tessera_models_moe::hy4::dfly::{DflyConfig, shard, stepper};

    let target = Hy4Config::hy4_small();
    let empty = [Offered::parse("config.json", "{}").unwrap()];
    let mut keys = Keys::new(&empty);
    assert!(DflyConfig::read(&mut keys, &target, 3).is_none());

    let json = r#"{
        "dfly_num_hidden_layers": 2,
        "dfly_target_kv_layers": [25, 29],
        "dfly_mask_token_id": 120009,
        "dfly_intermediate_size": 64,
        "dfly_context_local_window": null,
        "dfly_target_index_topk": 2048
    }"#;
    let offered = [Offered::parse("config.json", json).unwrap()];
    let mut keys = Keys::new(&offered);
    let parsed = DflyConfig::read(&mut keys, &target, 3).expect("dfly config");
    assert_eq!(parsed.target_kv_layers, vec![25, 29]);
    assert_eq!(
        (
            parsed.layers,
            parsed.mask_token,
            parsed.intermediate,
            parsed.window
        ),
        (2, 120_009, 64, 2048)
    );

    let c = DflyConfig::small();
    let g = stepper(&c);
    verify(&g).expect("dfly stepper verifies");
    let parts = Parts::even(2);
    let sharded = shard(&g, &parts, &|_, _, _, _| true, false).expect("dfly shards tp=2");
    verify(&sharded.graph).expect("sharded dfly verifies");
}

#[test]
fn glm53_tp3_ragged() {
    use tessera_graph::{Parts, PathSeg, Placement, verify};
    use tessera_graph_passes::{MoeShard, shard_mode};
    use tessera_models_moe::mla::RotatedMoe;
    let cfg = Config {
        stack: Stack::sized([154_880, 6_144, 2, 64, 256, 2_048], 1, 64),
        dense_layers: 1,
        nope: 192,
        rope: 64,
        rope_theta: 1_000_000.0,
        rope_scale: None,
        q_latent: 2_048,
        latent: 512,
        dense_ffn: 12_288,
        experts: 256,
        top_k: 8,
        route_scale: 2.5,
        index: None,
        eps: 1e-5,
        multimodal: false,
        tree_verify: false,
    };
    let g = stepper::<RotatedMoe>(&cfg);
    let parts = Parts::even(3);
    let trellis = |_: u32, shape: &[usize], axis: usize, count: usize| {
        shape.len() < 2 || (shape.len() == 3 && axis == 0) || count.is_multiple_of(128)
    };
    let sharded = shard_mode(&g, &parts, &trellis, MoeShard::Tp).expect("glm53 tp=3");
    verify(&sharded.graph).expect("glm53 tp=3 verifies");
    let counts = |name: &str| {
        let w = sharded
            .graph
            .weights
            .iter()
            .find(|w| PathSeg::dotted(&w.path) == name)
            .unwrap_or_else(|| panic!("missing {name}"));
        let Placement::Split { axis, groups } = w.ty.placement else {
            panic!("{name} stayed {:?}", w.ty.placement);
        };
        let whole = w.ty.shape.0[axis as usize]
            .value(&sharded.graph.dims, &|_| None)
            .unwrap() as usize;
        parts.split_counts(whole, groups).unwrap()
    };
    assert_eq!(counts("attn.0.q_b"), vec![5120, 5632, 5632]);
    assert_eq!(counts("attn.0.kv_b"), vec![8960, 9856, 9856]);
    assert_eq!(counts("attn.0.o"), vec![5120, 5632, 5632]);
    assert_eq!(counts("dense.0.gate"), vec![4096, 4096, 4096]);
    assert_eq!(counts("moe.0.gate"), vec![640, 640, 768]);
    assert_eq!(counts("moe.0.down"), vec![640, 640, 768]);
    assert_eq!(counts("moe.0.shared.gate"), vec![640, 640, 768]);
    assert_eq!(counts("head"), vec![51584, 51584, 51712]);
}

#[test]
fn rotated_moe_gauge_taps() {
    use tessera_graph::{Parts, PathSeg, verify};
    use tessera_graph_passes::{MoeShard, shard_mode};
    use tessera_models_moe::mla::RotatedMoe;
    let mut cfg = Config {
        stack: Stack::sized([32, 128, 2, 2, 16, 128], 1, 8),
        nope: 8,
        rope: 8,
        q_latent: 16,
        latent: 16,
        dense_ffn: 128,
        experts: 2,
        top_k: 1,
        route_scale: 1.0,
        eps: 1e-5,
        ..Config::deepseek_small()
    };
    let plain_g = stepper::<RotatedMoe>(&cfg);
    cfg.stack.taps = vec![2, 1002];
    let tap_g = stepper::<RotatedMoe>(&cfg);
    verify(&tap_g).expect("gauge tap mla stepper verifies");
    let parts = Parts::even(2);
    let sharded = shard_mode(&tap_g, &parts, &|_, _, _, _| true, MoeShard::Tp)
        .expect("gauge tap mla shards tp=2");
    verify(&sharded.graph).expect("sharded gauge tap mla verifies");

    let ws = weights(&plain_g, &mut Noise(42));
    let signs_idx = plain_g
        .weights
        .iter()
        .position(|w| PathSeg::dotted(&w.path) == "moe.0.signs_in")
        .expect("moe.0.signs_in");
    let signs = ws[signs_idx].floats().unwrap();
    let toks = Tensor::u32(vec![2], vec![3, 7]);
    let pos = Tensor::u32(vec![2], vec![0, 1]);
    let slots = Tensor::u32(vec![2], vec![0, 0]);
    let mut base_store = Store::default();
    let base_out = run_kept(
        &plain_g,
        &ws,
        &mut base_store,
        0,
        &[toks.clone(), pos.clone(), slots.clone()],
    )
    .unwrap();
    let mut tap_store = Store::default();
    let tap_out = run_kept(&tap_g, &ws, &mut tap_store, 0, &[toks, pos, slots]).unwrap();
    assert_eq!(base_out[1].floats().unwrap(), tap_out[1].floats().unwrap());
    let taps = tap_out[2].floats().unwrap();
    assert_eq!(taps.len(), 2 * 256);
    for row in 0..2 {
        let plain = &taps[row * 256..row * 256 + 128];
        let gauge = &taps[row * 256 + 128..(row + 1) * 256];
        let mut want: Vec<f32> = plain
            .iter()
            .zip(signs.iter())
            .map(|(&x, &s)| x * s)
            .collect();
        let mut len = 1;
        while len < 128 {
            for base in (0..128).step_by(len * 2) {
                for j in 0..len {
                    let (a, b) = (want[base + j], want[base + j + len]);
                    want[base + j] = a + b;
                    want[base + j + len] = a - b;
                }
            }
            len *= 2;
        }
        let scale = 1.0 / 128.0f32.sqrt();
        for (i, (&got, &w)) in gauge.iter().zip(want.iter()).enumerate() {
            let diff = (got - w * scale).abs();
            assert!(
                diff < 1e-4,
                "row {row} col {i}: got {got}, want {}",
                w * scale
            );
        }
    }
}
