use super::{
    BridgeConfig, Config, ConvConfig, MarkovConfig, SelectorConfig, TargetSpec, TieredHeadConfig,
    stepper, stepper_host_embed, stepper_rotated, stepper_rotated_host_embed,
};
use tessera_graph::Role;
use tessera_interp::{Store, Tensor, run_kept};
use tessera_trace::Norm;

#[test]
fn host_embed_parity() {
    let spec = TargetSpec {
        vocab: 32,
        hidden: 16,
        layers: 2,
        tied: false,
    };
    let mut dspark = Config::toy(&spec, 7, 31, 1, 32);
    (dspark.causal, dspark.sample_from_anchor) = (true, true);
    dspark.markov = Some(MarkovConfig {
        rank: 8,
        confidence: Some(true),
    });
    let mut df2 = Config::toy(&spec, 4, 31, 1, 32);
    df2.embed_norm = true;
    df2.conv = Some(ConvConfig {
        taps: 2,
        group_size: 4,
    });
    df2.selector = Some(SelectorConfig {
        rank: 8,
        top_k: 4,
        svd_rank: None,
    });
    let plain = Config::toy(&spec, 4, 31, 1, 32);
    let mut bridged = Config::toy(&spec, 4, 31, 1, 32);
    bridged.bridge = Some(BridgeConfig {
        code_size: 4,
        rank: 8,
        top_k: 4,
        eps: 1e-5,
    });
    let mut tiered = Config::toy(&spec, 4, 31, 1, 32);
    tiered.tiered_head = Some(TieredHeadConfig {
        hi_dim: 8,
        lo_dim: 8,
    });
    let rot_spec = TargetSpec {
        vocab: 32,
        hidden: 128,
        layers: 2,
        tied: false,
    };
    let mut rot = Config::toy(&rot_spec, 4, 31, 1, 32);
    (
        rot.stack.heads,
        rot.kv_heads,
        rot.stack.head_dim,
        rot.stack.ffn,
    ) = (4, 4, 32, 256);
    for (c, gd, gh) in [
        (
            &dspark,
            stepper::<Norm>(&dspark),
            stepper_host_embed::<Norm>(&dspark),
        ),
        (
            &plain,
            stepper::<()>(&plain),
            stepper_host_embed::<()>(&plain),
        ),
        (
            &df2,
            stepper::<Norm>(&df2),
            stepper_host_embed::<Norm>(&df2),
        ),
        (
            &bridged,
            stepper::<Norm>(&bridged),
            stepper_host_embed::<Norm>(&bridged),
        ),
        (
            &tiered,
            stepper::<Norm>(&tiered),
            stepper_host_embed::<Norm>(&tiered),
        ),
        (
            &rot,
            stepper_rotated::<Norm>(&rot),
            stepper_rotated_host_embed::<Norm>(&rot),
        ),
    ] {
        assert!(tessera_graph::verify(&gh).is_ok());
        assert_eq!(gh.weights.len() + 1, gd.weights.len());
        assert_eq!(gh.entries[0].inputs.last().unwrap().role, Role::Ple);
        let ws = tessera_testkit::weights(&gd, &mut tessera_testkit::Noise(5));
        let (mut st, emb) = (
            [Store::default(), Store::default()],
            ws[0].floats().unwrap(),
        );
        let (b, h, tw) = (
            c.block_size as usize,
            c.stack.hidden as usize,
            c.tap_width() as usize,
        );
        let mut toks = vec![5u32];
        toks.extend(std::iter::repeat_n(c.mask_token, b - 1));
        let ple_v: Vec<f32> = toks
            .iter()
            .flat_map(|&t| &emb[t as usize * h..(t as usize + 1) * h])
            .copied()
            .collect();
        let bp: Vec<u32> = (4..4 + b).map(|x| x as u32).collect();
        let kp: Vec<u32> = (0..4 + b).map(|x| x as u32).collect();
        let taps = (0..4 * tw).map(|i| (i as f32 * 0.03).sin()).collect();
        let mut feeds = vec![
            Tensor::u32(vec![b], toks),
            Tensor::u32(vec![b], bp.clone()),
            Tensor::u32(vec![b], vec![0; b]),
            Tensor::u32(vec![b], bp),
            Tensor::f32(vec![4, tw], taps),
            Tensor::u32(vec![4 + b], kp),
            Tensor::u32(vec![4 + b], vec![0; 4 + b]),
        ];
        let od = run_kept(&gd, &ws, &mut st[0], 0, &feeds).unwrap();
        feeds.push(Tensor::f32(vec![b, h], ple_v));
        let oh = run_kept(&gh, &ws[1..], &mut st[1], 0, &feeds).unwrap();
        assert_eq!(oh.len(), od.len());
        assert!(oh.iter().zip(&od).all(|(a, b)| a.bytes() == b.bytes()));
    }
}

#[test]
fn d2t_stepper_runs() {
    let spec = TargetSpec {
        vocab: 64,
        hidden: 128,
        layers: 2,
        tied: false,
    };
    let mut cfg = Config::toy(&spec, 4, 63, 1, 32);
    cfg.stack.head_dim = 32;
    cfg.kv_heads = 4;
    cfg.stack.ffn = 128;
    cfg.tied = false;
    cfg.draft_vocab = Some(16);
    let gd = stepper::<Norm>(&cfg);
    let gh = stepper_host_embed::<Norm>(&cfg);
    let gr = stepper_rotated::<Norm>(&cfg);
    for g in [&gd, &gh, &gr] {
        assert!(tessera_graph::verify(g).is_ok());
        assert!(
            g.dims.iter().any(
                |d| d.name == tessera_graph::DimName::named("DraftVocab") && d.size.max() == 16
            )
        );
    }
    let ws = tessera_testkit::weights(&gd, &mut tessera_testkit::Noise(7));
    let mut st = Store::default();
    let bp: Vec<u32> = (4..8).collect();
    let kp: Vec<u32> = (0..8).collect();
    let taps = (0..4 * cfg.tap_width() as usize)
        .map(|i| (i as f32 * 0.02).sin())
        .collect();
    let feeds = vec![
        Tensor::u32(vec![4], vec![5, 63, 63, 63]),
        Tensor::u32(vec![4], bp.clone()),
        Tensor::u32(vec![4], vec![0; 4]),
        Tensor::u32(vec![4], bp),
        Tensor::f32(vec![4, cfg.tap_width() as usize], taps),
        Tensor::u32(vec![8], kp),
        Tensor::u32(vec![8], vec![0; 8]),
    ];
    let out = run_kept(&gd, &ws, &mut st, 0, &feeds).unwrap();
    let ids: Vec<u32> = out[0]
        .bytes()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect();
    assert_eq!(ids.len(), 3);
    assert!(ids.iter().all(|&id| id < 16));
    cfg.selector = Some(SelectorConfig {
        rank: 8,
        top_k: 4,
        svd_rank: None,
    });
    let (gs, gsh) = (stepper::<Norm>(&cfg), stepper_host_embed::<Norm>(&cfg));
    assert!(tessera_graph::verify(&gs).is_ok() && tessera_graph::verify(&gsh).is_ok());
    assert!(
        tessera_models_core::dflash_shard::shard(
            &gs,
            &tessera_graph::Parts::even(2),
            &|_, _, _, _| true,
        )
        .is_ok()
    );
    let w_s = tessera_testkit::weights(&gs, &mut tessera_testkit::Noise(9));
    let mut s_f = feeds.clone();
    s_f.push(Tensor::u32(vec![1], vec![16]));
    let os = run_kept(&gs, &w_s, &mut Store::default(), 0, &s_f).unwrap();
    let cands: Vec<u32> = os[0]
        .bytes()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect();
    assert_eq!(cands.len(), 12);
    assert!(cands.iter().all(|&id| id < 16));
}

/// Ling-3.2-Flash DFlash2 drafter config (`ling32-dflash2-cfgfix`).
#[test]
fn ling32_dflash2_reads_config() {
    use super::{SelectorConfig, TargetSpec};
    use tessera_models_core::keys::{Keys, Offered};
    let json = r#"{"architectures":["DFlash2DraftModel"],"model_type":"qwen3","block_size":8,"hidden_size":4096,"intermediate_size":12288,"num_hidden_layers":5,"num_attention_heads":32,"num_key_value_heads":8,"head_dim":128,"vocab_size":157184,"num_target_layers":72,"tie_word_embeddings":false,"dtype":"bfloat16","rms_norm_eps":1e-6,"rope_parameters":{"rope_theta":6000000,"rope_type":"default"},"dflash_config":{"block_size":8,"conv_group_size":16,"conv_kernel_size":2,"cross_depth_mixer_layers":0,"mask_token_id":156894,"selector_rank":256,"selector_top_k":16,"target_layer_ids":[1,18,35,52,70]}}"#;
    let target = TargetSpec {
        vocab: 157_184,
        hidden: 4096,
        layers: 72,
        tied: false,
    };
    let offer = Offered::parse("config.json", json).unwrap();
    let mut keys = Keys::new(std::slice::from_ref(&offer));
    let cfg = Config::read(&mut keys, &target, 1, 65_536);
    keys.finish().unwrap();
    assert_eq!(
        (cfg.block_size, cfg.draft_len(), cfg.mask_token),
        (8, 7, 156_894)
    );
    assert_eq!((cfg.target_hidden, cfg.tap_width()), (4096, 20_480));
    assert_eq!(
        (cfg.stack.vocab, cfg.stack.hidden, cfg.stack.layers),
        (157_184, 4096, 5)
    );
    assert_eq!(
        (
            cfg.stack.heads,
            cfg.kv_heads,
            cfg.stack.head_dim,
            cfg.stack.ffn
        ),
        (32, 8, 128, 12_288)
    );
    assert_eq!(
        (cfg.rope_theta, cfg.eps, cfg.tied, cfg.causal),
        (6_000_000.0, 1e-6, false, false)
    );
    assert_eq!(cfg.target_layers, vec![1, 18, 35, 52, 70]);
    assert_eq!(cfg.tap_layers(), vec![2, 19, 36, 53, 71]);
    assert_eq!(
        cfg.conv,
        Some(ConvConfig {
            taps: 2,
            group_size: 16
        })
    );
    assert_eq!(
        cfg.selector,
        Some(SelectorConfig {
            rank: 256,
            top_k: 16,
            svd_rank: None
        })
    );
    assert!(cfg.sliding_window.is_none() && cfg.bridge.is_none() && cfg.markov.is_none());
    tessera_graph::verify(&stepper::<Norm>(&cfg)).unwrap();
}
