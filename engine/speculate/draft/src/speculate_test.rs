use crate::speculate::{Drafter, SharedSum};
use tessera_engine::testing::float_weights;
use tessera_engine::{Recipe, Settings};
use tessera_graph::{DType, Graph};
use tessera_lower::Weight;
use tessera_models::dflash::TargetSpec;
use tessera_run::{AddNorm, Error as RunError, Sum};
use tessera_testkit::{Noise, weights};

pub(crate) fn spec(vocab: u64, hidden: u64, layers: u64, tied: bool) -> TargetSpec {
    TargetSpec {
        vocab,
        hidden,
        layers,
        tied,
    }
}

/// A loaded DFlash drafter with mask token 0.
pub(crate) fn loaded(g: &Graph, ctx: usize, block: usize, seed: u64, s: &Settings) -> Drafter {
    let mut dr = Drafter::open(g.clone(), ctx, block, 0, &Recipe::default(), s).unwrap();
    dr.load(&float_weights(g, seed)).unwrap();
    dr
}

struct StubSum;

impl Sum for StubSum {
    fn sum(&mut self, _: u64, _: u64, _: usize, _: DType) -> Result<(), RunError> {
        Ok(())
    }

    fn sum_add_norm(&mut self, _: AddNorm) -> Result<bool, RunError> {
        Ok(true)
    }
}

#[test]
fn sum_add_norm() {
    let [mut a, _] = SharedSum::share::<2>(Box::new(StubSum));
    let args = AddNorm {
        from: 0,
        resid: 0,
        weight: 0,
        out: 0,
        save: None,
        rows: 1,
        width: 16,
        eps: 1e-5,
        wire: DType::Fp8,
        w_bf16: true,
        io_bf16: false,
        resid_bf16: false,
        out_bf16: false,
        save_bf16: false,
        ar_round_bf16: false,
        plus_one: false,
    };
    assert!(a.sum_add_norm(args).unwrap());
}

#[test]
fn warm_drafter_plans() {
    use crate::speculate::TapJob;
    use tessera_engine_hooks::TapsIn;
    use tessera_models::dflash;

    let spec = spec(16, 16, 2, true);
    let open = |block: usize, seed| {
        let g = dflash::stepper::<()>(&dflash::Config::toy(&spec, block as u64, 0, 4, 32));
        let mut dr = loaded(&g, 32, block, seed, &Settings::default());
        dr.warm(16).unwrap();
        dr
    };
    let mut dr = open(4, 31);
    let warmed = dr.cached_plans();
    let width = dr.tap_width();
    let wants = dr.draft_wants();
    let taps4 = vec![0.1f32; 4 * width];
    let taps12 = vec![0.1f32; 12 * width];
    // Rejected tap launches must not mutate tap_stats.
    assert!(matches!(
        dr.run_taps(0, 1, 2, 0, TapsIn::Host(&[]), wants),
        Err(tessera_engine_hooks::Error::Rows)
    ));
    assert_eq!(dr.tap_stats(), (0, 0));
    dr.run_taps(0, 1, 4, 0, TapsIn::Host(&taps4), wants)
        .unwrap();
    dr.run_taps(0, 1, 12, 0, TapsIn::Host(&taps12), wants)
        .unwrap();
    let jobs: Vec<_> = (0..4u32)
        .map(|slot| TapJob {
            slot,
            anchor: 1,
            start: 4,
            ctx_pos: 0,
            taps: TapsIn::Host(&taps4),
            gumbel: None,
        })
        .collect();
    dr.run_taps_batch(&jobs, wants).unwrap();
    assert_eq!(dr.tap_stats(), (32, 12));
    assert_eq!(dr.cached_plans(), warmed);

    // Non-power-of-two block size warms runtime next-power-of-two buckets.
    let mut dr6 = open(6, 37);
    let warmed6 = dr6.cached_plans();
    let taps8 = vec![0.1f32; 8 * dr6.tap_width()];
    dr6.run_taps(0, 1, 8, 0, TapsIn::Host(&taps8), dr6.draft_wants())
        .unwrap();
    assert_eq!(dr6.cached_plans(), warmed6);
}

#[test]
fn drafter_embed_parity() {
    use crate::speculate::TapJob;
    use tessera_engine::form::{BF16_FORM, F32_FORM, FP8_FORM};
    use tessera_engine::{PleConfig, PleRowFormat, PleRowFormat as Fmt, PleStore};
    use tessera_engine_hooks::{Error, PleShard, PleTable, TapsIn};
    use tessera_graph::Role;
    use tessera_interp::Tensor;
    use tessera_lower::Pins;
    use tessera_lower::form::Spot;
    use tessera_models::dflash::{self, MarkovConfig};
    use tessera_speculate_core::ple::PleRound::{Bf16Cuda, Bf16Hw, Bf16Soft, Fp8Soft};
    use tessera_speculate_core::ple::round_ple;
    use tessera_trace::Norm;

    let mut cfg = dflash::Config::toy(&spec(32, 16, 2, false), 7, 31, 2, 32);
    (cfg.causal, cfg.sample_from_anchor, cfg.sliding_window) = (true, true, Some(4));
    cfg.markov = Some(MarkovConfig {
        rank: 8,
        confidence: Some(true),
    });
    let (gd, gh) = (
        dflash::stepper::<Norm>(&cfg),
        dflash::stepper_host_embed::<Norm>(&cfg),
    );
    let mut raw = weights(&gd, &mut Noise(41));
    // Non-BF16-exact F32 values and signed NaNs verify activation rounding parity.
    let mut emb_f32 = raw[0].floats().unwrap().to_vec();
    for (i, v) in emb_f32.iter_mut().enumerate() {
        *v += if i % 2 == 0 {
            257.0 / 256.0
        } else {
            -1.0 / 3.0
        };
    }
    emb_f32[6 * 16] = f32::from_bits(0x7fff_ffff);
    emb_f32[6 * 16 + 1] = -f32::NAN;
    // Software rounding matches ROCm and pre-Ada CUDA.
    let qnan = [f32::from_bits(0x7fff_ffff), 1.0];
    // Host and CUDA treat a BF16 signaling NaN differently.
    let snan = [f32::from_bits(0x7f81_0000), -f32::NAN];
    let nans = [f32::NAN, -f32::NAN];
    let rounds = [
        (qnan, Fmt::F32, Bf16Soft, 0, (-0.0f32).to_bits()),
        (snan, Fmt::Bf16, Bf16Hw, 0, 0x7fc0_0000),
        (snan, Fmt::Bf16, Bf16Cuda, 1, 0x7fff_0000),
        (nans, Fmt::F32, Fp8Soft, 0, 480.0f32.to_bits()),
        (nans, Fmt::F32, Fp8Soft, 1, (-480.0f32).to_bits()),
    ];
    for (v, fmt, how, at, want) in rounds {
        let got = round_ple(Tensor::f32(vec![1, 2], v.to_vec()), fmt, how);
        assert_eq!(got.floats().unwrap()[at].to_bits(), want);
    }
    raw[0] = Tensor::f32(raw[0].shape.clone(), emb_f32.clone());
    let emb_bytes: Vec<u8> = emb_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
    let f32_path = tessera_testkit::stage("dflash-ple-f32.bin", &emb_bytes);
    let short_path = tessera_testkit::stage("dflash-ple-short.bin", &emb_bytes[..32]);
    let ple_f32 = PleConfig::direct(f32_path.clone(), 0, PleRowFormat::F32, 32, 16, 16);
    let wd: Vec<_> = raw.into_iter().map(Weight::Floats).collect();
    let mut scoped = Pins::all(F32_FORM);
    scoped.spots.push(Spot {
        at: "head".into(),
        activations: Some(BF16_FORM),
        kept: None,
        sites: Default::default(),
    });
    let recipes = [
        (Pins::all(F32_FORM).activations(BF16_FORM), 5u32),
        (scoped, 5u32),
        (Pins::all(F32_FORM).activations(FP8_FORM), 6u32),
    ];
    for settings in tessera_run_device::testing::runs() {
        for (ri, (pins, anchor)) in recipes.iter().enumerate() {
            let recipe = Recipe {
                pins: pins.clone(),
                ..Recipe::default()
            };
            let mut d_dev = Drafter::open(gd.clone(), 32, 7, 31, &recipe, &settings).unwrap();
            let mut d_host = Drafter::open(gh.clone(), 32, 7, 31, &recipe, &settings).unwrap();
            d_dev.set_causal(true);
            d_host.set_causal(true);
            if ri == 0 {
                assert!(!d_dev.has_ple() && d_host.has_ple());
                assert!(
                    d_dev
                        .set_ple(PleStore::open(ple_f32.clone()).unwrap())
                        .is_err()
                );
                let bad_v = PleConfig::direct(f32_path.clone(), 0, PleRowFormat::F32, 31, 16, 16);
                let bad_h = PleConfig::direct(f32_path.clone(), 0, PleRowFormat::F32, 32, 8, 16);
                let bad_e = PleConfig::direct(short_path.clone(), 0, PleRowFormat::F32, 32, 16, 16);
                let ngram = PleConfig::single(
                    PleTable {
                        shards: vec![PleShard::new(f32_path.clone(), 0, 32)],
                        format: PleRowFormat::F32,
                        multipliers: vec![3, 5],
                        offsets: vec![0],
                        vocab_sizes: vec![32],
                        token_map: None,
                        row_dim: None,
                        cache_rows: None,
                        trellis: None,
                    },
                    0,
                    16,
                    16,
                );
                let mut mapped = ple_f32.clone();
                mapped.tables[0].token_map = Some(vec![0; 32]);
                for bad in [bad_v, bad_h, bad_e, ngram, mapped] {
                    assert!(d_host.set_ple(PleStore::open(bad).unwrap()).is_err());
                }
            }
            d_dev.load(&wd).unwrap();
            d_host.load(&wd[1..]).unwrap();
            let (w, wants) = (d_dev.tap_width(), d_dev.draft_wants());
            let taps = vec![0.15f32; 8 * w];
            if ri == 0 {
                assert!(matches!(
                    d_host.run_taps(0, *anchor, 8, 0, TapsIn::Host(&taps), wants),
                    Err(Error::Port {
                        entry: 0,
                        role: Role::Ple
                    })
                ));
            }
            let mut store = PleStore::open(ple_f32.clone()).unwrap();
            store.prewarm_direct().unwrap();
            d_host.set_ple(store).unwrap();
            if ri == 0 {
                d_host.warm(8).unwrap();
            }
            let od = d_dev
                .run_taps(0, *anchor, 8, 0, TapsIn::Host(&taps), wants)
                .unwrap();
            let oh = d_host
                .run_taps(0, *anchor, 8, 0, TapsIn::Host(&taps), wants)
                .unwrap();
            let ((id_h, lp_h), (id_d, lp_d)) = (
                d_host.read_draft(&oh).unwrap(),
                d_dev.read_draft(&od).unwrap(),
            );
            assert_eq!(id_h, id_d);
            match (&lp_h, &lp_d) {
                (Some(a), Some(b)) => assert!(
                    a.iter()
                        .zip(b)
                        .all(|(x, y)| x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()))
                ),
                _ => assert_eq!(lp_h, lp_d),
            }
            if ri == 0 {
                let job = |slot, anchor, start, ctx_pos, rows: usize| TapJob {
                    slot,
                    anchor,
                    start,
                    ctx_pos,
                    taps: TapsIn::Host(&taps[..rows * w]),
                    gumbel: None,
                };
                let jobs = [job(0, 9, 10, 8, 2), job(1, 32, 6, 0, 6)];
                let bd = d_dev.run_taps_batch(&jobs, wants).unwrap();
                let bh = d_host.run_taps_batch(&jobs, wants).unwrap();
                assert_eq!(
                    d_host.read_draft_coupled(&bh, &[None, None]).unwrap(),
                    d_dev.read_draft_coupled(&bd, &[None, None]).unwrap()
                );
            }
        }
    }
}

#[test]
fn d2t_selector_runs() {
    use tessera_engine_hooks::gumbel::{GumbelKey, decode_logits, decode_logits_mapped};
    use tessera_engine_hooks::{Error, TapsIn};
    let mut sc = tessera_engine_hooks::sample::Sampling::default();
    (sc.temperature, sc.top_p, sc.seed) = (0.9, 0.95, Some(77));
    let key = GumbelKey {
        sampling: sc,
        think_phase: None,
        seed: 77,
        pos: 5,
        draft_temp_cap: None,
    };
    let (d2t, s) = ([2u32, 5, 7], [1.4f32, 2.3, 1.9, 0.8, 1.2, 2.5]);
    let mut full = vec![-1e9f32; 20];
    for r in 0..2 {
        for (j, &t) in d2t.iter().enumerate() {
            full[r * 10 + t as usize] = s[r * 3 + j];
        }
    }
    let m = decode_logits_mapped(&s, None, None, (2, false), &[Some(key)], Some(&d2t)).unwrap();
    let f = decode_logits(&full, None, None, (2, false), &[Some(key)]).unwrap();
    let g = decode_logits_mapped(&s, Some(&[1, 2]), None, (2, false), &[None], Some(&d2t)).unwrap();
    assert_eq!((&m[0].0, &g[0].0), (&f[0].0, &vec![5, 7]));
    assert!(decode_logits_mapped(&s, None, None, (2, false), &[None], Some(&[0, 1])).is_none());
    let mut cfg = tessera_models::dflash::Config::toy(&spec(64, 32, 2, false), 4, 63, 1, 16);
    (cfg.stack.head_dim, cfg.kv_heads, cfg.stack.ffn, cfg.tied) = (16, 2, 32, false);
    cfg.draft_vocab = Some(16);
    cfg.selector = Some(tessera_models::dflash::SelectorConfig {
        rank: 8,
        top_k: 4,
        svd_rank: None,
    });
    let dg = tessera_models::dflash::stepper::<()>(&cfg);
    let mut dr = loaded(&dg, 32, 4, 13, &Settings::default());
    let map: Vec<u32> = (0..16).map(|i| i * 3 + 1).collect();
    dr.set_d2t(map.clone()).unwrap();
    let (w, wants) = (dr.tap_width(), dr.draft_wants());
    let taps = vec![0.1f32; 4 * w];
    for anc in [4u32, 60u32] {
        let out = dr
            .run_taps(0, anc, 4, 0, TapsIn::Host(&taps), wants)
            .unwrap();
        let (toks, lp) = dr.read_draft(&out).unwrap();
        assert!(
            toks.len() == 3
                && lp.is_some_and(|v| v.len() == 3)
                && toks.iter().all(|t| map.contains(t))
        );
    }
    assert!(matches!(dr.d2t.remap(&mut [16u32]), Err(Error::Rows)));
    let empty = tessera_graph::Graph::new(Vec::new());
    let mut dm = crate::launch::D2tMap::new(&empty);
    assert!(matches!(dm.set(vec![0], &empty), Err(Error::Rows)));
}
