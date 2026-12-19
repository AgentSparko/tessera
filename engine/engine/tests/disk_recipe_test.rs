//! Recipe-scoped disk KV prefix cache isolation.

use tessera_engine::kv::{KvConfig, StoreStats};
use tessera_engine::testing::{open_engine, run_reuse, toy_decoder};
use tessera_engine::{Graph, Pick, Tensor};
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Compute, Pins, Recipe, Settings, kept};
use tessera_testkit::Scratch;

fn ssd_run(
    (g, w, prompt): (&Graph, &[Tensor], &[u32]),
    recipe: &Recipe,
    store: &KvConfig,
) -> (Vec<u32>, StoreStats) {
    let cpu = Settings {
        backend: Pick::Cpu,
        ..Settings::default()
    };
    let mut e = open_engine(g, w, 64, recipe, &cpu);
    e.set_kv_store(store).unwrap();
    let (toks, _) = run_reuse(&mut e, prompt, 3);
    let st = e.kv_store_stats().unwrap();
    (toks, st)
}

#[test]
fn disk_recipe_isolation() {
    let (g, w) = toy_decoder(2, 64, 71);
    let base = Recipe {
        kept: &kept::PAGED16,
        ..Recipe::default()
    };
    let prompt: Vec<u32> = (0..35).map(|i| 1 + i % 7).collect();
    let bf16 = Recipe {
        compute: Compute::Bf16,
        ..base.clone()
    };
    let act = Recipe {
        pins: Pins {
            activations: BF16_FORM,
            ..base.pins.clone()
        },
        ..base.clone()
    };
    let mut mixed_a = base.clone();
    mixed_a.pins.mixed.insert("w0".into(), vec![2, 4]);
    let mut mixed_b = base.clone();
    mixed_b.pins.mixed.insert("w0".into(), vec![4, 2]);
    let dir = Scratch::new("disk-recipe");
    let spec = format!("ssd:{},size=16M,persist=on,keep=all", dir.display());
    let store = KvConfig::parse(&spec).unwrap();
    let case = (&g, w.as_slice(), prompt.as_slice());
    let (bf16_toks, s1) = ssd_run(case, &bf16, &store);
    assert!(s1.saves > 0 && s1.hits == 0);
    let (exact_toks, s2) = ssd_run(case, &base, &store);
    assert!(s2.hits == 0 && s2.saves > 0);
    for (recipe, want) in [(&base, &exact_toks), (&bf16, &bf16_toks)] {
        let (toks, st) = ssd_run(case, recipe, &store);
        assert!(st.hits > 0 && st.saves == 0 && &toks == want);
    }
    let (_, s3) = ssd_run(case, &act, &store);
    assert!(s3.hits == 0 && s3.saves > 0);
    let (ma_toks, s4) = ssd_run(case, &mixed_a, &store);
    assert!(s4.hits == 0 && s4.saves > 0);
    let (ma_hit, s5) = ssd_run(case, &mixed_a, &store);
    assert!(s5.hits > 0 && s5.saves == 0 && ma_hit == ma_toks);
    let (_, s6) = ssd_run(case, &mixed_b, &store);
    assert!(s6.hits == 0 && s6.saves > 0);
    let mut calibrated = base;
    for (scale, hit) in [(0.125, false), (0.25, false), (0.125, true)] {
        std::sync::Arc::make_mut(&mut calibrated.pins.input_scales).insert("w0".into(), scale);
        let (_, stats) = ssd_run(case, &calibrated, &store);
        assert_eq!(stats.hits > 0, hit);
        assert_eq!(stats.saves == 0, hit);
    }
}
