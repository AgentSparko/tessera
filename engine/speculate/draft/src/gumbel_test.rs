//! Shortlist Gumbel port attachment tests.

use crate::gumbel::attach_shortlist_gumbel;
use crate::speculate_test::{loaded, spec};
use tessera_engine::Settings;
use tessera_graph::{DType, DimName::Picks, Graph, Role, TensorType, verify};
use tessera_models::dflash;

fn shortlist_graph() -> Graph {
    let mut cfg = dflash::Config::toy(&spec(64, 32, 2, false), 4, 0, 4, 32);
    (cfg.causal, cfg.sample_from_anchor, cfg.markov_shortlist) = (true, true, 16);
    cfg.markov = Some(dflash::MarkovConfig {
        rank: 8,
        confidence: Some(true),
    });
    dflash::stepper::<()>(&cfg)
}

#[test]
fn attach_shortlist_gumbel_verifies() {
    let g = shortlist_graph();
    let mut attached = g.clone();
    assert!(attach_shortlist_gumbel(&mut attached, 4));
    assert!(verify(&attached).is_ok());
    let keys_ty = TensorType::new(vec![Picks.into(), 8u64.into()], DType::U32);
    for ei in 0..2 {
        let port = attached.entries[ei]
            .inputs
            .iter()
            .find(|p| p.role == Role::Keys)
            .expect("Keys port");
        assert_eq!(port.ty, keys_ty);
    }
    // Production open path now enables the Gumbel port.
    let dr = loaded(&g, 32, 4, 77, &Settings::default());
    assert!(dr.gumbel_port);
}

#[test]
fn attached_shortlist_walk_step() {
    let g = shortlist_graph();
    let mut attached = g.clone();
    assert!(attach_shortlist_gumbel(&mut attached, 4));
    let dev = tessera_lower::Device::default()
        .on(tessera_lower::Platform::preset("cuda", "sm_121").unwrap())
        .pinned(tessera_lower::Pins::default().activations(tessera_lower::form::BF16_FORM))
        .with_compute(tessera_lower::Compute::Bf16);
    let sizes = tessera_speculate_core::dflash_beam::cached_sizes(1, 16, 1);
    let plan = tessera_lower::lower(&attached, 1, &sizes, &dev).unwrap();
    let walks = plan
        .steps
        .iter()
        .filter(|s| s.kernel.name() == "cuda_dspark_shortlist_walk")
        .count();
    assert_eq!(walks, 1);
}
