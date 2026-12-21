//! Two uneven ranks on hardware this machine does not have.

use super::passes;
use crate::model::{Model, named};
use crate::pump::laps;
use crate::ranks::{Wire, spec};
use crate::stages::Setup;

#[test]
#[rustfmt::skip]
fn uneven_ranks_meet() {
    let specs = [spec("strix:3").unwrap(), spec("gb10:1").unwrap()];
    let strix = specs[0].platform();
    assert_eq!(strix.name, "Radeon 8060S");
    assert_eq!((strix.units, strix.limits.group_bytes), (40, 64 * 1024));
    let gb10 = specs[1].platform();
    assert_eq!(gb10.name, "NVIDIA GB10");
    assert_eq!(
        (
            gb10.units,
            gb10.limits.group_bytes,
            gb10.limits.dynamic_group_bytes
        ),
        (48, 48 * 1024, 99 * 1024)
    );
    let parts = tessera_graph::Parts(vec![3, 1]);
    let model = Model::new("qwen3".into(), named("qwen3", false).unwrap(), &parts).unwrap();
    let setup = Setup {
        model: &model,
        specs: &specs,
        wire: Wire {
            latency: 1e-5,
            rate: 1e9,
        },
        pins: tessera_lower::Pins::default(),
    };
    let passes = passes(&setup, 4, 1).unwrap();
    let held = |r: usize| {
        passes[0].ranks[r]
            .held
            .iter()
            .filter_map(|h| h.share)
            .max_by_key(|s| s[3])
    };
    assert_eq!(held(0).map(|s| s[2]), Some(3 * held(1).unwrap()[2]));
    let laps = laps(&passes).unwrap();
    for e in laps.iter().flat_map(|l| &l.events).filter(|e| e.sum) {
        let other = laps.iter().flat_map(|l| &l.events);
        let met = other.filter(|o| o.sum && o.start == e.start).count();
        assert_eq!(met, specs.len());
    }
    let mut ty = tessera_graph::TensorType::new([tessera_graph::DimName::Experts], tessera_graph::DType::F32);
    ty.placement = tessera_graph::Placement::GroupEp { tp: 2, kind: tessera_graph::EpPart::Overlap { extra: 64 } };
    assert_eq!((crate::dot::fill(&ty, false), crate::dot::fill(&ty, true)), ("#a8d0f0", "#f4a6a6"));
}
