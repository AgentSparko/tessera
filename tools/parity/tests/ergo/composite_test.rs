//! Checks the named mix of `ergo` against its rule.
use tessera_graph::DimName::{Context, Rows, Seqs};
use tessera_graph::{MoeShard, Parts, own_rows, shard_mode};
use tessera_models::ergo::{Config, RMS_GATHER_MIX, program, stepper};
use tessera_parity::fused;

/// Each MoE mix fuses, unsharded and sharded.
#[test]
fn mix_lowers() {
    let (sizes, small, parts) = (
        [(Seqs, 1), (Rows, 8), (Context, 64)],
        Config::ergo_small(),
        Parts::even(4),
    );
    let allow = |_: u32, _: &[usize], _: usize, _: usize| true;
    for base in [stepper(&small), program(&small)] {
        assert_eq!(fused(&base, &sizes, RMS_GATHER_MIX), (3, vec![]));
        for mode in [MoeShard::Ep, MoeShard::EpBal(2), MoeShard::Tp] {
            let s = shard_mode(&base, &parts, &allow, mode).unwrap().graph;
            assert_eq!(fused(&s, &sizes, RMS_GATHER_MIX), (3, vec![]), "{mode:?}");
            let o = own_rows(&s).unwrap();
            assert_eq!(
                fused(&o, &sizes, RMS_GATHER_MIX),
                (3, vec![]),
                "{mode:?} own"
            );
        }
    }
}
