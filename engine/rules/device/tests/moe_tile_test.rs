//! Unit tests for MoE M_TILE, EP experts, and batched split-K.

use tessera_device::trellis_form::{
    allow_split_k, batch_seqs, batched_sk_cap, cta_target_sk, exp_active_tiles, experts_from_share,
    is_batched, pick_pf_bm, rpe_at_most,
};
use tessera_graph::{Dim, DimName::Rows, DimName::Segments, DimName::Seqs};
use tessera_lower::{Pins, Share, Tree, kept::Dense};
use tessera_testkit::graphs::linear;

#[test]
#[rustfmt::skip]
fn bm_and_sk() {
    let lim = [3, 6, 8, 16];
    let cases = [
        (64, 256, 8, true, true, 16), (128, 256, 8, true, true, 16), (256, 256, 8, true, true, 16),
        (384, 256, 8, true, true, 32), (384, 384, 8, true, true, 16), (1024, 256, 8, true, true, 64),
        (128, 256, 8, false, true, 16), (384, 256, 8, false, true, 32), (64, 64, 2, true, true, 16),
        (384, 64, 2, true, true, 32), (64, 256, 8, true, false, 16), (128, 256, 8, true, false, 32),
        (2048, 256, 8, true, false, 64), (4096, 256, 8, true, false, 64),
        (4096, 384, 8, true, false, 64), (4096, 64, 2, true, false, 64),
    ];
    for (m, e, k, mx8, b, w) in cases {
        assert_eq!(pick_pf_bm([m * k, e, 32], [mx8, b, false, false, false], None, lim), w);
    }
    assert_eq!(pick_pf_bm([1024, 256, 32], [true, true, false, false, false], Some(64), lim), 64);
    assert_eq!(pick_pf_bm([1024, 256, 32], [true, true, true, false, false], None, [0, 6, 8, 16]), 32);
    let (gb, rtx) = ([768, 1536], [2720, 5440]);
    assert_eq!(batched_sk_cap([1536, 8, 256, 8, 2], [false, false], 8, gb), Some((8, 8)));
    assert_eq!(batched_sk_cap([1536, 128, 256, 128, 2], [true, false], 6, gb), None);
    assert_eq!(batched_sk_cap([512, 128, 256, 128, 2], [true, false], 6, gb).map(|(_, k)| k), Some(2));
    assert_eq!(batched_sk_cap([1536, 128, 256, 128, 2], [true, false], 6, rtx).map(|(_, k)| k), Some(6));
    assert_eq!(batched_sk_cap([1536, 128, 256, 128, 2], [true, true], 6, gb), Some((128, 6)));
    assert_eq!(batched_sk_cap([1536, 128, 256, 128, 2], [true, false], 6, [0, 0]), Some((128, 6)));
    assert_eq!([8, 24, 64, 128, 256].map(|r| cta_target_sk([384, r, 512, 2], 8, 384, false)), [8, 3, 2, 1, 1]);
    assert_eq!([8, 24, 64, 128, 256].map(|r| cta_target_sk([640, r, 512, 2], 8, 384, false)), [5, 2, 1, 1, 1]);
    assert_eq!(cta_target_sk([384, 128, 512, 2], 8, 384, true), 8);
    assert_eq!(cta_target_sk([384, 128, 512, 2], 8, 0, false), 8);
    let g = linear(&[Dim::bounded(Seqs, 64), Dim::bounded(Segments, 64), Dim::bounded(Rows, 4096)], 128, 128);
    let mk = |sq, sg, r| Tree::new(&g, 0, &[(Seqs, sq), (Segments, sg), (Rows, r)], &Pins::default(), &Dense).unwrap();
    assert_eq!((batch_seqs(&mk(64, 1, 4096)), is_batched(&mk(64, 1, 4096))), (1, false));
    assert_eq!((batch_seqs(&mk(64, 64, 256)), is_batched(&mk(64, 64, 256))), (64, true));
    assert!(!rpe_at_most(1024, 256, 0) && rpe_at_most(1024, 256, 4));
    assert_eq!((exp_active_tiles(8, 256, 8), exp_active_tiles(32768, 256, 64)), (8, 512));
    assert!(allow_split_k(64, 256, true, false) && !allow_split_k(512, 256, true, false));
    assert!(allow_split_k(512, 256, true, true) && allow_split_k(512, 256, false, false));
    let sh = |axis, count, whole, outer_axis| Share { axis, first: 0, count, whole, inner: 1, outer_axis };
    assert_eq!(experts_from_share(None, 256), 256);
    assert_eq!(experts_from_share(Some(sh(0, 64, 256, None)), 64), 256);
    assert_eq!(experts_from_share(Some(sh(1, 768, 1536, Some([0, 64, 256]))), 64), 256);
}
