//! Unit tests for MobileCLIP2 RepRTA and L2 normalization.

use crate::mobileclip2::{RepRta, l2_norm};

#[test]
fn reprta_and_norm() {
    let mut e = vec![0.6f32, 0.8];
    l2_norm(&mut e);
    assert!((e[0] - 0.6).abs() < 1e-6);
    let r = RepRta::new(
        2,
        2,
        vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0],
        vec![0.0; 4],
        vec![0.5, -0.25, 0.1, 0.2],
        vec![0.05, -0.05],
    )
    .unwrap();
    let out = r.apply(&e);
    let s0 = e[0] / (1.0 + (-e[0]).exp());
    let s1 = e[1] / (1.0 + (-e[1]).exp());
    let mut want = vec![
        e[0] + 0.5 * s0 * (e[0] + e[1]) - 0.25 * s1 * e[1] + 0.05,
        e[1] + 0.1 * s0 * (e[0] + e[1]) + 0.2 * s1 * e[1] - 0.05,
    ];
    l2_norm(&mut want);
    for (a, b) in out.iter().zip(&want) {
        assert!((a - b).abs() < 1e-6, "{a} != {b}");
    }
    assert!(RepRta::new(2, 2, vec![0.0], vec![], vec![], vec![]).is_err());
}
