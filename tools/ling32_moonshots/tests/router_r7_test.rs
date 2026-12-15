//! Regression tests for Astra R6 router selection and guards.

use tessera_ling32_moonshots::moe_tail_prune::{
    LING_EXPERTS, LING_GROUPS, LING_KEEP_GROUPS, LING_TOP_K, RoutePick, group_route,
};

fn ling_pick(l: &[f32], b: &[f32]) -> RoutePick {
    group_route(l, b, LING_GROUPS, LING_KEEP_GROUPS, LING_TOP_K)
}

fn top1(l: &[f32], b: &[f32], g: usize) -> u16 {
    group_route(l, b, g, 1, 1).ids[0]
}

#[test]
fn router_competing_pairs() {
    // Astra R6 competing-pairs underflow witness at Ling 512/8/4/8 shape.
    let mut logits = vec![-1100.0f32; LING_EXPERTS];
    for id in [0, 1, 64, 65, 128, 129] {
        logits[id] = -998.0;
    }
    logits[192] = -999.75;
    logits[256] = -1000.0;
    logits[257] = -1000.0;
    let pick = ling_pick(&logits, &vec![0.0f32; LING_EXPERTS]);
    assert_eq!(pick.ids, vec![0, 1, 64, 65, 128, 129, 256, 257]);
    assert!((pick.probs.iter().sum::<f32>() - 1.0).abs() < 1e-5);

    // Equal signed bias sums preserve competing-pair underflow ordering.
    let mut eq_bias = vec![-1.0f32; LING_EXPERTS];
    for id in [0, 1, 64, 65, 128, 129] {
        eq_bias[id] = 1.0;
    }
    eq_bias[192] = 0.75;
    eq_bias[193] = -0.25;
    eq_bias[256] = 0.25;
    eq_bias[257] = 0.25;
    assert_eq!(
        ling_pick(&logits, &eq_bias).ids,
        vec![0, 1, 64, 65, 128, 129, 256, 257]
    );

    // Positive bias margin overrides underflowed sigmoid difference.
    eq_bias[193] = -0.249;
    assert_eq!(
        ling_pick(&logits, &eq_bias).ids,
        vec![0, 1, 64, 65, 128, 129, 192, 193]
    );

    // Seam, saturation, deep tail, and f32 weight underflow checks.
    let z4 = [0.0f32; 4];
    assert_eq!(
        group_route(&[-680.0, f32::NEG_INFINITY, -680.1, -680.1], &z4, 2, 1, 2).ids,
        vec![2, 3]
    );
    assert_eq!(
        group_route(&[1000.0, 999.75, 1000.0, 1000.0], &z4, 2, 1, 2).ids,
        vec![2, 3]
    );
    assert_eq!(
        group_route(&[-1000.0, -1100.0, -1000.0, -1050.0], &z4, 2, 1, 2).ids,
        vec![2, 3]
    );
    // Astra R7 same-leading-member witness in both group orders.
    let mut r7 = vec![-1200.0f32; LING_EXPERTS];
    for id in [0, 1, 64, 65, 128, 129] {
        r7[id] = -998.0;
    }
    let z512 = vec![0.0f32; LING_EXPERTS];
    r7[192] = -1000.0;
    r7[193] = -1030.01;
    r7[256] = -1000.0;
    r7[257] = -1030.0;
    assert_eq!(
        ling_pick(&r7, &z512).ids,
        vec![0, 1, 64, 65, 128, 129, 256, 257]
    );
    r7[193] = -1030.0;
    r7[257] = -1030.01;
    assert_eq!(
        ling_pick(&r7, &z512).ids,
        vec![0, 1, 64, 65, 128, 129, 192, 193]
    );
    // Near-ln(2) shifted pair comparison resolves strictly.
    assert_eq!(
        group_route(&[-1000.0, -1000.0, -999.3068, -2000.0], &z4, 2, 1, 2).ids,
        vec![2, 3]
    );
    // Astra R8 shifted witness (-51,-99) vs (-52,-52) in both orders.
    assert_eq!(
        group_route(&[-51.0, -99.0, -52.0, -52.0], &z4, 2, 1, 2).ids,
        vec![0, 1]
    );
    assert_eq!(
        group_route(&[-52.0, -52.0, -51.0, -99.0], &z4, 2, 1, 2).ids,
        vec![2, 3]
    );
    // Both sides of ln(2) crossing around y = -51.
    assert_eq!(
        group_route(&[-51.0, -51.0, -50.306854, -1000.0], &z4, 2, 1, 2).ids,
        vec![0, 1]
    );
    assert_eq!(
        group_route(&[-51.0, -51.0, -50.30685, -1000.0], &z4, 2, 1, 2).ids,
        vec![2, 3]
    );
    // Taxicab 5th-order cancellation (1,12) vs (9,10) resolves at p=1024.
    let (u1, u12) = (f32::from_bits(2), f32::from_bits(24));
    let (u9, u10, b3) = (f32::from_bits(18), f32::from_bits(20), f32::from_bits(3));
    assert_eq!(
        group_route(&[u1, u12, u9, u10], &[b3, 0.0, 0.0, 0.0], 2, 1, 2).ids,
        vec![1, 0]
    );
    assert_eq!(
        group_route(&[u9, u10, u1, u12], &[0.0, 0.0, b3, 0.0], 2, 1, 2).ids,
        vec![3, 2]
    );
    assert_eq!(
        group_route(&[-u1, -u12, -u9, -u10], &[-b3, 0.0, 0.0, 0.0], 2, 1, 2).ids,
        vec![2, 3]
    );
    let p_gap = group_route(&[0.0, -1000.0], &[0.0, 0.0], 1, 1, 2);
    assert_eq!(p_gap.ids, vec![0, 1]);
    assert_eq!(p_gap.probs, vec![1.0, 0.0]);
}

#[test]
fn router_unequal_ties() {
    let z4 = [0.0f32; 4];
    // Group symmetry ties break by ascending group ID.
    for x in [1.0f32, 10.0, 50.0, 1000.0, 1e-20] {
        assert_eq!(top1(&[0.0, 0.0, x, -x], &z4, 2), 0);
        assert_eq!(top1(&[x, -x, 0.0, 0.0], &z4, 2), 0);
    }

    // Astra R7 cancellation witness: tanh(x/2)/2 < x/4 for x > 0.
    for x in [2.0f32.powi(-80), f32::from_bits(4)] {
        assert_eq!(top1(&[x, 0.0], &[-x / 4.0, 0.0], 1), 1);
        assert_eq!(top1(&[0.0, x], &[0.0, -x / 4.0], 1), 0);
        assert_eq!(top1(&[-x, 0.0], &[x / 4.0, 0.0], 1), 0);
        assert_eq!(top1(&[0.0, -x], &[0.0, x / 4.0], 1), 1);
    }

    // Expert unequal-component ties break by ascending expert ID.
    assert_eq!(top1(&[f32::NEG_INFINITY, 0.0], &[0.5, 0.0], 1), 0);
    assert_eq!(top1(&[0.0, f32::NEG_INFINITY], &[0.0, 0.5], 1), 0);
    assert_eq!(top1(&[f32::INFINITY, 0.0], &[-0.5, 0.0], 1), 0);
    assert_eq!(top1(&[0.0, f32::INFINITY], &[0.0, -0.5], 1), 0);

    // Mixed shifted-bias group tie breaks by ascending group ID.
    let m1 = top1(
        &[1.0, f32::NEG_INFINITY, 1.0, 0.0],
        &[0.5, 0.0, 0.0, 0.0],
        2,
    );
    let m2 = top1(
        &[1.0, 0.0, 1.0, f32::NEG_INFINITY],
        &[0.0, 0.0, 0.5, 0.0],
        2,
    );
    assert_eq!((m1, m2), (0, 0));

    // Strict tiny excess beats exact 0.5 in either slot order.
    assert_eq!(top1(&[-1000.0, 0.0], &[0.5, 0.0], 1), 0);
    assert_eq!(top1(&[0.0, -1000.0], &[0.0, 0.5], 1), 1);

    // Max representable u16 expert count works without truncation.
    let n_max = usize::from(u16::MAX) + 1;
    let mut big_logits = vec![0.0f32; n_max];
    big_logits[n_max - 1] = 2.0;
    assert_eq!(top1(&big_logits, &vec![0.0f32; n_max], 1), u16::MAX);
}

#[test]
#[should_panic(expected = "exceeds u16 range")]
fn router_rejects_overflow() {
    let n = usize::from(u16::MAX) + 3;
    let mut logits = vec![0.0f32; n];
    logits[usize::from(u16::MAX) + 1] = 2.0;
    let _ = top1(&logits, &vec![0.0f32; n], 1);
}
