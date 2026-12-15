//! Multi-step parity tests for single-pass lazy KDA and conv.

use tessera_lower::{Backend, module::bare_bounds};
use tessera_tree_kda::lazy_commit::{
    ConvStep, KdaStep, LAZY_CONV_CU, LAZY_CONV_ENTRIES, LAZY_KDA_CU, LAZY_KDA_ENTRIES, LazyConvBuf,
    LazyKdaBuf, lazy_conv_step, lazy_kda_step, serial_conv_peek_commit, serial_kda_peek_commit,
};

const ROOT: u32 = u32::MAX;

fn det(n: usize, mut s: u64, lo: f32, hi: f32) -> Vec<f32> {
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            lo + (hi - lo) * (((s >> 33) as f32) / ((1u64 << 31) as f32))
        })
        .collect()
}

fn err_bounds(a: &[f32], b: &[f32]) -> (f32, f32) {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .fold((0.0f32, 0.0f32), |(ma, mr), (&x, &y)| {
            assert!(x.is_finite() && y.is_finite());
            let d = (x - y).abs();
            (ma.max(d), mr.max(d / y.abs().max(1.0)))
        })
}

fn lin(m: usize) -> Vec<u32> {
    (0..m)
        .map(|i| if i == 0 { ROOT } else { (i - 1) as u32 })
        .collect()
}

type Case = (usize, Vec<u32>, Vec<u32>, Vec<usize>);

fn steps() -> Vec<Case> {
    let tpa = vec![ROOT, 0, 1, 2, 0, 4, 4, 6, 0, 8, 9, 8, 11, 12, 11, 14];
    let tdp = vec![
        10, 11, 12, 13, 11, 12, 12, 13, 11, 12, 13, 12, 13, 14, 13, 14,
    ];
    let trs = vec![5, 6, 7, 8, 0, 1, 1, 2, 6, 7, 8, 7, 8, 9, 8, 9];
    vec![
        (1, vec![ROOT], vec![1], vec![0]),
        (3, lin(3), vec![2, 3, 4], vec![]),
        (3, lin(3), vec![2, 3, 4], vec![0, 1]),
        (
            8,
            lin(8),
            vec![4, 5, 5, 6, 7, 8, 9, 10],
            vec![0, 1, 2, 3, 4, 5],
        ),
        (16, tpa.clone(), tdp, vec![0, 8, 11, 12, 13]),
        (
            8,
            lin(8),
            vec![15, 16, 0, 1, 2, 2, 3, 4],
            vec![0, 1, 2, 3, 4, 5, 6],
        ),
        (16, tpa, trs, vec![0, 4, 6, 7]),
        (4, lin(4), vec![3, 4, 5, 6], vec![0, 1, 2, 3]),
    ]
}

fn run_kda_seq(decay_lo: f32, seed: u64) {
    let (h, kvh, dk, dv, sc) = (4, 2, 16, 16, 0.25f32);
    let init = det(h * dk * dv, seed, -0.25, 0.25);
    let (mut s_lazy, mut s_ref) = (init.clone(), init);
    let (mut prev, mut pacc) = (None::<LazyKdaBuf>, Vec::<usize>::new());
    for (idx, (m, pa, po, acc)) in steps().iter().enumerate() {
        let sd = seed + 100 * (idx as u64 + 1);
        let (q, k) = (
            det(m * kvh * dk, sd + 1, -0.3, 0.3),
            det(m * kvh * dk, sd + 2, -0.25, 0.25),
        );
        let (v, d) = (
            det(m * h * dv, sd + 3, -0.5, 0.5),
            det(m * h * dk, sd + 4, decay_lo, -0.02),
        );
        let r = det(m * h, sd + 5, 0.05, 0.9);
        let st = KdaStep {
            q: &q,
            k: &k,
            v: &v,
            decay: &d,
            rate: &r,
            pos: po,
            parents: pa,
            scale: sc,
            heads: h,
            kv_heads: kvh,
            dk,
            dv,
        };
        let (ol, nb) = lazy_kda_step(
            &mut s_lazy,
            prev.as_ref(),
            &pacc,
            Some(&st),
            [h, kvh, dk, dv],
        );
        let or = serial_kda_peek_commit(&mut s_ref, &st, acc);
        let (ea, er) = err_bounds(&ol, &or);
        assert!(ea < 1e-5 && er < 1e-5, "step {idx}: abs={ea} rel={er}");
        (prev, pacc) = (Some(nb), acc.clone());
    }
    let (of, _) = lazy_kda_step(&mut s_lazy, prev.as_ref(), &pacc, None, [h, kvh, dk, dv]);
    let (sa, sr) = err_bounds(&s_lazy, &s_ref);
    assert!(
        of.is_empty() && sa < 1e-5 && sr < 1e-5,
        "final: abs={sa} rel={sr}"
    );
}

#[test]
fn lazy_kda_parity() {
    assert_eq!(bare_bounds(LAZY_KDA_CU, Backend::Cuda), 0);
    assert_eq!(bare_bounds(LAZY_CONV_CU, Backend::Cuda), 0);
    assert_eq!((LAZY_KDA_ENTRIES.len(), LAZY_CONV_ENTRIES.len()), (3, 6));
    assert!(LAZY_KDA_CU.contains("L2::evict_last"));
    assert!(LazyKdaBuf::bytes(4, 16, 16, 128, 128) < 16 * 128 * 128 * 4 / 8);
    run_kda_seq(-5.0, 1001);
    run_kda_seq(-30.0, 2002);
}

#[test]
fn lazy_conv_parity() {
    let (w_len, w) = (32usize, det(128, 777, -0.5, 0.5));
    for rms in [0usize, 16usize] {
        let init = det(3 * w_len, 900 + rms as u64, -1.0, 1.0);
        let (mut s_lazy, mut s_ref) = (init.clone(), init);
        let (mut prev, mut pacc) = (None::<LazyConvBuf>, Vec::<usize>::new());
        for (idx, (m, pa, po, acc)) in steps().iter().enumerate() {
            let x = det(m * w_len, 3000 + idx as u64 * 17 + rms as u64, -1.0, 1.0);
            let st = ConvStep {
                x: &x,
                w: &w,
                pos: po,
                parents: pa,
                width: w_len,
                rms_dim: rms,
                eps: 1e-6,
                scale: 1.25,
            };
            let (ol, nb) = lazy_conv_step(&mut s_lazy, prev.as_ref(), &pacc, Some(&st), w_len);
            let or = serial_conv_peek_commit(&mut s_ref, &st, acc);
            assert_eq!(ol, or, "conv step {idx} rms={rms}");
            (prev, pacc) = (Some(nb), acc.clone());
        }
        let (of, _) = lazy_conv_step(&mut s_lazy, prev.as_ref(), &pacc, None, w_len);
        assert!(of.is_empty() && s_lazy == s_ref, "conv final rms={rms}");
    }
}
