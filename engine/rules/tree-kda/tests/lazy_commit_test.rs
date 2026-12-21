//! Multi-step, multi-slot, and regression tests for lazy KDA and conv.
use tessera_graph::Bf16;
use tessera_lower::{Backend, module::bare_bounds};
use tessera_tree_kda::lazy_commit::{
    ConvStep, KdaStep, LAZY_CONV_CU, LAZY_CONV_ENTRIES, LAZY_KDA_CU, LAZY_KDA_ENTRIES, LazyConvBuf,
    LazyConvLaunch, LazyKdaBuf, LazyKdaLaunch, check_conv_launch, check_kda_launch, lazy_conv_step,
    lazy_kda_step, serial_conv_peek_commit, serial_kda_peek_commit,
};
const ROOT: u32 = u32::MAX;
type Case = (usize, Vec<u32>, Vec<u32>, Vec<usize>);
fn det(n: usize, mut s: u64, lo: f32, hi: f32) -> Vec<f32> {
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            lo + (hi - lo) * (((s >> 33) as f32) / ((1u64 << 31) as f32))
        })
        .collect()
}
fn q_bf(xs: Vec<f32>) -> Vec<f32> {
    xs.into_iter().map(|x| f32::from(Bf16::from(x))).collect()
}
/// Returns `(max_abs, max_norm)` where `norm = |a-b|/max(1,|b|)`.
fn err_b(a: &[f32], b: &[f32]) -> (f32, f32) {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .fold((0.0f32, 0.0f32), |(ma, mn), (&x, &y)| {
            assert!(x.is_finite() && y.is_finite());
            let d = (x - y).abs();
            (ma.max(d), mn.max(d / y.abs().max(1.0)))
        })
}
fn lin(m: usize) -> Vec<u32> {
    (0..m)
        .map(|i| if i == 0 { ROOT } else { (i - 1) as u32 })
        .collect()
}
fn steps() -> Vec<Case> {
    let (mut out, mut base) = (Vec::new(), 1u32);
    for m in 1..=4usize {
        for k in 0..=m {
            let po = (0..m as u32).map(|i| base + i).collect();
            out.push((m, lin(m), po, (0..k).collect()));
            base += k as u32;
        }
    }
    let tpa = vec![ROOT, 0, 1, 2, 0, 4, 4, 6, 0, 8, 9, 8, 11, 12, 11, 14];
    let tdp = vec![
        10, 11, 12, 13, 11, 12, 12, 13, 11, 12, 13, 12, 13, 14, 13, 14,
    ];
    let trs = vec![5, 6, 7, 8, 0, 1, 1, 2, 6, 7, 8, 7, 8, 9, 8, 9];
    out.extend([
        (8, lin(8), vec![4, 5, 5, 6, 7, 8, 9, 10], (0..6).collect()),
        (16, tpa.clone(), tdp, vec![0, 8, 11, 12, 13]),
        (8, lin(8), vec![15, 16, 0, 1, 2, 2, 3, 4], (0..7).collect()),
        (16, tpa, trs, vec![0, 4, 6, 7]),
        (32, lin(32), (0..32).collect(), (0..32).collect()),
    ]);
    out
}
fn run_kda(d4: [usize; 4], lo: f32, sd0: u64, bf: bool, cases: &[Case]) {
    let ([h, kvh, dk, dv], sc) = (d4, 1.0 / (d4[2] as f32).sqrt());
    let (init, d5) = (det(h * dk * dv, sd0, -0.2, 0.2), [1, h, kvh, dk, dv]);
    let (mut sl, mut sr) = (init.clone(), init);
    let (mut prev, mut pacc) = (None::<LazyKdaBuf>, Vec::<usize>::new());
    let qz = |v| if bf { q_bf(v) } else { v };
    for (i, (m, pa, po, acc)) in cases.iter().enumerate() {
        let s = sd0 + 100 * (i as u64 + 1);
        let q = qz(det(m * kvh * dk, s + 1, -0.25, 0.25));
        let k = qz(det(m * kvh * dk, s + 2, -0.2, 0.2));
        let v = qz(det(m * h * dv, s + 3, -0.5, 0.5));
        let d = qz(det(m * h * dk, s + 4, lo, -0.02));
        let (r, ss) = (qz(det(m * h, s + 5, 0.05, 0.9)), vec![0u32; *m]);
        let st = KdaStep::new([&q, &k, &v, &d, &r], [&ss, po, pa], d5, sc);
        let (ol, nb) = lazy_kda_step(&mut sl, prev.as_ref(), &pacc, Some(&st), d5);
        let (ea, en) = err_b(&ol, &serial_kda_peek_commit(&mut sr, &st, acc));
        assert!(ea < 1e-5 && en < 1e-5, "step {i}: abs={ea} norm={en}");
        (prev, pacc) = (Some(nb), acc.clone());
    }
    let (of, _) = lazy_kda_step(&mut sl, prev.as_ref(), &pacc, None, d5);
    assert!(of.is_empty() && err_b(&sl, &sr).0 < 1e-5 && err_b(&sl, &sr).1 < 1e-5);
}
#[test]
fn lazy_commit_parity() {
    assert_eq!(bare_bounds(LAZY_KDA_CU, Backend::Cuda), 0);
    assert_eq!(bare_bounds(LAZY_CONV_CU, Backend::Cuda), 0);
    assert_eq!((LAZY_KDA_ENTRIES.len(), LAZY_CONV_ENTRIES.len()), (3, 6));
    assert!(LAZY_KDA_CU.contains("L2::evict_last"));
    let all = steps();
    run_kda([4, 2, 16, 16], -5.0, 1001, false, &all);
    run_kda([4, 2, 16, 16], -30.0, 2002, true, &all);
    // Exhaustive linear counts (M=1..=4) at DK=128, DV=128.
    run_kda([2, 1, 128, 128], -5.0, 3003, true, &all[..14]);
    let (wl, w) = (32usize, det(128, 777, -0.5, 0.5));
    for (rms, bf) in [(0, false), (16, false), (16, true)] {
        let init = det(3 * wl, 900 + rms as u64, -1.0, 1.0);
        let (mut sl, mut sr) = (init.clone(), init);
        let (mut prev, mut pacc) = (None::<LazyConvBuf>, Vec::<usize>::new());
        for (i, (m, pa, po, acc)) in all.iter().enumerate() {
            let raw = det(m * wl, 3000 + i as u64 * 17 + rms as u64, -1.0, 1.0);
            let (x, ss) = (if bf { q_bf(raw) } else { raw }, vec![0u32; *m]);
            let st = ConvStep::new(&x, &w, [&ss, po, pa], [1, wl, rms], 1.25);
            let (ol, nb) = lazy_conv_step(&mut sl, prev.as_ref(), &pacc, Some(&st), 1, wl);
            assert_eq!(ol, serial_conv_peek_commit(&mut sr, &st, acc));
            (prev, pacc) = (Some(nb), acc.clone());
        }
        let (of, _) = lazy_conv_step(&mut sl, prev.as_ref(), &pacc, None, 1, wl);
        assert!(of.is_empty() && sl == sr);
    }
}
fn peek_flush(
    s0: &[f32],
    st: &KdaStep<'_>,
    acc: &[usize],
    d: [usize; 5],
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let (mut sl, mut sr) = (s0.to_vec(), s0.to_vec());
    let (ol, pb) = lazy_kda_step(&mut sl, None, &[], Some(st), d);
    let or = serial_kda_peek_commit(&mut sr, st, acc);
    let _ = lazy_kda_step(&mut sl, Some(&pb), acc, None, d);
    (ol, or, sl, sr)
}
#[test]
fn lazy_commit_regressions() {
    // 1. Multi-slot: slot 0 commits, idle slot 1 unchanged.
    let (dm, sz) = ([2, 2, 1, 128, 16], 2 * 128 * 16);
    let (q, k) = (det(128, 502, -0.2, 0.2), det(128, 503, 0.1, 0.3));
    let (v, d, r) = (det(32, 504, 0.2, 0.6), vec![-0.25f32; 256], vec![0.5; 2]);
    for init in [vec![0.0f32; 2 * sz], det(2 * sz, 501, -0.2, 0.2)] {
        let s1_bits: Vec<u32> = init[sz..].iter().map(|x| x.to_bits()).collect();
        let (mut skl, mut skr) = (init.clone(), init);
        let st0 = KdaStep::new([&q, &k, &v, &d, &r], [&[0], &[1], &[ROOT]], dm, 0.1);
        let (ok0, pbk) = lazy_kda_step(&mut skl, None, &[], Some(&st0), dm);
        let rk0 = serial_kda_peek_commit(&mut skr, &st0, &[0]);
        let _ = lazy_kda_step(&mut skl, Some(&pbk), &[0], None, dm);
        assert!(err_b(&ok0, &rk0).0 < 1e-5 && err_b(&skl, &skr).0 < 1e-5);
        let got_bits: Vec<u32> = skl[sz..].iter().map(|x| x.to_bits()).collect();
        assert_eq!(got_bits, s1_bits);
    }
    let (wl, cw, x1) = (8usize, det(32, 601, -0.5, 0.5), vec![2.5f32; 8]);
    let (mut scl, mut scr) = (vec![0.0f32; 48], vec![0.0f32; 48]);
    let cst0 = ConvStep::new(&x1, &cw, [&[0], &[1], &[ROOT]], [2, wl, 0], 1.0);
    let (_, pbc) = lazy_conv_step(&mut scl, None, &[], Some(&cst0), 2, wl);
    let _ = serial_conv_peek_commit(&mut scr, &cst0, &[0]);
    let _ = lazy_conv_step(&mut scl, Some(&pbc), &[0], None, 2, wl);
    assert!(scl == scr && scl[24..].iter().all(|&x| x.to_bits() == 0));
    // 2. Duplicate pos==0 and child with poisoned row 1.
    let (d1, mut dkl, mut dkr) = ([1, 1, 1, 16, 8], vec![1.0f32; 128], vec![1.0f32; 128]);
    let (q3, k3) = (det(48, 701, 0.1, 0.3), det(48, 702, 0.1, 0.3));
    let v3 = [vec![1.0f32; 8], vec![9.0f32; 8], vec![2.0f32; 8]].concat();
    let d3 = [vec![-0.2f32; 16], vec![-3.0f32; 16], vec![-0.4f32; 16]].concat();
    let t3d = [&[0, 0, 0][..], &[0, 0, 1], &[ROOT, 0, 1]];
    let dk = KdaStep::new([&q3, &k3, &v3, &d3, &[0.5, 0.9, 0.4]], t3d, d1, 1.0);
    let (odk, mut pbd) = lazy_kda_step(&mut dkl, None, &[], Some(&dk), d1);
    let rdk = serial_kda_peek_commit(&mut dkr, &dk, &[0, 1, 2]);
    pbd.c[8..16].fill(f32::NAN);
    pbd.k[16..32].fill(f32::NAN);
    pbd.d[16..32].fill(f32::NAN);
    let _ = lazy_kda_step(&mut dkl, Some(&pbd), &[0, 1, 2], None, d1);
    assert!(err_b(&odk, &rdk).0 < 1e-5 && err_b(&dkl, &dkr).0 < 1e-5);
    let (mut dcl, mut dcr) = (vec![0.5f32; 24], vec![0.5f32; 24]);
    let cx2 = [vec![1.5; wl], vec![-7.0; wl]].concat();
    let dc = ConvStep::new(&cx2, &cw, [&[0, 0], &[0, 0], &[ROOT, 0]], [1, wl, 0], 1.0);
    let (odc, mut pbc2) = lazy_conv_step(&mut dcl, None, &[], Some(&dc), 1, wl);
    let rdc = serial_conv_peek_commit(&mut dcr, &dc, &[0, 1]);
    pbc2.x[wl..2 * wl].fill(f32::NAN);
    let _ = lazy_conv_step(&mut dcl, Some(&pbc2), &[0, 1], None, 1, wl);
    assert!(odc == rdc && dcl == dcr && dcl[16..] == vec![1.5f32; wl][..]);
    // 3. Exceptional decays: -inf, NaN, -120, +0.5, and +50,+50.
    let (q2, k2, v2, kz) = (&q3[..32], &k3[..32], &v3[..16], vec![0.0f32; 32]);
    let t2 = [&[0, 0][..], &[1, 2], &[ROOT, 0]];
    let (z128, r2) = (vec![0.0f32; 128], [0.5, 0.9]);
    for dv in [f32::NEG_INFINITY, -120.0, 0.0, 0.5] {
        let dd = vec![dv; 32];
        let st = KdaStep::new([q2, &kz, v2, &dd, &r2], t2, d1, 1.0);
        let (ol, or, sl, sr) = peek_flush(&vec![2.0; 128], &st, &[0, 1], d1);
        assert!(err_b(&ol, &or).0 < 1e-5 && err_b(&sl, &sr).0 < 1e-5);
        assert!(
            !dv.is_infinite() || (sl.iter().all(|&x| x == 0.0) && ol.iter().all(|&x| x == 0.0))
        );
    }
    let (mut sp0, mut qp) = (z128.clone(), vec![0.0f32; 32]);
    (sp0[0], qp[0], qp[16]) = (1e-30, 1.0, 1.0);
    let (vz, dp) = (vec![0.0f32; 16], vec![50.0f32; 32]);
    let stp = KdaStep::new([&qp, &kz, &vz, &dp, &[0.0, 0.0]], t2, d1, 1.0);
    let (opl, opr, sp_l, sp_r) = peek_flush(&sp0, &stp, &[0, 1], d1);
    assert!(opl == opr && sp_l == sp_r && opl[8].is_finite() && opl[8] > 1e13);
    assert!(opl[1..8].iter().all(|&x| x == 0.0) && opl[9..16].iter().all(|&x| x == 0.0));
    // Cumulative underflow (-52,-52) vs fast boundary (-40,-40).
    let (d_u, ku, vu) = ([1, 1, 1, 128, 1], vec![0.0; 256], vec![0.0; 2]);
    let (mut su0, mut qu, du) = (z128.clone(), vec![0.0f32; 256], vec![-52.0f32; 256]);
    (qu[128], su0[0]) = (1e20, 1e38);
    let stu = KdaStep::new([&qu, &ku, &vu, &du, &[0.0, 0.0]], t2, d_u, 1.0);
    let (oul, our, sul, sur) = peek_flush(&su0, &stu, &[0, 1], d_u);
    assert!(oul == our && sul == sur && oul[1].is_finite());
    assert!((oul[1] - 6.813_557e12).abs() / 6.813_557e12 < 1e-4);
    assert!((sul[0] - 6.813_556e-8).abs() / 6.813_556e-8 < 1e-4);
    let t3 = [&[0][..], &[3], &[ROOT]];
    let stz_in = [&qu[128..], &ku[..128], &vu[..1], &z128, &[0.0]];
    let stz = KdaStep::new(stz_in, t3, d_u, 1.0);
    assert_eq!(
        lazy_kda_step(&mut sul.clone(), None, &[], Some(&stz), d_u).0[0],
        oul[1]
    );
    // Accepted fast domain cum=-80 preserves finite output.
    let (mut qf, df) = (vec![0.0f32; 256], vec![-40.0f32; 256]);
    qf[128] = 1e6;
    let stf = KdaStep::new([&qf, &ku, &vu, &df, &[0.0, 0.0]], t2, d_u, 1.0);
    let (ofl, ofr, sfl, sfr) = peek_flush(&su0, &stf, &[0, 1], d_u);
    assert!((-80.0f32).exp() > 0.0 && ofl[1].is_finite() && ofl[1] > 1e9);
    assert!((ofl[1] - ofr[1]).abs() / ofr[1].abs() < 1e-5 && sfl == sfr);
    // Intermediate overflow (q=k=2^70) and underflow (q=k=2^-75) replay.
    let t1 = [&[0][..], &[1], &[ROOT]];
    for (qk_v, vv) in [
        (2.0f32.powi(70), 2.0f32.powi(-70)),
        (2.0f32.powi(-75), 2.0f32.powi(75)),
    ] {
        let (mut sq, mut sk, sv) = (z128.clone(), z128.clone(), [vv]);
        (sq[0], sk[0]) = (qk_v, qk_v);
        let sto = KdaStep::new([&sq, &sk, &sv, &z128, &[1.0]], t1, d_u, 1.0);
        let (olo, oro, sl_o, sr_o) = peek_flush(&z128, &sto, &[0], d_u);
        assert!(olo == oro && sl_o == sr_o && olo[0] == qk_v && sl_o[0] == 1.0);
    }
    // Small beta * exp(-68) underflow in L replays sequentially.
    let (mut sqb, mut skb, mut db) = (vec![0.0; 256], vec![0.0; 256], vec![0.0; 256]);
    let rb = [1.0, 2.0f32.powi(-60)];
    (skb[0], skb[128], skb[129], sqb[129], db[128]) = (1.0, 1.0, 1.0, 1.0, -68.0);
    let stb = KdaStep::new([&sqb, &skb, &[1e12, 0.0], &db, &rb], t2, d_u, 1.0);
    let (olb, orb, sl_b, sr_b) = peek_flush(&z128, &stb, &[0, 1], d_u);
    assert!(olb == orb && sl_b == sr_b && sl_b[1] < -1e-36 && sl_b[1].is_normal());
    // Cancellation-sensitive erasure: peek matches serial and flushed projection.
    let (mut sc0, mut sqc, mut skc) = (z128.clone(), z128.clone(), z128.clone());
    (sc0[0], sc0[1], skc[0], sqc[0], sqc[1]) = (2.0f32.powi(38), 1.0, 1.0, 1.0, 1.0);
    let stc = KdaStep::new([&sqc, &skc, &[0.0], &z128, &[1.0]], t1, d_u, 1.0);
    let (olc, orc, slc, src) = peek_flush(&sc0, &stc, &[0], d_u);
    let fproj: f32 = sqc.iter().zip(&slc).map(|(a, b)| a * b).sum();
    assert_eq!(
        (olc[0], orc[0], slc[0], slc[1], fproj),
        (1.0, 1.0, 0.0, 1.0, 1.0)
    );
    assert_eq!(slc, src);
    // Dot-product cancellation inside A = q·k before projection.
    let (mut sqd, mut skd) = (z128.clone(), z128.clone());
    (skd[0], skd[1], skd[2], sqd[0], sqd[1], sqd[2]) = (1.0, -1.0, 1.0, 1.0, 1.0, 2.0f32.powi(-25));
    let std = KdaStep::new([&sqd, &skd, &[67_108_864.0], &z128, &[0.5]], t1, d_u, 1.0);
    let (old, ord, sld, srd) = peek_flush(&z128, &std, &[0], d_u);
    assert_eq!((old[0], ord[0], sld == srd), (1.0, 1.0, true));
    // All-zero-key q·state cancellation replays sequential decay.
    let (mut sz0, mut sqz, mut dqz) = (z128.clone(), vec![0.0; 256], vec![0.0; 256]);
    (sz0[0], sz0[1]) = (2.0f32.powi(32), 2.0f32.powi(32));
    (dqz[0], dqz[1], dqz[128], sqz[128], sqz[129]) = (-1.0, -2.0, -1.0, 1.0, -1.0);
    let stz0 = KdaStep::new([&sqz, &ku, &vu, &dqz, &[1.0, 1.0]], t2, d_u, 1.0);
    let (olz0, orz0, slz0, srz0) = peek_flush(&sz0, &stz0, &[0, 1], d_u);
    assert!(olz0 == [0.0, 64.0] && olz0 == orz0 && slz0 == srz0);
    // All-zero-key subnormal state and huge query replay sequential decay.
    let (mut ssub, mut qsub, mut dsub) = (z128.clone(), vec![0.0; 256], vec![0.0; 256]);
    (ssub[0], dsub[0], dsub[128], qsub[128]) = (2.0f32.powi(-126), -16.5, -0.5, 2.0f32.powi(127));
    let st_sub = KdaStep::new([&qsub, &ku, &vu, &dsub, &[1.0, 1.0]], t2, d_u, 16_777_216.0);
    let (ol_s, or_s, sl_s, sr_s) = peek_flush(&ssub, &st_sub, &[0, 1], d_u);
    assert!(ol_s == [0.0, 4.0] && ol_s == or_s && sl_s == sr_s);
    // Output-scale overflow replays, while scale 1.0 stays accurate.
    let (mut s_sc, mut q_sc, mut d_sc) = (z128.clone(), vec![0.0; 256], vec![0.0; 256]);
    (s_sc[0], q_sc[128], d_sc[0], d_sc[128]) = (1.0, 64.0, -1.0 / 64.0, -15.0 / 64.0);
    let sc_ov = f32::from_bits(0x7ca4_5af2);
    let st_ov = KdaStep::new([&q_sc, &ku, &vu, &d_sc, &[1.0, 1.0]], t2, d_u, sc_ov);
    let (o_ov, r_ov, s_ov, sr_ov) = peek_flush(&s_sc, &st_ov, &[0, 1], d_u);
    assert!(o_ov == [0.0, f32::MAX] && o_ov == r_ov && s_ov == sr_ov);
    let st_n1 = KdaStep::new([&q_sc, &ku, &vu, &d_sc, &[1.0, 1.0]], t2, d_u, 1.0);
    let (o_n1, r_n1, s_n1, sr_n1) = peek_flush(&s_sc, &st_n1, &[0, 1], d_u);
    assert!(o_n1[0] == 0.0 && err_b(&o_n1, &r_n1).1 < 1e-5 && s_n1 == sr_n1);
    // Multi-row recurrent state overflow replays sequentially to -inf.
    let (mut q6, mut k6, d6, p6) = (vec![0.0; 768], vec![0.0; 768], vec![0.0; 768], lin(6));
    (0..6).for_each(|r| k6[r * 128] = 64.0);
    q6[5 * 128] = 1.0 / 64.0;
    let t6 = [&[0u32; 6][..], &[1, 2, 3, 4, 5, 6][..], &p6[..]];
    let v6 = [1e12, 0.0, 0.0, 0.0, 0.0, 0.0];
    let st6 = KdaStep::new([&q6, &k6, &v6, &d6, &[16.0; 6]], t6, d_u, 1.0);
    let (ol6, or6, sl6, sr6) = peek_flush(&z128, &st6, &[0, 1, 2, 3, 4, 5], d_u);
    assert!(ol6[..5] == [0.0; 5] && ol6 == or6 && ol6[5] == f32::NEG_INFINITY && sl6 == sr6);
    // Non-contractive beta*||k||^2 > 1.5 replays without amplification.
    let (mut q15, mut k15, d15) = (vec![0.0; 1920], vec![0.0; 1920], vec![0.0; 1920]);
    let v15: Vec<f32> = (0..15).map(|r| [0.1, 0.3][r & 1]).collect();
    let (po15, p15, a15): (Vec<u32>, Vec<u32>, Vec<usize>) =
        ((1..=15).collect(), lin(15), (0..15).collect());
    (0..15).for_each(|r| k15[r * 128] = 2.0);
    q15[14 * 128] = 1.0;
    let t15 = [&[0u32; 15][..], &po15[..], &p15[..]];
    let st15 = KdaStep::new([&q15, &k15, &v15, &d15, &[1.0; 15]], t15, d_u, 1.0);
    let (ol15, or15, sl15, sr15) = peek_flush(&z128, &st15, &a15, d_u);
    assert!(ol15[..14] == [0.0; 14] && ol15 == or15 && ol15[14] == 0.173_273_09 && sl15 == sr15);
    // Zero-key cumulative decay subnormal underflow replays sequentially.
    let (mut s_zf, mut q_zf, mut d_zf) = (z128.clone(), vec![0.0; 256], vec![-62.0f32; 256]);
    (s_zf[0], q_zf[128]) = (1e-18, 64.0);
    d_zf[128..].fill(-0.625);
    let st_zf = KdaStep::new([&q_zf, &ku, &vu, &d_zf, &[0.0, 0.0]], t2, d_u, 64.0);
    let (o_zf, r_zf, sl_zf, sr_zf) = peek_flush(&s_zf, &st_zf, &[0, 1], d_u);
    assert!(o_zf == [0.0, f32::from_bits(4096)] && o_zf == r_zf && sl_zf == sr_zf);
    let sn = KdaStep::new(
        [&q2[..16], &k2[..16], &v2[..8], &[f32::NAN; 16], &[0.5]],
        t1,
        d1,
        1.0,
    );
    let (onl, onr, snl, snr) = peek_flush(&vec![2.0; 128], &sn, &[0], d1);
    assert!(
        [onl, onr, snl, snr]
            .iter()
            .all(|v| v.iter().all(|x| x.is_nan()))
    );
    // 4. Checked footprint, paths, ABI widths, and grid limits.
    assert_eq!(LazyKdaBuf::bytes(usize::MAX / 4 + 1, 1, 0, 0, 1), None);
    assert!(LazyKdaBuf::bytes(4, 16, 16, 128, 128).unwrap() < 16 * 128 * 128 * 4 / 8);
    let pm = [&[0u32, 0][..], &[0u32, 0][..], &[ROOT, 0][..]];
    let ok_k = LazyKdaLaunch::new([2, 4, 2, 128, 128], 2, pm, &[0, 1], &[ROOT, 0]);
    let ok_c = LazyConvLaunch::new([2, 128, 16], 2, pm, &[0, 1], &[ROOT, 0]);
    assert!(check_kda_launch(&ok_k).is_ok() && check_conv_launch(&ok_c).is_ok());
    let pm_m = [&[0u32, 1, 0][..], &[1u32, 1, 2][..], &[ROOT, ROOT, 0][..]];
    let l_m = LazyKdaLaunch::new([2, 4, 2, 128, 128], 1, pm_m, &[0, 1, 2], &[ROOT]);
    assert!(check_kda_launch(&l_m).is_ok());
    let mut bk = [ok_k; 11];
    (bk[0].heads, bk[1].kv_heads, bk[2].rows_peek, bk[3].prev_acc) = (0, 3, 33, &[2]);
    (bk[4].block_dim[0], bk[5].prev_acc, bk[6].prev_acc) = (64, &[1], &[1, 0]);
    (bk[7].prev_acc, bk[8].prev_pos, bk[9].dv) = (&[0, 1, 1], &[0], (u32::MAX as usize) + 1);
    (bk[10].seqs, bk[10].heads, bk[10].kv_heads, bk[10].dv) = (1 << 20, 4096, 1, 16);
    assert!(bk.iter().all(|b| check_kda_launch(b).is_err()));
    let max_dv = LazyKdaLaunch::new([1, 1, 1, 128, u32::MAX as usize], 1, pm, &[], &[ROOT]);
    assert_eq!(check_kda_launch(&max_dv).unwrap().grid_x, 268_435_456);
    let mut bc = [ok_c; 11];
    (bc[0].width, bc[1].rms_dim, bc[2].rows_peek, bc[3].prev_acc) = (129, 6, 33, &[2]);
    (bc[4].align_ok, bc[5].prev_acc, bc[6].prev_acc) = (false, &[1], &[1, 0]);
    (bc[7].prev_parents, bc[9].width, bc[10].prev_acc) =
        (&[ROOT], (u32::MAX as usize) + 1, &[0, 1, 1]);
    (bc[8].seqs, bc[8].width, bc[8].rms_dim) = (65_536, 4, 0);
    assert!(bc.iter().all(|b| check_conv_launch(b).is_err()));
    let max_seq = LazyConvLaunch::new([65_535, 4, 0], 1, pm, &[], &[ROOT]);
    assert_eq!(check_conv_launch(&max_seq).unwrap().grid_y, 65_535);
    for n in [33usize, 64] {
        let (one, zero) = (vec![1.0f32; n], vec![0.0f32; n]);
        let (pa, po, sl) = (lin(n), (0..n as u32).collect::<Vec<_>>(), vec![0u32; n]);
        let arr: [&[f32]; 5] = [&one, &one, &one, &zero, &one];
        let st = KdaStep::new(arr, [&sl, &po, &pa], [1; 5], 1.0);
        let mut s = vec![0.0f32; 1];
        let o = serial_kda_peek_commit(&mut s, &st, &[n - 1]);
        assert!(o.iter().all(|&x| x == 1.0) && s == vec![1.0], "chain n={n}");
        let acc: Vec<u32> = (0..n as u32).collect();
        let (pk, prev, ck, cprev) = (
            LazyKdaLaunch::new([1, 1, 1, 128, 1], n, [&sl, &po, &pa], &[], &pa),
            LazyKdaLaunch::new([1, 1, 1, 128, 1], 1, [&sl, &po, &pa], &acc, &[ROOT]),
            LazyConvLaunch::new([1, 4, 0], n, [&sl, &po, &pa], &[], &pa),
            LazyConvLaunch::new([1, 4, 0], 1, [&sl, &po, &pa], &acc, &[ROOT]),
        );
        assert!(check_kda_launch(&pk).is_err() && check_kda_launch(&prev).is_err());
        assert!(check_conv_launch(&ck).is_err() && check_conv_launch(&cprev).is_err());
    }
    let (pa32, po32, sl32) = (lin(32), (0..32).collect::<Vec<_>>(), vec![0u32; 32]);
    let k32 = LazyKdaLaunch::new([1, 1, 1, 128, 1], 32, [&sl32, &po32, &pa32], &[0], &pa32);
    let c32 = LazyConvLaunch::new([1, 4, 0], 32, [&sl32, &po32, &pa32], &[0], &pa32);
    assert!(check_kda_launch(&k32).is_ok() && check_conv_launch(&c32).is_ok());
}
