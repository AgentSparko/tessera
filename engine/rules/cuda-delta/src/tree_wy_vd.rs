//! CPU reference for vector-decay Tree-WY and BF16 projection model.

use tessera_graph::Bf16;

/// Sentinel parent value for a tree root reading `state0`.
pub const TREE_ROOT: u32 = u32::MAX;

/// Conditioning-aware tolerance for BF16 `hi+lo` vector-decay projections.
pub const VD_BF16_COND_TOL: f32 = 1e-4;
/// Absolute floor near zero for BF16 `hi+lo` vector-decay projections.
const VD_BF16_ABS_FLOOR: f32 = 1e-5;
/// Scale-invariant cosine floor matching `Compute::Bf16` scalar WY.
pub const VD_BF16_COS_MIN: f32 = 0.999;
const VD_OP_MIN: f32 = 1e-18;
const VD_OP_MAX: f32 = 1e12;
const VD_K_MAX: f32 = 64.0;
const VD_BETA_MAX: f32 = 16.0;

fn vd_op_ok(x: f32, hi: f32) -> bool {
    x == 0.0 || (VD_OP_MIN..=hi).contains(&x.abs())
}

fn vd_scaled_ok(x: f32, g: f32, hi: f32) -> bool {
    x == 0.0 || (vd_op_ok(x, hi) && (VD_OP_MIN..=hi).contains(&(x * g).abs()))
}

/// Conditioning-aware BF16 closeness gate using L1 term norm.
pub fn vd_bf16_close(got: f32, want: f32, cond_l1: f32) -> bool {
    got.is_finite()
        && want.is_finite()
        && cond_l1.is_finite()
        && cond_l1 >= 0.0
        && (got - want).abs() <= VD_BF16_COND_TOL * cond_l1 + VD_BF16_ABS_FLOOR
}

/// Single-head inputs for arbitrary-tree vector-decay KDA evaluation.
struct TreeWyInput<'a> {
    pub q: &'a [f32],
    pub k: &'a [f32],
    pub v: &'a [f32],
    pub decay: &'a [f32],
    pub rate: &'a [f32],
    pub parents: &'a [u32],
    pub state0: &'a [f32],
    pub scale: f32,
    pub dk: usize,
    pub dv: usize,
}

/// Output tensor and chosen leaf state from tree evaluation.
struct TreeWyResult {
    pub out: Vec<f32>,
    pub leaf_state: Vec<f32>,
}

fn fast_decay(x: f32) -> bool {
    (-80.0..=0.0).contains(&x)
}

/// Inverts unit lower-triangular `(I + L)` via 3-stage block mirror.
fn invert_unit_lower(mat_l: &[Vec<f32>]) -> (Vec<Vec<f32>>, bool) {
    let m = mat_l.len();
    assert!(m <= 32);
    let mut l = [[0.0f32; 32]; 32];
    for (i, row) in mat_l.iter().enumerate() {
        l[i][..i].copy_from_slice(&row[..i]);
    }
    let inv_can = |v: f32, l1: f32| {
        !v.is_finite()
            || !l1.is_finite()
            || v.abs() > VD_OP_MAX
            || (l1 > 0.0 && v.abs() < 1e-2 * l1)
    };
    let inv_acc = |a: f32, b: f32, s: &mut f32, sa: &mut f32| -> bool {
        let p = a * b;
        *s = a.mul_add(b, *s);
        *sa += p.abs();
        a != 0.0 && b != 0.0 && (!p.is_finite() || p.abs() < 1e-37)
    };
    let mut cancel = false;
    // Stage 1: four 8x8 diagonal blocks.
    for warp in 0..4usize {
        let o = warp * 8;
        if o >= m {
            continue;
        }
        l[o][o] = 1.0;
        for r in 1..8usize {
            let mut vals = [0.0f32; 8];
            for (lane, val) in vals.iter_mut().enumerate().take(r) {
                let mut sum = l[o + r][o + lane];
                let mut asum = sum.abs();
                for kk in (lane + 1)..r {
                    cancel |= inv_acc(l[o + r][o + kk], l[o + kk][o + lane], &mut sum, &mut asum);
                }
                *val = -sum;
                if o + r < m {
                    cancel |= inv_can(*val, asum);
                }
            }
            l[o + r][o..o + r].copy_from_slice(&vals[..r]);
            l[o + r][o + r] = 1.0;
        }
    }
    // Stages 2 & 3: 8x8 and 16x16 off-diagonal blocks.
    let mut offdiag = |rb: usize, cb: usize, sz: usize| {
        for lr in 0..sz {
            for lc in 0..sz {
                let (mut z, mut za) = (0.0f32, 0.0f32);
                for kk in 0..=lr {
                    cancel |= inv_acc(l[rb + lr][rb + kk], l[rb + kk][cb + lc], &mut z, &mut za);
                }
                if rb + lr < m {
                    cancel |= inv_can(z, za);
                }
                l[cb + lr][rb + lc] = -z;
            }
        }
        for lr in 0..sz {
            for lc in 0..sz {
                let (mut tv, mut tva) = (0.0f32, 0.0f32);
                for kk in lc..sz {
                    cancel |= inv_acc(l[cb + lr][rb + kk], l[cb + kk][cb + lc], &mut tv, &mut tva);
                }
                if rb + lr < m {
                    cancel |= inv_can(tv, tva);
                }
                l[rb + lr][cb + lc] = tv;
            }
        }
    };
    if m > 8 {
        offdiag(8, 0, 8);
        if m > 16 {
            offdiag(24, 16, 8);
            offdiag(16, 0, 16);
        }
    }
    let mut inv = vec![vec![0.0f32; m]; m];
    for (i, row) in inv.iter_mut().enumerate() {
        row[..=i].copy_from_slice(&l[i][..=i]);
    }
    (inv, cancel)
}

/// Evaluates arbitrary-tree vector-decay KDA on CPU in FP32.
fn eval_vd_tree(inp: &TreeWyInput<'_>, leaf: usize) -> TreeWyResult {
    let (m, dk, dv) = (inp.parents.len(), inp.dk, inp.dv);
    assert!(m > 0 && m <= 32 && leaf < m);

    if inp.decay.iter().any(|&x| !fast_decay(x))
        || inp.rate.iter().any(|&b| !vd_op_ok(b, VD_BETA_MAX))
        || inp.k.iter().any(|&x| !vd_op_ok(x, VD_K_MAX))
        || inp.q.iter().any(|&x| !vd_op_ok(x, VD_K_MAX))
        || inp.v.iter().any(|&x| !vd_op_ok(x, VD_OP_MAX))
        || inp.state0.iter().any(|&x| !vd_op_ok(x, VD_OP_MAX))
    {
        return serial_tree_kda(inp, leaf);
    }
    let mut anc = vec![0u32; m];
    let mut par_idx = vec![usize::MAX; m];
    let mut c_buf = vec![vec![0.0f32; dk]; m];
    for t in 0..m {
        let p = inp.parents[t];
        let d_off = t * dk;
        if p != TREE_ROOT && (p as usize) < t {
            let pu = p as usize;
            par_idx[t] = pu;
            anc[t] = anc[pu] | (1u32 << t);
        } else {
            anc[t] = 1u32 << t;
        }
        if par_idx[t] != usize::MAX {
            let pu = par_idx[t];
            let (prev, rest) = c_buf.split_at_mut(t);
            for ((dst, &par), &raw) in rest[0]
                .iter_mut()
                .zip(&prev[pu])
                .zip(&inp.decay[d_off..d_off + dk])
            {
                *dst = par + raw;
                if !fast_decay(*dst) {
                    return serial_tree_kda(inp, leaf);
                }
            }
        } else {
            c_buf[t].copy_from_slice(&inp.decay[d_off..d_off + dk]);
        }
    }

    let min_c: Vec<f32> = (0..dk)
        .map(|d| c_buf.iter().map(|r| r[d]).fold(0.0f32, f32::min))
        .collect();
    for (t, cb) in c_buf.iter().enumerate() {
        for (d, &mc) in min_c.iter().enumerate() {
            let (kv, qv) = (inp.k[t * dk + d], inp.q[t * dk + d]);
            if !vd_scaled_ok(kv, mc.exp(), VD_K_MAX) || !vd_scaled_ok(qv, cb[d].exp(), VD_K_MAX) {
                return serial_tree_kda(inp, leaf);
            }
        }
    }
    let root_g = |t: usize, d: usize| -> f32 { c_buf[t][d].exp() };
    let pair_g = |t: usize, j: usize, d: usize| -> f32 {
        let diff = c_buf[t][d] - c_buf[j][d];
        debug_assert!(diff <= 0.0);
        diff.exp()
    };

    // Single read-only projection [H_k, H_q] = [K_tilde, Q_tilde] * S_0.
    let mut rhs = vec![vec![0.0f32; dv]; m];
    let mut h_q = vec![vec![0.0f32; dv]; m];
    let mut h_qa = vec![vec![0.0f32; dv]; m];
    let mut cancel = false;
    let can =
        |v: f32, l1: f32| !v.is_finite() || !l1.is_finite() || (l1 > 0.0 && v.abs() < 1e-2 * l1);
    for t in 0..m {
        let (qk_off, v_off, beta) = (t * dk, t * dv, inp.rate[t]);
        for j in 0..dv {
            let (mut hk, mut hqv, mut hka, mut hqa) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            for d in 0..dk {
                let esv = root_g(t, d) * inp.state0[d * dv + j];
                let (tk, tq) = (inp.k[qk_off + d] * esv, inp.q[qk_off + d] * esv);
                (hk, hqv, hka, hqa) = (hk + tk, hqv + tq, hka + tk.abs(), hqa + tq.abs());
            }
            let vv = inp.v[v_off + j];
            cancel |=
                (beta != 0.0 && (can(hk, hka) || can(vv - hk, vv.abs() + hka))) || can(hqv, hqa);
            rhs[t][j] = beta * (vv - hk);
            (h_q[t][j], h_qa[t][j]) = (hqv, hqa);
        }
    }

    // Causal pair inner products along ancestor paths.
    let mut mat_l = vec![vec![0.0f32; m]; m];
    let mut mat_cq = vec![vec![0.0f32; m]; m];
    for t in 0..m {
        let (qk_t, beta) = (t * dk, inp.rate[t]);
        for j in 0..=t {
            if ((anc[t] >> j) & 1) == 0 {
                continue;
            }
            let k_j = j * dk;
            let (mut sk, mut ska, mut sq, mut sqa) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            for d in 0..dk {
                let w = pair_g(t, j, d) * inp.k[k_j + d];
                if j < t {
                    let tk = inp.k[qk_t + d] * w;
                    (sk, ska) = (sk + tk, ska + tk.abs());
                }
                let tq = inp.q[qk_t + d] * w;
                (sq, sqa) = (sq + tq, sqa + tq.abs());
            }
            cancel |= (j < t && can(sk, ska)) || can(sq, sqa);
            if j < t {
                mat_l[t][j] = beta * sk;
            }
            mat_cq[t][j] = sq;
        }
    }

    // Solve U = (I + L)^(-1) rhs and emit O.
    let (inv, inv_cancel) = invert_unit_lower(&mat_l);
    if cancel || inv_cancel {
        return serial_tree_kda(inp, leaf);
    }
    let mut u_mat = vec![vec![0.0f32; dv]; m];
    for t in 0..m {
        let mut u_l1 = vec![0.0f32; dv];
        for j in 0..=t {
            let w = inv[t][j];
            if w == 0.0 {
                continue;
            }
            for ((dst, l1), &rv) in u_mat[t].iter_mut().zip(&mut u_l1).zip(&rhs[j]) {
                let term = w * rv;
                (*dst, *l1) = (*dst + term, *l1 + term.abs());
            }
        }
        cancel |= u_mat[t]
            .iter()
            .zip(&u_l1)
            .any(|(&u, &l1)| !vd_op_ok(u, VD_OP_MAX) || can(u, l1));
    }
    let mut out = vec![0.0f32; m * dv];
    for t in 0..m {
        let o_off = t * dv;
        for v_i in 0..dv {
            let (mut acc, mut l1) = (h_q[t][v_i], h_qa[t][v_i]);
            for j in 0..=t {
                if ((anc[t] >> j) & 1) != 0 {
                    let term = mat_cq[t][j] * u_mat[j][v_i];
                    (acc, l1) = (acc + term, l1 + term.abs());
                }
            }
            cancel |= can(acc, l1);
            out[o_off + v_i] = acc * inp.scale;
        }
    }
    if cancel {
        return serial_tree_kda(inp, leaf);
    }

    // Reconstruct committed state at `leaf` via rank-|anc(leaf)| update.
    let mut leaf_state = vec![0.0f32; dk * dv];
    let mut st_l1 = vec![0.0f32; dv];
    for d in 0..dk {
        let sc = root_g(leaf, d);
        let row = d * dv;
        for ((dst, l1), &s0) in leaf_state[row..row + dv]
            .iter_mut()
            .zip(&mut st_l1)
            .zip(&inp.state0[row..row + dv])
        {
            *dst = s0 * sc;
            *l1 = dst.abs();
        }
        for (j, uj_row) in u_mat.iter().enumerate().take(leaf + 1) {
            if ((anc[leaf] >> j) & 1) == 0 {
                continue;
            }
            let kw = pair_g(leaf, j, d) * inp.k[j * dk + d];
            for ((dst, l1), &uv) in leaf_state[row..row + dv]
                .iter_mut()
                .zip(&mut st_l1)
                .zip(uj_row)
            {
                *dst = kw.mul_add(uv, *dst);
                *l1 += (kw * uv).abs();
            }
        }
        if leaf_state[row..row + dv]
            .iter()
            .zip(&st_l1)
            .any(|(&s, &l1)| can(s, l1))
        {
            return serial_tree_kda(inp, leaf);
        }
    }
    TreeWyResult { out, leaf_state }
}

/// Exact serial KDA reference over an arbitrary parent tree.
fn serial_tree_kda(inp: &TreeWyInput<'_>, leaf: usize) -> TreeWyResult {
    let (m, dk, dv) = (inp.parents.len(), inp.dk, inp.dv);
    let mut states: Vec<Vec<f32>> = Vec::with_capacity(m);
    let mut out = vec![0.0f32; m * dv];
    for t in 0..m {
        let p = inp.parents[t];
        let mut s = if p != TREE_ROOT && (p as usize) < t {
            states[p as usize].clone()
        } else {
            inp.state0.to_vec()
        };
        let (qk_off, v_off, beta) = (t * dk, t * dv, inp.rate[t]);
        let mut pred = vec![0.0f32; dv];
        for d in 0..dk {
            let g = inp.decay[qk_off + d].exp();
            let kv = inp.k[qk_off + d];
            let row = d * dv;
            for (pv, cell) in pred.iter_mut().zip(&mut s[row..row + dv]) {
                *cell *= g;
                *pv += *cell * kv;
            }
        }
        for d in 0..dk {
            let (kv, qv, row) = (inp.k[qk_off + d], inp.q[qk_off + d], d * dv);
            for v_i in 0..dv {
                let delta = beta * (inp.v[v_off + v_i] - pred[v_i]);
                s[row + v_i] += kv * delta;
                out[v_off + v_i] += s[row + v_i] * qv;
            }
        }
        for val in &mut out[v_off..v_off + dv] {
            *val *= inp.scale;
        }
        states.push(s);
    }
    TreeWyResult {
        out,
        leaf_state: states[leaf].clone(),
    }
}

fn det_vec(n: usize, mut s: u64, lo: f32, hi: f32) -> Vec<f32> {
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            lo + (hi - lo) * (((s >> 33) as f32) / ((1u64 << 31) as f32))
        })
        .collect()
}

/// Returns `(max_abs_err, max_norm_err)` where `norm = |a-b|/max(1,|b|)`.
fn max_err(a: &[f32], b: &[f32]) -> (f32, f32) {
    a.iter()
        .zip(b)
        .fold((0.0f32, 0.0f32), |(ma, mn), (&x, &y)| {
            assert!(x.is_finite() && y.is_finite(), "non-finite value");
            let d = (x - y).abs();
            (ma.max(d), mn.max(d / y.abs().max(1.0)))
        })
}

/// CPU FP32 Tree-WY check (not BF16 device parity).
pub fn verify_vd_tree(parents: &[u32], leaf: usize, decay_lo: f32, seed: u64) -> (f32, f32) {
    let (m, dk, dv) = (parents.len(), 128usize, 32usize);
    let q = det_vec(m * dk, seed + 1, -0.25, 0.25);
    let k = det_vec(m * dk, seed + 2, -0.2, 0.2);
    let v = det_vec(m * dv, seed + 3, -0.5, 0.5);
    let decay = det_vec(m * dk, seed + 4, decay_lo, -0.02);
    let rate = det_vec(m, seed + 5, 0.05, 0.9);
    let state0 = det_vec(dk * dv, seed + 6, -0.2, 0.2);
    let inp = TreeWyInput {
        q: &q,
        k: &k,
        v: &v,
        decay: &decay,
        rate: &rate,
        parents,
        state0: &state0,
        scale: 1.0 / (dk as f32).sqrt(),
        dk,
        dv,
    };
    let wy = eval_vd_tree(&inp, leaf);
    let rf = serial_tree_kda(&inp, leaf);
    let (oa, on) = max_err(&wy.out, &rf.out);
    let (sa, sn) = max_err(&wy.leaf_state, &rf.leaf_state);
    (oa.max(sa), on.max(sn))
}

/// Verifies `-inf`, `NaN`, `-120`, and `+0.5` decays on CPU evaluators.
pub fn verify_vd_special() {
    let (m, dk, dv) = (4usize, 16usize, 8usize);
    let parents = [TREE_ROOT, 0, 1, 2];
    let q = det_vec(m * dk, 901, -0.3, 0.3);
    let kz = vec![0.0f32; m * dk];
    let vz = vec![0.0f32; m * dv];
    let rate = vec![0.5f32; m];
    let state0 = vec![1.5f32; dk * dv];
    for val in [f32::NEG_INFINITY, -120.0, 0.0, 0.5] {
        let decay = vec![val; m * dk];
        let inp = TreeWyInput {
            q: &q,
            k: &kz,
            v: &vz,
            decay: &decay,
            rate: &rate,
            parents: &parents,
            state0: &state0,
            scale: 1.0,
            dk,
            dv,
        };
        let (wy, rf) = (eval_vd_tree(&inp, 3), serial_tree_kda(&inp, 3));
        assert!(
            max_err(&wy.out, &rf.out).0 < 1e-5 && max_err(&wy.leaf_state, &rf.leaf_state).0 < 1e-5
        );
        if val.is_infinite() {
            assert!(wy.out.iter().all(|&x| x == 0.0) && wy.leaf_state.iter().all(|&x| x == 0.0));
        }
    }
    let decay = vec![f32::NAN; m * dk];
    let inp = TreeWyInput {
        q: &q,
        k: &kz,
        v: &vz,
        decay: &decay,
        rate: &rate,
        parents: &parents,
        state0: &state0,
        scale: 1.0,
        dk,
        dv,
    };
    let (wy, rf) = (eval_vd_tree(&inp, 3), serial_tree_kda(&inp, 3));
    assert!(wy.out.iter().all(|x| x.is_nan()) && rf.out.iter().all(|x| x.is_nan()));
    assert!(wy.leaf_state.iter().all(|x| x.is_nan()) && rf.leaf_state.iter().all(|x| x.is_nan()));
    // Finite +50,+50 chain where exp(50)*exp(50) overflows f32.
    let (mut qp, mut sp) = (vec![0.0f32; 2 * dk], vec![0.0f32; dk * dv]);
    (qp[0], qp[dk], sp[0]) = (1.0, 1.0, 1e-30);
    let dp = vec![50.0f32; 2 * dk];
    let p2 = [TREE_ROOT, 0];
    let inp_p = TreeWyInput {
        q: &qp,
        k: &kz[..2 * dk],
        v: &vz[..2 * dv],
        decay: &dp,
        rate: &[0.0, 0.0],
        parents: &p2,
        state0: &sp,
        scale: 1.0,
        dk,
        dv,
    };
    let (wyp, rfp) = (eval_vd_tree(&inp_p, 1), serial_tree_kda(&inp_p, 1));
    assert_eq!(wyp.out, rfp.out);
    assert_eq!(wyp.leaf_state, rfp.leaf_state);
    assert!(wyp.out[dv].is_finite() && wyp.out[dv] > 1e13);
    // Finite -52,-52 chain where exp(-104) underflows to zero.
    let (mut qu, mut su) = (vec![0.0f32; 2 * dk], vec![0.0f32; dk * dv]);
    (qu[dk], su[0]) = (1e20, 1e38);
    let du = vec![-52.0f32; 2 * dk];
    let inp_u = TreeWyInput {
        q: &qu,
        k: &kz[..2 * dk],
        v: &vz[..2 * dv],
        decay: &du,
        rate: &[0.0, 0.0],
        parents: &p2,
        state0: &su,
        scale: 1.0,
        dk,
        dv,
    };
    let (wyu, rfu) = (eval_vd_tree(&inp_u, 1), serial_tree_kda(&inp_u, 1));
    assert_eq!(wyu.out, rfu.out);
    assert_eq!(wyu.leaf_state, rfu.leaf_state);
    assert!(wyu.out[dv].is_finite() && (wyu.out[dv] - 6.813_557e12).abs() / 6.813_557e12 < 1e-4);
    // Finite q=k=2^70, v=2^-70 where q*k overflows f32.
    let (mut qo, mut ko, mut vo) = (vec![0.0; dk], vec![0.0; dk], vec![0.0; dv]);
    (qo[0], ko[0], vo[0]) = (2.0f32.powi(70), 2.0f32.powi(70), 2.0f32.powi(-70));
    let inp_o = TreeWyInput {
        q: &qo,
        k: &ko,
        v: &vo,
        decay: &vec![0.0; dk],
        rate: &[1.0],
        parents: &[TREE_ROOT],
        state0: &vec![0.0; dk * dv],
        scale: 1.0,
        dk,
        dv,
    };
    let (wyo, rfo) = (eval_vd_tree(&inp_o, 0), serial_tree_kda(&inp_o, 0));
    assert_eq!(wyo.out, rfo.out);
    assert_eq!(wyo.leaf_state, rfo.leaf_state);
    assert!(wyo.out[0] == 2.0f32.powi(70) && wyo.leaf_state[0] == 1.0);
    // Four-row CQ BF16 residual case: S=(-16,0), q=(1,1), k=(1,2^-9).
    let (mut q4, mut k4, mut s4) = (vec![0.0; 4 * dk], vec![0.0; 4 * dk], vec![0.0; dk * dv]);
    (s4[0], q4[0], q4[1], k4[0], k4[1]) = (-16.0, 1.0, 1.0, 1.0, 2.0f32.powi(-9));
    let inp_c = TreeWyInput {
        q: &q4,
        k: &k4,
        v: &vec![0.0; 4 * dv],
        decay: &vec![0.0; 4 * dk],
        rate: &[1.0, 0.0, 0.0, 0.0],
        parents: &[TREE_ROOT, 0, 1, 2],
        state0: &s4,
        scale: 1.0,
        dk,
        dv,
    };
    let (wyc, rfc) = (eval_vd_tree(&inp_c, 3), serial_tree_kda(&inp_c, 3));
    assert_eq!(wyc.out, rfc.out);
    assert_eq!(wyc.leaf_state, rfc.leaf_state);
    assert!((wyc.out[0] - 1.0 / 32.0).abs() < 1e-7);
    let ((cq_hi, cq_lo), (u_hi, u_lo)) = (bf16_hilo(1.0 + 2.0f32.powi(-9)), bf16_hilo(16.0));
    assert_eq!(
        -16.0 + cq_hi * u_hi + cq_hi * u_lo + cq_lo * u_hi,
        1.0 / 32.0
    );
    // Cancellation-sensitive erasure S=(2^38, 1), k=(1,0), q=(1,1).
    let (mut qe, mut ke, mut se) = (vec![0.0; dk], vec![0.0; dk], vec![0.0; dk * dv]);
    (se[0], se[dv], ke[0], qe[0], qe[1]) = (2.0f32.powi(38), 1.0, 1.0, 1.0, 1.0);
    let inp_e = TreeWyInput {
        q: &qe,
        k: &ke,
        v: &vec![0.0; dv],
        decay: &vec![0.0; dk],
        rate: &[1.0],
        parents: &[TREE_ROOT],
        state0: &se,
        scale: 1.0,
        dk,
        dv,
    };
    let (wye, rfe) = (eval_vd_tree(&inp_e, 0), serial_tree_kda(&inp_e, 0));
    assert_eq!(wye.out, rfe.out);
    assert_eq!(wye.leaf_state, rfe.leaf_state);
    assert_eq!(
        (wye.out[0], wye.leaf_state[0], wye.leaf_state[dv]),
        (1.0, 0.0, 1.0)
    );
    // CQ dot-product cancellation before split: exact-BF16 and F32 q cases.
    let (z4d, z4v, zst) = (vec![0.0; 4 * dk], vec![0.0; 4 * dv], vec![0.0; dk * dv]);
    let (mut qd, mut kd, mut vd) = (z4d.clone(), z4d.clone(), z4v.clone());
    (kd[0], kd[1], kd[8], qd[0], qd[1], qd[8], vd[0]) =
        (1.0, 1.0, -1.0, 1.0, 2.0f32.powi(-25), 1.0, 2.0f32.powi(26));
    let inp_d = TreeWyInput {
        q: &qd,
        k: &kd,
        v: &vd,
        decay: &z4d,
        rate: &[0.5, 0.0, 0.0, 0.0],
        parents: &[TREE_ROOT, 0, 1, 2],
        state0: &zst,
        scale: 1.0,
        dk,
        dv,
    };
    let (wyd, rfd) = (eval_vd_tree(&inp_d, 3), serial_tree_kda(&inp_d, 3));
    assert_eq!(wyd.out, rfd.out);
    let (mut qd2, mut kd2) = (qd.clone(), kd.clone());
    (kd2[1], kd2[8], qd2[1], qd2[8]) = (-1.0, 1.0, 1.0, 2.0f32.powi(-25));
    let inp_d2 = TreeWyInput {
        q: &qd2,
        k: &kd2,
        ..inp_d
    };
    let (wyd2, rfd2) = (eval_vd_tree(&inp_d2, 3), serial_tree_kda(&inp_d2, 3));
    assert_eq!((wyd2.out[0], rfd2.out[0]), (1.0, 1.0));
    let (mut qm, mut km, mut vm) = (z4d.clone(), z4d.clone(), z4v.clone());
    (qm[0], qm[1], km[0], km[1], vm[0]) = (1.0 + 2.0f32.powi(-9), 1.0, 1.0, -1.0, 1024.0);
    let inp_m = TreeWyInput {
        q: &qm,
        k: &km,
        v: &vm,
        ..inp_d
    };
    let (wym, rfm) = (eval_vd_tree(&inp_m, 3), serial_tree_kda(&inp_m, 3));
    assert_eq!((wym.out[0], rfm.out[0]), (1.0, 1.0));
    // 17-row U-solve cancellation across warps (rows 0, 1, 16).
    let (mut q17, mut k17, mut v17, mut b17) = (
        vec![0.0; 17 * dk],
        vec![0.0; 17 * dk],
        vec![0.0; 17 * dv],
        vec![0.0; 17],
    );
    for &(r, vv) in &[(0usize, 1.0f32), (1, 2.0), (16, 2.03125)] {
        (q17[r * dk], k17[r * dk], v17[r * dv], b17[r]) = (1.0, 1.0, vv, 1.0);
    }
    let p17: Vec<u32> = (0..17u32)
        .map(|i| if i == 0 { TREE_ROOT } else { i - 1 })
        .collect();
    let inp_17 = TreeWyInput {
        q: &q17,
        k: &k17,
        v: &v17,
        decay: &vec![0.0; 17 * dk],
        rate: &b17,
        parents: &p17,
        state0: &zst,
        scale: 1.0,
        dk,
        dv,
    };
    let (wy17, rf17) = (eval_vd_tree(&inp_17, 16), serial_tree_kda(&inp_17, 16));
    assert_eq!(wy17.out, rf17.out);
    assert_eq!(wy17.leaf_state, rf17.leaf_state);
    assert_eq!(wy17.out[16 * dv], 2.03125);
    // Seeded non-reset q·S and k·S cancellation (both state signs).
    for sgn in [1.0f32, -1.0] {
        let mut ss = vec![0.0f32; dk * dv];
        (ss[0], ss[dv]) = (sgn * 262_657.0, -sgn * 262_656.0);
        let mut qq = vec![0.0f32; 4 * dk];
        for r in 0..4 {
            (qq[r * dk], qq[r * dk + 1]) = (1.0, 1.0);
        }
        let inp_qs = TreeWyInput {
            q: &qq,
            k: &z4d,
            v: &z4v,
            decay: &z4d,
            rate: &[1.0; 4],
            parents: &[TREE_ROOT, 0, 1, 2],
            state0: &ss,
            scale: 1.0,
            dk,
            dv,
        };
        let (wyq, rfq) = (eval_vd_tree(&inp_qs, 3), serial_tree_kda(&inp_qs, 3));
        assert_eq!(wyq.out, rfq.out);
        assert!((0..4).all(|r| wyq.out[r * dv] == sgn));
        let (bfq, fvq, l1q) = verify_vd_bf16(&[(1.0, 0.0, ss[0]), (1.0, 0.0, ss[dv])]);
        assert_eq!((bfq, fvq), (sgn, sgn));
        assert!(vd_bf16_close(bfq, fvq, l1q));
        let (mut qk, mut kk) = (vec![0.0f32; 4 * dk], vec![0.0f32; 4 * dk]);
        for r in 0..4 {
            qk[r * dk + 2] = 1.0;
        }
        (kk[0], kk[1], kk[2]) = (1.0, 1.0, 1.0);
        let inp_ks = TreeWyInput {
            q: &qk,
            k: &kk,
            rate: &[0.5, 0.0, 0.0, 0.0],
            ..inp_qs
        };
        let (wyk, rfk) = (eval_vd_tree(&inp_ks, 3), serial_tree_kda(&inp_ks, 3));
        assert_eq!(wyk.out, rfk.out);
        assert_eq!(wyk.leaf_state, rfk.leaf_state);
        assert_eq!(
            (wyk.out[0], wyk.leaf_state[2 * dv]),
            (-0.5 * sgn, -0.5 * sgn)
        );
        // Outgoing-state cancellation: zero-query update plus non-reset read.
        let (mut so, mut ko, mut vo) =
            (vec![0.0f32; dk * dv], vec![0.0; 4 * dk], vec![0.0; 4 * dv]);
        (so[0], ko[0], vo[0]) = (sgn * 262_656.0, 1.0, sgn);
        let inp_os = TreeWyInput {
            q: &z4d,
            k: &ko,
            v: &vo,
            decay: &z4d,
            rate: &[1.0, 0.0, 0.0, 0.0],
            parents: &[TREE_ROOT, 0, 1, 2],
            state0: &so,
            scale: 1.0,
            dk,
            dv,
        };
        let (wyo, rfo) = (eval_vd_tree(&inp_os, 3), serial_tree_kda(&inp_os, 3));
        assert_eq!((wyo.out, wyo.leaf_state[0]), (rfo.out, sgn));
        let mut qr = vec![0.0f32; dk];
        qr[0] = 1.0;
        let inp_rd = TreeWyInput {
            q: &qr,
            k: &z4d[..dk],
            v: &z4v[..dv],
            decay: &z4d[..dk],
            rate: &[0.0],
            parents: &[TREE_ROOT],
            state0: &wyo.leaf_state,
            scale: 1.0,
            dk,
            dv,
        };
        assert_eq!(eval_vd_tree(&inp_rd, 0).out[0], sgn);
        // CUDA BF16 hi+lo state model: unguarded 0, guarded replay.
        let (rh, rl) = bf16_hilo(sgn - so[0]);
        let (uh, ul) = bf16_hilo(rh + rl);
        let (s_fast, s_l1) = (so[0] + uh + ul, so[0].abs() + uh.abs());
        assert_eq!(s_fast, 0.0);
        assert!(s_l1 > 0.0 && s_fast.abs() < 1e-2 * s_l1);
        assert_eq!(so[0] + (sgn - so[0]), sgn);
    }
    // Long wide commit: zero first half, second-half read.
    let dv_w = 128usize;
    let (mut kw, mut vw, mut bw) = (vec![0.0; 17 * dk], vec![0.0; 17 * dv_w], vec![0.0; 17]);
    (kw[0], kw[dk], kw[dk + 1], bw[0], bw[1]) = (1.0, 1.0, 1.0, 1.0, 1.0);
    (vw[16], vw[dv_w + 16]) = (262_656.0, 262_657.0);
    let (zwq, zws) = (vec![0.0; 17 * dk], vec![0.0; dk * dv_w]);
    let inp_wc = TreeWyInput {
        q: &zwq,
        k: &kw,
        v: &vw,
        decay: &zwq,
        rate: &bw,
        parents: &p17,
        state0: &zws,
        scale: 1.0,
        dk,
        dv: dv_w,
    };
    let (wyw, rfw) = (eval_vd_tree(&inp_wc, 16), serial_tree_kda(&inp_wc, 16));
    assert_eq!((wyw.out, wyw.leaf_state[dv_w + 16]), (rfw.out, 1.0));
    assert_eq!(wyw.leaf_state, rfw.leaf_state);
    let mut qw = vec![0.0f32; dk];
    qw[1] = 1.0;
    let inp_wrd = TreeWyInput {
        q: &qw,
        k: &zwq[..dk],
        v: &zws[..dv_w],
        decay: &zwq[..dk],
        rate: &[0.0],
        parents: &[TREE_ROOT],
        state0: &wyw.leaf_state,
        scale: 1.0,
        dk,
        dv: dv_w,
    };
    let rdw = eval_vd_tree(&inp_wrd, 0);
    assert_eq!(rdw.out[16], 1.0);
    assert!(
        rdw.out
            .iter()
            .enumerate()
            .all(|(c, &x)| x == f32::from(c == 16))
    );
    let ((r0h, r0l), (r1h, r1l)) = (bf16_hilo(vw[16]), bf16_hilo(vw[dv_w + 16]));
    let (u1_fast, l1_live) = (-(r0h + r0l) + (r1h + r1l), vw[16] + vw[dv_w + 16]);
    assert_eq!((u1_fast, l1_live), (0.0, 525_313.0));
    assert!(u1_fast.abs() < 1e-2 * l1_live && (vw[dv_w + 16] - vw[16]) == 1.0);
    // Inverse-formation cancellation: 4-row, 17-row padded, and cross-block 18-row.
    let (mut q_e2, p26, m26) = (vec![0.0f32; dk], 2.0f32.powi(26), 2.0f32.powi(-26));
    q_e2[2] = 1.0;
    for (n, [r0, r1, r2, r3]) in [
        (4usize, [0usize, 1, 2, 3]),
        (17, [0, 1, 2, 3]),
        (18, [0, 8, 16, 17]),
    ] {
        let (mut ki, mut vi, mut bi) = (vec![0.0; n * dk], vec![0.0; n * dv_w], vec![0.0; n]);
        (ki[r0 * dk], ki[r0 * dk + 1], bi[r0], vi[r0 * dv_w]) = (1.0, m26, 1.0, p26);
        (ki[r1 * dk], bi[r1]) = (1.0, 1.0);
        (ki[r2 * dk], ki[r2 * dk + 1], ki[r2 * dk + 2], bi[r2]) = (1.0, 1.0, 1.0, 0.5);
        (ki[r3 * dk], bi[r3], vi[r3 * dv_w]) = (1.0, 1.0, p26);
        let pi: Vec<u32> = (0..n as u32)
            .map(|i| if i == 0 { TREE_ROOT } else { i - 1 })
            .collect();
        let zi = vec![0.0f32; n * dk];
        let inp_i = TreeWyInput {
            q: &zi,
            k: &ki,
            v: &vi,
            decay: &zi,
            rate: &bi,
            parents: &pi,
            state0: &zws,
            scale: 1.0,
            dk,
            dv: dv_w,
        };
        let (wyi, rfi) = (eval_vd_tree(&inp_i, n - 1), serial_tree_kda(&inp_i, n - 1));
        assert_eq!((wyi.out, wyi.leaf_state[2 * dv_w]), (rfi.out, -0.5));
        assert_eq!(wyi.leaf_state, rfi.leaf_state);
        let inp_ird = TreeWyInput {
            q: &q_e2,
            k: &zi[..dk],
            v: &zws[..dv_w],
            decay: &zi[..dk],
            rate: &[0.0],
            parents: &[TREE_ROOT],
            state0: &wyi.leaf_state,
            scale: 1.0,
            dk,
            dv: dv_w,
        };
        let ird = eval_vd_tree(&inp_ird, 0);
        assert_eq!(ird.out[0], -0.5);
        assert!(ird.out[1..].iter().all(|&x| x == 0.0));
        let mut ml = vec![vec![0.0f32; n]; n];
        (ml[r1][r0], ml[r2][r0], ml[r2][r1]) = (1.0, 0.5, 0.5);
        (ml[r3][r0], ml[r3][r1], ml[r3][r2]) = (1.0, 1.0, 1.0);
        let (inv_m, inv_can) = invert_unit_lower(&ml);
        assert_eq!((inv_m[r2][r0], inv_can), (0.0, true));
    }
    // Stage 2a/3a intermediate-product branch witness + control.
    for (n, [r0, r1, r2, r3]) in [(10usize, [0usize, 1, 8, 9]), (18, [0, 1, 16, 17])] {
        let (mut ki, mut bi) = (vec![0.0f32; n * dk], vec![0.0f32; n]);
        (ki[r0 * dk], ki[r0 * dk + 1], ki[r0 * dk + 2], bi[r0]) = (1.0, 1.0, 1.0, 0.5);
        (ki[r1 * dk], bi[r1], ki[r2 * dk + 1], bi[r2]) = (1.0, 1.0, 1.0, 1.0);
        (ki[r3 * dk], ki[r3 * dk + 1], ki[r3 * dk + 2], bi[r3]) = (2.0, 1.0, -2.0, 0.125);
        let pi: Vec<u32> = (0..n as u32)
            .map(|i| if i == 0 { TREE_ROOT } else { i - 1 })
            .collect();
        let (zi, zvi) = (vec![0.0f32; n * dk], vec![0.0f32; n * dv_w]);
        let inp_b = TreeWyInput {
            q: &zi,
            k: &ki,
            v: &zvi,
            decay: &zi,
            rate: &bi,
            parents: &pi,
            state0: &zws,
            scale: 1.0,
            dk,
            dv: dv_w,
        };
        let (wyb, rfb) = (eval_vd_tree(&inp_b, n - 1), serial_tree_kda(&inp_b, n - 1));
        assert_eq!((wyb.out, wyb.leaf_state), (rfb.out, rfb.leaf_state));
        let mut ml = vec![vec![0.0f32; n]; n];
        (ml[r1][r0], ml[r2][r0], ml[r3][r0]) = (1.0, 1.0, 0.125);
        (ml[r3][r1], ml[r3][r2]) = (0.25, 0.125);
        let (inv_b, can_b) = invert_unit_lower(&ml);
        assert_eq!((inv_b[r3][r0], can_b), (0.25, true));
        ml[r3][r0] = 0.375;
        let (inv_ok, can_ok) = invert_unit_lower(&ml);
        assert_eq!((inv_ok[r3][r0], can_ok), (0.0, true));
        ml[r3][r1] = 0.0;
        let (inv_nc, can_nc) = invert_unit_lower(&ml);
        assert_eq!((inv_nc[r3][r0], can_nc), (-0.25, false));
    }
    for ts in [
        &[(2.0f32.powi(-22), -80.0, 2.0f32.powi(126))][..],
        &[(2.0f32.powi(-40), -80.0, 1e12)],
        &[(2.0f32.powi(-22), -80.0, 1e10)],
        &[(1.0, -40.0, 1e12)],
        &[(1.0, -1.0, 1024.0), (1.0, 0.0, -376.7085)],
        &[
            (1.0, -1.0, 16.03125),
            (1.0, 0.0, -5.8975),
            (-0.75, -0.3, 3.17159),
            (0.5, -2.0, -7.25),
        ],
    ] {
        let (g, w, l1) = verify_vd_bf16(ts);
        assert!(vd_bf16_close(g, w, l1));
    }
}

fn bf16_hilo(x: f32) -> (f32, f32) {
    let hi = f32::from(Bf16::from(x));
    (hi, f32::from(Bf16::from(x - hi)))
}

/// CPU model of `delta_tree_wy.cu` BF16 `hi+lo` query projection.
pub fn verify_vd_bf16(terms: &[(f32, f32, f32)]) -> (f32, f32, f32) {
    let (m, dk, dv) = (4usize, 128usize, 16usize);
    assert!(terms.len() <= dk);
    let (mut q, mut state0, mut decay) = (
        vec![0.0f32; m * dk],
        vec![0.0f32; dk * dv],
        vec![0.0f32; m * dk],
    );
    for (d, &(qd, gd, sd)) in terms.iter().enumerate() {
        (q[d], decay[d], state0[d * dv]) = (qd, gd, sd);
    }
    let (k, v, rate) = (vec![0.0f32; m * dk], vec![0.0f32; m * dv], vec![0.0f32; m]);
    let parents = [TREE_ROOT, 0, 1, 2];
    let inp = TreeWyInput {
        q: &q,
        k: &k,
        v: &v,
        decay: &decay,
        rate: &rate,
        parents: &parents,
        state0: &state0,
        scale: 1.0,
        dk,
        dv,
    };
    let rf = serial_tree_kda(&inp, 3);
    // Replay sequentially when operands leave MMA domain.
    let mut bad = false;
    let mut cond_l1 = 0.0f32;
    for d in 0..dk {
        let (qd, gd, s0) = (q[d], decay[d], state0[d * dv]);
        let g = gd.exp();
        if !fast_decay(gd) || !vd_op_ok(s0, VD_OP_MAX) || !vd_scaled_ok(qd, g, VD_K_MAX) {
            bad = true;
        }
        cond_l1 += ((s0 * g) * qd).abs();
    }
    if bad {
        let seq_out = (0..dk).fold(0.0f32, |acc, d| {
            acc + (state0[d * dv] * decay[d].exp()) * q[d]
        });
        return (seq_out, rf.out[0], cond_l1);
    }
    // Device splits `q*exp(c_cum)` and `s0` into BF16 `hi+lo` pairs.
    let (mut hi_acc, mut lo_acc, mut pqa) = (0.0f32, 0.0f32, 0.0f32);
    for d in 0..dk {
        let (qt, s0) = (q[d] * decay[d].exp(), state0[d * dv]);
        let ((qh, ql), (sh, sl)) = (bf16_hilo(qt), bf16_hilo(s0));
        hi_acc += qh * sh + qh * sl;
        lo_acc += ql * sh;
        pqa += (qh * sh).abs();
    }
    let proj = hi_acc + lo_acc;
    let l1 = pqa.max(proj.abs());
    if !proj.is_finite() || !l1.is_finite() || (l1 > 0.0 && proj.abs() < 1e-2 * l1) {
        let seq_out = (0..dk).fold(0.0f32, |acc, d| {
            acc + (state0[d * dv] * decay[d].exp()) * q[d]
        });
        return (seq_out, rf.out[0], cond_l1);
    }
    (proj, rf.out[0], cond_l1)
}
