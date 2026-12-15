//! Generalized log-domain vector-decay Tree-WY evaluator and verifier.

/// Sentinel parent value for a tree root reading `state0`.
pub const TREE_ROOT: u32 = u32::MAX;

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

fn clamp_d(x: f32) -> f32 {
    x.clamp(-88.0, 0.0)
}

/// Exact in-place inversion of unit lower-triangular `(I + L)`.
fn invert_unit_lower(mat_l: &[Vec<f32>]) -> Vec<Vec<f32>> {
    let m = mat_l.len();
    let mut inv = vec![vec![0.0f32; m]; m];
    for i in 0..m {
        inv[i][i] = 1.0;
        let (prev, rest) = inv.split_at_mut(i);
        for (j, slot) in rest[0].iter_mut().enumerate().take(i) {
            let mut acc = 0.0f32;
            for (k, prev_row) in prev.iter().enumerate().skip(j) {
                acc = mat_l[i][k].mul_add(prev_row[j], acc);
            }
            *slot = -acc;
        }
    }
    inv
}

/// Evaluates arbitrary-tree vector-decay KDA via non-expansive log-domain WY.
fn eval_vd_tree(inp: &TreeWyInput<'_>, leaf: usize) -> TreeWyResult {
    let (m, dk, dv) = (inp.parents.len(), inp.dk, inp.dv);
    assert!(m > 0 && m <= 32 && leaf < m);

    // Build ancestor bitmasks and per-dim cumulative log-decays C_{t,d}.
    let mut anc = vec![0u32; m];
    let mut c_cum = vec![vec![0.0f32; dk]; m];
    for t in 0..m {
        let p = inp.parents[t];
        let d_off = t * dk;
        if p != TREE_ROOT && (p as usize) < t {
            let pu = p as usize;
            anc[t] = anc[pu] | (1u32 << t);
            let (prev, rest) = c_cum.split_at_mut(t);
            for ((dst, &par), &raw) in rest[0]
                .iter_mut()
                .zip(&prev[pu])
                .zip(&inp.decay[d_off..d_off + dk])
            {
                *dst = par + clamp_d(raw);
            }
        } else {
            anc[t] = 1u32 << t;
            for (dst, &raw) in c_cum[t].iter_mut().zip(&inp.decay[d_off..d_off + dk]) {
                *dst = clamp_d(raw);
            }
        }
    }

    // Single read-only projection [H_k, H_q] = [K_tilde, Q_tilde] * S_0.
    let mut rhs = vec![vec![0.0f32; dv]; m];
    let mut h_q = vec![vec![0.0f32; dv]; m];
    for t in 0..m {
        let qk_off = t * dk;
        let v_off = t * dv;
        let beta = inp.rate[t];
        for j in 0..dv {
            let (mut hk, mut hqv) = (0.0f32, 0.0f32);
            for (d, &ct) in c_cum[t].iter().enumerate() {
                let eg = ct.exp();
                let sv = inp.state0[d * dv + j];
                hk = (eg * inp.k[qk_off + d]).mul_add(sv, hk);
                hqv = (eg * inp.q[qk_off + d]).mul_add(sv, hqv);
            }
            rhs[t][j] = beta * (inp.v[v_off + j] - hk);
            h_q[t][j] = hqv;
        }
    }

    // Non-expansive log-domain pair inner products (C_t - C_j <= 0).
    let mut mat_l = vec![vec![0.0f32; m]; m];
    let mut mat_cq = vec![vec![0.0f32; m]; m];
    for t in 0..m {
        let qk_t = t * dk;
        let beta = inp.rate[t];
        for j in 0..=t {
            if ((anc[t] >> j) & 1) == 0 {
                continue;
            }
            let k_j = j * dk;
            let (mut sk, mut sq) = (0.0f32, 0.0f32);
            for (d, (&ct, &cj)) in c_cum[t].iter().zip(&c_cum[j]).enumerate() {
                let diff = ct - cj;
                debug_assert!(diff <= 0.0);
                let w = diff.exp() * inp.k[k_j + d];
                if j < t {
                    sk = inp.k[qk_t + d].mul_add(w, sk);
                }
                sq = inp.q[qk_t + d].mul_add(w, sq);
            }
            if j < t {
                mat_l[t][j] = beta * sk;
            }
            mat_cq[t][j] = sq;
        }
    }

    // Solve U = (I + L)^(-1) rhs and emit O.
    let inv = invert_unit_lower(&mat_l);
    let mut u_mat = vec![vec![0.0f32; dv]; m];
    for t in 0..m {
        for j in 0..=t {
            let w = inv[t][j];
            if w == 0.0 {
                continue;
            }
            for (dst, &rv) in u_mat[t].iter_mut().zip(&rhs[j]) {
                *dst = w.mul_add(rv, *dst);
            }
        }
    }
    let mut out = vec![0.0f32; m * dv];
    for t in 0..m {
        let o_off = t * dv;
        for v_i in 0..dv {
            let mut acc = h_q[t][v_i];
            for j in 0..=t {
                if ((anc[t] >> j) & 1) != 0 {
                    acc = mat_cq[t][j].mul_add(u_mat[j][v_i], acc);
                }
            }
            out[o_off + v_i] = acc * inp.scale;
        }
    }

    // Reconstruct committed state at `leaf` via rank-|anc(leaf)| update.
    let mut leaf_state = vec![0.0f32; dk * dv];
    for (d, &cl) in c_cum[leaf].iter().enumerate() {
        let sc = cl.exp();
        let row = d * dv;
        for (dst, &s0) in leaf_state[row..row + dv]
            .iter_mut()
            .zip(&inp.state0[row..row + dv])
        {
            *dst = s0 * sc;
        }
        for (j, (cj_row, uj_row)) in c_cum.iter().zip(&u_mat).enumerate().take(leaf + 1) {
            if ((anc[leaf] >> j) & 1) == 0 {
                continue;
            }
            let kw = (cl - cj_row[d]).exp() * inp.k[j * dk + d];
            for (dst, &uv) in leaf_state[row..row + dv].iter_mut().zip(uj_row) {
                *dst = kw.mul_add(uv, *dst);
            }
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
            let g = clamp_d(inp.decay[qk_off + d]).exp();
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

fn max_err(a: &[f32], b: &[f32]) -> (f32, f32) {
    a.iter()
        .zip(b)
        .fold((0.0f32, 0.0f32), |(ma, mr), (&x, &y)| {
            assert!(x.is_finite() && y.is_finite(), "non-finite value");
            let d = (x - y).abs();
            (ma.max(d), mr.max(d / y.abs().max(1.0)))
        })
}

/// Verifies vector-decay Tree-WY vs serial KDA across one tree.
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
    let (oa, or) = max_err(&wy.out, &rf.out);
    let (sa, sr) = max_err(&wy.leaf_state, &rf.leaf_state);
    (oa.max(sa), or.max(sr))
}
