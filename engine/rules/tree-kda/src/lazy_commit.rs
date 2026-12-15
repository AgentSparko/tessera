//! Single-pass causal-WY lazy KDA and conv commit helpers.

use crate::MAX_NODES;

/// CUDA source for single-pass causal-WY lazy KDA commit+peek.
pub const LAZY_KDA_CU: &str = include_str!("lazy_kda.cu");
/// CUDA source for single-pass lazy conv commit+peek.
pub const LAZY_CONV_CU: &str = include_str!("lazy_conv.cu");

/// Exported entry names for the lazy KDA CUDA kernel.
pub const LAZY_KDA_ENTRIES: &[&str] = &[
    "cuda_kda_lazy_wy_128_vd",
    "cuda_kda_lazy_wy_128_vd_bf16",
    "cuda_kda_lazy_wy_128_vd_flush",
];

/// Exported entry names for the lazy conv CUDA kernel.
pub const LAZY_CONV_ENTRIES: &[&str] = &[
    "cuda_conv_lazy_128",
    "cuda_conv_lazy_128_bf16",
    "cuda_conv_lazy_128_rms",
    "cuda_conv_lazy_128_rms_bf16",
    "cuda_conv_lazy_128_flush",
    "cuda_conv_lazy_128_flush_bf16",
];

const ROOT: u32 = u32::MAX;

/// Compact saved `(C, k, d)` buffer from step N-1 peek.
#[derive(Clone, Debug, Default)]
pub struct LazyKdaBuf {
    pub c: Vec<f32>,
    pub k: Vec<f32>,
    pub d: Vec<f32>,
    pub pos: Vec<u32>,
    pub rows: usize,
}

impl LazyKdaBuf {
    /// Byte footprint of `(C, k, d)` for `rows` draft tokens.
    pub fn bytes(rows: usize, heads: usize, kv_heads: usize, dk: usize, dv: usize) -> usize {
        let floats = rows * (heads * dv + kv_heads * dk + heads * dk);
        floats * std::mem::size_of::<f32>()
    }
}

/// Dimensions and inputs for one KDA step (single slot).
pub struct KdaStep<'a> {
    pub q: &'a [f32],
    pub k: &'a [f32],
    pub v: &'a [f32],
    pub decay: &'a [f32],
    pub rate: &'a [f32],
    pub pos: &'a [u32],
    pub parents: &'a [u32],
    pub scale: f32,
    pub heads: usize,
    pub kv_heads: usize,
    pub dk: usize,
    pub dv: usize,
}

fn clamp_d(x: f32) -> f32 {
    x.clamp(-88.0, 0.0)
}

/// Exact single-pass lazy KDA: commits `prev_acc`, peeks `step`.
pub fn lazy_kda_step(
    state: &mut [f32],
    prev: Option<&LazyKdaBuf>,
    prev_acc: &[usize],
    step: Option<&KdaStep<'_>>,
    [heads, kv_heads, dk, dv]: [usize; 4],
) -> (Vec<f32>, LazyKdaBuf) {
    let g_ratio = heads / kv_heads;
    // Phase 1: apply step N-1 accepted rank-k update in log-domain.
    if let Some(pb) = prev
        && !prev_acc.is_empty()
    {
        let mut eff = Vec::with_capacity(prev_acc.len());
        let mut has_rst = false;
        let mut last_p = u32::MAX;
        for &idx in prev_acc {
            let po = pb.pos[idx];
            if po == 0 {
                eff.clear();
                has_rst = true;
                eff.push(idx);
                last_p = 0;
            } else if eff.is_empty() || po != last_p {
                eff.push(idx);
                last_p = po;
            }
        }
        if !eff.is_empty() {
            for h in 0..heads {
                let kh = h / g_ratio;
                let s_off = h * dk * dv;
                let mut g_tot = vec![0.0f32; dk];
                for &idx in &eff {
                    let d_off = (idx * heads + h) * dk;
                    for (gt, &dv_in) in g_tot.iter_mut().zip(&pb.d[d_off..d_off + dk]) {
                        *gt += clamp_d(dv_in);
                    }
                }
                for (d, &gt) in g_tot.iter().enumerate() {
                    let sc = if has_rst { 0.0 } else { gt.exp() };
                    let row = s_off + d * dv;
                    for cell in &mut state[row..row + dv] {
                        *cell *= sc;
                    }
                }
                let mut g_s = vec![0.0f32; dk];
                for &idx in &eff {
                    let d_off = (idx * heads + h) * dk;
                    let k_off = (idx * kv_heads + kh) * dk;
                    let c_off = (idx * heads + h) * dv;
                    for d in 0..dk {
                        g_s[d] += clamp_d(pb.d[d_off + d]);
                        let kw = (g_tot[d] - g_s[d]).exp() * pb.k[k_off + d];
                        let row = s_off + d * dv;
                        for j in 0..dv {
                            state[row + j] = kw.mul_add(pb.c[c_off + j], state[row + j]);
                        }
                    }
                }
            }
        }
    }

    let Some(st) = step else {
        return (Vec::new(), LazyKdaBuf::default());
    };
    let m = st.pos.len();
    assert!(m <= MAX_NODES);
    let mut eff_par = vec![usize::MAX; m];
    let mut zero_rt = vec![false; m];
    let mut dup_src = vec![usize::MAX; m];
    let mut anc_mask = vec![0u32; m];
    for r in 0..m {
        let p = st.parents[r];
        if p != ROOT && (p as usize) < r && st.pos[r] == st.pos[p as usize] {
            let pu = p as usize;
            dup_src[r] = if dup_src[pu] != usize::MAX {
                dup_src[pu]
            } else {
                pu
            };
            continue;
        }
        let ep = if st.pos[r] != 0 && p != ROOT && (p as usize) < r {
            let pu = p as usize;
            if dup_src[pu] != usize::MAX {
                dup_src[pu]
            } else {
                pu
            }
        } else {
            usize::MAX
        };
        eff_par[r] = ep;
        if st.pos[r] == 0 {
            zero_rt[r] = true;
            anc_mask[r] = 1u32 << r;
        } else if ep == usize::MAX {
            zero_rt[r] = false;
            anc_mask[r] = 1u32 << r;
        } else {
            zero_rt[r] = zero_rt[ep];
            anc_mask[r] = anc_mask[ep] | (1u32 << r);
        }
    }

    let mut out = vec![0.0f32; m * heads * dv];
    let mut next_c = vec![0.0f32; m * heads * dv];
    let mut next_k = vec![0.0f32; m * kv_heads * dk];
    let mut next_d = vec![0.0f32; m * heads * dk];
    for h in 0..heads {
        let kh = h / g_ratio;
        let s_off = h * dk * dv;
        let mut c_cum = vec![vec![0.0f32; dk]; m];
        let mut h_q = vec![vec![0.0f32; dv]; m];
        let mut c_sol = vec![vec![0.0f32; dv]; m];
        let mut mat_l = vec![vec![0.0f32; m]; m];
        let mut mat_a = vec![vec![0.0f32; m]; m];
        for r in 0..m {
            if dup_src[r] != usize::MAX {
                continue;
            }
            let qk_off = (r * kv_heads + kh) * dk;
            let d_off = (r * heads + h) * dk;
            let v_off = (r * heads + h) * dv;
            let beta = st.rate[r * heads + h];
            for d in 0..dk {
                let dd = clamp_d(st.decay[d_off + d]);
                c_cum[r][d] = if eff_par[r] == usize::MAX {
                    dd
                } else {
                    c_cum[eff_par[r]][d] + dd
                };
                next_d[d_off + d] = dd;
                next_k[qk_off + d] = st.k[qk_off + d];
            }
            for j in 0..dv {
                let (mut hk, mut hqv) = (0.0f32, 0.0f32);
                if !zero_rt[r] {
                    for d in 0..dk {
                        let eg = c_cum[r][d].exp();
                        let sv = state[s_off + d * dv + j];
                        hk = (eg * st.k[qk_off + d]).mul_add(sv, hk);
                        hqv = (eg * st.q[qk_off + d]).mul_add(sv, hqv);
                    }
                }
                c_sol[r][j] = beta * (st.v[v_off + j] - hk);
                h_q[r][j] = hqv;
            }
            for j in 0..=r {
                if ((anc_mask[r] >> j) & 1) == 0 {
                    continue;
                }
                let kj_off = (j * kv_heads + kh) * dk;
                let (mut sk, mut sq) = (0.0f32, 0.0f32);
                for (d, (&cr, &cj)) in c_cum[r].iter().zip(&c_cum[j]).enumerate() {
                    let w = (cr - cj).exp() * st.k[kj_off + d];
                    if j < r {
                        sk = st.k[qk_off + d].mul_add(w, sk);
                    }
                    sq = st.q[qk_off + d].mul_add(w, sq);
                }
                if j < r {
                    mat_l[r][j] = beta * sk;
                }
                mat_a[r][j] = sq;
            }
            for j in 0..r {
                if ((anc_mask[r] >> j) & 1) == 0 {
                    continue;
                }
                let lij = mat_l[r][j];
                let (lo, hi) = c_sol.split_at_mut(r);
                for (dst, &src) in hi[0].iter_mut().zip(&lo[j]) {
                    *dst = (-lij).mul_add(src, *dst);
                }
            }
            next_c[v_off..v_off + dv].copy_from_slice(&c_sol[r]);
        }
        for (r, &ds) in dup_src.iter().enumerate() {
            let src = if ds != usize::MAX { ds } else { r };
            let o_off = (r * heads + h) * dv;
            for v_i in 0..dv {
                let mut acc = h_q[src][v_i];
                for j in 0..=src {
                    if ((anc_mask[src] >> j) & 1) != 0 {
                        acc = mat_a[src][j].mul_add(c_sol[j][v_i], acc);
                    }
                }
                out[o_off + v_i] = acc * st.scale;
            }
        }
    }
    let next = LazyKdaBuf {
        c: next_c,
        k: next_k,
        d: next_d,
        pos: st.pos.to_vec(),
        rows: m,
    };
    (out, next)
}

/// Exact serial 2-pass reference: peek tree, then commit `acc`.
pub fn serial_kda_peek_commit(state: &mut [f32], st: &KdaStep<'_>, acc: &[usize]) -> Vec<f32> {
    let (m, heads, kv_heads, dk, dv) = (st.pos.len(), st.heads, st.kv_heads, st.dk, st.dv);
    let g_ratio = heads / kv_heads;
    let mut out = vec![0.0f32; m * heads * dv];
    let mut node_s: Vec<Vec<f32>> = vec![Vec::new(); m];
    let mut dup_src = vec![usize::MAX; m];
    for r in 0..m {
        let p = st.parents[r];
        if p != ROOT && (p as usize) < r && st.pos[r] == st.pos[p as usize] {
            let pu = p as usize;
            let src = if dup_src[pu] != usize::MAX {
                dup_src[pu]
            } else {
                pu
            };
            dup_src[r] = src;
            node_s[r] = node_s[src].clone();
            for h in 0..heads {
                let dst = (r * heads + h) * dv;
                let s0 = (src * heads + h) * dv;
                out.copy_within(s0..s0 + dv, dst);
            }
            continue;
        }
        let mut cur = if st.pos[r] == 0 {
            vec![0.0f32; heads * dk * dv]
        } else if p != ROOT && (p as usize) < r {
            node_s[p as usize].clone()
        } else {
            state.to_vec()
        };
        for h in 0..heads {
            let kh = h / g_ratio;
            let s_off = h * dk * dv;
            let qk_off = (r * kv_heads + kh) * dk;
            let d_off = (r * heads + h) * dk;
            let v_off = (r * heads + h) * dv;
            let beta = st.rate[r * heads + h];
            let mut pred = vec![0.0f32; dv];
            for d in 0..dk {
                let g = clamp_d(st.decay[d_off + d]).exp();
                let kv = st.k[qk_off + d];
                let row = s_off + d * dv;
                for j in 0..dv {
                    cur[row + j] *= g;
                    pred[j] += cur[row + j] * kv;
                }
            }
            for d in 0..dk {
                let kv = st.k[qk_off + d];
                let qv = st.q[qk_off + d];
                let row = s_off + d * dv;
                for j in 0..dv {
                    let delta = beta * (st.v[v_off + j] - pred[j]);
                    cur[row + j] += kv * delta;
                    out[v_off + j] += cur[row + j] * qv;
                }
            }
            for j in 0..dv {
                out[v_off + j] *= st.scale;
            }
        }
        node_s[r] = cur;
    }
    if let Some(&last) = acc.last() {
        state.copy_from_slice(&node_s[last]);
    }
    out
}

/// Inputs for one causal depthwise conv+SiLU+RMS step.
pub struct ConvStep<'a> {
    pub x: &'a [f32],
    pub w: &'a [f32],
    pub pos: &'a [u32],
    pub parents: &'a [u32],
    pub width: usize,
    pub rms_dim: usize,
    pub eps: f32,
    pub scale: f32,
}

/// Retained step N-1 conv buffer for lazy shift-commit.
#[derive(Clone, Debug, Default)]
pub struct LazyConvBuf {
    pub x: Vec<f32>,
    pub pos: Vec<u32>,
}

fn silu(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}

fn apply_post(vals: &mut [f32], rms_dim: usize, eps: f32, scale: f32) {
    for v in vals.iter_mut() {
        *v = silu(*v);
    }
    if rms_dim == 0 {
        return;
    }
    for chunk in vals.chunks_exact_mut(rms_dim) {
        let ss: f32 = chunk.iter().map(|&y| y * y).sum();
        let inv = (ss / rms_dim as f32 + eps).sqrt().recip();
        for y in chunk {
            *y = (*y * inv) * scale;
        }
    }
}

fn collapse_dup(mut idx: usize, pos: &[u32], parents: &[u32]) -> usize {
    loop {
        let p = parents[idx];
        if p != ROOT && (p as usize) < idx && pos[idx] == pos[p as usize] {
            idx = p as usize;
        } else {
            return idx;
        }
    }
}

/// Exact single-pass lazy conv: commits `prev_acc`, peeks `step`.
pub fn lazy_conv_step(
    state: &mut [f32],
    prev: Option<&LazyConvBuf>,
    prev_acc: &[usize],
    step: Option<&ConvStep<'_>>,
    width: usize,
) -> (Vec<f32>, LazyConvBuf) {
    if let Some(pb) = prev
        && !prev_acc.is_empty()
    {
        let mut last_p = u32::MAX;
        let mut committed = false;
        for &idx in prev_acc {
            let po = pb.pos[idx];
            if committed && po == last_p && po != 0 {
                continue;
            }
            if po == 0 {
                state.fill(0.0);
            }
            for c in 0..width {
                state[c] = state[width + c];
                state[width + c] = state[2 * width + c];
                state[2 * width + c] = pb.x[idx * width + c];
            }
            last_p = po;
            committed = true;
        }
    }
    let Some(st) = step else {
        return (Vec::new(), LazyConvBuf::default());
    };
    let m = st.pos.len();
    let mut out = vec![0.0f32; m * width];
    for r in 0..m {
        let cur = collapse_dup(r, st.pos, st.parents);
        let mut row_out = vec![0.0f32; width];
        let mut lags = [None; 3];
        let mut walk = cur;
        let mut in_tree = st.pos[cur] != 0;
        let mut root_pos = st.pos[cur];
        let mut live_off = 0usize;
        for k in 0..3 {
            if in_tree {
                let p = st.parents[walk];
                if p != ROOT && (p as usize) < walk {
                    walk = collapse_dup(p as usize, st.pos, st.parents);
                    lags[2 - k] = Some((true, walk));
                    if st.pos[walk] == 0 {
                        in_tree = false;
                        root_pos = 0;
                    }
                    continue;
                }
                in_tree = false;
                root_pos = st.pos[walk];
            }
            if !in_tree && root_pos != 0 {
                lags[2 - k] = Some((false, 2 - live_off));
                live_off += 1;
            }
        }
        for c in 0..width {
            let w0 = st.w[c * 4];
            let w1 = st.w[c * 4 + 1];
            let w2 = st.w[c * 4 + 2];
            let w3 = st.w[c * 4 + 3];
            let get = |l: Option<(bool, usize)>| match l {
                Some((true, row)) => st.x[row * width + c],
                Some((false, slot)) => state[slot * width + c],
                None => 0.0,
            };
            let s = get(lags[0]) * w0
                + get(lags[1]) * w1
                + get(lags[2]) * w2
                + st.x[cur * width + c] * w3;
            row_out[c] = s;
        }
        apply_post(&mut row_out, st.rms_dim, st.eps, st.scale);
        out[r * width..(r + 1) * width].copy_from_slice(&row_out);
    }
    let next = LazyConvBuf {
        x: st.x.to_vec(),
        pos: st.pos.to_vec(),
    };
    (out, next)
}

/// Exact 2-pass conv reference: peek tree, then commit `acc`.
pub fn serial_conv_peek_commit(state: &mut [f32], st: &ConvStep<'_>, acc: &[usize]) -> Vec<f32> {
    let (out, buf) = lazy_conv_step(state, None, &[], Some(st), st.width);
    let _ = lazy_conv_step(state, Some(&buf), acc, None, st.width);
    out
}
