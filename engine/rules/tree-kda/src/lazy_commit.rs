//! Single-pass causal-WY lazy KDA and conv commit helpers.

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

/// Max nodes for lazy commit kernels (`u32` ancestor masks).
const LAZY_MAX_NODES: usize = 32;
const ROOT: u32 = u32::MAX;
const LKDA_DK: usize = 128;
const LKDA_VTILE: usize = 16;
const LKDA_THREADS: u32 = 128;
const LCONV_THREADS: u32 = 32;
const CUDA_MAX_GRID_X: usize = i32::MAX as usize;
const CUDA_MAX_GRID_Y: usize = u16::MAX as usize;

fn check_parents(parents: &[u32], msg: &'static str) -> Result<(), &'static str> {
    if parents
        .iter()
        .enumerate()
        .any(|(r, &p)| p != ROOT && p as usize >= r)
    {
        return Err(msg);
    }
    Ok(())
}

fn checked_prod(xs: &[usize], msg: &'static str) -> Result<usize, &'static str> {
    xs.iter()
        .copied()
        .try_fold(1usize, usize::checked_mul)
        .ok_or(msg)
}

/// Validates that `prev_acc` forms a rooted ordered path per slot.
fn validate_prev_path(
    seqs: usize,
    prev_rows: usize,
    [prev_slots, prev_pos, prev_parents]: [&[u32]; 3],
    prev_acc: &[u32],
) -> Result<(), &'static str> {
    if prev_rows == 0 || prev_rows > LAZY_MAX_NODES {
        return Err("prev_rows must be in 1..=32");
    }
    if prev_slots.len() != prev_rows
        || prev_pos.len() != prev_rows
        || prev_parents.len() != prev_rows
    {
        return Err("prev metadata lengths must equal prev_rows");
    }
    check_parents(prev_parents, "prev_parents must precede child row")?;
    let mut touched: Vec<(u32, u32)> = Vec::new();
    for &idx in prev_acc {
        let iu = idx as usize;
        if iu >= prev_rows {
            return Err("prev_acc index out of prev_rows bounds");
        }
        let (s, par) = (prev_slots[iu], prev_parents[iu]);
        if s as usize >= seqs {
            return Err("prev_acc slot out of seqs bounds");
        }
        if let Some((_, last)) = touched.iter_mut().find(|(ts, _)| *ts == s) {
            if par != *last || par >= idx {
                return Err("prev_acc must follow parent-child chain per slot");
            }
            *last = idx;
        } else if par != ROOT {
            return Err("first prev_acc entry per slot must be a tree root");
        } else {
            touched.push((s, idx));
        }
    }
    Ok(())
}

/// Validated CUDA launch grid for lazy KDA.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LazyKdaGrid {
    pub grid_x: u32,
    pub block_x: u32,
}

/// Host launch parameters validated before lazy KDA dispatch.
#[derive(Clone, Copy, Debug)]
pub struct LazyKdaLaunch<'a> {
    pub seqs: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub dk: usize,
    pub dv: usize,
    pub rows_peek: usize,
    pub prev_rows: usize,
    pub prev_slots: &'a [u32],
    pub prev_pos: &'a [u32],
    pub prev_parents: &'a [u32],
    pub prev_acc: &'a [u32],
    pub parents: &'a [u32],
    pub block_dim: [u32; 3],
    pub flush_only: bool,
}

impl<'a> LazyKdaLaunch<'a> {
    /// Builds a standard 128-thread lazy KDA launch spec.
    pub fn new(
        dims: [usize; 5],
        rows_peek: usize,
        prev_meta: [&'a [u32]; 3],
        prev_acc: &'a [u32],
        parents: &'a [u32],
    ) -> Self {
        let [seqs, heads, kv_heads, dk, dv] = dims;
        Self {
            seqs,
            heads,
            kv_heads,
            dk,
            dv,
            rows_peek,
            prev_rows: prev_meta[0].len(),
            prev_slots: prev_meta[0],
            prev_pos: prev_meta[1],
            prev_parents: prev_meta[2],
            prev_acc,
            parents,
            block_dim: [LKDA_THREADS, 1, 1],
            flush_only: false,
        }
    }
}

fn check_u32(xs: &[usize], msg: &'static str) -> Result<(), &'static str> {
    xs.iter()
        .all(|&x| u32::try_from(x).is_ok())
        .then_some(())
        .ok_or(msg)
}

fn check_tree(
    [lim, seqs, prev_rows]: [usize; 3],
    parents: &[u32],
    prev_meta: [&[u32]; 3],
    prev_acc: &[u32],
) -> Result<(), &'static str> {
    if lim > LAZY_MAX_NODES || prev_acc.len() > LAZY_MAX_NODES {
        return Err("rows_peek and prev_acc must be <= 32");
    }
    if !prev_acc.is_empty() {
        validate_prev_path(seqs, prev_rows, prev_meta, prev_acc)?;
    }
    if lim > 0 {
        if parents.len() != lim {
            return Err("parents length must equal rows_peek");
        }
        check_parents(parents, "parent index must precede child row")?;
    }
    Ok(())
}

/// Validates ABI widths, grid limits, and paths for lazy KDA.
pub fn check_kda_launch(p: &LazyKdaLaunch<'_>) -> Result<LazyKdaGrid, &'static str> {
    if p.block_dim != [LKDA_THREADS, 1, 1] {
        return Err("block_dim must be [128, 1, 1]");
    }
    if p.seqs == 0 || p.heads == 0 || p.kv_heads == 0 || !p.heads.is_multiple_of(p.kv_heads) {
        return Err("invalid seqs/heads/kv_heads");
    }
    if p.dk != LKDA_DK || p.dv == 0 {
        return Err("dk must be 128 and dv > 0");
    }
    check_u32(
        &[p.seqs, p.heads, p.kv_heads, p.dv],
        "KDA dimension exceeds u32 kernel ABI",
    )?;
    let lim = if p.flush_only { 0 } else { p.rows_peek };
    let pm = [p.prev_slots, p.prev_pos, p.prev_parents];
    check_tree([lim, p.seqs, p.prev_rows], p.parents, pm, p.prev_acc)?;
    if lim > 0 && LazyKdaBuf::bytes(lim, p.heads, p.kv_heads, p.dk, p.dv).is_none() {
        return Err("saved buffer byte footprint overflow");
    }
    let _st = checked_prod(
        &[p.seqs, p.heads, p.dk, p.dv, 4],
        "state buffer byte footprint overflow",
    )?;
    let blocks = checked_prod(
        &[p.seqs, p.heads, (p.dv - 1) / LKDA_VTILE + 1],
        "grid overflow",
    )?;
    if blocks > CUDA_MAX_GRID_X {
        return Err("grid_x exceeds CUDA maxGridSize[0]");
    }
    Ok(LazyKdaGrid {
        grid_x: blocks as u32,
        block_x: LKDA_THREADS,
    })
}

/// Validated CUDA launch grid for lazy conv.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LazyConvGrid {
    pub grid_x: u32,
    pub grid_y: u32,
    pub block_x: u32,
}

/// Host launch parameters validated before lazy conv dispatch.
#[derive(Clone, Copy, Debug)]
pub struct LazyConvLaunch<'a> {
    pub seqs: usize,
    pub width: usize,
    pub rms_dim: usize,
    pub rows_peek: usize,
    pub prev_rows: usize,
    pub prev_slots: &'a [u32],
    pub prev_pos: &'a [u32],
    pub prev_parents: &'a [u32],
    pub prev_acc: &'a [u32],
    pub parents: &'a [u32],
    pub block_dim: [u32; 3],
    pub flush_only: bool,
    pub align_ok: bool,
}

impl<'a> LazyConvLaunch<'a> {
    /// Builds a standard 32-thread aligned lazy conv launch spec.
    pub fn new(
        [seqs, width, rms_dim]: [usize; 3],
        rows_peek: usize,
        prev_meta: [&'a [u32]; 3],
        prev_acc: &'a [u32],
        parents: &'a [u32],
    ) -> Self {
        Self {
            seqs,
            width,
            rms_dim,
            rows_peek,
            prev_rows: prev_meta[0].len(),
            prev_slots: prev_meta[0],
            prev_pos: prev_meta[1],
            prev_parents: prev_meta[2],
            prev_acc,
            parents,
            block_dim: [LCONV_THREADS, 1, 1],
            flush_only: false,
            align_ok: true,
        }
    }
}

/// Validates ABI widths, grid limits, alignment, and paths for conv.
pub fn check_conv_launch(p: &LazyConvLaunch<'_>) -> Result<LazyConvGrid, &'static str> {
    if p.block_dim != [LCONV_THREADS, 1, 1] {
        return Err("block_dim must be [32, 1, 1]");
    }
    if !p.align_ok {
        return Err("buffer pointers must satisfy vector alignment");
    }
    if p.seqs == 0 || p.width == 0 || !p.width.is_multiple_of(4) {
        return Err("seqs > 0 and width must be positive multiple of 4");
    }
    check_u32(
        &[p.seqs, p.width, p.rms_dim],
        "conv dimension exceeds u32 kernel ABI",
    )?;
    let lim = if p.flush_only { 0 } else { p.rows_peek };
    if lim > 0
        && p.rms_dim != 0
        && !(p.rms_dim.is_power_of_two()
            && (4..=128).contains(&p.rms_dim)
            && p.width.is_multiple_of(p.rms_dim))
    {
        return Err("rms_dim must be power-of-2 in 4..=128 dividing width");
    }
    let pm = [p.prev_slots, p.prev_pos, p.prev_parents];
    check_tree([lim, p.seqs, p.prev_rows], p.parents, pm, p.prev_acc)?;
    let _st = checked_prod(
        &[p.seqs, 3, p.width, 4],
        "conv state byte footprint overflow",
    )?;
    let gx = (p.width / 4).div_ceil(LCONV_THREADS as usize);
    if gx > CUDA_MAX_GRID_X {
        return Err("grid_x exceeds CUDA maxGridSize[0]");
    }
    if p.seqs > CUDA_MAX_GRID_Y {
        return Err("grid_y exceeds CUDA maxGridSize[1] (65535)");
    }
    Ok(LazyConvGrid {
        grid_x: gx as u32,
        grid_y: p.seqs as u32,
        block_x: LCONV_THREADS,
    })
}

/// Compact saved `(C, k, d)` buffer from step N-1 peek.
#[derive(Clone, Debug, Default)]
pub struct LazyKdaBuf {
    pub c: Vec<f32>,
    pub k: Vec<f32>,
    pub d: Vec<f32>,
    pub slots: Vec<u32>,
    pub pos: Vec<u32>,
    pub parents: Vec<u32>,
    pub rows: usize,
}

impl LazyKdaBuf {
    /// Checked byte size of `(C, k, d)` for `rows` tokens.
    pub fn bytes(
        rows: usize,
        heads: usize,
        kv_heads: usize,
        dk: usize,
        dv: usize,
    ) -> Option<usize> {
        let rf = heads
            .checked_mul(dv)?
            .checked_add(kv_heads.checked_mul(dk)?)?
            .checked_add(heads.checked_mul(dk)?)?;
        rows.checked_mul(rf)?.checked_mul(4)
    }
}

/// Multi-slot dimensions and inputs for one KDA step.
pub struct KdaStep<'a> {
    pub q: &'a [f32],
    pub k: &'a [f32],
    pub v: &'a [f32],
    pub decay: &'a [f32],
    pub rate: &'a [f32],
    pub slots: &'a [u32],
    pub pos: &'a [u32],
    pub parents: &'a [u32],
    pub scale: f32,
    pub seqs: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub dk: usize,
    pub dv: usize,
}

impl<'a> KdaStep<'a> {
    /// Builds a multi-slot KDA step from slice arrays.
    pub fn new(t: [&'a [f32]; 5], m: [&'a [u32]; 3], d: [usize; 5], scale: f32) -> Self {
        Self {
            q: t[0],
            k: t[1],
            v: t[2],
            decay: t[3],
            rate: t[4],
            slots: m[0],
            pos: m[1],
            parents: m[2],
            scale,
            seqs: d[0],
            heads: d[1],
            kv_heads: d[2],
            dk: d[3],
            dv: d[4],
        }
    }
}

fn validate_prev_usize(seqs: usize, rows: usize, meta: [&[u32]; 3], acc: &[usize]) {
    let u: Vec<u32> = acc
        .iter()
        .map(|&i| u32::try_from(i).expect("prev_acc u32"))
        .collect();
    validate_prev_path(seqs, rows, meta, &u).expect("invalid prev_acc path");
}

/// Exact single-pass lazy KDA: commits `prev_acc`, peeks `step`.
pub fn lazy_kda_step(
    state: &mut [f32],
    prev: Option<&LazyKdaBuf>,
    prev_acc: &[usize],
    step: Option<&KdaStep<'_>>,
    [seqs, heads, kv_heads, dk, dv]: [usize; 5],
) -> (Vec<f32>, LazyKdaBuf) {
    assert!(seqs > 0 && heads > 0 && kv_heads > 0 && heads.is_multiple_of(kv_heads));
    assert!(prev_acc.len() <= LAZY_MAX_NODES);
    let (g_ratio, slot_stride) = (heads / kv_heads, heads * dk * dv);
    assert_eq!(state.len(), seqs * slot_stride);
    let m = step.map_or(0, |st| {
        let m = st.pos.len();
        assert!(m <= LAZY_MAX_NODES && st.seqs == seqs);
        m
    });

    // Phase 1: rooted per-slot accepts, duplicate before reset.
    if let Some(pb) = prev
        && !prev_acc.is_empty()
    {
        validate_prev_usize(seqs, pb.rows, [&pb.slots, &pb.pos, &pb.parents], prev_acc);
        for s in 0..seqs {
            let (mut eff, mut has_rst, mut last_p, mut seen) =
                (Vec::with_capacity(prev_acc.len()), false, u32::MAX, false);
            for &idx in prev_acc {
                if pb.slots[idx] != s as u32 {
                    continue;
                }
                let po = pb.pos[idx];
                if seen && po == last_p {
                    continue;
                }
                if po == 0 {
                    eff.clear();
                    has_rst = true;
                }
                eff.push(idx);
                (last_p, seen) = (po, true);
            }
            if eff.is_empty() {
                continue;
            }
            let st = &mut state[s * slot_stride..(s + 1) * slot_stride];
            if has_rst {
                st.fill(0.0);
            }
            for &idx in &eff {
                for h in 0..heads {
                    let (kh, s_off) = (h / g_ratio, h * dk * dv);
                    let (d_off, k_off, c_off) = (
                        (idx * heads + h) * dk,
                        (idx * kv_heads + kh) * dk,
                        (idx * heads + h) * dv,
                    );
                    for d in 0..dk {
                        let (g, kv, row) = (pb.d[d_off + d].exp(), pb.k[k_off + d], s_off + d * dv);
                        for j in 0..dv {
                            st[row + j] = kv.mul_add(pb.c[c_off + j], st[row + j] * g);
                        }
                    }
                }
            }
        }
    }

    let Some(st) = step else {
        return (Vec::new(), LazyKdaBuf::default());
    };
    let (mut out, mut next_c, mut next_k, mut next_d) = (
        vec![0.0f32; m * heads * dv],
        vec![0.0f32; m * heads * dv],
        vec![0.0f32; m * kv_heads * dk],
        vec![0.0f32; m * heads * dk],
    );

    for s in 0..seqs {
        let mut active = 0u32;
        let (mut eff_par, mut zero_rt, mut dup_src, mut anc_mask) = (
            vec![usize::MAX; m],
            vec![false; m],
            vec![usize::MAX; m],
            vec![0u32; m],
        );
        for r in 0..m {
            let p = st.parents[r];
            if st.slots[r] != s as u32
                || (p != ROOT && ((p as usize) >= r || ((active >> p) & 1) == 0))
            {
                continue;
            }
            active |= 1u32 << r;
            let (pu, cp) = (p as usize, p != ROOT && (p as usize) < r);
            let can_p = if cp && dup_src[pu] != usize::MAX {
                dup_src[pu]
            } else {
                pu
            };
            if cp && st.pos[r] == st.pos[pu] {
                dup_src[r] = can_p;
                continue;
            }
            let ep = if st.pos[r] != 0 && cp {
                can_p
            } else {
                usize::MAX
            };
            eff_par[r] = ep;
            (zero_rt[r], anc_mask[r]) = if st.pos[r] == 0 {
                (true, 1u32 << r)
            } else if ep == usize::MAX {
                (false, 1u32 << r)
            } else {
                (zero_rt[ep], anc_mask[ep] | (1u32 << r))
            };
        }
        if active == 0 {
            continue;
        }
        let slot_s = &state[s * slot_stride..(s + 1) * slot_stride];
        for h in 0..heads {
            let (kh, s_off) = (h / g_ratio, h * dk * dv);
            let (mut c_buf, mut h_q, mut c_sol) = (
                vec![vec![0.0f32; dk]; m],
                vec![vec![0.0f32; dv]; m],
                vec![vec![0.0f32; dv]; m],
            );
            let (mut slow_d, mut max_q, mut min_b) = (false, 0.0f32, 1.0f32);
            let (mut min_c, mut min_k, mut min_q) = (
                vec![0.0f32; dk],
                vec![f32::INFINITY; dk],
                vec![f32::INFINITY; dk],
            );
            let (op_ok, fd) = (
                |x: f32| x == 0.0 || (1e-18..=1e12).contains(&x.abs()),
                |d: f32| (-80.0..=0.0).contains(&d),
            );
            for r in 0..m {
                if ((active >> r) & 1) == 0 || dup_src[r] != usize::MAX {
                    continue;
                }
                let (qk_off, d_off, v_off, ep, bv) = (
                    (r * kv_heads + kh) * dk,
                    (r * heads + h) * dk,
                    (r * heads + h) * dv,
                    eff_par[r],
                    st.rate[r * heads + h],
                );
                if bv > 0.0 {
                    min_b = min_b.min(bv);
                }
                let mut kn2 = 0.0f32;
                for d in 0..dk {
                    let (dd, kd, qd) = (st.decay[d_off + d], st.k[qk_off + d], st.q[qk_off + d]);
                    let cum = c_buf.get(ep).map_or(dd, |p| p[d] + dd);
                    slow_d |=
                        !fd(dd) || !fd(cum) || !(-64.0..=64.0).contains(&kd) || !qd.is_finite();
                    kn2 += kd * kd;
                    if kd != 0.0 {
                        min_k[d] = min_k[d].min(kd.abs().min(1.0));
                    }
                    if qd != 0.0 {
                        min_q[d] = min_q[d].min(qd.abs().min(1.0));
                    }
                    (max_q, min_c[d]) = (max_q.max(qd.abs()), min_c[d].min(cum));
                    (c_buf[r][d], next_d[d_off + d], next_k[qk_off + d]) = (cum, dd, kd);
                }
                slow_d |= !(0.0..=16.0).contains(&bv)
                    || !(0.0..=1.5).contains(&(bv * kn2))
                    || st.v[v_off..v_off + dv].iter().any(|&vv| !op_ok(vv));
            }
            slow_d |= !(st.scale == 0.0 || (1e-18..=64.0).contains(&st.scale.abs()))
                || !(0.0..=64.0).contains(&max_q)
                || slot_s[s_off..s_off + dk * dv].iter().any(|&sv| !op_ok(sv));
            let ok30 = |x: f32| (1e-30..=f32::MAX).contains(&x);
            for d in 0..dk {
                let (em, mk, mq) = (min_c[d].exp(), min_k[d], min_q[d]);
                if mk.is_finite() {
                    slow_d |= !ok30(mk * em)
                        || !ok30(min_b * (mk * (mk * em)))
                        || (mq.is_finite() && !ok30(mq * (mk * em)));
                }
            }
            if !slow_d {
                let can = |v: f32, l1: f32| {
                    !v.is_finite() || !l1.is_finite() || (l1 > 0.0 && v.abs() < 1e-2 * l1)
                };
                let nz = |p: f32, a: f32, b: f32| a == 0.0 || b == 0.0 || p.abs() >= 1e-30;
                let (mut cancel, mut l_row, mut a_row) = (false, vec![0.0f32; m], vec![0.0f32; m]);
                for r in 0..m {
                    if ((active >> r) & 1) == 0 || dup_src[r] != usize::MAX {
                        continue;
                    }
                    let (qk_off, v_off, beta) = (
                        (r * kv_heads + kh) * dk,
                        (r * heads + h) * dv,
                        st.rate[r * heads + h],
                    );
                    for j in 0..dv {
                        let (mut hk, mut hqv, mut hka, mut hqa) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                        if !zero_rt[r] {
                            for d in 0..dk {
                                let sv = slot_s[s_off + d * dv + j];
                                let (esv, kd, qd) =
                                    (c_buf[r][d].exp() * sv, st.k[qk_off + d], st.q[qk_off + d]);
                                let (tk, tq) = (kd * esv, qd * esv);
                                cancel |= !nz(esv, sv, 1.0) || !nz(tk, kd, esv) || !nz(tq, qd, esv);
                                (hk, hqv, hka, hqa) =
                                    (hk + tk, hqv + tq, hka + tk.abs(), hqa + tq.abs());
                            }
                        }
                        let vv = st.v[v_off + j];
                        let (d_vh, rhs) = (vv - hk, beta * (vv - hk));
                        cancel |=
                            !nz(rhs, beta, d_vh) || can(d_vh, vv.abs() + hka) || can(hqv, hqa);
                        (c_sol[r][j], h_q[r][j]) = (rhs, hqv);
                    }
                    for j in 0..=r {
                        if ((anc_mask[r] >> j) & 1) == 0 {
                            continue;
                        }
                        let (kj_off, mut sk, mut ska, mut sq, mut sqa) =
                            ((j * kv_heads + kh) * dk, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
                        for (d, (&cr, &cj)) in c_buf[r].iter().zip(&c_buf[j]).enumerate() {
                            let w = (cr - cj).exp() * st.k[kj_off + d];
                            let (tk, tq) = (st.k[qk_off + d] * w, st.q[qk_off + d] * w);
                            (sk, ska, sq, sqa) = (sk + tk, ska + tk.abs(), sq + tq, sqa + tq.abs());
                        }
                        cancel |= (j < r && can(sk, ska)) || can(sq, sqa);
                        (l_row[j], a_row[j]) = (beta * sk, sq);
                    }
                    let mut c_l1: Vec<f32> = c_sol[r].iter().map(|x| x.abs()).collect();
                    for j in 0..r {
                        if ((anc_mask[r] >> j) & 1) == 0 {
                            continue;
                        }
                        let (lij, (lo, hi)) = (l_row[j], c_sol.split_at_mut(r));
                        for ((dst, &src), l1) in hi[0].iter_mut().zip(&lo[j]).zip(&mut c_l1) {
                            let t = lij * src;
                            cancel |= !nz(t, lij, src);
                            (*dst, *l1) = (*dst - t, *l1 + t.abs());
                        }
                    }
                    cancel |= c_sol[r]
                        .iter()
                        .zip(&c_l1)
                        .any(|(&v, &l1)| !op_ok(v) || can(v, l1));
                    next_c[v_off..v_off + dv].copy_from_slice(&c_sol[r]);
                    for v_i in 0..dv {
                        let (mut acc, mut l1) = (h_q[r][v_i], h_q[r][v_i].abs());
                        for j in 0..=r {
                            if ((anc_mask[r] >> j) & 1) != 0 {
                                let t = a_row[j] * c_sol[j][v_i];
                                cancel |= !nz(t, a_row[j], c_sol[j][v_i]);
                                (acc, l1) = (acc + t, l1 + t.abs());
                            }
                        }
                        let sc = (acc as f64).abs() * (st.scale as f64).abs();
                        cancel |= can(acc, l1)
                            || sc > (f32::MAX as f64) * 0.5
                            || !nz(sc as f32, acc, st.scale);
                        h_q[r][v_i] = acc;
                    }
                }
                slow_d = cancel;
            }
            if slow_d {
                // Sequential tree fallback matches serial commit step-by-step.
                for r in 0..m {
                    if ((active >> r) & 1) == 0 || dup_src[r] != usize::MAX {
                        continue;
                    }
                    let d_off = (r * heads + h) * dk;
                    for (dst, &dd) in c_buf[r].iter_mut().zip(&st.decay[d_off..d_off + dk]) {
                        *dst = dd.exp();
                    }
                    let (qk_off, v_off, beta) = (
                        (r * kv_heads + kh) * dk,
                        (r * heads + h) * dv,
                        st.rate[r * heads + h],
                    );
                    let mut cur_s = if zero_rt[r] {
                        vec![0.0f32; dk * dv]
                    } else {
                        slot_s[s_off..s_off + dk * dv].to_vec()
                    };
                    let mut am = anc_mask[r] & !(1u32 << r);
                    while am != 0 {
                        let a = am.trailing_zeros() as usize;
                        am &= am - 1;
                        let ak_off = (a * kv_heads + kh) * dk;
                        for (d, &g) in c_buf[a].iter().enumerate() {
                            let (kv, row) = (st.k[ak_off + d], d * dv);
                            for j in 0..dv {
                                cur_s[row + j] = kv.mul_add(c_sol[a][j], cur_s[row + j] * g);
                            }
                        }
                    }
                    let mut pred = vec![0.0f32; dv];
                    for (d, &g) in c_buf[r].iter().enumerate() {
                        let (kv, row) = (st.k[qk_off + d], d * dv);
                        for j in 0..dv {
                            cur_s[row + j] *= g;
                            pred[j] = kv.mul_add(cur_s[row + j], pred[j]);
                        }
                    }
                    for j in 0..dv {
                        c_sol[r][j] = beta * (st.v[v_off + j] - pred[j]);
                    }
                    next_c[v_off..v_off + dv].copy_from_slice(&c_sol[r]);
                    h_q[r].fill(0.0);
                    for d in 0..dk {
                        let (kv, qv, row) = (st.k[qk_off + d], st.q[qk_off + d], d * dv);
                        for j in 0..dv {
                            cur_s[row + j] = kv.mul_add(c_sol[r][j], cur_s[row + j]);
                            h_q[r][j] = qv.mul_add(cur_s[row + j], h_q[r][j]);
                        }
                    }
                }
            }
            for (r, &ds) in dup_src.iter().enumerate() {
                if ((active >> r) & 1) == 0 {
                    continue;
                }
                let (src, o_off) = (if ds != usize::MAX { ds } else { r }, (r * heads + h) * dv);
                for v_i in 0..dv {
                    out[o_off + v_i] = h_q[src][v_i] * st.scale;
                }
            }
        }
    }
    let next = LazyKdaBuf {
        c: next_c,
        k: next_k,
        d: next_d,
        slots: st.slots.to_vec(),
        pos: st.pos.to_vec(),
        parents: st.parents.to_vec(),
        rows: m,
    };
    (out, next)
}

/// Exact multi-slot 2-pass KDA reference: peek, then commit `acc`.
pub fn serial_kda_peek_commit(state: &mut [f32], st: &KdaStep<'_>, acc: &[usize]) -> Vec<f32> {
    let (m, seqs, heads, kv_heads, dk, dv) =
        (st.pos.len(), st.seqs, st.heads, st.kv_heads, st.dk, st.dv);
    let (g_ratio, slot_stride) = (heads / kv_heads, heads * dk * dv);
    assert_eq!(state.len(), seqs * slot_stride);
    let (mut out, mut node_s) = (vec![0.0f32; m * heads * dv], vec![Vec::new(); m]);
    for s in 0..seqs {
        let (mut active, mut dup_src) = (vec![false; m], vec![usize::MAX; m]);
        let slot_s = &state[s * slot_stride..(s + 1) * slot_stride];
        for r in 0..m {
            let p = st.parents[r];
            if st.slots[r] != s as u32 || (p != ROOT && ((p as usize) >= r || !active[p as usize]))
            {
                continue;
            }
            active[r] = true;
            if p != ROOT && (p as usize) < r && st.pos[r] == st.pos[p as usize] {
                let pu = p as usize;
                let src = if dup_src[pu] != usize::MAX {
                    dup_src[pu]
                } else {
                    pu
                };
                (dup_src[r], node_s[r]) = (src, node_s[src].clone());
                for h in 0..heads {
                    let (dst, s0) = ((r * heads + h) * dv, (src * heads + h) * dv);
                    out.copy_within(s0..s0 + dv, dst);
                }
                continue;
            }
            let mut cur = if st.pos[r] == 0 {
                vec![0.0f32; slot_stride]
            } else if p != ROOT && (p as usize) < r {
                node_s[p as usize].clone()
            } else {
                slot_s.to_vec()
            };
            for h in 0..heads {
                let (kh, s_off, d_off, v_off, beta) = (
                    h / g_ratio,
                    h * dk * dv,
                    (r * heads + h) * dk,
                    (r * heads + h) * dv,
                    st.rate[r * heads + h],
                );
                let (qk_off, mut pred) = ((r * kv_heads + kh) * dk, vec![0.0f32; dv]);
                for d in 0..dk {
                    let (g, kv, row) =
                        (st.decay[d_off + d].exp(), st.k[qk_off + d], s_off + d * dv);
                    for j in 0..dv {
                        cur[row + j] *= g;
                        pred[j] += cur[row + j] * kv;
                    }
                }
                for d in 0..dk {
                    let (kv, qv, row) = (st.k[qk_off + d], st.q[qk_off + d], s_off + d * dv);
                    for j in 0..dv {
                        let delta = beta * (st.v[v_off + j] - pred[j]);
                        cur[row + j] += kv * delta;
                        out[v_off + j] += cur[row + j] * qv;
                    }
                }
                out[v_off..v_off + dv]
                    .iter_mut()
                    .for_each(|x| *x *= st.scale);
            }
            node_s[r] = cur;
        }
    }
    for s in 0..seqs {
        if let Some(&idx) = acc.iter().rev().find(|&&idx| st.slots[idx] == s as u32) {
            state[s * slot_stride..(s + 1) * slot_stride].copy_from_slice(&node_s[idx]);
        }
    }
    out
}

/// Multi-slot inputs for one causal depthwise conv+SiLU+RMS step.
pub struct ConvStep<'a> {
    pub x: &'a [f32],
    pub w: &'a [f32],
    pub slots: &'a [u32],
    pub pos: &'a [u32],
    pub parents: &'a [u32],
    pub seqs: usize,
    pub width: usize,
    pub rms_dim: usize,
    pub eps: f32,
    pub scale: f32,
}

impl<'a> ConvStep<'a> {
    /// Builds a multi-slot conv step from slice arrays.
    pub fn new(
        x: &'a [f32],
        w: &'a [f32],
        m: [&'a [u32]; 3],
        [seqs, width, rms_dim]: [usize; 3],
        scale: f32,
    ) -> Self {
        Self {
            x,
            w,
            slots: m[0],
            pos: m[1],
            parents: m[2],
            seqs,
            width,
            rms_dim,
            eps: 1e-6,
            scale,
        }
    }
}

/// Retained step N-1 conv buffer for lazy shift-commit.
#[derive(Clone, Debug, Default)]
pub struct LazyConvBuf {
    pub x: Vec<f32>,
    pub slots: Vec<u32>,
    pub pos: Vec<u32>,
    pub parents: Vec<u32>,
    pub rows: usize,
}

fn apply_post(vals: &mut [f32], rms_dim: usize, eps: f32, scale: f32) {
    vals.iter_mut().for_each(|v| *v /= 1.0 + (-*v).exp());
    if rms_dim == 0 {
        return;
    }
    for chunk in vals.chunks_exact_mut(rms_dim) {
        let inv = (chunk.iter().map(|&y| y * y).sum::<f32>() / rms_dim as f32 + eps)
            .sqrt()
            .recip();
        chunk.iter_mut().for_each(|y| *y = (*y * inv) * scale);
    }
}

fn collapse_dup(mut idx: usize, pos: &[u32], parents: &[u32]) -> usize {
    while parents[idx] != ROOT
        && (parents[idx] as usize) < idx
        && pos[idx] == pos[parents[idx] as usize]
    {
        idx = parents[idx] as usize;
    }
    idx
}

/// Exact single-pass lazy conv: commits `prev_acc`, peeks `step`.
pub fn lazy_conv_step(
    state: &mut [f32],
    prev: Option<&LazyConvBuf>,
    prev_acc: &[usize],
    step: Option<&ConvStep<'_>>,
    seqs: usize,
    width: usize,
) -> (Vec<f32>, LazyConvBuf) {
    assert!(seqs > 0 && width > 0 && width.is_multiple_of(4) && prev_acc.len() <= LAZY_MAX_NODES);
    let slot_stride = 3 * width;
    assert_eq!(state.len(), seqs * slot_stride);
    let m = step.map_or(0, |st| {
        let m = st.pos.len();
        assert!(m <= LAZY_MAX_NODES && st.seqs == seqs);
        m
    });

    if let Some(pb) = prev
        && !prev_acc.is_empty()
    {
        validate_prev_usize(seqs, pb.rows, [&pb.slots, &pb.pos, &pb.parents], prev_acc);
        for s in 0..seqs {
            let st = &mut state[s * slot_stride..(s + 1) * slot_stride];
            let (mut last_p, mut committed) = (u32::MAX, false);
            for &idx in prev_acc {
                if pb.slots[idx] != s as u32 {
                    continue;
                }
                let po = pb.pos[idx];
                if committed && po == last_p {
                    continue;
                }
                if po == 0 {
                    st.fill(0.0);
                }
                for c in 0..width {
                    (st[c], st[width + c], st[2 * width + c]) =
                        (st[width + c], st[2 * width + c], pb.x[idx * width + c]);
                }
                (last_p, committed) = (po, true);
            }
        }
    }
    let Some(st) = step else {
        return (Vec::new(), LazyConvBuf::default());
    };
    let mut out = vec![0.0f32; m * width];
    for s in 0..seqs {
        let mut active = 0u32;
        for r in 0..m {
            let p = st.parents[r];
            if st.slots[r] == s as u32
                && (p == ROOT || ((p as usize) < r && ((active >> p) & 1) != 0))
            {
                active |= 1u32 << r;
            }
        }
        let slot_s = &state[s * slot_stride..(s + 1) * slot_stride];
        for r in 0..m {
            if st.slots[r] != s as u32 || ((active >> r) & 1) == 0 {
                continue;
            }
            let cur = collapse_dup(r, st.pos, st.parents);
            let (mut row_out, mut lags) = (vec![0.0f32; width], [None; 3]);
            let (mut walk, mut in_tree, mut root_pos, mut live_off) =
                (cur, st.pos[cur] != 0, st.pos[cur], 0usize);
            for k in 0..3 {
                if in_tree {
                    let p = st.parents[walk];
                    if p != ROOT && (p as usize) < walk {
                        walk = collapse_dup(p as usize, st.pos, st.parents);
                        lags[2 - k] = Some((true, walk));
                        if st.pos[walk] == 0 {
                            (in_tree, root_pos) = (false, 0);
                        }
                        continue;
                    }
                    (in_tree, root_pos) = (false, st.pos[walk]);
                }
                if !in_tree && root_pos != 0 {
                    lags[2 - k] = Some((false, 2 - live_off));
                    live_off += 1;
                }
            }
            for c in 0..width {
                let get = |l: Option<(bool, usize)>| match l {
                    Some((true, row)) => st.x[row * width + c],
                    Some((false, slot)) => slot_s[slot * width + c],
                    None => 0.0,
                };
                let w = &st.w[c * 4..c * 4 + 4];
                row_out[c] = get(lags[0]) * w[0]
                    + get(lags[1]) * w[1]
                    + get(lags[2]) * w[2]
                    + st.x[cur * width + c] * w[3];
            }
            apply_post(&mut row_out, st.rms_dim, st.eps, st.scale);
            out[r * width..(r + 1) * width].copy_from_slice(&row_out);
        }
    }
    let next = LazyConvBuf {
        x: st.x.to_vec(),
        slots: st.slots.to_vec(),
        pos: st.pos.to_vec(),
        parents: st.parents.to_vec(),
        rows: m,
    };
    (out, next)
}

/// Exact multi-slot 2-pass conv reference: peek, then commit `acc`.
pub fn serial_conv_peek_commit(state: &mut [f32], st: &ConvStep<'_>, acc: &[usize]) -> Vec<f32> {
    let (out, buf) = lazy_conv_step(state, None, &[], Some(st), st.seqs, st.width);
    let _ = lazy_conv_step(state, Some(&buf), acc, None, st.seqs, st.width);
    out
}
