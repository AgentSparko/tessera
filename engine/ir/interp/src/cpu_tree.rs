//! Tree-topology causal conv and gated delta rule reference kernels.

use crate::round::Acc;
use crate::{Error, Tensor};
use std::borrow::Cow;
use tessera_graph::{Bf16, Conv, DType, Delta, F16, Numerics};

pub(crate) fn f32_cow<'a>(t: &'a Tensor) -> Result<Cow<'a, [f32]>, Error> {
    if t.dtype() == DType::F32 {
        Ok(Cow::Borrowed(t.floats()?))
    } else {
        Ok(Cow::Owned(t.view().to_f32()?))
    }
}

pub(crate) fn typed_float(
    shape: Vec<usize>,
    dtype: DType,
    vals: Vec<f32>,
) -> Result<Tensor, Error> {
    match dtype {
        DType::F32 => Ok(Tensor::f32(shape, vals)),
        DType::Bf16 => {
            let b: Vec<u8> = vals
                .iter()
                .flat_map(|&x| Bf16::from(x).0.to_le_bytes())
                .collect();
            Ok(Tensor::from_bytes(shape, dtype, &b))
        }
        DType::F16 => {
            let b: Vec<u8> = vals
                .iter()
                .flat_map(|&x| F16::from(x).0.to_le_bytes())
                .collect();
            Ok(Tensor::from_bytes(shape, dtype, &b))
        }
        other => Err(Error::Unsupported(format!("{other:?} output"))),
    }
}

/// Dispatches linear or tree causal conv over ragged rows.
pub(crate) fn run_conv(
    c: Conv,
    args: &[&Tensor],
    seqs: usize,
    state: &mut [f32],
) -> Result<Tensor, Error> {
    if c.tree {
        let a = [args[0], args[1], args[2], args[3], args[4]];
        conv_tree(a, c.dilation as usize, seqs, state)
    } else {
        let a = [args[0], args[1], args[2], args[3]];
        crate::cpu::conv_rows(a, c.dilation as usize, seqs, state)
    }
}

/// Dispatches linear or tree gated delta rule over ragged rows.
pub(crate) fn run_delta(
    n: &Numerics,
    d: &Delta,
    args: &[&Tensor],
    seqs: usize,
    state: &mut [f32],
) -> Result<Tensor, Error> {
    if d.tree {
        let a = [
            args[0], args[1], args[2], args[3], args[4], args[5], args[6], args[7],
        ];
        delta_tree(n, d, a, seqs, state)
    } else {
        let a = [
            args[0], args[1], args[2], args[3], args[4], args[5], args[6],
        ];
        delta_rows(n, d, a, seqs, state)
    }
}

/// Tree-topology causal conv reading ancestor row inputs per node.
pub(crate) fn conv_tree(
    args: [&Tensor; 5],
    dilation: usize,
    seqs: usize,
    state: &mut [f32],
) -> Result<Tensor, Error> {
    let [x, w, slots, positions, parents] = args;
    let [rows, width] = x.shape[..] else {
        return Err(Error::Mismatch("tree conv wants rank 2".into()));
    };
    let (taps, dynamic) = (w.shape[w.shape.len() - 1], w.shape.len() > 2);
    let hist = (taps - 1) * dilation;
    let (xs, ws) = (f32_cow(x)?, f32_cow(w)?);
    let (slots, positions, parents) = (slots.indices()?, positions.indices()?, parents.indices()?);
    let mut out = vec![0.0; rows * width];
    let mut last_row = vec![None; seqs];
    let walk = |r: usize, s: usize| -> Option<(Vec<usize>, usize)> {
        let mut anc = vec![r];
        let mut cur = r;
        loop {
            let p = parents[cur];
            if p == u32::MAX as usize {
                return Some((anc, positions[cur]));
            }
            if p >= cur || slots[p] != s {
                return None;
            }
            if anc.len() <= hist {
                anc.push(p);
            }
            cur = p;
        }
    };
    for r in 0..rows {
        let s = slots[r];
        if s >= seqs {
            continue;
        }
        let Some((anc, root_pos)) = walk(r, s) else {
            continue;
        };
        let depth = anc.len() - 1;
        let st = &state[s * hist * width..(s + 1) * hist * width];
        let dst = &mut out[r * width..(r + 1) * width];
        for c in 0..width {
            let wc = if dynamic { r * width + c } else { c };
            let mut sum = xs[r * width + c] * ws[wc * taps + taps - 1];
            for j in 0..taps - 1 {
                let lag = (taps - 1 - j) * dilation;
                let v = if lag <= depth {
                    xs[anc[lag] * width + c]
                } else if root_pos == 0 {
                    0.0
                } else {
                    st[(hist - (lag - depth)) * width + c]
                };
                sum += v * ws[wc * taps + j];
            }
            dst[c] = sum;
        }
        last_row[s] = Some(r);
    }
    for (s, lr) in last_row.into_iter().enumerate() {
        let Some(lr) = lr else {
            continue;
        };
        let Some((anc, root_pos)) = walk(lr, s) else {
            continue;
        };
        let depth = anc.len() - 1;
        let slot_off = s * hist * width;
        let src = state[slot_off..slot_off + hist * width].to_vec();
        let dst = &mut state[slot_off..slot_off + hist * width];
        for k in 0..hist {
            let lag = hist - 1 - k;
            for c in 0..width {
                dst[k * width + c] = if lag <= depth {
                    xs[anc[lag] * width + c]
                } else if root_pos == 0 {
                    0.0
                } else {
                    src[(hist - (lag - depth)) * width + c]
                };
            }
        }
    }
    typed_float(x.shape.clone(), x.dtype(), out)
}

/// Advances one delta head state across `hh` Householder steps.
pub(crate) fn delta_head_hh(
    acc: Acc,
    scale: f32,
    hh: usize,
    [q, keys, values]: [&[f32]; 3],
    [decay, rates]: [&[f32]; 2],
    [head_st, out]: [&mut [f32]; 2],
    scratch: (&mut [f32], &mut [f32], &mut [f32]),
) {
    let (query, fade, col) = scratch;
    let (dk, dv) = (q.len(), out.len());
    for (qi, &x) in query.iter_mut().zip(q) {
        *qi = x * scale;
    }
    if decay.len() == dk {
        for (fi, &gi) in fade.iter_mut().zip(decay) {
            *fi = gi.exp();
        }
    } else {
        fade.fill(decay[0].exp());
    }
    for j in 0..dv {
        for i in 0..dk {
            col[i] = head_st[i * dv + j] * fade[i];
        }
        for m in 0..hh {
            let key = &keys[m * dk..(m + 1) * dk];
            let change = (values[m * dv + j] - acc.dot(col, key)) * rates[m];
            for i in 0..dk {
                col[i] += key[i] * change;
            }
        }
        for i in 0..dk {
            head_st[i * dv + j] = col[i];
        }
        out[j] = acc.dot(col, query);
    }
}

/// Ragged delta rule updating `[Seqs, Heads, KeyDim, ValueDim]` state.
pub(crate) fn delta_rows(
    n: &Numerics,
    d: &Delta,
    args: [&Tensor; 7],
    seqs: usize,
    state: &mut [f32],
) -> Result<Tensor, Error> {
    let hh = d.householder as usize;
    let inp = DeltaInputs::parse(n, args, hh)?;
    let (rows, heads, dk, dv) = (inp.rows, inp.heads, inp.dk, inp.dv);
    let mut out = vec![0.0; rows * heads * dv];
    let mut prev = vec![usize::MAX; seqs];
    let mut last = vec![0.0f32; seqs * heads * dv];
    let (mut query, mut fade, mut col) = (vec![0.0; dk], vec![0.0; dk], vec![0.0; dk]);
    for r in 0..rows {
        let (s, pos) = (inp.slots[r], inp.positions[r]);
        if s >= seqs {
            return Err(Error::Mismatch(format!("slot {s} past {seqs}")));
        }
        let dst = &mut out[r * heads * dv..(r + 1) * heads * dv];
        if pos == prev[s] {
            dst.copy_from_slice(&last[s * heads * dv..(s + 1) * heads * dv]);
            continue;
        }
        let st = &mut state[s * heads * dk * dv..(s + 1) * heads * dk * dv];
        if pos == 0 {
            st.fill(0.0);
        }
        inp.step_row(d.scale, hh, r, [st, dst], (&mut query, &mut fade, &mut col));
        last[s * heads * dv..(s + 1) * heads * dv].copy_from_slice(dst);
        prev[s] = pos;
    }
    typed_float(vec![rows, heads, dv], args[2].dtype(), out)
}

/// Whole-sequence delta rule with optional multi-Householder updates.
pub(crate) fn delta(n: &Numerics, d: &Delta, args: [&Tensor; 5]) -> Result<Tensor, Error> {
    let acc = Acc::new(n.accumulate)?;
    let hh = d.householder as usize;
    let [q, k, v, g, beta] = args;
    let [seqs, ctx, kv_heads, dk] = q.shape[..] else {
        return Err(Error::Mismatch("the delta rule wants rank 4".into()));
    };
    let (heads, dv) = if hh == 1 {
        (v.shape[2], v.shape[3])
    } else {
        (v.shape[2], v.shape[4])
    };
    let group = heads / kv_heads;
    let (qs, ks, vs) = (f32_cow(q)?, f32_cow(k)?, f32_cow(v)?);
    let (gs, rates) = (f32_cow(g)?, f32_cow(beta)?);
    let vector_decay = g.shape.len() == 4;
    let mut out = vec![0.0; seqs * ctx * heads * dv];
    let mut state = vec![0.0; dv * dk];
    let mut query = vec![0.0; dk];
    let mut fade = vec![0.0; dk];
    for s in 0..seqs {
        for h in 0..heads {
            state.fill(0.0);
            for t in 0..ctx {
                let row = (s * ctx + t) * heads + h;
                let q_at = ((s * ctx + t) * kv_heads + h / group) * dk;
                let k_at = q_at * hh;
                for (qi, &x) in query.iter_mut().zip(&qs[q_at..q_at + dk]) {
                    *qi = x * d.scale;
                }
                if vector_decay {
                    for (fi, &gi) in fade.iter_mut().zip(&gs[row * dk..(row + 1) * dk]) {
                        *fi = gi.exp();
                    }
                } else {
                    fade.fill(gs[row].exp());
                }
                let o = &mut out[row * dv..(row + 1) * dv];
                for (j, (col, oj)) in state.chunks_mut(dk).zip(o).enumerate() {
                    for (x, &f) in col.iter_mut().zip(&fade) {
                        *x *= f;
                    }
                    for m in 0..hh {
                        let key = &ks[k_at + m * dk..k_at + (m + 1) * dk];
                        let val = vs[(row * hh + m) * dv + j];
                        let change = (val - acc.dot(col, key)) * rates[row * hh + m];
                        for (x, &ki) in col.iter_mut().zip(key) {
                            *x += ki * change;
                        }
                    }
                    *oj = acc.dot(col, &query);
                }
            }
        }
    }
    typed_float(vec![seqs, ctx, heads, dv], v.dtype(), out)
}

/// Parsed rank-3 delta inputs shared by ragged and tree evaluators.
pub(crate) struct DeltaInputs<'a> {
    pub acc: Acc,
    pub rows: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub group: usize,
    pub dk: usize,
    pub dv: usize,
    pub vector_decay: bool,
    pub qs: Cow<'a, [f32]>,
    pub ks: Cow<'a, [f32]>,
    pub vs: Cow<'a, [f32]>,
    pub gs: Cow<'a, [f32]>,
    pub rates: Cow<'a, [f32]>,
    pub slots: Vec<usize>,
    pub positions: Vec<usize>,
}

impl<'a> DeltaInputs<'a> {
    pub(crate) fn parse(n: &Numerics, args: [&'a Tensor; 7], hh: usize) -> Result<Self, Error> {
        let [q, k, v, g, beta, slots, positions] = args;
        let [rows, kv_heads, dk] = q.shape[..] else {
            return Err(Error::Mismatch("delta rows wants rank 3".into()));
        };
        let (heads, dv) = if hh == 1 {
            (v.shape[1], v.shape[2])
        } else {
            (v.shape[1], v.shape[3])
        };
        if kv_heads == 0 || !heads.is_multiple_of(kv_heads) {
            return Err(Error::Mismatch(format!(
                "delta heads {heads} do not divide by {kv_heads}"
            )));
        }
        Ok(Self {
            acc: Acc::new(n.accumulate)?,
            rows,
            heads,
            kv_heads,
            group: heads / kv_heads,
            dk,
            dv,
            vector_decay: g.shape.len() == 3,
            qs: f32_cow(q)?,
            ks: f32_cow(k)?,
            vs: f32_cow(v)?,
            gs: f32_cow(g)?,
            rates: f32_cow(beta)?,
            slots: slots.indices()?,
            positions: positions.indices()?,
        })
    }

    fn step_row(
        &self,
        scale: f32,
        hh: usize,
        r: usize,
        [st, dst]: [&mut [f32]; 2],
        scratch: (&mut [f32], &mut [f32], &mut [f32]),
    ) {
        let (heads, kv_heads, group, dk, dv) =
            (self.heads, self.kv_heads, self.group, self.dk, self.dv);
        for h in 0..heads {
            let row = r * heads + h;
            let q_at = (r * kv_heads + h / group) * dk;
            let k_at = q_at * hh;
            let dec = if self.vector_decay {
                &self.gs[row * dk..(row + 1) * dk]
            } else {
                &self.gs[row..row + 1]
            };
            delta_head_hh(
                self.acc,
                scale,
                hh,
                [
                    &self.qs[q_at..q_at + dk],
                    &self.ks[k_at..k_at + hh * dk],
                    &self.vs[row * hh * dv..(row + 1) * hh * dv],
                ],
                [dec, &self.rates[row * hh..(row + 1) * hh]],
                [
                    &mut st[h * dk * dv..(h + 1) * dk * dv],
                    &mut dst[h * dv..(h + 1) * dv],
                ],
                (scratch.0, scratch.1, scratch.2),
            );
        }
    }
}

/// Tree-topology gated delta rule cloning parent row states.
pub(crate) fn delta_tree(
    n: &Numerics,
    d: &Delta,
    args: [&Tensor; 8],
    seqs: usize,
    state: &mut [f32],
) -> Result<Tensor, Error> {
    let [q, k, v, g, beta, slots, positions, parents] = args;
    let hh = d.householder as usize;
    let p_in = DeltaInputs::parse(n, [q, k, v, g, beta, slots, positions], hh)?;
    let parents = parents.indices()?;
    let (rows, heads, dk, dv) = (p_in.rows, p_in.heads, p_in.dk, p_in.dv);
    let slot_elems = heads * dk * dv;
    let mut row_states: Vec<Option<Vec<f32>>> = vec![None; rows];
    let mut last_row = vec![None; seqs];
    let mut out = vec![0.0; rows * heads * dv];
    let (mut query, mut fade, mut col) = (vec![0.0; dk], vec![0.0; dk], vec![0.0; dk]);
    for r in 0..rows {
        let (s, pos) = (p_in.slots[r], p_in.positions[r]);
        if s >= seqs {
            continue;
        }
        let p = parents[r];
        let mut st = if p == u32::MAX as usize {
            if pos == 0 {
                vec![0.0; slot_elems]
            } else {
                state[s * slot_elems..(s + 1) * slot_elems].to_vec()
            }
        } else if p < r && p_in.slots[p] == s {
            let Some(parent_st) = &row_states[p] else {
                continue;
            };
            parent_st.clone()
        } else {
            continue;
        };
        let dst = &mut out[r * heads * dv..(r + 1) * heads * dv];
        p_in.step_row(
            d.scale,
            hh,
            r,
            [&mut st, dst],
            (&mut query, &mut fade, &mut col),
        );
        row_states[r] = Some(st);
        last_row[s] = Some(r);
    }
    for (s, lr) in last_row.into_iter().enumerate() {
        if let Some(lr) = lr
            && let Some(st) = &row_states[lr]
        {
            state[s * slot_elems..(s + 1) * slot_elems].copy_from_slice(st);
        }
    }
    typed_float(vec![rows, heads, dv], v.dtype(), out)
}

/// The maximum over `axis`.
pub(crate) fn max_axis(x: &Tensor, axis: usize) -> Result<Tensor, Error> {
    let count = x.shape[axis];
    let inner: usize = x.shape[axis + 1..].iter().product();
    let outer: usize = x.shape[..axis].iter().product();
    let xs = x.floats()?;
    let mut out = Vec::with_capacity(outer * inner);
    for o in 0..outer {
        for i in 0..inner {
            let top = (0..count)
                .map(|t| xs[(o * count + t) * inner + i])
                .fold(f32::NEG_INFINITY, f32::max);
            out.push(top);
        }
    }
    let mut shape = x.shape.clone();
    shape.remove(axis);
    Ok(Tensor::f32(shape, out))
}
