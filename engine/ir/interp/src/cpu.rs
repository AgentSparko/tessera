//! Plain loops: the reference every plan is checked against.

use crate::round::Acc;
use crate::tensor::Error;
use tessera_graph::{Act, Attend, Delta, Mask, Numerics, Pairs, Stage};
use tessera_mem::Tensor;

/// Exact GELU using `erf(x / sqrt(2))`.
fn gelu_exact(x: f32) -> f32 {
    0.5 * x * (1.0 + tessera_graph::erf(x * std::f32::consts::FRAC_1_SQRT_2))
}

/// The tanh approximation the GPU kernels use.
fn gelu(x: f32) -> f32 {
    const COEF: f32 = 0.797_884_6;
    0.5 * x * (1.0 + (COEF * (x + 0.044_715 * x * x * x)).tanh())
}

/// Exact for large `x`, where `e^x` overflows.
fn softplus(x: f32) -> f32 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

fn signed_sqrt(x: f32) -> f32 {
    if x > 0.0 {
        x.max(1e-6).sqrt()
    } else if x < 0.0 {
        -(-x).max(1e-6).sqrt()
    } else {
        0.0
    }
}

fn act(a: Act, x: f32) -> f32 {
    match a {
        Act::Gelu => gelu_exact(x),
        Act::GeluTanh => gelu(x),
        Act::Silu => x / (1.0 + (-x).exp()),
        Act::Sigmoid => 1.0 / (1.0 + (-x).exp()),
        Act::Relu => x.max(0.0),
        Act::Softplus => softplus(x),
        Act::Exp => x.exp(),
        Act::Tanh => x.tanh(),
        Act::SignedSqrt => signed_sqrt(x),
    }
}

/// Pair `j`'s rotation at `pos`, in a row `width` wide.
pub(crate) fn angle(pos: usize, j: usize, width: usize, theta: f32) -> f32 {
    pos as f32 * theta.powf(-((2 * j) as f32) / width as f32)
}

/// High-position rotary phase for `turn`, reduced in `f64` mod `2π`.
pub(crate) fn rope_angle(pos: usize, j: usize, width: usize, theta: f32) -> f32 {
    let inv = 1.0f32 / theta.powf((2 * j) as f32 / width as f32);
    let turns = pos as f64 * f64::from(inv);
    (turns % std::f64::consts::TAU) as f32
}

/// Rotates the first `turned` pairs of `row`.
fn turn(row: &mut [f32], pos: usize, theta: f32, pairs: Pairs, turned: usize) {
    let half = row.len() / 2;
    for j in 0..half.min(turned) {
        let (a, b) = match pairs {
            Pairs::Adjacent => (2 * j, 2 * j + 1),
            Pairs::Halves => (j, j + half),
        };
        let (sin, cos) = rope_angle(pos, j, row.len(), theta).sin_cos();
        (row[a], row[b]) = (row[a] * cos - row[b] * sin, row[a] * sin + row[b] * cos);
    }
}

/// Multi-axis rotary angle for pair `j`.
pub(crate) fn mrope_angle(
    coords: &[usize],
    j: usize,
    width: usize,
    theta: f32,
    sections: [u32; 3],
    interleaved: bool,
) -> f32 {
    let (s0, s1, s2) = (
        sections[0] as usize,
        sections[1] as usize,
        sections[2] as usize,
    );
    let (axis, local, denom) = if interleaved {
        let axis = if j % 3 == 1 && j < s1 * 3 {
            1
        } else if j % 3 == 2 && j < s2 * 3 {
            2
        } else {
            0
        };
        (axis, j, width)
    } else if j < s0 {
        (0, j, 2 * s0)
    } else if j < s0 + s1 {
        (1, j - s0, 2 * s1)
    } else {
        (2, j - s0 - s1, 2 * s2)
    };
    rope_angle(coords[axis], local, denom, theta)
}

/// Rotates halves of `row` using multi-axis coordinates.
fn turn_mrope(
    row: &mut [f32],
    coords: &[usize],
    theta: f32,
    sections: [u32; 3],
    interleaved: bool,
    pairs: Pairs,
) {
    let half = row.len() / 2;
    for j in 0..half {
        let (sin, cos) = mrope_angle(coords, j, row.len(), theta, sections, interleaved).sin_cos();
        let (a, b) = match pairs {
            Pairs::Adjacent => (2 * j, 2 * j + 1),
            Pairs::Halves => (j, j + half),
        };
        (row[a], row[b]) = (row[a] * cos - row[b] * sin, row[a] * sin + row[b] * cos);
    }
}

fn softmax(acc: Acc, row: &mut [f32]) {
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for v in row.iter_mut() {
        *v = (*v - max).exp();
        sum = acc.add(sum, *v);
    }
    for v in row.iter_mut() {
        *v /= sum;
    }
}

/// Keys before the first query, under causal end alignment.
pub(crate) fn past_keys(a: &Attend, queries: usize, keys: usize) -> Result<usize, Error> {
    match keys.checked_sub(queries) {
        Some(past) => Ok(past),
        None if !a.mask.causal() => Ok(0),
        None => Err(Error::Mismatch(format!("{queries} queries, {keys} keys"))),
    }
}

/// The keys `[from, to)` a query at `position` sees.
pub(crate) fn seen(mask: Mask, position: usize, keys: usize) -> (usize, usize) {
    let (back, ahead) = mask.window(keys);
    (
        position.saturating_sub(back),
        (position + ahead + 1).min(keys),
    )
}

// These sum in fixed order with exact math.

/// Leading axes pair off. A shorter `x` is a prefix.
pub(crate) fn matmul(n: &Numerics, x: &Tensor, w: &Tensor) -> Result<Tensor, Error> {
    let ws = w.floats()?;
    let size: usize = w.shape[w.shape.len() - 2..].iter().product();
    product(n, x, &w.shape, |b| Some(&ws[b * size..(b + 1) * size]))
}

/// `matmul(x, gather(table, ids))`, the gathered matrices never built.
pub(crate) fn matmul_picked(
    n: &Numerics,
    x: &Tensor,
    [table, ids]: [&Tensor; 2],
    first: usize,
) -> Result<Tensor, Error> {
    let (ts, rows) = (table.floats()?, table.shape[0]);
    let size = table.len() / rows.max(1);
    let mut shape = ids.shape.clone();
    shape.extend_from_slice(&table.shape[1..]);
    let ids = ids.indices()?;
    // A row outside this rank's table reads zeros.
    let row = |b: usize| ids[b].checked_sub(first).filter(|r| *r < rows);
    product(n, x, &shape, |b| {
        row(b).map(|r| &ts[r * size..(r + 1) * size])
    })
}

/// `x` times each `[N, K]` matrix of `shape`.
fn product<'w>(
    n: &Numerics,
    x: &Tensor,
    shape: &[usize],
    matrix: impl Fn(usize) -> Option<&'w [f32]>,
) -> Result<Tensor, Error> {
    let acc = Acc::new(n.accumulate)?;
    let (m, k) = x.rows();
    let lead = shape.len() - 2;
    let n = shape[lead];
    let batches: usize = shape[..lead].iter().product();
    let xs = x.floats()?;
    let zeros = vec![0.0; n * k];
    let rows = m.max(batches);
    let mut out = vec![0.0; rows * n];
    for (r, row) in out.chunks_mut(n).enumerate() {
        let (xr, wb) = (r / (rows / m.max(1)), r / (rows / batches.max(1)));
        let xr = &xs[xr * k..(xr + 1) * k];
        let wb = matrix(wb).unwrap_or(&zeros);
        for (c, o) in row.iter_mut().enumerate() {
            *o = acc.dot(xr, &wb[c * k..(c + 1) * k]);
        }
    }
    let mut shape = shape[..lead].to_vec();
    if x.shape.len() > lead {
        shape = x.shape.clone();
        shape.pop();
    }
    shape.push(n);
    Ok(Tensor::f32(shape, out))
}

/// Keys and values every query row of one attention reads.
struct Keys<'a> {
    acc: Acc,
    scale: f32,
    k: &'a [f32],
    v: &'a [f32],
}

impl Keys<'_> {
    /// Adds query `q` over biased `at`, with optional sink.
    fn row(
        &self,
        q: &[f32],
        at: impl Iterator<Item = (usize, f32)> + Clone,
        sink: Option<f32>,
        p: &mut Vec<f32>,
        o: &mut [f32],
    ) {
        let (d, dv) = (q.len(), o.len());
        p.clear();
        for (j, bias) in at.clone() {
            p.push(self.acc.dot(q, &self.k[j * d..(j + 1) * d]) * self.scale + bias);
        }
        if let Some(s) = sink {
            p.push(s);
        }
        softmax(self.acc, p);
        for ((j, _), &pj) in at.zip(p.iter()) {
            for (oi, &vi) in o.iter_mut().zip(&self.v[j * dv..(j + 1) * dv]) {
                *oi = self.acc.add(*oi, pj * vi);
            }
        }
    }
}

/// Sinks, relative biases, and slot biases of one attention.
struct Extras<'a> {
    sinks: Option<&'a [f32]>,
    per_token: bool,
    rel: Option<&'a [f32]>,
    win: usize,
    slot: Option<&'a [f32]>,
}

impl<'a> Extras<'a> {
    fn new([sinks, rel, slot]: [Option<&'a Tensor>; 3]) -> Result<Self, Error> {
        Ok(Self {
            sinks: sinks.map(Tensor::floats).transpose()?,
            per_token: sinks.is_some_and(|s| s.shape.len() > 1),
            rel: rel.map(Tensor::floats).transpose()?,
            win: rel.map_or(0, |r| r.shape[r.shape.len() - 1]),
            slot: slot.map(Tensor::floats).transpose()?,
        })
    }

    /// The sink logit of query `row`, head `h`.
    fn sink(&self, row: usize, h: usize) -> Option<f32> {
        self.sinks
            .map(|sv| sv[if self.per_token { row } else { h }])
    }

    /// The bias `row` at `pos` adds to key `j`.
    fn bias(&self, row: usize, pos: usize, j: usize, kv: usize) -> f32 {
        let r = match self.rel {
            Some(rel) if j <= pos && pos - j < self.win => rel[row * self.win + pos - j],
            _ => 0.0,
        };
        r + self.slot.map_or(0.0, |sb| sb[kv])
    }
}

/// With `picked`, each query reads its listed keys in order.
pub(crate) fn attend(
    n: &Numerics,
    a: &Attend,
    qkv: [&Tensor; 3],
    picked: Option<&Tensor>,
    extras: [Option<&Tensor>; 3],
) -> Result<Tensor, Error> {
    let acc = Acc::new(n.accumulate)?;
    let [q, k, v] = qkv;
    let [seqs, ctx, heads, d] = q.shape[..] else {
        return Err(Error::Mismatch("attention wants rank 4".into()));
    };
    let (keys, kv_heads, dv) = (k.shape[1], k.shape[2], v.shape[3]);
    let group = heads / kv_heads;
    let past = past_keys(a, ctx, keys)?;
    let qs = q.floats()?;
    let (k, v) = (k.floats()?, v.floats()?);
    let extras = Extras::new(extras)?;
    let kv = Keys {
        acc,
        scale: a.scale,
        k,
        v,
    };
    let mut out = vec![0.0; seqs * ctx * heads * dv];
    let lists = picked.map(Tensor::indices).transpose()?;
    let mut p = Vec::with_capacity(keys + 1);
    for s in 0..seqs {
        for t in 0..ctx {
            let (from, to) = seen(a.mask, past + t, keys);
            let all: Vec<usize> = match &lists {
                Some(ids) => {
                    let width = ids.len() / (seqs * ctx);
                    let list = &ids[(s * ctx + t) * width..][..width];
                    list.iter()
                        .copied()
                        .filter(|j| (from..to).contains(j))
                        .collect()
                }
                None => (from..to).collect(),
            };
            for h in 0..heads {
                let row = (s * ctx + t) * heads + h;
                let kv_at = |j: &usize| {
                    let kv = (s * keys + j) * kv_heads + h / group;
                    (kv, extras.bias(row, past + t, *j, kv))
                };
                let o = &mut out[row * dv..(row + 1) * dv];
                kv.row(
                    &qs[row * d..(row + 1) * d],
                    all.iter().map(kv_at),
                    extras.sink(row, h),
                    &mut p,
                    o,
                );
            }
        }
    }
    Ok(Tensor::f32(vec![seqs, ctx, heads, dv], out))
}

/// Rows before a sequence's first read as zero.
pub(crate) fn conv(x: &Tensor, w: &Tensor, dilation: usize) -> Result<Tensor, Error> {
    let [seqs, ctx, width] = x.shape[..] else {
        return Err(Error::Mismatch("conv wants rank 3".into()));
    };
    let (taps, dynamic) = (w.shape[w.shape.len() - 1], w.shape.len() > 2);
    let (xs, ws) = (x.floats()?, w.floats()?);
    let mut out = vec![0.0; xs.len()];
    for s in 0..seqs {
        for t in 0..ctx {
            let at = (s * ctx + t) * width;
            for c in 0..width {
                // Dynamic taps differ at every row.
                let wc = if dynamic { at + c } else { c };
                let mut sum = 0.0;
                for j in 0..taps {
                    let back = (taps - 1 - j) * dilation;
                    if t >= back {
                        sum += ws[wc * taps + j] * xs[at - back * width + c];
                    }
                }
                out[at + c] = sum;
            }
        }
    }
    Ok(Tensor::f32(x.shape.clone(), out))
}

/// Ragged causal conv updating `[Seqs, (K - 1) * d, C]` state.
pub(crate) fn conv_rows(
    args: [&Tensor; 4],
    dilation: usize,
    seqs: usize,
    state: &mut [f32],
) -> Result<Tensor, Error> {
    let [x, w, slots, positions] = args;
    let [rows, width] = x.shape[..] else {
        return Err(Error::Mismatch("ragged conv wants rank 2".into()));
    };
    let (taps, dynamic) = (w.shape[w.shape.len() - 1], w.shape.len() > 2);
    let hist = (taps - 1) * dilation;
    let (xs, ws) = (x.floats()?, w.floats()?);
    let (slots, positions) = (slots.indices()?, positions.indices()?);
    let mut out = vec![0.0; rows * width];
    let mut prev = vec![usize::MAX; seqs];
    let mut last = vec![0.0f32; seqs * width];
    for r in 0..rows {
        let (s, pos) = (slots[r], positions[r]);
        if s >= seqs {
            return Err(Error::Mismatch(format!("slot {s} past {seqs}")));
        }
        let dst = &mut out[r * width..(r + 1) * width];
        if pos == prev[s] {
            dst.copy_from_slice(&last[s * width..(s + 1) * width]);
            continue;
        }
        let st = &mut state[s * hist * width..(s + 1) * hist * width];
        if pos == 0 {
            st.fill(0.0);
        }
        let row = &xs[r * width..(r + 1) * width];
        for c in 0..width {
            let cur = row[c];
            let wc = if dynamic { r * width + c } else { c };
            let mut sum = cur * ws[wc * taps + taps - 1];
            for j in 0..taps - 1 {
                sum += st[j * dilation * width + c] * ws[wc * taps + j];
            }
            for k in 0..hist - 1 {
                st[k * width + c] = st[(k + 1) * width + c];
            }
            st[(hist - 1) * width + c] = cur;
            dst[c] = sum;
        }
        last[s * width..(s + 1) * width].copy_from_slice(dst);
        prev[s] = pos;
    }
    Ok(Tensor::f32(x.shape.clone(), out))
}

/// Ragged delta rule updating `[Seqs, Heads, KeyDim, ValueDim]` state.
pub(crate) fn delta_rows(
    n: &Numerics,
    d: &Delta,
    args: [&Tensor; 7],
    seqs: usize,
    state: &mut [f32],
) -> Result<Tensor, Error> {
    let inp = crate::cpu_tree::DeltaInputs::parse(n, args)?;
    let (acc, rows, heads, kv_heads, group, dk, dv) = (
        inp.acc,
        inp.rows,
        inp.heads,
        inp.kv_heads,
        inp.group,
        inp.dk,
        inp.dv,
    );
    let (qs, ks, vs, gs, rates) = (inp.qs, inp.ks, inp.vs, inp.gs, inp.rates);
    let (vector_decay, slots, positions) = (inp.vector_decay, inp.slots, inp.positions);
    let mut out = vec![0.0; rows * heads * dv];
    let mut prev = vec![usize::MAX; seqs];
    let mut last = vec![0.0f32; seqs * heads * dv];
    let mut query = vec![0.0; dk];
    let mut fade = vec![0.0; dk];
    let mut col = vec![0.0; dk];
    for r in 0..rows {
        let (s, pos) = (slots[r], positions[r]);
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
        for h in 0..heads {
            let row = r * heads + h;
            let at = (r * kv_heads + h / group) * dk;
            let dec = if vector_decay {
                &gs[row * dk..(row + 1) * dk]
            } else {
                &gs[row..row + 1]
            };
            crate::cpu_tree::delta_head_step(
                acc,
                d.scale,
                &qs[at..at + dk],
                &ks[at..at + dk],
                &vs[row * dv..(row + 1) * dv],
                dec,
                rates[row],
                &mut st[h * dk * dv..(h + 1) * dk * dv],
                &mut dst[h * dv..(h + 1) * dv],
                (&mut query, &mut fade, &mut col),
            );
        }
        last[s * heads * dv..(s + 1) * heads * dv].copy_from_slice(dst);
        prev[s] = pos;
    }
    crate::cpu_tree::typed_float(vec![rows, heads, dv], args[2].dtype(), out)
}

/// Holds each value head's state as key columns.
pub(crate) fn delta(n: &Numerics, d: &Delta, args: [&Tensor; 5]) -> Result<Tensor, Error> {
    let acc = Acc::new(n.accumulate)?;
    let [q, k, v, g, beta] = args;
    let [seqs, ctx, kv_heads, dk] = q.shape[..] else {
        return Err(Error::Mismatch("the delta rule wants rank 4".into()));
    };
    let (heads, dv) = (v.shape[2], v.shape[3]);
    let group = heads / kv_heads;
    let (qs, ks, vs) = (q.floats()?, k.floats()?, v.floats()?);
    let (gs, rates) = (g.floats()?, beta.floats()?);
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
                let at = ((s * ctx + t) * kv_heads + h / group) * dk;
                let key = &ks[at..at + dk];
                for (qi, &x) in query.iter_mut().zip(&qs[at..at + dk]) {
                    *qi = x * d.scale;
                }
                if vector_decay {
                    for (fi, &gi) in fade.iter_mut().zip(&gs[row * dk..(row + 1) * dk]) {
                        *fi = gi.exp();
                    }
                } else {
                    fade.fill(gs[row].exp());
                }
                let values = &vs[row * dv..(row + 1) * dv];
                let o = &mut out[row * dv..(row + 1) * dv];
                for ((col, &value), oj) in state.chunks_mut(dk).zip(values).zip(o) {
                    for (x, &f) in col.iter_mut().zip(&fade) {
                        *x *= f;
                    }
                    let change = (value - acc.dot(col, key)) * rates[row];
                    for (x, &ki) in col.iter_mut().zip(key) {
                        *x += ki * change;
                    }
                    *oj = acc.dot(col, &query);
                }
            }
        }
    }
    Ok(Tensor::f32(vec![seqs, ctx, heads, dv], out))
}

/// Rows read their slot to their position, or listed keys.
pub(crate) fn attend_rows(
    n: &Numerics,
    a: &Attend,
    [q, k, v]: [&Tensor; 3],
    [slots, positions]: [&Tensor; 2],
    picked: Option<&Tensor>,
    extras: [Option<&Tensor>; 3],
) -> Result<Tensor, Error> {
    let acc = Acc::new(n.accumulate)?;
    let [rows, heads, d] = q.shape[..] else {
        return Err(Error::Mismatch(
            "ragged attention wants rank 3 queries".into(),
        ));
    };
    let (keys, kv_heads, dv) = (k.shape[1], k.shape[2], v.shape[3]);
    let group = heads / kv_heads;
    let qs = q.floats()?;
    let (k, v) = (k.floats()?, v.floats()?);
    let extras = Extras::new(extras)?;
    let kv = Keys {
        acc,
        scale: a.scale,
        k,
        v,
    };
    let (slots, positions) = (slots.indices()?, positions.indices()?);
    let lists = picked.map(Tensor::indices).transpose()?;
    let mut out = vec![0.0; rows * heads * dv];
    let mut p = Vec::with_capacity(keys + 1);
    for r in 0..rows {
        let (s, at) = (slots[r], positions[r]);
        if at >= keys {
            let msg = format!("row {r} at position {at} is past {keys} keys");
            return Err(Error::Mismatch(msg));
        }
        let (from, to) = seen(a.mask, at, keys);
        let all: Vec<usize> = match &lists {
            Some(ids) => {
                let width = ids.len() / rows.max(1);
                let list = &ids[r * width..][..width];
                list.iter()
                    .copied()
                    .filter(|j| (from..to).contains(j))
                    .collect()
            }
            None => (from..to).collect(),
        };
        for h in 0..heads {
            let row = r * heads + h;
            let kv_at = |j: &usize| {
                let kv = (s * keys + j) * kv_heads + h / group;
                (kv, extras.bias(row, at, *j, kv))
            };
            let o = &mut out[row * dv..(row + 1) * dv];
            kv.row(
                &qs[row * d..(row + 1) * d],
                all.iter().map(kv_at),
                extras.sink(row, h),
                &mut p,
                o,
            );
        }
    }
    Ok(Tensor::f32(vec![rows, heads, dv], out))
}

/// Packed rows `[Rows, Heads, D]` with `[start, end)` segment bounds.
pub(crate) fn attend_packed(
    n: &Numerics,
    a: &Attend,
    [q, k, v]: [&Tensor; 3],
    bounds: &Tensor,
) -> Result<Tensor, Error> {
    let acc = Acc::new(n.accumulate)?;
    let [rows, heads, d] = q.shape[..] else {
        return Err(Error::Mismatch(
            "packed attention wants rank 3 queries".into(),
        ));
    };
    let (kv_heads, dv) = (k.shape[1], v.shape[2]);
    let group = heads / kv_heads;
    let qs = q.floats()?;
    let (ks, vs) = (k.floats()?, v.floats()?);
    let bounds = bounds.indices()?;
    let kv = Keys {
        acc,
        scale: a.scale,
        k: ks,
        v: vs,
    };
    let causal = a.mask.causal();
    let mut out = vec![0.0; rows * heads * dv];
    let mut p = Vec::with_capacity(rows);
    for r in 0..rows {
        let start = bounds[r * 2].min(rows);
        let end = bounds[r * 2 + 1].min(rows);
        let to = if causal { end.min(r + 1) } else { end };
        if to <= start {
            continue;
        }
        for h in 0..heads {
            let row = r * heads + h;
            let kv_at = |j: usize| (j * kv_heads + h / group, 0.0);
            let o = &mut out[row * dv..(row + 1) * dv];
            kv.row(
                &qs[row * d..(row + 1) * d],
                (start..to).map(kv_at),
                None,
                &mut p,
                o,
            );
        }
    }
    Ok(Tensor::f32(vec![rows, heads, dv], out))
}

pub(crate) fn stage(
    n: &Numerics,
    s: &Stage,
    x: &Tensor,
    operand: Option<&Tensor>,
) -> Result<Tensor, Error> {
    let acc = Acc::new(n.accumulate)?;
    let mut out = x.floats()?.to_vec();
    let (_, width) = x.rows();
    let operand = || {
        let missing = || Error::Mismatch(format!("{s:?} is missing its operand"));
        operand.ok_or_else(missing)
    };
    match s {
        Stage::Add | Stage::Mul => {
            let o = operand()?.floats()?;
            for (i, v) in out.iter_mut().enumerate() {
                let b = o[i % o.len()];
                *v = if *s == Stage::Add { *v + b } else { *v * b };
            }
        }
        Stage::Scale(by) => out.iter_mut().for_each(|v| *v *= by),
        Stage::Shift(by) => out.iter_mut().for_each(|v| *v += by),
        Stage::Min(hi) => out.iter_mut().for_each(|v| *v = v.min(*hi)),
        Stage::Max(lo) => out.iter_mut().for_each(|v| *v = v.max(*lo)),
        Stage::RmsNorm { eps } => {
            let w = operand()?.floats()?;
            for row in out.chunks_mut(width) {
                let inv = rms_inverse(acc, row, *eps);
                row.iter_mut().zip(w).for_each(|(v, wi)| *v *= inv * wi);
            }
        }
        Stage::Hadamard { block } => {
            let block = *block as usize;
            for span in out.chunks_mut(block) {
                hadamard(span);
            }
        }
        Stage::Rms { eps } => {
            for row in out.chunks_mut(width) {
                let inv = rms_inverse(acc, row, *eps);
                row.iter_mut().for_each(|v| *v *= inv);
            }
        }
        Stage::L2Clip { threshold, eps } => {
            for row in out.chunks_mut(width) {
                let norm = acc.sum(row.iter().map(|v| v * v)).sqrt();
                let by = (threshold / (norm + eps)).min(1.0);
                row.iter_mut().for_each(|v| *v *= by);
            }
        }
        Stage::LogScale { floor, alpha } => {
            let at = operand()?.indices()?;
            let span = out.len() / at.len().max(1);
            for (block, &pos) in out.chunks_mut(span.max(1)).zip(&at) {
                let tau = 1.0 + alpha * ((pos + 1) as f32 / floor).max(1.0).ln();
                block.iter_mut().for_each(|v| *v *= tau);
            }
        }
        Stage::Act(a) => out.iter_mut().for_each(|v| *v = act(*a, *v)),
        Stage::Sin => out.iter_mut().for_each(|v| *v = v.sin()),
        Stage::Cos => out.iter_mut().for_each(|v| *v = v.cos()),
        Stage::Softmax => out.chunks_mut(width).for_each(|r| softmax(acc, r)),
        // One rank holds the whole value already.
        Stage::AllReduce
        | Stage::AllGather
        | Stage::ReduceScatter
        | Stage::GatherRows
        | Stage::OwnRows => {}
        Stage::Rope {
            theta,
            pairs,
            turned,
        } => {
            let turned = turned.map_or(width, |t| t as usize);
            let at = operand()?.indices()?;
            // Each position covers the same number of elements.
            let span = out.len() / at.len().max(1);
            for (block, &pos) in out.chunks_mut(span.max(1)).zip(&at) {
                for row in block.chunks_mut(width) {
                    turn(row, pos, *theta, *pairs, turned);
                }
            }
        }
        Stage::Mrope {
            theta,
            sections,
            interleaved,
            pairs,
        } => {
            let op = operand()?;
            let axes = *op.shape.last().unwrap_or(&1);
            let at = op.indices()?;
            let positions = at.len() / axes.max(1);
            let span = out.len() / positions.max(1);
            for (block, coords) in out.chunks_mut(span.max(1)).zip(at.chunks(axes.max(1))) {
                for row in block.chunks_mut(width) {
                    turn_mrope(row, coords, *theta, *sections, *interleaved, *pairs);
                }
            }
        }
        Stage::Causal => {
            let at = operand()?.indices()?;
            let span = out.len() / at.len().max(1);
            for (block, &pos) in out.chunks_mut(span.max(1)).zip(&at) {
                for row in block.chunks_mut(width) {
                    row.iter_mut()
                        .skip(pos + 1)
                        .for_each(|v| *v = f32::NEG_INFINITY);
                }
            }
        }
        Stage::TreeCausal => {
            let meta = operand()?.indices()?;
            crate::cpu_tree_attn::apply_tree_causal(&mut out, width, &meta)?;
        }
        Stage::Allow => {
            let bits = operand()?.indices()?;
            let words = width.div_ceil(32);
            let stride = bits.len() / (out.len() / width).max(1);
            let n = stride.saturating_sub(words) / 3;
            for (row, mask) in out.chunks_mut(width).zip(bits.chunks(stride.max(1))) {
                for (i, v) in row.iter_mut().enumerate() {
                    if mask[i / 32] >> (i % 32) & 1 == 0 {
                        *v = f32::NEG_INFINITY;
                    }
                }
                let packed = &mask[words..];
                for j in 0..n {
                    let Some(v) = row.get_mut(packed[j]) else {
                        continue;
                    };
                    let bits = |at: usize| f32::from_bits(packed[at] as u32);
                    let rep = bits(2 * n + j);
                    *v = if *v > 0.0 { *v / rep } else { *v * rep } + bits(n + j);
                }
            }
        }
        Stage::Center => out.chunks_mut(width).for_each(|r| {
            let mean = acc.sum(r.iter().copied()) / width as f32;
            r.iter_mut().for_each(|v| *v -= mean);
        }),
        Stage::UnitSum => out.chunks_mut(width).for_each(|r| {
            let sum = acc.sum(r.iter().copied());
            r.iter_mut()
                .for_each(|v| *v = if sum == 0.0 { 0.0 } else { *v / sum });
        }),
    }
    Ok(Tensor::f32(x.shape.clone(), out))
}

/// The mean over `axis`, or with `weights` a weighted sum.
pub(crate) fn mean(
    n: &Numerics,
    x: &Tensor,
    axis: usize,
    weights: Option<&Tensor>,
) -> Result<Tensor, Error> {
    let acc = Acc::new(n.accumulate)?;
    let count = x.shape[axis];
    let inner: usize = x.shape[axis + 1..].iter().product();
    let outer: usize = x.shape[..axis].iter().product();
    let xs = x.floats()?;
    let ws = weights.map(Tensor::floats).transpose()?;
    let mut out = Vec::with_capacity(outer * inner);
    for o in 0..outer {
        for i in 0..inner {
            let weight = |t: usize| ws.map_or(1.0 / count as f32, |w| w[o * count + t]);
            let along = (0..count).map(|t| xs[(o * count + t) * inner + i] * weight(t));
            out.push(acc.sum(along));
        }
    }
    let mut shape = x.shape.clone();
    shape.remove(axis);
    Ok(Tensor::f32(shape, out))
}

/// The Walsh-Hadamard transform of `x`, scaled to keep its norm.
fn hadamard(x: &mut [f32]) {
    let mut len = 1;
    while len < x.len() {
        for pair in x.chunks_mut(2 * len) {
            let (low, high) = pair.split_at_mut(len);
            for (a, b) in low.iter_mut().zip(high) {
                (*a, *b) = (*a + *b, *a - *b);
            }
        }
        len *= 2;
    }
    let scale = 1.0 / (x.len() as f32).sqrt();
    x.iter_mut().for_each(|v| *v *= scale);
}

/// One over the row's root mean square.
fn rms_inverse(acc: Acc, row: &[f32], eps: f32) -> f32 {
    let mean = acc.sum(row.iter().map(|v| v * v)) / row.len() as f32;
    1.0 / (mean + eps).sqrt()
}

/// Each row's entries at `ids` from `first`. Others read zero.
pub(crate) fn take(x: &Tensor, ids: &Tensor, first: usize) -> Result<Tensor, Error> {
    let (rows, width) = x.rows();
    let (xs, at) = (x.floats()?, ids.indices()?);
    let picks = at.len() / rows.max(1);
    let mut out = Vec::with_capacity(at.len());
    for (j, &i) in at.iter().enumerate() {
        let row = &xs[(j / picks.max(1)) * width..][..width];
        let v = i
            .checked_sub(first)
            .and_then(|at| row.get(at).copied())
            .unwrap_or(0.0);
        out.push(v);
    }
    Ok(Tensor::f32(ids.shape.clone(), out))
}

/// Rows at `ids` from `first` on. Others read zero.
pub(crate) fn gather(table: &Tensor, ids: &Tensor, first: usize) -> Result<Tensor, Error> {
    let rows = table.shape[0];
    let width = table.len() / rows.max(1);
    let (all, size) = (table.bytes(), table.dtype().bytes() * width);
    let mut out = Vec::new();
    for r in ids.indices()? {
        match r.checked_sub(first).filter(|r| *r < rows) {
            Some(r) => out.extend_from_slice(&all[r * size..(r + 1) * size]),
            None => out.resize(out.len() + size, 0),
        }
    }
    let mut shape = ids.shape.clone();
    shape.extend_from_slice(&table.shape[1..]);
    Ok(Tensor::from_bytes(shape, table.dtype(), &out))
}

/// Each row's largest finite entries, best first.
pub(crate) fn top_k(x: &Tensor, k: usize, first: usize, whole: usize) -> Result<Tensor, Error> {
    let (_, width) = x.rows();
    let mut ids = Vec::with_capacity(x.len() / width.max(1) * k);
    for row in x.floats()?.chunks(width.max(1)) {
        let mut order: Vec<usize> = (0..width).filter(|i| row[*i] > f32::NEG_INFINITY).collect();
        // A stable sort keeps the lower index. 0.0 ties -0.0.
        order.sort_by(|a, b| {
            row[*b]
                .partial_cmp(&row[*a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let mut picks: Vec<u32> = order
            .into_iter()
            .take(k)
            .map(|i| (first + i) as u32)
            .collect();
        // Spare slots hold the whole row width.
        picks.resize(k, whole as u32);
        ids.extend(picks);
    }
    let mut shape = x.shape.clone();
    *shape.last_mut().expect("verified rank") = k;
    Ok(Tensor::u32(shape, ids))
}

/// Scores over `[.., queries, keys]` a query cannot see become -inf.
pub(crate) fn masked(mask: Mask, x: &Tensor) -> Result<Tensor, Error> {
    let rank = x.shape.len();
    let (queries, keys) = (x.shape[rank - 2], x.shape[rank - 1]);
    let past = keys.saturating_sub(queries);
    let mut out = x.floats()?.to_vec();
    for (r, row) in out.chunks_mut(keys).enumerate() {
        let (from, to) = seen(mask, past + r % queries, keys);
        for (j, v) in row.iter_mut().enumerate() {
            if !(from..to).contains(&j) {
                *v = f32::NEG_INFINITY;
            }
        }
    }
    Ok(Tensor::f32(x.shape.clone(), out))
}

/// Elements `start..start + len` along axis `a`.
pub(crate) fn slice(x: &Tensor, a: usize, start: usize, len: usize) -> Tensor {
    let outer: usize = x.shape[..a].iter().product();
    let inner: usize = x.shape[a + 1..].iter().product();
    let n = x.shape[a];
    let at = (0..outer).flat_map(move |o| {
        (start..start + len).flat_map(move |j| (0..inner).map(move |i| (o * n + j) * inner + i))
    });
    let mut shape = x.shape.clone();
    shape[a] = len;
    x.pick(shape, at)
}

/// Size-one axis `a` repeated `to` times.
pub(crate) fn expand(x: &Tensor, a: usize, to: usize) -> Tensor {
    let inner: usize = x.shape[a + 1..].iter().product();
    let outer: usize = x.shape[..a].iter().product();
    let at = (0..outer).flat_map(move |o| (0..to).flat_map(move |_| o * inner..(o + 1) * inner));
    let mut shape = x.shape.clone();
    shape[a] = to;
    x.pick(shape, at)
}

/// Each row of `a`, then the row of `b`.
pub(crate) fn concat(a: &Tensor, b: &Tensor) -> Result<Tensor, Error> {
    let (rows, n) = a.rows();
    let m = b.rows().1;
    let (xs, ys) = (a.floats()?, b.floats()?);
    let mut out = Vec::with_capacity(rows * (n + m));
    for r in 0..rows {
        out.extend_from_slice(&xs[r * n..(r + 1) * n]);
        out.extend_from_slice(&ys[r * m..(r + 1) * m]);
    }
    let mut shape = a.shape.clone();
    *shape.last_mut().expect("verified rank") = n + m;
    Ok(Tensor::f32(shape, out))
}

pub(crate) fn permute(x: &Tensor, order: &[u32]) -> Tensor {
    let rank = x.shape.len();
    let mut strides = vec![1; rank];
    for d in (0..rank.saturating_sub(1)).rev() {
        strides[d] = strides[d + 1] * x.shape[d + 1];
    }
    let shape: Vec<usize> = order.iter().map(|&d| x.shape[d as usize]).collect();
    let total: usize = shape.iter().product();
    let at = (0..total).map(|mut flat| {
        let mut offset = 0;
        for d in (0..rank).rev() {
            offset += (flat % shape[d]) * strides[order[d] as usize];
            flat /= shape[d];
        }
        offset
    });
    x.pick(shape.clone(), at)
}
