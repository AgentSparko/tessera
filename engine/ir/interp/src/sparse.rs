//! Reference CPU implementations for DS4.1 pooling, indexing, dual attention.

use crate::tensor::Error;
use tessera_graph::{CacheComp, DualAttend, PoolKv, SparseIndex};
use tessera_mem::Tensor;

fn pool_group(
    kv: &[f32],
    gate: &[f32],
    norm: &[f32],
    ratio: usize,
    dim: usize,
    eps: f32,
    dst: &mut [f32],
) {
    let mut sum_sq = 0.0f32;
    for d in 0..dim {
        let mut mg = f32::NEG_INFINITY;
        for k in 0..ratio {
            mg = mg.max(gate[k * dim + d]);
        }
        let (mut sw, mut acc) = (0.0f32, 0.0f32);
        for k in 0..ratio {
            let e = (gate[k * dim + d] - mg).exp();
            sw += e;
            acc += e * kv[k * dim + d];
        }
        let v = acc / sw;
        dst[d] = v;
        sum_sq += v * v;
    }
    let inv = (sum_sq / dim as f32 + eps).sqrt().recip();
    for d in 0..dim {
        dst[d] *= inv * norm[d];
    }
}

/// Forward softmax-gated KV pooling over `[Seqs, Context, D]`.
pub(crate) fn pool_kv(cfg: PoolKv, args: [&Tensor; 3]) -> Result<Tensor, Error> {
    let (kv, gate, norm) = (args[0].floats()?, args[1].floats()?, args[2].floats()?);
    let [seqs, ctx, dim] = [args[0].shape[0], args[0].shape[1], args[0].shape[2]];
    let ratio = cfg.ratio as usize;
    let mut out = vec![0.0f32; seqs * ctx * dim];
    for s in 0..seqs {
        let sb = s * ctx * dim;
        for j in 0..(ctx / ratio) {
            let p0 = j * ratio;
            let p_end = p0 + ratio - 1;
            let k_sl = &kv[sb + p0 * dim..sb + (p0 + ratio) * dim];
            let g_sl = &gate[sb + p0 * dim..sb + (p0 + ratio) * dim];
            pool_group(
                k_sl,
                g_sl,
                norm,
                ratio,
                dim,
                cfg.eps,
                &mut out[sb + p_end * dim..sb + (p_end + 1) * dim],
            );
        }
    }
    Ok(Tensor::f32(args[0].shape.clone(), out))
}

/// Ragged softmax-gated KV pooling updating per-slot partial-group state.
pub(crate) fn pool_kv_rows(
    cfg: PoolKv,
    args: [&Tensor; 5],
    state: &mut [f32],
) -> Result<Tensor, Error> {
    let (kv, gate, norm) = (args[0].floats()?, args[1].floats()?, args[2].floats()?);
    let (slots, pos) = (args[3].indices()?, args[4].indices()?);
    let (rows, dim, ratio) = (args[0].shape[0], args[0].shape[1], cfg.ratio as usize);
    let seqs = state.len() / (2 * ratio * dim).max(1);
    let mut out = vec![0.0f32; rows * dim];
    for r in 0..rows {
        let (s, p) = (slots[r], pos[r]);
        if s >= seqs {
            continue;
        }
        let sb = s * 2 * ratio * dim;
        let sub = p % ratio;
        state[sb + sub * dim..sb + (sub + 1) * dim].copy_from_slice(&kv[r * dim..(r + 1) * dim]);
        state[sb + (ratio + sub) * dim..sb + (ratio + sub + 1) * dim]
            .copy_from_slice(&gate[r * dim..(r + 1) * dim]);
        if (p + 1).is_multiple_of(ratio) {
            let k_sl = &state[sb..sb + ratio * dim];
            let g_sl = &state[sb + ratio * dim..sb + 2 * ratio * dim];
            pool_group(
                k_sl,
                g_sl,
                norm,
                ratio,
                dim,
                cfg.eps,
                &mut out[r * dim..(r + 1) * dim],
            );
        }
    }
    Ok(Tensor::f32(args[0].shape.clone(), out))
}

/// Conditionally writes completed compressed rows into a kept buffer.
pub(crate) fn cache_comp_rows(
    c: CacheComp,
    args: [&Tensor; 3],
    seqs: usize,
    ctx: usize,
    cache: &mut [f32],
) -> Result<Tensor, Error> {
    let rows_f = args[0].floats()?;
    let (slots, pos) = (args[1].indices()?, args[2].indices()?);
    let (rows, dim, ratio) = (args[0].shape[0], args[0].shape[1], c.ratio as usize);
    let d_sub = dim / ratio;
    for r in 0..rows {
        let (s, p) = (slots[r], pos[r]);
        if s < seqs && p < ctx && (p + 1).is_multiple_of(ratio) {
            let base = (s * ctx + (p / ratio) * ratio) * d_sub;
            if base + dim <= cache.len() {
                cache[base..base + dim].copy_from_slice(&rows_f[r * dim..(r + 1) * dim]);
            }
        }
    }
    Ok(Tensor::f32(vec![seqs, ctx, d_sub], cache.to_vec()))
}

fn pick_top_asc(mut scored: Vec<(f32, u32)>, k: usize, dst: &mut [u32]) {
    dst.fill(u32::MAX);
    scored.retain(|(v, _)| v.is_finite() || v.is_sign_positive());
    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let take = scored.len().min(k);
    let mut picked: Vec<u32> = scored[..take].iter().map(|&(_, id)| id).collect();
    picked.sort_unstable();
    dst[..take].copy_from_slice(&picked);
}

fn comp_row(
    k: &[f32],
    ragged: bool,
    [ctx, ratio, kd, dim]: [usize; 4],
    s: usize,
    j: usize,
) -> &[f32] {
    let base = if ragged {
        (s * ctx + j * ratio) * kd
    } else {
        (s * ctx + j * ratio + ratio - 1) * dim
    };
    &k[base..base + dim]
}

fn score_key(q_row: &[f32], w_row: &[f32], k_row: &[f32], ih: usize, id: usize) -> f32 {
    let mut tot = 0.0f32;
    for h in 0..ih {
        let qh = &q_row[h * id..(h + 1) * id];
        let mut dot = 0.0f32;
        for d in 0..id {
            dot += qh[d] * k_row[d];
        }
        if dot > 0.0 {
            tot += dot * w_row[h];
        }
    }
    tot
}

/// Sparse ReLU MQA indexer with optional candidate blocks.
pub(crate) fn sparse_index(cfg: SparseIndex, args: &[&Tensor]) -> Result<Tensor, Error> {
    let (q, w, k) = (args[0].floats()?, args[1].floats()?, args[2].floats()?);
    let [seqs, ctx, kd] = [args[2].shape[0], args[2].shape[1], args[2].shape[2]];
    let (total_rows, ih, id, mut out_shape) = if cfg.ragged {
        let s = &args[0].shape;
        (s[0], s[1], s[2], vec![s[0]])
    } else {
        let s = &args[0].shape;
        (s[0] * s[1], s[2], s[3], vec![s[0], s[1]])
    };
    let out_w = cfg.out_len() as usize;
    out_shape.push(out_w);
    let cand = cfg.has_cand.then(|| args[3].indices()).transpose()?;
    let cand_w = if cfg.has_cand {
        *args[3].shape.last().unwrap()
    } else {
        0
    };
    let (slots, pos) = if cfg.ragged {
        let b = 3 + usize::from(cfg.has_cand);
        (Some(args[b].indices()?), Some(args[b + 1].indices()?))
    } else {
        (None, None)
    };
    let (ratio, topk, ctopk, bs) = (
        cfg.ratio as usize,
        cfg.topk as usize,
        cfg.cand_topk as usize,
        cfg.block_size as usize,
    );
    let mut out = vec![u32::MAX; total_rows * out_w];
    for r in 0..total_rows {
        let (s, p) = match (&slots, &pos) {
            (Some(sl), Some(ps)) => (sl[r], ps[r]),
            _ => (r / ctx, r % ctx),
        };
        if s >= seqs || p >= ctx {
            continue;
        }
        let klen = (p + 1) / ratio;
        if klen == 0 {
            continue;
        }
        let q_row = &q[r * ih * id..(r + 1) * ih * id];
        let w_row = &w[r * ih..(r + 1) * ih];
        let dst = &mut out[r * out_w..(r + 1) * out_w];
        if let Some(cids) = &cand {
            let mut scored = Vec::new();
            let coff = (cfg.cand_off as usize).min(cand_w);
            for &b in &cids[r * cand_w + coff..(r + 1) * cand_w] {
                if b == u32::MAX as usize {
                    continue;
                }
                let j0 = b * bs;
                for o in 0..bs {
                    let j = j0 + o;
                    if j < klen {
                        let kr = comp_row(k, cfg.ragged, [ctx, ratio, kd, id], s, j);
                        scored.push((score_key(q_row, w_row, kr, ih, id), j as u32));
                    }
                }
            }
            pick_top_asc(scored, topk, &mut dst[..topk]);
        } else {
            let mut scored = Vec::with_capacity(klen);
            for j in 0..klen {
                let kr = comp_row(k, cfg.ragged, [ctx, ratio, kd, id], s, j);
                scored.push((score_key(q_row, w_row, kr, ih, id), j as u32));
            }
            if ctopk > 0 {
                let nblk = klen.div_ceil(bs);
                let mut bsc = vec![(f32::NEG_INFINITY, 0u32); nblk];
                for (b, slot) in bsc.iter_mut().enumerate() {
                    let hi = (b * bs + bs).min(klen);
                    let mx = scored[b * bs..hi]
                        .iter()
                        .fold(f32::NEG_INFINITY, |m, &(v, _)| m.max(v));
                    *slot = (mx, b as u32);
                }
                bsc[nblk - 1].0 = f32::INFINITY;
                pick_top_asc(bsc, ctopk, &mut dst[topk..out_w]);
            }
            pick_top_asc(scored, topk, &mut dst[..topk]);
        }
    }
    Ok(Tensor::u32(out_shape, out))
}

fn attend_key(q: &[f32], k: &[f32], scale: f32, m: &mut f32, l: &mut f32, acc: &mut [f32]) {
    let mut dot = 0.0f32;
    for d in 0..q.len() {
        dot += q[d] * k[d];
    }
    let sc = dot * scale;
    let m_new = (*m).max(sc);
    let corr = (*m - m_new).exp();
    let pr = (sc - m_new).exp();
    *m = m_new;
    *l = *l * corr + pr;
    for d in 0..acc.len() {
        acc[d] = acc[d] * corr + pr * k[d];
    }
}

/// Shared-softmax MQA attention over SWA keys, picked compressed keys, sinks.
pub(crate) fn dual_attend(cfg: DualAttend, args: &[&Tensor]) -> Result<Tensor, Error> {
    let (q, swa, comp) = (args[0].floats()?, args[1].floats()?, args[2].floats()?);
    let (ids, sinks) = (args[3].indices()?, args[4].floats()?);
    let [seqs, ctx, _, dim] = [
        args[1].shape[0],
        args[1].shape[1],
        args[1].shape[2],
        args[1].shape[3],
    ];
    let cd = args[2].shape[2];
    let id_w = *args[3].shape.last().unwrap();
    let topk = if cfg.topk > 0 {
        (cfg.topk as usize).min(id_w)
    } else {
        id_w
    };
    let (total_rows, heads) = if cfg.ragged {
        (args[0].shape[0], args[0].shape[1])
    } else {
        (args[0].shape[0] * args[0].shape[1], args[0].shape[2])
    };
    let (slots, pos) = if cfg.ragged {
        (Some(args[5].indices()?), Some(args[6].indices()?))
    } else {
        (None, None)
    };
    let (win, ratio) = (cfg.window as usize, cfg.ratio as usize);
    let mut out = vec![0.0f32; total_rows * heads * dim];
    let mut acc = vec![0.0f32; dim];
    for r in 0..total_rows {
        let (s, p) = match (&slots, &pos) {
            (Some(sl), Some(ps)) => (sl[r], ps[r]),
            _ => (r / ctx, r % ctx),
        };
        if s >= seqs || p >= ctx {
            continue;
        }
        let lo = (p + 1).saturating_sub(win);
        let klen = (p + 1) / ratio;
        let row_ids = &ids[r * id_w..r * id_w + topk];
        for (h, &sink) in sinks.iter().enumerate().take(heads) {
            let qo = (r * heads + h) * dim;
            let qh = &q[qo..qo + dim];
            let (mut m, mut l) = (sink, 1.0f32);
            acc.fill(0.0);
            for t in lo..=p {
                let ko = (s * ctx + t) * dim;
                attend_key(qh, &swa[ko..ko + dim], cfg.scale, &mut m, &mut l, &mut acc);
            }
            for &j in row_ids {
                if j < klen {
                    let kr = comp_row(comp, cfg.ragged, [ctx, ratio, cd, dim], s, j);
                    attend_key(qh, kr, cfg.scale, &mut m, &mut l, &mut acc);
                }
            }
            let inv = if l > 0.0 { 1.0 / l } else { 0.0 };
            for d in 0..dim {
                out[qo + d] = acc[d] * inv;
            }
        }
    }
    Ok(Tensor::f32(args[0].shape.clone(), out))
}
