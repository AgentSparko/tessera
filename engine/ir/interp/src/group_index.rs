//! Reference CPU interpreter for compressed group DSA indexing.

use crate::tensor::Error;
use tessera_graph::GroupIndex;
use tessera_mem::Tensor;

/// Pools `ratio` token keys into one normalized rotated group key.
fn pool_group(
    [kv, kg, ape, kn]: [&[f32]; 4],
    gi: GroupIndex,
    dim: usize,
    group_pos: usize,
    out: &mut [f32],
) {
    let ratio = gi.ratio as usize;
    let mut sq = 0.0f32;
    for d in 0..dim {
        let mut mg = f32::NEG_INFINITY;
        for k in 0..ratio {
            let g = kg[k * dim + d] + ape[k * dim + d];
            if g > mg {
                mg = g;
            }
        }
        let mut sum_e = 0.0f32;
        let mut acc = 0.0f32;
        for k in 0..ratio {
            let e = (kg[k * dim + d] + ape[k * dim + d] - mg).exp();
            sum_e += e;
            acc += e * kv[k * dim + d];
        }
        let v = acc / sum_e;
        out[d] = v;
        sq += v * v;
    }
    if gi.eps >= 0.0 {
        let inv = (sq / dim as f32 + gi.eps).sqrt().recip();
        for d in 0..dim {
            out[d] = out[d] * inv * kn[d];
        }
    }
    let rope = (gi.rope as usize).min(dim);
    let start = dim - rope;
    for p in 0..(rope / 2) {
        let inv_f = gi.theta.powf(-((2 * p) as f32) / rope as f32);
        let (sn, cs) = (group_pos as f32 * inv_f).sin_cos();
        let x0 = out[start + 2 * p];
        let x1 = out[start + 2 * p + 1];
        out[start + 2 * p] = x0 * cs - x1 * sn;
        out[start + 2 * p + 1] = x1 * cs + x0 * sn;
    }
}

/// Scores complete groups and emits candidate token indices.
fn pick_groups(
    [q, hw, grp]: [&[f32]; 3],
    gi: GroupIndex,
    (heads, dim, pos, max_groups): (usize, usize, usize, usize),
    out: &mut [u32],
) {
    let ratio = gi.ratio as usize;
    let cur_g = pos / ratio;
    let complete = cur_g.min(max_groups);
    let g_keep = gi.group_topk as usize;
    let c_keep = gi.candidate_topk as usize;
    out[..c_keep].fill(u32::MAX);
    let mut chosen: Vec<usize> = Vec::with_capacity(g_keep);
    if complete < g_keep {
        chosen.extend(0..complete);
        chosen.push(cur_g);
    } else {
        let mut scored: Vec<(f32, usize)> = Vec::with_capacity(complete);
        for g in 0..complete {
            let k = &grp[g * dim..(g + 1) * dim];
            let mut total = 0.0f32;
            for h in 0..heads {
                let qh = &q[h * dim..(h + 1) * dim];
                let mut dot = 0.0f32;
                for d in 0..dim {
                    dot += qh[d] * k[d];
                }
                if dot > 0.0 {
                    total += hw[h] * dot;
                }
            }
            scored.push((
                if total.is_nan() {
                    f32::NEG_INFINITY
                } else {
                    total
                },
                g,
            ));
        }
        let take = g_keep.saturating_sub(1);
        scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        chosen.extend(scored.into_iter().take(take).map(|(_, g)| g));
        chosen.push(cur_g);
    }
    let mut w = 0usize;
    for g in chosen {
        let base = g * ratio;
        for sub in 0..ratio {
            if w < c_keep {
                out[w] = (base + sub) as u32;
                w += 1;
            }
        }
    }
}

/// Whole-sequence compressed group DSA indexer.
pub(crate) fn group_index(gi: GroupIndex, a: [&Tensor; 7]) -> Result<Tensor, Error> {
    let [q_t, hw_t, kv_t, kg_t, ape_t, kn_t, pos_t] = a;
    let [seqs, ctx, heads, dim] = q_t.shape[..] else {
        return Err(Error::Mismatch("group_index wants rank 4 queries".into()));
    };
    let ratio = gi.ratio as usize;
    let c_keep = gi.candidate_topk as usize;
    let (q, hw, kv, kg) = (
        q_t.floats()?,
        hw_t.floats()?,
        kv_t.floats()?,
        kg_t.floats()?,
    );
    let (ape, kn, pos) = (ape_t.floats()?, kn_t.floats()?, pos_t.indices()?);
    let groups = ctx / ratio;
    let mut out = vec![u32::MAX; seqs * ctx * c_keep];
    let mut grp = vec![0.0f32; groups * dim];
    let mut kv_buf = vec![0.0f32; ratio * dim];
    let mut kg_buf = vec![0.0f32; ratio * dim];
    for s in 0..seqs {
        for g in 0..groups {
            for k in 0..ratio {
                let row = s * ctx + g * ratio + k;
                kv_buf[k * dim..(k + 1) * dim].copy_from_slice(&kv[row * dim..(row + 1) * dim]);
                kg_buf[k * dim..(k + 1) * dim].copy_from_slice(&kg[row * dim..(row + 1) * dim]);
            }
            pool_group(
                [&kv_buf, &kg_buf, ape, kn],
                gi,
                dim,
                g * ratio,
                &mut grp[g * dim..(g + 1) * dim],
            );
        }
        for t in 0..ctx {
            let row = s * ctx + t;
            pick_groups(
                [
                    &q[row * heads * dim..(row + 1) * heads * dim],
                    &hw[row * heads..(row + 1) * heads],
                    &grp,
                ],
                gi,
                (heads, dim, pos[row], groups),
                &mut out[row * c_keep..(row + 1) * c_keep],
            );
        }
    }
    Ok(Tensor::u32(vec![seqs, ctx, c_keep], out))
}

/// Ragged compressed group DSA indexer updating kept state and cache.
pub(crate) fn group_index_rows(
    gi: GroupIndex,
    a: [&Tensor; 8],
    seqs: usize,
    ctx: usize,
    raw: &mut [f32],
    grp_cache: &mut [f32],
) -> Result<Tensor, Error> {
    let [q_t, hw_t, kv_t, kg_t, ape_t, kn_t, slots_t, pos_t] = a;
    let [rows, heads, dim] = q_t.shape[..] else {
        return Err(Error::Mismatch(
            "ragged group_index wants rank 3 queries".into(),
        ));
    };
    let ratio = gi.ratio as usize;
    let c_keep = gi.candidate_topk as usize;
    let (q, hw, kv, kg) = (
        q_t.floats()?,
        hw_t.floats()?,
        kv_t.floats()?,
        kg_t.floats()?,
    );
    let (ape, kn) = (ape_t.floats()?, kn_t.floats()?);
    let (slots, pos) = (slots_t.indices()?, pos_t.indices()?);
    let max_groups = ctx / ratio;
    let raw_slot = ratio * 2 * dim;
    let grp_slot = ctx * (dim / ratio);
    let mut order: Vec<usize> = (0..rows).collect();
    order.sort_by_key(|&r| (slots[r], pos[r]));
    let mut kv_buf = vec![0.0f32; ratio * dim];
    let mut kg_buf = vec![0.0f32; ratio * dim];
    for r in order {
        let s = slots[r];
        let p = pos[r];
        if s >= seqs {
            return Err(Error::Mismatch(format!("slot {s} past {seqs}")));
        }
        let sub = p % ratio;
        let base = s * raw_slot + sub * 2 * dim;
        raw[base..base + dim].copy_from_slice(&kv[r * dim..(r + 1) * dim]);
        raw[base + dim..base + 2 * dim].copy_from_slice(&kg[r * dim..(r + 1) * dim]);
        let g = p / ratio;
        if sub + 1 == ratio && g < max_groups {
            for k in 0..ratio {
                let kb = s * raw_slot + k * 2 * dim;
                kv_buf[k * dim..(k + 1) * dim].copy_from_slice(&raw[kb..kb + dim]);
                kg_buf[k * dim..(k + 1) * dim].copy_from_slice(&raw[kb + dim..kb + 2 * dim]);
            }
            let dst = &mut grp_cache[s * grp_slot + g * dim..s * grp_slot + (g + 1) * dim];
            pool_group([&kv_buf, &kg_buf, ape, kn], gi, dim, g * ratio, dst);
        }
    }
    let mut out = vec![u32::MAX; rows * c_keep];
    for r in 0..rows {
        let s = slots[r];
        let grp = &grp_cache[s * grp_slot..s * grp_slot + max_groups * dim];
        pick_groups(
            [
                &q[r * heads * dim..(r + 1) * heads * dim],
                &hw[r * heads..(r + 1) * heads],
                grp,
            ],
            gi,
            (heads, dim, pos[r], max_groups),
            &mut out[r * c_keep..(r + 1) * c_keep],
        );
    }
    Ok(Tensor::u32(vec![rows, c_keep], out))
}

/// Tree-verify compressed group DSA indexer returning KV-indexed candidates.
pub(crate) fn group_index_tree(
    gi: GroupIndex,
    a: [&Tensor; 10],
    seqs: usize,
    ctx: usize,
    raw: &mut [f32],
    grp_cache: &mut [f32],
) -> Result<Tensor, Error> {
    let [
        q_t,
        hw_t,
        kv_t,
        kg_t,
        ape_t,
        kn_t,
        slots_t,
        rpos_t,
        kpos_t,
        par_t,
    ] = a;
    let [rows, heads, dim] = q_t.shape[..] else {
        return Err(Error::Mismatch(
            "tree group_index wants rank 3 queries".into(),
        ));
    };
    let ratio = gi.ratio as usize;
    let g_keep = gi.group_topk as usize;
    let c_keep = gi.candidate_topk as usize;
    let (q, hw, kv, kg) = (
        q_t.floats()?,
        hw_t.floats()?,
        kv_t.floats()?,
        kg_t.floats()?,
    );
    let (ape, kn) = (ape_t.floats()?, kn_t.floats()?);
    let (slots, rpos, kpos, parents) = (
        slots_t.indices()?,
        rpos_t.indices()?,
        kpos_t.indices()?,
        par_t.indices()?,
    );
    let max_groups = ctx / ratio;
    let raw_slot = ratio * 2 * dim;
    let grp_slot = ctx * (dim / ratio);
    let walk = |r: usize, s: usize| -> Option<Vec<usize>> {
        let mut chain = vec![r];
        let mut cur = r;
        loop {
            let p = parents[cur];
            if p == u32::MAX as usize {
                chain.reverse();
                return Some(chain);
            }
            if p >= cur || slots[p] != s {
                return None;
            }
            chain.push(p);
            cur = p;
        }
    };
    let mut out = vec![u32::MAX; rows * c_keep];
    let mut kv_buf = vec![0.0f32; ratio * dim];
    let mut kg_buf = vec![0.0f32; ratio * dim];
    let mut tmp_g = vec![0.0f32; dim];
    let mut last_chain: Vec<Option<Vec<usize>>> = vec![None; seqs];
    for r in 0..rows {
        let s = slots[r];
        if s >= seqs {
            continue;
        }
        let Some(chain) = walk(r, s) else {
            continue;
        };
        let base = rpos[chain[0]];
        let p = rpos[r];
        let base_g = (base / ratio).min(max_groups);
        let cur_g = p / ratio;
        let complete = cur_g.min(max_groups);
        let kv_of = |t: usize| -> u32 {
            if t < base {
                t as u32
            } else if t <= p {
                chain
                    .get(t - base)
                    .map_or(u32::MAX, |&idx| kpos[idx] as u32)
            } else {
                u32::MAX
            }
        };
        let mut chosen: Vec<usize> = Vec::with_capacity(g_keep);
        if complete < g_keep {
            chosen.extend(0..complete);
            chosen.push(cur_g);
        } else {
            let grp = &grp_cache[s * grp_slot..s * grp_slot + max_groups * dim];
            let qr = &q[r * heads * dim..(r + 1) * heads * dim];
            let hwr = &hw[r * heads..(r + 1) * heads];
            let score_k = |k: &[f32]| -> f32 {
                let mut total = 0.0f32;
                for h in 0..heads {
                    let qh = &qr[h * dim..(h + 1) * dim];
                    let mut dot = 0.0f32;
                    for d in 0..dim {
                        dot += qh[d] * k[d];
                    }
                    if dot > 0.0 {
                        total += hwr[h] * dot;
                    }
                }
                if total.is_nan() {
                    f32::NEG_INFINITY
                } else {
                    total
                }
            };
            let mut scored: Vec<(f32, usize)> = Vec::with_capacity(complete);
            for g in 0..base_g {
                scored.push((score_k(&grp[g * dim..(g + 1) * dim]), g));
            }
            for g in base_g..complete {
                for k in 0..ratio {
                    let t = g * ratio + k;
                    if t < base {
                        let kb = s * raw_slot + k * 2 * dim;
                        kv_buf[k * dim..(k + 1) * dim].copy_from_slice(&raw[kb..kb + dim]);
                        kg_buf[k * dim..(k + 1) * dim]
                            .copy_from_slice(&raw[kb + dim..kb + 2 * dim]);
                    } else if let Some(&idx) = chain.get(t - base) {
                        kv_buf[k * dim..(k + 1) * dim]
                            .copy_from_slice(&kv[idx * dim..(idx + 1) * dim]);
                        kg_buf[k * dim..(k + 1) * dim]
                            .copy_from_slice(&kg[idx * dim..(idx + 1) * dim]);
                    } else {
                        kv_buf[k * dim..(k + 1) * dim].fill(0.0);
                        kg_buf[k * dim..(k + 1) * dim].fill(0.0);
                    }
                }
                pool_group([&kv_buf, &kg_buf, ape, kn], gi, dim, g * ratio, &mut tmp_g);
                scored.push((score_k(&tmp_g), g));
            }
            let take = g_keep.saturating_sub(1);
            scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            chosen.extend(scored.into_iter().take(take).map(|(_, g)| g));
            chosen.push(cur_g);
        }
        let dst = &mut out[r * c_keep..(r + 1) * c_keep];
        let mut w = 0usize;
        for g in chosen {
            let gb = g * ratio;
            for sub in 0..ratio {
                if w < c_keep {
                    dst[w] = kv_of(gb + sub);
                    w += 1;
                }
            }
        }
        last_chain[s] = Some(chain);
    }
    for (s, chain) in last_chain.into_iter().enumerate() {
        let Some(chain) = chain else {
            continue;
        };
        for &r in &chain {
            let p = rpos[r];
            let sub = p % ratio;
            let base = s * raw_slot + sub * 2 * dim;
            raw[base..base + dim].copy_from_slice(&kv[r * dim..(r + 1) * dim]);
            raw[base + dim..base + 2 * dim].copy_from_slice(&kg[r * dim..(r + 1) * dim]);
            let g = p / ratio;
            if sub + 1 == ratio && g < max_groups {
                for k in 0..ratio {
                    let kb = s * raw_slot + k * 2 * dim;
                    kv_buf[k * dim..(k + 1) * dim].copy_from_slice(&raw[kb..kb + dim]);
                    kg_buf[k * dim..(k + 1) * dim].copy_from_slice(&raw[kb + dim..kb + 2 * dim]);
                }
                let dst = &mut grp_cache[s * grp_slot + g * dim..s * grp_slot + (g + 1) * dim];
                pool_group([&kv_buf, &kg_buf, ape, kn], gi, dim, g * ratio, dst);
            }
        }
    }
    Ok(Tensor::u32(vec![rows, c_keep], out))
}
