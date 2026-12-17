//! CPU wave packing, input tensor assembly, and segment pooling.

use tessera_bundle::family::encoder::Shape;
use tessera_engine::Tensor;

/// One text segment packed inside a CPU sequence slot.
pub(crate) struct PackedSeg {
    pub(crate) orig: usize,
    pub(crate) slot: usize,
    pub(crate) offset: usize,
    pub(crate) len: usize,
}

/// One bin-packed ragged launch wave for CPU `batched` graphs.
pub(crate) struct PackedWave {
    pub(crate) slots: usize,
    pub(crate) slot_len: usize,
    pub(crate) segs: Vec<PackedSeg>,
}

/// Concurrent CPU wave count from host parallelism.
fn cpu_wave_workers() -> usize {
    std::thread::available_parallelism().map_or(1, std::num::NonZero::get)
}

/// Rounds wave length to a small bucket for plan reuse.
fn round_wave_len(len: usize, cap: usize) -> usize {
    let step = if len <= 256 { 64 } else { 128 };
    len.next_multiple_of(step).min(cap).max(len)
}

/// Packs one candidate wave across `n_slots` using least-loaded placement.
fn pack_one_wave(ids: &[Vec<u32>], remaining: &[usize], n_slots: usize, cap: usize) -> PackedWave {
    let mut used = vec![0usize; n_slots];
    let mut segs = Vec::new();
    for &orig in remaining {
        let len = ids[orig].len();
        let mut best: Option<(usize, usize)> = None;
        for (s, &u) in used.iter().enumerate() {
            if u + len <= cap && best.is_none_or(|(_, bu)| u < bu) {
                best = Some((s, u));
            }
        }
        if let Some((slot, offset)) = best {
            segs.push(PackedSeg {
                orig,
                slot,
                offset,
                len,
            });
            used[slot] += len;
        }
    }
    let slots = used.iter().filter(|&&u| u > 0).count().max(1);
    let slot_len = used.iter().copied().max().unwrap_or(1).max(1);
    PackedWave {
        slots,
        slot_len,
        segs,
    }
}

/// Bin-packs variable-length texts into minimal-padding CPU waves.
pub(crate) fn pack_waves(ids: &[Vec<u32>], shape: Shape) -> Vec<PackedWave> {
    let mut remaining: Vec<usize> = (0..ids.len()).collect();
    remaining.sort_by(|&a, &b| ids[b].len().cmp(&ids[a].len()).then(a.cmp(&b)));
    let mut waves = Vec::new();
    while !remaining.is_empty() {
        let longest = ids[remaining[0]].len();
        let max_slots = shape.seqs.min(remaining.len()).max(1);
        let mut best_wave: Option<(f64, PackedWave)> = None;
        for n_slots in 1..=max_slots {
            let cap = (shape.rows / n_slots).min(shape.max_tokens);
            if longest > cap {
                continue;
            }
            let wave = pack_one_wave(ids, &remaining, n_slots, cap);
            if wave.segs.is_empty() {
                continue;
            }
            let real_toks: usize = wave.segs.iter().map(|s| s.len).sum();
            let padded_toks = wave.slots * wave.slot_len;
            let key_cost = 0.0015 * (padded_toks * wave.slot_len) as f64;
            let score = real_toks as f64 / (512.0 + padded_toks as f64 + key_cost);
            if best_wave.as_ref().is_none_or(|(bs, _)| score > *bs) {
                best_wave = Some((score, wave));
            }
        }
        let (_, wave) = best_wave.unwrap_or_else(|| {
            let orig = remaining[0];
            let len = ids[orig].len();
            (
                0.0,
                PackedWave {
                    slots: 1,
                    slot_len: len,
                    segs: vec![PackedSeg {
                        orig,
                        slot: 0,
                        offset: 0,
                        len,
                    }],
                },
            )
        });
        let mut taken = vec![false; ids.len()];
        for seg in &wave.segs {
            taken[seg.orig] = true;
        }
        remaining.retain(|&idx| !taken[idx]);
        waves.push(wave);
    }
    waves
}

/// Bin-packs texts into L2-resident waves for concurrent CPU execution.
pub(crate) fn pack_cpu_waves(ids: &[Vec<u32>], shape: Shape) -> Vec<PackedWave> {
    let workers = cpu_wave_workers();
    if workers <= 1 {
        return pack_waves(ids, shape);
    }
    let max_cap = shape.max_tokens.min(shape.rows).max(1);
    let total_tokens: usize = ids.iter().map(Vec::len).sum();
    let target_rows = (total_tokens / workers).clamp(128, 384).min(max_cap);
    let mut order: Vec<usize> = (0..ids.len()).collect();
    order.sort_by(|&a, &b| ids[b].len().cmp(&ids[a].len()).then(a.cmp(&b)));
    let mut open: Vec<(usize, usize, Vec<PackedSeg>)> = Vec::new();
    for orig in order {
        let len = ids[orig].len();
        let mut fit: Option<usize> = None;
        for (wi, &(cap, used, _)) in open.iter().enumerate() {
            if used + len <= cap
                && fit.is_none_or(|best| (cap - used) < (open[best].0 - open[best].1))
            {
                fit = Some(wi);
            }
        }
        if let Some(wi) = fit {
            let offset = open[wi].1;
            open[wi].2.push(PackedSeg {
                orig,
                slot: 0,
                offset,
                len,
            });
            open[wi].1 += len;
        } else {
            let cap = round_wave_len(len.max(target_rows), max_cap);
            open.push((
                cap,
                len,
                vec![PackedSeg {
                    orig,
                    slot: 0,
                    offset: 0,
                    len,
                }],
            ));
        }
    }
    let mut waves: Vec<PackedWave> = open
        .into_iter()
        .map(|(_, used, segs)| PackedWave {
            slots: 1,
            slot_len: round_wave_len(used, max_cap),
            segs,
        })
        .collect();
    waves.sort_by_key(|a| std::cmp::Reverse(a.slot_len));
    waves
}

/// Builds `(tokens, positions, lists)` input tensors for one packed wave.
pub(crate) fn wave_inputs(ids: &[Vec<u32>], wave: &PackedWave) -> Vec<Tensor> {
    let (n, len) = (wave.slots, wave.slot_len);
    let mut tokens = vec![0u32; n * len];
    let mut positions = vec![0u32; n * len];
    let mut lists = vec![len as u32; n * len * len];
    for seg in &wave.segs {
        let base = seg.slot * len + seg.offset;
        tokens[base..base + seg.len].copy_from_slice(&ids[seg.orig]);
        for t in 0..seg.len {
            positions[base + t] = t as u32;
        }
        let mut row_keys = vec![len as u32; len];
        for (j, slot) in row_keys.iter_mut().enumerate().take(seg.len) {
            *slot = (seg.offset + j) as u32;
        }
        for t in 0..seg.len {
            let row_at = (base + t) * len;
            lists[row_at..row_at + len].copy_from_slice(&row_keys);
        }
    }
    let shape = vec![n, len];
    vec![
        Tensor::u32(shape.clone(), tokens),
        Tensor::u32(shape, positions),
        Tensor::u32(vec![n, len, len], lists),
    ]
}

/// Mean-pools each segment of `wave` from `floats` into `out`.
pub(crate) fn pool_wave(wave: &PackedWave, floats: &[f32], out: &mut [Vec<f32>]) {
    let (n, len) = (wave.slots, wave.slot_len);
    let hidden = floats.len() / (n * len);
    for seg in &wave.segs {
        let mut sum = vec![0.0f32; hidden];
        let slot_base = seg.slot * len * hidden;
        for t in 0..seg.len {
            let row_at = slot_base + (seg.offset + t) * hidden;
            for (s, &v) in sum.iter_mut().zip(&floats[row_at..row_at + hidden]) {
                *s += v;
            }
        }
        let inv = 1.0 / seg.len as f32;
        for s in &mut sum {
            *s *= inv;
        }
        out[seg.orig] = sum;
    }
}

/// Texts that share a launch: shortest first, or equal unpadded.
pub(crate) fn groups(ids: &[Vec<u32>], padded: bool, shape: Shape) -> Vec<Vec<usize>> {
    let mut order: Vec<usize> = (0..ids.len()).collect();
    order.sort_by_key(|&i| ids[i].len());
    let mut out: Vec<Vec<usize>> = Vec::new();
    for i in order {
        let len = ids[i].len();
        let joins = out.last().is_some_and(|g| {
            let fits = match padded {
                true => (g.len() + 1) * len <= shape.rows,
                false => ids[g[0]].len() == len,
            };
            g.len() < shape.seqs && fits
        });
        match out.last_mut() {
            Some(g) if joins => g.push(i),
            _ => out.push(vec![i]),
        }
    }
    out
}

/// Each text's vector from a launch's output.
pub(crate) fn pool(floats: &[f32], lens: &[usize], len: usize, padded: bool) -> Vec<Vec<f32>> {
    let per = floats.len() / lens.len();
    if !padded {
        return floats.chunks(per).map(<[f32]>::to_vec).collect();
    }
    let mut out = Vec::with_capacity(lens.len());
    for (&own, block) in lens.iter().zip(floats.chunks(per)) {
        // The mean of its own rows, as the plain graph.
        let mut sum = vec![0.0f32; per / len];
        for row in block.chunks(per / len).take(own) {
            sum.iter_mut().zip(row).for_each(|(s, v)| *s += v);
        }
        out.push(sum.iter().map(|s| s / own as f32).collect());
    }
    out
}
