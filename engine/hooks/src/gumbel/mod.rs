//! Permutation-invariant Philox4x32 Gumbel-Max coupled speculative sampling.

#[cfg(test)]
mod gumbel_test;

use crate::sample::{
    PhaseState, Sampler, Sampling, ThinkPhase, Weights, argmax, filter_top, fixed, fixed_scale,
    weight,
};

impl Weights {
    /// Kept `(id, fixed_weight)` pairs in id order.
    pub fn fixed_weights(&self) -> impl Iterator<Item = (u32, u64)> + '_ {
        self.cands.iter().map(|&(id, w)| (id, fixed(w, self.scale)))
    }
}

const PHILOX_M0: u32 = 0xD251_1F53;
const PHILOX_M1: u32 = 0xCD9E_8D57;
const PHILOX_W0: u32 = 0x9E37_79B9;
const PHILOX_W1: u32 = 0xBB67_AE85;

/// Deterministic 10-round Philox4x32 counter-based PRNG block.
fn philox4x32(mut ctr: [u32; 4], mut key: [u32; 2]) -> [u32; 4] {
    for _ in 0..10 {
        let p0 = u64::from(PHILOX_M0) * u64::from(ctr[0]);
        let p1 = u64::from(PHILOX_M1) * u64::from(ctr[2]);
        ctr = [
            ((p1 >> 32) as u32) ^ ctr[1] ^ key[0],
            p1 as u32,
            ((p0 >> 32) as u32) ^ ctr[3] ^ key[1],
            p0 as u32,
        ];
        key[0] = key[0].wrapping_add(PHILOX_W0);
        key[1] = key[1].wrapping_add(PHILOX_W1);
    }
    ctr
}

/// Converts 52-bit integer `bits` to open-interval uniform in `(0, 1)`.
fn bits_to_uniform(bits: u64) -> f64 {
    ((bits & ((1u64 << 52) - 1)) as f64 + 0.5) * (1.0 / ((1u64 << 52) as f64))
}

/// Stateless open-interval uniform in `(0, 1)` for `(seed, pos, id)`.
pub fn uniform(seed: u64, pos: u64, id: u32) -> f64 {
    let ctr = [id, pos as u32, (pos >> 32) as u32, 0];
    let key = [seed as u32, (seed >> 32) as u32];
    let out = philox4x32(ctr, key);
    bits_to_uniform((u64::from(out[0]) << 20) ^ (u64::from(out[1]) >> 12))
}

/// Exact i.i.d. `Gumbel(0, 1)` variate for `(seed, pos, id)`.
pub fn noise(seed: u64, pos: u64, id: u32) -> f64 {
    -(-uniform(seed, pos, id).ln()).ln()
}

/// Shared coupling key synchronizing drafter and target Gumbel draws.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GumbelKey {
    pub sampling: Sampling,
    pub think_phase: Option<(ThinkPhase, PhaseState)>,
    pub seed: u64,
    pub pos: u64,
    /// Optional cap on drafter proposal temperature (`T_draft = min(T_target, cap)`).
    pub draft_temp_cap: Option<f32>,
}

impl GumbelKey {
    /// Target temperature for the given `inside` think phase.
    pub fn temp_for(&self, inside: bool) -> f32 {
        self.sampling.temp_for(inside)
    }

    /// Active target temperature at the start of this draft.
    pub fn active_temp(&self) -> f32 {
        self.temp_for(self.think_phase.is_some_and(|(_, s)| s.inside))
    }

    /// Proposal temperature for the given `inside` think phase, applying `draft_temp_cap`.
    pub fn draft_temp_for(&self, inside: bool) -> f32 {
        self.sampling.draft_temp_for(inside, self.draft_temp_cap)
    }

    /// Active proposal temperature at the start of this draft.
    pub fn active_draft_temp(&self) -> f32 {
        self.draft_temp_for(self.think_phase.is_some_and(|(_, s)| s.inside))
    }
}

/// Exact Gumbel-Max draw over filtered `(id, weight)` candidates.
pub(crate) fn draw_cands(cands: &[(u32, f32)], scale: f32, seed: u64, pos: u64) -> u32 {
    if cands.is_empty() {
        return 0;
    }
    if cands.len() == 1 {
        return cands[0].0;
    }
    let mut best_id = cands[0].0;
    let mut best_score = f64::NEG_INFINITY;
    let mut found = false;
    for &(id, w) in cands {
        let q = fixed(w, scale);
        if q == 0 {
            continue;
        }
        let score = (q as f64).ln() + noise(seed, pos, id);
        if !found || score > best_score || (score == best_score && id < best_id) {
            best_score = score;
            best_id = id;
            found = true;
        }
    }
    best_id
}

/// Decoded draft token ids with optional log-probabilities.
pub type DraftRow = (Vec<u32>, Option<Vec<f32>>);

/// Decodes batched DFlash logits with optional token and confidence slots.
pub fn decode_logits(
    logits: &[f32],
    tokens: Option<&[u32]>,
    probs: Option<&[f32]>,
    (n, markov): (usize, bool),
    keys: &[Option<GumbelKey>],
) -> Option<Vec<DraftRow>> {
    decode_logits_mapped(logits, tokens, probs, (n, markov), keys, None)
}

/// Decodes batched DFlash logits with optional `d2t` remapping.
pub fn decode_logits_mapped(
    logits: &[f32],
    tokens: Option<&[u32]>,
    probs: Option<&[f32]>,
    (n, markov): (usize, bool),
    keys: &[Option<GumbelKey>],
    d2t: Option<&[u32]>,
) -> Option<Vec<DraftRow>> {
    let stride = keys.len().checked_mul(n)?;
    if stride == 0 || logits.is_empty() || !logits.len().is_multiple_of(stride) {
        return None;
    }
    if tokens.is_some_and(|t| t.len() < stride) || probs.is_some_and(|p| p.len() < stride) {
        return None;
    }
    let vocab = logits.len() / stride;
    if d2t.is_some_and(|m| m.len() != vocab) {
        return None;
    }
    let mut row = Vec::new();
    let mut out = Vec::with_capacity(keys.len());
    for (i, &gk) in keys.iter().enumerate() {
        let greedy = tokens.map(|t| &t[i * n..(i + 1) * n]);
        let ids = match (gk, greedy) {
            (None, Some(toks)) => d2t.map_or_else(
                || Some(toks.to_vec()),
                |m| toks.iter().map(|&id| m.get(id as usize).copied()).collect(),
            )?,
            _ => {
                let slice = &logits[i * n * vocab..(i + 1) * n * vocab];
                let stop = if markov { greedy } else { None };
                draw_logits(slice, vocab, n, gk, stop, d2t, &mut row)?
            }
        };
        let lp = conf_lps(probs, i, n).map(|mut v| {
            v.truncate(ids.len());
            v
        });
        out.push((ids, lp));
    }
    Some(out)
}

/// Decodes batched lattice candidates with optional Gumbel coupling.
pub fn decode_lattice(
    cands: &[u32],
    scores: &[f32],
    n: usize,
    k: usize,
    keys: &[Option<GumbelKey>],
) -> Vec<DraftRow> {
    keys.iter()
        .enumerate()
        .map(|(i, &gk)| {
            let c = &cands[i * n * k..(i + 1) * n * k];
            let s = &scores[i * n * k * k..(i + 1) * n * k * k];
            let (ids, lp) = walk_lattice(c, s, n, k, gk);
            (ids, Some(lp))
        })
        .collect()
}

/// Converts per-position confidence probabilities into log-probabilities.
pub fn conf_lps(probs: Option<&[f32]>, idx: usize, n: usize) -> Option<Vec<f32>> {
    probs.map(|p| {
        p[idx * n..(idx + 1) * n]
            .iter()
            .map(|&v| v.clamp(1e-6, 1.0).ln())
            .collect()
    })
}

/// Draws `n` coupled or greedy draft tokens from `logits`.
fn draw_logits(
    logits: &[f32],
    vocab: usize,
    n: usize,
    key: Option<GumbelKey>,
    markov_greedy: Option<&[u32]>,
    d2t: Option<&[u32]>,
    scratch: &mut Vec<f32>,
) -> Option<Vec<u32>> {
    let mut out = Vec::with_capacity(n);
    let map = |id: u32| d2t.map_or(Some(id), |m| m.get(id as usize).copied());
    match key {
        Some(k) => {
            let mut sampler = Sampler::new(k.sampling);
            sampler.think_phase = k.think_phase;
            for slot in 0..n {
                scratch.clear();
                scratch.extend_from_slice(&logits[slot * vocab..(slot + 1) * vocab]);
                let draft_temp = k.draft_temp_for(sampler.in_think());
                let weights = sampler.weights_with_temp(draft_temp, scratch, None, &[]);
                let weights = match d2t {
                    Some(m) => weights.remap(m),
                    None => weights,
                };
                let id = weights.draw_gumbel(k.seed, k.pos.wrapping_add(slot as u64));
                sampler.saw(&[id]);
                out.push(id);
                if let Some(g) = markov_greedy
                    && id != map(g[slot])?
                {
                    break;
                }
            }
        }
        None => {
            for s in 0..n {
                out.push(map(argmax(&logits[s * vocab..(s + 1) * vocab], None))?);
            }
        }
    }
    Some(out)
}

/// Maximizes expected draft length up to f64 rounding.
fn walk_lattice_dp(cands: &[u32], scores: &[f32], n: usize, k: usize) -> (Vec<u32>, Vec<f32>) {
    if n == 0 || k == 0 {
        return (Vec::new(), Vec::new());
    }
    let mut choice = vec![0usize; n * k];
    let mut chosen_lp = vec![f32::NAN; n * k];
    let mut next_v = vec![0.0f64; k];
    let mut cur_v = vec![0.0f64; k];
    for t in (0..n).rev() {
        let u_lim = if t == 0 { 1 } else { k };
        for u in 0..u_lim {
            let base = (t * k + u) * k;
            let row = &scores[base..base + k];
            let any_nan = row.iter().any(|v| v.is_nan());
            let mut argmax_c = 0usize;
            let mut max_v = f32::NEG_INFINITY;
            for (c, &v) in row.iter().enumerate() {
                if v > max_v {
                    max_v = v;
                    argmax_c = c;
                }
            }
            if !max_v.is_finite() || any_nan {
                choice[t * k + u] = argmax_c;
                chosen_lp[t * k + u] = f32::NAN;
                cur_v[u] = 0.0;
                continue;
            }
            let max_f = f64::from(max_v);
            let mut sum = 0.0f64;
            for &v in row {
                if v.is_finite() {
                    sum += (f64::from(v) - max_f).exp();
                }
            }
            if !(sum > 0.0 && sum.is_finite()) {
                choice[t * k + u] = argmax_c;
                chosen_lp[t * k + u] = f32::NAN;
                cur_v[u] = 0.0;
                continue;
            }
            let (inv_sum, log_sum) = (1.0 / sum, sum.ln());
            let mut best = argmax_c;
            let mut best_v = -1.0f64;
            for (c, &v) in row.iter().enumerate() {
                if !v.is_finite() {
                    continue;
                }
                let val = (f64::from(v) - max_f).exp() * inv_sum * (1.0 + next_v[c]);
                if val > best_v || (val == best_v && next_v[c] == next_v[best] && v > row[best]) {
                    best_v = val;
                    best = c;
                }
            }
            choice[t * k + u] = best;
            chosen_lp[t * k + u] = ((f64::from(row[best]) - max_f) - log_sum) as f32;
            cur_v[u] = best_v;
        }
        std::mem::swap(&mut next_v, &mut cur_v);
    }
    let (mut out, mut lp, mut pred) = (Vec::with_capacity(n), Vec::with_capacity(n), 0usize);
    for t in 0..n {
        let best = choice[t * k + pred];
        out.push(cands[t * k + best]);
        lp.push(chosen_lp[t * k + pred]);
        pred = best;
    }
    (out, lp)
}

/// Walks a candidate lattice via Bellman DP or Gumbel-Max coupling.
fn walk_lattice(
    cands: &[u32],
    scores: &[f32],
    n: usize,
    k: usize,
    key: Option<GumbelKey>,
) -> (Vec<u32>, Vec<f32>) {
    if key.is_none() {
        return walk_lattice_dp(cands, scores, n, k);
    }
    let mut out = Vec::with_capacity(n);
    let mut lp = Vec::with_capacity(n);
    let mut pred = 0usize;
    let mut phase = key.and_then(|k| k.think_phase);
    for slot in 0..n {
        let base = (slot * k + pred) * k;
        let row = &scores[base..base + k];
        let ids = &cands[slot * k..(slot + 1) * k];
        let mut best = 0usize;
        let mut max_v = f32::NEG_INFINITY;
        for (c, &v) in row.iter().enumerate() {
            if key.is_some() && !v.is_finite() {
                continue;
            }
            if v > max_v || (key.is_some() && v == max_v && ids[c] < ids[best]) {
                max_v = v;
                best = c;
            }
        }
        if let Some(gk) = key {
            if !max_v.is_finite() {
                break;
            }
            let temp = gk.draft_temp_for(phase.is_some_and(|(_, s)| s.inside));
            if temp > 0.0 {
                best = pick_lattice_slot(ids, row, max_v, gk, temp, slot);
            }
        }
        let any_nan = row.iter().any(|v| v.is_nan());
        let mut sum = 0.0f32;
        if max_v.is_finite() && !any_nan {
            for &v in row {
                if v.is_finite() {
                    sum += (v - max_v).exp();
                }
            }
        }
        let chosen = row[best];
        let logp = if sum > 0.0 && chosen.is_finite() && !any_nan {
            (chosen - max_v) - sum.ln()
        } else {
            f32::NAN
        };
        lp.push(logp);
        let id = ids[best];
        if let Some((p, state)) = &mut phase {
            *state = p.after(*state, id);
        }
        out.push(id);
        pred = best;
    }
    (out, lp)
}

/// Coupled Gumbel-Max pick among one lattice slot's candidates.
fn pick_lattice_slot(
    ids: &[u32],
    scores: &[f32],
    max_v: f32,
    key: GumbelKey,
    temp: f32,
    slot: usize,
) -> usize {
    let cfg = key.sampling;
    let mut floor = max_v - 20.0 * temp;
    if cfg.min_p > 0.0 {
        floor = floor.max(max_v + temp * cfg.min_p.ln());
    }
    // Rank and deduplicate by real token ID, keeping column index.
    let mut pairs: Vec<(u32, f32, usize)> = scores
        .iter()
        .enumerate()
        .filter(|&(_, &v)| v.is_finite() && (temp.is_infinite() || v >= floor))
        .map(|(c, &v)| (ids[c], v, c))
        .collect();
    if pairs.is_empty() {
        return 0;
    }
    pairs.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.total_cmp(&a.1)));
    pairs.dedup_by_key(|p| p.0);
    let mut kept: Vec<(u32, f32)> = pairs.iter().map(|&(tid, v, _)| (tid, v)).collect();
    if kept.len() > 1 {
        let scale = fixed_scale(kept.len());
        filter_top(&mut kept, cfg.top_k, cfg.top_p, |v| {
            fixed(weight(v, max_v, temp), scale)
        });
    }
    let scale = fixed_scale(kept.len().max(1));
    let pos = key.pos.wrapping_add(slot as u64);
    let w: Vec<(u32, f32)> = kept
        .iter()
        .map(|&(t, v)| (t, weight(v, max_v, temp)))
        .collect();
    let best_id = draw_cands(&w, scale, key.seed, pos);
    pairs.iter().find(|p| p.0 == best_id).map_or(0, |p| p.2)
}

use tessera_engine_comm as comm;

/// Maps local shard columns to global vocabulary token ids.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShardMap {
    /// Contiguous shard starting at `first`.
    Range(u32),
    /// Block-cyclic shard with `(rank, ranks, stripe)`.
    Cyclic { rank: u32, ranks: u32, stripe: u32 },
}

impl ShardMap {
    /// Global vocabulary id for local column `local`, checked for overflow.
    pub fn global_id(self, local: usize) -> Option<u32> {
        match self {
            Self::Range(first) => first.checked_add(u32::try_from(local).ok()?),
            Self::Cyclic {
                rank,
                ranks,
                stripe,
            } => {
                if ranks == 0 || stripe == 0 || rank >= ranks {
                    return None;
                }
                let l = u64::try_from(local).ok()?;
                let (r, rs, st) = (u64::from(rank), u64::from(ranks), u64::from(stripe));
                let block = (l / st).checked_mul(rs)?.checked_add(r)?;
                u32::try_from(block.checked_mul(st)?.checked_add(l % st)?).ok()
            }
        }
    }
}

/// Validates shard shape and id mapping, returning row width.
fn shard_width(logits: &[f32], rows: usize, map: ShardMap) -> Result<usize, comm::Error> {
    let err = |m: &str| comm::Error::Fit(m.into());
    if rows == 0 || logits.is_empty() || !logits.len().is_multiple_of(rows) {
        return Err(err("logits length must be a positive multiple of rows"));
    }
    let width = logits.len() / rows;
    if width == 0 || map.global_id(width - 1).is_none() {
        return Err(err("invalid shard id mapping or overflow"));
    }
    Ok(width)
}

/// Packs a shard's finite greedy argmax into one 8-byte key.
fn shard_argmax_key(logits: &[f32], map: ShardMap) -> u64 {
    let mut best = 0u64;
    for (i, &v) in logits.iter().enumerate() {
        if v.is_finite() {
            let id = map.global_id(i).expect("validated shard map");
            best = best.max(comm::pack_max_key(v, id));
        }
    }
    best
}

/// Packs a shard's centered `f64` Gumbel-Max winner into 16 bytes.
fn shard_gumbel_key(
    logits: &[f32],
    map: ShardMap,
    (max_v, sc): (f32, f32),
    (t, s, p): (f32, u64, u64),
) -> u128 {
    if !max_v.is_finite() {
        return 0;
    }
    let (floor, mut best) = (max_v - 20.0 * t, 0u128);
    for (i, &v) in logits.iter().enumerate() {
        if !v.is_finite() || v < floor {
            continue;
        }
        let q = fixed(weight(v, max_v, t), sc);
        if q == 0 {
            continue;
        }
        let id = map.global_id(i).expect("validated shard map");
        let score = (q as f64).ln() + noise(s, p, id);
        if score.is_finite() {
            best = best.max(comm::pack_max_f64(score, id));
        }
    }
    best
}

/// Packs per-row greedy shard winners for 8-byte `u64::max` reduction.
pub fn shard_max_keys(logits: &[f32], rows: usize, map: ShardMap) -> Result<Vec<u64>, comm::Error> {
    let w = shard_width(logits, rows, map)?;
    Ok((0..rows)
        .map(|r| shard_argmax_key(&logits[r * w..(r + 1) * w], map))
        .collect())
}

/// Packs per-row centered pure-temperature Gumbel winners into 16-byte keys.
pub fn shard_gumbel_keys(
    logits: &[f32],
    rows: usize,
    map: ShardMap,
    maxes: &[f32],
    tv: usize,
    (t, s, p): (f32, u64, u64),
) -> Result<Vec<u128>, comm::Error> {
    let w = shard_width(logits, rows, map)?;
    let oob = map.global_id(w - 1).is_none_or(|id| id as usize >= tv);
    if maxes.len() != rows || tv == 0 || oob || t <= 0.0 || t.is_nan() {
        return Err(comm::Error::Fit("bad gumbel args".into()));
    }
    let sc = fixed_scale(tv);
    let row = |r| {
        let g = (t, s, p.wrapping_add(r as u64));
        shard_gumbel_key(&logits[r * w..(r + 1) * w], map, (maxes[r], sc), g)
    };
    Ok((0..rows).map(row).collect())
}

/// Reduces per-rank 8-byte greedy keys into one global id.
pub fn reduce_max_id(keys: &[u64], fallback: u32) -> u32 {
    comm::unpack_max_id(keys.iter().copied().fold(0u64, u64::max), fallback)
}

/// Reduces per-rank 16-byte `f64` Gumbel keys into one id.
pub fn reduce_gumbel_id(keys: &[u128], fallback: u32) -> u32 {
    comm::unpack_max_f64(keys.iter().copied().fold(0u128, u128::max), fallback)
}

/// Exchanges shard winners across disjoint, exhaustive maps over `0..vocab`.
pub fn exchange_shard_pick<T: comm::Transport + ?Sized>(
    t: &mut T,
    logits: &[f32],
    rows: usize,
    map: ShardMap,
    gumbel: Option<(f32, u64, u64)>,
) -> Result<Vec<u32>, comm::Error> {
    let err = |m: &str| comm::Error::Fit(m.into());
    let local = shard_max_keys(logits, rows, map).and_then(|keys| {
        let cfg = match gumbel {
            Some((t, _, _)) if t.is_nan() => return Err(err("temperature must not be NaN")),
            Some((t, s, p)) if t > 0.0 => Some((t, s, p)),
            _ => None,
        };
        Ok((logits.len() / rows, keys, cfg))
    });
    let Ok((width, mine_max, gcfg)) = local else {
        t.exchange(&[])?;
        return Err(local.unwrap_err());
    };
    if let Some((temp, seed, pos)) = gcfg {
        let last = map.global_id(width - 1).expect("validated shard map");
        let mut buf = Vec::with_capacity(12 + mine_max.len() * 8);
        buf.extend_from_slice(&(width as u64).to_le_bytes());
        buf.extend_from_slice(&last.to_le_bytes());
        mine_max
            .iter()
            .for_each(|k| buf.extend_from_slice(&k.to_le_bytes()));
        let (parts, n) = (t.exchange(&buf)?, t.ranks() as usize);
        if parts.is_empty() || parts.len() != n || parts.iter().any(|p| p.len() != buf.len()) {
            return Err(err("gumbel max exchange length mismatch"));
        }
        let (mut tv, mut hi, mut dec) = (0usize, 0usize, Vec::with_capacity(n));
        let u64le = |b: &[u8]| u64::from_le_bytes(b.try_into().unwrap());
        for p in &parts {
            let w = usize::try_from(u64le(&p[..8])).map_err(|_| err("bad peer hdr"))?;
            let id = u32::from_le_bytes(p[8..12].try_into().unwrap()) as usize;
            tv = (w > 0)
                .then(|| tv.checked_add(w))
                .flatten()
                .ok_or_else(|| err("invalid peer shard width"))?;
            hi = hi.max(id);
            let ks = p[12..].as_chunks::<8>().0;
            dec.push(ks.iter().copied().map(u64::from_le_bytes).collect());
        }
        if hi >= tv {
            return Err(err("shard id out of global vocab"));
        }
        let uv = |k| comm::unpack_max_val(k).unwrap_or(f32::NEG_INFINITY);
        let maxes: Vec<f32> = comm::maxed(dec.iter().map(Vec::as_slice))
            .into_iter()
            .map(uv)
            .collect();
        let mine = shard_gumbel_keys(logits, rows, map, &maxes, tv, (temp, seed, pos))?;
        let best = comm::exchange_max_u128(t, &mine)?;
        return Ok(best.iter().map(|&k| comm::unpack_max_f64(k, 0)).collect());
    }
    let best = comm::exchange_max_u64(t, &mine_max)?;
    Ok(best.iter().map(|&k| comm::unpack_max_id(k, 0)).collect())
}
