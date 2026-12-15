//! Blackwell `sm_121a` collective-synced `WHILE` supergraph and 8B EOS-bit-31 AR.

use crate::math::Rng;

/// Bit 31 holds EOS/cancel stop consensus in 8B AR.
pub(crate) const EOS_STOP_BIT: u64 = 1u64 << 31;
/// Lower 31 bits hold inverted token id (`id < 2^31`).
pub(crate) const ID_MASK: u64 = 0x7fff_ffff;
/// High word beating every finite or infinite non-stop logit.
pub(crate) const STOP_HI: u64 = 0xffff_ffffu64 << 32;

/// Decoded result of an 8-byte `AllReduce(MAX)` key.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum EosReduced {
    /// Exact global argmax winner `(logit, id)`.
    Token { logit: f32, id: u32 },
    /// Collective stop consensus with sentinel payload discarded.
    Stop,
}

/// Order-preserving non-NaN F32 map (`-0.0` equals `+0.0`, `NaN` -> `0`).
#[inline]
pub(crate) fn float_to_ord(z: f32) -> u32 {
    if z.is_nan() || z == f32::NEG_INFINITY {
        return 0;
    }
    // Canonicalize `-0.0` to `+0.0` for smallest-ID tie-breaking.
    let z = if z == 0.0 { 0.0f32 } else { z };
    let b = z.to_bits();
    let mask = if (b >> 31) != 0 {
        0xffff_ffffu32
    } else {
        0x8000_0000u32
    };
    b ^ mask
}

/// Inverse of `float_to_ord` for ordered codes (`0` decodes to `-inf`).
#[inline]
pub(crate) fn ord_to_float(ord: u32) -> f32 {
    if ord == 0 {
        return f32::NEG_INFINITY;
    }
    let mask = if (ord >> 31) != 0 {
        0x8000_0000u32
    } else {
        0xffff_ffffu32
    };
    f32::from_bits(ord ^ mask)
}

/// Packs `(logit, id, stop)` into 8B `u64 MAX` key.
#[inline]
pub fn pack_eos_key(logit: f32, id: u32, stop_flag: bool) -> u64 {
    assert!(
        u64::from(id) <= ID_MASK,
        "token id {id} exceeds 31-bit EOS key range (< 2^31)"
    );
    let inv_id = (!u64::from(id)) & ID_MASK;
    if stop_flag {
        // Sentinel beats every non-stop key and discards payload.
        STOP_HI | EOS_STOP_BIT | inv_id
    } else {
        (u64::from(float_to_ord(logit)) << 32) | inv_id
    }
}

/// Unpacks an 8-byte `AllReduce(MAX)` key, structurally discarding stop sentinel payloads.
#[inline]
pub fn unpack_eos_key(key: u64) -> EosReduced {
    if (key & EOS_STOP_BIT) != 0 {
        return EosReduced::Stop;
    }
    let id = ((!key) & ID_MASK) as u32;
    let logit = ord_to_float((key >> 32) as u32);
    EosReduced::Token { logit, id }
}

/// Simulates 4-rank `AllReduce(MAX)` over 8-byte keys.
#[inline]
pub fn allreduce_max(keys: [u64; 4]) -> u64 {
    keys[0].max(keys[1]).max(keys[2]).max(keys[3])
}

/// Output of one lockstep collective-synced `WHILE` iteration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WhileStepOutcome {
    /// Valid tokens emitted, clipped to EOS and `max_tokens`.
    pub emitted_tokens: Vec<u32>,
    /// Collective conditional handle (`1` continue, `0` exit).
    pub keep_going: u32,
}

/// Device-resident control block for collective-synced Blackwell `CU_GRAPH_COND_TYPE_WHILE`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WhileCtrl {
    pub iter: u32,
    pub max_iters: u32,
    pub emitted: u32,
    pub max_tokens: u32,
    pub eos_id: u32,
    pub stop_flag: bool,
}

impl WhileCtrl {
    /// Initializes one burst of up to `max_iters` steps.
    pub fn new(max_iters: u32, max_tokens: u32, eos_id: u32) -> Self {
        Self {
            iter: 0,
            max_iters,
            emitted: 0,
            max_tokens,
            eos_id,
            stop_flag: false,
        }
    }

    /// Evaluates one post-AR step from collective inputs only.
    pub fn step_collective(
        &mut self,
        reduced_key: u64,
        accepted_drafts: &[u32],
    ) -> WhileStepOutcome {
        let reduced = unpack_eos_key(reduced_key);
        let remaining = self.max_tokens.saturating_sub(self.emitted) as usize;
        let mut emitted_tokens = Vec::with_capacity(accepted_drafts.len() + 1);
        let mut hit_stop = matches!(reduced, EosReduced::Stop);

        // Scan prefix for EOS and clip to remaining capacity.
        let mut prefix_stopped = false;
        for &tok in accepted_drafts {
            if emitted_tokens.len() >= remaining {
                hit_stop = true;
                prefix_stopped = true;
                break;
            }
            emitted_tokens.push(tok);
            if tok == self.eos_id {
                hit_stop = true;
                prefix_stopped = true;
                break;
            }
        }

        // Emit bonus token only without prefix EOS, capacity, or cancel.
        if !prefix_stopped && let EosReduced::Token { id, .. } = reduced {
            if emitted_tokens.len() < remaining {
                emitted_tokens.push(id);
                if id == self.eos_id {
                    hit_stop = true;
                }
            } else {
                hit_stop = true;
            }
        }

        self.emitted = self.emitted.saturating_add(emitted_tokens.len() as u32);
        self.iter = self.iter.saturating_add(1);
        if self.emitted >= self.max_tokens {
            hit_stop = true;
        }
        self.stop_flag = self.stop_flag || hit_stop;
        let keep_going = u32::from(!self.stop_flag && self.iter < self.max_iters);
        WhileStepOutcome {
            emitted_tokens,
            keep_going,
        }
    }
}

/// Summary of 4-rank collective-synced `WHILE` lockstep deadlock audit.
#[derive(Clone, Copy, Debug)]
pub struct MultiRankWhileAudit {
    pub bursts: usize,
    pub total_steps: usize,
    pub rank_divergence_deadlocks: usize,
    pub token_mismatches: usize,
    pub cancel_stops: usize,
    pub prefix_eos_stops: usize,
    pub capacity_clips: usize,
}

/// Audits 4-rank 8B argmax and EOS-bit-31 stop consensus.
pub fn audit_eos_ar(seed: u64, trials: usize, vocab_per_rank: usize) -> (usize, usize) {
    let mut rng = Rng::new(seed);
    let mut argmax_errors = 0usize;
    let mut stop_errors = 0usize;

    for t in 0..trials {
        let inject_stop = t % 7 == 0;
        let stop_rank = t % 4;
        let mut keys = [0u64; 4];
        let mut global_best_z = f32::NEG_INFINITY;
        let mut global_best_id = u32::MAX;

        for (r, slot) in keys.iter_mut().enumerate() {
            let mut local_z = f32::NEG_INFINITY;
            let mut local_id = 0u32;
            for j in 0..vocab_per_rank {
                let id = (r * vocab_per_rank + j) as u32;
                let z = if j == 0 && t % 5 == 0 {
                    4.25f32
                } else if j == 1 && t % 11 == 0 {
                    // Test `-0.0` on lower rank vs `+0.0` on higher rank.
                    if r == 0 { -0.0f32 } else { 0.0f32 }
                } else if t % 11 == 0 {
                    -10.0f32
                } else {
                    rng.normal() * 5.0
                };
                if z > local_z || (z == local_z && id < local_id) {
                    local_z = z;
                    local_id = id;
                }
                if z > global_best_z || (z == global_best_z && id < global_best_id) {
                    global_best_z = z;
                    global_best_id = id;
                }
            }
            let stop = inject_stop && r == stop_rank;
            *slot = pack_eos_key(local_z, local_id, stop);
        }

        let reduced = allreduce_max(keys);
        match (inject_stop, unpack_eos_key(reduced)) {
            (true, EosReduced::Stop) => {}
            (true, EosReduced::Token { .. }) => stop_errors += 1,
            (false, EosReduced::Stop) => argmax_errors += 1,
            (false, EosReduced::Token { logit, id }) => {
                let want_z = if global_best_z == 0.0 {
                    0.0f32
                } else {
                    global_best_z
                };
                if id != global_best_id || logit.to_bits() != want_z.to_bits() {
                    argmax_errors += 1;
                }
            }
        }
    }

    (argmax_errors, stop_errors)
}

/// Audits 4-rank collective-synced `WHILE` bursts for lockstep exit.
pub fn audit_multirank_while(seed: u64, bursts: usize) -> MultiRankWhileAudit {
    let mut rng = Rng::new(seed);
    let eos_id = 2u32;
    let mut total_steps = 0usize;
    let mut rank_divergence_deadlocks = 0usize;
    let mut token_mismatches = 0usize;
    let mut cancel_stops = 0usize;
    let mut prefix_eos_stops = 0usize;
    let mut capacity_clips = 0usize;

    for b in 0..bursts {
        let max_iters = (rng.index(10) + 1) as u32;
        let max_tokens = (rng.index(18) + 1) as u32;
        let mut ctrls = [WhileCtrl::new(max_iters, max_tokens, eos_id); 4];
        let mut streams: [Vec<u32>; 4] = std::array::from_fn(|_| Vec::new());

        loop {
            total_steps += 1;
            // Replicated accepted drafts across all 4 TP ranks.
            let acc_len = rng.index(5);
            let mut drafts = Vec::with_capacity(acc_len);
            let mut has_prefix_eos = false;
            for _ in 0..acc_len {
                let tok = if rng.index(12) == 0 {
                    has_prefix_eos = true;
                    eos_id
                } else {
                    (rng.index(500) + 10) as u32
                };
                drafts.push(tok);
            }

            // Rank-local host cancel packed before `AllReduce(MAX)`.
            let inject_cancel = rng.index(9) == 0;
            let cancel_rank = if b % 2 == 0 { 0 } else { rng.index(4) };
            let mut keys = [0u64; 4];
            for (r, slot) in keys.iter_mut().enumerate() {
                let local_z = rng.normal() * 4.0;
                let local_id = if rng.index(16) == 0 {
                    eos_id
                } else {
                    (r * 1024 + rng.index(1000) + 10) as u32
                };
                let rank_cancel = inject_cancel && r == cancel_rank;
                *slot = pack_eos_key(local_z, local_id, rank_cancel);
            }
            let reduced = allreduce_max(keys);

            let prev_emitted = ctrls[0].emitted;
            let outcomes: [WhileStepOutcome; 4] =
                std::array::from_fn(|r| ctrls[r].step_collective(reduced, &drafts));

            let kg0 = outcomes[0].keep_going;
            for r in 1..4 {
                if outcomes[r].keep_going != kg0 {
                    rank_divergence_deadlocks += 1;
                }
                if outcomes[r].emitted_tokens != outcomes[0].emitted_tokens {
                    token_mismatches += 1;
                }
            }
            for r in 0..4 {
                streams[r].extend_from_slice(&outcomes[r].emitted_tokens);
            }

            if inject_cancel {
                cancel_stops += 1;
            }
            if has_prefix_eos && outcomes[0].emitted_tokens.contains(&eos_id) {
                prefix_eos_stops += 1;
            }
            if (prev_emitted as usize) + drafts.len() + 1 > max_tokens as usize
                && ctrls[0].emitted == max_tokens
            {
                capacity_clips += 1;
            }

            // Verify invariants on emitted stream.
            if streams[0].len() > max_tokens as usize {
                token_mismatches += 1;
            }
            if let Some(eos_pos) = streams[0].iter().position(|&t| t == eos_id)
                && eos_pos + 1 != streams[0].len()
            {
                token_mismatches += 1;
            }

            if kg0 == 0 {
                break;
            }
        }
    }

    MultiRankWhileAudit {
        bursts,
        total_steps,
        rank_divergence_deadlocks,
        token_mismatches,
        cancel_stops,
        prefix_eos_stops,
        capacity_clips,
    }
}
