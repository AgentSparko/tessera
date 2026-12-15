//! Blackwell `sm_121a` conditional `WHILE` supergraph and 8B EOS-bit-31 AR.

use crate::math::Rng;

/// Bit 31 holds EOS stop consensus in 8B AR.
pub(crate) const EOS_STOP_BIT: u64 = 1u64 << 31;
/// Lower 31 bits hold inverted token id.
pub(crate) const ID_MASK: u64 = 0x7fff_ffff;
/// High word beating every finite or infinite logit.
pub(crate) const STOP_HI: u64 = 0xffff_ffffu64 << 32;

/// Order-preserving IEEE-754 F32 to `u32` bijection.
#[inline]
pub(crate) fn float_to_ord(z: f32) -> u32 {
    if z.is_nan() || z == f32::NEG_INFINITY {
        return 0;
    }
    let b = z.to_bits();
    let mask = if (b >> 31) != 0 {
        0xffff_ffffu32
    } else {
        0x8000_0000u32
    };
    b ^ mask
}

/// Inverse of `float_to_ord` for non-zero ordered codes.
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

/// Packs `(logit, id, stop_flag)` into 8B `u64 MAX` key.
#[inline]
pub fn pack_eos_key(logit: f32, id: u32, stop_flag: bool) -> u64 {
    debug_assert!((id as u64) <= ID_MASK);
    let inv_id = (!u64::from(id)) & ID_MASK;
    if stop_flag {
        // Sentinel high word ensures ANY-rank stop wins `u64 MAX` unconditionally.
        STOP_HI | EOS_STOP_BIT | inv_id
    } else {
        (u64::from(float_to_ord(logit)) << 32) | inv_id
    }
}

/// Unpacks `(logit, id, stop_flag)` from an 8-byte `u64 MAX` key.
#[inline]
pub fn unpack_eos_key(key: u64) -> (f32, u32, bool) {
    let stop = (key & EOS_STOP_BIT) != 0;
    let id = ((!key) & ID_MASK) as u32;
    let logit = if stop {
        f32::INFINITY
    } else {
        ord_to_float((key >> 32) as u32)
    };
    (logit, id, stop)
}

/// Simulates 4-rank `AllReduce(MAX)` over 8-byte keys.
#[inline]
pub(crate) fn allreduce_max(keys: [u64; 4]) -> u64 {
    keys[0].max(keys[1]).max(keys[2]).max(keys[3])
}

/// Device-resident control block for Blackwell `CU_GRAPH_COND_TYPE_WHILE`.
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

    /// Evaluates one GPU supergraph step and returns conditional handle value.
    pub fn step(&mut self, accepted: u32, bonus_id: u32, host_cancel: bool) -> u32 {
        self.emitted = self.emitted.saturating_add(accepted + 1);
        self.iter += 1;
        let hit_eos = bonus_id == self.eos_id;
        let hit_limit = self.emitted >= self.max_tokens;
        self.stop_flag = hit_eos || hit_limit || host_cancel;
        u32::from(!self.stop_flag && self.iter < self.max_iters)
    }
}

/// Audits 4-rank associative 8B argmax and EOS-bit-31 stop consensus.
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
                // Deliberately include exact ties across ranks.
                let z = if j == 0 && t % 5 == 0 {
                    4.25f32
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
        let (got_z, got_id, got_stop) = unpack_eos_key(reduced);
        if inject_stop {
            if !got_stop {
                stop_errors += 1;
            }
        } else if got_stop || got_id != global_best_id || got_z.to_bits() != global_best_z.to_bits()
        {
            argmax_errors += 1;
        }
    }

    (argmax_errors, stop_errors)
}
