//! Adaptive draft-vocabulary prefix sizing for shared unembed heads.

/// Minimum prefix width covering frequent English, code, and math tokens.
const VOCAB_FLOOR: usize = 65_536;

/// Alignment step for widening the draft vocabulary prefix.
const VOCAB_STEP: usize = 16_384;

/// Block-cyclic stripe width in rows per rank per cycle.
pub const CYCLIC_STRIPE: usize = 256;

/// Checked cycle width for nonzero block-cyclic geometry.
fn cyclic_cycle(ranks: usize, stripe: usize) -> Option<usize> {
    (ranks > 0 && stripe > 0)
        .then(|| ranks.checked_mul(stripe))
        .flatten()
}

/// Maps `global_id` to `(rank, local_id)` under block-cyclic sharding.
pub fn cyclic_owner(global_id: usize, ranks: usize, stripe: usize) -> Option<(usize, usize)> {
    cyclic_cycle(ranks, stripe)?;
    let block = global_id / stripe;
    let rank = block % ranks;
    let local = (block / ranks)
        .checked_mul(stripe)?
        .checked_add(global_id % stripe)?;
    Some((rank, local))
}

/// Maps `(rank, local_id)` back to its global vocabulary id.
pub fn cyclic_global(rank: usize, local_id: usize, ranks: usize, stripe: usize) -> Option<usize> {
    if rank >= ranks {
        return None;
    }
    cyclic_cycle(ranks, stripe)?;
    let block = (local_id / stripe).checked_mul(ranks)?.checked_add(rank)?;
    block.checked_mul(stripe)?.checked_add(local_id % stripe)
}

/// Number of rows owned by `rank` in `0..vocab`.
pub fn cyclic_rank_rows(vocab: usize, rank: usize, ranks: usize, stripe: usize) -> usize {
    let Some(cycle) = (rank < ranks && vocab > 0)
        .then(|| cyclic_cycle(ranks, stripe))
        .flatten()
    else {
        return 0;
    };
    let full = (vocab / cycle) * stripe;
    let rem = vocab % cycle;
    full + rem.saturating_sub(rank * stripe).min(stripe)
}

/// Extracts `rank`'s block-cyclic slice from a draft-to-target table.
pub fn cyclic_d2t_shard(d2t: &[u32], rank: usize, ranks: usize, stripe: usize) -> Vec<u32> {
    let Some(cycle) = (rank < ranks && !d2t.is_empty())
        .then(|| cyclic_cycle(ranks, stripe))
        .flatten()
    else {
        return Vec::new();
    };
    let rows = cyclic_rank_rows(d2t.len(), rank, ranks, stripe);
    let mut out = Vec::with_capacity(rows);
    let mut base = rank * stripe;
    while base < d2t.len() {
        let end = base.saturating_add(stripe).min(d2t.len());
        out.extend_from_slice(&d2t[base..end]);
        let Some(next) = base.checked_add(cycle) else {
            break;
        };
        base = next;
    }
    out
}

/// Rounds `max_id` up to an aligned draft-vocab prefix bucket.
pub(crate) fn draft_vocab_bucket(max_id: usize, full: usize) -> usize {
    if full <= VOCAB_FLOOR {
        return full;
    }
    ((max_id + 1).max(VOCAB_FLOOR).div_ceil(VOCAB_STEP) * VOCAB_STEP).min(full)
}

/// Seeds draft-vocab width from prompt token p90.
pub(crate) fn initial_draft_vocab(tokens: &[u32], full: usize) -> usize {
    if full <= VOCAB_FLOOR {
        return full;
    }
    let special_floor = full.saturating_sub(512);
    let mut reg: Vec<usize> = tokens
        .iter()
        .map(|&t| t as usize)
        .filter(|&id| id < special_floor)
        .collect();
    if reg.is_empty() {
        return draft_vocab_bucket(0, full);
    }
    reg.sort_unstable();
    let p90 = reg[(reg.len() * 90 / 100).min(reg.len() - 1)];
    draft_vocab_bucket(p90, full)
}

/// Widens the draft vocab prefix on sustained OOB tokens.
#[derive(Clone, Copy, Debug, Default)]
pub struct DraftVocabState {
    pub(crate) width: usize,
    pub(crate) full: usize,
    oob_score: u8,
    oob_max: usize,
}

impl DraftVocabState {
    /// Initializes prefix tracking for `tokens` up to `full` vocab width.
    pub fn new(tokens: &[u32], full: Option<usize>) -> Self {
        let Some(full) = full else {
            return Self::default();
        };
        Self {
            width: initial_draft_vocab(tokens, full),
            full,
            oob_score: 0,
            oob_max: 0,
        }
    }

    /// Current active draft-vocab prefix width, if bounded.
    pub fn limit(&self) -> Option<usize> {
        (self.width > 0).then_some(self.width)
    }

    /// Active prefix row count owned by `rank` under cyclic sharding.
    pub fn rank_limit(&self, rank: usize, ranks: usize) -> Option<usize> {
        if rank >= ranks {
            return None;
        }
        cyclic_cycle(ranks, CYCLIC_STRIPE)?;
        self.limit()
            .map(|w| cyclic_rank_rows(w, rank, ranks, CYCLIC_STRIPE))
    }

    /// Updates prefix width after committing `committed` target tokens.
    pub fn observe(&mut self, committed: &[u32]) {
        if self.width == 0 || self.width >= self.full {
            return;
        }
        let special_floor = self.full.saturating_sub(512);
        for &tok in committed {
            let id = tok as usize;
            if id >= self.width {
                if id < special_floor {
                    self.oob_score = self.oob_score.saturating_add(5);
                    self.oob_max = self.oob_max.max(id);
                } else {
                    self.oob_score = self.oob_score.saturating_add(4);
                    self.oob_max = self.full;
                }
                if self.oob_score >= 12 {
                    self.width = draft_vocab_bucket(self.oob_max, self.full).max(self.width);
                    self.oob_score = 0;
                    self.oob_max = 0;
                    if self.width >= self.full {
                        return;
                    }
                }
            } else {
                self.oob_score = self.oob_score.saturating_sub(1);
            }
        }
    }
}
