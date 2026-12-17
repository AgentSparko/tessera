//! Guided verify plans and the sampler draws that walk them.

use super::Sampler;
use crate::guide::Rules;
use crate::{Allowed, TokenLogprob};

/// Planned verify block with per-row forced flags and rules.
#[derive(Clone, Debug)]
pub struct WalkPlan {
    pub tokens: Vec<u32>,
    pub forced: Vec<bool>,
    pub rules: Vec<Rules>,
}

impl WalkPlan {
    /// Plan with zero tokens and one rule for anchor.
    pub fn empty(first: Rules) -> Self {
        Self::fixed(Vec::new(), first)
    }

    /// Plan for a pure forced queue followed by `next`.
    pub fn fixed(queue: Vec<u32>, next: Rules) -> Self {
        let n = queue.len();
        let mut rules = vec![(Allowed::Any, Vec::new()); n];
        rules.push(next);
        Self {
            tokens: queue,
            forced: vec![true; n],
            rules,
        }
    }

    /// Plan for an unguided draft slice `tokens`.
    pub fn unguided(tokens: Vec<u32>) -> Self {
        let n = tokens.len();
        Self {
            tokens,
            forced: vec![false; n],
            rules: vec![(Allowed::Any, Vec::new()); n + 1],
        }
    }

    /// Whether the plan holds at least one speculative draft.
    pub fn has_spec(&self) -> bool {
        self.forced.iter().any(|&f| !f)
    }

    /// Count of speculative drafts in the plan.
    pub fn spec_count(&self) -> usize {
        self.forced.iter().filter(|&&f| !f).count()
    }

    /// Count of accepted speculative drafts within `accepted`.
    pub fn spec_accepted(&self, accepted: usize) -> usize {
        self.forced[..accepted].iter().filter(|&&f| !f).count()
    }

    /// Non-forced pick row indices from `off`, with matching rules.
    pub fn pick_rows(&self, off: usize) -> (Vec<u32>, Vec<Rules>) {
        let n = self.tokens.len();
        let mut rows = Vec::with_capacity(n + 1);
        let mut rules = Vec::with_capacity(n + 1);
        for r in 0..=n {
            if r == n || !self.forced[r] {
                rows.push((off + r) as u32);
                rules.push(self.rules[r].clone());
            }
        }
        (rows, rules)
    }

    /// Expands sparse `picked` ids back into full verify ids.
    pub fn expand_ids(&self, picked: &[u32]) -> Vec<u32> {
        let n = self.tokens.len();
        let mut out = Vec::with_capacity(n + 1);
        let mut at = 0usize;
        for r in 0..=n {
            if r < n && self.forced[r] {
                out.push(self.tokens[r]);
            } else {
                out.push(picked[at]);
                at += 1;
            }
        }
        out
    }

    /// Overrides forced positions in `post` with planned forced tokens.
    pub fn apply_forced(&self, post: &mut [u32]) {
        for (i, &is_forced) in self.forced.iter().enumerate() {
            if is_forced {
                post[i] = self.tokens[i];
            }
        }
    }
}

impl Sampler {
    fn narrow_then_ban(
        &self,
        ahead: Option<(crate::ThinkLimit, crate::Thought)>,
        allowed: Option<&Allowed>,
        stop: &[u32],
        min_left: usize,
        words: Option<usize>,
    ) -> Option<Allowed> {
        let think = ahead.and_then(|(l, t)| l.narrow(t, allowed, words, &self.stop));
        let hold = min_left > 0 && !stop.is_empty();
        match (think, hold) {
            (Some(a), true) => Some(a.ban(stop, words)),
            (Some(a), false) => Some(a),
            (None, true) => Some(allowed.unwrap_or(&Allowed::Any).ban(stop, words)),
            (None, false) => allowed.cloned(),
        }
    }

    /// Draws one token with think limit applied before `min_tokens` ban.
    pub fn draw_lp_held(
        &mut self,
        logits: &mut [f32],
        allowed: Option<&Allowed>,
        edits: &[crate::Edit],
        hold: (&[u32], usize),
        top_n: Option<usize>,
    ) -> (u32, Option<TokenLogprob>) {
        let words = Some(logits.len().div_ceil(32));
        let limited = self.narrow_then_ban(self.think, allowed, hold.0, hold.1, words);
        let weights = self.weights(logits, limited.as_ref(), edits);
        let id = self.draw_next(&weights);
        (id, top_n.map(|top| TokenLogprob::scored(logits, id, top)))
    }

    /// Verifies `plan` against sparse `picked_logits` for non-forced rows.
    pub fn verify_plan_lps(
        &mut self,
        plan: &WalkPlan,
        fixed: usize,
        hold: (&[u32], usize),
        picked_logits: &mut [f32],
        vocab: usize,
        top_n: Option<usize>,
    ) -> (usize, u32, Vec<Option<TokenLogprob>>) {
        let n = plan.tokens.len();
        let words = Some(vocab.div_ceil(32));
        let mut lps = Vec::new();
        let mut ahead = self.think;
        let mut phase = self.think_phase;
        let mut at = 0usize;
        let mut drawn = 0u64;
        for i in 0..=n {
            if i < n && plan.forced[i] {
                if i >= fixed {
                    if let Some((l, t)) = &mut ahead {
                        *t = l.after(*t, plan.tokens[i]);
                    }
                    if let Some((p, state)) = &mut phase {
                        *state = p.after(*state, plan.tokens[i]);
                    }
                }
                continue;
            }
            let row = &mut picked_logits[at * vocab..(at + 1) * vocab];
            at += 1;
            let (allowed, edits) = (&plan.rules[i].0, plan.rules[i].1.as_slice());
            let left = hold.1.saturating_sub(i.saturating_sub(fixed));
            let limited = self.narrow_then_ban(ahead, Some(allowed), hold.0, left, words);
            let temp = self.cfg.temp_for(phase.is_some_and(|(_, s)| s.inside));
            let weights = self.weights_with_temp(temp, row, limited.as_ref(), edits);
            let id = match self.gumbel {
                Some((seed, base)) => weights.draw_gumbel(seed, base + drawn),
                None => weights.draw(self.unit()),
            };
            drawn += 1;
            if let Some(top) = top_n {
                lps.push(Some(TokenLogprob::scored(&row[..vocab], id, top)));
            }
            if i < n && id == plan.tokens[i] {
                if let Some((l, t)) = &mut ahead {
                    *t = l.after(*t, id);
                }
                if let Some((p, state)) = &mut phase {
                    *state = p.after(*state, id);
                }
                continue;
            }
            if let Some((seed, base)) = self.gumbel {
                self.gumbel = Some((seed, base + drawn));
            }
            return (i, id, lps);
        }
        unreachable!("verify loop returns at i == n")
    }
}
