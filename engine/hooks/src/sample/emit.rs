//! Token commit to a request sink.

use super::take;
use crate::{Event, Reason, Request, Sink, TokenLogprob};

/// Emits tokens with `lps`. Returns stop reason and delivered count.
pub fn commit_tokens(
    request: &Request,
    emitted: &mut usize,
    cancelled: &mut bool,
    sink: &mut Option<Sink>,
    tokens: &[u32],
    lps: &[Option<TokenLogprob>],
    (start, max_ctx): (usize, usize),
) -> (Option<Reason>, usize) {
    let (mut done, mut sent) = (None, 0);
    for (i, &tok) in tokens.iter().enumerate() {
        let lp = lps.get(i).and_then(Clone::clone);
        done = emit_token(request, emitted, (cancelled, sink), &mut sent, tok, lp);
        if done.is_some() {
            break;
        }
    }
    if done.is_none() && start >= max_ctx {
        done = Some(Reason::Context);
    }
    send_done(done, *cancelled, sink);
    (done, sent)
}

/// Emits one token without `Event::Done`. Adds delivered tokens to `sent`.
#[inline]
pub fn emit_token(
    request: &Request,
    emitted: &mut usize,
    (cancelled, sink): (&mut bool, &mut Option<Sink>),
    sent: &mut usize,
    id: u32,
    lp: Option<TokenLogprob>,
) -> Option<Reason> {
    take(request, emitted, id, || {
        if *cancelled {
            return true;
        }
        let Some(cb) = sink else {
            *sent += 1;
            return true;
        };
        tessera_engine_settings::metrics::MADE.add(1);
        let lp_ok = lp.is_none_or(|e| cb(Event::Logprob(e)));
        *sent += usize::from(lp_ok);
        if !(lp_ok && cb(Event::Token(id))) {
            *cancelled = true;
            let _ = cb(Event::Done(Reason::Stop));
        }
        true
    })
}

/// Sends `Event::Done(reason)` when a sink is set and not cancelled.
pub fn send_done(done: Option<Reason>, cancelled: bool, sink: &mut Option<Sink>) {
    if let Some(reason) = done
        && !cancelled
        && let Some(cb) = sink
    {
        let _ = cb(Event::Done(reason));
    }
}

/// Default F32 host logits budget per prompt-logprobs chunk in MiB.
pub const DEFAULT_PROMPT_LP_MIB: usize = 192;

/// Row cap keeping F32 prompt logits within `mib` MiB.
pub fn prompt_lp_chunk(vocab: usize, max_chunk: usize, mib: usize) -> usize {
    let row_bytes = vocab.max(1).saturating_mul(4);
    let budget = mib.max(1).saturating_mul(1 << 20);
    (budget / row_bytes).clamp(1, max_chunk.max(1))
}

/// Chunk bounds and pick indices for one prompt-logprobs step.
#[derive(Clone, Copy)]
pub struct PromptLpPlan {
    pub is_last: bool,
    pub need_gen: bool,
    pub score_n: usize,
    pub skip: usize,
    pub pick_n: usize,
}

impl PromptLpPlan {
    /// Plans row picks for `[pos0..pos0 + len)` given `sent` already emitted.
    pub fn of(pos0: usize, len: usize, prompt_len: usize, max_tokens: usize, sent: usize) -> Self {
        let is_last = pos0 + len >= prompt_len;
        let need_gen = is_last && max_tokens > 0;
        let score_n = if is_last { len.saturating_sub(1) } else { len };
        let skip = sent.saturating_sub(pos0).min(score_n);
        let pick_n = if need_gen { len } else { score_n };
        Self {
            is_last,
            need_gen,
            score_n,
            skip,
            pick_n,
        }
    }

    /// Relative row indices whose logits are needed this chunk.
    pub fn picks(&self) -> Vec<u32> {
        let mut p: Vec<u32> = (self.skip as u32..self.score_n as u32).collect();
        if self.need_gen {
            p.push((self.pick_n - 1) as u32);
        }
        p
    }

    /// Count of newly scored prompt rows in `picks()`.
    pub fn scored(&self) -> usize {
        self.score_n - self.skip
    }
}

/// Scores prompt target tokens and emits them to `sink`.
pub fn emit_prompt_lps(
    targets: &[u32],
    logits: &[f32],
    vocab: usize,
    top_n: usize,
    sink: &mut Option<Sink>,
) -> bool {
    let Some(cb) = sink.as_mut() else {
        return true;
    };
    if targets.is_empty() {
        return true;
    }
    let scored: Vec<TokenLogprob> = TokenLogprob::score_rows(targets, logits, vocab, top_n)
        .into_iter()
        .flatten()
        .collect();
    cb(Event::PromptLogprobs(scored))
}

/// Returns `(chosen_logprob, top_n_desc)` via stable log-softmax.
pub fn top_logprobs(logits: &[f32], id: u32, top_n: usize) -> (f32, Vec<(u32, f32)>) {
    let top_n = top_n.min(logits.len());
    let mut max = f32::NEG_INFINITY;
    let mut best: Vec<(u32, f32)> = Vec::with_capacity(top_n);
    for (idx, &v) in logits.iter().enumerate() {
        if !v.is_finite() {
            continue;
        }
        if v > max {
            max = v;
        }
        if top_n > 0 && (best.len() < top_n || v > best.last().unwrap().1) {
            let pos = best.partition_point(|&(_, bv)| bv >= v);
            if pos < top_n {
                best.insert(pos, (idx as u32, v));
                if best.len() > top_n {
                    best.pop();
                }
            }
        }
    }
    if !max.is_finite() {
        return (0.0, Vec::new());
    }
    let sum_exp: f64 = logits
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .map(|v| (f64::from(v) - f64::from(max)).exp())
        .sum();
    let log_sum = sum_exp.ln();
    let lp = |v: f32| ((f64::from(v) - f64::from(max)) - log_sum) as f32;
    let chosen = logits
        .get(id as usize)
        .copied()
        .filter(|v| v.is_finite())
        .map_or(f32::NEG_INFINITY, lp);
    let top = best.into_iter().map(|(tid, v)| (tid, lp(v))).collect();
    (chosen, top)
}
