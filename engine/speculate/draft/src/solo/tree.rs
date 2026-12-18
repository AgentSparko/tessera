//! Tree-mask verify round for the solo loop.

use std::time::Instant;
use tessera_engine_hooks::sample::Sampler;
use tessera_engine_hooks::{Error, Hooks, Pick, Request, TapsBuf, TokenLogprob, VerifyOut};
use tessera_speculate_core::follow::span;
use tessera_speculate_tree::{SpecTree, verify_greedy, verify_sampled};

/// Output of one tree-mask verification and KV compaction round.
pub(super) struct TreeRound {
    pub(super) posterior: Vec<u32>,
    pub(super) spec_n: usize,
    pub(super) spec_acc: usize,
    pub(super) bonus: u32,
    pub(super) step_lps: Vec<Option<TokenLogprob>>,
    pub(super) taps: Option<TapsBuf>,
    pub(super) verify_ms: f64,
}

/// Runs tree-mask verification, exact selection, and snapshot KV compaction.
pub(super) fn verify_tree_round(
    target: &mut dyn Hooks,
    tree: &SpecTree,
    start: usize,
    sampling: bool,
    request: &Request,
    sampler: &mut Sampler,
    need_taps: bool,
) -> Result<TreeRound, Error> {
    let n = tree.len();
    let mut rows = Vec::with_capacity(n);
    span(&mut rows, 0, start, tree.tokens().iter().copied());
    let rope: Vec<u32> = tree
        .depths()
        .iter()
        .map(|&d| (start + usize::from(d)) as u32)
        .collect();
    let picks = vec![if sampling { Pick::Host } else { Pick::Top }; n];
    let t0 = Instant::now();
    let (vout, raw_taps) =
        target.step_tree_verify(&rows, &rope, &tree.meta_u32(start as u32), &picks)?;
    let (tv, step_lps) = if sampling {
        let VerifyOut::Logits(mut logits, vocab) = vout else {
            return Err(Error::Scores);
        };
        let sv = verify_sampled(tree, &mut logits, vocab, sampler, &[], 0, request.logprobs)
            .map_err(|_| Error::Rows)?;
        (sv.verify, sv.logprobs)
    } else {
        let VerifyOut::Ids(ids) = vout else {
            return Err(Error::Scores);
        };
        (
            verify_greedy(tree, &ids, 0).map_err(|_| Error::Rows)?,
            Vec::new(),
        )
    };
    tessera_speculate_core::follow::agree_tree_verify(
        target,
        tv.bonus,
        &tv.accepted_indices,
        &tv.accepted_tokens,
    )?;
    let moves = tree
        .compact_moves(&tv.accepted_indices, start)
        .map_err(|_| Error::Rows)?;
    // Gather accepted taps before commit or compact_kv replans device slots.
    let taps = if need_taps {
        let tap_w = target.tap_width().ok_or(Error::Taps)?;
        let sel = raw_taps.select_rows(target.runner(), &tv.accepted_indices, tap_w);
        Some(tessera_speculate_core::follow::sync_adopt(target, sel)?)
    } else {
        None
    };
    let mut keep = vec![false; n];
    for &idx in &tv.accepted_indices {
        keep[idx] = true;
    }
    target.commit_rows(&keep)?;
    if !moves.is_empty() {
        let src: Vec<u32> = moves.iter().map(|&(s, _)| s as u32).collect();
        let dst: Vec<u32> = moves.iter().map(|&(_, d)| d as u32).collect();
        target.compact_kv(&vec![0u32; moves.len()], &src, &dst)?;
    }
    let (spec_n, spec_acc, bonus) = (tree.max_depth(), tv.accepted_tokens.len(), tv.bonus);
    let posterior = tv.accepted_tokens.into_iter().chain([bonus]).collect();
    Ok(TreeRound {
        posterior,
        spec_n,
        spec_acc,
        bonus,
        step_lps,
        taps,
        verify_ms: t0.elapsed().as_secs_f64() * 1e3,
    })
}
