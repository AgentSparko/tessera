//! Engine calls that speculative decoders make, and shared types.

use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use tessera_engine_comm::{Reader, Writer};
use tessera_graph::Role;
use tessera_lower::Slot;
use tessera_run::{Profile, Run};

pub mod bounded_compact;
mod bounded_io;
pub mod bounded_kv;
mod bounded_pool;
pub mod coalesce;
pub mod guide;
#[cfg(test)]
mod guide_test;
pub mod gumbel;
pub mod kept;
#[cfg(test)]
mod kept_test;
pub mod lanes;
mod live;
mod place;
pub mod ple;
#[cfg(test)]
mod ple_test;
pub mod recipe_key;
pub mod sample;
#[cfg(test)]
mod sample_test;
mod slot_snaps;
#[cfg(test)]
mod slot_snaps_test;
mod taps;
#[cfg(test)]
mod taps_test;
pub mod visual;

#[cfg(test)]
mod bounded_compact_test;
#[cfg(test)]
mod bounded_io_test;
#[cfg(test)]
mod bounded_kv_test;

pub use bounded_compact::{BoundedState, BoundedStats, add_frame_dim};
pub use bounded_io::{chunk_picks, global_kept_bytes};
pub use bounded_kv::{BoundedKvConfig, BoundedKvMode, BoundedKvPlan, apply_bounded_kv};
pub use coalesce::{
    CoalesceCfg, CoalesceCuts, CoalesceLeader, coalesce_len, pick_waiting, take_cut, trim_slot_rows,
};
pub use guide::{Allowed, Edit, Guide, Rules};
pub use gumbel::GumbelKey;
pub use kept::{EXACT_SPLIT_MIN_PROMPT, EXACT_TAIL_SPLIT, ExactAdopt, Kept, SnapTrack};
pub use lanes::Lanes;
pub use live::{Live, LiveMark};
pub use place::{Place, open_rank, resolve_activations, resolve_engine, stored_device};
pub use ple::{PleConfig, PleRowFormat, PleShard, PleStore, PleTable, TrellisScales};
pub use sample::{PhaseState, Sampler, ThinkLimit, ThinkPhase, Thought, TokenSeq};
pub use slot_snaps::{
    SlotSnaps, StateOp, check_launch_head, decode_head, decode_launch, decode_state_frame,
    encode_head, encode_launch, encode_state_frame, release_snaps, snap_need, state_ops_fit,
};
pub use taps::{Pick, TapsBuf, TapsIn, VerifyOut, VerifyRows, read_dev_cols, split_taps};
pub use visual::match_key;

/// One image placeholder span inside a prompt token sequence.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VisualSpan {
    /// Start token offset of this image in `Request::tokens`.
    pub pos: u32,
    /// Placeholder tokens covered by this image.
    pub len: u32,
    /// Starting row in `VisualPrompt::embeddings`.
    pub embed_off: u32,
    /// Merged spatial rows (`vit_h / 2`).
    pub grid_h: u32,
    /// Merged spatial columns (`vit_w / 2`).
    pub grid_w: u32,
    /// Tokens per row (`grid_w + 1` with newline, else `grid_w`).
    pub row_stride: u32,
}

/// Pre-encoded visual embeddings and 3D M-RoPE geometry for one request.
#[derive(Clone, Debug, Default)]
pub struct VisualPrompt {
    /// Flattened `[total_vis_tokens, hidden]` F32 visual embeddings.
    pub embeddings: Vec<f32>,
    pub hidden: usize,
    pub spans: Vec<VisualSpan>,
}

impl VisualPrompt {
    /// Token offset of the first visual span, or `0`.
    pub fn first_span_pos(&self) -> usize {
        self.spans.iter().map(|s| s.pos as usize).min().unwrap_or(0)
    }

    /// Visual embedding slice when `pos` lies in a span.
    pub fn embed_at(&self, pos: u32) -> Option<&[f32]> {
        for sp in &self.spans {
            if pos >= sp.pos && pos < sp.pos + sp.len {
                let row = (sp.embed_off + (pos - sp.pos)) as usize;
                let off = row * self.hidden;
                return self.embeddings.get(off..off + self.hidden);
            }
        }
        None
    }

    /// 3D M-RoPE `(t, h, w)` coordinates for position `pos`.
    pub fn mrope_at(&self, pos: u32) -> [u32; 3] {
        let mut delta: i64 = 0;
        for sp in &self.spans {
            let end = sp.pos + sp.len;
            if pos >= end {
                let advance = i64::from(sp.grid_h.max(sp.row_stride));
                delta += advance - i64::from(sp.len);
            } else if pos >= sp.pos {
                let k = pos - sp.pos;
                let r = k / sp.row_stride.max(1);
                let c = k % sp.row_stride.max(1);
                let start = (i64::from(sp.pos) + delta).max(0) as u32;
                return [start, start + r, start + c];
            } else {
                break;
            }
        }
        let rpos = (i64::from(pos) + delta).max(0) as u32;
        [rpos, rpos, rpos]
    }
}

/// Shared flag set when the caller cancels an answer.
#[derive(Clone, Debug, Default)]
pub struct Cancel(Arc<AtomicBool>);

impl Cancel {
    /// Marks this request cancelled.
    pub fn set(&self) {
        self.0.store(true, Ordering::Release);
    }

    /// Whether this request was cancelled.
    pub fn is_set(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
}

impl PartialEq for Cancel {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

/// Tokens to continue, and when to stop.
#[derive(Default, Serialize, Deserialize)]
pub struct Request {
    pub tokens: Vec<u32>,
    pub max_tokens: usize,
    /// Minimum tokens before stop ids end the answer.
    #[serde(default)]
    pub min_tokens: usize,
    /// Ids that end the answer, excluded from its text.
    pub stop: Vec<u32>,
    /// Rules on each token. Masks need a mask port.
    #[serde(skip)]
    pub guide: Option<Box<dyn Guide>>,
    /// Prompt rows to score. Any reads replace decoding.
    #[serde(default)]
    pub reads: Vec<Read>,
    /// Sampling parameters. Default is greedy argmax.
    #[serde(default)]
    pub sampling: sample::Sampling,
    /// Top alternative logprobs per generated token. `None` disables logprobs.
    #[serde(default)]
    pub logprobs: Option<usize>,
    /// Top alternative logprobs per prompt token. `None` disables prompt logprobs.
    #[serde(default)]
    pub prompt_logprobs: Option<usize>,
    /// Pre-encoded visual embeddings and M-RoPE spans.
    #[serde(skip)]
    pub visual: Option<VisualPrompt>,
    /// A cap on tokens inside think blocks.
    #[serde(default)]
    pub think: Option<ThinkLimit>,
    /// Think block phase markers for phase-aware sampling.
    #[serde(default)]
    pub think_phase: Option<ThinkPhase>,
    /// Set when the caller no longer wants this answer.
    #[serde(skip)]
    pub cancel: Option<Cancel>,
}

/// Chunks `n` prompt tokens within `chunk`, holding non-greedy finals.
pub fn prefill_len(n: usize, pos: usize, chunk: usize, greedy: bool) -> usize {
    let mut len = (n - pos).min(chunk);
    if !greedy && pos + len == n && len > 1 {
        len = n - 1 - pos;
    }
    len
}

/// Effective tail split for `n` prompt tokens from `start_pos`.
pub fn prompt_tail_split(n: usize, start_pos: usize, tail_split: usize) -> usize {
    if n >= EXACT_SPLIT_MIN_PROMPT && n.saturating_sub(start_pos) < EXACT_SPLIT_MIN_PROMPT {
        0
    } else {
        tail_split
    }
}

/// Cuts chunk `len` at the stateful split before prompt end.
pub fn split_len(n: usize, pos0: usize, len: usize, tail_split: usize) -> usize {
    let off = if n >= EXACT_SPLIT_MIN_PROMPT {
        tail_split
    } else {
        usize::from(n >= 2)
    };
    let target = n.saturating_sub(off);
    if tail_split > 0 && n >= 2 && pos0 < target && pos0 + len > target {
        target - pos0
    } else {
        len
    }
}

/// Emits a prefix-reuse event when `skip` rows were kept.
pub fn notify_kept(sink: &mut Option<Sink>, skip: usize) {
    if skip > 0
        && let Some(cb) = sink
    {
        tessera_engine_settings::metrics::PROMPT_CACHED.add(skip as u64);
        let _ = cb(Event::Kept(skip));
    }
}

/// Validates and appends `request` to `waiting`, or finishes at once.
pub fn queue_request(
    waiting: &mut std::collections::VecDeque<(Request, Sink)>,
    max_ctx: usize,
    request: Request,
    mut sink: Sink,
) {
    if request.is_cancelled() {
        return;
    }
    if request.tokens.is_empty() || request.tokens.len() > max_ctx {
        sink(Event::Done(Reason::Context));
        return;
    }
    if request.max_tokens == 0 && request.prompt_logprobs.is_none() {
        sink(Event::Done(Reason::Length));
        return;
    }
    waiting.push_back((request, sink));
}

/// Removes items matching `slots` and returns them.
pub fn retire_from<T>(items: &mut Vec<T>, slots: &[u32], slot_of: impl Fn(&T) -> u32) -> Vec<T> {
    items
        .extract_if(.., |t| slots.contains(&slot_of(t)))
        .collect()
}

/// Removes items marked true in `finished` and returns them.
pub fn retire_finished<T>(items: &mut Vec<T>, finished: &[bool]) -> Vec<T> {
    let mut orig = 0;
    items
        .extract_if(.., |_| {
            orig += 1;
            finished[orig - 1]
        })
        .collect()
}

fn encode_seq(out: &mut Vec<u32>, seq: TokenSeq) {
    out.push(u32::from(seq.len));
    out.extend_from_slice(seq.as_slice());
}

fn decode_seq(s: &[u32]) -> Option<(TokenSeq, &[u32])> {
    let (&len, rest) = s.split_first()?;
    let n = usize::try_from(len).ok()?;
    let (ids, tail) = rest.split_at_checked(n)?;
    Some((TokenSeq::from_slice(ids)?, tail))
}

impl Request {
    /// Whether the caller cancelled this request.
    pub fn is_cancelled(&self) -> bool {
        self.cancel.as_ref().is_some_and(Cancel::is_set)
    }

    /// True when fast argmax without logits satisfies the request.
    pub fn fast_greedy(&self) -> bool {
        self.sampling.greedy()
            && self.logprobs.is_none()
            && self.prompt_logprobs.is_none()
            && self.think.is_none()
    }

    /// True when the request carries a guide or stop hold.
    pub fn is_guided(&self) -> bool {
        self.guide.is_some() || (self.min_tokens > 0 && !self.stop.is_empty())
    }

    /// Writes the fields follower ranks decode with.
    pub fn encode(&self, w: &mut Writer) {
        let mut think = Vec::new();
        if let Some(t) = self.think {
            encode_seq(&mut think, t.open);
            encode_seq(&mut think, t.close);
            think.extend_from_slice(&[t.budget, u32::from(t.inside)]);
        }
        let mut think_phase = Vec::new();
        if let Some(p) = self.think_phase {
            encode_seq(&mut think_phase, p.open);
            encode_seq(&mut think_phase, p.close);
            think_phase.push(u32::from(p.inside));
        }
        w.u32(self.max_tokens as u32)
            .u32(self.min_tokens as u32)
            .u32s(&self.tokens)
            .u32s(&self.stop)
            .u32s(&think)
            .u32s(&think_phase);
        // Logprobs choose the verify path, so followers need them.
        let logprobs = self.logprobs.map_or_else(Vec::new, |n| vec![n as u32]);
        w.u32s(&logprobs);
        let prompt_lp = self
            .prompt_logprobs
            .map_or_else(Vec::new, |n| vec![n as u32]);
        w.u32s(&prompt_lp);
        self.sampling.encode(w);
    }

    /// A request that `encode` wrote.
    pub fn decode(r: &mut Reader) -> Option<Self> {
        let (max_tokens, min_tokens) = (r.u32()? as usize, r.u32()? as usize);
        let (tokens, stop) = (r.u32s()?, r.u32s()?);
        let raw_think = r.u32s()?;
        let think = if raw_think.is_empty() {
            None
        } else {
            let (open, rest) = decode_seq(&raw_think)?;
            let (close, rest) = decode_seq(rest)?;
            let &[budget, inside] = rest else {
                return None;
            };
            Some(ThinkLimit {
                open,
                close,
                budget,
                inside: inside != 0,
            })
        };
        let raw_phase = r.u32s()?;
        let think_phase = if raw_phase.is_empty() {
            None
        } else {
            let (open, rest) = decode_seq(&raw_phase)?;
            let (close, rest) = decode_seq(rest)?;
            let &[inside] = rest else {
                return None;
            };
            Some(ThinkPhase {
                open,
                close,
                inside: inside != 0,
            })
        };
        let logprobs = match r.u32s()?[..] {
            [] => None,
            [n] => Some(n as usize),
            _ => return None,
        };
        let prompt_logprobs = match r.u32s()?[..] {
            [] => None,
            [n] => Some(n as usize),
            _ => return None,
        };
        Some(Self {
            max_tokens,
            min_tokens,
            tokens,
            stop,
            think,
            think_phase,
            logprobs,
            prompt_logprobs,
            sampling: sample::Sampling::decode(r)?,
            ..Self::default()
        })
    }
}

/// The logits after prompt row `row`, over `ids`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Read {
    pub row: u32,
    pub ids: Vec<u32>,
}

/// Why an answer ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Reason {
    Stop,
    Length,
    /// The context filled before a stop.
    Context,
    /// The guide failed. Other answers go on.
    Guide,
}

/// Log-probability data for one generated token.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TokenLogprob {
    pub token: u32,
    pub logprob: f32,
    pub top: Vec<(u32, f32)>,
}

/// One decoded token, or the end.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Event {
    /// Prompt rows that kept rows cover. Sent before any token.
    Kept(usize),
    /// Log-probabilities for the next taken token.
    Logprob(TokenLogprob),
    /// Prompt token log-probabilities in order from position 1.
    PromptLogprobs(Vec<TokenLogprob>),
    /// Draft and accepted counts for one verify step.
    Spec {
        drafted: usize,
        accepted: usize,
    },
    Token(u32),
    /// Each read's logits, in the request's order.
    Scores(Vec<Vec<f32>>),
    Done(Reason),
}

/// Takes each event. `false` ends the answer early.
pub type Sink = Box<dyn FnMut(Event) -> bool + Send>;

/// A failure while planning, loading or running.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Lower(#[from] tessera_lower::Error),
    #[error(transparent)]
    Run(#[from] tessera_run::Error),
    #[error("interpreter: {0}")]
    Interp(#[from] tessera_interp::Error),
    #[error("the rows do not fit the engine")]
    Rows,
    #[error("a row's slot or position is out of range")]
    RowPlace,
    #[error("an input has no axis for a bounded dimension")]
    InputAxis,
    #[error(transparent)]
    Graph(#[from] tessera_graph::VerifyError),
    #[error("the masks do not fit the graph's mask port")]
    Mask,
    #[error("kept rows: {0}")]
    Kept(#[from] tessera_kv::Error),
    #[error("kv store: {0}")]
    Store(std::io::Error),
    #[error("the graph has no entry that scores these ids")]
    Scores,
    #[error("a bucketed dimension sits inside a larger axis")]
    BucketAxis,
    #[error("the graph has no tap output")]
    Taps,
    #[error("entry {entry} has an input the engine does not fill: {role:?}")]
    Port { entry: usize, role: Role },
    #[error("the graph has no step entry without candidates")]
    Full,
    #[error("ple store: {0}")]
    Ple(#[from] std::io::Error),
    #[error("drafts rewind slot state that the graph cannot restore")]
    Stateful,
    #[error("guides need a single-rank speculative loop")]
    Guided,
    #[error("a rank message does not decode")]
    Wire,
    #[error("live sequence: {0}")]
    Live(&'static str),
}

/// A token at a position, in a slot's sequence.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Row {
    pub slot: u32,
    pub token: u32,
    pub position: u32,
}

/// Inputs a launch feeds before its picks.
pub enum Head {
    /// The full entry. Per-pick mask words, or None for all.
    Full(Option<Vec<u32>>),
    /// The sparse entry, with `k` candidate ids per pick.
    Sparse(Vec<u32>, usize),
    /// Full entry: masks, and `k` edits per pick.
    Edited(Vec<u32>, Vec<u32>, usize),
}

/// Rounds a causal context length up to a power-of-two bucket.
pub fn context_bucket(needed: usize, cap: usize) -> u64 {
    let floor = if cap >= 2048 { 2048 } else { 256 };
    needed.max(floor).next_power_of_two().min(cap) as u64
}

/// Rounds a launch row count up to compact buckets.
pub fn row_bucket(n: usize) -> usize {
    if n <= 9 {
        n.max(1)
    } else if n <= 16 {
        n.div_ceil(4) * 4
    } else if n <= 64 {
        n.div_ceil(8) * 8
    } else if n <= 256 {
        n.div_ceil(32) * 32
    } else if n <= tessera_engine_settings::FAST_MAX_ROWS {
        n.div_ceil(256) * 256
    } else {
        let p = n.next_power_of_two();
        let mid = p - (p >> 2);
        if n <= mid { mid } else { p }
    }
}

/// Coarse row buckets for 1-layer MTP launches.
pub fn mtp_row_bucket(m: usize) -> usize {
    if m <= 4 {
        m.max(1)
    } else {
        m.checked_next_power_of_two().unwrap_or(m)
    }
}

/// All `mtp_row_bucket` values up to `cap`.
pub fn mtp_buckets(cap: usize) -> Vec<usize> {
    let mut out = Vec::new();
    for n in 1..=4usize {
        if n <= cap {
            out.push(n);
        }
    }
    let mut p = 8usize;
    while p <= cap {
        out.push(p);
        let Some(next) = p.checked_mul(2) else {
            break;
        };
        p = next;
    }
    out
}

/// Callback fired with the device tap address once taps finish.
pub type TapCb<'a> = &'a mut dyn FnMut(u64) -> Result<(), Error>;

/// The engine calls that speculative decoders make.
pub trait Hooks {
    /// Maximum sequence length in tokens.
    fn context(&self) -> usize;
    /// Kept-row lanes the graph declares.
    fn slots(&self) -> usize;
    /// Mask words per pick, if the graph takes masks.
    fn words(&self) -> Option<usize>;
    /// Whether the device head takes `n` edits in one pick.
    fn edits_fit(&self, n: usize) -> bool;
    /// Whether slots carry state that a kept prefix cannot restore.
    fn stateful(&self) -> bool;
    /// Whether finished slots can adopt an exact tail in place.
    fn exact_tail_reusable(&self) -> bool {
        false
    }
    /// Max tokens past a boundary before sliding rings wrap.
    fn exact_tail_slack(&self) -> usize {
        usize::MAX
    }
    /// Saves (`save`) or restores `slot`'s `snap` recurrent kept state.
    fn copy_state(&mut self, _slot: u32, _snap: u32, _save: bool) -> Result<bool, Error> {
        Ok(false)
    }
    /// Restores `src_slot`'s `snap` recurrent kept state into `dst_slot`.
    fn restore_state(&mut self, dst_slot: u32, src_slot: u32, snap: u32) -> Result<bool, Error> {
        if dst_slot == src_slot {
            self.copy_state(dst_slot, snap, false)
        } else {
            Ok(false)
        }
    }
    /// Drops `slot`'s host-backed landmark snapshots but `keep`.
    fn clear_state_snaps(&mut self, _slot: u32, _keep: &[u32]) {}
    /// Whether host memory has room for `n` more state snapshots.
    fn snap_room(&self, _n: usize) -> bool {
        true
    }
    /// Seeds `slot`'s PLE token history after prefix adoption.
    fn seed_ple(&mut self, _slot: u32, _prefix: &[u32]) {}
    /// Floats per tapped row, if the full entry emits taps.
    fn tap_width(&self) -> Option<usize>;
    /// Floats per tapped row, if drafts may rewind slots.
    fn draft_taps(&self) -> Result<usize, Error>;
    /// Maximum vocabulary width for shared headless unembed, if any.
    fn draft_vocab_cap(&self) -> Option<usize> {
        None
    }
    /// Fills host `Role::Ple` embeddings for raw token ids, if present.
    fn fill_ple_tokens(
        &mut self,
        _tokens: &[u32],
        _filled: usize,
    ) -> Result<Option<tessera_interp::Tensor>, Error> {
        Ok(None)
    }
    /// Picks top-1 tokens and optional log-probs via shared unembed.
    fn pick_hidden_ext(
        &mut self,
        _h_addr: Option<u64>,
        _h_host: Option<&[f32]>,
        _rows: usize,
        _vocab: Option<usize>,
        _with_lp: bool,
    ) -> Result<(Vec<u32>, Option<Vec<f32>>), Error> {
        Err(Error::Taps)
    }
    /// Picks top-1 tokens from non-contiguous device hidden rows.
    fn pick_hidden_rows(
        &mut self,
        _addrs: &[u64],
        _vocab: Option<usize>,
        _with_lp: bool,
    ) -> Result<(Vec<u32>, Option<Vec<f32>>), Error> {
        Err(Error::Taps)
    }
    /// Routed `(experts, top_k)` for MoE targets, if any.
    fn moe_shape(&self) -> Option<(usize, usize)> {
        None
    }
    /// Reads a runtime knob from the active recipe.
    fn knob(&self, _kernel: &str, _name: &str) -> Option<usize> {
        None
    }
    /// Swaps runtime knobs without relowering plans.
    fn set_knobs(&mut self, _knobs: &tessera_lower::Knobs) {}
    /// This engine's rank, when launches cross ranks.
    fn rank(&self) -> Option<u32>;
    /// The page table, when kept rows are paged.
    fn lanes(&self) -> Option<&Lanes>;
    fn lanes_mut(&mut self) -> Option<&mut Lanes>;
    /// Minimum physical pages for dynamic paged KV resize.
    fn min_pool_pages(&self) -> usize {
        0
    }
    /// Maximum physical pages for dynamic paged KV resize.
    fn max_pool_pages(&self) -> usize {
        0
    }
    /// Resizes the physical paged KV pool, preserving live pages.
    fn resize_kv_pool(&mut self, _target_pages: usize) -> Result<usize, Error> {
        Ok(0)
    }
    /// The runner, to read device buffers.
    fn runner(&self) -> &dyn Run;
    /// Copies `bytes` from device address `src` into `dst`.
    fn copy_from(&mut self, dst: Slot, offset: usize, src: u64, bytes: usize) -> Result<(), Error>;
    /// A full head with each pick's mask and edits.
    fn edited(&self, allowed: &[&Allowed], edits: &[&[Edit]]) -> Result<Head, Error>;
    /// Starts or flushes dynamic profiling.
    fn settle(&mut self) -> Result<(), Error>;
    /// Sends `mine` to the other ranks. Returns rank 0's bytes.
    fn told(&mut self, mine: &[u8]) -> Result<Option<Vec<u8>>, Error>;
    /// Sets or clears visual embeddings for `slot` across ranks.
    fn set_slot_visual(&mut self, _slot: u32, _visual: Option<VisualPrompt>) {}
    /// Sets visual embeddings for `slot` on this rank only.
    fn set_slot_visual_local(&mut self, _slot: u32, _visual: Option<VisualPrompt>) {}
    /// Takes visual embeddings for `slot` on this rank only.
    fn take_slot_visual_local(&mut self, _slot: u32) -> Option<VisualPrompt> {
        None
    }
    /// Clears visual embeddings for `slot` on this rank only.
    fn clear_slot_visual_local(&mut self, _slot: u32) {}
    /// Whether `slot` currently holds a visual prompt.
    fn has_slot_visual(&self, _slot: u32) -> bool {
        false
    }
    /// Prefix length before `slot`'s first visual span, bounded by `len`.
    fn slot_visual_cut(&self, _slot: u32, len: usize) -> usize {
        len
    }
    /// Takes a ranked profile that waits for a control round.
    fn take_held(&mut self) -> Option<Profile>;
    /// Checks hashes across ranks. Returns rank 0's stop.
    fn sync(&mut self, stopped: bool, hash: u32) -> Result<bool, Error>;
    /// Installs per-slot multimodal visual prompt state.
    fn set_visual(&mut self, _slot: usize, _visual: Option<VisualPrompt>) {}
    /// Stores state after the last verify's first `rows` rows.
    fn commit(&mut self, rows: usize) -> Result<(), Error>;
    /// Stores state for each verified row where `keep[i]` is true.
    fn commit_rows(&mut self, keep: &[bool]) -> Result<(), Error> {
        let rows = keep.iter().take_while(|&&k| k).count();
        self.commit(rows)
    }
    /// Grows paged slots for `rows`, syncing host KV pages.
    fn grow_kept(&mut self, kept: &mut Kept, rows: &[Row]) -> Result<(), Error>;
    /// Copies leading rows of shared KV pages on this runner.
    fn copy_kept_pages(
        &mut self,
        page: usize,
        copies: &[tessera_kv::PageCopy],
        sparse: Option<bool>,
    ) -> Result<(), Error>;
    /// Restores prefix pages from the KV store past `skip`.
    fn restore_kv(
        &mut self,
        kept: Option<&mut Kept>,
        slot: u32,
        tokens: &[u32],
        skip: usize,
        lead: bool,
    ) -> Result<usize, Error>;
    /// Writes a finished slot's pages to the KV store.
    fn spill_kv(&mut self, kept: Option<&Kept>, slot: u32, history: &[u32], lead: bool);
    /// Synchronizes the minimum of `value` across all ranks.
    fn sync_min(&mut self, value: usize) -> Result<usize, Error> {
        Ok(value)
    }
    /// Local KV store prefix match past `skip`: `(vram_pages, hit_pages)`.
    fn kv_prefix_local(&self, _tokens: &[u32], _skip: usize) -> Option<(usize, usize)> {
        None
    }
    /// Loads `count` KV pages past `vram` into `pages`.
    fn load_kv_pages(
        &mut self,
        _pages: &[u32],
        _tokens: &[u32],
        _vram: usize,
        _count: usize,
    ) -> Result<usize, Error> {
        Ok(0)
    }
    /// Local prefill step appending kept state only.
    fn fill_local(&mut self, rows: &[Row]) -> Result<(), Error>;
    /// Whether this target carries a host PLE store.
    fn has_ple(&self) -> bool {
        false
    }
    /// Hints the next prefill chunk for background PLE prefetch.
    fn hint_next_ple(&mut self, _rows: Vec<Row>) {}
    /// Warms the PLE cache for upcoming rows in background.
    fn warm_ple(&mut self, _rows: Vec<Row>) {}
    /// Local launch returning only taps without the head.
    fn step_taps_only(&mut self, rows: &[Row]) -> Result<TapsBuf, Error>;
    /// Starts a sliced tap prefill, or finishes in one step.
    fn start_slice(&mut self, rows: &[Row], _slices: usize) -> Result<TapsSlice, Error> {
        self.step_taps_only(rows).map(TapsSlice::Done)
    }
    /// Advances a suspended tap prefill slice.
    fn resume_slice(
        &mut self,
        _state: &mut tessera_run::SlicedPlan,
        _rows: usize,
        _finish: bool,
    ) -> Result<Option<TapsBuf>, Error> {
        Err(Error::Rows)
    }
    /// Drops any suspended slice frame held on the target runner.
    fn clear_slice(&mut self) {}
    /// Runs batched verify, each row picking by `picks`.
    fn step_verify_rows(
        &mut self,
        rows: &[Row],
        picks: &[Pick],
    ) -> Result<(VerifyOut, TapsBuf), Error>;
    /// As `step_verify_rows`, reading logits when sampling.
    fn step_verify_local(
        &mut self,
        rows: &[Row],
        sampling: bool,
    ) -> Result<(VerifyOut, TapsBuf), Error> {
        let pick = if sampling { Pick::Host } else { Pick::Top };
        self.step_verify_rows(rows, &vec![pick; rows.len()])
    }
    /// Vocabulary size for full-logits launches, if known.
    fn vocab(&self) -> Option<usize> {
        None
    }
    /// Whether this target exposes tree verification and KV compaction.
    fn has_tree_verify(&self) -> bool {
        false
    }
    /// Runs tree-mask verification on `rows` with `rope_pos` and `tree_meta`.
    fn step_tree_verify(
        &mut self,
        _rows: &[Row],
        _rope_pos: &[u32],
        _tree_meta: &[u32],
        _picks: &[Pick],
    ) -> Result<(VerifyOut, TapsBuf), Error> {
        Err(Error::Rows)
    }
    /// Compacts accepted tree KV rows from `src_pos` to `dst_pos`.
    fn compact_kv(
        &mut self,
        _slots: &[u32],
        _src_pos: &[u32],
        _dst_pos: &[u32],
    ) -> Result<(), Error> {
        Err(Error::Rows)
    }
    /// Picks the final prefill anchor with optional logprobs.
    fn pick_anchor(
        &mut self,
        rows: &[Row],
        sampler: &mut Sampler,
        top_n: Option<usize>,
    ) -> Result<(u32, Option<TokenLogprob>, TapsBuf), Error> {
        if top_n.is_none() && !sampler.bound() {
            let (id, taps) = self.prefill_pick(rows, sampler)?;
            return Ok((id, None, taps));
        }
        let last = [rows.len() as u32 - 1];
        let (mut logits, _, taps) = self.logits_local(rows, &last, true, false)?;
        let (id, lp) = sampler.draw_lp(&mut logits, None, &[], top_n);
        Ok((id, lp, taps.expect("taps requested")))
    }
    /// Picks the final prefill anchor and taps.
    fn prefill_pick(
        &mut self,
        rows: &[Row],
        sampler: &mut Sampler,
    ) -> Result<(u32, TapsBuf), Error>;
    /// Reads full logits for `picks` rows, with optional taps.
    fn logits_local(
        &mut self,
        rows: &[Row],
        picks: &[u32],
        taps: bool,
        peek: bool,
    ) -> Result<(Vec<f32>, usize, Option<TapsBuf>), Error>;
    /// As `logits_local`, firing `cb(addr)` once taps finish.
    fn logits_local_on_taps(
        &mut self,
        r: &[Row],
        p: &[u32],
        f: (bool, bool),
        _cb: Option<TapCb<'_>>,
    ) -> Result<(Vec<f32>, usize, Option<TapsBuf>), Error> {
        self.logits_local(r, p, f.0, f.1)
    }
    /// The ids after `picks` rows. Taps and peek on request.
    fn launch_local(
        &mut self,
        rows: &[Row],
        picks: &[u32],
        head: Head,
        taps: bool,
        peek: bool,
    ) -> Result<(Vec<u32>, Option<TapsBuf>), Error>;
    /// As `launch_local`, firing `cb(addr)` once taps finish.
    fn launch_local_on_taps(
        &mut self,
        r: &[Row],
        p: &[u32],
        h: Head,
        f: (bool, bool),
        _cb: Option<TapCb<'_>>,
    ) -> Result<(Vec<u32>, Option<TapsBuf>), Error> {
        self.launch_local(r, p, h, f.0, f.1)
    }
    /// Whether the device head can apply `rules`.
    fn on_device(&self, rules: &Rules) -> bool {
        match rules.1.is_empty() {
            true => rules.0 == Allowed::Any || self.words().is_some(),
            false => self.edits_fit(rules.1.len()),
        }
    }

    /// A full head with each pick's mask and edits.
    fn head_of(&self, rules: &[Rules]) -> Result<Head, Error> {
        if rules.iter().any(|r| !r.1.is_empty()) {
            let allowed: Vec<&Allowed> = rules.iter().map(|r| &r.0).collect();
            let edits: Vec<&[Edit]> = rules.iter().map(|r| &r.1[..]).collect();
            return self.edited(&allowed, &edits);
        }
        Ok(match self.words() {
            Some(words) if rules.iter().any(|r| r.0 != Allowed::Any) => {
                Head::Full(Some(rules.iter().flat_map(|r| r.0.bits(words)).collect()))
            }
            _ => Head::Full(None),
        })
    }
}

/// Pads each non-empty candidate list to power-of-two width `k`.
pub fn pad_candidates(lists: &[Vec<u32>]) -> (Vec<u32>, usize) {
    let k = lists
        .iter()
        .map(Vec::len)
        .max()
        .unwrap_or(1)
        .next_power_of_two();
    let mut flat = Vec::with_capacity(lists.len() * k);
    for list in lists {
        // Repeats of the first id never win over it.
        flat.extend(list.iter().chain(std::iter::repeat(&list[0])).take(k));
    }
    (flat, k)
}

/// Locates the standalone unembed entry and optional `DraftVocab` cap.
pub fn unembed_meta(graph: &tessera_graph::Graph) -> (Option<usize>, Option<usize>) {
    let unembed = graph.entries.iter().position(|e| {
        e.kind == tessera_graph::EntryKind::Forward
            && e.inputs.len() == 1
            && e.inputs[0].role == tessera_graph::Role::Taps
            && e.outputs
                .iter()
                .any(|o| o.role == tessera_graph::Role::Tokens)
    });
    let draft_vocab_cap = graph
        .dims
        .iter()
        .find(|d| d.name == tessera_graph::DimName::named("DraftVocab"))
        .map(|d| d.size.max() as usize);
    (unembed, draft_vocab_cap)
}

/// Top-1 softmax log-probability over a row of f32 logits.
pub fn top1_lp(best: Option<f32>, vals: impl Iterator<Item = f32>) -> f32 {
    let Some(max_v) = best.filter(|v| v.is_finite()) else {
        return f32::NAN;
    };
    let cutoff = max_v - 12.0;
    let mut sum = 0.0f32;
    for v in vals {
        if v > cutoff {
            sum += (v - max_v).exp();
        }
    }
    if sum > 0.0 { -sum.ln() } else { f32::NAN }
}

/// Copies device rows into `dst` and pads tail to `pad_to`.
pub fn copy_pad_rows(
    runner: &mut dyn Run,
    dst: Slot,
    src: u64,
    (dst_row, rows, pad_to, width): (usize, usize, usize, usize),
) -> Result<(), Error> {
    let row_bytes = width * 4;
    runner.copy_from(dst, dst_row * row_bytes, src, rows * row_bytes)?;
    let end = dst_row + rows;
    if pad_to > end {
        let base = runner
            .address(dst)
            .ok_or(tessera_run::Error::Unaddressed(0))?;
        let tail = end - 1;
        let tail_addr = base + (tail * row_bytes) as u64;
        let mut have = 1usize;
        while tail + have < pad_to {
            let chunk = have.min(pad_to - (tail + have));
            runner.copy_from(dst, (tail + have) * row_bytes, tail_addr, chunk * row_bytes)?;
            have += chunk;
        }
    }
    Ok(())
}

/// Result of starting a sliced tap prefill step.
pub enum TapsSlice {
    Done(TapsBuf),
    Pending(Box<tessera_run::SlicedPlan>),
}

/// Suspended multi-slice prefill state carried across decode rounds.
pub struct SlicedPrefill {
    pub state: Box<tessera_run::SlicedPlan>,
    pub pos0: usize,
    pub len: usize,
    pub rows_len: usize,
}

#[cfg(test)]
mod bucket_test;
#[cfg(all(test, target_pointer_width = "64"))]
mod wire_test;
