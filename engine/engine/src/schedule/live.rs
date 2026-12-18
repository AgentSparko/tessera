//! Sequences that keep their slot: feed rows, score, rewind, answer.

use super::{Batch, Seq};
use crate::kept::{ExactAdopt, SnapTrack};
use crate::sample::{Sampler, Target};
use crate::{Allowed, Error, Event, Hooks, Reason, Request, Row, Sink};
use std::collections::VecDeque;
use tessera_engine_forward::{Live, LiveMark};

/// A live sequence: its slot, and which one held it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LiveId(u32, u32);

impl Batch<'_> {
    /// Takes a slot that stays until `live_close`.
    pub fn live_open(&mut self) -> Result<LiveId, Error> {
        if self.engine.rank().is_some() {
            return Err(Error::Live("ranks do not keep live sequences"));
        }
        if self.engine.bounded_plan().is_some() {
            return Err(Error::Live("live rewind requires uncompressed KV"));
        }
        if let Some(need) = self.kept.as_ref().and_then(|k| k.grow_needed_for_admit(1)) {
            let _ = self.grow_kv_pool(need);
        }
        let exact = self.exact_reuse();
        let placed = match &mut self.kept {
            Some(kept) if exact => kept.admit_exact_snap(&[], 0),
            Some(kept) => kept.admit(&[], 0).map(|(s, k)| ExactAdopt::plain(s, k)),
            None => self.free.pop().map(|s| ExactAdopt::plain(s, 0)),
        };
        let ad = placed.ok_or(Error::Live("no free slot"))?;
        self.adopt(&ad, &[], 0)?;
        let live = Live::default();
        let id = LiveId(ad.slot, live.epoch());
        self.live[ad.slot as usize] = Some(live);
        Ok(id)
    }

    fn live_ref(&self, id: LiveId) -> Result<&Live, Error> {
        let live = self.live.get(id.0 as usize).and_then(Option::as_ref);
        live.filter(|l| l.epoch() == id.1)
            .ok_or(Error::Live("no such live sequence"))
    }

    /// Runs `f` on the sequence, taken out of its place.
    fn with_live<T>(
        &mut self,
        id: LiveId,
        f: impl FnOnce(&mut Self, &mut Live) -> Result<T, Error>,
    ) -> Result<T, Error> {
        self.live_ref(id)?;
        let mut live = self.live[id.0 as usize].take().expect("an open sequence");
        let out = f(self, &mut live);
        self.live[id.0 as usize] = Some(live);
        out
    }

    /// Token rows in the pinned slot.
    pub fn live_tokens(&self, id: LiveId) -> Option<&[u32]> {
        self.live_ref(id).ok().map(Live::tokens)
    }

    /// Feeds `tokens` after the held rows, keeping the last logits.
    pub fn live_append(&mut self, id: LiveId, tokens: &[u32]) -> Result<(), Error> {
        self.with_live(id, |b, live| {
            live.idle()?;
            b.live_feed(live, id.0, tokens)
        })
    }

    fn live_feed(&mut self, live: &mut Live, slot: u32, tokens: &[u32]) -> Result<(), Error> {
        if live.tokens().len() + tokens.len() > self.engine.context {
            return Err(Error::Live("the rows pass the context"));
        }
        let mut parts = tokens.chunks(self.engine.chunk(None)).peekable();
        while let Some(part) = parts.next() {
            let at = live.tokens().len() as u32;
            let rows = (at..).zip(part).map(|(position, &token)| Row {
                slot,
                token,
                position,
            });
            let rows: Vec<Row> = rows.collect();
            self.page(&rows)?;
            let logits = match parts.peek() {
                Some(_) => self.engine.fill(&rows).map(|()| None)?,
                None => Some(self.engine.last_logits(&rows)?.0),
            };
            live.fed(part, logits);
        }
        Ok(())
    }

    /// Makes the held rows `tokens`. Returns the rows kept.
    pub fn live_set(&mut self, id: LiveId, tokens: &[u32]) -> Result<usize, Error> {
        if tokens.is_empty() {
            return Err(Error::Live("no tokens"));
        }
        if let Some(prefix) = self.live_tokens(id)
            && tokens.len() > prefix.len()
            && let Some(suffix) = tokens.strip_prefix(prefix)
        {
            self.live_append(id, suffix)?;
            return Ok(tokens.len() - suffix.len());
        }
        self.with_live(id, |b, live| {
            live.idle()?;
            let (keep, from) = live.plan(tokens, b.engine.stateful());
            if keep < live.tokens().len() {
                live.cut(&mut *b.engine, b.kept.as_mut(), id.0, (keep, from))?;
            }
            b.live_feed(live, id.0, &tokens[live.tokens().len()..])?;
            Ok(keep)
        })
    }

    /// The chance of each of `ids` as the next token.
    pub fn live_peek(&self, id: LiveId, ids: &[u32]) -> Result<Vec<f32>, Error> {
        self.live_ref(id)?.peek(ids)
    }

    /// Saves the rows held, and on stateful models their state.
    pub fn live_mark(&mut self, id: LiveId) -> Result<LiveMark, Error> {
        self.with_live(id, |b, live| live.mark(&mut *b.engine, id.0))
    }

    /// Frees a mark and its snapshot.
    pub fn live_release(&mut self, id: LiveId, mark: LiveMark) -> Result<(), Error> {
        self.with_live(id, |b, live| live.release(&mut *b.engine, id.0, mark))
    }

    /// Returns to a mark, ending any running answer first.
    pub fn live_rewind(&mut self, id: LiveId, mark: LiveMark) -> Result<(), Error> {
        self.live_cancel(id)?;
        self.with_live(id, |b, live| {
            live.rewind((&mut *b.engine, b.kept.as_mut()), id.0, mark)
        })
    }

    /// Answers from the held rows. `request.tokens` must be empty.
    pub fn live_generate(&mut self, id: LiveId, request: Request, sink: Sink) -> Result<(), Error> {
        if !(request.tokens.is_empty() && request.reads.is_empty() && request.visual.is_none()) {
            return Err(Error::Live("the request brings rows of its own"));
        }
        self.with_live(id, |b, live| {
            let mut logits = live.begin()?;
            let mut request = request;
            request.tokens = live.tokens().to_vec();
            let n = request.tokens.len();
            let sampler = Sampler::of(&request);
            let mut seq = Seq {
                slot: id.0,
                sink,
                fed: n,
                start_pos: n,
                prompt_len: n,
                refeed: n,
                waited: 0,
                snaps: SnapTrack::default(),
                history: request.tokens.clone(),
                pending: VecDeque::new(),
                made: 0,
                next: Allowed::Any,
                edits: Vec::new(),
                sampler,
                marks: Vec::new(),
                prompt_lp_sent: 0,
                live: Some(id),
                request,
            };
            let first = match seq.request.max_tokens {
                0 => Some(Reason::Length),
                _ => seq.settle(),
            };
            let first = first.or_else(|| {
                let top = seq.request.logprobs;
                let (tok, lp) = seq
                    .sampler
                    .draw_lp(&mut logits, Some(&seq.next), &seq.edits, top);
                seq.advance(0, Target::Ids(&[tok]), lp)
            });
            match first {
                Some(reason) => {
                    (seq.sink)(Event::Done(reason));
                }
                None => {
                    live.run();
                    b.active.push(seq);
                    b.publish_load();
                }
            }
            Ok(())
        })
    }

    /// Ends a running answer now. Its `Done` goes out first.
    pub fn live_cancel(&mut self, id: LiveId) -> Result<(), Error> {
        let Some(at) = self.active.iter().position(|s| s.live == Some(id)) else {
            return self.live_ref(id).map(drop);
        };
        let mut seq = self.active.swap_remove(at);
        (seq.sink)(Event::Done(Reason::Stop));
        self.live_back(seq);
        Ok(())
    }

    /// Takes an ended answer's rows back into its sequence.
    pub(super) fn live_back(&mut self, seq: Seq) {
        let id = seq.live.expect("a live answer");
        let live = self.live[id.0 as usize].as_mut().expect("an open sequence");
        live.end(seq.history);
    }

    /// Ends the sequence and frees its slot.
    pub fn live_close(&mut self, id: LiveId) {
        if self.live_cancel(id).is_err() {
            return;
        }
        if let Some(live) = self.live[id.0 as usize].take() {
            let written = live.tokens().len();
            self.release_slot(id.0, live.tokens().to_vec(), Vec::new(), (written, None));
        }
    }

    /// The answer `preempt` may pause, never a live one.
    pub(super) fn paused_victim(&mut self) -> Option<usize> {
        let victim = self.policy.victim(&self.active);
        let free = |at: &usize| self.active.get(*at).is_some_and(|s| s.live.is_none());
        let first = victim.filter(free);
        first.or_else(|| self.active.iter().rposition(|s| s.live.is_none()))
    }
}
