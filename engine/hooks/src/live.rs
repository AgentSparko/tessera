//! Rows a live sequence holds, and its rewind marks.

use crate::{Error, Hooks, Kept};
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

/// Mark snapshots take host ids above every landmark id.
const MARK_SNAPS: u32 = 1 << 16;

/// Tells apart the sequences that held one slot in turn.
static EPOCH: AtomicU32 = AtomicU32::new(0);

/// A row count a live sequence can rewind to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LiveMark(u32);

struct Saved {
    id: u32,
    len: usize,
    /// Whether recurrent state was saved under this mark.
    snap: bool,
    logits: Option<Vec<f32>>,
}

/// The rows a slot holds, and what rewinds them.
pub struct Live {
    epoch: u32,
    tokens: Vec<u32>,
    /// Most rows held. Sliding rings wrap past it.
    peak: usize,
    /// Logits after the last row between answers.
    logits: Option<Vec<f32>>,
    marks: Vec<Saved>,
    next: u32,
    generating: bool,
}

impl Default for Live {
    fn default() -> Self {
        Self {
            epoch: EPOCH.fetch_add(1, Relaxed),
            tokens: Vec::new(),
            peak: 0,
            logits: None,
            marks: Vec::new(),
            next: 0,
            generating: false,
        }
    }
}

impl Live {
    pub fn epoch(&self) -> u32 {
        self.epoch
    }

    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// Fails while an answer runs.
    pub fn idle(&self) -> Result<(), Error> {
        match self.generating {
            true => Err(Error::Live("an answer is running")),
            false => Ok(()),
        }
    }

    /// Records rows fed after the held ones.
    pub fn fed(&mut self, rows: &[u32], logits: Option<Vec<f32>>) {
        self.tokens.extend_from_slice(rows);
        self.peak = self.peak.max(self.tokens.len());
        self.logits = logits;
    }

    /// The logits an answer starts from.
    pub fn begin(&mut self) -> Result<Vec<f32>, Error> {
        self.idle()?;
        let held = self.logits.clone();
        held.ok_or(Error::Live("no logits: feed rows first"))
    }

    /// An answer is running now.
    pub fn run(&mut self) {
        (self.logits, self.generating) = (None, true);
    }

    /// Takes the rows an ended answer fed.
    pub fn end(&mut self, history: Vec<u32>) {
        self.peak = self.peak.max(history.len());
        (self.tokens, self.logits, self.generating) = (history, None, false);
    }

    /// Host snapshot ids for the active marks.
    fn keep(&self) -> Vec<u32> {
        let snaps = self.marks.iter().filter(|m| m.snap);
        snaps.map(|m| MARK_SNAPS + m.id).collect()
    }

    fn find(&self, mark: LiveMark) -> Result<usize, Error> {
        let at = self.marks.iter().position(|m| m.id == mark.0);
        at.ok_or(Error::Live("the mark is gone"))
    }

    /// Rows kept to make `tokens`, and the mark to restore.
    pub fn plan(&self, tokens: &[u32], stateful: bool) -> (usize, Option<usize>) {
        let held = self.tokens.len();
        let same = self.tokens.iter().zip(tokens).take_while(|(a, b)| a == b);
        let same = same.count();
        if same == held && (same < tokens.len() || self.logits.is_some()) {
            return (held, None);
        }
        if !stateful {
            return (same.min(tokens.len() - 1), None);
        }
        // Recurrent state returns only to a mark.
        let at = self.marks.iter().rposition(|m| m.len <= same);
        (at.map_or(0, |at| self.marks[at].len), at)
    }

    /// Cuts the rows to `len`, restoring mark `from`.
    pub fn cut(
        &mut self,
        target: &mut dyn Hooks,
        kept: Option<&mut Kept>,
        slot: u32,
        (len, from): (usize, Option<usize>),
    ) -> Result<(), Error> {
        if len > 0 && self.peak - len > target.exact_tail_slack() {
            return Err(Error::Live("the rewind passes the sliding window"));
        }
        let mut logits = None;
        match from.map(|at| &self.marks[at]) {
            Some(m) => {
                let state = MARK_SNAPS + m.id;
                if m.snap && !target.restore_state(slot, slot, state)? {
                    return Err(Error::Live("the state snapshot is gone"));
                }
                logits = m.logits.clone();
            }
            None if target.stateful() && len > 0 => {
                return Err(Error::Live("the state returns only to a mark"));
            }
            None => {}
        }
        if let Some(kept) = kept {
            kept.truncate(slot, len)?;
        }
        self.tokens.truncate(len);
        if len == 0 {
            self.peak = 0;
        }
        self.logits = logits;
        self.marks.retain(|m| m.len <= len);
        target.clear_state_snaps(slot, &self.keep());
        target.seed_ple(slot, &self.tokens);
        Ok(())
    }

    /// Saves the rows held, and on stateful models their state.
    pub fn mark(&mut self, target: &mut dyn Hooks, slot: u32) -> Result<LiveMark, Error> {
        self.idle()?;
        let len = self.tokens.len();
        let snap = target.stateful() && len > 0;
        if snap && !target.copy_state(slot, MARK_SNAPS + self.next, true)? {
            return Err(Error::Live("no room for the state snapshot"));
        }
        let logits = self.logits.clone();
        let id = self.next;
        self.marks.push(Saved {
            id,
            len,
            snap,
            logits,
        });
        self.next += 1;
        Ok(LiveMark(id))
    }

    /// Frees a mark and its snapshot.
    pub fn release(
        &mut self,
        target: &mut dyn Hooks,
        slot: u32,
        mark: LiveMark,
    ) -> Result<(), Error> {
        let at = self.find(mark)?;
        self.marks.remove(at);
        target.clear_state_snaps(slot, &self.keep());
        Ok(())
    }

    /// Returns to a mark. Later marks go.
    pub fn rewind(
        &mut self,
        (target, kept): (&mut dyn Hooks, Option<&mut Kept>),
        slot: u32,
        mark: LiveMark,
    ) -> Result<(), Error> {
        let at = self.find(mark)?;
        self.cut(target, kept, slot, (self.marks[at].len, Some(at)))
    }

    /// The chance of each of `ids` as the next token.
    pub fn peek(&self, ids: &[u32]) -> Result<Vec<f32>, Error> {
        let logits = self.logits.as_ref();
        let logits = logits.ok_or(Error::Live("no logits: feed rows first"))?;
        let top = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let weight = |l: f32| (f64::from(l) - f64::from(top)).exp();
        let total: f64 = logits.iter().map(|&l| weight(l)).sum();
        let mut out = Vec::with_capacity(ids.len());
        for &i in ids {
            let l = logits.get(i as usize);
            let l = l.ok_or(Error::Live("the id is past the vocabulary"))?;
            out.push((weight(*l) / total) as f32);
        }
        Ok(out)
    }
}

impl Kept {
    /// Paged: drops a live slot's pages past `rows`.
    pub fn truncate(&mut self, slot: u32, rows: usize) -> Result<(), Error> {
        if self.laned.is_none() {
            return Ok(());
        }
        let run = self.runs[slot as usize].ok_or(Error::RowPlace)?;
        Ok(self.pool.truncate(run, rows)?)
    }
}
