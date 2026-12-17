//! Saved prompt prefixes that later prompts start from.

use super::{Batch, REQUESTS, visual_cut};
use crate::kept::Kept;
use crate::{Engine, Error, Request, Row};
use std::borrow::Cow;
use std::collections::HashMap;
use tessera_lower::Slot;
use tessera_lower::module::Target;

crate::metric!(MARK_HITS in REQUESTS = Counter "tessera:prefix_mark_hits_total", "Prompts that started on a saved prefix.");
crate::metric!(MARK_SAVES in REQUESTS = Counter "tessera:prefix_mark_saves_total", "Prompt prefixes saved.");
crate::metric!(MARK_BYTES in REQUESTS = Gauge "tessera:prefix_mark_bytes", "Host bytes the saved prefixes hold.");

tessera_kernel_registry::knob_table! {
    kernel "marks" as MarkKnobs;
    // Prompt tokens between boundaries where prefixes are saved.
    grain = 1024, knob 1..=u32::MAX as u64;
}

/// A prompt prefix and the kept bytes of its state.
struct Mark {
    tokens: Vec<u32>,
    bytes: Vec<u8>,
    used: u64,
    /// One conversation's tail, dropped once restored.
    once: bool,
}

impl Mark {
    /// Host bytes the mark charges to the budget.
    fn size(&self) -> usize {
        charge(self.tokens.len(), self.bytes.len())
    }
}

/// Budget charge of a mark: state bytes plus token key.
fn charge(tokens: usize, bytes: usize) -> usize {
    bytes.saturating_add(tokens.saturating_mul(size_of::<u32>()))
}

/// Saved prefixes in a byte budget, least used out first.
pub(super) struct Marks {
    grain: usize,
    /// Under bounded KV the only boundary, else zero.
    band: usize,
    budget: usize,
    list: Vec<Mark>,
    /// Bytes `list` charges, also added to `MARK_BYTES`.
    held: usize,
    clock: u64,
    /// Admitted prompts' prefix hashes at each boundary, by last use.
    seen: HashMap<u64, u64>,
    /// Hashes `seen` keeps: the boundaries of every slot.
    seen_cap: usize,
}

impl Marks {
    fn new(grain: usize, band: usize, budget: usize, seen_cap: usize) -> Self {
        Self {
            grain,
            band,
            budget,
            list: Vec::new(),
            held: 0,
            clock: 0,
            seen: HashMap::new(),
            seen_cap,
        }
    }

    /// Hashes of the prefixes of `tokens` ending on boundaries.
    fn hashes(&self, tokens: &[u32]) -> Vec<(usize, u64)> {
        let mut out = Vec::new();
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for (i, &t) in tokens.iter().enumerate() {
            for b in t.to_le_bytes() {
                h = (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3);
            }
            let at = i + 1;
            if at == self.band || (self.band == 0 && at % self.grain == 0) {
                out.push((at, h));
            }
        }
        out
    }

    /// The longest mark `tokens` starts with, past `skip`, within `limit`.
    fn best(&mut self, tokens: &[u32], skip: usize, limit: usize) -> Option<usize> {
        let mut best: Option<(usize, usize)> = None;
        for (i, m) in self.list.iter().enumerate() {
            let n = m.tokens.len();
            if n <= skip || n > limit || !tokens.starts_with(&m.tokens) {
                continue;
            }
            if best.is_none_or(|(_, b)| n > b) {
                best = Some((i, n));
            }
        }
        let (at, _) = best?;
        self.clock += 1;
        self.list[at].used = self.clock;
        Some(at)
    }

    /// Unsaved boundaries past `skip` that an earlier prompt shared.
    fn wanted(&mut self, tokens: &[u32], skip: usize) -> Vec<usize> {
        self.clock += 1;
        let mut out = Vec::new();
        for (b, h) in self.hashes(tokens) {
            let shared = self.seen.insert(h, self.clock).is_some();
            if shared && b > skip && !self.holds(&tokens[..b]) {
                out.push(b);
            }
        }
        if self.seen.len() > self.seen_cap {
            let mut stamps: Vec<u64> = self.seen.values().copied().collect();
            let half = stamps.len() / 2;
            let cut = *stamps.select_nth_unstable(half).1;
            let now = self.clock;
            self.seen.retain(|_, s| *s > cut || *s == now);
        }
        out
    }

    /// Whether a mark holds exactly `tokens`.
    fn holds(&self, tokens: &[u32]) -> bool {
        self.list.iter().any(|m| m.tokens == tokens)
    }

    /// Whether a mark of `tokens` and `bytes` fits the budget.
    fn fits(&self, tokens: usize, bytes: usize) -> bool {
        charge(tokens, bytes) <= self.budget
    }

    /// Keeps `bytes` under `tokens`, dropping the least used past budget.
    fn keep(&mut self, tokens: Vec<u32>, bytes: Vec<u8>, once: bool) -> bool {
        if !self.fits(tokens.len(), bytes.len()) {
            return false;
        }
        self.clock += 1;
        let used = self.clock;
        let mark = Mark {
            tokens,
            bytes,
            used,
            once,
        };
        self.held += mark.size();
        MARK_BYTES.add(mark.size() as u64);
        self.list.push(mark);
        while self.held > self.budget {
            let old = (0..self.list.len())
                .min_by_key(|&i| self.list[i].used)
                .expect("a mark");
            self.drop_at(old);
        }
        MARK_SAVES.add(1);
        true
    }

    /// Drops the mark at `at`.
    fn drop_at(&mut self, at: usize) {
        let size = self.list.swap_remove(at).size();
        self.held -= size;
        MARK_BYTES.sub(size as u64);
    }
}

impl Drop for Marks {
    fn drop(&mut self) {
        MARK_BYTES.sub(self.held as u64);
    }
}

impl Engine {
    /// Whether one rank holds every slot's state in dense rows.
    pub fn marks_fit(&mut self) -> bool {
        let one = self.lanes.is_none() && self.control.is_none() && self.device.ranks() == 1;
        let dense = self.device.kept.name() == "dense";
        self.stateful && one && dense && self.mark_size(1).is_some()
    }

    /// Bytes of one slot's kept state before `upto`, if copyable.
    fn mark_size(&mut self, upto: usize) -> Option<usize> {
        self.ensure_kept_plan().ok()?;
        let slices = self.mark_slices(0, upto)?;
        Some(slices.iter().map(|&(_, _, len)| len).sum())
    }

    /// Byte runs of `slot`'s kept state before token `upto`.
    fn mark_slices(&self, slot: u32, upto: usize) -> Option<Vec<(Slot, usize, usize)>> {
        let plan = self.runner.plan();
        let mut out = Vec::new();
        for (&(index, s), info) in plan.kept.iter().zip(&plan.kept_info) {
            let (context, width) = (info.context as usize, info.width as usize);
            if slot >= info.slots || info.interleaved || info.page_rows != info.context {
                return None;
            }
            let mut runs = vec![(slot as usize * width, width)];
            if context > 1 {
                // A ring holds the last window, wrapped at `context`.
                let cap = tessera_lower::ring_chunk_cap(&self.device.knobs);
                let slack = tessera_lower::sliding_ring_with(&self.graph, index, cap)
                    .map(|_| self.ring_slack);
                runs = mark_rows(slot, upto, (context, width), slack)?;
            }
            for (at, elems) in runs {
                let (off, len) = (s.form.offset(at), s.form.bytes(elems));
                if s.form.offset(at + elems) != off + len {
                    return None;
                }
                out.push((s, off, len));
            }
        }
        Some(out)
    }

    /// Saves (`save`) or restores `slot`'s kept state before `upto`.
    fn copy_mark(
        &mut self,
        slot: u32,
        upto: usize,
        bytes: &mut Vec<u8>,
        save: bool,
    ) -> Result<bool, Error> {
        self.ensure_kept_plan()?;
        let Some(slices) = self.mark_slices(slot, upto) else {
            return Ok(false);
        };
        let total: usize = slices.iter().map(|&(_, _, len)| len).sum();
        if save {
            bytes.resize(total, 0);
        } else if bytes.len() != total {
            return Ok(false);
        }
        self.runner.check_ready()?;
        let mut at = 0;
        for (s, off, len) in slices {
            let part = &mut bytes[at..at + len];
            match save {
                true => self.runner.held().download(s, off, part)?,
                false => self.runner.held_mut().upload_at(s, off, part)?,
            }
            at += len;
        }
        Ok(true)
    }
}

/// Element runs of `slot`'s rows before `upto`, ring-wrapped.
fn mark_rows(
    slot: u32,
    upto: usize,
    (context, width): (usize, usize),
    slack: Option<usize>,
) -> Option<Vec<(usize, usize)>> {
    let base = slot as usize * context;
    let first = match slack {
        Some(slack) => upto.saturating_sub(context.checked_sub(slack)?),
        None if upto <= context => 0,
        None => return None,
    };
    let mut runs = Vec::new();
    let mut pos = first;
    while pos < upto {
        let row = pos % context;
        let n = (context - row).min(upto - pos);
        runs.push(((base + row) * width, n * width));
        pos += n;
    }
    Some(runs)
}

impl Batch<'_> {
    /// Saves shared prompt prefixes in at most `budget` host bytes.
    pub fn mark_prefixes(&mut self, budget: usize) -> bool {
        if !self.exact_reuse() || !self.engine.marks_fit() {
            return false;
        }
        let target = Target {
            rows: 0,
            chip: &self.engine.device.platform.arch,
        };
        let grain = MarkKnobs::at(&self.engine.device.knobs, target).grain();
        let seen_cap = self.engine.slots * self.engine.context.div_ceil(grain);
        let band = self.engine.bounded_plan().map_or(0, |p| p.config.fixed());
        self.marks = Some(Marks::new(grain, band, budget, seen_cap));
        if let Some(kept) = &mut self.kept {
            kept.hold_evicted();
        }
        for seq in self.active.iter_mut().chain(self.paused.iter_mut()) {
            seq.marks.clear();
        }
        true
    }

    /// Host bytes the saved prefixes hold.
    pub fn marks_held(&self) -> usize {
        self.marks.as_ref().map_or(0, |m| m.held)
    }

    /// Loads the longest mark, then keeps the evicted tail.
    pub(super) fn load_mark(
        &mut self,
        slot: u32,
        tokens: &[u32],
        (skip, restored): (usize, Option<u32>),
    ) -> Result<(usize, Option<u32>), Error> {
        let evicted = self.kept.as_mut().and_then(Kept::take_evicted);
        let Some(marks) = &mut self.marks else {
            return Ok((skip, restored));
        };
        // Copy the tail out before a mark overwrites the slot.
        let mut tail = None;
        if let Some((from, held)) = evicted
            && !held.is_empty()
            && !marks.holds(&held)
            && let Some(size) = self.engine.mark_size(held.len())
            && marks.fits(held.len(), size)
        {
            let mut bytes = Vec::new();
            if self.engine.copy_mark(from, held.len(), &mut bytes, true)? {
                tail = Some((held, bytes));
            }
        }
        let mut out = (skip, restored);
        if let Some(at) = marks.best(tokens, skip, tokens.len()) {
            let mark = &mut marks.list[at];
            let n = mark.tokens.len();
            if self.engine.copy_mark(slot, n, &mut mark.bytes, false)? {
                if mark.once {
                    marks.drop_at(at);
                }
                MARK_HITS.add(1);
                out = (n, None);
            }
        }
        if let Some((held, bytes)) = tail {
            marks.keep(held, bytes, true);
        }
        Ok(out)
    }

    /// Boundaries, last first, an answer saves feeding `tokens` past `skip`.
    pub(super) fn plan_marks(
        &mut self,
        tokens: &[u32],
        skip: usize,
        request: &Request,
    ) -> Vec<usize> {
        let Some(marks) = self.marks.as_mut().filter(|_| request.reads.is_empty()) else {
            return Vec::new();
        };
        // State past an image depends on more than tokens.
        let text = &tokens[..visual_cut(request.visual.as_ref(), tokens.len())];
        let mut wanted = marks.wanted(text, skip);
        // Charges grow with the boundary: keep those that fit.
        let fit = wanted.partition_point(|&b| {
            let size = self.engine.mark_size(b);
            size.is_some_and(|size| marks.fits(b, size))
        });
        wanted.truncate(fit);
        wanted.reverse();
        wanted
    }

    /// Cuts rows at snapshot points, marks, and bounded-KV boundaries.
    pub(super) fn trim_rows(&self, rows: &mut Vec<Row>) {
        self.split_exact_tail(rows);
        self.cut_marks(rows);
        self.cut_bounded(rows);
    }

    /// Caps each slot's rows to frame headroom and band cuts.
    fn cut_bounded(&self, rows: &mut Vec<Row>) {
        let Some(plan) = self.engine.bounded_plan() else {
            return;
        };
        let cap = |s| self.engine.bounded_chunk_cap(s).unwrap_or(usize::MAX);
        let mut caps: Vec<usize> = (0..self.engine.slots as u32).map(cap).collect();
        let band = plan.config.fixed();
        // A checkpoint saves where the prompt crosses the band.
        let cross = |s: &&super::Seq| s.fed < band && band <= s.prompt_len;
        for s in self
            .active
            .iter()
            .filter(cross)
            .filter(|_| self.exact_reuse())
        {
            let c = &mut caps[s.slot as usize];
            *c = (*c).min(band - s.fed);
        }
        let mut seen = vec![0usize; caps.len()];
        rows.retain(|r| {
            let s = r.slot as usize;
            let keep = seen[s] < caps[s];
            seen[s] += usize::from(keep);
            keep
        });
    }

    /// `rows` at their bounded frame positions, for page growth.
    pub(super) fn frame_rows<'r>(&self, rows: &'r [Row]) -> Cow<'r, [Row]> {
        let Some(b) = &self.engine.bounded else {
            return Cow::Borrowed(rows);
        };
        let cfg = b.plan.config;
        let mut next = vec![None; b.slots.len()];
        Cow::Owned(
            rows.iter()
                .map(|r| {
                    let at = next[r.slot as usize].get_or_insert_with(|| {
                        let t = b.slots[r.slot as usize].t_frame;
                        // A full frame compacts to `c_keep` before its next rows.
                        if t >= cfg.c_max() { cfg.c_keep() } else { t }
                    });
                    let position = (*at).min(cfg.c_max() - 1) as u32;
                    *at += 1;
                    Row { position, ..*r }
                })
                .collect(),
        )
    }

    /// Saves the slot snapshot when `snap`, then any due mark.
    pub(super) fn save_points(&mut self, at: usize, snap: bool) -> Result<(), Error> {
        if snap {
            self.save_seq_snap(at)?;
        }
        self.save_mark(at)
    }

    /// Drops each answer's rows past its next boundary.
    fn cut_marks(&self, rows: &mut Vec<Row>) {
        if self.marks.is_none() {
            return;
        }
        rows.retain(|r| {
            let seq = self.active.iter().find(|s| s.slot == r.slot);
            let next = seq.and_then(|s| s.marks.last().filter(|&&b| b > s.fed));
            next.is_none_or(|&b| (r.position as usize) < b)
        });
    }

    /// Saves the planned boundary answer `at` just reached.
    fn save_mark(&mut self, at: usize) -> Result<(), Error> {
        let (Some(marks), Some(seq)) = (&mut self.marks, self.active.get_mut(at)) else {
            return Ok(());
        };
        let Some(&b) = seq.marks.last() else {
            return Ok(());
        };
        if seq.fed < b {
            return Ok(());
        }
        seq.marks.pop();
        if seq.fed > b || marks.holds(&seq.history[..b]) {
            return Ok(());
        }
        let mut bytes = Vec::new();
        if self.engine.copy_mark(seq.slot, b, &mut bytes, true)? {
            marks.keep(seq.history[..b].to_vec(), bytes, false);
        }
        Ok(())
    }
}
