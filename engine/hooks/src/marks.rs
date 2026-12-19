//! Saved prompt prefixes and dense kept-state snapshots.

use crate::Error;
use std::collections::HashMap;
use tessera_engine_settings::metrics::{MARK_BYTES, MARK_HITS, MARK_SAVES};
use tessera_graph::Graph;
use tessera_lower::module::Target;
use tessera_lower::{Device, Slot};
use tessera_run::Run;

tessera_lower::knob_table! {
    kernel "marks" as MarkKnobs;
    // Prompt tokens between boundaries where prefixes are saved.
    grain = 1024, knob 1..=u32::MAX as u64;
}

/// Configured prefix-mark boundary spacing for `device`.
pub fn mark_grain(device: &Device) -> usize {
    let target = Target {
        rows: 0,
        chip: &device.platform.arch,
    };
    MarkKnobs::at(&device.knobs, target).grain()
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
pub struct Marks {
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
    pub fn new(grain: usize, band: usize, budget: usize, seen_cap: usize) -> Self {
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

    /// Host bytes the saved prefixes hold.
    pub fn held(&self) -> usize {
        self.held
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
    pub fn best(&mut self, tokens: &[u32], skip: usize, limit: usize) -> Option<usize> {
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

    /// Token count and kept bytes of mark `at`.
    pub fn entry_mut(&mut self, at: usize) -> (usize, &mut Vec<u8>) {
        let m = &mut self.list[at];
        (m.tokens.len(), &mut m.bytes)
    }

    /// Finishes restoring mark `at`, dropping a one-shot tail.
    pub fn hit(&mut self, at: usize) {
        if self.list[at].once {
            self.drop_at(at);
        }
        MARK_HITS.add(1);
    }

    /// Unsaved boundaries past `skip` that an earlier prompt shared.
    pub fn wanted(&mut self, tokens: &[u32], skip: usize) -> Vec<usize> {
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
    pub fn holds(&self, tokens: &[u32]) -> bool {
        self.list.iter().any(|m| m.tokens == tokens)
    }

    /// Whether a mark of `tokens` and `bytes` fits the budget.
    pub fn fits(&self, tokens: usize, bytes: usize) -> bool {
        charge(tokens, bytes) <= self.budget
    }

    /// Keeps `bytes` under `tokens`, dropping the least used past budget.
    pub fn keep(&mut self, tokens: Vec<u32>, bytes: Vec<u8>, once: bool) -> bool {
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

/// Clamps chunk `len` at `pos0` before the next mark boundary.
pub fn mark_len(marks: &[usize], pos0: usize, len: usize) -> usize {
    match marks.last().filter(|&&b| b > pos0) {
        Some(&b) => len.min(b - pos0),
        None => len,
    }
}

/// Byte runs of `slot`'s kept state before token `upto`.
fn mark_slices(
    runner: &dyn Run,
    graph: &Graph,
    device: &Device,
    ring_slack: Option<usize>,
    slot: u32,
    upto: usize,
) -> Option<Vec<(Slot, usize, usize)>> {
    let plan = runner.plan();
    let mut out = Vec::new();
    for (&(index, s), info) in plan.kept.iter().zip(&plan.kept_info) {
        let (context, width) = (info.context as usize, info.width as usize);
        if slot >= info.slots || info.interleaved || info.page_rows != info.context {
            return None;
        }
        let mut runs = vec![(slot as usize * width, width)];
        if context > 1 {
            // A ring holds the last window, wrapped at `context`.
            let cap = tessera_lower::ring_chunk_cap(&device.knobs);
            let slack = match tessera_lower::sliding_ring_with(graph, index, cap) {
                Some(_) => Some(ring_slack?),
                None => None,
            };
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

/// Bytes of one slot's kept state before `upto`, if copyable.
pub fn mark_size(
    runner: &dyn Run,
    graph: &Graph,
    device: &Device,
    ring_slack: Option<usize>,
    upto: usize,
) -> Option<usize> {
    let slices = mark_slices(runner, graph, device, ring_slack, 0, upto)?;
    Some(slices.iter().map(|&(_, _, len)| len).sum())
}

/// Saves (`save`) or restores `slot`'s kept state before `upto`.
pub fn copy_mark(
    runner: &mut dyn Run,
    graph: &Graph,
    device: &Device,
    ring_slack: Option<usize>,
    (slot, upto): (u32, usize),
    bytes: &mut [u8],
    save: bool,
) -> Result<bool, Error> {
    let Some(slices) = mark_slices(runner, graph, device, ring_slack, slot, upto) else {
        return Ok(false);
    };
    let total: usize = slices.iter().map(|&(_, _, len)| len).sum();
    if bytes.len() != total {
        return Ok(false);
    }
    runner.check_ready()?;
    let mut at = 0;
    for (s, off, len) in slices {
        let part = &mut bytes[at..at + len];
        match save {
            true => runner.held().download(s, off, part)?,
            false => runner.held_mut().upload_at(s, off, part)?,
        }
        at += len;
    }
    Ok(true)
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
