//! Tapped states on device or host.

use crate::sample::Sampler;
use crate::{Allowed, Error, Request};
use serde::{Deserialize, Serialize};
use std::ops::Range;
use tessera_run::{Drawn, NO_DRAFT, Run, SampleRow, VerifyRow};

pub use tessera_run::{TapsBuf, TapsIn};

/// A verify row's pick: device top 1, logits or draw.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Pick {
    Top,
    Host,
    Draw(VerifyRow),
}

impl Pick {
    /// The picks of a request's `drafts` rows from row `at`.
    pub fn of(request: &Request, sampler: &Sampler, drafts: &[u32], at: usize) -> Vec<Pick> {
        let n = drafts.len() + 1;
        if request.fast_greedy() {
            return vec![Pick::Top; n];
        }
        let finite = request.sampling.temperature.is_finite()
            && request
                .sampling
                .think_temperature
                .is_none_or(f32::is_finite);
        // The device draws plain sampling. The rest reads logits.
        if !finite
            || request.logprobs.is_some()
            || request.think.is_some()
            || sampler.gumbel.is_some()
        {
            return vec![Pick::Host; n];
        }
        // Row r draws as plain would, with uniform r.
        let mut phase = sampler.think_phase;
        let mut picks = Vec::with_capacity(n);
        for r in 0..n {
            let inside = phase.is_some_and(|(_, s)| s.inside);
            let (ahead, draft) = match sampler.residual {
                true => (drafts.len(), drafts.get(r).copied().unwrap_or(NO_DRAFT)),
                false => (r, NO_DRAFT),
            };
            let sample = sampler.ahead_row_temp(ahead, request.sampling.temp_for(inside));
            picks.push(Pick::Draw(VerifyRow::new(sample, draft, (at + r) as u32)));
            if let (Some((p, state)), Some(&d)) = (&mut phase, drafts.get(r)) {
                *state = p.after(*state, d);
            }
        }
        picks
    }

    /// Whether the row reads logits, once device draws are `drew`.
    pub fn host(&self, drew: bool) -> bool {
        matches!(self, Pick::Host) || (!drew && matches!(self, Pick::Draw(_)))
    }

    /// The device draws of `picks`, in row order.
    pub fn draws(picks: &[Pick]) -> Vec<VerifyRow> {
        let draw = |p: &Pick| match p {
            Pick::Draw(row) => Some(*row),
            _ => None,
        };
        picks.iter().filter_map(draw).collect()
    }

    /// Verify rows for all device picks when screened-eligible.
    pub fn all_verify(picks: &[Pick]) -> Option<Vec<VerifyRow>> {
        if picks.len() > 32
            || picks.iter().any(|p| match p {
                Pick::Top => false,
                Pick::Draw(v) => !v.sample.temp.is_finite(),
                Pick::Host => true,
            })
        {
            return None;
        }
        let greedy = SampleRow::new(0.0, 1.0, 0.0, 0.0, 0);
        Some(
            picks
                .iter()
                .enumerate()
                .map(|(r, p)| match p {
                    Pick::Draw(v) => *v,
                    _ => VerifyRow::new(greedy, NO_DRAFT, r as u32),
                })
                .collect(),
        )
    }

    /// The rows from the first to the last host row.
    pub fn span(picks: &[Pick], drew: bool) -> Range<usize> {
        let lo = picks.iter().position(|p| p.host(drew)).unwrap_or(0);
        lo..picks
            .iter()
            .rposition(|p| p.host(drew))
            .map_or(lo, |hi| hi + 1)
    }
}

/// Batched verify outputs: device ids, host logits, or both.
pub enum VerifyOut {
    Ids(Vec<u32>),
    Logits(Vec<f32>, usize),
    /// All ids, logits of rows from `lo` on, and draws.
    Mixed {
        ids: Vec<u32>,
        logits: Vec<f32>,
        vocab: usize,
        lo: usize,
        drawn: Vec<Option<Drawn>>,
    },
}

/// One request's verify rows: ids, logits and width, or draws.
pub enum VerifyRows<'a> {
    Ids(&'a [u32]),
    Logits(&'a mut [f32], usize),
    Drawn(&'a [Option<Drawn>]),
}

impl VerifyOut {
    /// Mixed outputs, with `drawn` at the draw rows of `picks`.
    pub fn mixed(
        (ids, logits): (Vec<u32>, Vec<f32>),
        (vocab, lo): (usize, usize),
        picks: &[Pick],
        drawn: Option<Vec<Drawn>>,
    ) -> Self {
        let mut each = drawn.into_iter().flatten();
        let at = |p: &Pick| matches!(p, Pick::Draw(_)).then(|| each.next()).flatten();
        let drawn = picks.iter().map(at).collect();
        Self::Mixed {
            ids,
            logits,
            vocab,
            lo,
            drawn,
        }
    }

    /// Builds mixed output from per-row screened verify draws.
    pub fn from_all(vocab: usize, picks: &[Pick], all: Vec<Drawn>) -> Self {
        let ids: Vec<u32> = all.iter().map(|d| d.id).collect();
        let draws: Vec<Drawn> = picks
            .iter()
            .zip(all)
            .filter_map(|(p, d)| matches!(p, Pick::Draw(_)).then_some(d))
            .collect();
        Self::mixed((ids, Vec::new()), (vocab, picks.len()), picks, Some(draws))
    }

    /// The rows from `off`. Host rows take read logits.
    pub fn rows(&mut self, off: usize, host: bool) -> VerifyRows<'_> {
        match self {
            Self::Logits(logits, vocab) => VerifyRows::Logits(&mut logits[off * *vocab..], *vocab),
            Self::Mixed { drawn, .. } if drawn[off].is_some() => VerifyRows::Drawn(&drawn[off..]),
            Self::Mixed {
                logits, vocab, lo, ..
            } if host => VerifyRows::Logits(&mut logits[(off - *lo) * *vocab..], *vocab),
            Self::Ids(ids) | Self::Mixed { ids, .. } => VerifyRows::Ids(&ids[off..]),
        }
    }
}

/// Up to four token ids forming a think-block marker.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenSeq {
    pub ids: [u32; 4],
    pub len: u8,
}

impl TokenSeq {
    /// A single-token marker.
    pub const fn one(id: u32) -> Self {
        Self {
            ids: [id, 0, 0, 0],
            len: 1,
        }
    }

    /// A marker from `1..=4` token ids.
    pub fn from_slice(ids: &[u32]) -> Option<Self> {
        if ids.is_empty() || ids.len() > 4 {
            return None;
        }
        let mut buf = [0u32; 4];
        buf[..ids.len()].copy_from_slice(ids);
        Some(Self {
            ids: buf,
            len: ids.len() as u8,
        })
    }

    /// The marker's token ids.
    pub fn as_slice(&self) -> &[u32] {
        &self.ids[..usize::from(self.len)]
    }

    /// Longest marker prefix matching the end of `tail[..tail_len]`.
    pub fn prefix_in(&self, tail: &[u32; 4], tail_len: u8) -> usize {
        let want = self.as_slice();
        let have = &tail[..usize::from(tail_len)];
        let hi = want.len().min(have.len());
        for k in (1..=hi).rev() {
            if have[have.len() - k..] == want[..k] {
                return k;
            }
        }
        0
    }

    /// Whether `tail[..tail_len]` ends with this marker.
    pub fn matched(&self, tail: &[u32; 4], tail_len: u8) -> bool {
        let n = usize::from(self.len);
        n > 0 && self.prefix_in(tail, tail_len) == n
    }
}

fn push_tail(mut tail: [u32; 4], len: u8, id: u32) -> ([u32; 4], u8) {
    let n = usize::from(len);
    if n < 4 {
        tail[n] = id;
        (tail, len + 1)
    } else {
        tail.copy_within(1..4, 0);
        tail[3] = id;
        (tail, 4)
    }
}

/// Running state of a `ThinkPhase` tracker across multi-token markers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PhaseState {
    pub inside: bool,
    pub tail: [u32; 4],
    pub tail_len: u8,
}

/// Think block markers and initial state for phase-aware sampling.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ThinkPhase {
    pub open: TokenSeq,
    pub close: TokenSeq,
    /// Whether the answer starts inside a think block.
    pub inside: bool,
}

impl ThinkPhase {
    /// The state before the first answer token.
    pub fn start(&self) -> PhaseState {
        let inside = self.inside;
        PhaseState {
            inside,
            ..PhaseState::default()
        }
    }

    /// The phase state after `id`.
    pub fn after(&self, s: PhaseState, id: u32) -> PhaseState {
        let (tail, tail_len) = push_tail(s.tail, s.tail_len, id);
        let mark = if s.inside { self.close } else { self.open };
        match mark.matched(&tail, tail_len) {
            true => PhaseState {
                inside: !s.inside,
                ..PhaseState::default()
            },
            false => PhaseState {
                tail,
                tail_len,
                ..s
            },
        }
    }
}

/// At most `budget` tokens between `open` and `close` markers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ThinkLimit {
    pub open: TokenSeq,
    pub close: TokenSeq,
    pub budget: u32,
    /// Whether the answer starts inside a block.
    pub inside: bool,
}

/// Where an answer stands against its limit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Thought {
    pub inside: bool,
    /// Tokens strictly inside blocks so far.
    pub spent: u32,
    /// Whether the last id closed a block past the budget.
    pub cut: bool,
    /// Recent token ids for multi-token marker matching.
    pub tail: [u32; 4],
    pub tail_len: u8,
}

impl ThinkLimit {
    /// The place before the first answer token.
    pub fn start(&self) -> Thought {
        let inside = self.inside;
        Thought {
            inside,
            ..Thought::default()
        }
    }

    /// The place after `id`.
    pub fn after(&self, t: Thought, id: u32) -> Thought {
        let (tail, tail_len) = push_tail(t.tail, t.tail_len, id);
        let mark = if t.inside { self.close } else { self.open };
        let (inside, spent) = (t.inside, t.spent);
        match mark.matched(&tail, tail_len) {
            true => {
                let cut = inside && spent >= self.budget;
                Thought {
                    inside: !inside,
                    spent,
                    cut,
                    ..Thought::default()
                }
            }
            false => {
                let spent = spent + u32::from(inside);
                Thought {
                    spent,
                    cut: false,
                    tail,
                    tail_len,
                    ..t
                }
            }
        }
    }

    /// The place after `reply`.
    pub fn of(&self, reply: &[u32]) -> Thought {
        reply.iter().fold(self.start(), |t, &id| self.after(t, id))
    }

    /// Whether the limit holds back ids at `t`.
    pub fn binds(&self, t: Thought) -> bool {
        t.spent >= self.budget
    }

    /// Bound: next `close` inside, else final `open` and `stop`.
    pub fn narrow(
        &self,
        t: Thought,
        allowed: Option<&Allowed>,
        words: Option<usize>,
        stop: &[u32],
    ) -> Option<Allowed> {
        if !self.binds(t) {
            return None;
        }
        let base = allowed.unwrap_or(&Allowed::Any);
        if t.inside {
            let p = self.close.prefix_in(&t.tail, t.tail_len);
            let next = self.close.ids[p.min(usize::from(self.close.len).saturating_sub(1))];
            // A guide that forbids `next` keeps its set.
            return Some(if base.allows(next) {
                Allowed::One(next)
            } else {
                base.clone()
            });
        }
        let open_len = usize::from(self.open.len);
        let ban_open = open_len > 0 && self.open.prefix_in(&t.tail, t.tail_len) == open_len - 1;
        match (ban_open, t.cut) {
            (true, true) => Some(
                base.ban(&[self.open.ids[open_len - 1]], words)
                    .ban(stop, words),
            ),
            (true, false) => Some(base.ban(&[self.open.ids[open_len - 1]], words)),
            (false, true) => Some(base.ban(stop, words)),
            (false, false) => None,
        }
    }
}

/// Splits interleaved dual-drafter tap rows into DFlash and MTP slices.
pub fn split_taps(
    taps: &[f32],
    rows: usize,
    d_width: usize,
    m_width: usize,
) -> (Vec<f32>, Vec<f32>) {
    let total = d_width + m_width;
    let mut d_out = Vec::with_capacity(rows * d_width);
    let mut m_out = Vec::with_capacity(rows * m_width);
    for r in 0..rows {
        let base = r * total;
        d_out.extend_from_slice(&taps[base..base + d_width]);
        m_out.extend_from_slice(&taps[base + d_width..base + total]);
    }
    (d_out, m_out)
}

/// Reads column slice `[col_off..col_off + width)` from each device row.
pub fn read_dev_cols(
    runner: &dyn Run,
    slot: tessera_lower::Slot,
    rows: usize,
    stride: usize,
    col_off: usize,
    width: usize,
) -> Result<Vec<f32>, Error> {
    if rows == 0 {
        return Ok(Vec::new());
    }
    let slice = |off: usize, len: usize| tessera_lower::Slot {
        offset: slot.offset + off * 4,
        len,
        dims: 1,
        shape: [len as u32, 0, 0, 0],
        ..slot
    };
    if rows == 1 || width * 2 >= stride {
        let t = runner.read(slice(col_off, (rows - 1) * stride + width))?;
        let raw = t.floats().map_err(tessera_run::Error::from)?;
        if rows == 1 {
            return Ok(raw[..width].to_vec());
        }
        return Ok((0..rows)
            .flat_map(|r| raw[r * stride..r * stride + width].iter().copied())
            .collect());
    }
    let mut out = Vec::with_capacity(rows * width);
    for r in 0..rows {
        let t = runner.read(slice(r * stride + col_off, width))?;
        out.extend_from_slice(t.floats().map_err(tessera_run::Error::from)?);
    }
    Ok(out)
}

/// Copies device rows into `dst` and pads tail to `pad_to`.
pub fn copy_pad_rows(
    runner: &mut dyn Run,
    dst: tessera_lower::Slot,
    src: u64,
    (dst_row, rows, pad_to, width): (usize, usize, usize, usize),
) -> Result<(), Error> {
    if dst.form.block() != 1 || !matches!(dst.form.name(), "f32" | "bf16" | "u32") {
        return Err(tessera_run::Error::InputShape(0).into());
    }
    let rb = width * dst.form.bytes(1);
    runner.copy_from(dst, dst_row * rb, src, rows * rb)?;
    let (tail, mut have) = (dst_row + rows - 1, 1usize);
    if pad_to > tail + 1 {
        let addr = runner
            .address(dst)
            .ok_or(tessera_run::Error::Unaddressed(0))?
            + (tail * rb) as u64;
        while tail + have < pad_to {
            let chunk = have.min(pad_to - tail - have);
            runner.copy_from(dst, (tail + have) * rb, addr, chunk * rb)?;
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
