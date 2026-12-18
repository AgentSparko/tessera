//! Per-slot recurrent checkpoints for stateful prefix reuse.

use crate::kept::{FIRST_BUCKET, Kept, PROMPT_END};
use crate::{Error, ExactAdopt, Head, Hooks, SnapTrack};
use tessera_engine_comm::{Reader, Writer};
use tessera_kv::{PageCopy, RunId};

/// COW page copies: page, copy, and sparse flag.
type Copies = Vec<(usize, PageCopy, Option<bool>)>;

/// Retained exact-tail run with optional boundary checkpoints.
pub(crate) struct ExactSlot {
    pub(crate) run: RunId,
    pub(crate) tail: Vec<u128>,
    pub(crate) snaps: Vec<(usize, u32)>,
    pub(crate) kept_at: u64,
    pub(crate) floor: usize,
}

/// Longest prefix within `limit` plus `drop` tokens. Tail wins ties.
pub(crate) fn match_exact(
    entry: &ExactSlot,
    prompt: &[u128],
    limit: usize,
    drop: usize,
    stride: usize,
) -> Option<(usize, Option<u32>)> {
    let mut best: Option<(usize, Option<u32>)> = None;
    let len = entry.tail.len().saturating_sub(drop);
    if len > 0 && len <= limit && prompt.starts_with(&entry.tail) {
        best = Some((len, None));
    }
    if stride > 0 {
        let cap = entry
            .tail
            .len()
            .min(prompt.len())
            .min(limit.saturating_add(drop));
        let mut lcp = 0;
        while lcp < cap && entry.tail[lcp] == prompt[lcp] {
            lcp += 1;
        }
        let p = lcp
            .saturating_sub(drop)
            .checked_div(stride)
            .map_or(0, |q| q * stride);
        if p >= crate::EXACT_TAIL_SPLIT && p >= entry.floor && best.is_none_or(|(b, _)| p > b) {
            best = Some((p, None));
        }
    }
    for &(p, id) in &entry.snaps {
        if p <= limit
            && p + drop <= entry.tail.len()
            && prompt.starts_with(&entry.tail[..p + drop])
            && best.is_none_or(|(b, bs)| (p, false) > (b, bs.is_none()))
        {
            best = Some((p, Some(id)));
        }
    }
    best
}

impl ExactAdopt {
    /// Host snapshot IDs of `slot` the adopted answer still reads.
    pub fn keep(&self) -> Vec<u32> {
        if self.source_slot != self.slot {
            return Vec::new();
        }
        self.snaps
            .iter()
            .map(|s| s.1)
            .chain(self.restored)
            .collect()
    }
}

impl Kept {
    /// Host snapshot IDs `slot`'s kept exact tail reads.
    pub fn snap_ids(&self, slot: u32) -> Vec<u32> {
        let tail = self.exact[slot as usize].as_ref();
        tail.map_or_else(Vec::new, |e| e.snaps.iter().map(|s| s.1).collect())
    }

    /// Takes `slot`'s exact tail and marks its landmarks to release.
    pub(crate) fn take_tail(&mut self, slot: u32) -> Option<crate::kept::ExactSlot> {
        let tail = self.exact[slot as usize].take();
        self.gone.extend(tail.as_ref().map(|_| slot));
        tail
    }

    /// Returns idle slots of taken or evicted tails.
    pub fn take_gone(&mut self) -> Vec<u32> {
        let mut gone = std::mem::take(&mut self.gone);
        for (slot, tail) in self.exact.iter_mut().enumerate() {
            if tail.as_ref().is_some_and(|e| !self.pool.is_retained(e.run)) {
                *tail = None;
                gone.push(slot as u32);
            }
        }
        // A slot in use again owns its landmarks.
        gone.retain(|&s| self.runs[s as usize].is_none() && self.exact[s as usize].is_none());
        gone.sort_unstable();
        gone.dedup();
        gone
    }

    /// A stamp after every kept tail's, for retirement order.
    pub(crate) fn next_stamp(&self) -> u64 {
        self.exact
            .iter()
            .flatten()
            .fold(0, |m, e| m.max(e.kept_at + 1))
    }

    /// The least wanted idle host snapshot: slot, position and ID.
    fn idle_snap(&self) -> Option<(usize, usize, u32)> {
        // Landmarks before prompt ends, then oldest tails, shallow positions first.
        let mut pick: Option<(bool, u64, usize, usize, u32)> = None;
        for (slot, tail) in self.exact.iter().enumerate() {
            let Some(tail) = tail else {
                continue;
            };
            for &(pos, id) in &tail.snaps {
                let key = (id < FIRST_BUCKET, tail.kept_at, slot, pos, id);
                if id >= PROMPT_END && pick.is_none_or(|p| key < p) {
                    pick = Some(key);
                }
            }
        }
        pick.map(|(_, _, slot, pos, id)| (slot, pos, id))
    }

    /// Drops the least wanted idle host snapshot, returning its slot.
    pub(crate) fn drop_idle_snap(&mut self) -> Option<u32> {
        let (slot, pos, id) = self.idle_snap()?;
        let tail = self.exact[slot].as_mut().expect("idle tail");
        tail.snaps.retain(|&snap| snap != (pos, id));
        Some(slot as u32)
    }

    /// Clears `slot`'s unkept host snapshots, then idle ones past `room`.
    pub fn release<T: ?Sized>(
        &mut self,
        target: &mut T,
        slot: u32,
        room: fn(&mut T, usize) -> bool,
        clear: fn(&mut T, u32, &[u32]),
    ) {
        clear(target, slot, &self.snap_ids(slot));
        // Tails the pool evicted keep none.
        for gone in self.take_gone() {
            clear(target, gone, &[]);
        }
        // Idle copies yield until every slot has room for one.
        let slots = self.runs.len();
        while self.idle_snap().is_some() && !room(target, slots) {
            let idle = self.drop_idle_snap().expect("idle snapshot");
            clear(target, idle, &self.snap_ids(idle));
        }
    }
}

/// Host snapshots of room a save of `id` needs.
pub fn snap_need(id: u32, slots: usize) -> usize {
    match id {
        0..PROMPT_END => 0,
        PROMPT_END..FIRST_BUCKET => 1,
        // A landmark leaves each slot room for a prompt end.
        _ => slots + 1,
    }
}

/// Once `slot` retires, clears host snapshots no kept tail reads.
pub fn release_snaps(target: &mut dyn Hooks, kept: Option<&mut Kept>, slot: u32) {
    let Some(kept) = kept else {
        return target.clear_state_snaps(slot, &[]);
    };
    kept.release(
        target,
        slot,
        |t, n| t.snap_room(n),
        |t, s, keep| t.clear_state_snaps(s, keep),
    );
}

/// Recurrent checkpoints of each slot's live answer.
#[derive(Clone, Debug, Default)]
pub struct SlotSnaps(Vec<SnapTrack>);

impl SlotSnaps {
    pub fn new(slots: usize) -> Self {
        Self(vec![SnapTrack::default(); slots])
    }

    /// Restores `adopt`'s state into `slot`, seeds PLE, and tracks checkpoints.
    pub fn adopt(
        &mut self,
        target: &mut dyn Hooks,
        slot: u32,
        adopt: ExactAdopt,
        prefix: &[u32],
    ) -> Result<(), Error> {
        target.clear_state_snaps(slot, &adopt.keep());
        if let Some(snap) = adopt.restored
            && !target.restore_state(slot, adopt.source_slot, snap)?
        {
            return Err(Error::RowPlace);
        }
        if !prefix.is_empty() {
            target.seed_ple(slot, prefix);
        }
        self.0[slot as usize] = SnapTrack::adopted(adopt.snaps, adopt.restored);
        Ok(())
    }

    /// Checkpoint tracker currently held by `slot`.
    pub fn track(&self, slot: u32) -> &SnapTrack {
        &self.0[slot as usize]
    }

    /// When `on`, saves `slot` state at `end` of `n` rows.
    pub fn save(
        &mut self,
        on: bool,
        target: &mut dyn Hooks,
        slot: u32,
        (end, n): (usize, usize),
    ) -> Result<(), Error> {
        self.save_forced(on, target, slot, (end, n), false)
    }

    /// Saves `slot` state, treating forced coalesce cuts as best-effort.
    pub fn save_cut(
        &mut self,
        on: bool,
        target: &mut dyn Hooks,
        slot: u32,
        pos: (usize, usize),
        cuts: &mut Vec<usize>,
        has_waiting: bool,
    ) -> Result<(), Error> {
        let forced = crate::take_cut(cuts, pos.0) && has_waiting;
        self.save_forced(on, target, slot, pos, forced)
    }

    /// Saves `slot` state, forcing a durable host landmark when `forced`.
    pub fn save_forced(
        &mut self,
        on: bool,
        target: &mut dyn Hooks,
        slot: u32,
        (end, n): (usize, usize),
        forced: bool,
    ) -> Result<(), Error> {
        let track = &mut self.0[slot as usize];
        if !on || end == 0 {
            return Ok(());
        }
        let id = track.pick_or_force(end, n, forced);
        let saved = if forced {
            target.copy_state(slot, id, true).unwrap_or(false)
        } else {
            target.copy_state(slot, id, true)?
        };
        if saved {
            track.record(end, id);
        }
        Ok(())
    }

    /// Takes `slot`'s `(position, snap_id)` checkpoints.
    pub fn take(&mut self, slot: u32) -> Vec<(usize, u32)> {
        std::mem::take(&mut self.0[slot as usize]).into_snaps()
    }
}

/// Recurrent-state or PLE op replayed on followers before a launch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StateOp {
    /// Saves `slot`'s recurrent state into `snap`.
    Save(u32, u32),
    /// Restores `src`'s `snap` recurrent state into `dst`.
    Restore(u32, u32, u32),
    /// Drops `slot`'s host landmark snapshots outside `keep`.
    Clear(u32, Vec<u32>),
    /// Seeds `slot`'s PLE token history with `prefix`.
    SeedPle(u32, Vec<u32>),
    /// Hints `slot`'s next contiguous PLE chunk from `pos0`.
    HintPle(u32, u32, Vec<u32>),
}

/// Whether every slot and snapshot id in `ops` is valid.
pub(crate) fn state_ops_in_range(ops: &[StateOp], slots: usize) -> bool {
    ops.iter().all(|op| match *op {
        StateOp::Save(s, snap) => (s as usize) < slots && snap != u32::MAX,
        StateOp::Restore(d, s, snap) => {
            (d as usize) < slots && (s as usize) < slots && snap != u32::MAX
        }
        StateOp::Clear(s, _) | StateOp::SeedPle(s, _) => (s as usize) < slots,
        StateOp::HintPle(s, pos0, ref tokens) => {
            (s as usize) < slots
                && u32::try_from(tokens.len()).is_ok_and(|n| n > 0 && pos0.checked_add(n).is_some())
        }
    })
}

/// Validates `ops` bounds and simulates `Restore` availability via `has_snap`.
pub fn state_ops_fit<const N: usize>(
    ops: &[StateOp],
    slots: usize,
    has_snap: Option<&dyn Fn(u32, u32, u32) -> bool>,
) -> bool {
    if !state_ops_in_range(ops, slots) {
        return false;
    }
    let Some(has_snap) = has_snap else {
        return true;
    };
    ops.iter().enumerate().all(|(i, op)| {
        let StateOp::Restore(dst, src, id) = *op else {
            return true;
        };
        for prev in ops[..i].iter().rev() {
            match prev {
                StateOp::Save(s, snap) if *s == src && *snap == id => return true,
                StateOp::Clear(s, keep)
                    if *s == src && (id as usize) >= N && !keep.contains(&id) =>
                {
                    return false;
                }
                _ => {}
            }
        }
        has_snap(dst, src, id)
    })
}

/// Validates picks and head payloads against launch geometry.
pub fn check_launch_head(
    rows: usize,
    picks: &[u32],
    head: &Head,
    words: Option<usize>,
    edit_cap: Option<usize>,
) -> Result<(), crate::Error> {
    if picks.len() > rows || picks.iter().any(|&p| p as usize >= rows) {
        return Err(crate::Error::Rows);
    }
    match head {
        Head::Full(None) => Ok(()),
        Head::Full(Some(bits)) => {
            let w = words.ok_or(crate::Error::Mask)?;
            (picks.len().checked_mul(w) == Some(bits.len()))
                .then_some(())
                .ok_or(crate::Error::Mask)
        }
        Head::Sparse(ids, k) => {
            let ok = *k > 0 && !picks.is_empty() && picks.len().checked_mul(*k) == Some(ids.len());
            ok.then_some(()).ok_or(crate::Error::Scores)
        }
        Head::Edited(bits, edits, k) => {
            let w = words.ok_or(crate::Error::Mask)?;
            let cap = edit_cap.is_some_and(|c| *k <= c);
            let ok = cap
                && *k > 0
                && !picks.is_empty()
                && picks.len().checked_mul(w) == Some(bits.len())
                && picks.len().checked_mul(3).and_then(|n| n.checked_mul(*k)) == Some(edits.len());
            ok.then_some(()).ok_or(crate::Error::Mask)
        }
    }
}

/// Word count needed by `encode_state_ops`.
pub(crate) fn state_op_words(ops: &[StateOp]) -> usize {
    1 + ops.iter().fold(0, |acc, op| {
        acc + match op {
            StateOp::Save(..) => 3,
            StateOp::Restore(..) => 4,
            StateOp::Clear(_, keep) => 3 + keep.len(),
            StateOp::SeedPle(_, prefix) => 3 + prefix.len(),
            StateOp::HintPle(_, _, tokens) => 4 + tokens.len(),
        }
    })
}

/// Encodes recurrent-state and PLE ops for follower ranks.
pub(crate) fn encode_state_ops(words: &mut Writer, ops: &[StateOp]) {
    words.u32(ops.len() as u32);
    for op in ops {
        match op {
            StateOp::Save(slot, snap) => words.u32(0).u32(*slot).u32(*snap),
            StateOp::Restore(dst, src, snap) => words.u32(1).u32(*dst).u32(*src).u32(*snap),
            StateOp::Clear(slot, keep) => words.u32(2).u32(*slot).u32s(keep),
            StateOp::SeedPle(slot, prefix) => words.u32(3).u32(*slot).u32s(prefix),
            StateOp::HintPle(slot, pos0, tokens) => words.u32(4).u32(*slot).u32(*pos0).u32s(tokens),
        };
    }
}

/// Encodes a tagged `STATE_OPS` frame for follower ranks.
pub fn encode_state_frame(tag: u32, ops: &[StateOp]) -> Vec<u8> {
    let mut w = Writer(Vec::with_capacity((1 + state_op_words(ops)) * 4));
    w.u32(tag);
    encode_state_ops(&mut w, ops);
    w.0
}

/// Decodes a `STATE_OPS` payload with no trailing bytes.
pub fn decode_state_frame(bytes: &[u8]) -> Option<Vec<StateOp>> {
    let mut r = Reader(bytes);
    decode_state_ops(&mut r).filter(|_| r.0.is_empty())
}

/// Decodes recurrent-state and PLE ops from `words`.
pub(crate) fn decode_state_ops(words: &mut Reader<'_>) -> Option<Vec<StateOp>> {
    let n = words.u32()? as usize;
    let mut out = Vec::with_capacity(n.min(words.0.len() / 12));
    for _ in 0..n {
        out.push(match words.u32()? {
            0 => StateOp::Save(words.u32()?, words.u32()?),
            1 => StateOp::Restore(words.u32()?, words.u32()?, words.u32()?),
            2 => StateOp::Clear(words.u32()?, words.u32s()?),
            3 => StateOp::SeedPle(words.u32()?, words.u32s()?),
            4 => StateOp::HintPle(words.u32()?, words.u32()?, words.u32s()?),
            _ => return None,
        });
    }
    Some(out)
}

/// Encodes COW page copies for follower ranks.
fn encode_copies(words: &mut Writer, copies: &[(usize, PageCopy, Option<bool>)]) {
    words.u32(copies.len() as u32);
    for &(page, c, sparse) in copies {
        let sp = sparse.map_or(0, |b| 1 + u32::from(b));
        let w = words.u32(page as u32).u32(c.from).u32(c.to);
        w.u32(c.rows as u32).u32(sp);
    }
}

/// Decodes COW page copies from `words`.
fn decode_copies(words: &mut Reader<'_>) -> Option<Copies> {
    let n = words.u32()? as usize;
    let mut out = Vec::with_capacity(n.min(words.0.len() / 20));
    for _ in 0..n {
        let page = words.u32()? as usize;
        let from = words.u32()?;
        let to = words.u32()?;
        let rows = words.u32()? as usize;
        let sparse = match words.u32()? {
            0 => None,
            1 => Some(false),
            2 => Some(true),
            _ => return None,
        };
        out.push((page, PageCopy { from, to, rows }, sparse));
    }
    Some(out)
}

/// One launch from rank 0.
pub struct ToldLaunch {
    pub rows: Vec<crate::Row>,
    pub picks: Vec<u32>,
    pub head: Head,
    pub wants: tessera_lower::Wants,
    pub patches: Vec<(u32, Vec<u32>)>,
    pub copies: Copies,
    pub state_ops: Vec<StateOp>,
}

/// Encodes `head` into `w` for follower ranks.
pub fn encode_head(w: &mut Writer, head: &Head) {
    match head {
        Head::Full(None) => w.u32(0),
        Head::Full(Some(masks)) => w.u32(1).u32s(masks),
        Head::Sparse(ids, k) => w.u32(2).u32(*k as u32).u32s(ids),
        Head::Edited(masks, edits, k) => w.u32(3).u32(*k as u32).u32s(masks).u32s(edits),
    };
}

/// Decodes a `Head` written by `encode_head`.
pub fn decode_head(r: &mut Reader) -> Option<Head> {
    match r.u32()? {
        0 => Some(Head::Full(None)),
        1 => Some(Head::Full(Some(r.u32s()?))),
        2 => {
            let k = r.u32()? as usize;
            let ids = r.u32s()?;
            (k > 0 && ids.len().is_multiple_of(k)).then_some(Head::Sparse(ids, k))
        }
        3 => {
            let k = r.u32()? as usize;
            let (masks, edits) = (r.u32s()?, r.u32s()?);
            (k > 0 && edits.len().is_multiple_of(3 * k)).then_some(Head::Edited(masks, edits, k))
        }
        _ => None,
    }
}

/// Launch words: head, wants, patches, copies, state ops, rows, picks.
pub fn encode_launch(
    rows: &[crate::Row],
    picks: &[u32],
    head: &Head,
    wants: tessera_lower::Wants,
    patches: &[(u32, &[u32])],
    copies: &[(usize, PageCopy, Option<bool>)],
    state_ops: &[StateOp],
) -> Vec<u8> {
    let (tag, k, list, edits): (u32, usize, &[u32], &[u32]) = match head {
        Head::Full(None) => (0, 0, &[], &[]),
        Head::Full(Some(masks)) => (1, 0, masks, &[]),
        Head::Sparse(ids, k) => (2, *k, ids, &[]),
        Head::Edited(masks, edits, k) => (3, *k, masks, edits),
    };
    let pwords: usize = patches.iter().map(|(_, v)| 2 + v.len()).sum();
    let count = 9
        + pwords
        + copies.len() * 5
        + state_op_words(state_ops)
        + rows.len() * 3
        + picks.len()
        + list.len()
        + edits.len();
    let mut words = Writer(Vec::with_capacity(count * 4));
    words.u32(tag).u32(k as u32).u32(wants.0);
    crate::lanes::encode_patches(&mut words, patches);
    encode_copies(&mut words, copies);
    encode_state_ops(&mut words, state_ops);
    words.u32((rows.len() * 3) as u32);
    for r in rows {
        words.u32(r.slot).u32(r.token).u32(r.position);
    }
    words.u32s(picks).u32s(list).u32s(edits);
    words.0
}

/// The launch `bytes` hold, if they hold one.
pub fn decode_launch(bytes: &[u8]) -> Option<ToldLaunch> {
    let mut words = Reader(bytes);
    let (tag, k, wants) = (
        words.u32()?,
        words.u32()?,
        tessera_lower::Wants(words.u32()?, false),
    );
    let patches = crate::lanes::decode_patches(&mut words)?;
    let copies = decode_copies(&mut words)?;
    let state_ops = decode_state_ops(&mut words)?;
    let count = words.u32()? as usize;
    if count == 0 || !count.is_multiple_of(3) {
        return None;
    }
    let mut raw = Reader(words.take(count.checked_mul(4)?)?);
    let mut rows = Vec::with_capacity(count / 3);
    for _ in 0..count / 3 {
        rows.push(crate::Row {
            slot: raw.u32()?,
            token: raw.u32()?,
            position: raw.u32()?,
        });
    }
    let (picks, list, edits) = (words.u32s()?, words.u32s()?, words.u32s()?);
    if !words.0.is_empty()
        || picks.len() > rows.len()
        || picks.iter().any(|&p| p as usize >= rows.len())
    {
        return None;
    }
    let k = k as usize;
    let head = match tag {
        0 if k == 0 && list.is_empty() && edits.is_empty() => Head::Full(None),
        1 if k == 0 && edits.is_empty() => Head::Full(Some(list)),
        2 if k > 0
            && edits.is_empty()
            && !picks.is_empty()
            && picks.len().checked_mul(k) == Some(list.len()) =>
        {
            Head::Sparse(list, k)
        }
        3 if k > 0
            && !picks.is_empty()
            && picks.len().checked_mul(3).and_then(|n| n.checked_mul(k)) == Some(edits.len()) =>
        {
            Head::Edited(list, edits, k)
        }
        _ => return None,
    };
    Some(ToldLaunch {
        rows,
        picks,
        head,
        wants,
        patches,
        copies,
        state_ops,
    })
}
