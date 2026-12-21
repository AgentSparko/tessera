//! Votes and control payloads exchanged between ranks.

use crate::{Error, VisualPrompt, VisualSpan};
use tessera_engine_comm::{Reader, Transport, Writer};
use tessera_graph::{DType, DimName, Graph, Op, PathSeg, Size, Stage};
use tessera_kv::Move;
use tessera_run::{Error as RunError, sizer};

/// Plan availability and preference bits exchanged across ranks.
const CAN_OFF: u8 = 1;
const CAN_ON: u8 = 2;
const PREF_ON: u8 = 4;

/// Fast-path consensus votes when cached preference avoids double lowering.
pub const FAST_OFF: u8 = 1;
pub const FAST_ON: u8 = 2;
pub const NEED_BOTH: u8 = 3;

/// Coordinates `(headless, with_head)` plan selection across ranks before launch.
pub fn decide_plan(
    control: Option<&mut (dyn Transport + '_)>,
    off: Result<usize, Error>,
    on: Result<usize, Error>,
) -> Result<bool, Error> {
    let (vote, err) = match (off, on) {
        (Ok(h), Ok(w)) => (CAN_OFF | CAN_ON | if h > w { PREF_ON } else { 0 }, None),
        (Ok(_), Err(e @ Error::Lower(_))) => (CAN_OFF, Some(e)),
        (Err(e @ Error::Lower(_)), Ok(_)) => (CAN_ON, Some(e)),
        (Err(Error::Lower(_)), Err(e)) | (Err(e), _) | (_, Err(e)) => (0, Some(e)),
    };
    let votes = match control {
        Some(c) => byte_votes(c, vote)?,
        None => vec![vote],
    };
    let all = |bit| !votes.is_empty() && votes.iter().all(|v| v & bit != 0);
    match (all(CAN_OFF), all(CAN_ON)) {
        (true, true) => Ok(votes.iter().any(|v| v & PREF_ON != 0)),
        (false, true) => Ok(true),
        (true, false) => Ok(false),
        (false, false) => Err(err.unwrap_or_else(|| RunError::OutputsDisagree.into())),
    }
}

/// Each rank's one-byte vote, empty when any rank sent more.
pub fn byte_votes(c: &mut (dyn Transport + '_), vote: u8) -> Result<Vec<u8>, Error> {
    let parts = c.exchange(&[vote]).map_err(RunError::from)?;
    let one = |p: &Vec<u8>| (p.len() == 1).then(|| p[0]);
    Ok(parts
        .iter()
        .map(one)
        .collect::<Option<_>>()
        .unwrap_or_default())
}

/// Exchanges `part`, sending `[0]` on `Fit` so peers abort.
pub fn exchange_or_abort(control: &mut dyn Transport, part: &[u8]) -> Result<Vec<Vec<u8>>, Error> {
    let res = control.exchange(part);
    if matches!(res, Err(tessera_engine_comm::Error::Fit(_))) {
        let _ = control.exchange(&[0]);
    }
    let parts = res.map_err(RunError::from)?;
    (!parts.iter().any(|p| p.as_slice() == [0]))
        .then_some(parts)
        .ok_or(Error::Wire)
}

/// Encodes one rank's owned-attention vote and unified-RAM need.
pub fn encode_owned_vote(used: bool, min: usize, host: u64, need: u64) -> [u8; 21] {
    let mut msg = [0u8; 21];
    msg[0] = u8::from(used);
    msg[1..5].copy_from_slice(&u32::try_from(min).unwrap_or(u32::MAX).to_le_bytes());
    msg[5..13].copy_from_slice(&host.to_le_bytes());
    msg[13..21].copy_from_slice(&need.to_le_bytes());
    msg
}

/// Reduces owned-attention votes into `(all_attn, agreed_min, any_shared, fit)`.
pub fn merge_owned_votes(votes: &[Vec<u8>], host: u64) -> (bool, usize, bool, bool) {
    let all_attn = votes.iter().all(|v| v.first().copied() == Some(1));
    let (mut agreed, mut zero_min) = (0usize, false);
    let (mut shared, mut peers, mut sum) = (false, 0usize, 0u64);
    let mut seen = std::collections::HashSet::new();
    let u64_at = |v: &[u8], r: std::ops::Range<usize>| {
        v.get(r)
            .and_then(|s| s.try_into().ok())
            .map_or(0, u64::from_le_bytes)
    };
    for v in votes {
        let m = v
            .get(1..5)
            .and_then(|s| s.try_into().ok())
            .map_or(0, u32::from_le_bytes) as usize;
        zero_min |= m == 0;
        agreed = agreed.max(m);
        let (h, n) = (u64_at(v, 5..13), u64_at(v, 13..21));
        if n > 0 && !seen.insert(h) {
            shared = true;
        }
        if h == host && n > 0 {
            peers += 1;
            sum = sum.saturating_add(n);
        }
    }
    if zero_min {
        agreed = 0;
    }
    let total = sizer::host()[0];
    let fit = if peers > 1 && total > 0 {
        let avail = sizer::host_headroom();
        sum <= avail.saturating_sub((total / 10).min(avail / 10))
    } else {
        true
    };
    (all_attn, agreed, shared, fit)
}

/// Wire order of KV move kinds.
const MOVES: [Move; 4] = [Move::Promote, Move::Demote, Move::Depart, Move::Settle];

/// Encodes a KV move control message under `tag`.
pub fn encode_kv_moves(tag: u32, kind: Move, pairs: &[(u32, u32)]) -> Vec<u8> {
    let mut w = Writer(Vec::with_capacity(12 + pairs.len() * 8));
    w.u32(tag)
        .u32(MOVES.iter().position(|&m| m == kind).expect("a move kind") as u32)
        .u32(pairs.len() as u32);
    for &(vram, host) in pairs {
        w.u32(vram).u32(host);
    }
    w.0
}

/// Decodes a KV move payload past its tag.
pub fn decode_kv_moves(bytes: &[u8]) -> Option<(Move, Vec<(u32, u32)>)> {
    let mut r = Reader(bytes);
    let kind = *MOVES.get(r.u32()? as usize)?;
    let count = r.u32()? as usize;
    let mut pairs = Vec::new();
    for _ in 0..count {
        pairs.push((r.u32()?, r.u32()?));
    }
    (r.is_empty() && (kind == Move::Settle) == (count == 0)).then_some((kind, pairs))
}

/// Encodes a slot's visual prompt under `tag` with BF16 embeddings.
pub fn encode_visual(tag: u32, slot: u32, visual: Option<&VisualPrompt>) -> Vec<u8> {
    let Some(v) = visual else {
        let mut w = Writer(Vec::with_capacity(12));
        w.u32(tag).u32(slot).u32(0);
        return w.0;
    };
    let cap = 20 + v.spans.len() * 24 + v.embeddings.len() * 2;
    let mut w = Writer(Vec::with_capacity(cap));
    w.u32(tag)
        .u32(slot)
        .u32(1)
        .u32(v.hidden as u32)
        .u32(v.spans.len() as u32);
    for s in &v.spans {
        w.u32(s.pos)
            .u32(s.len)
            .u32(s.embed_off)
            .u32(s.grid_h)
            .u32(s.grid_w)
            .u32(s.row_stride);
    }
    w.u32(v.embeddings.len() as u32);
    for &x in &v.embeddings {
        w.raw(&tessera_graph::Bf16::from(x).0.to_le_bytes());
    }
    w.0
}

/// Decodes a visual prompt payload past its tag.
pub fn decode_visual(bytes: &[u8]) -> Option<(u32, Option<VisualPrompt>)> {
    let mut r = Reader(bytes);
    let slot = r.u32()?;
    if r.u32()? == 0 {
        return Some((slot, None));
    }
    let hidden = r.u32()? as usize;
    let n_spans = r.u32()? as usize;
    if n_spans > r.0.len() / 24 {
        return None;
    }
    let mut spans = Vec::with_capacity(n_spans);
    for _ in 0..n_spans {
        spans.push(VisualSpan {
            pos: r.u32()?,
            len: r.u32()?,
            embed_off: r.u32()?,
            grid_h: r.u32()?,
            grid_w: r.u32()?,
            row_stride: r.u32()?,
        });
    }
    let n_emb = r.u32()? as usize;
    let raw = r.take(n_emb.checked_mul(2)?)?;
    let mut embeddings = Vec::with_capacity(n_emb);
    for pair in raw.as_chunks::<2>().0 {
        embeddings.push(f32::from(tessera_graph::Bf16(u16::from_le_bytes(*pair))));
    }
    Some((
        slot,
        Some(VisualPrompt {
            embeddings,
            hidden,
            spans,
        }),
    ))
}

/// Fingerprints router-guard table digest, weights, and BOS shifts.
pub fn guard_fingerprint(g: &Graph) -> [u8; 8] {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |bytes: &[u8]| {
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    };
    let tag = DimName::named("Ds41GuardHash");
    for d in &g.dims {
        if d.name == tag
            && let Size::Fixed(v) = d.size
        {
            mix(&[2]);
            mix(&v.to_le_bytes());
        }
    }
    let mut has_guard = false;
    for w in &g.weights {
        if matches!(w.path.last(), Some(PathSeg::Field(f)) if f == "router_guard") {
            has_guard = true;
            mix(PathSeg::dotted(&w.path).as_bytes());
            mix(&[0xff]);
        }
    }
    if has_guard {
        mix(&[1]);
        for n in &g.nodes {
            if let Op::Row(r) = &n.op
                && let [Stage::Shift(s)] = r.0.as_slice()
                && let Some(&a) = n.args.first()
                && g.node(a).op == Op::Cast(DType::F32)
                && g.node(a)
                    .args
                    .first()
                    .is_some_and(|&src| !g.node(src).ty.dtype.is_float())
            {
                mix(&s.to_bits().to_le_bytes());
            }
        }
    }
    h.to_le_bytes()
}
