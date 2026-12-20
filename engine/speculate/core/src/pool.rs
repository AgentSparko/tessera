//! Collective KV pool growth, shrinking, and layout checks.

use crate::adaptive::ModeTokens;
use crate::admit::mode::Lone;
use crate::follow::{
    BATCH_GROW_TAG, bad_markers, capacity_err, decode_grow, decode_mode_tokens, encode_mode_tokens,
    fatal_of, lanes_sig, sync_eq, target_sig,
};
use crate::spec_len::SpecLen;
use crate::suffix::SuffixCfg;
use tessera_engine_comm::{Reader, Writer};
use tessera_engine_hooks::{Error, ExactAdopt, Hooks, Kept, Lanes, Request, Sink};

/// Paged drafter peer synchronized with target kept KV growth.
pub trait KeptPeer {
    fn peer_lanes(&self) -> Option<&Lanes>;
    fn peer_lanes_mut(&mut self) -> Option<&mut Lanes>;
    fn peer_min_pages(&self) -> usize;
    fn peer_max_pages(&self) -> usize;
    fn peer_resize(&mut self, target: usize) -> Result<usize, Error>;
    fn peer_copy_pages(
        &mut self,
        page: usize,
        copies: &[tessera_kv::PageCopy],
    ) -> Result<(), Error>;
}

impl KeptPeer for () {
    fn peer_lanes(&self) -> Option<&Lanes> {
        None
    }
    fn peer_lanes_mut(&mut self) -> Option<&mut Lanes> {
        None
    }
    fn peer_min_pages(&self) -> usize {
        0
    }
    fn peer_max_pages(&self) -> usize {
        usize::MAX
    }
    fn peer_resize(&mut self, target: usize) -> Result<usize, Error> {
        Ok(target)
    }
    fn peer_copy_pages(
        &mut self,
        _page: usize,
        _copies: &[tessera_kv::PageCopy],
    ) -> Result<(), Error> {
        Ok(())
    }
}

pub fn resizable_pages(lanes: Option<&Lanes>) -> Option<usize> {
    let l = lanes?;
    (!l.split() && !l.tiered()).then_some(l.pages())
}

pub fn peer_pages_if_resizable(peer: &impl KeptPeer) -> Option<Option<usize>> {
    match peer.peer_lanes() {
        Some(l) if l.split() || l.tiered() => None,
        Some(l) => Some(Some(l.pages())),
        None => Some(None),
    }
}

pub fn dual_max_pages(target: &dyn Hooks, peer: &impl KeptPeer) -> usize {
    let base = target.max_pool_pages();
    peer.peer_lanes()
        .map_or(base, |_| base.min(peer.peer_max_pages()))
}

/// Rejects incompatible target or peer pool layouts across ranks.
pub fn check_ranked_pool(
    target: &mut dyn Hooks,
    peer: &impl KeptPeer,
    shape: [usize; 18],
    local: Result<(), Error>,
) -> Result<(), Error> {
    if target.rank().is_none() {
        return local;
    }
    let t_sig = lanes_sig(target.lanes());
    let p_sig = lanes_sig(peer.peer_lanes());
    let base = target_sig(target);
    let mut same = true;
    for v in t_sig.into_iter().chain(p_sig).chain(base).chain(shape) {
        same &= sync_eq(target, v)?;
    }
    let ok = target.sync_min(usize::from(local.is_ok() && same))? > 0;
    if ok {
        Ok(())
    } else {
        Err(local.err().unwrap_or(Error::Rows))
    }
}

pub fn sync_flag(target: &mut dyn Hooks, ranked: bool, ok: bool) -> Result<bool, Error> {
    if ranked {
        Ok(target.sync_min(usize::from(ok))? > 0)
    } else {
        Ok(ok)
    }
}

fn sync_max(target: &mut dyn Hooks, ranked: bool, val: usize) -> Result<usize, Error> {
    if !ranked {
        return Ok(val);
    }
    let cap = u32::MAX as usize;
    Ok(cap - target.sync_min(cap.saturating_sub(val.min(cap)))?)
}

fn apply_dual_resize(
    target: &mut dyn Hooks,
    peer: &mut impl KeptPeer,
    (t_cur, t_new): (usize, usize),
    p_plan: Option<(usize, usize)>,
    ranked: bool,
) -> Result<bool, Error> {
    let t_res = target.resize_kv_pool(t_new);
    let t_ok = t_res.as_ref().is_ok_and(|&g| g == t_new);
    let t_fatal = t_res.as_ref().is_err_and(|e| !capacity_err(e));
    let t_agreed = sync_flag(target, ranked, t_ok)?;
    let t_no_fatal = sync_flag(target, ranked, !t_fatal)?;
    if !t_agreed {
        let restored = if t_res.as_ref().is_ok_and(|&g| g != t_cur) {
            t_cur > 0 && target.resize_kv_pool(t_cur).is_ok_and(|g| g == t_cur)
        } else {
            true
        };
        if !sync_flag(target, ranked, restored)? {
            return Err(Error::Run(tessera_run::Error::Inconsistent));
        }
        if !t_no_fatal {
            return Err(fatal_of(t_res));
        }
        return Ok(false);
    }
    if let Some((p_cur, p_new)) = p_plan {
        let p_res = peer.peer_resize(p_new);
        let p_ok = p_res.as_ref().is_ok_and(|&g| g == p_new);
        let p_fatal = p_res.as_ref().is_err_and(|e| !capacity_err(e));
        let p_agreed = sync_flag(target, ranked, p_ok)?;
        let p_no_fatal = sync_flag(target, ranked, !p_fatal)?;
        if !p_agreed {
            let t_back = t_cur > 0 && target.resize_kv_pool(t_cur).is_ok_and(|g| g == t_cur);
            let p_back = if p_res.as_ref().is_ok_and(|&g| g != p_cur) {
                p_cur > 0 && peer.peer_resize(p_cur).is_ok_and(|g| g == p_cur)
            } else {
                true
            };
            if !sync_flag(target, ranked, t_back && p_back)? {
                return Err(Error::Run(tessera_run::Error::Inconsistent));
            }
            if !p_no_fatal {
                return Err(fatal_of(p_res));
            }
            return Ok(false);
        }
    }
    Ok(true)
}

/// Grows target and peer KV pools in lockstep.
pub fn dual_grow_pool(
    target: &mut dyn Hooks,
    kept: &mut Option<Kept>,
    peer: &mut impl KeptPeer,
    (min_pages, pct): (usize, usize),
    sync: bool,
) -> Result<bool, Error> {
    let ranked = sync && target.rank().is_some();
    let eligible = resizable_pages(target.lanes()).zip(peer_pages_if_resizable(peer));
    if !sync_flag(target, ranked, eligible.is_some())? {
        return Ok(false);
    }
    let (t_pages, p_pages) = eligible.expect("agreed eligible");
    let local_max = dual_max_pages(target, peer);
    let max = if ranked {
        target.sync_min(local_max)?
    } else {
        local_max
    };
    let want = kept
        .as_ref()
        .and_then(|k| k.grow_target(min_pages, max, pct));
    let (t_min, t_max) = (target.min_pool_pages(), target.max_pool_pages());
    let Some((_, goal)) = (if ranked {
        let agreed = target.sync_min(want.map_or(0, |(_, t)| t))?;
        if agreed == 0 {
            return Ok(false);
        }
        let ok = want.is_some_and(|(c, t)| {
            t == agreed && t > c && t_pages < t && t_pages >= t_min && t >= t_min && t <= t_max
        });
        if !sync_flag(target, true, ok)? {
            return Ok(false);
        }
        want
    } else {
        want.filter(|&(c, t)| t > c && t_pages < t && t_pages >= t_min && t >= t_min && t <= t_max)
    }) else {
        return Ok(false);
    };
    let has_peer = sync_flag(target, ranked, p_pages.is_some())?;
    let no_peer = sync_flag(target, ranked, p_pages.is_none())?;
    if !has_peer && !no_peer {
        return Ok(false);
    }
    let p_plan = if has_peer {
        let p_cur = p_pages.expect("agreed peer");
        let p_target = sync_max(target, ranked, goal.max(peer.peer_min_pages()))?;
        let p_skip = p_cur >= goal;
        let p_need = !p_skip && p_cur < p_target && p_target <= peer.peer_max_pages();
        if sync_flag(target, ranked, p_skip)? {
            None
        } else if sync_flag(target, ranked, p_need)? {
            Some((p_cur, p_target))
        } else {
            return Ok(false);
        }
    } else {
        None
    };
    if !apply_dual_resize(target, peer, (t_pages, goal), p_plan, ranked)? {
        return Ok(false);
    }
    if let Some(k) = kept {
        k.expand(goal);
    }
    Ok(true)
}

/// Shrinks idle target and peer pools in lockstep.
pub fn dual_shrink_pool_raw(
    target: &mut dyn Hooks,
    kept: &mut Option<Kept>,
    peer: &mut impl KeptPeer,
    keep: usize,
    idle: bool,
) -> Result<(), Error> {
    let ranked = target.rank().is_some();
    let eligible = resizable_pages(target.lanes()).zip(peer_pages_if_resizable(peer));
    if !sync_flag(target, ranked, eligible.is_some())? {
        return Ok(());
    }
    let (t_pages, p_pages) = eligible.expect("agreed eligible");
    let (t_min, t_max) = (target.min_pool_pages(), target.max_pool_pages());
    let floor = sync_max(target, ranked, t_min)?;
    let cur = kept.as_ref().map_or(0, Kept::pool_pages);
    let want = idle
        && kept.as_ref().is_some_and(|k| k.oversized(floor, keep))
        && floor < cur
        && floor < t_pages
        && floor >= t_min
        && floor <= t_max
        && t_pages <= t_max;
    if !sync_flag(target, ranked, want)? {
        return Ok(());
    }
    let has_peer = sync_flag(target, ranked, p_pages.is_some())?;
    let no_peer = sync_flag(target, ranked, p_pages.is_none())?;
    if !has_peer && !no_peer {
        return Ok(());
    }
    let p_plan = if has_peer {
        let p_cur = p_pages.expect("agreed peer");
        let p_floor = sync_max(target, ranked, floor.max(peer.peer_min_pages()))?;
        let p_skip = p_cur == p_floor;
        let p_will = !p_skip
            && p_cur > p_floor
            && p_floor <= peer.peer_max_pages()
            && p_cur <= peer.peer_max_pages();
        if sync_flag(target, ranked, p_skip)? {
            None
        } else if sync_flag(target, ranked, p_will)? {
            Some((p_cur, p_floor))
        } else {
            return Ok(());
        }
    } else {
        None
    };
    if !apply_dual_resize(target, peer, (t_pages, floor), p_plan, ranked)? {
        return Ok(());
    }
    if let Some(k) = kept {
        let _ = k.shrink(floor);
    }
    Ok(())
}

/// Batch knobs rank 0 sends with each round.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Policy {
    pub chunk: usize,
    /// Prompt row cap while answers decode, zero when unset.
    pub prefill_rows: usize,
    pub pool: [usize; 2],
    pub lone: Lone,
    /// The MTP depth probe interval, zero when off or absent.
    pub probe: usize,
    pub suffix: SuffixCfg,
    pub gumbel: bool,
    /// Verify redraws from residual weights, not plain draws.
    pub residual: bool,
    /// Optional proposal temperature cap in millitemps (`0` = disabled).
    pub draft_temp_cap_milli: usize,
    /// True when `spec:draft_mode = 1` bypasses model drafting.
    pub draft_off: bool,
    /// Spare KV rows required before admitting when busy.
    pub headroom: usize,
    /// Multi-block cached-KV chaining config `[blocks, conf_pct, refill]`.
    pub chain_cfg: [usize; 3],
}

impl Policy {
    pub fn encode(&self, w: &mut Writer) {
        let [grow, keep] = self.pool;
        let head = [
            self.chunk,
            grow,
            keep,
            self.lone.least,
            self.lone.near,
            self.probe,
        ];
        self.suffix.encode_batch(
            w,
            head,
            usize::from(self.gumbel) | (usize::from(self.residual) << 1),
            self.draft_temp_cap_milli,
            self.draft_off,
            self.prefill_rows,
        );
        w.u64(self.headroom as u64);
        let [blocks, conf, refill] = self.chain_cfg;
        let packed = (blocks.clamp(1, 3) as u32)
            | ((conf.min(100) as u32) << 8)
            | ((u32::from(refill != 0)) << 16);
        w.u32(packed);
    }

    pub fn decode(r: &mut Reader) -> Option<Self> {
        let (
            [chunk, grow, keep, least, near, probe],
            suffix,
            flags,
            draft_temp_cap_milli,
            draft_off,
            prefill_rows,
        ) = SuffixCfg::decode_batch(r)?;
        let (gumbel, residual) = (flags & 1 != 0, flags & 2 != 0);
        let headroom = usize::try_from(r.u64()?).ok()?;
        let packed = r.u32()?;
        let blocks = (packed & 0xff) as usize;
        let conf = ((packed >> 8) & 0xff) as usize;
        let refill = ((packed >> 16) & 0xff) as usize;
        if chunk == 0 || !(1..=3).contains(&blocks) || conf > 100 || refill > 1 {
            return None;
        }
        Some(Self {
            chunk,
            prefill_rows,
            pool: [grow, keep],
            lone: Lone { least, near },
            probe,
            suffix,
            gumbel,
            residual,
            draft_temp_cap_milli,
            draft_off,
            headroom,
            chain_cfg: [blocks, conf, refill],
        })
    }
}

/// Newly admitted session synchronized across ranks.
pub struct Admitted {
    pub slot: u32,
    pub adopt: ExactAdopt,
    pub request: Request,
    pub sink: Option<Sink>,
    pub guided: bool,
    pub mrope_delta: i32,
}

/// Wire tag identifying a batched speculative round header.
const BATCH_STEP_TAG: u32 = 2;

pub enum WireMsg {
    Grow {
        need: usize,
        pct: usize,
        required: bool,
    },
    Step(Box<DecodedRound>),
}

pub type DecodedRound = (
    u32,
    Vec<u32>,
    Vec<Admitted>,
    Option<(u32, f64)>,
    Policy,
    Vec<u8>,
    Option<(SpecLen, ModeTokens)>,
);

pub fn encode_round(
    hash: u32,
    cancelled: &[u32],
    admitted: &[Admitted],
    timing: Option<(u32, f64)>,
    policy: Policy,
    ttt: &[u8],
    spec: Option<(&SpecLen, &ModeTokens)>,
) -> Vec<u8> {
    let mut w = Writer(Vec::new());
    w.u32(BATCH_STEP_TAG)
        .u32(hash)
        .u32s(cancelled)
        .u32(admitted.len() as u32);
    for a in admitted {
        w.u32(a.slot)
            .u32(a.adopt.skip as u32)
            .u32(u32::from(a.guided))
            .u32(a.mrope_delta as u32);
        a.request.encode(&mut w);
    }
    match timing {
        Some((rows, ms)) => w.u32(1).u32(rows).f64(ms),
        None => w.u32(0),
    };
    policy.encode(&mut w);
    w.bytes(ttt);
    match spec {
        Some((s, tokens)) => {
            w.u32(1);
            s.encode(&mut w);
            encode_mode_tokens(tokens, &mut w);
        }
        None => {
            w.u32(0);
        }
    }
    w.0
}

pub fn decode_msg(bytes: &[u8]) -> Option<WireMsg> {
    let mut r = Reader(bytes);
    match r.u32()? {
        BATCH_GROW_TAG => decode_grow(&mut r).map(|(need, pct, required)| WireMsg::Grow {
            need,
            pct,
            required,
        }),
        BATCH_STEP_TAG => decode_round_body(&mut r).map(|d| WireMsg::Step(Box::new(d))),
        _ => None,
    }
}

fn decode_round_body(r: &mut Reader<'_>) -> Option<DecodedRound> {
    let (hash, cancelled, n) = (r.u32()?, r.u32s()?, r.u32()? as usize);
    let mut admitted = Vec::with_capacity(n.min(r.0.len() / 12));
    for _ in 0..n {
        let (slot, skip, guided, mrope_delta, request) = (
            r.u32()?,
            r.u32()? as usize,
            match r.u32()? {
                0 => false,
                1 => true,
                _ => return None,
            },
            r.u32()? as i32,
            Request::decode(r)?,
        );
        if request.tokens.is_empty() || skip >= request.tokens.len() || bad_markers(&request) {
            return None;
        }
        let adopt = ExactAdopt::plain(slot, skip);
        admitted.push(Admitted {
            slot,
            adopt,
            request,
            sink: None,
            guided,
            mrope_delta,
        });
    }
    let timing = match r.u32()? {
        0 => None,
        1 => Some((r.u32()?, r.f64()?)),
        _ => return None,
    };
    let policy = Policy::decode(r)?;
    let ttt = r.bytes()?.to_vec();
    let spec = match r.u32()? {
        0 => None,
        1 => Some((SpecLen::decode(r)?, decode_mode_tokens(r)?)),
        _ => return None,
    };
    r.0.is_empty()
        .then_some((hash, cancelled, admitted, timing, policy, ttt, spec))
}
