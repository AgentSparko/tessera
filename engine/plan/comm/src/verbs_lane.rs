//! Per-lane exclusive verbs handles for dual-rail mesh proxies.

use crate::Error;
use crate::fabric::{Peer, Wiring, part_for};
use crate::ibv::{self, Lib, QpAttr, SendWr, Sge, Wc, mask};
use crate::verbs::{BATCH, Engine, FLAGS, Link, Opened, RECV, Region};
use std::sync::Arc;

/// Read-only verbs state shared by single-thread and per-lane posts.
pub(crate) struct PostCtx<'a> {
    pub(crate) lib: &'static Lib,
    pub(crate) regions: &'a [Region],
    pub(crate) wiring: &'a Wiring,
    pub(crate) peers: &'a [Peer],
    pub(crate) opened: &'a [Opened],
    pub(crate) lanes: usize,
}

/// Slice of a local region targeting a remote receive slot.
#[derive(Clone, Copy)]
pub(crate) struct LaneSlice {
    pub(crate) from: (usize, usize),
    pub(crate) total: usize,
    pub(crate) slot: usize,
}

struct PreparedWrite<'a> {
    peer_id: u32,
    data: Sge,
    to_recv: u64,
    rkey_recv: u32,
    peer: &'a Peer,
    far: &'a crate::fabric::Lane,
}

/// Borrowed context and exclusive link for one `(channel, lane)` post.
pub(crate) struct LanePost<'a> {
    ctx: PostCtx<'a>,
    link: &'a mut Link,
    channel: usize,
    lane: usize,
}

impl<'a> LanePost<'a> {
    pub(crate) fn new(ctx: PostCtx<'a>, link: &'a mut Link, channel: usize, lane: usize) -> Self {
        Self {
            ctx,
            link,
            channel,
            lane,
        }
    }

    fn prepare_write(&mut self, slice: LaneSlice) -> PreparedWrite<'a> {
        let (which, at) = slice.from;
        let c = &self.ctx.wiring.channels[self.channel];
        let peer = &self.ctx.peers[c.peer as usize];
        let far = &peer.channels[c.meets][self.lane];
        let lkey = unsafe { (*self.ctx.opened[self.link.port].mrs[which]).lkey };
        let data = Sge {
            addr: self.ctx.regions[which].at(at) as u64,
            length: slice.total as u32,
            lkey,
        };
        self.link.posted += 1;
        PreparedWrite {
            peer_id: c.peer,
            data,
            to_recv: peer.regions[RECV] + slice.slot as u64,
            rkey_recv: far.rkeys[RECV],
            peer,
            far,
        }
    }

    /// Writes a slice on this lane, then flags `seq`.
    pub(crate) fn write(
        &mut self,
        slice: LaneSlice,
        source: u32,
        seq: u64,
        wr_id: Option<u64>,
    ) -> Result<(), (bool, Error)> {
        let mut prepared = self.prepare_write(slice);
        let total = slice.total;
        let mut write_flags = if total > 0 && wr_id.is_some() {
            ibv::SEND_SIGNALED
        } else {
            0
        };
        if wr_id.is_none() && total > 0 && total <= self.link.inline_max as usize {
            write_flags |= ibv::SEND_INLINE;
        }
        let mut write = SendWr::write(
            &mut prepared.data,
            prepared.to_recv,
            prepared.rkey_recv,
            write_flags,
        );
        if total > 0
            && let Some(id) = wr_id
        {
            write.wr_id = id;
        }
        let mut seq_word = seq;
        let mut word = Sge {
            addr: &mut seq_word as *mut u64 as u64,
            length: 8,
            lkey: 0,
        };
        let mut bits = ibv::SEND_INLINE;
        if (total == 0 && wr_id.is_some()) || self.link.posted.is_multiple_of(32) {
            bits |= ibv::SEND_SIGNALED;
        }
        let flag_at = source as usize * self.ctx.lanes + self.lane;
        let to_flag = prepared.peer.regions[FLAGS] + 8 * flag_at as u64;
        let mut flag = SendWr::write(&mut word, to_flag, prepared.far.rkeys[FLAGS], bits);
        if total == 0
            && let Some(id) = wr_id
        {
            flag.wr_id = id;
        }
        let head = match total {
            0 => &mut flag,
            _ => {
                write.next = &mut flag;
                &mut write
            }
        };
        let (e, bad) = unsafe { self.ctx.lib.post_send_bad(self.link.qp, head) };
        if e != 0 {
            let first_accepted = total > 0 && std::ptr::eq(bad, &raw mut flag);
            let why = std::io::Error::from_raw_os_error(e);
            return Err((
                first_accepted,
                Error::Link(format!("post to rank {}: {why}", prepared.peer_id)),
            ));
        }
        Ok(())
    }

    /// Writes a slice and inline tail in one WR.
    pub(crate) fn write_raw(&mut self, slice: LaneSlice) -> Result<(), Error> {
        let mut prepared = self.prepare_write(slice);
        let mut bits = if self.link.posted.is_multiple_of(32) {
            ibv::SEND_SIGNALED
        } else {
            0
        };
        if slice.total > 0 && slice.total <= self.link.inline_max as usize {
            bits |= ibv::SEND_INLINE;
        }
        let mut write = SendWr::write(
            &mut prepared.data,
            prepared.to_recv,
            prepared.rkey_recv,
            bits,
        );
        let e = unsafe { self.ctx.lib.post_send(self.link.qp, &mut write) };
        if e != 0 {
            let why = std::io::Error::from_raw_os_error(e);
            return Err(Error::Link(format!(
                "post to rank {}: {why}",
                prepared.peer_id
            )));
        }
        Ok(())
    }
}

pub(crate) fn quiesce_link(lib: &Lib, link: &mut Link) -> bool {
    if link.qp.is_null() {
        return true;
    }
    let mut attr = QpAttr {
        qp_state: ibv::QPS_RESET,
        ..Default::default()
    };
    if unsafe { (lib.modify_qp)(link.qp, &mut attr, mask::STATE) } == 0 {
        return true;
    }
    if unsafe { (lib.destroy_qp)(link.qp) } == 0 {
        link.qp = std::ptr::null_mut();
        return true;
    }
    false
}

pub(crate) fn poll_cq_one(
    lib: &Lib,
    cq: *mut ibv::Cq,
    check_err: bool,
    on_id: &mut impl FnMut(u64),
) -> Result<(), Error> {
    let mut wc = [unsafe { std::mem::zeroed::<Wc>() }; BATCH];
    let mut err: Option<Error> = None;
    loop {
        let n = unsafe { lib.poll_cq(cq, &mut wc) };
        if n < 0 {
            if check_err && err.is_none() {
                err = Some(Error::Link("poll_cq failed".into()));
            }
            break;
        }
        if n == 0 {
            break;
        }
        for c in wc.iter().take(n as usize) {
            if c.wr_id != 0 {
                on_id(c.wr_id);
            }
            if check_err && c.status != ibv::WC_SUCCESS && err.is_none() {
                let what = format!("completion: {}", lib.status(c.status));
                err = Some(Error::Link(what));
            }
        }
        if (n as usize) < BATCH {
            break;
        }
    }
    match err {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

/// Read-only engine core shared after QPs move into per-lane workers.
pub(crate) struct SharedEngine(Engine);

// QPs move to exclusive lane owners with disjoint CQs.
unsafe impl Send for SharedEngine {}
unsafe impl Sync for SharedEngine {}

/// True when mesh lanes use distinct ports with peers.
pub(crate) fn can_split_wiring(ranks: u32, lanes: usize, ports: usize, wiring: &Wiring) -> bool {
    if lanes <= 1 || wiring.relay.is_some() || ranks as usize <= lanes || ports < lanes {
        return false;
    }
    let mut lane_port: Vec<Option<usize>> = vec![None; lanes];
    for &c in &wiring.sends {
        let Some(ch) = wiring.channels.get(c) else {
            return false;
        };
        if ch.ports.len() != lanes {
            return false;
        }
        for (l, &p) in ch.ports.iter().enumerate() {
            if p >= ports {
                return false;
            }
            match lane_port[l] {
                None => lane_port[l] = Some(p),
                Some(prev) if prev == p => {}
                Some(_) => return false,
            }
        }
    }
    let mut seen = vec![false; ports];
    for p in lane_port {
        let Some(p) = p else {
            return false;
        };
        if std::mem::replace(&mut seen[p], true) {
            return false;
        }
    }
    true
}

/// Exclusive per-lane QPs and CQ with the shared engine core.
pub(crate) struct LaneEngine {
    lane: usize,
    port: usize,
    links: Vec<Option<Link>>,
    shared: Arc<SharedEngine>,
}

// Each worker owns its lane's QPs and disjoint port CQ.
unsafe impl Send for LaneEngine {}

impl LaneEngine {
    /// Splits `engine` into one `LaneEngine` per lane when eligible.
    pub(crate) fn split(mut engine: Engine) -> Result<(Vec<Self>, Arc<SharedEngine>), Box<Engine>> {
        if !can_split_wiring(
            engine.ranks,
            engine.lanes,
            engine.opened.len(),
            &engine.wiring,
        ) {
            return Err(Box::new(engine));
        }
        let lanes = engine.lanes;
        let channels = engine.links.len();
        let all = std::mem::take(&mut engine.links);
        let mut per_lane: Vec<Vec<Option<Link>>> = (0..lanes)
            .map(|_| (0..channels).map(|_| None).collect())
            .collect();
        let mut lane_ports = vec![0usize; lanes];
        for (ch_i, ch_links) in all.into_iter().enumerate() {
            for (l, link) in ch_links.into_iter().enumerate() {
                lane_ports[l] = link.port;
                per_lane[l][ch_i] = Some(link);
            }
        }
        let shared = Arc::new(SharedEngine(engine));
        let workers = per_lane
            .into_iter()
            .enumerate()
            .map(|(lane, links)| Self {
                lane,
                port: lane_ports[lane],
                links,
                shared: Arc::clone(&shared),
            })
            .collect();
        Ok((workers, shared))
    }

    pub(crate) fn lane(&self) -> usize {
        self.lane
    }

    pub(crate) fn rank(&self) -> u32 {
        self.shared.0.rank
    }

    pub(crate) fn ranks(&self) -> u32 {
        self.shared.0.ranks
    }

    pub(crate) fn lanes(&self) -> usize {
        self.shared.0.lanes
    }

    pub(crate) fn sends(&self) -> &[usize] {
        &self.shared.0.wiring.sends
    }

    pub(crate) fn channel_peer(&self, ch: usize) -> u32 {
        self.shared.0.wiring.channels[ch].peer
    }

    pub(crate) fn slot(&self, parity: usize, source: u32) -> usize {
        self.shared.0.slot(parity, source)
    }

    pub(crate) fn region(&self, i: usize) -> &Region {
        &self.shared.0.regions[i]
    }

    fn ctx_of(e: &Engine) -> PostCtx<'_> {
        PostCtx {
            lib: e.lib,
            regions: &e.regions,
            wiring: &e.wiring,
            peers: &e.peers,
            opened: &e.opened,
            lanes: e.lanes,
        }
    }

    /// Writes this lane's slice of `total` bytes, then flags `seq`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn post(
        &mut self,
        channel: usize,
        from: (usize, usize),
        total: usize,
        slot: usize,
        source: u32,
        seq: u64,
    ) -> Result<(), Error> {
        let (which, at) = from;
        let (start, len) = part_for(total, self.lanes(), self.lane);
        let ctx = Self::ctx_of(&self.shared.0);
        let link = self
            .links
            .get_mut(channel)
            .and_then(Option::as_mut)
            .ok_or_else(|| Error::Link(format!("arx missing lane link for channel {channel}")))?;
        let slice = LaneSlice {
            from: (which, at + start),
            total: len,
            slot: slot + start,
        };
        LanePost::new(ctx, link, channel, self.lane)
            .write(slice, source, seq, None)
            .map_err(|(_, e)| e)
    }

    /// Writes a single-lane raw slice with inline tail.
    pub(crate) fn post_raw(
        &mut self,
        channel: usize,
        from: (usize, usize),
        total: usize,
        slot: usize,
    ) -> Result<(), Error> {
        let ctx = Self::ctx_of(&self.shared.0);
        let link = self
            .links
            .get_mut(channel)
            .and_then(Option::as_mut)
            .ok_or_else(|| Error::Link(format!("arx missing lane link for channel {channel}")))?;
        LanePost::new(ctx, link, channel, self.lane).write_raw(LaneSlice { from, total, slot })
    }

    /// Writes this lane's direct-staged slice with signaled completion tag.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn post_direct(
        &mut self,
        channel: usize,
        from: (usize, usize),
        total: usize,
        slot: usize,
        source: u32,
        seq: u64,
        tag_of: impl Fn(usize) -> u64,
    ) -> Result<u128, (u128, Error)> {
        let lanes = self.lanes();
        let qp_idx = channel * lanes + self.lane;
        if qp_idx >= 128 {
            return Err((0, Error::Fit("arx direct QP index overflow".into())));
        }
        let bit = 1u128 << qp_idx;
        let (which, at) = from;
        let (start, len) = part_for(total, lanes, self.lane);
        let ctx = Self::ctx_of(&self.shared.0);
        let link = self
            .links
            .get_mut(channel)
            .and_then(Option::as_mut)
            .ok_or_else(|| {
                (
                    0,
                    Error::Link(format!("arx missing lane link for channel {channel}")),
                )
            })?;
        let slice = LaneSlice {
            from: (which, at + start),
            total: len,
            slot: slot + start,
        };
        match LanePost::new(ctx, link, channel, self.lane).write(
            slice,
            source,
            seq,
            Some(tag_of(qp_idx)),
        ) {
            Ok(()) => Ok(bit),
            Err((first_accepted, e)) => Err((if first_accepted { bit } else { 0 }, e)),
        }
    }

    /// Polls this lane's exclusive CQ, forwarding tagged IDs to `on_id`.
    pub(crate) fn poll_with(&self, mut on_id: impl FnMut(u64)) -> Result<(), Error> {
        let e = &self.shared.0;
        poll_cq_one(e.lib, e.opened[self.port].cq, true, &mut on_id)
    }

    /// Drains this lane's CQ during fault teardown.
    pub(crate) fn poll_drain(&self, mut on_id: impl FnMut(u64)) {
        let e = &self.shared.0;
        let _ = poll_cq_one(e.lib, e.opened[self.port].cq, false, &mut on_id);
    }

    /// Resets or destroys this lane's QPs to stop RNIC DMA.
    pub(crate) fn quiesce(&mut self) -> (bool, u128) {
        let mut all_ok = true;
        let mut reset = 0u128;
        let lib = self.shared.0.lib;
        let lanes = self.lanes();
        for (ch_i, slot) in self.links.iter_mut().enumerate() {
            let Some(link) = slot.as_mut() else {
                continue;
            };
            let qp_idx = ch_i * lanes + self.lane;
            if quiesce_link(lib, link) {
                if qp_idx < 128 {
                    reset |= 1u128 << qp_idx;
                }
            } else {
                all_ok = false;
            }
        }
        (all_ok, reset)
    }
}

impl Drop for LaneEngine {
    fn drop(&mut self) {
        let lib = self.shared.0.lib;
        let mut stuck = false;
        for link in self.links.iter_mut().flatten() {
            if !link.qp.is_null() {
                if unsafe { (lib.destroy_qp)(link.qp) } == 0 {
                    link.qp = std::ptr::null_mut();
                } else {
                    stuck = true;
                }
            }
        }
        // Keep pinned DMA regions alive if a QP refused teardown.
        if stuck {
            std::mem::forget(Arc::clone(&self.shared));
        }
    }
}
