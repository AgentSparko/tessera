//! Ranks over RDMA writes into each other's slots.

use crate::fabric::{Fabric, HEADER, Lane, Peer, Wiring, parts};
use crate::ibv::{self, Gid, Lib, Mr, QpAttr, QpInitAttr, mask};
use crate::pace::{Step, Waiting};
use crate::pin::{Pinned, Pinning};
use crate::verbs_lane::{LanePost, LaneSlice, PostCtx, poll_cq_one, quiesce_link};
use crate::{Error, Transport};
use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::ffi::c_void;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::Duration;

/// How long a round may take once rank 0 posts.
const ROUND: Duration = Duration::from_secs(300);
/// Queue pair retries: 4.096 us times 2 to this.
const QP_TIMEOUT: u8 = 18;
/// Completions per device per poll.
pub(crate) const BATCH: usize = 16;

/// Bytes the devices register, page aligned.
pub(crate) struct Region {
    pub(crate) base: *mut u8,
    /// The device's address, or 0 when host only.
    device: u64,
    pub(crate) len: usize,
    pinning: Option<Arc<dyn Pinning>>,
}

impl Region {
    pub(crate) fn new(len: usize, pinning: Option<&Arc<dyn Pinning>>) -> Result<Self, Error> {
        Self::new_with(len, pinning, false)
    }

    pub(crate) fn new_with(
        len: usize,
        pinning: Option<&Arc<dyn Pinning>>,
        fallback: bool,
    ) -> Result<Self, Error> {
        let Some(pinning) = pinning else {
            let layout = Layout::from_size_align(len.max(1), 4096).expect("a page");
            let base = unsafe { alloc_zeroed(layout) };
            assert!(!base.is_null(), "{len} bytes to register");
            return Ok(Self {
                base,
                device: 0,
                len,
                pinning: None,
            });
        };
        let pinned = match fallback {
            true => pinning.pin_fallback(len)?,
            false => pinning.pin(len)?,
        };
        unsafe { std::ptr::write_bytes(pinned.host, 0, len) };
        Ok(Self {
            base: pinned.host,
            device: pinned.device,
            len,
            pinning: Some(Arc::clone(pinning)),
        })
    }

    pub(crate) fn device(&self) -> Option<u64> {
        (self.device != 0).then_some(self.device)
    }

    pub(crate) fn at(&self, offset: usize) -> *mut u8 {
        unsafe { self.base.add(offset) }
    }

    pub(crate) fn word(&self, at: usize) -> &AtomicU64 {
        unsafe { &*(self.at(8 * at) as *const AtomicU64) }
    }
}

impl Drop for Region {
    fn drop(&mut self) {
        match &self.pinning {
            Some(pinning) => pinning.unpin(Pinned {
                host: self.base,
                device: self.device,
            }),
            None => {
                let layout = Layout::from_size_align(self.len.max(1), 4096).expect("a page");
                unsafe { dealloc(self.base, layout) };
            }
        }
    }
}

/// One port: its context, domain and registrations.
pub(crate) struct Opened {
    ctx: *mut ibv::Context,
    pd: *mut ibv::Pd,
    pub(crate) cq: *mut ibv::Cq,
    /// One registration per region.
    pub(crate) mrs: Vec<*mut Mr>,
    gid: Gid,
    mtu: u32,
    sgid: u32,
    tclass: u8,
}

pub(crate) struct Link {
    pub(crate) qp: *mut ibv::Qp,
    pub(crate) port: usize,
    pub(crate) posted: u64,
    pub(crate) inline_max: u32,
}

/// The exchange's regions: send, receive, then control and flags.
const SEND: usize = 0;
pub(crate) const RECV: usize = 1;
pub(crate) const FLAGS: usize = 2;

/// The queue pairs and slots, one thread at a time.
pub(crate) struct Engine {
    pub(crate) rank: u32,
    pub(crate) ranks: u32,
    pub(crate) lib: &'static Lib,
    pub(crate) wiring: Wiring,
    pub(crate) lanes: usize,
    pub(crate) opened: Vec<Opened>,
    /// Per channel, per lane.
    pub(crate) links: Vec<Vec<Link>>,
    pub(crate) peers: Vec<Peer>,
    /// Bytes per slot, header included.
    capacity: usize,
    /// The last round the relay forwarded.
    relayed: u64,
    pub(crate) regions: Vec<Region>,
}

// Each rank owns its queue pairs and regions.
unsafe impl Send for Engine {}

fn failed(what: &str) -> Error {
    Error::Link(format!("{what}: {}", std::io::Error::last_os_error()))
}

enum OpenError {
    RegMr(Error),
    Other(Error),
}

impl From<OpenError> for Error {
    fn from(err: OpenError) -> Self {
        match err {
            OpenError::RegMr(e) | OpenError::Other(e) => e,
        }
    }
}

fn close_opened(lib: &Lib, opened: Opened) {
    for mr in opened.mrs {
        unsafe { (lib.dereg_mr)(mr) };
    }
    unsafe { (lib.destroy_cq)(opened.cq) };
    unsafe { (lib.dealloc_pd)(opened.pd) };
    unsafe { (lib.close_device)(opened.ctx) };
}

impl Engine {
    fn open(&self, device: &str, sgid: u32, tclass: u8) -> Result<Opened, OpenError> {
        let lib = self.lib;
        let ctx = lib
            .device(device)
            .map_err(|e| OpenError::Other(Error::Link(e)))?;
        let pd = unsafe { (lib.alloc_pd)(ctx) };
        if pd.is_null() {
            let err = failed("alloc_pd");
            unsafe { (lib.close_device)(ctx) };
            return Err(OpenError::Other(err));
        }
        let access = (ibv::ACCESS_LOCAL_WRITE | ibv::ACCESS_REMOTE_WRITE) as i32;
        let mut mrs = Vec::with_capacity(self.regions.len());
        for region in &self.regions {
            let len = region.len.max(1);
            let mr = unsafe { (lib.reg_mr)(pd, region.base as *mut c_void, len, access) };
            if mr.is_null() {
                let err = failed("reg_mr");
                for prev in mrs {
                    unsafe { (lib.dereg_mr)(prev) };
                }
                unsafe { (lib.dealloc_pd)(pd) };
                unsafe { (lib.close_device)(ctx) };
                return Err(OpenError::RegMr(err));
            }
            mrs.push(mr);
        }
        let null = std::ptr::null_mut();
        let cq = unsafe { (lib.create_cq)(ctx, 4096, null, null, 0) };
        if cq.is_null() {
            let err = failed("create_cq");
            for mr in mrs {
                unsafe { (lib.dereg_mr)(mr) };
            }
            unsafe { (lib.dealloc_pd)(pd) };
            unsafe { (lib.close_device)(ctx) };
            return Err(OpenError::Other(err));
        }
        let mut gid = Gid::default();
        if unsafe { (lib.query_gid)(ctx, 1, sgid as i32, &mut gid) } != 0 {
            let err = failed("query_gid");
            close_opened(
                lib,
                Opened {
                    ctx,
                    pd,
                    cq,
                    mrs,
                    gid,
                    mtu: 0,
                    sgid,
                    tclass,
                },
            );
            return Err(OpenError::Other(err));
        }
        let mut port = ibv::PortAttr::default();
        if unsafe { (lib.query_port)(ctx, 1, &mut port) } != 0 {
            let err = failed("query_port");
            close_opened(
                lib,
                Opened {
                    ctx,
                    pd,
                    cq,
                    mrs,
                    gid,
                    mtu: 0,
                    sgid,
                    tclass,
                },
            );
            return Err(OpenError::Other(err));
        }
        Ok(Opened {
            ctx,
            pd,
            cq,
            mrs,
            gid,
            mtu: port.active_mtu,
            sgid,
            tclass,
        })
    }

    fn open_ports(&mut self, fabric: &Fabric) -> Result<(), OpenError> {
        for port in fabric.ports() {
            match self.open(&port.device, port.gid, port.tclass) {
                Ok(opened) => self.opened.push(opened),
                Err(err) => {
                    for prev in self.opened.drain(..) {
                        close_opened(self.lib, prev);
                    }
                    return Err(err);
                }
            }
        }
        Ok(())
    }

    /// A queue pair in its first state.
    fn link(&self, channel: usize, lane: usize) -> Result<Link, Error> {
        let port = self.wiring.channels[channel].ports[lane];
        let opened = &self.opened[port];
        let mut init = QpInitAttr {
            qp_context: std::ptr::null_mut(),
            send_cq: opened.cq,
            recv_cq: opened.cq,
            srq: std::ptr::null_mut(),
            cap: ibv::QpCap {
                max_send_wr: 1024,
                max_recv_wr: 1,
                max_send_sge: 1,
                max_recv_sge: 1,
                max_inline_data: 256,
            },
            qp_type: ibv::QPT_RC,
            sq_sig_all: 0,
        };
        let mut qp = unsafe { (self.lib.create_qp)(opened.pd, &mut init) };
        if qp.is_null() {
            init.cap.max_inline_data = 64;
            qp = unsafe { (self.lib.create_qp)(opened.pd, &mut init) };
        }
        if qp.is_null() {
            return Err(failed("create_qp"));
        }
        let inline_max = init.cap.max_inline_data.min(256);
        let mut attr = QpAttr {
            qp_state: ibv::QPS_INIT,
            pkey_index: 0,
            port_num: 1,
            qp_access_flags: ibv::ACCESS_LOCAL_WRITE | ibv::ACCESS_REMOTE_WRITE,
            ..Default::default()
        };
        let bits = mask::STATE | mask::PKEY_INDEX | mask::PORT | mask::ACCESS_FLAGS;
        if let Err(err) = self.modify(qp, &mut attr, bits) {
            unsafe { (self.lib.destroy_qp)(qp) };
            return Err(err);
        }
        Ok(Link {
            qp,
            port,
            posted: 0,
            inline_max,
        })
    }

    fn modify(&self, qp: *mut ibv::Qp, attr: &mut QpAttr, bits: i32) -> Result<(), Error> {
        match unsafe { (self.lib.modify_qp)(qp, attr, bits) } {
            0 => Ok(()),
            e => Err(Error::Link(format!(
                "modify_qp to state {}: {}",
                attr.qp_state,
                std::io::Error::from_raw_os_error(e)
            ))),
        }
    }

    /// This rank, described for its peers.
    fn described(&self) -> Peer {
        let lane = |link: &Link| {
            let opened = &self.opened[link.port];
            Lane {
                qpn: unsafe { (*link.qp).qp_num },
                mtu: opened.mtu,
                rkeys: opened.mrs.iter().map(|&mr| unsafe { (*mr).rkey }).collect(),
                gid: opened.gid.0,
            }
        };
        Peer {
            regions: self.regions.iter().map(|r| r.base as u64).collect(),
            channels: self
                .links
                .iter()
                .map(|l| l.iter().map(lane).collect())
                .collect(),
        }
    }

    /// The far end of `channel`'s queue pair on `lane`.
    fn far(&self, channel: usize, lane: usize) -> Result<&Lane, Error> {
        let c = &self.wiring.channels[channel];
        let peer = &self.peers[c.peer as usize];
        let far = peer.channels.get(c.meets).and_then(|l| l.get(lane));
        let what = || format!("rank {} has no lane {lane} to rank {}", c.peer, self.rank);
        far.ok_or_else(|| Error::Fit(what()))
    }

    /// Brings the queue pair up to send and receive.
    fn wire(&mut self, channel: usize, lane: usize) -> Result<(), Error> {
        let link = &self.links[channel][lane];
        let opened = &self.opened[link.port];
        let far = self.far(channel, lane)?;
        let mut attr = QpAttr {
            qp_state: ibv::QPS_RTR,
            path_mtu: opened.mtu.min(far.mtu),
            dest_qp_num: far.qpn,
            rq_psn: 0,
            max_dest_rd_atomic: 1,
            min_rnr_timer: 12,
            ..Default::default()
        };
        attr.ah_attr.is_global = 1;
        attr.ah_attr.port_num = 1;
        attr.ah_attr.grh.hop_limit = 1;
        attr.ah_attr.grh.sgid_index = opened.sgid as u8;
        attr.ah_attr.grh.dgid = Gid(far.gid);
        attr.ah_attr.grh.traffic_class = opened.tclass;
        // The priority the default DSCP map gives.
        attr.ah_attr.sl = opened.tclass >> 5;
        let bits = mask::STATE
            | mask::AV
            | mask::PATH_MTU
            | mask::DEST_QPN
            | mask::RQ_PSN
            | mask::MAX_DEST_RD_ATOMIC
            | mask::MIN_RNR_TIMER;
        self.modify(link.qp, &mut attr, bits)?;
        let mut attr = QpAttr {
            qp_state: ibv::QPS_RTS,
            timeout: QP_TIMEOUT,
            retry_cnt: 7,
            rnr_retry: 7,
            sq_psn: 0,
            max_rd_atomic: 1,
            ..Default::default()
        };
        let bits = mask::STATE
            | mask::TIMEOUT
            | mask::RETRY_CNT
            | mask::RNR_RETRY
            | mask::SQ_PSN
            | mask::MAX_QP_RD_ATOMIC;
        self.modify(link.qp, &mut attr, bits)
    }

    pub(crate) fn slot(&self, parity: usize, source: u32) -> usize {
        (parity * self.ranks as usize + source as usize) * self.capacity
    }

    fn flag(&self, source: u32, lane: usize) -> &AtomicU64 {
        self.regions[FLAGS].word(source as usize * self.lanes + lane)
    }

    /// Every lane's flag from `source` reached `seq`.
    pub(crate) fn arrived(&self, source: u32, seq: u64) -> bool {
        (0..self.lanes).all(|lane| self.flag(source, lane).load(Ordering::Acquire) >= seq)
    }

    /// Every other rank's round `seq` is here.
    fn complete(&self, seq: u64) -> bool {
        (0..self.ranks).all(|r| r == self.rank || self.arrived(r, seq))
    }

    /// Borrowed post handle for `(channel, lane)`.
    fn lane_post(&mut self, channel: usize, lane: usize) -> LanePost<'_> {
        let ctx = PostCtx {
            lib: self.lib,
            regions: &self.regions,
            wiring: &self.wiring,
            peers: &self.peers,
            opened: &self.opened,
            lanes: self.lanes,
        };
        LanePost::new(ctx, &mut self.links[channel][lane], channel, lane)
    }

    /// Writes a region slice on one lane, then flags `seq`.
    #[allow(clippy::too_many_arguments)]
    fn post_lane_inner(
        &mut self,
        channel: usize,
        lane: usize,
        from: (usize, usize),
        total: usize,
        slot: usize,
        source: u32,
        seq: u64,
        wr_id: Option<u64>,
    ) -> Result<(), (bool, Error)> {
        self.lane_post(channel, lane)
            .write(LaneSlice { from, total, slot }, source, seq, wr_id)
    }

    /// Writes a region slice on one lane, then flags `seq`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn post_lane(
        &mut self,
        channel: usize,
        lane: usize,
        from: (usize, usize),
        total: usize,
        slot: usize,
        source: u32,
        seq: u64,
    ) -> Result<(), Error> {
        self.post_lane_inner(channel, lane, from, total, slot, source, seq, None)
            .map_err(|(_, e)| e)
    }

    /// Writes a slice and inline tail in one WR.
    pub(crate) fn post_lane_raw(
        &mut self,
        channel: usize,
        lane: usize,
        from: (usize, usize),
        total: usize,
        slot: usize,
    ) -> Result<(), Error> {
        self.lane_post(channel, lane)
            .write_raw(LaneSlice { from, total, slot })
    }

    /// Writes a region's bytes to the peer, then flags `seq`.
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
        for (lane, (start, len)) in parts(total, self.lanes).enumerate() {
            self.post_lane(
                channel,
                lane,
                (which, at + start),
                len,
                slot + start,
                source,
                seq,
            )?;
        }
        Ok(())
    }

    /// Writes a direct-staged slice with per-QP signaled completion tags.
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
        let (which, at) = from;
        let mut posted = 0u128;
        for (lane, (start, len)) in parts(total, self.lanes).enumerate() {
            let qp_idx = channel * self.lanes + lane;
            if qp_idx >= 128 {
                return Err((posted, Error::Fit("arx direct QP index overflow".into())));
            }
            let bit = 1u128 << qp_idx;
            match self.post_lane_inner(
                channel,
                lane,
                (which, at + start),
                len,
                slot + start,
                source,
                seq,
                Some(tag_of(qp_idx)),
            ) {
                Ok(()) => posted |= bit,
                Err((first_accepted, e)) => {
                    if first_accepted {
                        posted |= bit;
                    }
                    return Err((posted, e));
                }
            }
        }
        Ok(posted)
    }

    /// This rank's round `seq` to every peer.
    fn publish(&mut self, seq: u64, bytes: usize) -> Result<(), Error> {
        let parity = (seq % 2) as usize;
        let slot = self.slot(parity, self.rank);
        for c in self.wiring.sends.clone() {
            self.post(
                c,
                (0, parity * self.capacity),
                HEADER + bytes,
                slot,
                self.rank,
                seq,
            )?;
        }
        Ok(())
    }

    /// Completions with errors stop the round.
    pub(crate) fn poll(&self) -> Result<(), Error> {
        self.poll_with(|_| {})
    }

    /// Resets or destroys every queue pair to stop RNIC DMA.
    pub(crate) fn quiesce(&mut self) -> (bool, u128) {
        let mut all_ok = true;
        let mut reset = 0u128;
        let lib = self.lib;
        for ch_i in 0..self.links.len() {
            for lane_i in 0..self.links[ch_i].len() {
                let qp_idx = ch_i * self.lanes + lane_i;
                if quiesce_link(lib, &mut self.links[ch_i][lane_i]) {
                    if qp_idx < 128 {
                        reset |= 1u128 << qp_idx;
                    }
                } else {
                    all_ok = false;
                }
            }
        }
        (all_ok, reset)
    }

    fn poll_cqs(&self, check_err: bool, mut on_id: impl FnMut(u64)) -> Result<(), Error> {
        let mut err: Option<Error> = None;
        for opened in &self.opened {
            if let Err(e) = poll_cq_one(self.lib, opened.cq, check_err, &mut on_id)
                && err.is_none()
            {
                err = Some(e);
            }
        }
        match err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    /// Polls all CQs, forwarding tagged completion IDs to `on_id`.
    pub(crate) fn poll_with(&self, on_id: impl FnMut(u64)) -> Result<(), Error> {
        self.poll_cqs(true, on_id)
    }

    /// Drains all CQs during fault teardown, forwarding every tagged ID.
    pub(crate) fn poll_drain(&self, on_id: impl FnMut(u64)) {
        let _ = self.poll_cqs(false, on_id);
    }

    /// Forwards arrived rounds up to `seq`. True when one moved.
    fn relay(&mut self, seq: u64) -> Result<bool, Error> {
        let Some((from, to)) = self.wiring.relay else {
            return Ok(false);
        };
        let source = self.wiring.channels[from].peer;
        let mut moved = false;
        while self.relayed < seq && self.arrived(source, self.relayed + 1) {
            let next = self.relayed + 1;
            let slot = self.slot((next % 2) as usize, source);
            let total = HEADER + self.regions[RECV].word(slot / 8).load(Ordering::Relaxed) as usize;
            self.relayed = next;
            self.post(to, (1, slot), total, slot, source, next)?;
            moved = true;
        }
        Ok(moved)
    }

    /// Rank 0, which leads each round, has posted `seq`.
    fn begun(&self, seq: u64) -> bool {
        self.rank == 0 || self.arrived(0, seq)
    }

    /// Waits for round `seq`, without limit until rank 0 posts.
    fn wait(&mut self, seq: u64) -> Result<(), Error> {
        let mut waiting = Waiting::new(ROUND);
        loop {
            if self.complete(seq) {
                self.relay(seq)?;
                return self.poll();
            }
            self.relay(seq)?;
            match waiting.idle(|| self.begun(seq)) {
                Some(Step::Spin) => std::hint::spin_loop(),
                Some(Step::Poll) => {
                    self.poll()?;
                    if waiting.elapsed() > Duration::from_millis(2) {
                        thread::yield_now();
                    }
                }
                Some(Step::Nap(nap)) => {
                    self.poll()?;
                    thread::sleep(nap);
                }
                None => {
                    self.poll()?;
                    return Err(self.late(seq));
                }
            }
        }
    }

    /// Names a peer whose round `seq` is missing.
    fn late(&self, seq: u64) -> Error {
        let late = (0..self.ranks).find(|r| *r != self.rank && !self.arrived(*r, seq));
        Error::Link(format!(
            "rank {} never reached round {seq}",
            late.unwrap_or(0)
        ))
    }

    /// The round's bytes from `source`, as the slot header says.
    fn received(&self, seq: u64, source: u32) -> Result<&[u8], Error> {
        let slot = self.slot((seq % 2) as usize, source);
        let len = self.regions[RECV].word(slot / 8).load(Ordering::Relaxed) as usize;
        if HEADER + len > self.capacity {
            return Err(Error::Link(format!("rank {source} sent {len} bytes")));
        }
        Ok(unsafe { std::slice::from_raw_parts(self.regions[RECV].at(slot + HEADER), len) })
    }
}

impl Engine {
    /// Allocates `sizes`, falls back on `reg_mr` failure, wires QPs.
    pub(crate) fn connect_regions(
        rank: u32,
        ranks: u32,
        fabric: &Fabric,
        capacity: usize,
        sizes: &[usize],
        pinning: Option<&Arc<dyn Pinning>>,
        boot: &mut dyn Transport,
    ) -> Result<Self, Error> {
        let regions: Result<Vec<Region>, Error> = sizes
            .iter()
            .map(|&n| Region::new_with(n, pinning, false))
            .collect();
        Self::connect_with(
            rank, ranks, fabric, capacity, regions?, sizes, pinning, boot,
        )
    }

    /// Opens `fabric`'s ports over `regions`, then wires every queue pair.
    pub(crate) fn connect(
        rank: u32,
        ranks: u32,
        fabric: &Fabric,
        capacity: usize,
        regions: Vec<Region>,
        boot: &mut dyn Transport,
    ) -> Result<Self, Error> {
        Self::connect_with(rank, ranks, fabric, capacity, regions, &[], None, boot)
    }

    #[allow(clippy::too_many_arguments)]
    fn connect_with(
        rank: u32,
        ranks: u32,
        fabric: &Fabric,
        capacity: usize,
        regions: Vec<Region>,
        sizes: &[usize],
        pinning: Option<&Arc<dyn Pinning>>,
        boot: &mut dyn Transport,
    ) -> Result<Self, Error> {
        let lib = Lib::get().map_err(Error::Link)?;
        let wiring = fabric.wiring(rank, ranks)?;
        if (boot.rank(), boot.ranks()) != (rank, ranks) {
            let (r, n) = (boot.rank(), boot.ranks());
            return Err(Error::Fit(format!(
                "rank {rank} of {ranks} met over {r} of {n}"
            )));
        }
        let mut engine = Engine {
            rank,
            ranks,
            lib,
            wiring,
            lanes: fabric.lanes(),
            opened: Vec::new(),
            links: Vec::new(),
            peers: Vec::new(),
            capacity,
            relayed: 0,
            regions,
        };
        if let Err(err) = engine.open_ports(fabric) {
            match err {
                OpenError::RegMr(_) if pinning.is_some() => {
                    engine.regions.clear();
                    let fallback: Result<Vec<Region>, Error> = sizes
                        .iter()
                        .map(|&n| Region::new_with(n, pinning, true))
                        .collect();
                    engine.regions = fallback?;
                    engine.open_ports(fabric)?;
                }
                other => return Err(other.into()),
            }
        }
        for c in 0..engine.wiring.channels.len() {
            engine.links.push(Vec::new());
            for lane in 0..engine.wiring.channels[c].ports.len() {
                let link = engine.link(c, lane)?;
                engine.links[c].push(link);
            }
        }
        let mine = engine.described();
        let all = boot.exchange(&mine.to_bytes())?;
        for (r, bytes) in all.iter().enumerate() {
            let peer = Peer::from_bytes(bytes).map_err(|e| Error::Fit(format!("rank {r}: {e}")))?;
            engine.peers.push(peer);
        }
        for c in 0..engine.links.len() {
            for lane in 0..engine.links[c].len() {
                engine.wire(c, lane)?;
            }
        }
        // A barrier: every rank can receive now.
        boot.exchange(&[])?;
        Ok(engine)
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        let lib = self.lib;
        let mut stuck = false;
        for links in &mut self.links {
            for link in links {
                if !link.qp.is_null() {
                    if unsafe { (lib.destroy_qp)(link.qp) } == 0 {
                        link.qp = std::ptr::null_mut();
                    } else {
                        stuck = true;
                    }
                }
            }
        }
        if stuck {
            // Keep pinned DMA memory alive if any QP refused teardown.
            std::mem::forget(std::mem::take(&mut self.opened));
            std::mem::forget(std::mem::take(&mut self.regions));
            return;
        }
        for opened in &self.opened {
            for &mr in &opened.mrs {
                unsafe { (lib.dereg_mr)(mr) };
            }
            unsafe { (lib.destroy_cq)(opened.cq) };
            unsafe { (lib.dealloc_pd)(opened.pd) };
            unsafe { (lib.close_device)(opened.ctx) };
        }
    }
}

/// Two slots per source, by round parity.
pub struct Verbs {
    rank: u32,
    ranks: u32,
    engine: Engine,
    generation: u64,
}

impl Verbs {
    /// Rank `rank` of `ranks` over `fabric`, met through `boot`.
    pub fn connect(
        rank: u32,
        ranks: u32,
        fabric: &Fabric,
        capacity: usize,
        boot: &mut dyn Transport,
    ) -> Result<Self, Error> {
        let capacity = (capacity.max(HEADER + 1) + 15) & !15;
        let regions = vec![
            Region::new(2 * capacity, None)?,
            Region::new(2 * ranks as usize * capacity, None)?,
            Region::new(8 * ranks as usize * fabric.lanes(), None)?,
        ];
        let engine = Engine::connect(rank, ranks, fabric, capacity, regions, boot)?;
        Ok(Self {
            rank,
            ranks,
            engine,
            generation: 0,
        })
    }
}

impl Transport for Verbs {
    fn rank(&self) -> u32 {
        self.rank
    }

    fn ranks(&self) -> u32 {
        self.ranks
    }

    fn max_exchange(&self) -> Option<usize> {
        Some(self.engine.capacity.saturating_sub(HEADER))
    }

    fn exchange(&mut self, mine: &[u8]) -> Result<Vec<Vec<u8>>, Error> {
        let e = &mut self.engine;
        if HEADER + mine.len() > e.capacity {
            let what = format!(
                "{} bytes over a {} byte slot",
                mine.len(),
                e.capacity - HEADER
            );
            return Err(Error::Fit(what));
        }
        let next = self.generation + 1;
        let at = (next % 2) as usize * e.capacity;
        e.regions[SEND]
            .word(at / 8)
            .store(mine.len() as u64, Ordering::Relaxed);
        unsafe {
            std::ptr::copy_nonoverlapping(
                mine.as_ptr(),
                e.regions[SEND].at(at + HEADER),
                mine.len(),
            )
        };
        e.publish(next, mine.len())?;
        e.wait(next)?;
        let mut out = Vec::with_capacity(self.ranks as usize);
        for r in 0..self.ranks {
            out.push(match r == self.rank {
                true => mine.to_vec(),
                false => e.received(next, r)?.to_vec(),
            });
        }
        self.generation = next;
        Ok(out)
    }
}
