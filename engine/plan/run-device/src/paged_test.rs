use crate::device::{Runner, device_buf};
use crate::tiny_test::{
    CountTransport, MockState, MockSum, TinyDevice, graphed, lock_ctx, make_plan, settings,
};
use crate::{lanes::LaneSync, paged::Pager};
use std::sync::Arc;
use tessera_engine_settings::Memory;
use tessera_gpukit::device::{Device, DeviceBuffer};
use tessera_lower::kernels::{AllGather, AllReduce, Batches, Map, Ring, place};
use tessera_lower::{KernelRef, Loaded, Plan, Slot, Step, form::named};
use tessera_mem::{Buffer, DType};
use tessera_run::grid::{Grid, Item, KeptDesc, Layout};
use tessera_run::{Error, Rank, Run, SampleRow, held::Held};
use tessera_steps::paging::{Dense, Forecast, HEAD, TABLE, Unknown};

fn with_st<T>(d: &TinyDevice, f: impl FnOnce(&MockState) -> T) -> T {
    f(&d.state())
}
pub(crate) fn step(r: Vec<Slot>, w: Slot) -> Step {
    Step::new(KernelRef::new(Map::plain(vec![])), "test", r, w)
}
pub(crate) fn ag_step(r: Slot, w: Slot) -> Step {
    let k = AllGather {
        len: 8,
        rows: 1,
        bf16: false,
        widths: vec![],
    };
    Step::new(KernelRef::new(k), "cross", vec![r], w)
}
pub(crate) fn ar_step(r: Slot, w: Slot) -> Step {
    let k = AllReduce {
        len: 4,
        wire: DType::F32,
        bf16: false,
    };
    Step::new(KernelRef::new(k), "cross", vec![r], w)
}
pub(crate) fn mk_rk(dev: Runner<TinyDevice>, sum: MockSum) -> Rank<CountTransport> {
    let rk = Rank::with_runner(Box::new(dev), CountTransport(Arc::default())).unwrap();
    rk.with_grid(Some(Box::new(sum))).unwrap()
}
pub(crate) fn wplan(n: usize) -> Plan {
    let f = named("trellis_k4_mul1").unwrap();
    let mk_s = |i| {
        let mut s = Slot::floats(0, 2048);
        (s.offset, s.form, s.dims, s.shape) = (i * 256, f, 3, [8, 16, 16, 0]);
        s
    };
    let sl: Vec<_> = (0..n).map(mk_s).collect();
    let mut p = make_plan(vec![1040, 64], vec![step(sl.clone(), Slot::floats(1, 16))]);
    let mk_w = |(i, slot)| Loaded {
        weight: i as u32,
        slot,
        share: None,
        part: None,
        bytes: None,
    };
    p.weights = sl.into_iter().enumerate().map(mk_w).collect();
    p
}
pub(crate) fn pay(seed: u8) -> [u8; 1040] {
    let mut p = [seed; 1040];
    for m in 0..8 {
        p[HEAD + m * 128..HEAD + (m + 1) * 128].fill(seed + m as u8);
    }
    p
}
pub(crate) fn rd(d: &TinyDevice, at: u64) -> u64 {
    let mut b = [0; 8];
    d.download(at, &mut b).unwrap();
    u64::from_le_bytes(b)
}
pub(crate) fn dl(d: &TinyDevice, desc: u64, m: usize) -> u64 {
    rd(d, desc + (TABLE + m * 8) as u64)
}
pub(crate) fn hb(d: &TinyDevice, desc: u64) -> u64 {
    desc.wrapping_add(dl(d, desc, 7)).wrapping_sub(896)
}
pub(crate) fn pos(e: &[String], s: &str) -> Vec<usize> {
    e.iter()
        .enumerate()
        .filter_map(|(i, x)| x.starts_with(s).then_some(i))
        .collect()
}
pub(crate) fn fail(d: &TinyDevice, q: bool, n: usize) {
    let mut s = d.state();
    let v = |b| if n == 0 { 0 } else { b + n };
    if q {
        s.fail_queue = v(s.queued_uploads);
    } else {
        s.fail_upload = v(s.uploads);
    }
}
pub(crate) fn eq(d: &TinyDevice, at: u64, n: usize, v: u8) -> bool {
    let mut b = vec![0; n];
    d.download(at, &mut b).unwrap();
    b.iter().all(|&x| x == v)
}
pub(crate) fn hits(d: &TinyDevice, h: u64, v: &[u32]) {
    for (m, n) in v.iter().enumerate() {
        d.upload(h + (m * 4) as u64, &n.to_le_bytes()).unwrap();
    }
}
pub(crate) fn at_host(d: &TinyDevice, desc: u64, h: u64, r: std::ops::Range<usize>) -> bool {
    r.into_iter()
        .all(|m| dl(d, desc, m) == h.wrapping_add(m as u64 * 128).wrapping_sub(desc))
}
pub(crate) fn ev_obs(d: &TinyDevice) -> (Vec<String>, Vec<Vec<u8>>) {
    let s = d.state();
    (s.events.clone(), s.observed.clone())
}
pub(crate) fn host_all(d: &TinyDevice, desc: u64, h: u64) {
    assert!(at_host(d, desc, h, 0..8));
}
fn has_up(d: &TinyDevice, addr: u64, n: usize) -> bool {
    ev_obs(d).0.contains(&format!("upload:{addr:#x}:{n}"))
}
fn fault(d: &TinyDevice) {
    let mut s = d.state();
    s.events.clear();
    s.peer_fault_before_finish = 1;
}
fn dh(d: &TinyDevice, r: &Runner<TinyDevice>) -> (u64, u64) {
    let d0 = rdesc(r, 0);
    (d0, rd(d, d0 + HEAD as u64))
}
fn hit_n(d: &TinyDevice, h: u64, n: usize) {
    (0..n).for_each(|i| hits(d, h + (i * 32) as u64, &[10; 8]));
}
fn wsteps(n: usize, s: Slot) -> Vec<Step> {
    let wp = wplan(n);
    (0..n).map(|i| step(vec![wp.weights[i].slot], s)).collect()
}
fn rig_up(budget: u64, loan: bool) -> Rig {
    let mut r = rig(budget, false, loan);
    r.1.upload(&r.0, 0, r.5, r.3, &pay(0), &mut r.2).unwrap();
    r
}
fn parse_q128(e: &str) -> Option<u64> {
    let x = e.strip_prefix("queue_upload:")?.strip_suffix(":128")?;
    u64::from_str_radix(x.trim_start_matches("0x"), 16).ok()
}
type Rig = (TinyDevice, Pager<TinyDevice>, Held, u64, u64, Slot, u64);
fn rig(budget: u64, dense: bool, loan: bool) -> Rig {
    let d = TinyDevice::open().unwrap();
    d.state().mapped = true;
    d.state().lanes = true;
    let mut fc = Dense::default();
    (fc.parts, fc.sure, fc.idle) = (1, 0.0, 0.0);
    let f: Box<dyn Forecast> = if dense {
        Box::new(fc)
    } else {
        Box::new(Unknown)
    };
    let plan = wplan(1);
    let o = Pager::open(&d, &plan, &Held::default(), budget, true, f);
    let mut p = o.unwrap().unwrap();
    let (rw, mut held) = (p.rewrite(&plan), Held::default());
    let alloc = |z, b, _| Ok(Buffer::new(z, DeviceBuffer::alloc(&d, b)?));
    held.bind(&rw, alloc).unwrap();
    let sl = rw.weights[0].slot;
    let desc = device_buf::<TinyDevice>(held.get(sl)).device_ptr() + sl.at(0) as u64;
    p.upload(&d, 0, sl, desc, &[0; 1040], &mut held).unwrap();
    let h = rd(&d, desc + HEAD as u64);
    let s = if loan { d.alloc(4096).unwrap() } else { 0 };
    if loan {
        p.unlend(&d, Some((s, 4096, 0))).unwrap();
    }
    (d, p, held, desc, h, sl, s)
}
pub(crate) fn runner(n: usize, staged: bool, bufs: usize, budget: u64) -> Runner<TinyDevice> {
    let mut p = wplan(n);
    let b0 = if bufs > 4096 { 16384 } else { 2048 };
    (p.id, p.commits, p.buffers) = (Plan::fresh(), 1, vec![b0, bufs]);
    let reads: Vec<_> = p.weights.iter().map(|l| l.slot).collect();
    p.steps = vec![step(reads, Slot::floats(1, 16)); 3];
    let mut s = settings(None);
    (s.memory, s.weight_streaming, s.weight_staging) = (Memory::Bytes(budget), true, staged);
    let mut r = Runner::<TinyDevice>::new(p, &s).unwrap();
    if staged {
        r.launching(graphed(true));
    }
    r.load_packed(0, &[0; 1040]).unwrap();
    r
}
pub(crate) fn rdesc(r: &Runner<TinyDevice>, i: usize) -> u64 {
    let s = r.base.plan.weights[i].slot;
    r.ptrs[s.buffer as usize] + s.at(0) as u64
}
type Dev = Runner<TinyDevice>;
pub(crate) fn paged_dev(n: usize, steps: Vec<Step>, bud: u64, cfg: (bool, u32, usize)) -> Dev {
    let mut p = wplan(n);
    (p.id, p.ranks, p.commits) = (Plan::fresh(), cfg.1, cfg.2);
    (p.buffers, p.steps) = (vec![(n * 1280).max(2048), 64], steps);
    let mut s = settings(None);
    (s.memory, s.weight_streaming, s.weight_staging) = (Memory::Bytes(bud), true, cfg.0);
    let mut d = Runner::<TinyDevice>::new(p, &s).unwrap();
    d.launching(graphed(true));
    (0..n).for_each(|i| d.load_packed(i as u32, &pay(1 + i as u8 * 10)).unwrap());
    d
}
struct FinishGrid(&'static TinyDevice);
impl Grid for FinishGrid {
    fn open(&mut self, _: &KernelRef, _: Layout) -> Result<(), Error> {
        Ok(())
    }
    fn launch(
        &mut self,
        _: &KernelRef,
        _: &[Item],
        _: &[KeptDesc],
        _: &[u32],
    ) -> Result<(), Error> {
        self.0.finish().map(|_| ()).map_err(Error::from)
    }
}
#[test]
#[should_panic(expected = "past allocation")]
fn bound_past_alloc_panics() {
    crate::paged::bound("hot", 4, 8, 8);
}
#[test]
fn copies_reuse_ring() {
    let w = |o| {
        let mut s = Slot::floats(9, 1000);
        s.offset = o;
        s
    };
    let t = |i| Slot::floats(i, 4);
    let mk = || {
        let s = vec![
            step(vec![w(0)], t(0)),
            step(vec![w(256), t(0)], t(1)),
            step(vec![w(512), t(1)], t(2)),
        ];
        make_plan(vec![], s)
    };
    let ws: Vec<_> = (0..3).map(|i| Some((w(i * 256), 64))).collect();
    let (mut p, mut bat, ring) = (mk(), Batches::default(), Ring { parts: 2, slots: 1 });
    place(&mut p, &ws, ring, &mut bat, false, |_| vec![3, 5]);
    let o = p.sequence(0..3);
    let k: Vec<_> = o.iter().map(|(_, s)| s.kernel.staged()).collect();
    let exp = [0, 1, 9, 2, 9, 9, 3, 4].map(|x| (x < 9).then_some(x));
    assert!(k == exp && p.steps.len() == 3 && o[3].1.also == [ws[0].unwrap().0]);
    assert!(bat.list()[2].experts == [3] && bat.list()[2].evicts == Some(0));
    let s = LaneSync::plan(o.iter().map(|(_, x)| *x), false);
    assert!(s.waits[3] == [s.records[2].unwrap()] && s.waits[5] == [s.records[3].unwrap()]);
    place(&mut mk(), &ws, ring, &mut bat, false, |_| vec![3, 5]);
    assert!(bat.list().len() == 5);
}
#[test]
fn pager_swaps_and_rollback() {
    let (d, mut p, _held, d0, h, _sl, s) = rig(400, true, true);
    hits(&d, h, &[10; 8]);
    let dl0 = d.state().downloads;
    assert!(p.maintain(&d, 0).unwrap() && p.stages(0));
    assert!(d.state().downloads == dl0 + 1 && d.state().in_flight.len() == 8);
    p.maintain(&d, 0).unwrap();
    d.state().events.clear();
    let (u, q) = with_st(&d, |s| (s.uploads, s.queued_uploads));
    fail(&d, false, 1);
    assert!(p.unlend(&d, Some((s, 4096, 4000))).is_err());
    let ev = d.state().events.clone();
    assert!(ev.len() == 2 && d.state().uploads == u + 1 && d.state().queued_uploads == q);
    assert!((0..8).any(|m| ev[1] == format!("upload:{:#x}:8", d0 + (TABLE + m * 8) as u64)));
    fail(&d, false, 0);
    p.maintain(&d, 0).unwrap();
    host_all(&d, d0, hb(&d, d0));
    let (d, mut p, mut held, d0, h, sl, s) = rig_up(600, true);
    let pool = d0.wrapping_add(dl(&d, d0, 0));
    hits(&d, h, &[0, 1000, 500]);
    p.maintain(&d, 0).unwrap();
    hits(&d, h, &[0, 0, 10000, 2000, 500]);
    d.state().events.clear();
    p.maintain(&d, 0).unwrap();
    let e = d.state().events.clone();
    let (ups, qs) = (pos(&e, "upload:"), pos(&e, "queue_upload:"));
    assert!(pos(&e, "finish_ok")[0] < ups[0] && ups.iter().all(|&u| u < qs[0]));
    assert!(d.active_lane() == 0 && qs.len() == 2);
    let has = |a| e.contains(&format!("queue_upload:{a:#x}:128"));
    assert!(has(pool) && has(s + 3840) && eq(&d, pool, 128, 3) && eq(&d, s + 3840, 128, 4));
    hits(&d, h, &[0, 0, 0, 0, 0, 10000, 2000, 500]);
    d.set_lane(3);
    d.state().events.clear();
    fail(&d, true, 2);
    assert!(p.maintain(&d, 0).is_err() && d.active_lane() == 3);
    let e = d.state().events.clone();
    assert!(pos(&e, "queue_upload:").len() == 2 && e.last().unwrap() == "lane:3");
    fail(&d, true, 0);
    d.set_lane(0);
    p.maintain(&d, 0).unwrap();
    host_all(&d, d0, hb(&d, d0));
    let err = p.upload(&d, 0, sl, d0, &[0; 8], &mut held);
    assert!(matches!(err, Err(Error::WeightSize { .. })) && !p.has_broken());
    // Pool shrinks before lending, failed finish invalidates pending swap.
    let (d, mut p, _h0, _, h, _, _) = rig_up(1000, false);
    let v0 = p.vram_bytes();
    hits(&d, h, &[0, 0, 0, 0, 0, 10000]);
    p.maintain(&d, 0).unwrap();
    d.state().fail_finish = 1;
    assert!(p.fit_need(&d, 400, 600).is_err() && p.stale(&d));
    let (d, mut p, _h1, d0, h, _, _) = rig_up(1000, false);
    p.fit_need(&d, 320, 600).unwrap();
    assert!(p.vram_bytes() < v0 && p.vram_bytes() > p.fixed_vram_bytes());
    p.fit_need(&d, 320, 400).unwrap();
    let s = d.alloc(4096).unwrap();
    p.unlend(&d, Some((s, 4096, 0))).unwrap();
    hits(&d, h, &[0, 0, 0, 0, 0, 0, 0, 1_000_000]);
    (0..2).for_each(|_| _ = p.maintain(&d, 0).unwrap());
    assert!(dl(&d, d0, 7) == s.wrapping_add(3968).wrapping_sub(d0));
}
#[test]
fn pager_ring_and_reload() {
    let (d, mut p, mut held, d0, h, sl, s) = rig(1097, true, true);
    assert!(p.fixed_vram_bytes() > 32);
    p.upload(&d, 0, sl, d0, &pay(1), &mut held).unwrap();
    let (p0, hbase, off) = (d0.wrapping_add(dl(&d, d0, 0)), hb(&d, d0), |x: u64| {
        x.wrapping_sub(d0)
    });
    hits(&d, h, &[0, 0, 1000, 500]);
    p.enter(&d, 0, 0, true).unwrap();
    assert!(p.maintain(&d, 0).unwrap());
    p.enter(&d, 0, 0, true).unwrap();
    d.state().events.clear();
    p.stage(&d, 0, 0).unwrap();
    let ring: Vec<u64> = d
        .state()
        .events
        .iter()
        .filter_map(|e| parse_q128(e))
        .collect();
    assert!(ring.len() >= 3);
    assert!((0..3).all(|i| dl(&d, d0, 2 + i) == off(ring[i]) && eq(&d, ring[i], 128, 3 + i as u8)));
    p.stage(&d, 1, 0).unwrap();
    assert!((0..3).all(|i| dl(&d, d0, 2 + i) == off(hbase + 256 + i as u64 * 128)));
    p.maintain(&d, 0).unwrap();
    p.enter(&d, 0, 0, true).unwrap();
    let exp = [hbase, p0 + 128, p0, s + 3968];
    assert!((0..4).all(|i| dl(&d, d0, i) == off(exp[i])) && at_host(&d, d0, hbase, 4..8));
    p.stage(&d, 0, 0).unwrap();
    let tgt = [p0, s + 3968, ring[2]];
    let want: Vec<_> = tgt.map(|x| off(x).to_le_bytes().to_vec()).into();
    assert!((0..3).all(|i| dl(&d, d0, 2 + i) == off(tgt[i])));
    d.state().events.clear();
    d.state().observed.clear();
    p.upload(&d, 0, sl, d0, &pay(60), &mut held).unwrap();
    let (ev, obs) = ev_obs(&d);
    assert!(pos(&ev, "finish_ok")[0] < pos(&ev, "upload:")[0]);
    assert!(want.iter().all(|w| obs.contains(w)) && obs.contains(&vec![3; 128]));
    p.enter(&d, 0, 0, true).unwrap();
    assert!(eq(&d, p0, 128, 60) && eq(&d, p0 + 128, 128, 61));
    // Independent post-reload staged and unstaged flip pair against saved bases.
    p.stage(&d, 0, 0).unwrap();
    assert!(
        (0..3).all(|i| dl(&d, d0, 2 + i) == off(ring[i]) && eq(&d, ring[i], 128, 62 + i as u8))
    );
    p.stage(&d, 1, 0).unwrap();
    assert!(dl(&d, d0, 0) == off(p0) && dl(&d, d0, 1) == off(p0 + 128));
    assert!(at_host(&d, d0, hbase, 2..8));
    let before: Vec<_> = (0..8).map(|m| dl(&d, d0, m)).collect();
    fail(&d, true, 6);
    assert!(p.stage(&d, 0, 0).is_err());
    let last = format!("queue_upload:{:#x}:8", d0 + (TABLE + 32) as u64);
    assert!(d.state().events.last().unwrap() == &last);
    fail(&d, true, 0);
    p.enter(&d, 0, 0, true).unwrap();
    assert!((0..8).map(|m| dl(&d, d0, m)).collect::<Vec<_>>() == before);
}
#[test]
fn pager_rank_drain_faults() {
    let (_g, ctx) = lock_ctx();
    let (s4, s8) = (Slot::floats(1, 4), Slot::floats(1, 8));
    let mk = |n, steps, bud: u64, cap| {
        ctx.reset();
        let d = paged_dev(n, steps, bud, (true, 2, 0));
        assert!(d.pager.as_ref().unwrap().fixed_vram_bytes() > 64);
        let (da, h0) = dh(ctx, &d);
        let db = if n > 1 { rdesc(&d, 1) } else { 0 };
        (mk_rk(d, MockSum::new(ctx, cap, false).0), da, db, h0)
    };
    // Interior external step restores skipped weight A across splits.
    let mut st = wsteps(5, s4);
    st.insert(1, ag_step(s4, s8));
    let (mut rk, da, _, hbase) = mk(5, st, 6400, true);
    let ha = hb(ctx, da);
    hit_n(ctx, hbase, 5);
    rk.submit(0..6).unwrap();
    for pass in 0..2 {
        let (q0, r0) = with_st(ctx, |s| (s.queued_uploads, s.replays));
        hit_n(ctx, hbase, 5);
        rk.submit(0..6).unwrap();
        let (q, r) = with_st(ctx, |s| (s.queued_uploads, s.replays));
        assert!((if pass == 0 { q > q0 } else { r > r0 }) && at_host(ctx, da, ha, 1..8));
    }
    hit_n(ctx, hbase, 5);
    rk.queue(0..6).unwrap();
    assert!(rk.submit(2..3).is_ok() && at_host(ctx, da, ha, 1..8));
    // Reloading B preserves A settlement and B's host base.
    for q in [false, true] {
        let st = vec![step(vec![wplan(2).weights[0].slot], s4), ag_step(s4, s8)];
        let (mut rk, da, db, h0) = mk(2, st, 2500, false);
        let (ha, hb0) = (hb(ctx, da), hb(ctx, db));
        let ok = || {
            assert!(
                at_host(ctx, da, ha, 2..8) && at_host(ctx, db, hb0, 2..8) && eq(ctx, hb0, 128, 90)
            )
        };
        assert_ne!(ha, hb0);
        hits(ctx, h0, &[10; 8]);
        rk.submit(0..2).unwrap();
        let q0 = ctx.state().queued_uploads;
        hits(ctx, h0, &[10; 8]);
        rk.submit(0..1).unwrap();
        assert!(ctx.state().queued_uploads > q0 && !at_host(ctx, da, ha, 2..8));
        rk.load_packed(1, &pay(90)).unwrap();
        ok();
        let _ = q.then(|| (rk.queue(1..2).unwrap(), ok()));
        rk.submit(1..2).unwrap();
        ok();
    }
    // Commit-only tail after closed forward skips opening empty ring.
    ctx.reset();
    let mut st = wsteps(5, s4);
    st.push(step(vec![s4], s4));
    let mut r = paged_dev(5, st, 6400, (true, 1, 1));
    let (_, hbase) = dh(ctx, &r);
    hit_n(ctx, hbase, 5);
    r.submit(0..5).unwrap();
    let q0 = ctx.state().queued_uploads;
    hit_n(ctx, hbase, 5);
    r.submit(0..5).unwrap();
    assert!(ctx.state().queued_uploads > q0);
    ctx.state().events.clear();
    let u0 = ctx.state().uploads;
    r.queue(5..6).unwrap();
    r.queue(0..5).unwrap();
    assert!(ctx.state().uploads == u0 && pos(&ev_obs(ctx).0, "finish_ok").is_empty());
    // Failed drains across profile, read, sample, marks, peer runner.
    for mode in 0..5u8 {
        ctx.reset();
        let (bufs, bud) = [(64, 1000), (65536, 76000)][usize::from(mode == 1)];
        let mut r = runner(1, false, bufs, bud);
        let _ = (mode == 0).then(|| (r.launching(graphed(true)), r.profiling(true)));
        r.load_packed(0, &pay(1)).unwrap();
        let (d0, h) = dh(ctx, &r);
        let p0 = d0.wrapping_add(dl(ctx, d0, 0));
        hits(ctx, h, &[0, 0, 0, 0, 0, 0, 1000, 500]);
        ctx.state().drop_q = true;
        r.submit(0..2).unwrap();
        assert!(eq(ctx, p0, 128, 1));
        let _ = (mode == 3).then(|| r.set_resident_grid(0, Some(Box::new(FinishGrid(ctx)))));
        let dst = if mode == 2 { ctx.alloc(16).unwrap() } else { 0 };
        let peer_p = make_plan(vec![64], vec![step(vec![], Slot::floats(0, 4))]);
        let mut peer =
            (mode == 4).then(|| Runner::<TinyDevice>::new(peer_p, &settings(None)).unwrap());
        ctx.state().fail_finish = 1;
        let (row, s16) = (SampleRow::new(1.0, 1.0, 0.0, 0.5, 0), Slot::floats(1, 16));
        let ok = match mode {
            0 => r.take_profile().is_some(),
            1 => r.read(Slot::floats(1, 16384)).is_err(),
            2 => r.sample_rows_into(s16, 16, &[row], dst, (0, 1)).is_err(),
            3 => r.marks(0).is_err(),
            _ => peer.as_mut().unwrap().submit(0..1).is_err(),
        };
        assert!(ok && r.pager.as_ref().unwrap().stale(ctx));
        let _ = (mode == 3).then(|| r.set_resident_grid(0, None));
        ctx.state().drop_q = false;
        r.submit(0..2).unwrap();
        assert_eq!(r.base.beside, r.pager.as_ref().unwrap().vram_bytes());
        host_all(ctx, d0, hb(ctx, d0));
    }
    // Failed post-maintenance grid.check() drain cancels undelivered shared-context swap.
    ctx.reset();
    let st = vec![ar_step(s4, s4), step(vec![wplan(1).weights[0].slot], s4)];
    let dev = paged_dev(1, st, 1000, (false, 2, 0));
    let ((d0, h), (mut sum, _, _)) = (dh(ctx, &dev), MockSum::new(ctx, true, false));
    let (p0, h0) = (d0.wrapping_add(dl(ctx, d0, 0)), hb(ctx, d0));
    (sum.check_finishes, *sum.fail_check_finish.lock().unwrap()) = (true, true);
    let mut rk = mk_rk(dev, sum);
    hits(ctx, h, &[0, 0, 0, 0, 0, 0, 1000, 500]);
    ctx.state().drop_q = true;
    assert!(rk.submit(0..2).is_err() && eq(ctx, p0, 128, 1));
    ctx.state().drop_q = false;
    rk.submit(0..2).unwrap();
    host_all(ctx, d0, h0);
    // Disabled forecast skips profiled eviction before and after reload.
    ctx.reset();
    let mut r = runner(1, true, 64, 1500);
    let (d0, h0) = dh(ctx, &r);
    for (i, hs) in [&[10; 8][..], &[10, 0, 0, 0, 0, 0, 0, 0]]
        .into_iter()
        .enumerate()
    {
        hits(ctx, h0, hs);
        r.submit(0..2).unwrap();
        assert_eq!(r.pager.as_ref().unwrap().stages(r.base.plan.id), i == 0);
    }
    let hb0 = hb(ctx, d0);
    r.launching(graphed(false));
    r.profiling(true);
    ctx.state().use_stamps = false;
    for reload in [false, true] {
        let _ = reload.then(|| r.load_packed(0, &pay(2)).unwrap());
        let q0 = ctx.state().queued_uploads;
        r.submit(0..2).unwrap();
        assert!(ctx.state().queued_uploads == q0 && at_host(ctx, d0, hb0, 3..8));
    }
    // Peer drain failure during reload discards A's queued move.
    ctx.reset();
    let mut r = runner(2, false, 64, 1000);
    r.load_packed(1, &pay(10)).unwrap();
    let (da, db) = (rdesc(&r, 0), rdesc(&r, 1));
    let (ha, hb0, h0) = (hb(ctx, da), hb(ctx, db), rd(ctx, da + HEAD as u64));
    hits(ctx, h0, &[0, 0, 0, 0, 0, 0, 0, 1000]);
    ctx.state().drop_q = true;
    r.submit(0..2).unwrap();
    fault(ctx);
    r.load_packed(1, &pay(90)).unwrap();
    assert!(ctx.state().peer_fault_before_finish == 0 && !has_up(ctx, da + TABLE as u64 + 56, 8));
    assert!(at_host(ctx, da, ha, 0..8) && at_host(ctx, db, hb0, 0..8) && eq(ctx, hb0, 128, 90));
    // Peer drain failure during maintain discards move and loan.
    ctx.reset();
    let (d, mut p, _held, d0, h0, _sl, _sc) = rig(1000, false, true);
    let hb0 = hb(&d, d0);
    hits(&d, h0, &[0, 0, 0, 0, 0, 0, 1000, 500]);
    d.state().drop_q = true;
    p.maintain(&d, 1).unwrap();
    fault(&d);
    assert!(!p.maintain(&d, 1).unwrap() && d.state().peer_fault_before_finish == 0);
    assert!(!has_up(&d, d0 + TABLE as u64 + 48, 8) && !has_up(&d, d0 + TABLE as u64 + 56, 8));
    host_all(&d, d0, hb0);
    // Staged re-entry peer fault repairs pool, pins, and graph.
    ctx.reset();
    let mut r = runner(1, true, 64, 1500);
    let (d0, h0) = dh(ctx, &r);
    let (slot0, hb0) = (d0.wrapping_add(dl(ctx, d0, 0)), hb(ctx, d0));
    for hs in [&[10, 10, 10, 1000, 10, 10, 10, 10][..], &[10; 8][..]] {
        hits(ctx, h0, hs);
        r.submit(0..2).unwrap();
    }
    assert_eq!(d0.wrapping_add(dl(ctx, d0, 3)), slot0);
    r.submit(0..1).unwrap();
    ctx.state().peer_fault_before_finish = 1;
    r.submit(0..1).unwrap();
    assert!(ctx.state().peer_fault_before_finish == 0 && d0.wrapping_add(dl(ctx, d0, 3)) != slot0);
    assert!(at_host(ctx, d0, hb0, 0..3) && r.base.beside == r.pager.as_ref().unwrap().vram_bytes());
    r.submit(1..2).unwrap();
    host_all(ctx, d0, hb0);
}
