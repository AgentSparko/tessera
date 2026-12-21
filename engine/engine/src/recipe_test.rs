use crate::reserve::{DraftAllowance, check_draft_peak, drafter_allowance};
use crate::reserve::{open_target_with_reserve, target_settings};
use crate::testing::host_settings;
use crate::{Engine, Memory, Norm, Recipe, Settings};
use std::cell::Cell;
use tessera_models::shared::Swiglu;
use tessera_models::{decoder::Config, decoder::stepper};

#[test]
fn reserve_settings_reconcile() {
    let base = host_settings();
    for memory in [Memory::Bytes(22500 << 20), Memory::Device, Memory::Off] {
        let mut s = base.clone();
        s.memory = memory;
        let t = target_settings(&s, 1900 << 20, 0, 0);
        assert_eq!((t.memory, t.memory_reserve), (memory, 1900 << 20));
    }
    let mut s = base;
    s.memory = Memory::Bytes(1 << 30);
    s.memory_reserve = 100 << 20;
    s.memory_held = 80 << 20;
    s.memory_reserve_attic = 70 << 20;
    let tr = |r, h, a| {
        let t = target_settings(&s, r, h, a);
        (t.memory_reserve, t.memory_held, t.memory_reserve_attic)
    };
    let m = 1 << 20;
    assert_eq!(tr(40 * m, 0, 0), (100 * m, 80 * m, 60 * m));
    assert_eq!(tr(200 * m, 300 * m, 250 * m), (200 * m, 200 * m, 170 * m));
    assert_eq!(tr(100 * m, 0, 10 * m), (100 * m, 80 * m, 10 * m));
    assert_eq!(tr(50 * m, 0, 10 * m), (100 * m, 80 * m, 60 * m));
    let mut dev = s.clone();
    dev.memory = Memory::Device;
    let t = target_settings(&dev, 50 * m, 30 * m, 10 * m);
    let allow = crate::reserve::draft_allowance_of(&t);
    assert_eq!((allow.peak, allow.charge), (100 * m, 40 * m));
    assert!(check_draft_peak(&dev, Some(16), allow, 10 * m, |_| 50 * m).is_ok());
    assert_eq!(s.memory_reserve, 100 * m);
}

#[test]
fn draft_peak_skips() {
    let (mut off, mut bytes, mut dev) = (host_settings(), host_settings(), host_settings());
    (off.memory, bytes.memory, dev.memory) = (Memory::Off, Memory::Bytes(64 << 20), Memory::Device);
    let calls = Cell::new(0);
    let probe = |v: u64| (calls.replace(calls.get() + 1), v).1;
    let allow = |s, p| drafter_allowance(s, Some(16), |_| probe(p));
    assert_eq!((allow(&off, 99), calls.get()), (0, 0));
    assert_eq!((allow(&bytes, 42), calls.get()), (42, 1));
    let got = drafter_allowance(&bytes, None, |p| p.expect("rows") as u64);
    assert_eq!(got, tessera_engine_settings::FAST_MAX_ROWS as u64);
    let da = |peak, charge| DraftAllowance { peak, charge };
    let check = |s, a, at, p| check_draft_peak(s, Some(16), a, at, |_| probe(p));
    calls.set(0);
    assert_eq!(
        (check(&off, da(0, 0), 0, 99), calls.get()),
        (Ok(da(0, 0)), 0)
    );
    calls.set(0);
    assert_eq!(
        (check(&bytes, da(100, 100), 0, 100), calls.get()),
        (Ok(da(100, 100)), 1)
    );
    calls.set(0);
    let err = check(&bytes, da(100, 100), 0, 101);
    assert!(err.is_err_and(|e| e.contains("101") && e.contains("100")) && calls.get() == 1);
    let (g1, g2) = (1u64 << 30, 2u64 << 30);
    let (_, dev_allow) = open_target_with_reserve(&dev, None, |_| g2, 0, g1, |_| Ok(())).unwrap();
    assert_eq!(dev_allow, da(g2, g1));
    assert!(check(&dev, dev_allow, g1, g2).is_ok());
    assert!(check(&dev, dev_allow, 0, g2).is_err_and(|e| e.contains("ordinary memory")));
    assert!(check(&dev, dev_allow, g2, g2 + 1).is_err_and(|e| e.contains("peak")));
    calls.set(0);
    let got = open_target_with_reserve(&off, None, |_| probe(99), 0, 0, |t| Ok(t.memory));
    assert_eq!((got.unwrap(), calls.get()), ((Memory::Off, da(0, 0)), 0));
    let g = stepper::<Norm, Swiglu>(&Config::toy(1, 16));
    let mut base = host_settings();
    base.memory = Memory::Bytes(256 << 20);
    let (peak, raw) = (2u64 << 20, 256u64 << 20);
    let cur = Recipe::default();
    let open = |t: &Settings| Engine::open(g.clone(), 16, &cur, t).map_err(|e| e.to_string());
    // Live co-resident drafter on shared Settings::ledger must not double-charge.
    let _draft = Engine::open(g.clone(), 16, &cur, &base).unwrap();
    let got = open_target_with_reserve(&base, None, |_| peak, 1 << 20, 0, open).unwrap();
    assert_eq!(got.1, da(peak, peak));
    let (res, bud) = (got.0.memory_reserve(), got.0.memory_budget());
    assert_eq!((res, bud), (peak, Some(raw - peak)));
}

#[test]
fn ledger_reserve_floor() {
    use tessera_gpukit::Platform;
    use tessera_lower::Plan;
    use tessera_run::{Base, run::reserve_charge as rc};
    let (mem, r, mib, gib) = (16u64 << 30, 2u64 << 30, 1u64 << 20, 1u64 << 30);
    let mut p = Platform::host(tessera_gpukit::Limits::host(1));
    (p.memory, p.integrated) = (mem, false);
    let db = |bud, avail, memory, peak, leased| {
        let mut s = host_settings();
        (s.memory, s.memory_reserve, s.memory_reserve_attic) = (memory, peak, leased);
        let mut b = Base::new(memory, &p);
        b.budget = bud;
        b.set_device_reserve(&s, avail);
        b.avail_budget()
    };
    let raw = Base::new(Memory::Device, &p).budget.unwrap();
    assert_eq!(
        db(Some(8 * gib), gib, Memory::Bytes(1), r, mib),
        Some(6 * gib)
    );
    assert_eq!(db(None, gib, Memory::Off, r, mib), None);
    assert_eq!(db(Some(100), 0, Memory::Bytes(1), r, 1000), Some(0));
    assert_eq!(
        (rc(Memory::Bytes(1), r, mib), rc(Memory::Device, r, mib)),
        (r, r - mib)
    );
    assert_eq!(
        db(Some(raw), gib, Memory::Device, r, 0),
        Some(raw + gib - r)
    );
    for (l, w) in [(0, 1100), (100, 1200), (200, 1300), (500, 1300)] {
        assert_eq!(db(Some(1000), 300, Memory::Device, 200, l), Some(w));
    }
    assert_eq!(db(Some(8 * gib), 0, Memory::Device, r, gib), Some(7 * gib));
    let mut h = Base::new(Memory::Bytes(1000), &p);
    h.record_reserve(200, 300, 500, 50);
    assert!((h.reserve, h.reserve_held, h.reserve_attic) == (200, 200, 200));
    assert_eq!((h.reserve_charged, h.avail_budget()), (50, Some(950)));
    let pl = |n| Plan {
        buffers: vec![n],
        ..Plan::default()
    };
    let mut sh = host_settings();
    sh.memory = Memory::Bytes(12288);
    let mut ts = sh.clone();
    ts.memory_reserve = 9216;
    let mut dr = Base::for_settings(&sh, &Platform::default());
    dr.adopt(&pl(8192));
    dr.sync_ledger(0);
    let mut tg = Base::for_settings(&ts, &Platform::default());
    tg.set_device_reserve(&ts, 0);
    assert_eq!(tg.avail_budget(), Some(3072));
    assert!(tg.try_reserve(3072).is_ok() && tg.try_reserve(3073).is_err());
    assert!(dr.try_reserve(9216).is_ok() && dr.try_reserve(9217).is_err());
    drop(dr);
    assert_eq!(tg.avail_budget(), Some(3072));
    drop(tg);
    let mut dp = Platform::preset("cuda", "sm_80").unwrap();
    dp.memory = 10_000;
    let mut ds = host_settings();
    ds.memory = Memory::Device;
    let mut dd = Base::for_settings(&ds, &dp);
    dd.set_device_reserve(&ds, 4_000);
    dd.adopt(&pl(1_500));
    dd.sync_ledger_net(0, 1_000);
    let mut dts = ds.clone();
    (dts.memory_reserve, dts.memory_reserve_attic) = (1_900, 1_000);
    let mut dt = Base::for_settings(&dts, &dp);
    dt.set_device_reserve(&dts, 3_000);
    assert_eq!(
        (dd.reserved_bytes(), dt.avail_budget()),
        (500, Some(11_100))
    );
    assert!(dt.try_reserve(11_100).is_ok() && dt.try_reserve(11_101).is_err());
    dt.adopt(&pl(11_100));
    dt.sync_ledger_net(0, 3_000);
    assert_eq!(dd.avail_budget(), Some(1_900));
    assert!(dd.try_reserve(1_900).is_ok() && dd.try_reserve(1_901).is_err());
    assert_eq!(
        (dd.reserved_bytes(), dt.avail_budget()),
        (900, Some(11_100))
    );
    assert!(dt.try_reserve(11_100).is_ok() && dt.try_reserve(11_101).is_err());
    drop(dd);
    let mut dd2 = Base::for_settings(&ds, &dp);
    dd2.set_device_reserve(&ds, 1_000);
    assert_eq!(dd2.avail_budget(), Some(1_900));
    assert!(dd2.try_reserve(1_900).is_ok() && dd2.try_reserve(1_901).is_err());
    let (m, _g) = (1u64 << 20, tessera_run::sizer::sizing());
    let (sp, mut ss) = (pl(m as usize), host_settings());
    for mem in [Memory::Device, Memory::Bytes(8 << 20), Memory::Off] {
        (ss.memory, ss.memory_reserve, ss.memory_held) = (mem, 0, 0);
        ss.memory_reserve_attic = 0;
        let _d = tessera_run::open(sp.clone(), &ss).unwrap();
        let raw = Base::new(mem, &tessera_run::sizer::platform(&ss)).budget;
        for (r, h, l) in [(m / 2, 0, 0), (2 * m, m, 0), (2 * m, 3 * m, m)] {
            let la = if mem == Memory::Device { l } else { 0 };
            (ss.memory_reserve, ss.memory_held, ss.memory_reserve_attic) = (r, h, la);
            let t = tessera_run::open(sp.clone(), &ss).unwrap();
            let (b, ch, wb) = (t.base(), r - la, raw.map(|x| x.saturating_sub(r - la)));
            assert!(b.reserve == r && b.reserve_held == h.min(r) && b.reserve_attic == la);
            assert!(b.reserve_charged == ch && b.live == m && b.avail_budget() == wb);
        }
    }
}
