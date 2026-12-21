use crate::ranks::{Links, Ranks};
use std::net::TcpListener;
use tessera_engine::decoder::stepper;
use tessera_engine::form::BF16_FORM;
use tessera_engine::shared::Swiglu;
use tessera_engine::testing::{float_weights, host_settings, row};
use tessera_engine::{Asks, DType, Engine, Norm, Pins, Place, Recipe, Settings, Tag};
use tessera_models::decoder;
use tessera_testkit::{tcp_bind, tcp_pair};
/// A faux-weight engine as one of `ranks`.
fn engine(ranks: &Ranks, asks: Option<Asks>) -> Engine {
    let settings = Settings {
        asks,
        ..host_settings()
    };
    let links = ranks
        .join(&settings, &Default::default(), &Default::default())
        .unwrap();
    opened(ranks, links, &settings).unwrap()
}
/// Opens and loads the faux engine, then syncs ranks.
fn opened(ranks: &Ranks, links: Option<Links>, settings: &Settings) -> Result<Engine, String> {
    let g = stepper::<Norm, Swiglu>(&decoder::Config::qwen3_small());
    let stored = float_weights(&g, 3);
    let at = (&Recipe::default(), settings);
    let mut engine = ranks.open(links, g, 16, at)?;
    engine.load(&stored).map_err(|e| e.to_string())?;
    engine.ready().map_err(|e| e.to_string())?;
    Ok(engine)
}
/// Rank 0 and rank 1 of two, on loopback listeners.
pub(crate) fn pair() -> [Ranks; 2] {
    let [mine, theirs] = [(); 2].map(|()| tcp_bind().unwrap());
    let addr = |l: &TcpListener| l.local_addr().unwrap().to_string();
    let peers = format!("{},{}", addr(&mine), addr(&theirs));
    let at = |rank: u32, listener| {
        let mut ranks = Ranks::default();
        ranks.flag("--rank", &rank.to_string()).unwrap();
        ranks.flag("--peers", &peers).unwrap();
        ranks.listen(listener);
        ranks
    };
    [at(0, mine), at(1, theirs)]
}
#[test]
fn ranks_match() {
    tcp_pair().unwrap();
    let [mine, theirs] = pair();
    let follower = std::thread::spawn(move || engine(&theirs, None).follow().unwrap());
    let asks = Asks::default();
    let mut lead = engine(&mine, Some(asks.clone()));
    let mut alone = engine(&Ranks::default(), None);
    for rows in [vec![row(0, 5, 0), row(1, 7, 0)], vec![row(0, 4, 1)]] {
        assert_eq!(lead.step(&rows).unwrap(), alone.step(&rows).unwrap());
    }
    assert!(lead.kernels().contains_key("all_reduce"));
    // An ask times both ranks until it drops.
    let ask = asks.hold();
    lead.settle().unwrap();
    lead.step(&[row(0, 3, 2)]).unwrap();
    drop(ask);
    lead.settle().unwrap();
    let ranks = lead.ranks().unwrap();
    assert_eq!(ranks.launches, 1);
    assert!(ranks.profiles.iter().all(Option::is_some));
    lead.dismiss().unwrap();
    follower.join().unwrap();
    let mut bad = Ranks::default();
    assert!(bad.flag("--peers", "nowhere").is_none());
    assert!(bad.flag("--rank", "1").is_some() && bad.follows());
    assert!(bad.flag("--sums", "auto").is_some());
    assert!(bad.flag("--moe", "ep+24").is_some() && bad.flag("--moe", "ep+0").is_none());
    assert!(bad.flag("--moe", "tp2+64").is_some() && bad.flag("--moe", "tp2+0").is_none());
    assert!(bad.flag("--moe", "tp0+64").is_none());
    // Place::settle matches narrow activations and keeps explicit wire pins.
    let mut bf16_place = Place::mesh(2, Vec::new(), false).with_link(2e-6, 2.5e10, Tag::Measured);
    assert_eq!(bf16_place.cluster.links[0].tag, Tag::Measured);
    assert_eq!(bf16_place.cluster.links[0].rate, 2.5e10);
    let bf16_pins = Pins::default().activations(BF16_FORM);
    bf16_place.settle(None, &bf16_pins);
    assert_eq!(bf16_place.wire, Some(DType::Bf16));
    let mut pinned = Place::mesh(2, Vec::new(), false).with_wire(Some(DType::F32));
    pinned.settle(None, &bf16_pins);
    assert_eq!(pinned.wire, Some(DType::F32));
}
#[test]
fn sizes_ranks_offline() {
    let guard = tessera_engine::sizer::sizing();
    let mut ranks = Ranks::default();
    ranks.flag("--rank", "1").unwrap();
    ranks.flag("--peers", "127.0.0.1:1,127.0.0.2:1").unwrap();
    ranks.flag("--sums", "arx").unwrap();
    assert!(!ranks.follows());
    let settings = host_settings();
    let links = ranks
        .join(&settings, &Default::default(), &Default::default())
        .unwrap();
    let g = stepper::<Norm, Swiglu>(&decoder::Config::qwen3_small());
    let at = (&Recipe::default(), &settings);
    let _engine = ranks.open(links, g, 16, at).unwrap();
    assert!(guard.sized().weights > 0);
}
#[test]
fn ranks_reload_together() {
    let [lead, other] = pair();
    let settings = host_settings();
    let rejoin = |ranks: &Ranks| ranks.rejoin(&settings, &Default::default()).unwrap();
    let theirs = settings.clone();
    let follower = std::thread::spawn(move || {
        let rejoin = |ranks: &Ranks| ranks.rejoin(&theirs, &Default::default()).unwrap();
        let mut eng = opened(&other, rejoin(&other), &theirs).unwrap();
        let ask = eng.heed().unwrap();
        eng.agree(Ok(())).unwrap().unwrap();
        drop(eng);
        // This rank fails its reload: its links drop unopened.
        drop(rejoin(&other));
        let mut eng = opened(&other, rejoin(&other), &theirs).unwrap();
        eng.follow().unwrap();
        ask
    });
    let mut eng = opened(&lead, rejoin(&lead), &settings).unwrap();
    eng.tune_ranks(b"{}").unwrap();
    assert_eq!(eng.agree(Ok(())).unwrap(), Ok(()));
    drop(eng);
    // One rank's failure fails the others, so all roll back.
    assert!(opened(&lead, rejoin(&lead), &settings).is_err());
    let mut eng = opened(&lead, rejoin(&lead), &settings).unwrap();
    let mut alone = opened(&Ranks::default(), None, &settings).unwrap();
    let rows = [row(0, 5, 0)];
    assert_eq!(eng.step(&rows).unwrap(), alone.step(&rows).unwrap());
    eng.dismiss().unwrap();
    assert_eq!(follower.join().unwrap().as_deref(), Some(&b"{}"[..]));
}
#[test]
fn mentat_flags() {
    use crate::start::Options;
    use tessera_frontend_settings::MentatEnv;
    let mut o = Options::default();
    assert!(o.ranks.flag("--tclass", "256").is_none() && o.ranks.flag("--tclass", "106").is_some());
    assert!(o.flag("--mentat", "localhost:6379".into()).is_some());
    assert!(o.ranks.alone() && o.ranks.count() == 1);
    assert!(o.flag("--ranks", "0".into()).is_none() && o.flag("--peer-port", "0".into()).is_none());
    assert!(
        o.flag("--mentat-shape", "star".into()).is_none()
            && o.flag("--mentat-shape", "ring".into()).is_some()
    );
    assert!(o.ranks.validate_mentat().is_err());
    for (k, v) in [
        ("--group", "g"), ("--ranks", "4"), ("--head", "10.0.0.1"),
        ("--peer-port", "29501"), ("--join-timeout", "0"),
    ] {
        assert!(o.flag(k, v.into()).is_some(), "{k}");
    }
    assert!(!o.ranks.alone() && o.ranks.count() == 4 && o.ranks.validate_mentat().is_ok());
    assert!(o.flag("--rank", "0".into()).is_some() && o.ranks.validate_mentat().is_err());
    let mut env_r = Ranks::default();
    let bad = MentatEnv { shape: Some("bad".into()), ..Default::default() };
    assert!(env_r.apply_mentat(&bad).is_err());
    let good = MentatEnv {
        addr: Some("127.0.0.1".into()), group: Some("eg".into()), head: Some("10.0.0.1".into()),
        ranks: Some(2), shape: Some("mesh".into()), port: Some(29502), timeout: Some(30),
    };
    assert!(env_r.apply_mentat(&good).is_ok() && !env_r.alone() && env_r.count() == 2);
    use std::sync::{Arc, Mutex};
    use tessera_engine::progress::{Event, Progress, Report, State};
    struct Spy(Mutex<Vec<State>>);
    impl Report for Spy {
        fn report(&self, e: &Event) {
            assert_eq!(&*e.name, "join ranks");
            self.0.lock().unwrap().push(e.state);
        }
    }
    let hit = |n| {
        let (s, mut r) = (Arc::new(Spy(Default::default())), Ranks::default());
        assert!(r.flag("--mentat", "bad://addr").is_some() && r.flag("--ranks", n).is_some());
        assert!(r.start_mentat("d", &host_settings(), &Progress::new(s.clone())).is_err());
        s.0.lock().unwrap().clone()
    };
    assert!(hit("2") == [State::Start, State::Stopped] && hit("1").is_empty());
}
#[test]
fn control_kept_with_arx() {
    use crate::ranks::{ControlMode, SharedControl, control_mode};
    use std::{cell::RefCell, rc::Rc, time::Duration};
    use tessera_engine::comm::{
        Blocking, CONTROL_CAPACITY, CONTROL_MAX_INLINE, ControlTransport, Memory, Transport,
        exchange_regions,
    };
    assert_eq!(control_mode(false, false), ControlMode::HostOnly);
    assert_eq!(control_mode(false, true), ControlMode::FullFabric);
    assert_eq!(control_mode(true, true), ControlMode::ControlFabric);
    assert_eq!(control_mode(true, false), ControlMode::HostOnly);
    let w = Duration::from_secs(10);
    let f = Memory::ranks(2, &exchange_regions(2, CONTROL_CAPACITY));
    let s = Memory::ranks(2, &exchange_regions(2, CONTROL_CAPACITY * 2));
    std::thread::scope(|sc| {
        for (r, (fl, sl)) in f.into_iter().zip(s).enumerate() {
            sc.spawn(move || {
                let ctl = ControlTransport::new(
                    Blocking::new(fl, CONTROL_CAPACITY, w),
                    Blocking::new(sl, CONTROL_CAPACITY * 2, w),
                    CONTROL_MAX_INLINE,
                )
                .unwrap();
                let sh: Rc<RefCell<Box<dyn Transport>>> = Rc::new(RefCell::new(Box::new(ctl)));
                let [mut a, mut b] = [SharedControl(sh.clone()), SharedControl(sh)];
                assert_eq!(a.exchange(&[r as u8]).unwrap(), vec![vec![0], vec![1]]);
                let big = if r == 0 {
                    vec![9u8; CONTROL_MAX_INLINE + 64]
                } else {
                    vec![]
                };
                assert_eq!(b.exchange(&big).unwrap()[0].len(), CONTROL_MAX_INLINE + 64);
            });
        }
    });
}
