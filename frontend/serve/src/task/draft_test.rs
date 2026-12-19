use super::draft::{SpecRun, retune_step, serve_tuned, settle};
use super::intake::{Arrival, Feed, Waker};
use super::tune::{Asked, ReloadMode, Tuner};
use std::sync::{Arc, mpsc, mpsc::Sender};
use tessera_engine::{Engine, Error, Event, Norm, Recipe, Request, Settings, Sink, SpecStats};
use tessera_engine::{PathSeg, Pins, form, testing::host_settings, turns::Turns};
use tessera_engine::{metrics::WAITING, progress::Progress, progress::Unit};
use tessera_models::{decoder::Config, decoder::stepper, shared::Swiglu};
use tessera_tasks::{Job, api::Info, api::Tune};
#[test]
fn draft_waiting_metrics() {
    struct Spy(Vec<u64>, Option<mpsc::Sender<Job>>, usize, Option<Error>);
    impl SpecRun for Spy {
        fn generate(&mut self, _: Request, sink: &mut Sink) -> Result<SpecStats, Error> {
            self.0.push(WAITING.get());
            if let Some(err) = self.3.take() {
                return Err(err);
            }
            if let Some(tx) = self.1.take() {
                let _ = tx.send(Job::new(Request::default(), Box::new(|_| true)));
                self.0.push(WAITING.get());
            }
            if self.2 > 0 && self.0.len() >= self.2 {
                return Err(Error::Guided);
            }
            let _ = sink(Event::Token(7));
            Ok(SpecStats::default())
        }
        fn settle(&mut self) -> Result<(), Error> {
            Ok(())
        }
        fn follow(&mut self) -> Result<(), Error> {
            Ok(())
        }
    }
    let mk = |c: Sender<_>| Job::new(Default::default(), Box::new(move |e| c.send(e).is_ok()));
    let feed = |rx| Feed::new(rx, Box::new(Arrival::default()));
    let ((ev, got), (tx, rx)) = (mpsc::channel(), mpsc::channel());
    let (peer, d) = (mk(ev.clone()), Settings::default());
    tx.send(mk(ev.clone())).unwrap();
    let mut spy = Spy(vec![], Some(tx), 0, None);
    serve_tuned(&d, &mut feed(rx), None, ("test", true), &mut spy).unwrap();
    assert_eq!((spy.0, WAITING.get()), (vec![1, 2, 1], 1));
    let (mut s, (tx, rx), r) = (host_settings(), mpsc::channel(), Default::default());
    s.memory = tessera_engine::Memory::Bytes(1);
    let g = stepper::<Norm, Swiglu>(&Config::toy(1, 16));
    let mut spy = Spy(vec![], None, 3, Engine::open(g, 16, &r, &s).err());
    (0..4).for_each(|_| tx.send(mk(ev.clone())).unwrap());
    drop((tx, ev));
    assert!(serve_tuned(&s, &mut feed(rx), None, ("t", true), &mut spy).is_err());
    assert_eq!((spy.0, WAITING.get()), (vec![4, 3, 2], 1));
    drop(peer);
    let got: Vec<_> = got.iter().collect();
    let e = &got[1];
    assert!(matches!(e, Event::Error { message: m, retryable: false } if m.contains("available")));
    assert!(got[2] == Event::Token(7) && WAITING.get() == 0);
}
#[test]
fn mtp_recipe_paged() {
    let (s, mut o) = (host_settings(), crate::start::Options::default());
    let d = |o: &_| super::mtp::draft_recipe((o, &s), Default::default(), &None, true);
    assert!(d(&o).kept.page().is_none());
    o.kv_stores.push("ram:,size=1M".into());
    assert!(d(&o).kept.page().is_some());
    let mut c = tessera_engine::qwen35::small();
    (c.stack.max_seqs, c.stack.max_context) = (1, 16);
    c.stack.taps = vec![tessera_engine::qwen35::mtp_tap_layer(&c)];
    let tg = tessera_engine::qwen35::stepper(&c);
    let mg = tessera_engine::qwen35::mtp_stepper(&tessera_engine::qwen35::mtp_config(&c));
    let mut e = Engine::open(tg, 16, &Recipe::default(), &s).unwrap();
    let mut dr = tessera_engine::MtpDrafter::open(mg, 16, &Recipe::default(), &s).unwrap();
    let mut mo = crate::start::Options::default();
    mo.given.insert("--prefix-marks", vec!["0".into()]);
    assert!(super::mtp::check_mtp_marks(&mo, &mut e, &mut dr).is_ok());
    mo.given.insert("--prefix-marks", vec!["64".into()]);
    assert!(super::mtp::check_mtp_marks(&mo, &mut e, &mut dr).is_err());
    mo.given.insert("--reuse-prefix", vec![]);
    assert!(super::mtp::check_mtp_marks(&mo, &mut e, &mut dr).is_ok());
}
#[test]
fn retune_target_paths() {
    let g = stepper::<Norm, Swiglu>(&Config::toy(1, 16));
    let o = crate::start::Options::default();
    let (s, mut cur) = (host_settings(), Recipe::default());
    cur.shape.set("spec:tree_budget", 8).unwrap();
    let mut eng = Engine::open(g.clone(), 16, &cur, &s).unwrap();
    let seat = Turns::new(tessera_routes::mocks::RULES).seat("m", 0, 0);
    seat.loaded(1, 0.0, 1);
    let t = Tuner::new("m", &eng, &g, 4, &cur, (Waker::Seat(seat.asker()), None))
        .reload_mode(ReloadMode::Retune);
    let call = |e: &mut Engine, c: &mut Recipe, a: Asked| {
        let (err, fatal) = retune_step((&o, &s), (e, c), a.recipe, (4, 8));
        settle(&t, fatal, |t| t.loaded(e, c, 0.0, err))
    };
    let ok = br#"{"recipe":{"shape":[["spec:tree_budget",8],["attn_res:warps",4]]}}"#;
    let step = tessera_engine::turns::Turn::Step { admit: true };
    assert!(t.apply(ok).unwrap()["live"] == false && seat.next() == step);
    let taken = t.take().unwrap();
    seat.stepped((false, 0), 1);
    assert!(call(&mut eng, &mut cur, taken).is_ok() && seat.next() == step);
    let r = t.recipe();
    assert_eq!((r["loads"].as_u64(), r["error"].is_null()), (Some(1), true));
    assert_eq!(eng.knob("attn_res", "warps", 1), Some(4));
    let kr = br#"{"recipe":{"kept_rows":8}}"#;
    assert_eq!(t.apply(kr).unwrap()["live"], false);
    call(&mut eng, &mut cur, t.take().unwrap()).unwrap();
    assert!(t.recipe()["error"].to_string().contains("full reload"));
    assert!(cur.kept_rows.is_none() && cur.shape.get("attn_res", "warps") == Some(4));
    let mut bad = cur.clone();
    (bad.favor, bad.require_favored) = (Some("no_such_rule".into()), true);
    let a = Asked {
        recipe: bad,
        draft: None,
        ask: vec![],
        live: false,
        draft_reset: false,
        force: false,
    };
    let err = {
        t.apply(br#"{"force":true}"#).unwrap();
        t.take().unwrap();
        call(&mut eng, &mut cur, a).unwrap_err()
    };
    let r = t.recipe();
    assert_eq!(
        (r["error"].as_str(), &r["closed"]),
        (Some(err.as_str()), &true.into())
    );
    assert_eq!(r["recipe"], serde_json::json!(cur));
    assert!(t.apply(ok).unwrap_err().contains("worker stopped"));
}

#[test]
fn live_only_mode() {
    let g = stepper::<Norm, Swiglu>(&Config::toy(1, 16));
    let cur = Recipe::default();
    let eng = Engine::open(g.clone(), 16, &cur, &host_settings()).unwrap();
    let seat = Turns::new(tessera_routes::mocks::RULES).seat("m", 0, 0);
    let mk =
        |m| Tuner::new("m", &eng, &g, 4, &cur, (Waker::Seat(seat.asker()), None)).reload_mode(m);
    let put = |t: &Tuner, s| t.apply(format!(r#"{{"recipe":{{"shape":[{s}]}}}}"#).as_bytes());
    let t = mk(ReloadMode::Retune);
    let res = put(&t, r#"["spec:suffix_max",64]"#).unwrap();
    assert!(res["applying"] == true && res["live"] == true);
    let asked = t.take().unwrap();
    assert!(asked.live && asked.recipe.shape.get("spec", "suffix_max") == Some(64));
    t.loaded_live(&asked.recipe, 0.001);
    assert_eq!(t.recipe()["loads"], serde_json::json!(1));
    for s in [
        r#"["spec:tree_budget",8]"#,
        r#"["spec:dflash_overlap",0]"#,
        r#"["spec:ttt_lr",100]"#,
        r#"["spec:dual_dwell",12]"#,
        r#"["spec:tree_budget",8],["attn_res:warps",4]"#,
    ] {
        assert!(put(&t, s).unwrap_err().contains("boot-only spec"));
    }
    let res = put(&t, r#"["spec:lp_scale",1200],["attn_res:warps",4]"#).unwrap();
    assert!(res["live"] == false && res["lowered"].is_object() && !t.take().unwrap().live);
    let err = t.apply(br#"{"draft":{"shape":[]}}"#).unwrap_err();
    assert!(err.contains("no drafter"));
    let t = mk(ReloadMode::LiveOnly);
    assert_eq!(t.schema()["reload_mode"], "live_only");
    let res = put(&t, r#"["spec:draft_mode",2],["spec:draft_chain",2]"#).unwrap();
    assert_eq!(res["live"], true);
    t.loaded_live(&t.take().unwrap().recipe, 0.001);
    assert_eq!(t.apply(b"{}").unwrap()["unchanged"], true);
    assert!(t.apply(br#"{"force":true}"#).is_err());
    assert!(put(&t, r#"["attn_res:warps",4]"#).is_err());
}

#[test]
fn ranked_guided_steps() {
    use super::draft::guided_steps;
    use tessera_engine::Steps;
    assert_eq!(guided_steps(false, true), Ok((None, Steps::Masked)));
    assert_eq!(guided_steps(false, false), Ok((None, Steps::Plain)));
    assert_eq!(
        guided_steps(true, false),
        Ok((Some("batched speculative decoding"), Steps::Plain))
    );
    assert!(guided_steps(true, true).is_err());
}
fn open_spec_pair(
    ranks: &crate::ranks::Ranks,
    tr: &Recipe,
    mr: &Recipe,
) -> (Engine, tessera_engine::MtpDrafter) {
    let s = host_settings();
    let tg = stepper::<Norm, Swiglu>(&Config::toy(2, 128));
    let mut mc = tessera_engine::qwen35::small();
    (mc.stack.max_seqs, mc.stack.max_context) = (2, 128);
    let mg = tessera_engine::qwen35::mtp_stepper(&tessera_engine::qwen35::mtp_config(&mc));
    let (tw, mw) = (
        tessera_engine::testing::float_weights(&tg, 3),
        tessera_engine::testing::float_weights(&mg, 7),
    );
    let links = ranks.rejoin(&s, tr).unwrap();
    let (t_links, d_links) = super::draft::split_links(links);
    let mut e = ranks.open(t_links, tg, 128, (tr, &s)).unwrap();
    e.load(&tw).unwrap();
    let (sums, grid, link) = d_links.unwrap();
    let place = tessera_engine::Place::mesh(sums.ranks() as usize, Vec::new(), false)
        .with_link(link.latency, link.rate, link.tag)
        .with_grid(grid);
    let mut d = tessera_engine::MtpDrafter::open_ranked(mg, 128, (mr, &s), place, sums).unwrap();
    d.load(&mw).unwrap();
    e.ready().unwrap();
    (e, d)
}
fn spec_opts(
    ranks: crate::ranks::Ranks,
    slots: usize,
    kv_stores: Vec<String>,
) -> crate::start::Options {
    crate::start::Options {
        ranks,
        slots,
        kv_stores,
        ..crate::start::Options::default()
    }
}
#[test]
fn spec_kv_startup() {
    use super::generate::{kv_ready, kv_ready_with};
    use super::mtp::{ready_mtp_kv, ready_mtp_peer};
    use tessera_engine::{kv::KvConfig, progress::Progress};
    let paged = Recipe {
        kept: Engine::paged_layout(),
        kept_rows: Some(32),
        ..Recipe::default()
    };
    let (s, p) = (host_settings(), Progress::default());
    // Default RAM mismatch across ranks attaches none without hanging.
    let [lead, other] = crate::ranks_test::pair();
    let (r1, p1) = (paged.clone(), p.clone());
    let f = std::thread::spawn(move || {
        let (mut e, mut d) = open_spec_pair(&other, &r1, &r1);
        let o = spec_opts(other, 2, Vec::new());
        let cfg = kv_ready_with((&o, &p1), Ok(None), &mut e).unwrap();
        let got = ready_mtp_peer(&o, &mut e, &mut d, cfg, &p1).unwrap();
        let tier = e.host_tier_info().is_some();
        e.follow().unwrap();
        (got, tier)
    });
    let (mut e, mut d) = open_spec_pair(&lead, &paged, &paged);
    let o = spec_opts(lead, 2, Vec::new());
    let ram = Some(KvConfig::default_ram(1 << 20));
    let cfg = kv_ready_with((&o, &p), Ok(ram.clone()), &mut e).unwrap();
    let got0 = ready_mtp_peer(&o, &mut e, &mut d, cfg, &p).unwrap();
    assert!(got0.is_none() && e.host_tier_info().is_none());
    e.dismiss().unwrap();
    assert_eq!(f.join().unwrap(), (None, false));
    // Target-only DFlash path matches default mismatch and explicit error.
    let [lead, other] = crate::ranks_test::pair();
    let (r1, s1, p1) = (paged.clone(), s.clone(), p.clone());
    let f = std::thread::spawn(move || {
        let (mut e, _) = open_spec_pair(&other, &r1, &r1);
        let mut o = spec_opts(other, 2, Vec::new());
        assert!(
            kv_ready_with((&o, &p1), Ok(None), &mut e)
                .unwrap()
                .is_none()
        );
        o.kv_stores = vec!["ram:,size=1M".into()];
        kv_ready(&o, &s1, &mut e, &p1)
    });
    let (mut e, _) = open_spec_pair(&lead, &paged, &paged);
    let o0 = spec_opts(lead, 2, Vec::new());
    assert!(kv_ready_with((&o0, &p), Ok(ram), &mut e).unwrap().is_none());
    let e0 = kv_ready(&o0, &s, &mut e, &p).unwrap_err();
    let e1 = f.join().unwrap().unwrap_err();
    assert!(e0.contains("ranks differ, kinds [0, 2]") && e1.contains("ranks differ, kinds [0, 2]"));
    // Asymmetric MTP drafter failure fails both ranks cleanly.
    let ssd = |tag: &str| {
        let d = tessera_testkit::scratch(&format!("{}-{tag}", std::process::id()));
        (vec![format!("ssd:{},size=1M", d.display())], d)
    };
    let [lead, other] = crate::ranks_test::pair();
    let ((k0, d0), (k1, d1)) = (ssd("mtpf0"), ssd("mtpf1"));
    std::fs::create_dir_all(&d1).unwrap();
    std::fs::write(d1.join("mtp"), b"x").unwrap();
    let (r1, s1, p1) = (paged.clone(), s.clone(), p.clone());
    let f = std::thread::spawn(move || {
        let (mut e, mut d) = open_spec_pair(&other, &r1, &r1);
        let o = spec_opts(other, 2, k1);
        ready_mtp_kv(&o, &s1, &mut e, &mut d, &p1)
    });
    let (mut e, mut d) = open_spec_pair(&lead, &paged, &paged);
    let o = spec_opts(lead, 2, k0);
    let m0 = ready_mtp_kv(&o, &s, &mut e, &mut d, &p).unwrap_err();
    let m1 = f.join().unwrap().unwrap_err();
    assert!(
        m0.contains("rank 1: mtp kv store:") && m1.contains("rank 1: mtp kv store:"),
        "{m0} | {m1}"
    );
    // SSD attaches, slot skew fails, and parse errors agree.
    let [lead, other] = crate::ranks_test::pair();
    let ((k0, d2), (k1, d3)) = (ssd("mtpok0"), ssd("mtpok1"));
    let (r1, s1, p1) = (paged.clone(), s.clone(), p.clone());
    let f = std::thread::spawn(move || {
        let (mut e, mut d) = open_spec_pair(&other, &r1, &r1);
        let mut o = spec_opts(other, 2, k1);
        let ok = ready_mtp_kv(&o, &s1, &mut e, &mut d, &p1)
            .unwrap()
            .is_some();
        let skew = ready_mtp_kv(&o, &s1, &mut e, &mut d, &p1);
        o.slots = 1;
        let skip = ready_mtp_kv(&o, &s1, &mut e, &mut d, &p1).unwrap();
        o.kv_stores = vec!["bogus".into()];
        let bad = ready_mtp_kv(&o, &s1, &mut e, &mut d, &p1);
        e.follow().unwrap();
        (ok, skew, skip, bad)
    });
    let (mut e, mut d) = open_spec_pair(&lead, &paged, &paged);
    let mut o = spec_opts(lead, 2, k0);
    let ok0 = ready_mtp_kv(&o, &s, &mut e, &mut d, &p).unwrap().is_some();
    o.slots = 1;
    let s0 = ready_mtp_kv(&o, &s, &mut e, &mut d, &p).unwrap_err();
    let k0_skip = ready_mtp_kv(&o, &s, &mut e, &mut d, &p).unwrap();
    o.kv_stores.clear();
    let b0 = ready_mtp_kv(&o, &s, &mut e, &mut d, &p).unwrap_err();
    e.dismiss().unwrap();
    let (ok1, s1, k1_skip, b1) = f.join().unwrap();
    let (s1, b1) = (s1.unwrap_err(), b1.unwrap_err());
    assert!(ok0 && ok1 && k0_skip.is_none() && k1_skip.is_none() && e.kv_store_stats().is_some());
    assert!(
        s0 == s1 && s0.contains("ranks differ, active [0, 1]"),
        "{s0} | {s1}"
    );
    assert!(
        b0.contains("rank 1:") && b1.contains("rank 1:"),
        "{b0} | {b1}"
    );
    for dir in [d0, d1, d2, d3] {
        let _ = std::fs::remove_dir_all(dir);
    }
}
#[test]
fn draft_head_recipe() {
    let (h, bf) = ([PathSeg::Field("head".into())], form::BF16_FORM);
    let (s, lm) = (host_settings(), Pins::all(form::named("mxfp8").unwrap()));
    let bp = lm.clone().pin("head", form::named("int4_g32").unwrap());
    let nat = lm.clone().pin("head", bf);
    let lb = Pins::all(bf).pin("head", bf);
    let mut o = spec_opts(Default::default(), 1, vec![]);
    let nm = |p: &Pins| (p.form(&h).name(), p.weights.name());
    let dr = |o: &_, p: &Pins, k| super::mtp::draft_recipe((o, &s), p.clone(), &None, k).pins;
    let chk = |o: &mut crate::start::Options, d: &str, l: &Pins, p: &Pins, w| {
        o.draft_lower.insert(Recipe::default()).pins = l.clone();
        let _ = (!d.is_empty()).then(|| o.flag("--draft-head-dtype", d.into()).unwrap());
        let a = nm(&super::draft::initial_draft_recipe(o, p.clone()).pins);
        assert_eq!((a, nm(&dr(o, p, false))), (w, w));
    };
    chk(&mut o, "", &lb, &bp, ("bf16", "bf16"));
    chk(&mut o, "int4_g32", &lb, &bp, ("int4_g32", "bf16"));
    assert_eq!(nm(&dr(&o, &Pins::default(), true)), ("bf16", "bf16"));
    assert_eq!(nm(&super::lowering(&o, Some(Pins::all(bf))).pins).0, "bf16");
    chk(&mut o, "native", &lm, &nat, ("bf16", "mxfp8"));
}
#[test]
fn draft_head_rejects() {
    let gate = |o: &_| super::pick(o).and_then(|e| super::hooks(o, e));
    let mut o = spec_opts(Default::default(), 1, Vec::new());
    let m = serde_json::from_str(r#"{"config.json":{}}"#).unwrap();
    o.config = tessera_bundle::Overrides::new(m);
    assert!(gate(&o).is_ok() && o.flag("--draft-head-dtype", "native".into()).is_some());
    assert!(gate(&o).is_ok() && o.flag("--draft-head-dtype", "int4_g32".into()).is_some());
    assert!(gate(&o).is_err() && o.given.insert("--draft", vec![]).is_none() && gate(&o).is_ok());
    assert!(o.given.insert("--mtp", vec![]).is_none() && gate(&o).is_ok());
    assert!(o.given.remove("--draft").is_some() && gate(&o).is_ok());
    let t = Arc::new(Turns::new(tessera_routes::mocks::RULES));
    let sl = Default::default();
    let st = Progress::default().step("l", Unit::Items, None);
    let info = Info {
        name: "m".into(),
        context: 16,
    };
    let l = super::Load::new(&o, info, &sl, st, None, &t);
    assert!(super::mtp::open(&l, host_settings()).is_err_and(|e| e.contains("headless")));
}
