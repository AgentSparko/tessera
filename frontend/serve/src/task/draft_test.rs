use super::draft::{SpecRun, retune_step, serve_tuned, settle};
use super::intake::{Arrival, Feed, Waker};
use super::tune::{Asked, ReloadMode, Tuner};
use std::sync::mpsc;
use tessera_engine::metrics::WAITING;
use tessera_engine::{Engine, Error, Norm, Recipe, Request, Settings, Sink, SpecStats};
use tessera_engine::{testing::host_settings, turns::Turns};
use tessera_models::{decoder::Config, decoder::stepper, shared::Swiglu};
use tessera_tasks::{Job, api::Tune};
#[test]
fn draft_waiting_metrics() {
    struct Spy(Vec<u64>, Option<mpsc::Sender<Job>>, usize);
    impl SpecRun for Spy {
        fn generate(&mut self, _: Request, _: &mut Sink) -> Result<SpecStats, Error> {
            self.0.push(WAITING.get());
            if let Some(tx) = self.1.take() {
                tx.send(Job::new(Request::default(), Box::new(|_| true)))
                    .unwrap();
                self.0.push(WAITING.get());
            }
            if self.2 > 0 && self.0.len() >= self.2 {
                return Err(Error::Guided);
            }
            Ok(SpecStats::default())
        }
        fn settle(&mut self) -> Result<(), Error> {
            Ok(())
        }
        fn follow(&mut self) -> Result<(), Error> {
            Ok(())
        }
    }
    let job = || Job::new(Request::default(), Box::new(|_| true));
    let feed = |rx| Feed::new(rx, Box::new(Arrival::default()));
    let peer = job();
    let ((tx, rx), mut spy) = (mpsc::channel(), Spy(Vec::new(), None, 0));
    tx.send(job()).unwrap();
    spy.1 = Some(tx);
    serve_tuned(&Settings::default(), &mut feed(rx), None, "test", &mut spy).unwrap();
    assert_eq!((spy.0, WAITING.get()), (vec![1, 2, 1], 1));
    let ((tx, rx), mut spy) = (mpsc::channel(), Spy(Vec::new(), None, 2));
    (0..3).for_each(|_| tx.send(job()).unwrap());
    drop(tx);
    assert!(serve_tuned(&Settings::default(), &mut feed(rx), None, "test", &mut spy).is_err());
    assert_eq!((spy.0, WAITING.get()), (vec![3, 2], 1));
    drop(peer);
    assert_eq!(WAITING.get(), 0);
}
#[test]
fn mtp_recipe_paged() {
    let (s, mut o) = (
        tessera_engine::testing::host_settings(),
        crate::start::Options::default(),
    );
    let d = |o: &_| super::mtp::draft_recipe((o, &s), Default::default(), &None, true);
    assert!(d(&o).kept.page().is_none());
    o.kv_stores.push("ram:,size=1M".into());
    assert!(d(&o).kept.page().is_some());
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
