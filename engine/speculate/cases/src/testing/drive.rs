//! Speculators built from a case, and the requests they run.

use super::build::Drafters;
use super::case::{Ask, Case, Kind, Len, Mode, Side};
use super::spec_events;
use std::sync::mpsc::{Receiver, channel};
use tessera_engine::testing::{collect_ids, req};
use tessera_engine::{Engine, Event, Request};
use tessera_engine_hooks::{Error, Sink};
use tessera_speculate::{
    BatchDFlash, BatchDfly, BatchMtp, CostModel, DflySpeculate, DualSelector, DualSpeculate,
    MtpSpeculate, SpecLen, SpecStats, Speculate,
};

/// One answer's events, with stats from a single speculator.
pub type Got = (Vec<Event>, Option<SpecStats>);

/// A speculator that runs one request at a time.
pub trait Solo {
    fn answer(&mut self, r: Request) -> (Vec<Event>, SpecStats);
    fn trail(&mut self);

    /// The token ids of one answer.
    fn ids(&mut self, r: Request) -> Vec<u32> {
        collect_ids(&self.answer(r).0)
    }
}

/// Leads `lead` to the end, or follows on `None`.
pub trait Lockstep {
    fn lockstep(&mut self, lead: Option<Request>) -> Result<(), Error>;
}

/// A speculator that runs many requests in rounds.
pub trait Many {
    fn put(&mut self, r: Request, sink: Sink);
    fn round(&mut self) -> bool;
    fn keep(&mut self);
    fn trail(&mut self);
}

macro_rules! solo {
    ($($ty:ident),*) => {$(
        impl Solo for $ty<'_> {
            fn answer(&mut self, r: Request) -> (Vec<Event>, SpecStats) {
                spec_events(|e| self.generate(r, e))
            }
            fn trail(&mut self) {
                self.follow().unwrap();
            }
        }
        impl Lockstep for $ty<'_> {
            fn lockstep(&mut self, lead: Option<Request>) -> Result<(), Error> {
                match lead {
                    Some(r) => self.generate(r, &mut |_| true).map(drop),
                    None => self.follow(),
                }
            }
        }
    )*};
}

macro_rules! many {
    ($($ty:ident),*) => {$(
        impl Many for $ty<'_> {
            fn put(&mut self, r: Request, sink: Sink) {
                self.submit(r, sink);
            }
            fn round(&mut self) -> bool {
                self.step().unwrap()
            }
            fn keep(&mut self) {
                self.reuse();
            }
            fn trail(&mut self) {
                self.follow().unwrap();
            }
        }
        impl Lockstep for $ty<'_> {
            fn lockstep(&mut self, lead: Option<Request>) -> Result<(), Error> {
                let Some(r) = lead else {
                    return self.follow();
                };
                self.submit(r, Box::new(|_| true));
                while self.step()? {}
                Ok(())
            }
        }
    )*};
}

solo!(MtpSpeculate, Speculate, DualSpeculate, DflySpeculate);
many!(BatchMtp, BatchDFlash, BatchDfly);

fn knob_fn(knobs: &[(String, String, usize)]) -> impl Fn(&str, &str) -> Option<usize> + use<> {
    let knobs = knobs.to_vec();
    move |kernel, name| {
        let hit = knobs.iter().find(|(k, n, _)| k == kernel && n == name);
        hit.map(|(_, _, v)| *v)
    }
}

/// The case's `spec` knobs for an engine.
pub(super) fn spec_knobs(side: &Side) -> tessera_lower::Knobs {
    let mut set = tessera_lower::Knobs::default();
    for (kernel, name, value) in side.knobs.iter().filter(|k| k.0 == "spec") {
        set.parse(&format!("{kernel}:{name}={value}")).unwrap();
    }
    set
}

fn spec_len(len: Len, cost: CostModel) -> SpecLen {
    match len {
        Len::Fixed(n) => SpecLen::fixed(n),
        Len::Adaptive(n) => SpecLen::adaptive(n, cost),
    }
}

fn selector(case: &Case) -> DualSelector {
    DualSelector::new(
        SpecLen::adaptive(3, CostModel::dual_dflash()),
        SpecLen::adaptive(2, CostModel::dual_mtp()).with_mtp_seeds(),
    )
    .with_dwell(case.drafter.dwell.unwrap_or(2))
    .with_probe(2)
}

/// Panics on setup this speculator lacks.
fn unsupported(side: &Side, knobs: bool, len: bool, headroom: bool) {
    assert!(knobs || side.knobs.is_empty(), "knobs unsupported here");
    assert!(len || side.spec_len.is_none(), "spec_len unsupported here");
    assert!(
        headroom || side.headroom.is_none(),
        "headroom unsupported here"
    );
}

fn solo<'a>(
    case: &Case,
    side: &Side,
    (page, depth): (usize, usize),
    target: &'a mut Engine,
    d: &'a mut Drafters,
) -> Box<dyn Solo + 'a> {
    let chunk = side.chunk.map(|c| c.of(page));
    assert!(
        !case.reuse || case.drafter.kind == Kind::Dflash,
        "reuse unsupported here"
    );
    match case.drafter.kind {
        Kind::Mtp => {
            unsupported(side, true, true, false);
            let mut s = MtpSpeculate::new(target, d.mtp.as_mut().unwrap(), depth).unwrap();
            s = s.with_knobs(knob_fn(&side.knobs));
            if let Some(len) = side.spec_len {
                s = s.with_spec_len(spec_len(len, CostModel::mtp()).with_mtp_seeds());
            }
            if let Some(c) = chunk {
                s = s.with_prefill_chunk(c);
            }
            Box::new(s)
        }
        Kind::Dflash => {
            unsupported(side, false, true, false);
            let mut s = Speculate::new(target, d.dflash.as_mut().unwrap()).unwrap();
            assert!(!case.reuse || s.reuse(), "{}: no reuse", case.name);
            if let Some(len) = side.spec_len {
                s = s.with_spec_len(spec_len(len, CostModel::dflash()));
            }
            if let Some(c) = chunk {
                s = s.with_prefill_chunk(c);
            }
            Box::new(s)
        }
        Kind::Dual => {
            unsupported(side, false, false, false);
            let (dr, mtp) = (d.dflash.as_mut().unwrap(), d.mtp.as_mut().unwrap());
            let mut s = DualSpeculate::new(target, dr, mtp, depth).unwrap();
            s = s.with_selector(selector(case));
            if let Some(c) = chunk {
                s = s.with_prefill_chunk(c);
            }
            Box::new(s)
        }
    }
}

fn many<'a>(
    case: &Case,
    side: &Side,
    (page, depth): (usize, usize),
    target: &'a mut Engine,
    d: &'a mut Drafters,
) -> Box<dyn Many + 'a> {
    let chunk = side.chunk.map(|c| c.of(page));
    let mut b: Box<dyn Many + 'a> = match case.drafter.kind {
        Kind::Mtp | Kind::Dual => {
            unsupported(side, true, false, true);
            let mtp = d.mtp.as_mut().unwrap();
            let mut b = match case.drafter.kind {
                Kind::Dual => {
                    let dr = d.dflash.as_mut().unwrap();
                    BatchMtp::new_dual(target, dr, mtp, depth, selector(case)).unwrap()
                }
                _ => BatchMtp::new(target, mtp, depth).unwrap(),
            };
            b = b.with_knobs(knob_fn(&side.knobs));
            if let Some(rows) = side.headroom {
                b = b.with_admit_headroom(rows);
            }
            if let Some(c) = chunk {
                b = b.with_prefill_chunk(c);
            }
            Box::new(b)
        }
        Kind::Dflash => {
            unsupported(side, true, true, false);
            let mut b = BatchDFlash::new(target, d.dflash.as_mut().unwrap()).unwrap();
            b = b.with_knobs(knob_fn(&side.knobs));
            if let Some(len) = side.spec_len {
                b = b.with_spec_len(spec_len(len, CostModel::dflash()));
            }
            if let Some(c) = chunk {
                b = b.with_prefill_chunk(c);
            }
            Box::new(b)
        }
    };
    if case.reuse {
        b.keep();
    }
    b
}

/// Follows rank 0 with `side`'s setup until it dismisses.
pub fn follow(
    case: &Case,
    side: &Side,
    at: (usize, usize, Mode),
    te: &mut Engine,
    d: &mut Drafters,
) {
    let (page, depth, mode) = at;
    match mode {
        Mode::Single => solo(case, side, (page, depth), te, d).trail(),
        Mode::Batch => many(case, side, (page, depth), te, d).trail(),
    }
}

/// Runs `asks` on one speculator with the leader's setup.
pub fn drive(
    case: &Case,
    at: (usize, usize, Mode),
    (target, d): (&mut Engine, &mut Drafters),
    asks: &[Request],
) -> Vec<Got> {
    let (page, depth, mode) = at;
    let mut out = Vec::new();
    match mode {
        Mode::Single => {
            let mut s = solo(case, &case.side, (page, depth), target, d);
            for (r, ask) in asks.iter().zip(&case.asks) {
                let (evs, stats) = s.answer(fresh(r, ask));
                out.push((evs, Some(stats)));
            }
            drop(s);
            if case.want.plan_hits {
                let hits = d.mtp.as_ref().map_or(0, |dr| dr.plan_hits());
                assert!(hits > 0, "{}: the drafter reused zero plans", case.name);
            }
        }
        Mode::Batch => {
            let mut b = many(case, &case.side, (page, depth), target, d);
            let mut rxs = Vec::new();
            for (r, ask) in asks.iter().zip(&case.asks) {
                for _ in 0..ask.after_steps.unwrap_or(0) {
                    assert!(b.round(), "{}: idle before a later request", case.name);
                }
                rxs.push(submit(&mut *b, fresh(r, ask), ask.cancel_after));
                if case.in_turn {
                    while b.round() {}
                }
            }
            while b.round() {}
            for rx in rxs {
                out.push((rx.try_iter().collect(), None));
            }
        }
    }
    out
}

/// A sink that sends each event to the receiver.
pub fn sink() -> (Sink, Receiver<Event>) {
    let (tx, rx) = channel();
    (Box::new(move |e| tx.send(e).is_ok()), rx)
}

/// Submits `reqs` together, steps until idle, and gives each answer.
pub fn run_all(b: &mut dyn Many, reqs: Vec<Request>) -> Vec<Vec<Event>> {
    let mut rxs = Vec::new();
    for r in reqs {
        let (s, rx) = sink();
        b.put(r, s);
        rxs.push(rx);
    }
    while b.round() {}
    rxs.into_iter().map(|rx| rx.try_iter().collect()).collect()
}

/// Runs `reqs` one after another and gives each answer.
pub fn run_each(b: &mut dyn Many, reqs: Vec<Request>) -> Vec<Vec<Event>> {
    let mut out = Vec::new();
    for r in reqs {
        out.extend(run_all(b, vec![r]));
    }
    out
}

/// Each prompt as a request.
pub fn asks<P: AsRef<[u32]>>(prompts: &[(P, usize)]) -> Vec<Request> {
    prompts.iter().map(|(p, n)| req(p.as_ref(), *n)).collect()
}

/// The token ids of each answer.
pub fn ids_of(answers: &[Vec<Event>]) -> Vec<Vec<u32>> {
    answers.iter().map(|a| collect_ids(a)).collect()
}

/// A copy of `r` with a fresh guide for `ask`.
pub fn fresh(r: &Request, ask: &Ask) -> Request {
    Request {
        tokens: r.tokens.clone(),
        max_tokens: r.max_tokens,
        stop: r.stop.clone(),
        guide: ask.guide.and_then(|g| super::guide(g, &r.tokens)),
        sampling: r.sampling,
        ..Request::default()
    }
}

fn submit(b: &mut dyn Many, r: Request, cancel: Option<usize>) -> Receiver<Event> {
    let (tx, rx) = channel();
    let mut seen = 0usize;
    let sink = move |e: Event| {
        if matches!(e, Event::Token(_)) {
            seen += 1;
        }
        let _ = tx.send(e);
        cancel.is_none_or(|n| seen < n)
    };
    b.put(r, Box::new(sink));
    rx
}
