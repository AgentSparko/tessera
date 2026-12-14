//! Live sequences rewind to what a fresh prefill gives.
use std::sync::{Arc, Mutex};
use tessera_engine::testing::{batch_events, collect_ids, req};
use tessera_engine::{Batch, Engine, Event, Fair, LiveId, Reason, Recipe, Request, Sink};

const A: [u32; 6] = [1, 3, 5, 2, 7, 4];
const B: [u32; 9] = [1, 3, 5, 2, 7, 4, 9, 6, 2];
const C: [u32; 10] = [1, 3, 5, 2, 7, 4, 8, 5, 11, 3];
const D: [u32; 5] = [9, 8, 7, 6, 5];

type Heard = Arc<Mutex<Vec<Event>>>;
type Open<'a> = &'a dyn Fn(&Recipe) -> Engine;

fn answer(stop: Option<usize>) -> (Request, Sink, Heard) {
    let heard: Heard = Arc::default();
    let log = heard.clone();
    let sink = move |e: Event| {
        let mut all = log.lock().unwrap();
        all.push(e);
        let n = all.iter().filter(|e| matches!(e, Event::Token(_))).count();
        stop.is_none_or(|limit| n < limit)
    };
    (req(&[], 6), Box::new(sink), heard)
}

fn generated(batch: &mut Batch, id: LiveId, stop: Option<usize>) -> Vec<u32> {
    let (request, sink, heard) = answer(stop);
    batch.live_generate(id, request, sink).unwrap();
    while batch.step().unwrap() {}
    collect_ids(&heard.lock().unwrap())
}

fn chances(batch: &Batch, id: LiveId, vocab: u32) -> Vec<f32> {
    let ids: Vec<u32> = (0..vocab).collect();
    let p = batch.live_peek(id, &ids).unwrap();
    assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-4);
    p
}

fn near(got: &[f32], want: &[f32]) {
    assert!(tessera_testkit::max_abs_diff(got, want) < 1e-5);
}

fn fresh(open: Open, vocab: u32, tokens: &[u32]) -> (Vec<f32>, Vec<u32>) {
    let mut engine = open(&Recipe::default());
    let mut batch = Batch::new(&mut engine, Box::new(Fair));
    let id = batch.live_open().unwrap();
    assert_eq!(batch.live_set(id, tokens).unwrap(), 0);
    let (p, ids) = (chances(&batch, id, vocab), generated(&mut batch, id, None));
    let mut other = open(&Recipe::default());
    let plain = batch_events(&mut Batch::new(&mut other, Box::new(Fair)), tokens, 6);
    assert_eq!(ids, collect_ids(&plain), "a live answer is a plain answer");
    (p, ids)
}

fn check(open: Open, vocab: u32, (recipe, reuse): (&Recipe, bool)) {
    let [
        (want_a, _),
        (want_b, ans_b),
        (want_c, ans_c),
        (want_d, ans_d),
    ] = [&A[..], &B, &C, &D].map(|s| fresh(open, vocab, s));
    let stopped =
        |log: &Heard| matches!(log.lock().unwrap().last(), Some(Event::Done(Reason::Stop)));
    let mut engine = open(recipe);
    let mut batch = Batch::new(&mut engine, Box::new(Fair));
    if reuse {
        batch.reuse();
    }
    let id = batch.live_open().unwrap();
    batch.live_set(id, &A).unwrap();
    let mark = batch.live_mark(id).unwrap();
    assert_eq!(batch.live_set(id, &B).unwrap(), A.len());
    near(&chances(&batch, id, vocab), &want_b);
    for kept in [A.len(), C.len()] {
        assert_eq!(batch.live_set(id, &C).unwrap(), kept);
        near(&chances(&batch, id, vocab), &want_c);
    }
    batch.live_rewind(id, mark).unwrap();
    assert_eq!(batch.live_tokens(id).unwrap(), A);
    near(&chances(&batch, id, vocab), &want_a);
    batch.live_set(id, &C).unwrap();
    assert_eq!(generated(&mut batch, id, None), ans_c);
    batch.live_set(id, &B).unwrap();
    let (request, sink, heard) = answer(None);
    batch.live_generate(id, request, sink).unwrap();
    batch.step().unwrap();
    batch.live_cancel(id).unwrap();
    assert!(stopped(&heard));
    assert!(batch.live_peek(id, &[0]).is_err());
    assert!(batch.live_tokens(id).unwrap().len() > B.len());
    batch.live_set(id, &B).unwrap();
    near(&chances(&batch, id, vocab), &want_b);
    assert_eq!(generated(&mut batch, id, Some(2)).len(), 2);
    // A rewind takes over a running answer.
    let (request, sink, heard) = answer(None);
    batch.live_set(id, &C).unwrap();
    batch.live_generate(id, request, sink).unwrap();
    batch.live_rewind(id, mark).unwrap();
    assert!(stopped(&heard));
    batch.live_set(id, &B).unwrap();
    assert_eq!(generated(&mut batch, id, None), ans_b);
    batch.live_release(id, mark).unwrap();
    assert!(batch.live_rewind(id, mark).is_err());
    assert_eq!(batch.live_set(id, &D).unwrap(), 0);
    near(&chances(&batch, id, vocab), &want_d);
    assert_eq!(generated(&mut batch, id, None), ans_d);
    batch.live_open().unwrap();
    assert!(batch.live_open().is_err());
    batch.live_close(id);
    let again = batch.live_open().unwrap();
    assert!(batch.live_set(id, &A).is_err() && batch.live_tokens(id).is_none());
    batch.live_set(again, &A).unwrap();
}

/// Checks live answers across dense, reused and paged slots.
pub fn live_sequences(open: Open, vocab: u32) {
    let mut dense = Recipe::default();
    dense.shape.parse("kv:snap_floor_mib=0").unwrap();
    let mut paged = dense.clone();
    paged.share_kept(128);
    for layout in [(&dense, false), (&dense, true), (&paged, true)] {
        check(open, vocab, layout);
    }
}
