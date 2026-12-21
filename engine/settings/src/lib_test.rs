use crate::{Asks, Ledger};
use std::sync::{Arc, Barrier, atomic::AtomicUsize, atomic::Ordering};

#[test]
fn asks_empty_wakes() {
    let (asks, wakes) = (Asks::default(), Arc::new(AtomicUsize::new(0)));
    let hit = wakes.clone();
    asks.on_empty(move || _ = hit.fetch_add(1, Ordering::Relaxed));
    let (first, second) = (asks.hold(), asks.hold());
    let snap = || (asks.state(), wakes.load(Ordering::Relaxed));
    assert_eq!(snap(), ((true, 0), 0));
    drop(first);
    assert_eq!(snap(), ((true, 0), 0));
    drop(second);
    assert_eq!(snap(), ((false, 1), 1));
    let again = asks.hold();
    assert_eq!(snap(), ((true, 1), 1));
    drop(again);
    assert_eq!(snap(), ((false, 2), 2));
    assert!(crate::Settings::default().p2p && !crate::Settings::default().p2p_seed);
}

#[test]
fn ledger_atomic_admission() {
    let (l, g) = (Ledger::default(), Arc::new(Barrier::new(2)));
    let (l2, g2) = (l.clone(), g.clone());
    let run = |l: Ledger, g: Arc<Barrier>| {
        let s = l.claim("host");
        ((g.wait(), s.try_reserve(8192, Some(12288)), g.wait()).1, s)
    };
    let t = std::thread::spawn(move || run(l2, g2));
    let (a, b) = (run(l.clone(), g), t.join().unwrap());
    let pair = if a.0.is_ok() { (a.0, b.0) } else { (b.0, a.0) };
    assert_eq!(pair, (Ok(0), Err((16384, 12288))));
    drop((a, b));
    assert!(l.claim("host").try_reserve(12288, Some(12288)).is_ok());
}
