use crate::Asks;
use std::sync::{Arc, atomic::AtomicUsize, atomic::Ordering};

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
