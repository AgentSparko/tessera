use crate::Asks;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

#[test]
fn asks_empty_wakes() {
    let asks = Asks::default();
    let wakes = Arc::new(AtomicUsize::new(0));
    let hit = wakes.clone();
    asks.on_empty(move || _ = hit.fetch_add(1, Ordering::Relaxed));
    let first = asks.hold();
    let second = asks.hold();
    assert_eq!(asks.state(), (true, 0));
    drop(first);
    assert_eq!(asks.state(), (true, 0));
    assert_eq!(wakes.load(Ordering::Relaxed), 0);
    drop(second);
    assert_eq!(asks.state(), (false, 1));
    assert_eq!(wakes.load(Ordering::Relaxed), 1);
    let again = asks.hold();
    assert_eq!(asks.state(), (true, 1));
    drop(again);
    assert_eq!(asks.state(), (false, 2));
    assert_eq!(wakes.load(Ordering::Relaxed), 2);
}

#[test]
fn only_fills_one_backend() {
    use crate::{Backend, ByBackend};
    for &backend in Backend::ALL {
        let text = ByBackend::only(backend, "text");
        for &other in Backend::ALL {
            assert_eq!(text[other] == "text", other == backend);
        }
    }
    assert!(crate::Settings::default().p2p && !crate::Settings::default().p2p_seed);
}
