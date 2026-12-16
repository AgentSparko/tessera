use crate::metrics::{CounterWindow, GaugeSlot, text};

crate::declare_registry!(TESTED = "tested");
crate::declare_metric!(SEEN in TESTED = Counter "tessera:test_seen_total", "Calls seen.");
crate::declare_metric!(OPEN in TESTED = Gauge "tessera:test_open", "Open calls.");

crate::declare_metric!(
    WAITED = "tessera:test_wait_seconds",
    "Test waits.",
    1_000,
    [10, 100]
);

#[test]
fn histogram_buckets_text() {
    for v in [5, 10, 11, 100, 500] {
        WAITED.observe(v);
    }
    assert_eq!((WAITED.count(), WAITED.sum()), (5, 626));
    assert_eq!(WAITED.scale(), 1_000);
    let out = text();
    let want = "# HELP tessera:test_wait_seconds Test waits.\n\
                # TYPE tessera:test_wait_seconds histogram\n\
                tessera:test_wait_seconds_bucket{le=\"0.01\"} 2\n\
                tessera:test_wait_seconds_bucket{le=\"0.1\"} 4\n\
                tessera:test_wait_seconds_bucket{le=\"+Inf\"} 5\n\
                tessera:test_wait_seconds_sum 0.626\n\
                tessera:test_wait_seconds_count 5\n";
    assert!(out.contains(want));
}

#[test]
fn text_lists_registries() {
    let win = CounterWindow::start(&TESTED);
    SEEN.add(2);
    SEEN.add(1);
    OPEN.set(4);
    let out = text();
    let mine = "# HELP tessera:test_seen_total Calls seen.\n\
                # TYPE tessera:test_seen_total counter\n\
                tessera:test_seen_total 3\n";
    assert!(out.contains(mine));
    assert!(out.contains("# TYPE tessera:test_open gauge\ntessera:test_open 4\n"));
    let deltas = win.finish();
    assert_eq!(deltas.get("tessera:test_seen_total"), Some(&3));
    assert!(!deltas.contains_key("tessera:test_open"));
    let (a, b) = (GaugeSlot::new(&OPEN), GaugeSlot::new(&OPEN));
    a.set(3);
    b.set(5);
    a.set(1);
    assert_eq!(OPEN.get(), 10);
    drop(a);
    assert_eq!(OPEN.get(), 9);
}
