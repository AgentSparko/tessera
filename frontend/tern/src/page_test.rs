use crate::board;
use crate::page::{Filter, Page, Tab};
use std::sync::Arc;
use std::time::Duration;
use tern_sdk::{Key, Node};
use tessera_tasks::api::watch::Run;

tessera_engine::metric_registry!(TEST_API = "api");
tessera_engine::metric!(
    TEST_SYSTEMONE in TEST_API = Counter "tessera:systemone_requests_total",
    "Test systemone requests."
);
tessera_engine::metric!(
    TEST_AUDIO in TEST_API = Counter "tessera:audio_requests_total",
    "Test audio requests."
);
tessera_engine::metric!(
    TEST_ERRORS in TEST_API = Counter "tessera:api_errors_total",
    "Test API errors."
);
tessera_engine::metric!(
    TEST_GAUGE in TEST_API = Gauge "tessera:gauge_requests_total",
    "Test gauge."
);
tessera_engine::metric!(
    TEST_HIST = "tessera:test_latency_seconds",
    "Test latency histogram.",
    1_000_000,
    [1_000, 10_000]
);

fn press(page: &mut Page, chords: &[&str]) {
    for chord in chords {
        let (shift, name) = match chord.strip_prefix("shift+") {
            Some(name) => (true, name),
            None => (false, *chord),
        };
        page.key(&Key {
            shift,
            ..Key::named(name)
        });
    }
}

#[test]
fn samples_give_rate() {
    let mut page = Page::default();
    page.sample(Duration::from_secs(1), 0);
    page.sample(Duration::from_secs(2), 50);
    assert_eq!(page.rate(), 50.0);
}

#[test]
fn keys_move_views() {
    let mut page = Page::default();
    press(&mut page, &["f", "f", "tab", "tab", "shift+tab"]);
    assert_eq!((page.filter, page.tab), (Filter::Failed, Tab::Load));
    assert!(page.key(&Key::named("q")));
}

#[test]
fn cancel_needs_confirm() {
    let run = Arc::new(Run::new("r1", "/v1/completions", "m", 1));
    let mut page = Page {
        runs: vec![run],
        connections: 1,
        ..Page::default()
    };
    press(&mut page, &["down", "x"]);
    assert_eq!(page.confirm.as_deref(), Some("r1"));
    press(&mut page, &["escape"]);
    assert_eq!(page.confirm, None);
    page.prune();
    assert_eq!(page.runs.len(), 1, "a run in flight stays");
}

#[test]
fn board_metrics() {
    let base = board::served();
    TEST_SYSTEMONE.add(3);
    TEST_AUDIO.add(2);
    TEST_ERRORS.add(7);
    TEST_GAUGE.set(11);
    assert_eq!(board::served(), base + 5);

    TEST_HIST.observe(500);
    TEST_HIST.observe(5_000);
    let json = Node::from(board::metrics_body()).to_json().to_string();
    for needle in [
        "tessera:test_latency_seconds",
        "histogram",
        "2 obs",
        "Test latency histogram.",
    ] {
        assert!(json.contains(needle), "{json}");
    }
}
