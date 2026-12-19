use crate::pace::{Pace, Spinning, Step, Waiting};
use std::time::Duration;

#[test]
fn spinning_naps_quiet() {
    let mut pace = Spinning::default();
    assert_eq!(pace.every, 4096);
    assert!(pace.awake >= Duration::from_millis(200));
    (pace.every, pace.awake) = (2, Duration::ZERO);
    std::thread::sleep(Duration::from_millis(1));
    assert_eq!(pace.idle(false), Step::Spin);
    assert_eq!(pace.idle(true), Step::Poll, "pending work keeps it awake");
    pace.awake = Duration::from_millis(5);
    std::thread::sleep(Duration::from_millis(10));
    pace.worked();
    assert_eq!(pace.idle(false), Step::Spin);
    assert_eq!(pace.idle(false), Step::Poll, "worked refreshes busy");
    pace.awake = Duration::ZERO;
    pace.worked();
    assert_eq!(pace.idle(false), Step::Spin);
    std::thread::sleep(Duration::from_millis(1));
    assert_eq!(pace.idle(false), Step::Nap(pace.nap));
    assert_eq!(pace.idle(false), Step::Nap(pace.nap), "still quiet");
    assert_eq!(pace.idle(true), Step::Poll, "pending work ends the quiet");
    assert_eq!(pace.idle(false), Step::Spin);
}

#[test]
fn waiting_limits_begun() {
    let mut wait = Waiting::new(Duration::from_millis(50));
    (wait.every, wait.awake) = (1, Duration::ZERO);
    std::thread::sleep(Duration::from_millis(60));
    assert_eq!(wait.idle(|| false), Some(Step::Nap(wait.nap)));
    assert_eq!(wait.idle(|| true), Some(Step::Nap(wait.nap)));
    std::thread::sleep(Duration::from_millis(60));
    assert_eq!(wait.idle(|| true), None, "a begun round is late");
}
