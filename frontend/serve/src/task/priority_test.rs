use super::priority::Priority;
use std::sync::atomic::Ordering::Acquire;
use std::sync::{Arc, mpsc};
use std::thread;
use std::time::Duration;

#[test]
fn yield_waits_for_calls() {
    let gate = Arc::new(Priority::default());
    gate.yield_to();
    let (a, b) = (gate.hold(), gate.hold());
    let (done, wait) = mpsc::channel();
    let waiter = gate.clone();
    thread::spawn(move || {
        waiter.yield_to();
        done.send(())
    });
    drop(b);
    assert!(wait.recv_timeout(Duration::from_millis(100)).is_err());
    drop(a);
    wait.recv_timeout(Duration::from_secs(10)).unwrap();
    assert_eq!(gate.held.load(Acquire), 0);

    // A call that panics frees the gate.
    let held = gate.clone();
    let call = thread::spawn(move || {
        let _held = held.hold();
        panic!("call failed");
    });
    assert!(call.join().is_err());
    assert_eq!(gate.held.load(Acquire), 0);
}
