use super::generate::step_serve;
use super::intake::{Arrival, Feed};
use super::priority::{Gates, Priority};
use std::sync::atomic::Ordering::Acquire;
use std::sync::{Arc, mpsc};
use std::thread;
use std::time::Duration;
use tessera_engine::testing::{float_weights, host_settings};
use tessera_engine::{Batch, Engine, Fair, Norm, Recipe};
use tessera_models::decoder::{Config, stepper};
use tessera_models::shared::Swiglu;
use tessera_tasks::Job;

fn toy_engine() -> Engine {
    let g = stepper::<Norm, Swiglu>(&Config::toy(2, 128));
    let stored = float_weights(&g, 3);
    let mut engine = Engine::open(g, 128, &Recipe::default(), &host_settings()).unwrap();
    engine.load(&stored).unwrap();
    engine
}

fn send_cmd(
    tx: &mpsc::Sender<Job>,
    compute: bool,
    f: impl FnOnce(&mut Batch<'_>) + Send + 'static,
) {
    tx.send(Job::command(Box::new(f), compute)).unwrap();
}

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

fn step_rx(rx: mpsc::Receiver<Job>, gates: &Gates) -> bool {
    let (mut engine, mut feed) = (toy_engine(), Feed::new(rx, Box::new(Arrival::default())));
    let mut batch = Batch::new(&mut engine, Box::new(Fair));
    step_serve(&mut batch, &mut feed, &mut None, false, Some(gates)).unwrap()
}

#[test]
fn control_skips_gates() {
    let ((tx, rx), gates) = (mpsc::channel(), Arc::new(Gates::default()));
    let (out_hold, in_hold) = (gates.output.hold(), gates.input.hold());
    let ((c1, r1), (c2, r2), (c3, r3)) = (mpsc::channel(), mpsc::channel(), mpsc::channel());
    send_cmd(&tx, false, move |b| {
        let id = b.live_open().unwrap();
        b.live_close(id);
        c1.send(()).unwrap();
    });
    assert!(!step_rx(rx, &gates) && r1.try_recv().is_ok());

    // Mixed batch runs control before compute yields to gates.
    let (tx2, rx2) = mpsc::channel();
    send_cmd(&tx2, true, move |_| c3.send(()).unwrap());
    send_cmd(&tx2, false, move |_| c2.send(()).unwrap());
    let g2 = gates.clone();
    let w = thread::spawn(move || step_rx(rx2, &g2));
    let (ms, sec) = (Duration::from_millis(100), Duration::from_secs(2));
    assert!(r2.recv_timeout(sec).is_ok() && r3.recv_timeout(ms).is_err());
    drop(out_hold);
    assert!(r3.recv_timeout(ms).is_err());
    drop(in_hold);
    assert!(r3.recv_timeout(sec).is_ok() && !w.join().unwrap());
}
