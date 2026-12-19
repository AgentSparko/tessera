use crate::arx::{LaneSync, single_lane_for, single_relay_lane, tail_offset};
use crate::fabric::{Channel, Fabric, Port, Wiring};
use crate::verbs_lane::can_split_wiring;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

#[test]
fn split_wiring_eligibility() {
    let two_ports = vec![
        Port {
            device: "rocep1s0f0".into(),
            gid: 3,
            tclass: 0,
        },
        Port {
            device: "roceP2p1s0f0".into(),
            gid: 3,
            tclass: 0,
        },
    ];
    let mesh = Fabric::Mesh(two_ports.clone());
    // Dual-rail mesh with 3..=8 ranks splits cleanly.
    for ranks in 3..=8 {
        for rank in 0..ranks {
            let w = mesh.wiring(rank, ranks).unwrap();
            assert!(
                can_split_wiring(ranks, 2, 2, &w),
                "rank={rank} ranks={ranks}"
            );
        }
    }
    // Two ranks over two lanes leave one lane idle.
    assert!(!can_split_wiring(2, 2, 2, &mesh.wiring(0, 2).unwrap()));
    // Single-lane mesh and rings stay single-threaded.
    let one = Fabric::Mesh(vec![two_ports[0].clone()]);
    assert!(!can_split_wiring(6, 1, 1, &one.wiring(0, 6).unwrap()));
    let ring = Fabric::Ring {
        prev: two_ports.clone(),
        next: two_ports,
    };
    assert!(!can_split_wiring(4, 2, 4, &ring.wiring(0, 4).unwrap()));
    // Shared port across two lanes must not split.
    let shared = Wiring {
        channels: vec![
            Channel {
                peer: 0,
                ports: Vec::new(),
                meets: 0,
            },
            Channel {
                peer: 1,
                ports: vec![0, 0],
                meets: 0,
            },
            Channel {
                peer: 2,
                ports: vec![0, 0],
                meets: 0,
            },
        ],
        sends: vec![1, 2],
        relay: None,
    };
    assert!(!can_split_wiring(3, 2, 2, &shared));
}

#[test]
fn lane_sync_quiesce_barrier() {
    let sync = LaneSync::new(2, Arc::new(Mutex::new(None)));
    let ack = AtomicU64::new(0);
    let quiesced = AtomicU64::new(0);
    // Out-of-order acks advance only to the minimum across all lanes.
    sync.publish_ack_word(&ack, 0, 10);
    assert_eq!(ack.load(Ordering::Acquire), 0);
    sync.publish_ack_word(&ack, 1, 7);
    assert_eq!(ack.load(Ordering::Acquire), 7);
    sync.publish_ack_word(&ack, 1, 12);
    assert_eq!(ack.load(Ordering::Acquire), 10);
    sync.publish_ack_word(&ack, 0, 12);
    assert_eq!(ack.load(Ordering::Acquire), 12);
    // Quiesced flag publishes only once every lane has quiesced.
    sync.mark_quiesced_word(&quiesced);
    assert_eq!(quiesced.load(Ordering::Acquire), 0);
    sync.mark_quiesced_word(&quiesced);
    assert_eq!(quiesced.load(Ordering::Acquire), 1);

    // Concurrent SeqCst publication never loses the final ack.
    let c_sync = Arc::new(LaneSync::new(2, Arc::new(Mutex::new(None))));
    let c_ack = Arc::new(AtomicU64::new(0));
    let rounds = 50_000u64;
    let mut handles = Vec::new();
    for lane in 0..2 {
        let s = Arc::clone(&c_sync);
        let a = Arc::clone(&c_ack);
        handles.push(std::thread::spawn(move || {
            for seq in 1..=rounds {
                s.publish_ack_word(&a, lane, seq);
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    assert_eq!(c_ack.load(Ordering::Acquire), rounds);
}

#[test]
fn single_lane_covers_lanes() {
    for ranks in 3..=8usize {
        for rank in 0..ranks {
            let mut per_lane = [0usize; 2];
            for peer in 0..ranks {
                if peer == rank {
                    continue;
                }
                per_lane[single_lane_for(rank, peer, ranks, 2)] += 1;
            }
            assert!(per_lane[0] > 0 && per_lane[1] > 0);
            assert_eq!(per_lane[0] + per_lane[1], ranks - 1);
        }
    }
    assert_eq!([0, 1, 8, 9].map(tail_offset), [0, 8, 8, 16]);
    for r in 0..4usize {
        let (n, l) = ((r + 1) % 4, single_relay_lane(r, (r + 1) % 4, 4, 2));
        assert!(l < 2 && l != single_lane_for(r, n, 4, 2) && single_relay_lane(r, n, 4, 1) == 0);
    }
}

#[cfg(target_os = "linux")]
#[test]
fn dual_proxy_distinct_cpus() {
    use crate::pin_cpu::isolate_current_thread;
    use std::sync::mpsc;
    use std::thread;

    let allowed = || -> String {
        std::fs::read_to_string("/proc/thread-self/status")
            .unwrap()
            .lines()
            .find_map(|l| l.strip_prefix("Cpus_allowed_list:\t"))
            .unwrap()
            .to_owned()
    };
    let before = allowed();
    if !before.contains(['-', ',']) {
        return;
    }
    let (rtx0, rrx0) = mpsc::channel();
    let (stx0, srx0) = mpsc::channel();
    let t0 = thread::spawn(move || {
        let g = isolate_current_thread().expect("lane 0 cpu");
        rtx0.send(g.cpu().unwrap()).unwrap();
        srx0.recv().unwrap();
        drop(g);
    });
    let cpu0 = rrx0.recv().unwrap();
    let (rtx1, rrx1) = mpsc::channel();
    let (stx1, srx1) = mpsc::channel();
    let t1 = thread::spawn(move || {
        let g = isolate_current_thread();
        rtx1.send(g.as_ref().and_then(|x| x.cpu())).unwrap();
        srx1.recv().unwrap();
        drop(g);
    });
    if let Some(cpu1) = rrx1.recv().unwrap() {
        assert_ne!(cpu0, cpu1, "two proxy lanes must pin to distinct CPUs");
    }
    stx0.send(()).unwrap();
    stx1.send(()).unwrap();
    t0.join().unwrap();
    t1.join().unwrap();
    assert_eq!(allowed(), before, "caller mask restored after dual drop");
}
