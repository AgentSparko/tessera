use crate::probe::{measure_link, static_link};
use crate::roce::{fabric_rate_in, parse_rate};
use crate::{PeerCap, Sums, choose_sums, shm, sums_flag};
use tessera_engine::Tag;
use tessera_engine::comm::{Fabric, Port};

fn cap(host: u64, backend: u8, device: u32, fabric: bool, rdma_rate: f64) -> PeerCap {
    PeerCap {
        host,
        backend,
        device,
        fabric,
        rdma_rate,
    }
}

#[test]
fn auto_links() {
    assert_eq!(sums_flag("auto"), Some(Sums::Auto));
    assert_eq!(Sums::default(), Sums::Auto);

    let c = cap(42, 2, 1, true, 2.5e10);
    assert_eq!(PeerCap::from_bytes(&c.to_bytes()), Some(c));

    // Same-host distinct GPUs pick P2P. Others stay Host.
    let two_cuda = [cap(7, 2, 0, false, 0.0), cap(7, 2, 1, false, 0.0)];
    assert_eq!(choose_sums(Sums::Auto, &two_cuda), Sums::P2p);
    assert_eq!(choose_sums(Sums::Host, &two_cuda), Sums::Host);
    let same_dev = [cap(7, 2, 0, false, 0.0), cap(7, 2, 0, false, 0.0)];
    assert_eq!(choose_sums(Sums::Auto, &same_dev), Sums::Host);
    let two_hosts = [cap(7, 2, 0, false, 0.0), cap(8, 2, 1, false, 0.0)];
    assert_eq!(choose_sums(Sums::Auto, &two_hosts), Sums::Host);
    let unknown_host = [cap(0, 2, 0, false, 0.0), cap(0, 2, 1, false, 0.0)];
    assert_eq!(choose_sums(Sums::Auto, &unknown_host), Sums::Host);
    let metal = [cap(7, 1, 0, false, 0.0), cap(7, 1, 1, false, 0.0)];
    assert_eq!(choose_sums(Sums::Auto, &metal), Sums::Host);
    let nine_cuda: Vec<PeerCap> = (0..9).map(|r| cap(7, 2, r, false, 0.0)).collect();
    assert_eq!(choose_sums(Sums::Auto, &nine_cuda), Sums::Host);

    // RDMA picks Arx, Grid over eight ranks, or Host.
    let rdma_two = [cap(1, 2, 0, true, 5.0e10), cap(2, 2, 0, true, 2.5e10)];
    assert_eq!(choose_sums(Sums::Auto, &rdma_two), Sums::Arx);
    let rdma_nine: Vec<PeerCap> = (0..9)
        .map(|r| cap(r as u64 + 1, 3, 0, true, 2.5e10))
        .collect();
    assert_eq!(choose_sums(Sums::Auto, &rdma_nine), Sums::Grid);
    let rdma_cpu = [cap(1, 0, 0, true, 2.5e10), cap(2, 0, 0, true, 2.5e10)];
    assert_eq!(choose_sums(Sums::Auto, &rdma_cpu), Sums::Host);

    // Physical link speeds reflect sysfs minimum or assumed constants.
    let fabric = Fabric::Mesh(vec![Port {
        device: "mlx5_0".into(),
        gid: 0,
        tclass: 0,
    }]);
    let arx_link = static_link(Sums::Arx, &rdma_two, Some(&fabric)).unwrap();
    assert_eq!((arx_link.rate, arx_link.tag), (2.5e10, Tag::Inferred));
    let p2p_link = static_link(Sums::P2p, &two_cuda, None).unwrap();
    assert_eq!((p2p_link.rate, p2p_link.tag), (2.5e10, Tag::Assumed));
    assert!(static_link(Sums::Host, &two_hosts, None).is_none());
}

#[test]
fn measured_link_agrees() {
    let path = tessera_testkit::scratch(&format!("probe-{}", std::process::id()));
    let (a, b) = std::thread::scope(|s| {
        let t = s.spawn(|| {
            let mut r1 = shm(&path, 1, 2, 1 << 20).unwrap();
            measure_link(&mut r1).unwrap()
        });
        let mut r0 = shm(&path, 0, 2, 1 << 20).unwrap();
        let l0 = measure_link(&mut r0).unwrap();
        (l0, t.join().unwrap())
    });
    assert_eq!(a, b);
    assert_eq!(a.tag, Tag::Measured);
    assert!(a.latency > 0.0 && a.rate >= 1e6);

    // Sysfs port rate parsing across Mesh and Ring.
    assert_eq!(parse_rate("200 Gb/sec (4X HDR)"), Some(2.5e10));
    assert_eq!(parse_rate("1000 Mb/sec"), Some(1.25e8));
    assert_eq!(parse_rate("1 Tb/sec"), Some(1.25e11));
    assert_eq!(parse_rate("0 Gb/sec"), None);
    let root = tessera_testkit::scratch(&format!("rate-{}", std::process::id()));
    for (dev, text) in [("r0", "200 Gb/sec (4X HDR)\n"), ("r1", "100 Gb/sec\n")] {
        let p = root.join(dev).join("ports/1/rate");
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, text).unwrap();
    }
    let mk = |d: &str| Port {
        device: d.into(),
        gid: 0,
        tclass: 0,
    };
    let mesh = Fabric::Mesh(vec![mk("r0"), mk("r0")]);
    assert_eq!(fabric_rate_in(&root, &mesh), Some(5.0e10));
    let ring = Fabric::Ring {
        prev: vec![mk("r0")],
        next: vec![mk("r1")],
    };
    assert_eq!(fabric_rate_in(&root, &ring), Some(1.25e10));
}
