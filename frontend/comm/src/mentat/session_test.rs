use super::elect::ShapeMode;
use super::session::{ClusterSession, MentatConfig, ResolvedCluster, group_slug, machine_info};
use super::wire::{Gpu, Machine, Msg};
use super::wire_test::FakeDaemon;
use crate::{CAPACITY, shm};
use serde_json::json;
use std::collections::BTreeMap;
use std::net::Ipv4Addr;
use std::sync::Arc;
use std::time::Duration;
use tessera_engine::Settings;
use tessera_engine::comm::{Fabric, Port};

type PortMap = BTreeMap<Ipv4Addr, (Port, usize)>;

fn start_fake(
    cfg: &MentatConfig,
    parts: &[u32],
    ports: &PortMap,
) -> Result<(Arc<ClusterSession>, Option<ResolvedCluster>), String> {
    let m = Machine {
        memory: 64 << 30,
        cpus: 8,
        gpus: vec![Gpu {
            index: 0,
            vendor: "nvidia".into(),
            name: "GB10".into(),
            memory: 64 << 30,
            uma: true,
        }],
    };
    ClusterSession::start_with(
        cfg,
        "qwen3",
        parts,
        false,
        m,
        Some(Duration::ZERO),
        None,
        &|| ports.clone(),
        &|_| {},
    )
}

#[test]
fn session_config() {
    assert_eq!(group_slug("/models/Qwen3-30B/"), "tessera-qwen3-30b");
    assert_eq!(group_slug("  /// "), "tessera-model");
    assert_eq!(group_slug(&"a".repeat(80)).len(), 64);
    let m = machine_info(&Settings::default());
    assert!(m.cpus >= 1 && m.gpus.len() == 1);

    let mut cfg = MentatConfig::default();
    assert!(cfg.validate(false, false).is_ok());
    cfg.shape = Some(ShapeMode::Ring);
    assert!(cfg.validate(false, false).is_err());
    cfg.shape = None;
    cfg.ranks = Some(2);
    assert!(cfg.validate(false, false).is_err());
    cfg.addr = Some("127.0.0.1:6379".into());
    assert!(cfg.validate(true, false).is_err() && cfg.validate(false, true).is_err());
    cfg.shape = Some(ShapeMode::Ring);
    cfg.ranks = Some(5);
    assert!(cfg.validate(false, false).is_err());
    cfg.ranks = Some(3);
    assert!(cfg.validate(false, false).is_ok());
}

#[test]
fn session_lifecycles() {
    let empty = PortMap::new();
    let local = json!({
        "node_id": "n1", "node_ip": "10.0.0.1", "addrs": ["10.0.0.1"],
        "addr_tags": {"10.0.0.1": ["lan"]}
    });
    let fake = FakeDaemon::start(local.clone(), local.clone());
    let solo = MentatConfig {
        addr: Some(format!("127.0.0.1:{}", fake.daemon.port())),
        group: Some("g1".into()),
        ranks: Some(1),
        ..MentatConfig::default()
    };
    let (sess, res) = start_fake(&solo, &[], &empty).unwrap();
    assert!(res.is_none());
    fake.wait_for(|s| s.live_agents.get("g1@tessera@10.0.0.1") == Some(&1));
    sess.announce_serving(8080);
    fake.wait_for(|s| {
        s.services_seen.get("openai").is_some_and(|svc| {
            svc.host.is_empty()
                && svc.port == 8080
                && svc.path == "/v1"
                && svc.provider == "tessera"
        }) && s
            .meta_seen
            .iter()
            .any(|m| m.get("tessera.state").map(String::as_str) == Some("serving"))
    });
    sess.stop();
    fake.wait_for(|s| s.live_agents.values().all(|&n| n == 0));

    let mgroup = json!({
        "node_id": "n1", "node_ip": "10.0.0.1", "addrs": ["10.0.0.1"],
        "addr_tags": {"10.0.0.1": ["lan"]},
        "peers": {"n2": {"node_ip": "10.0.0.2", "addr_tags": {"10.0.0.2": ["lan"]}}},
        "groups": {"mg": {"agents": {
            "a1": {"node_ip": "10.0.0.1", "node_id": "n1", "alive": true, "machine": {"gpus": [{"index": 0}]}},
            "a2": {"node_ip": "10.0.0.2", "node_id": "n2", "alive": true, "machine": {"gpus": [{"index": 0}]}}
        }}}
    });
    let mfake = FakeDaemon::start(local.clone(), mgroup);
    let mcfg = MentatConfig {
        addr: Some(format!("127.0.0.1:{}", mfake.daemon.port())),
        group: Some("mg".into()),
        ranks: Some(2),
        peer_port: Some(29501),
        ..MentatConfig::default()
    };
    let (msess, mres) = start_fake(&mcfg, &[1, 1], &empty).unwrap();
    let mres = mres.unwrap();
    assert_eq!(
        (mres.rank, mres.peers.len(), mres.fabric.is_none()),
        (0, 2, true)
    );
    let path = tessera_testkit::scratch(&format!("mentat-agree-{}", std::process::id()));
    let (p1, s1) = (path.clone(), msess.clone());
    let t = std::thread::spawn(move || {
        let mut tr = shm(&p1, 1, 2, CAPACITY).unwrap();
        s1.agree_with(&mut tr, None, &BTreeMap::new).unwrap()
    });
    let mut tr0 = shm(&path, 0, 2, CAPACITY).unwrap();
    assert!(
        msess
            .agree_with(&mut tr0, None, &BTreeMap::new)
            .unwrap()
            .is_none()
    );
    assert!(t.join().unwrap().is_none());
    msess.mark_serving();
    msess.stop();

    let rgroup = json!({
        "node_id": "n1", "node_ip": "10.0.0.1", "addrs": ["10.0.0.1"],
        "groups": {"rg": {"agents": {
            "a1": {"node_ip": "10.0.0.1", "node_id": "n1", "alive": true, "machine": {"gpus": [{"index": 0}]}, "meta": {"tessera.roots": "10.1.0.1=0,10.2.0.1=0"}},
            "a2": {"node_ip": "10.0.0.2", "node_id": "n2", "alive": true, "machine": {"gpus": [{"index": 0}]}, "meta": {"tessera.roots": "10.1.0.2=0,10.2.0.2=0"}},
            "a3": {"node_ip": "10.0.0.3", "node_id": "n3", "alive": true, "machine": {"gpus": [{"index": 0}]}, "meta": {"tessera.roots": "10.1.0.3=0,10.2.0.3=0"}}
        }}}
    });
    let rfake = FakeDaemon::start(local, rgroup);
    rfake.state.0.lock().unwrap().claim_replies.push_back(Msg::ClaimOk {
        name: "rg-ring3".into(),
        generation: 1,
        head_node_id: "n1".into(),
        view: json!({
            "sets": {"ring": [{"node": "n1"}, {"node": "n2"}, {"node": "n3"}]},
            "links": {"ring": [
                {"a": {"node": "n1", "addr": "10.1.0.1"}, "b": {"node": "n2", "addr": "10.1.0.2"}},
                {"a": {"node": "n2", "addr": "10.2.0.2"}, "b": {"node": "n3", "addr": "10.1.0.3"}},
                {"a": {"node": "n3", "addr": "10.2.0.3"}, "b": {"node": "n1", "addr": "10.2.0.1"}}
            ]}
        }),
    });
    let port_of = |device: &str| Port {
        device: device.into(),
        gid: 3,
        tclass: 0,
    };
    let mut ports = PortMap::new();
    ports.insert(Ipv4Addr::new(10, 1, 0, 1), (port_of("mlx5_0"), 0));
    ports.insert(Ipv4Addr::new(10, 2, 0, 1), (port_of("mlx5_1"), 0));
    let rcfg = MentatConfig {
        addr: Some(format!("127.0.0.1:{}", rfake.daemon.port())),
        group: Some("rg".into()),
        ranks: Some(3),
        shape: Some(ShapeMode::Ring),
        ..MentatConfig::default()
    };
    let err = start_fake(&rcfg, &[], &empty).err().unwrap();
    assert!(err.contains("active RoCE v2 ports"), "{err}");
    let (rsess, rres) = start_fake(&rcfg, &[], &ports).unwrap();
    assert!(matches!(rres.unwrap().fabric, Some(Fabric::Ring { .. })));
    assert_eq!(rfake.state.0.lock().unwrap().live_claims, 1);
    rsess.release_claim();
    rfake.wait_for(|s| s.live_claims == 0);
    rsess.stop();
}
