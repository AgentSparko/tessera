use super::agree::{ClusterSpec, agree};
use super::claim::ClaimLink;
use super::elect::{
    ElectOpts, ElectedRank, OFFERS_META, PlanError, ShapeMode, assign_ranks, elect, head_address,
    member_rows, members, parse_offers,
};
use super::rails::{
    RailPlan, member_rails, mesh_fabric, mesh_fabric_with, node_view, port_of, probe_problems,
    rails_view,
};
use super::ring::{
    ROOTS_META, RingPlanError, format_roots, parse_roots, ring_fabric, ring_fabric_with, ring_name,
    ring_plan,
};
use super::wire::{
    AgentRow, Daemon, Frame, Gpu, GroupRow, LinkEnd, LinkFact, Machine, Member, Msg, PROTO,
    PeerRow, ProbeRow, Snapshot, View, WireError, read_frame, write_frame,
};
use super::wire_test::bind_pair;
use crate::shm;
use serde_json::{Value, json};
use std::collections::{BTreeMap, VecDeque};
use std::io::{Read, Write};
use std::net::{Ipv4Addr, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;
use tessera_engine::comm::{Fabric, Port};

#[derive(Default)]
struct MockState {
    snaps: VecDeque<Value>,
    local_snap: Value,
    claims: VecDeque<Msg>,
    claim_names: Vec<String>,
}

struct MockDaemon {
    daemon: Daemon,
    state: Arc<Mutex<MockState>>,
    stop: Arc<AtomicBool>,
    threads: Vec<JoinHandle<()>>,
}

impl MockDaemon {
    fn start(snaps: Vec<Value>, local_snap: Value, claims: Vec<Msg>) -> Self {
        let (tcp, http, port) = bind_pair();
        let state = Arc::new(Mutex::new(MockState {
            snaps: snaps.into(),
            local_snap,
            claims: claims.into(),
            claim_names: Vec::new(),
        }));
        let stop = Arc::new(AtomicBool::new(false));
        let st1 = Arc::clone(&state);
        let sp1 = Arc::clone(&stop);
        let t1 = thread::spawn(move || {
            for stream in tcp.incoming().flatten() {
                if sp1.load(Ordering::Acquire) {
                    break;
                }
                let st = Arc::clone(&st1);
                thread::spawn(move || serve_tcp(stream, st));
            }
        });
        let st2 = Arc::clone(&state);
        let sp2 = Arc::clone(&stop);
        let t2 = thread::spawn(move || {
            for mut stream in http.incoming().flatten() {
                if sp2.load(Ordering::Acquire) {
                    break;
                }
                let mut buf = [0u8; 256];
                let _ = stream.read(&mut buf);
                let body = st2.lock().unwrap().local_snap.to_string();
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(resp.as_bytes());
            }
        });
        Self {
            daemon: Daemon::new("127.0.0.1", port).unwrap(),
            state,
            stop,
            threads: vec![t1, t2],
        }
    }
}

impl Drop for MockDaemon {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        let _ = TcpStream::connect(("127.0.0.1", self.daemon.port()));
        let _ = TcpStream::connect(("127.0.0.1", self.daemon.http_port()));
        for h in self.threads.drain(..) {
            let _ = h.join();
        }
    }
}

fn serve_tcp(mut stream: TcpStream, state: Arc<Mutex<MockState>>) {
    let Ok(Some((first, _))) = read_frame(&mut stream) else {
        return;
    };
    if !matches!(first.msg, Msg::Hello { .. }) {
        return;
    }
    let ok = Frame::new(
        first.req,
        Msg::HelloOk {
            proto: PROTO.into(),
            node_id: "n0".into(),
            node_ip: "10.0.0.1".into(),
            control_addr: "10.0.0.1:6379".into(),
            head_node_id: "n0".into(),
        },
    );
    if write_frame(&mut stream, &ok, &[]).is_err() {
        return;
    }
    while let Ok(Some((frame, _))) = read_frame(&mut stream) {
        let reply = match frame.msg {
            Msg::Status { .. } => {
                let mut st = state.lock().unwrap();
                let snap = if st.snaps.len() > 1 {
                    st.snaps.pop_front().unwrap()
                } else {
                    st.snaps.front().cloned().unwrap_or_else(|| json!({}))
                };
                Msg::StatusOk { snapshot: snap }
            }
            Msg::Claim { name, .. } => {
                let mut st = state.lock().unwrap();
                st.claim_names.push(name);
                st.claims.pop_front().unwrap_or(Msg::Err {
                    error: "no ring".into(),
                    code: "unsolvable_claim".into(),
                    head: String::new(),
                    proto: String::new(),
                })
            }
            _ => break,
        };
        if write_frame(&mut stream, &Frame::new(frame.req, reply), &[]).is_err() {
            break;
        }
    }
}

fn gpu_agent(ip: &str, nid: &str, alive: bool, gpus: usize, meta: &[(&str, &str)]) -> AgentRow {
    AgentRow {
        node_ip: ip.into(),
        node_id: nid.into(),
        alive,
        machine: Machine {
            gpus: (0..gpus)
                .map(|i| Gpu {
                    index: i as u32,
                    ..Gpu::default()
                })
                .collect(),
            ..Machine::default()
        },
        meta: meta
            .iter()
            .map(|(k, v)| ((*k).into(), (*v).into()))
            .collect(),
        ..AgentRow::default()
    }
}

fn snap_agents(group: &str, rows: &[(&str, AgentRow)]) -> Snapshot {
    let mut g = GroupRow::default();
    for (id, row) in rows {
        g.agents.insert((*id).into(), row.clone());
    }
    let mut snap = Snapshot {
        node_id: "head".into(),
        ..Snapshot::default()
    };
    snap.groups.insert(group.into(), g);
    snap
}

fn ring_view(nodes: &[&str], links: &[(&str, &str, &str, &str)]) -> View {
    let mut view = View::default();
    view.sets.insert(
        "ring".into(),
        nodes
            .iter()
            .map(|n| Member {
                node: (*n).into(),
                ..Member::default()
            })
            .collect(),
    );
    view.links.insert(
        "ring".into(),
        links
            .iter()
            .map(|(na, ia, nb, ib)| LinkFact {
                a: LinkEnd {
                    node: (*na).into(),
                    addr: (*ia).into(),
                    ..LinkEnd::default()
                },
                b: LinkEnd {
                    node: (*nb).into(),
                    addr: (*ib).into(),
                    ..LinkEnd::default()
                },
                rtt_ms: 1,
                share: None,
            })
            .collect(),
    );
    view
}

fn mk_dual_snap(pair_ready: bool) -> Snapshot {
    let mut s = Snapshot {
        node_id: "n0".into(),
        node_ip: "10.0.0.1".into(),
        addrs: vec!["10.0.0.1".into()],
        ..Snapshot::default()
    };
    s.addr_tags.insert("10.0.0.1".into(), vec!["lan".into()]);
    for (ip, iface) in [
        ("10.1.0.1", "enp1s0f0np0"),
        ("10.2.0.1", "enP2p1s0f0np0"),
        ("10.3.0.1", "enp1s0f1np1"),
        ("10.4.0.1", "enP2p1s0f1np1"),
    ] {
        s.addr_tags.insert(ip.into(), vec!["rdma".into()]);
        s.addr_ifaces.insert(ip.into(), iface.into());
    }
    let mut peer = PeerRow {
        node_ip: "10.0.0.2".into(),
        alive: true,
        ..PeerRow::default()
    };
    for ip in ["10.1.0.2", "10.2.0.2", "10.3.0.2", "10.4.0.2"] {
        peer.addr_tags.insert(ip.into(), vec!["rdma".into()]);
    }
    let ok = ProbeRow {
        ok: true,
        rtt_ms: 1,
        ..ProbeRow::default()
    };
    let bad = ProbeRow {
        ok: false,
        rtt_ms: 0,
        ..ProbeRow::default()
    };
    peer.probes
        .entry("10.1.0.1".into())
        .or_default()
        .insert("10.1.0.2".into(), ok.clone());
    if pair_ready {
        peer.probes
            .entry("10.2.0.1".into())
            .or_default()
            .insert("10.2.0.2".into(), ok.clone());
        peer.probes
            .entry("10.3.0.1".into())
            .or_default()
            .insert("10.3.0.2".into(), ok.clone());
        peer.probes
            .entry("10.4.0.1".into())
            .or_default()
            .insert("10.4.0.2".into(), ok);
    } else {
        peer.probes
            .entry("10.2.0.1".into())
            .or_default()
            .insert("10.2.0.2".into(), bad);
    }
    s.peers.insert("n1".into(), peer);
    s
}

#[test]
fn elect_and_ranks() {
    let snap = snap_agents(
        "g",
        &[
            (
                "a1",
                gpu_agent("10.0.0.10", "n10", true, 1, &[(OFFERS_META, "any")]),
            ),
            (
                "a2",
                gpu_agent("10.0.0.2", "n2", true, 1, &[(OFFERS_META, "1")]),
            ),
            ("a3", gpu_agent("10.0.0.2", "dup", true, 1, &[])),
            ("api", gpu_agent("10.0.0.3", "api", true, 0, &[])),
            ("dead", gpu_agent("10.0.0.4", "dead", false, 1, &[])),
        ],
    );
    assert_eq!(member_rows(&snap, "g").len(), 2);
    let ms = members(&snap, "g");
    assert_eq!(
        ms.iter().map(|m| m.node_ip.as_str()).collect::<Vec<_>>(),
        ["10.0.0.2", "10.0.0.10"]
    );
    assert_eq!(head_address("10.0.0.2").unwrap(), "10.0.0.2");
    assert!(head_address("localhost").is_ok());
    assert!(head_address("no-such-host.invalid").is_err());
    let ips = vec!["10.0.0.1".into(), "10.0.0.2".into(), "10.0.0.10".into()];
    let mut offers = BTreeMap::new();
    offers.insert("10.0.0.1".into(), parse_offers(Some("1,2")).unwrap());
    offers.insert("10.0.0.2".into(), parse_offers(Some("2")).unwrap());
    offers.insert("10.0.0.10".into(), parse_offers(Some("any")).unwrap());
    assert_eq!(
        assign_ranks(&ips, &offers, 3, Some("10.0.0.10")).unwrap(),
        ["10.0.0.10", "10.0.0.1", "10.0.0.2"]
    );
    offers.insert("10.0.0.2".into(), parse_offers(Some("")).unwrap());
    assert!(matches!(
        assign_ranks(&ips, &offers, 3, None),
        Err(PlanError::NoAssignment(_))
    ));
    let s1 = serde_json::to_value(snap_agents(
        "g",
        &[("a1", gpu_agent("10.0.0.1", "n1", true, 1, &[]))],
    ))
    .unwrap();
    let s2 = serde_json::to_value(snap_agents(
        "g",
        &[
            ("a1", gpu_agent("10.0.0.1", "n1", true, 1, &[])),
            ("a2", gpu_agent("10.0.0.2", "n2", true, 1, &[])),
        ],
    ))
    .unwrap();
    let mock = MockDaemon::start(vec![s1, s2.clone(), s2], json!({}), vec![]);
    let mut opts = ElectOpts::new("g", 2);
    opts.hold = Duration::ZERO;
    opts.timeout = Duration::from_secs(2);
    let elected = elect(&mock.daemon, &opts, None, None, None).unwrap();
    assert_eq!(
        (elected.ranks.len(), elected.snapshot.node_id.as_str()),
        (2, "head")
    );
    assert_eq!(elected.ranks[0].node_ip, "10.0.0.1");
    assert!(elected.ranks[0].rails.is_empty());
    assert!(
        PlanError::from(WireError::Protocol("x".into()))
            .to_string()
            .contains("wire")
    );
    let over = serde_json::to_value(snap_agents(
        "g",
        &[
            ("a1", gpu_agent("10.0.0.1", "n1", true, 1, &[])),
            ("a2", gpu_agent("10.0.0.2", "n2", true, 1, &[])),
            ("a3", gpu_agent("10.0.0.3", "n3", true, 1, &[])),
        ],
    ))
    .unwrap();
    let mock_over = MockDaemon::start(vec![over], json!({}), vec![]);
    assert!(matches!(
        elect(&mock_over.daemon, &opts, None, None, None),
        Err(PlanError::NoAssignment(_))
    ));
    let abort = AtomicBool::new(true);
    assert_eq!(
        elect(&mock.daemon, &opts, None, Some(&abort), None).unwrap_err(),
        PlanError::Aborted
    );
    let mock_empty = MockDaemon::start(vec![json!({})], json!({}), vec![]);
    let mut fast_to = ElectOpts::new("g", 2);
    fast_to.hold = Duration::from_millis(5);
    fast_to.timeout = Duration::from_millis(15);
    assert!(matches!(
        elect(&mock_empty.daemon, &fast_to, None, None, None),
        Err(PlanError::Timeout(_))
    ));
}

#[test]
fn rails_and_probes() {
    assert_eq!(port_of("enP2p1s0f1np1").as_deref(), Some("enp1s0f1np1"));
    assert_eq!(port_of("enp1s0f1np1").as_deref(), Some("enp1s0f1np1"));
    assert_eq!(port_of(""), None);
    let pending = mk_dual_snap(false);
    let nv = node_view(&pending);
    assert_eq!(
        (nv.node_ip.as_str(), nv.lan.as_str(), nv.rdma.len()),
        ("10.0.0.1", "10.0.0.1", 4)
    );
    let ids = vec!["n0".into(), "n1".into()];
    assert_eq!(member_rails(&pending, &ids), RailPlan::Pending);
    let ready = mk_dual_snap(true);
    let RailPlan::Selected(sel) = member_rails(&ready, &ids) else {
        panic!("expected selected rails");
    };
    assert_eq!(sel["n0"], ["10.1.0.1", "10.2.0.1"]);
    assert_eq!(sel["n1"], ["10.1.0.2", "10.2.0.2"]);
    let head = Snapshot {
        node_id: "external-head".into(),
        ..Snapshot::default()
    };
    let mock = MockDaemon::start(vec![], serde_json::to_value(&ready).unwrap(), vec![]);
    let chosen = rails_view(&mock.daemon, &head, &ids);
    assert_eq!(chosen.node_id, "n0");
    assert_eq!(member_rails(&Snapshot::default(), &ids), RailPlan::TcpOnly);
    let mut swapped = mk_dual_snap(false);
    swapped
        .peers
        .get_mut("n1")
        .unwrap()
        .probes
        .entry("10.2.0.1".into())
        .or_default()
        .insert(
            "10.1.0.2".into(),
            ProbeRow {
                ok: true,
                rtt_ms: 1,
                ..ProbeRow::default()
            },
        );
    let ranks = vec![
        ElectedRank {
            node_ip: "10.0.0.1".into(),
            node_id: "n0".into(),
            rails: vec!["10.1.0.1".into(), "10.2.0.1".into()],
            prev_rails: vec![],
            next_rails: vec![],
        },
        ElectedRank {
            node_ip: "10.0.0.2".into(),
            node_id: "n1".into(),
            rails: vec!["10.1.0.2".into(), "10.2.0.2".into()],
            prev_rails: vec![],
            next_rails: vec![],
        },
    ];
    let probs = probe_problems(&swapped, &ranks, "10.0.0.1", &ranks[0].rails);
    assert!(probs.iter().any(|p| p.contains("PCIe roots swapped")));
    assert!(mesh_fabric(&[]).unwrap().is_none());
    let mut map = BTreeMap::new();
    map.insert(
        Ipv4Addr::new(10, 1, 0, 1),
        (
            Port {
                device: "rocep1".into(),
                gid: 2,
                tclass: 0,
            },
            0,
        ),
    );
    let Some(Fabric::Mesh(ps)) = mesh_fabric_with(&["10.1.0.1".into()], &map).unwrap() else {
        panic!("expected mesh fabric");
    };
    assert_eq!(ps[0].device, "rocep1");
    assert!(mesh_fabric_with(&["10.9.9.9".into()], &map).is_err());
}

#[test]
fn ring_and_claims() {
    let port_of = |device: &str, gid: u32| Port {
        device: device.into(),
        gid,
        tclass: 0,
    };
    let mut local_ports = BTreeMap::new();
    local_ports.insert(Ipv4Addr::new(10, 1, 0, 1), (port_of("rocep1", 2), 0));
    local_ports.insert(Ipv4Addr::new(10, 2, 0, 1), (port_of("roceP2", 3), 1));
    let roots_txt = format_roots(&local_ports);
    assert_eq!(roots_txt, "10.1.0.1=0,10.2.0.1=1");
    assert_eq!(parse_roots(&roots_txt)["10.2.0.1"], 1);
    assert_eq!(
        (ring_name("g", 4, 0), ring_name("g", 4, 2)),
        ("g-ring4".into(), "g-ring4-2".into())
    );
    let ids: BTreeMap<String, String> =
        [("10.0.0.1", "n1"), ("10.0.0.2", "n2"), ("10.0.0.3", "n3")]
            .into_iter()
            .map(|(k, v)| (k.into(), v.into()))
            .collect();
    let roots: BTreeMap<String, BTreeMap<String, usize>> = [
        ("10.0.0.1", "10.1.0.1=0,10.2.0.1=1,10.3.0.1=0,10.4.0.1=1"),
        ("10.0.0.2", "10.1.0.2=0,10.2.0.2=1,10.5.0.2=0,10.6.0.2=1"),
        ("10.0.0.3", "10.3.0.3=0,10.4.0.3=1,10.5.0.3=0,10.6.0.3=1"),
    ]
    .into_iter()
    .map(|(k, v)| (k.into(), parse_roots(v)))
    .collect();
    let full_links = [
        ("n1", "10.1.0.1", "n2", "10.1.0.2"),
        ("n1", "10.2.0.1", "n2", "10.1.0.2"),
        ("n1", "10.2.0.1", "n2", "10.2.0.2"),
        ("n2", "10.5.0.2", "n3", "10.5.0.3"),
        ("n2", "10.6.0.2", "n3", "10.6.0.3"),
        ("n3", "10.3.0.3", "n1", "10.3.0.1"),
        ("n3", "10.4.0.3", "n1", "10.4.0.1"),
    ];
    let p_fwd = ring_plan(
        &ring_view(&["n2", "n3", "n1"], &full_links),
        &ids,
        &roots,
        3,
        &BTreeMap::new(),
        None,
    )
    .unwrap();
    let p_rev = ring_plan(
        &ring_view(&["n3", "n2", "n1"], &full_links),
        &ids,
        &roots,
        3,
        &BTreeMap::new(),
        None,
    )
    .unwrap();
    assert_eq!(p_fwd, p_rev);
    assert_eq!(p_fwd.order, ["10.0.0.1", "10.0.0.2", "10.0.0.3"]);
    assert_eq!(p_fwd.next_rails[0], ["10.1.0.1", "10.2.0.1"]);
    assert_eq!(p_fwd.prev_rails[1], ["10.1.0.2", "10.2.0.2"]);
    let ids4: BTreeMap<String, String> = [
        ("10.0.0.1", "n1"),
        ("10.0.0.2", "n2"),
        ("10.0.0.3", "n3"),
        ("10.0.0.4", "n4"),
    ]
    .into_iter()
    .map(|(k, v)| (k.into(), v.into()))
    .collect();
    let r4: BTreeMap<String, BTreeMap<String, usize>> = [
        ("10.0.0.1", "10.1.0.1=0,10.4.0.1=0"),
        ("10.0.0.2", "10.1.0.2=0,10.2.0.2=0"),
        ("10.0.0.3", "10.2.0.3=0,10.3.0.3=0"),
        ("10.0.0.4", "10.3.0.4=0,10.4.0.4=0"),
    ]
    .into_iter()
    .map(|(k, v)| (k.into(), parse_roots(v)))
    .collect();
    let l4 = [
        ("n1", "10.1.0.1", "n2", "10.1.0.2"),
        ("n2", "10.2.0.2", "n3", "10.2.0.3"),
        ("n3", "10.3.0.3", "n4", "10.3.0.4"),
        ("n4", "10.4.0.4", "n1", "10.4.0.1"),
    ];
    let p4 = ring_plan(
        &ring_view(&["n3", "n4", "n1", "n2"], &l4),
        &ids4,
        &r4,
        4,
        &BTreeMap::new(),
        Some("10.0.0.2"),
    )
    .unwrap();
    assert_eq!(p4.order, ["10.0.0.2", "10.0.0.1", "10.0.0.4", "10.0.0.3"]);
    assert_eq!(
        (p4.next_rails[0].as_slice(), p4.prev_rails[1].as_slice()),
        (&["10.1.0.2".to_string()][..], &["10.1.0.1".to_string()][..])
    );
    let stale_v = ring_view(&["n1", "n2", "n9"], &full_links);
    assert!(matches!(
        ring_plan(&stale_v, &ids, &roots, 3, &BTreeMap::new(), None),
        Err(RingPlanError::Stale(_))
    ));
    let partial_v = ring_view(&["n1", "n2", "n3"], &full_links[..6]);
    assert!(matches!(
        ring_plan(&partial_v, &ids, &roots, 3, &BTreeMap::new(), None),
        Err(RingPlanError::Incomplete(_))
    ));
    let ok_v = serde_json::to_value(ring_view(&["n1", "n2", "n3"], &full_links)).unwrap();
    let snap = serde_json::to_value(snap_agents(
        "g",
        &[
            (
                "a1",
                gpu_agent(
                    "10.0.0.1",
                    "n1",
                    true,
                    1,
                    &[(ROOTS_META, "10.1.0.1=0,10.2.0.1=1,10.3.0.1=0,10.4.0.1=1")],
                ),
            ),
            (
                "a2",
                gpu_agent(
                    "10.0.0.2",
                    "n2",
                    true,
                    1,
                    &[(ROOTS_META, "10.1.0.2=0,10.2.0.2=1,10.5.0.2=0,10.6.0.2=1")],
                ),
            ),
            (
                "a3",
                gpu_agent(
                    "10.0.0.3",
                    "n3",
                    true,
                    1,
                    &[(ROOTS_META, "10.3.0.3=0,10.4.0.3=1,10.5.0.3=0,10.6.0.3=1")],
                ),
            ),
        ],
    ))
    .unwrap();
    let claims = vec![
        Msg::ClaimOk {
            name: "g-ring3".into(),
            generation: 1,
            head_node_id: "h".into(),
            view: serde_json::to_value(&stale_v).unwrap(),
        },
        Msg::ClaimOk {
            name: "g-ring3".into(),
            generation: 2,
            head_node_id: "h".into(),
            view: serde_json::to_value(&partial_v).unwrap(),
        },
        Msg::ClaimOk {
            name: "g-ring3-1".into(),
            generation: 3,
            head_node_id: "h".into(),
            view: ok_v,
        },
    ];
    let mock = MockDaemon::start(vec![snap.clone()], json!({}), claims);
    let mut opts = ElectOpts::new("g", 3);
    opts.shape = ShapeMode::Ring;
    opts.hold = Duration::ZERO;
    opts.ring_retry = Duration::ZERO;
    let mut link = ClaimLink::new(mock.daemon.clone(), "g", "cid");
    let pub_hits = AtomicUsize::new(0);
    let mut pub_fn = || {
        pub_hits.fetch_add(1, Ordering::Relaxed);
        Ok(())
    };
    let res = elect(
        &mock.daemon,
        &opts,
        Some(&mut link),
        None,
        Some(&mut pub_fn),
    )
    .unwrap();
    assert_eq!(res.claim_tag, "g-ring3-1@h:3");
    assert!(pub_hits.load(Ordering::Relaxed) >= 2);
    assert_eq!(
        mock.state.lock().unwrap().claim_names,
        ["g-ring3", "g-ring3", "g-ring3-1"]
    );
    let why_view = serde_json::to_value(ring_view(&["n1", "n2", "n3"], &full_links[..3])).unwrap();
    let mock_why = MockDaemon::start(
        vec![snap],
        json!({}),
        vec![
            Msg::Err {
                error: "no cycle".into(),
                code: "unsolvable_claim".into(),
                head: String::new(),
                proto: String::new(),
            },
            Msg::ClaimOk {
                name: "g-ring-why".into(),
                generation: 1,
                head_node_id: "h".into(),
                view: why_view,
            },
        ],
    );
    opts.ring_settle = Duration::ZERO;
    let mut link2 = ClaimLink::new(mock_why.daemon.clone(), "g", "cid2");
    let Err(PlanError::NoAssignment(diag)) =
        elect(&mock_why.daemon, &opts, Some(&mut link2), None, None)
    else {
        panic!("expected why_no_ring diagnostic");
    };
    assert!(diag.contains("10.0.0.3") && diag.contains("no cycle"));
    assert!(ring_fabric(&[], &[]).is_err());
    let Fabric::Ring { prev, next } =
        ring_fabric_with(&["10.1.0.1".into()], &["10.2.0.1".into()], &local_ports).unwrap()
    else {
        panic!("expected ring fabric");
    };
    assert_eq!(
        (prev[0].device.as_str(), next[0].device.as_str()),
        ("rocep1", "roceP2")
    );
}

#[test]
fn agree_and_mismatch() {
    let run = |s0: ClusterSpec, s1: ClusterSpec, tag: &str| {
        let path = tessera_testkit::scratch(&format!("agree-{tag}-{}", std::process::id()));
        thread::scope(|s| {
            let t = s.spawn(|| {
                let mut r1 = shm(&path, 1, 2, 4096).unwrap();
                agree(&mut r1, &s1)
            });
            let mut r0 = shm(&path, 0, 2, 4096).unwrap();
            (agree(&mut r0, &s0), t.join().unwrap())
        })
    };
    let head = ClusterSpec {
        model: "qwen".into(),
        claim_tag: "g-ring@h:1".into(),
        rail_ips: vec![vec!["10.1.0.1".into()], vec!["10.1.0.2".into()]],
    };
    let worker = ClusterSpec {
        model: "qwen".into(),
        claim_tag: "g-ring@h:1".into(),
        rail_ips: vec![vec!["10.9.0.1".into()], vec!["10.9.0.2".into()]],
    };
    let (a0, a1) = run(head.clone(), worker, "ok");
    let (a0, a1) = (a0.unwrap(), a1.unwrap());
    assert_eq!(
        (a0.model.as_str(), a0.claim_tag.as_str()),
        ("qwen", "g-ring@h:1")
    );
    assert_eq!(
        (a0.my_rails.as_slice(), a1.my_rails.as_slice()),
        (&["10.1.0.1".to_string()][..], &["10.1.0.2".to_string()][..])
    );
    assert_eq!(a0.rail_ips, a1.rail_ips);
    let bad_model = ClusterSpec {
        model: "llama".into(),
        ..head.clone()
    };
    let (e0, e1) = run(head.clone(), bad_model, "model");
    assert!(e0.unwrap_err().to_string().contains("model") && e1.is_err());
    let bad_claim = ClusterSpec {
        claim_tag: "g-ring@h:2".into(),
        ..head.clone()
    };
    let (c0, c1) = run(head, bad_claim, "claim");
    assert!(c0.unwrap_err().to_string().contains("claim") && c1.is_err());
}
