use super::agent::{Agent, AgentConfig};
use super::claim::ClaimLink;
use super::wire::{
    BetweenEnd, BetweenLink, Bundles, ClaimBetween, ClaimRow, ClaimSet, ClaimShape, DEFAULT_PORT,
    Daemon, ErrorCode, Frame, Gpu, GroupRow, Island, LinkEnd, LinkFact, MAX_FRAME, Machine, Member,
    Msg, Neighbor, PROTO, Paths, PeerRow, ProbeRow, Refusal, Service, Snapshot, View, WireError,
    major_matches, read_frame, write_frame,
};
use crate::roce::{pci_domain, roce_ports, roce_ports_in};
use serde_json::{Value, json};
use std::collections::{BTreeMap, VecDeque};
use std::io::{Cursor, Read, Write};
use std::net::{Ipv4Addr, TcpListener, TcpStream};
use std::os::unix::fs::symlink;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;
use tessera_engine::comm::Port;

#[derive(Default)]
pub(super) struct FakeState {
    http_chunked: bool,
    http_code: u16,
    local_snap: Value,
    group_snap: Value,
    pub(super) live_agents: BTreeMap<String, usize>,
    overlap_seen: usize,
    pub(super) meta_seen: Vec<BTreeMap<String, String>>,
    notes_seen: Vec<(String, String)>,
    pub(super) services_seen: BTreeMap<String, Service>,
    pings_seen: usize,
    pongs_seen: usize,
    send_ping: bool,
    drop_once: bool,
    pub(super) claim_replies: VecDeque<Msg>,
    pub(super) live_claims: usize,
}

pub(super) struct FakeDaemon {
    pub(super) daemon: Daemon,
    pub(super) state: Arc<(Mutex<FakeState>, Condvar)>,
    stop: Arc<AtomicBool>,
    threads: Vec<JoinHandle<()>>,
}

impl FakeDaemon {
    pub(super) fn start(local_snap: Value, group_snap: Value) -> Self {
        let (tcp, http, port) = bind_pair();
        let state = Arc::new((
            Mutex::new(FakeState {
                http_code: 200,
                local_snap,
                group_snap,
                ..FakeState::default()
            }),
            Condvar::new(),
        ));
        let stop = Arc::new(AtomicBool::new(false));
        let t1 = spawn_tcp(tcp, Arc::clone(&state), Arc::clone(&stop));
        let t2 = spawn_http(http, Arc::clone(&state), Arc::clone(&stop));
        Self {
            daemon: Daemon::new("127.0.0.1", port).unwrap(),
            state,
            stop,
            threads: vec![t1, t2],
        }
    }

    pub(super) fn wait_for(&self, pred: impl Fn(&FakeState) -> bool) {
        let (lock, cv) = &*self.state;
        let guard = lock.lock().unwrap();
        let (guard, _) = cv
            .wait_timeout_while(guard, Duration::from_secs(3), |s| !pred(s))
            .unwrap();
        assert!(pred(&guard), "fake daemon condition timed out");
    }
}

impl Drop for FakeDaemon {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        let _ = TcpStream::connect(("127.0.0.1", self.daemon.port()));
        let _ = TcpStream::connect(("127.0.0.1", self.daemon.http_port()));
        for h in self.threads.drain(..) {
            let _ = h.join();
        }
    }
}

pub(super) fn bind_pair() -> (TcpListener, TcpListener, u16) {
    for _ in 0..64 {
        let tcp = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = tcp.local_addr().unwrap().port();
        if port < u16::MAX
            && let Ok(http) = TcpListener::bind(("127.0.0.1", port + 1))
        {
            return (tcp, http, port);
        }
    }
    panic!("failed binding adjacent TCP and HTTP ports");
}

fn spawn_http(
    listener: TcpListener,
    shared: Arc<(Mutex<FakeState>, Condvar)>,
    stop: Arc<AtomicBool>,
) -> JoinHandle<()> {
    thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            if stop.load(Ordering::Acquire) {
                break;
            }
            let mut stream = stream;
            let mut buf = [0u8; 512];
            let _ = stream.read(&mut buf);
            let (code, chunked, body) = {
                let st = shared.0.lock().unwrap();
                (st.http_code, st.http_chunked, st.local_snap.to_string())
            };
            let bytes = body.as_bytes();
            let head = if chunked {
                format!(
                    "HTTP/1.1 {code} OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n{:x}\r\n{body}\r\n0\r\n\r\n",
                    bytes.len()
                )
            } else {
                format!(
                    "HTTP/1.1 {code} OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    bytes.len()
                )
            };
            let _ = stream.write_all(head.as_bytes());
        }
    })
}

fn spawn_tcp(
    listener: TcpListener,
    shared: Arc<(Mutex<FakeState>, Condvar)>,
    stop: Arc<AtomicBool>,
) -> JoinHandle<()> {
    thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            if stop.load(Ordering::Acquire) {
                break;
            }
            let shared = Arc::clone(&shared);
            thread::spawn(move || handle_tcp(stream, shared));
        }
    })
}

fn handle_tcp(mut stream: TcpStream, shared: Arc<(Mutex<FakeState>, Condvar)>) {
    let Ok(Some((first, _))) = read_frame(&mut stream) else {
        return;
    };
    match first.msg {
        Msg::Hello { .. } => handle_client(&mut stream, first.req, &shared),
        Msg::AgentRegister {
            agent_id,
            services,
            meta,
            ..
        } => handle_agent(&mut stream, first.req, agent_id, services, meta, &shared),
        _ => {}
    }
}

fn handle_client(stream: &mut TcpStream, req: u64, shared: &Arc<(Mutex<FakeState>, Condvar)>) {
    let ok = Frame::new(
        req,
        Msg::HelloOk {
            proto: PROTO.into(),
            node_id: "mentat:aaa:mac".into(),
            node_ip: "10.0.0.1".into(),
            control_addr: "10.0.0.1:6379".into(),
            head_node_id: "mentat:head:mac".into(),
        },
    );
    if write_frame(stream, &ok, &[]).is_err() {
        return;
    }
    let mut held = 0usize;
    while let Ok(Some((frame, _))) = read_frame(stream) {
        match frame.msg {
            Msg::Status { .. } => {
                let snap = shared.0.lock().unwrap().group_snap.clone();
                let _ = write_frame(
                    stream,
                    &Frame::new(frame.req, Msg::StatusOk { snapshot: snap }),
                    &[],
                );
            }
            Msg::Claim { .. } => {
                let reply = {
                    let mut st = shared.0.lock().unwrap();
                    let msg = st.claim_replies.pop_front().unwrap_or(Msg::Err {
                        error: "no reply".into(),
                        code: "unsolvable_claim".into(),
                        head: String::new(),
                        proto: String::new(),
                    });
                    if matches!(msg, Msg::ClaimOk { .. }) {
                        st.live_claims += 1;
                        held += 1;
                    }
                    shared.1.notify_all();
                    msg
                };
                if write_frame(stream, &Frame::new(frame.req, reply), &[]).is_err() {
                    break;
                }
            }
            _ => break,
        }
    }
    if held > 0 {
        let mut st = shared.0.lock().unwrap();
        st.live_claims = st.live_claims.saturating_sub(held);
        shared.1.notify_all();
    }
}

fn handle_agent(
    stream: &mut TcpStream,
    req: u64,
    agent_id: String,
    services: BTreeMap<String, Service>,
    meta: BTreeMap<String, String>,
    shared: &Arc<(Mutex<FakeState>, Condvar)>,
) {
    let (send_ping, drop_now) = {
        let mut st = shared.0.lock().unwrap();
        let count = st.live_agents.entry(agent_id.clone()).or_insert(0);
        *count += 1;
        if *count >= 2 {
            st.overlap_seen += 1;
        }
        st.meta_seen.push(meta);
        if !services.is_empty() {
            st.services_seen = services;
        }
        let ping = st.send_ping;
        let drop_now = st.drop_once;
        st.drop_once = false;
        shared.1.notify_all();
        (ping, drop_now)
    };
    let ok = Frame::new(
        req,
        Msg::AgentRegisterOk {
            proto: PROTO.into(),
            node_id: "mentat:n1:mac".into(),
        },
    );
    if write_frame(stream, &ok, &[]).is_err() {
        return;
    }
    if drop_now {
        let mut st = shared.0.lock().unwrap();
        *st.live_agents.entry(agent_id).or_insert(1) -= 1;
        shared.1.notify_all();
        return;
    }
    if send_ping {
        let _ = write_frame(stream, &Frame::new(7, Msg::Ping), &[]);
    }
    while let Ok(Some((frame, _))) = read_frame(stream) {
        let mut st = shared.0.lock().unwrap();
        match frame.msg {
            Msg::Ping => {
                st.pings_seen += 1;
                drop(st);
                if write_frame(stream, &Frame::new(frame.req, Msg::Pong), &[]).is_err() {
                    break;
                }
            }
            Msg::Pong => {
                if frame.req == 7 {
                    st.pongs_seen += 1;
                }
            }
            Msg::ServiceNote { service, note } => {
                st.notes_seen.push((service, note));
            }
            _ => {}
        }
        shared.1.notify_all();
    }
    let mut st = shared.0.lock().unwrap();
    if let Some(c) = st.live_agents.get_mut(&agent_id) {
        *c = c.saturating_sub(1);
    }
    shared.1.notify_all();
}

#[test]
fn framing_and_proto() {
    assert!(major_matches(PROTO));
    assert!(major_matches("0.1") && major_matches("00.1"));
    assert!(major_matches("1.0") && major_matches("1.7"));
    for bad in ["2.0", "0.1.2", "1", "0.", "0abc.1", "nonsense"] {
        assert!(!major_matches(bad), "{bad}");
    }
    let mut buf = Vec::new();
    let f = Frame::new(9, Msg::Ping);
    write_frame(&mut buf, &f, b"hi").unwrap();
    let mut cur = Cursor::new(buf.clone());
    let (got, payload) = read_frame(&mut cur).unwrap().unwrap();
    assert_eq!((got.req, payload.as_slice()), (9, b"hi".as_slice()));
    assert!(matches!(got.msg, Msg::Ping));
    assert!(read_frame(&mut cur).unwrap().is_none());
    buf.truncate(buf.len() - 1);
    assert!(read_frame(&mut Cursor::new(buf)).is_err());
    let mut huge = Vec::new();
    huge.extend_from_slice(&(MAX_FRAME + 1).to_le_bytes());
    huge.extend_from_slice(&0u32.to_le_bytes());
    assert!(read_frame(&mut Cursor::new(huge)).is_err());
    let hdr = br#"{"req":3,"t":"future_msg","extra":1}"#;
    let mut unk = Vec::new();
    unk.extend_from_slice(&(hdr.len() as u32).to_le_bytes());
    unk.extend_from_slice(&0u32.to_le_bytes());
    unk.extend_from_slice(hdr);
    let (u, _) = read_frame(&mut Cursor::new(unk)).unwrap().unwrap();
    assert!(matches!(u.msg, Msg::Unknown) && u.req == 3);
    for (raw, retry) in [
        ("unsolvable_claim", true),
        ("not_head", true),
        ("no_head", true),
        ("shape_conflict", false),
        ("bad_shape", false),
        ("unknown_message", false),
        ("bad_claim_name", false),
        ("proto_mismatch", false),
        ("agent_refused", false),
        ("custom_code", false),
    ] {
        let code = ErrorCode::parse(raw);
        assert_eq!((code.as_str(), code.is_retryable()), (raw, retry));
    }
    let r = Refusal {
        error: "nope".into(),
        code: "not_head".into(),
        head: "10.0.0.1:6379".into(),
        proto: String::new(),
    };
    assert_eq!(r.code_kind(), ErrorCode::NotHead);
    assert!(WireError::Refused(r).to_string().contains("not_head"));
}

fn sample_snaps() -> (Value, Value) {
    let local = json!({
        "proto": "0.99", "node_id": "mentat:1:mac", "node_ip": "10.0.0.1",
        "addrs": ["10.0.0.1"], "macs": ["aa:bb:cc:dd:ee:ff"],
        "islands": [{"nodes": ["mentat:1:mac"], "addrs": {"mentat:1:mac": "10.0.0.1"}}],
        "peers": {"mentat:2:mac": {"node_ip": "10.0.0.2", "alive": true,
            "probes": {"10.1.0.1": {"10.1.0.2": {"ok": true, "rtt_ms": 1, "direct": true}}}}}
    });
    let group = json!({
        "proto": "0.99", "node_id": "mentat:head:mac", "head_node_id": "mentat:head:mac",
        "groups": {"g1": {"gpus_total": 1, "gpus_used": 0,
            "claims": {"c1": {"generation": 2, "holders": ["h1"], "sets": {"ring": 2}}},
            "agents": {"g1@tessera@10.0.0.1": {"node_ip": "10.0.0.1", "alive": true,
                "machine": {"memory": 100, "cpus": 4, "gpus": [{"index": 0, "vendor": "nvidia", "name": "GB10", "memory": 100, "uma": true}]},
                "meta": {"state": "ready"}}}}}
    });
    (local, group)
}

fn seed_claims(fake: &FakeDaemon) {
    let ok_view = json!({
        "sets": {"ring": [{"node": "n1", "host": "h1", "bind": "10.1.0.1", "prev": {"node": "n2", "addr": "10.1.0.2"}}]},
        "between": [{"from": {"set": "a", "node": "n1"}, "to": {"set": "b", "node": "n2"}, "rtt_ms": 1}],
        "links": {"ring": [{"a": {"node": "n1", "addr": "10.1.0.1", "port": "10.1.0.1"},
            "b": {"node": "n2", "addr": "10.1.0.2", "port": "10.1.0.2"}, "rtt_ms": 1, "share": 0.5}]},
        "paths": {"ring": {"n1": {"n2": [["n1", "n2"]]}}},
        "layouts": {"ring": "ring"}
    });
    let mut q = fake.state.0.lock().unwrap();
    q.claim_replies.push_back(Msg::ClaimOk {
        name: "g-ring".into(),
        generation: 3,
        head_node_id: "mentat:h:mac".into(),
        view: ok_view,
    });
    for code in [
        "unsolvable_claim",
        "shape_conflict",
        "bad_shape",
        "unknown_message",
        "not_head",
        "no_head",
    ] {
        q.claim_replies.push_back(Msg::Err {
            error: code.into(),
            code: code.into(),
            head: "10.0.0.1:6379".into(),
            proto: String::new(),
        });
    }
    q.claim_replies.push_back(Msg::ClaimOk {
        name: "old".into(),
        generation: 1,
        head_node_id: "oldhead".into(),
        view: json!({"sets": {}}),
    });
}

fn touch_wire_types() {
    let _ = (
        Snapshot::default(),
        Island::default(),
        PeerRow::default(),
        ProbeRow::default(),
        GroupRow::default(),
        ClaimRow::default(),
        Paths::new(),
        BetweenLink {
            from: BetweenEnd::default(),
            to: BetweenEnd::default(),
            rtt_ms: 0,
        },
        Member {
            prev: Some(Neighbor::default()),
            ..Member::default()
        },
        LinkFact {
            a: LinkEnd::default(),
            b: LinkEnd::default(),
            rtt_ms: 0,
            share: Some(0.5),
        },
    );
}

#[test]
fn status_and_schemas() {
    let d0 = Daemon::parse("").unwrap();
    assert_eq!(
        (d0.host(), d0.port(), d0.http_port()),
        ("127.0.0.1", DEFAULT_PORT, 6380)
    );
    let d1 = Daemon::parse("localhost:7000").unwrap();
    assert_eq!((d1.host(), d1.port()), ("127.0.0.1", 7000));
    let d2 = Daemon::parse("[::1]:6381").unwrap();
    assert_eq!((d2.host(), d2.port()), ("::1", 6381));
    assert!(Daemon::parse("10.0.0.1:0").is_err() && Daemon::parse("10.0.0.1:65535").is_err());
    let (local, group) = sample_snaps();
    let fake = FakeDaemon::start(local, group);
    let s1 = fake.daemon.local_status().unwrap();
    assert_eq!((s1.node_id.as_str(), s1.macs.len()), ("mentat:1:mac", 1));
    assert!(s1.peers["mentat:2:mac"].probes["10.1.0.1"]["10.1.0.2"].ok);
    fake.state.0.lock().unwrap().http_chunked = true;
    assert_eq!(fake.daemon.local_status().unwrap(), s1);
    fake.state.0.lock().unwrap().http_code = 500;
    assert!(fake.daemon.local_status().is_err());
    let s2 = fake.daemon.group_status("g1").unwrap();
    assert_eq!(s2.groups["g1"].claims["c1"].generation, 2);
    assert!(s2.groups["g1"].agents["g1@tessera@10.0.0.1"].machine.gpus[0].uma);
    let shape = ClaimShape {
        sets: vec![ClaimSet {
            name: "s".into(),
            bundles: Bundles::PerNode(vec![2, 2]),
            nodes: vec!["n1".into()],
            ..ClaimSet::default()
        }],
        between: vec![ClaimBetween {
            from: "s".into(),
            to: "s".into(),
            link: "ip".into(),
        }],
        driver: "ignore".into(),
    };
    let round: ClaimShape = serde_json::from_value(serde_json::to_value(&shape).unwrap()).unwrap();
    assert_eq!(round, shape);
    touch_wire_types();
}

#[test]
fn agent_lifecycle() {
    let fake = FakeDaemon::start(json!({}), json!({}));
    {
        let mut st = fake.state.0.lock().unwrap();
        st.send_ping = true;
        st.drop_once = true;
    }
    let machine = Machine {
        memory: 1024,
        cpus: 8,
        gpus: vec![Gpu {
            index: 0,
            vendor: "nvidia".into(),
            name: "GB10".into(),
            memory: 1024,
            uma: true,
        }],
    };
    let cfg = AgentConfig::compute(fake.daemon.clone(), "grp", "10.0.0.1", machine);
    let mut agent = Agent::start_with(
        cfg,
        Duration::from_millis(20),
        Duration::from_millis(15),
        Duration::from_millis(60),
    );
    fake.wait_for(|s| s.pings_seen >= 1 && s.pongs_seen >= 1);
    assert!(agent.wait_ready(Duration::from_secs(2)) && agent.is_registered());
    assert_eq!(agent.node_id().as_deref(), Some("mentat:n1:mac"));
    let long_val = "x".repeat(1200);
    agent.set_meta([
        ("state", "serving"),
        ("BAD KEY", "skip"),
        ("big", &long_val),
    ]);
    fake.wait_for(|s| s.overlap_seen >= 1);
    {
        let st = fake.state.0.lock().unwrap();
        let last = st.meta_seen.last().unwrap();
        assert_eq!(last.get("state").map(String::as_str), Some("serving"));
        assert!(!last.contains_key("BAD KEY"));
        assert_eq!(last["big"].len(), 1024);
    }
    agent.service_note("openai", "bound 10.0.0.1");
    fake.wait_for(|s| !s.notes_seen.is_empty());
    assert_eq!(
        fake.state.0.lock().unwrap().notes_seen[0].1,
        "bound 10.0.0.1"
    );
    let _ = agent.last_error();
    agent.stop();
    fake.wait_for(|s| *s.live_agents.get("grp@tessera@10.0.0.1").unwrap_or(&0) == 0);
    let api_cfg = AgentConfig::api(fake.daemon.clone(), "grp", "10.0.0.1", 8080, "tessera");
    let mut api = Agent::start(api_cfg);
    assert!(api.wait_ready(Duration::from_secs(2)));
    assert_eq!(
        fake.state.0.lock().unwrap().services_seen["openai"].port,
        8080
    );
    api.stop();
}

#[test]
fn claim_lifecycle() {
    let fake = FakeDaemon::start(json!({}), json!({}));
    seed_claims(&fake);
    let mut link = ClaimLink::new(fake.daemon.clone(), "g", "cid-1");
    let got = link.claim("g-ring", &ClaimShape::ring(2)).unwrap();
    assert!(link.is_open() && got.has_links());
    assert_eq!(got.tag(), "g-ring@mentat:h:mac:3");
    assert_eq!(link.tag(), got.tag());
    assert_eq!(got.view.sets["ring"][0].node, "n1");
    assert_eq!(got.view.links["ring"].len(), 1);
    assert_eq!(fake.state.0.lock().unwrap().live_claims, 1);
    for want in [
        ErrorCode::UnsolvableClaim,
        ErrorCode::ShapeConflict,
        ErrorCode::BadShape,
        ErrorCode::UnknownMessage,
        ErrorCode::NotHead,
        ErrorCode::NoHead,
    ] {
        let Err(WireError::Refused(r)) = link.claim("g-ring", &ClaimShape::any(2)) else {
            panic!("expected refusal {want:?}");
        };
        assert_eq!(r.code_kind(), want);
    }
    assert!(!link.is_open());
    let old = link.claim("old", &ClaimShape::ring(2)).unwrap();
    assert!(!old.has_links() && old.view == View::default());
    link.close();
    assert!(!link.is_open());
    fake.wait_for(|s| s.live_claims == 0);
}

fn mk_roce(base: &Path, rows: &[(&str, &str, &str, &str, u32, &str)]) {
    for &(dev, pci, net, state, gid, low) in rows {
        let pdir = base.join("pci").join(pci);
        std::fs::create_dir_all(pdir.join("net").join(net)).unwrap();
        let ddir = base.join("ib").join(dev);
        for sub in [
            "ports/1/gids",
            "ports/1/gid_attrs/types",
            "ports/1/gid_attrs/ndevs",
        ] {
            std::fs::create_dir_all(ddir.join(sub)).unwrap();
        }
        symlink(&pdir, ddir.join("device")).unwrap();
        std::fs::write(ddir.join("ports/1/state"), state).unwrap();
        let full = format!("0000:0000:0000:0000:0000:ffff:{low}");
        std::fs::write(ddir.join(format!("ports/1/gids/{gid}")), full).unwrap();
        std::fs::write(
            ddir.join(format!("ports/1/gid_attrs/types/{gid}")),
            "RoCE v2",
        )
        .unwrap();
        std::fs::write(ddir.join(format!("ports/1/gid_attrs/ndevs/{gid}")), net).unwrap();
    }
}

#[test]
fn roce_ipv4_roots() {
    let base = tessera_testkit::scratch(&format!("roce-roots-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    mk_roce(
        &base,
        &[
            (
                "roceP2",
                "0002:01:00.0",
                "enP2",
                "4: ACTIVE\n",
                3,
                "0a02:0001",
            ),
            (
                "rocep1",
                "0000:01:00.0",
                "enp1",
                "4: ACTIVE\n",
                2,
                "0a01:0001",
            ),
            ("down0", "0000:02:00.0", "eth2", "1: DOWN\n", 1, "0a03:0001"),
            (
                "zero0",
                "0000:03:00.0",
                "eth3",
                "4: ACTIVE\n",
                1,
                "0000:0000",
            ),
        ],
    );
    let ib = base.join("ib");
    assert_eq!(pci_domain(&ib, "roceP2"), "0002");
    let got = roce_ports_in(&ib);
    assert_eq!(got.len(), 2);
    assert_eq!(
        got[&Ipv4Addr::new(10, 1, 0, 1)],
        (
            Port {
                device: "rocep1".into(),
                gid: 2,
                tclass: 0
            },
            0
        )
    );
    assert_eq!(
        got[&Ipv4Addr::new(10, 2, 0, 1)],
        (
            Port {
                device: "roceP2".into(),
                gid: 3,
                tclass: 0
            },
            1
        )
    );
    assert!(roce_ports_in(&base.join("missing")).is_empty());
    let _ = roce_ports();
}
