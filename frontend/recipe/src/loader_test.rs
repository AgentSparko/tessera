use crate::Files;
use crate::loader::{
    File, Held, Target, find_entry, release_requests, request_name, snapshot, snapshot_target,
    verified,
};
use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use tessera_engine::ModelLoader;
use tessera_engine::progress::Progress;

const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";
const SPEC: (&str, &str) = ("org/m", COMMIT);
const WHOLE: (Files, bool) = (Files::Whole, true);
const HEADERS: (Files, bool) = (Files::Headers, true);

/// Tensor bytes: past the span join gap.
const T: u64 = 1 << 17;

/// A safetensors file of `tensors`, each `T` bytes, at `layer`.
fn safetensors(layer: &str, tensors: &[&str]) -> Vec<u8> {
    let mut head = json!({"__metadata__": {"layer": layer}});
    for (i, name) in tensors.iter().enumerate() {
        let at = i as u64 * T;
        head[name] = json!({"dtype": "U8", "shape": [T], "data_offsets": [at, at + T]});
    }
    let head = head.to_string().into_bytes();
    let mut out = (head.len() as u64).to_le_bytes().to_vec();
    out.extend(head);
    out.resize(out.len() + tensors.len() * T as usize, 7);
    out
}

/// A store holding `files` of catalog model `m` whole.
fn store(dir: &Path, files: &[(&str, Vec<u8>)]) {
    let mut man = Vec::new();
    let mut state = Vec::new();
    for (path, bytes) in files {
        let at = dir.join("models/m/main").join(path);
        std::fs::create_dir_all(at.parent().unwrap()).unwrap();
        std::fs::write(&at, bytes).unwrap();
        man.push(json!({"path": path, "size": bytes.len(), "segment_size": 65536}));
        state.push(json!({"path": path, "complete": true, "held": [[0, 1]]}));
    }
    for (kind, body) in [
        ("manifests", json!({"commit": COMMIT, "files": man})),
        ("state", json!({"files": state})),
    ] {
        std::fs::create_dir_all(dir.join(kind).join("m")).unwrap();
        std::fs::write(dir.join(kind).join("m/main.json"), body.to_string()).unwrap();
    }
}

/// Answers the local API as `state`, recording each request body.
fn answer(
    mut s: impl Read + Write,
    token: Option<&str>,
    state: &str,
    asks: &Mutex<Vec<Value>>,
    deleted: &Mutex<Vec<String>>,
) {
    let mut reader = BufReader::new(&mut s);
    let (mut line, mut len, mut auth) = (String::new(), 0, String::new());
    reader.read_line(&mut line).unwrap();
    let method = line.split(' ').next().unwrap_or_default().to_string();
    let target = line.split(' ').nth(1).unwrap_or_default().to_string();
    loop {
        let mut h = String::new();
        reader.read_line(&mut h).unwrap();
        if h.trim().is_empty() {
            break;
        }
        let (k, v) = h.split_once(':').unwrap();
        match k.to_ascii_lowercase().as_str() {
            "content-length" => len = v.trim().parse().unwrap(),
            "authorization" => auth = v.trim().to_string(),
            _ => {}
        }
    }
    let mut body = vec![0; len];
    reader.read_exact(&mut body).unwrap();
    let (code, out) = if token.is_some_and(|t| auth != format!("Bearer {t}")) {
        (401, json!({}).to_string())
    } else if target == "/catalog" {
        let entry = json!({"name": "m", "revision": "main",
            "source": {"type": "huggingface", "repo": "Org/M"}});
        (200, json!({"models": [entry]}).to_string())
    } else if method == "DELETE" {
        deleted.lock().unwrap().push(target);
        (204, String::new())
    } else {
        if method == "PUT" {
            assert!(target.ends_with("?ttl=300s"), "missing ttl: {target}");
        }
        if !body.is_empty() {
            asks.lock()
                .unwrap()
                .push(serde_json::from_slice(&body).unwrap());
        }
        (
            200,
            json!({"state": state, "revision": "main", "error": "bad"}).to_string(),
        )
    };
    let head = format!("HTTP/1.1 {code} X\r\nContent-Length: {}\r\n\r\n", out.len());
    s.write_all(head.as_bytes()).unwrap();
    s.write_all(out.as_bytes()).unwrap();
}

/// Recorded requests or deletions from a mock server.
type Log<T> = Arc<Mutex<Vec<T>>>;

/// A mock model-loader over `files`, on a socket or TCP.
fn mock_full(
    name: &str,
    files: &[(&str, Vec<u8>)],
    tcp: Option<&str>,
    state: &'static str,
) -> (ModelLoader, Log<Value>, Log<String>) {
    let dir = tessera_testkit::scratch(&format!("{}-loader-{name}", std::process::id()));
    store(&dir, files);
    let asks = Arc::new(Mutex::new(Vec::new()));
    let deleted = Arc::new(Mutex::new(Vec::new()));
    let (seen, gone, token) = (asks.clone(), deleted.clone(), tcp.map(String::from));
    let addr = match tcp {
        #[cfg(not(unix))]
        None => unreachable!("unix sockets need a Unix host"),
        #[cfg(unix)]
        None => {
            // Socket paths have a short length limit.
            let sock = Path::new("/tmp").join(format!("tl-{}-{name}.sock", std::process::id()));
            let _ = std::fs::remove_file(&sock);
            let listener = std::os::unix::net::UnixListener::bind(&sock).unwrap();
            std::thread::spawn(move || {
                for s in listener.incoming() {
                    answer(s.unwrap(), None, state, &seen, &gone);
                }
            });
            format!("unix:{}", sock.display())
        }
        Some(_) => {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap().to_string();
            std::thread::spawn(move || {
                for s in listener.incoming() {
                    answer(s.unwrap(), token.as_deref(), state, &seen, &gone);
                }
            });
            addr
        }
    };
    let loader = ModelLoader {
        addr,
        store: dir,
        token: tcp.map(String::from),
        #[cfg(windows)]
        owner: None,
        model: None,
    };
    (loader, asks, deleted)
}

fn mock(
    name: &str,
    files: &[(&str, Vec<u8>)],
    tcp: Option<&str>,
    state: &'static str,
) -> (ModelLoader, Log<Value>) {
    let (loader, asks, _) = mock_full(name, files, tcp, state);
    (loader, asks)
}

fn fetch(loader: &ModelLoader, width: Option<u32>, manifest: Option<&str>) -> PathBuf {
    let p = Progress::default();
    snapshot(loader, SPEC, width, manifest, None, WHOLE, &p).unwrap()
}

#[test]
fn sizing_ranges() {
    let size = 16 << 20;
    let head = br#"{"bulk":{"data_offsets":[0,200000]},"scale":{"data_offsets":[200000,200004]}}"#;
    let mut data = (head.len() as u64).to_le_bytes().to_vec();
    data.extend(head);
    let base = data.len();
    data.resize(size, 0);
    let model = "model.safetensors";
    let mut files = [("config.json", b"{}".to_vec()), (model, data)];
    let p = Progress::default();
    let spans = json!([{"offset":0,"length":base},{"offset":base+200000,"length":4}]);
    for (path, ranges) in [(model, spans), ("d.pack", json!([{"offset":0,"length":1}]))] {
        files[1].0 = path;
        let (loader, asks) = mock(path, &files, Some("secret"), "ready");
        let file = (path != model).then_some(path);
        let dir = snapshot(&loader, SPEC, None, None, file, HEADERS, &p).unwrap();
        let last = asks.lock().unwrap().last().cloned().unwrap();
        let include = last["include"].as_array().unwrap();
        assert!(include.contains(&json!("config.json")) && !include.contains(&json!(path)));
        assert_eq!(last["ranges"], json!([{"path":path,"ranges":ranges}]));
        let full = snapshot(&loader, SPEC, None, None, file, WHOLE, &p).unwrap();
        assert_eq!(full, dir);
        let whole = asks.lock().unwrap().last().cloned().unwrap();
        assert!(whole["include"].as_array().unwrap().contains(&json!(path)));
    }
}

#[cfg(unix)]
#[test]
fn exlr8_tier_spans() {
    let layers = r#"{"layers": {"1": {"gate": 3, "up": 3, "down": 3}}, "dense": {"0": {"q": 3}}}"#;
    let dense = safetensors("0", &["norm", "q.k2", "q.k3"]);
    let files = [
        ("config.json", b"{}".to_vec()),
        (
            "dense/exlr8-vocab.safetensors",
            safetensors("0", &["embed"]),
        ),
        ("dense/exlr8-dense-000.safetensors", dense.clone()),
        (
            "manifests/exlr8-manifest-x.json",
            layers.as_bytes().to_vec(),
        ),
        ("experts/exlr8-layer-001.index.safetensors", vec![1]),
        ("experts/exlr8-layer-001.k2.safetensors", vec![2]),
        ("experts/exlr8-layer-001.k3.safetensors", vec![3]),
        ("experts/exlr8-layer-001.k4.safetensors", vec![4]),
        ("drafter/d.pack", vec![5]),
        ("ple/p.bin", vec![6]),
    ];
    let (loader, asks) = mock("exlr8", &files, None, "ready");
    let dir = fetch(&loader, Some(3), Some("x"));
    assert_eq!(dir, loader.store.join("models/m/main"));
    let last = asks.lock().unwrap().last().cloned().unwrap();
    let include: Vec<&str> = last["include"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    assert!(include.contains(&"experts/exlr8-layer-001.k3.safetensors"));
    assert!(include.contains(&"drafter/d.pack") && include.contains(&"ple/p.bin"));
    assert!(
        !include
            .iter()
            .any(|n| n.ends_with(".k2.safetensors") || n.ends_with(".k4.safetensors"))
    );
    assert!(!include.contains(&"dense/exlr8-dense-000.safetensors"));
    let base = dense.len() as u64 - 3 * T;
    let ranged = &last["ranges"][0];
    assert_eq!(ranged["path"], "dense/exlr8-dense-000.safetensors");
    let spans: Vec<(u64, u64)> = ranged["ranges"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| (r["offset"].as_u64().unwrap(), r["length"].as_u64().unwrap()))
        .collect();
    // The header, then norm and q.k3, never q.k2.
    assert_eq!(spans, [(0, base + T), (base + 2 * T, T)]);
    assert_eq!(last["model"], "m");
    assert_eq!(last["revision"], "main");
}

#[test]
fn tcp_token_plain() {
    let files = [
        ("config.json", b"{}".to_vec()),
        ("model.safetensors", safetensors("0", &["w"])),
        ("README.md", b"x".to_vec()),
    ];
    let (loader, asks) = mock("tcp", &files, Some("secret"), "ready");
    fetch(&loader, None, None);
    let last = asks.lock().unwrap().last().cloned().unwrap();
    // A second boot asks for the same pieces.
    fetch(&loader, None, None);
    assert_eq!(asks.lock().unwrap().last(), Some(&last));
    let include = last["include"].as_array().unwrap();
    assert!(include.contains(&json!("model.safetensors")));
    assert!(!include.contains(&json!("README.md")));
    let p = Progress::default();
    for (token, why) in [(Some("nope"), "401"), (None, "MODEL_LOADER_LOCAL_TOKEN")] {
        let bad = ModelLoader {
            token: token.map(String::from),
            ..loader.clone()
        };
        let err = snapshot(&bad, SPEC, None, None, None, WHOLE, &p).unwrap_err();
        assert!(err.to_string().contains(why), "{err}");
    }
}

#[test]
fn catalog_entries() {
    let entry = |name: &str, rev: &str| {
        let e = json!({"name": name, "revision": rev, "source": {"type": "huggingface", "repo": "org/m"}});
        serde_json::from_value(e).unwrap()
    };
    let one = [entry("m", "main")];
    assert_eq!(
        find_entry(&one, ("Org/M", COMMIT), None).unwrap(),
        ("m".into(), Some("main".into()))
    );
    assert!(find_entry(&one, ("org/other", COMMIT), None).is_err());
    assert!(find_entry(&one, ("org/other", "main"), Some("m")).is_ok());
    let err = find_entry(&one, ("org/m", "dev"), None).unwrap_err();
    assert!(err.to_string().contains("pin the recipe"), "{err}");
    let two = [entry("m", "main"), entry("m", COMMIT)];
    let hit = find_entry(&two, ("org/m", COMMIT), None).unwrap();
    assert_eq!(hit.1.as_deref(), Some(COMMIT));
    let plain = request_name("org/d x", None, None, None, WHOLE);
    let manifest = request_name("m", Some(2), Some("a b"), None, WHOLE);
    let file = request_name("m", None, None, Some("yolo26n.pt"), WHOLE);
    assert_eq!(plain, "tessera-org_d_x-k3");
    assert_eq!(manifest, "tessera-m-a_b");
    assert_eq!(file, "tessera-m-file-yolo26n.pt");
    let name = |files| request_name("m", None, Some("x"), None, (files, false));
    assert!(name(Files::Whole).ends_with("x-nodraft"));
    assert_ne!(name(Files::Whole), name(Files::Headers));
}

#[cfg(unix)]
#[test]
fn errors_name_cause() {
    let files = [("config.json", b"{}".to_vec())];
    let fail = |loader: &ModelLoader, commit: &str| {
        let spec = ("org/m", commit);
        let p = Progress::default();
        let err = snapshot(loader, spec, None, None, None, WHOLE, &p).unwrap_err();
        err.to_string()
    };
    let (bad, _, bad_del) = mock_full("invalid", &files, None, "invalid");
    assert!(fail(&bad, COMMIT).contains("is invalid: bad"));
    assert!(
        bad_del
            .lock()
            .unwrap()
            .iter()
            .any(|p| p.starts_with("/requests/tessera-m-k3-"))
    );
    let (stuck, _, _) = mock_full("stuck", &files, None, "fetching");
    let msg = fail(&stuck, COMMIT);
    assert!(msg.contains("tessera-m-k3-") && msg.contains("is stuck after 10 polls: bad"));
    let (loader, _, del) = mock_full("pins", &files, None, "ready");
    assert!(fail(&loader, &"f".repeat(40)).contains("the recipe pins"));
    assert!(
        del.lock()
            .unwrap()
            .iter()
            .any(|p| p.starts_with("/requests/tessera-m-k3-"))
    );
    let down = ModelLoader {
        addr: "unix:/tmp/tl-none.sock".into(),
        ..loader
    };
    assert!(fail(&down, COMMIT).contains("is it running"));
}

#[test]
fn lease_releases() {
    let files = [("config.json", b"{}".to_vec())];
    let (loader, _, deleted) = mock_full("release", &files, Some("secret"), "ready");
    fetch(&loader, None, None);
    release_requests();
    assert!(
        deleted
            .lock()
            .unwrap()
            .iter()
            .any(|p| p.starts_with("/requests/tessera-m-k3-"))
    );
}

#[test]
fn held_runs_verify() {
    let file = File {
        path: "w".into(),
        size: 10 * 64,
        segment_size: 64,
    };
    let held = |held: Option<Vec<(u64, u64)>>, done: Vec<bool>| Held {
        held,
        segments_done: done,
        ..Held::default()
    };
    let runs = held(Some(vec![(4, 6), (0, 2)]), Vec::new());
    assert!(verified(&file, Some(&runs), &[(0, 128), (256, 384)]));
    assert!(!verified(&file, Some(&runs), &[(100, 200)]));
    let legacy = held(None, vec![true, true, false]);
    assert!(verified(&file, Some(&legacy), &[(10, 100)]));
    let all = held(Some(vec![(0, 10)]), Vec::new());
    assert!(!verified(&file, Some(&all), &[(0, 1)]));
    assert!(!verified(&file, None, &[(0, 1)]));
}

/// Reads one HTTP request's `(method, target)` and drains its body.
fn read_req(s: &mut impl Read) -> (String, String) {
    let mut r = BufReader::new(s);
    let (mut line, mut h, mut len) = (String::new(), String::new(), 0usize);
    r.read_line(&mut line).unwrap();
    while r.read_line(&mut h).unwrap() > 0 && !h.trim().is_empty() {
        if let Some((k, v)) = h.split_once(':')
            && k.eq_ignore_ascii_case("content-length")
        {
            len = v.trim().parse().unwrap();
        }
        h.clear();
    }
    r.read_exact(&mut vec![0; len]).unwrap();
    let mut parts = line.split(' ');
    (
        parts.next().unwrap_or_default().into(),
        parts.next().unwrap_or_default().into(),
    )
}

#[test]
fn p2p_snapshot_fallback() {
    let v2 = "12200123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    let (mag_cat, mag_rec) = (
        format!("magnet:?xt=urn:btmh:{v2}&dn=p2p-m"),
        format!("magnet:?xt=urn:btmh:{}", v2.to_ascii_uppercase()),
    );
    let dir = tessera_testkit::scratch(&format!("{}-loader-p2p", std::process::id()));
    let files = [
        ("config.json", b"{}".to_vec()),
        ("model.safetensors", safetensors("0", &["w"])),
    ];
    store(&dir, &files);
    // Clear manifest commit to mirror peer-to-peer catalog entries.
    let man_path = dir.join("manifests/m/main.json");
    let raw = std::fs::read_to_string(&man_path).unwrap();
    std::fs::write(&man_path, raw.replace(COMMIT, "")).unwrap();

    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap().to_string();
    let cat = json!({"models": [{"name": "m", "revision": "main", "source": {"type": "p2p", "magnet": mag_cat}}]}).to_string();
    std::thread::spawn(move || {
        for mut s in listener.incoming().flatten() {
            let (_, target) = read_req(&mut s);
            let out = if target == "/catalog" {
                cat.clone()
            } else {
                r#"{"state":"ready","revision":"main"}"#.into()
            };
            let reply = format!(
                "HTTP/1.1 200 X\r\nContent-Length: {}\r\n\r\n{out}",
                out.len()
            );
            s.write_all(reply.as_bytes()).unwrap();
        }
    });
    let loader = ModelLoader {
        addr,
        store: dir.clone(),
        token: Some("t".into()),
        #[cfg(windows)]
        owner: None,
        model: None,
    };
    let (p, want) = (Progress::default(), dir.join("models/m/main"));
    let run = |t| snapshot_target(&loader, t, None, None, None, WHOLE, &p);
    let hub = |p2p| Target::Hub {
        repo: "org/x",
        revision: COMMIT,
        magnet: Some(&mag_rec),
        magnet_revision: None,
        p2p,
    };
    assert_eq!(
        run(Target::Magnet {
            magnet: &mag_rec,
            revision: Some("main")
        })
        .unwrap(),
        want
    );
    assert_eq!(run(hub(true)).unwrap(), want);
    assert!(run(hub(false)).is_err());
}

#[test]
fn ask_renews_lease() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let dir = tessera_testkit::scratch(&format!("{}-loader-renew", std::process::id()));
    store(&dir, &[("config.json", b"{}".to_vec())]);
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap().to_string();
    let puts = Arc::new(AtomicUsize::new(0));
    let seen = puts.clone();
    std::thread::spawn(move || {
        let mut waits = 0usize;
        for mut s in listener.incoming().flatten() {
            let (method, target) = read_req(&mut s);
            let out = if target == "/catalog" {
                json!({"models": [{"name": "m", "revision": "main", "source": {"type": "huggingface", "repo": "Org/M"}}]})
            } else if method == "PUT" {
                assert!(target.ends_with("?ttl=300s"));
                seen.fetch_add(1, Ordering::SeqCst);
                json!({"state": "downloading", "revision": "main", "bytes_done": 1, "bytes_total": 4})
            } else {
                waits += 1;
                std::thread::sleep(std::time::Duration::from_millis(20));
                let st = if waits >= 3 { "ready" } else { "downloading" };
                json!({"state": st, "revision": "main", "bytes_done": waits, "bytes_total": 4})
            }
            .to_string();
            let reply = format!("HTTP/1.1 200 X\r\nContent-Length: {}\r\n\r\n{out}", out.len());
            s.write_all(reply.as_bytes()).unwrap();
        }
    });
    let loader = ModelLoader {
        addr,
        store: dir,
        token: Some("t".into()),
        #[cfg(windows)]
        owner: None,
        model: None,
    };
    fetch(&loader, None, None);
    assert!(puts.load(Ordering::SeqCst) >= 4);
}
