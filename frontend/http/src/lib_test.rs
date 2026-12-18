use crate::{Body, Capped, Drain, Gate, Limits, Request, Response, run};
use serde_json::json;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::Arc;
use std::sync::mpsc;
use tessera_testkit::{TCP_TIMEOUT, tcp_bind, tcp_connect};

/// Minimal HTTP routes for protocol tests.
fn stub(r: &Request) -> Response {
    match (r.method.as_str(), r.path.as_str()) {
        ("GET", "/health") => Response::json(200, &json!({ "status": "ok" })),
        ("POST", "/stream") => {
            let (tx, rx) = mpsc::channel();
            let _ = tx.send(r#"{"ok":true}"#.into());
            let _ = tx.send("[DONE]".into());
            Response {
                status: 200,
                body: Body::Events(rx.into()),
            }
        }
        ("POST", "/echo") => Response::json(200, &json!({ "len": r.body.len() })),
        ("POST", "/audio") => {
            let (tx, rx) = mpsc::channel();
            let _ = tx.send(b"ABCD".to_vec());
            let _ = tx.send(Vec::new());
            let _ = tx.send(b"EF".to_vec());
            Response {
                status: 200,
                body: Body::Stream {
                    content_type: "audio/pcm",
                    chunks: rx,
                },
            }
        }
        _ => Response::json(404, &json!({ "error": "not found" })),
    }
}

/// A server on a free loopback port.
fn server(cors: Option<&str>) -> TcpStream {
    let listener = tcp_bind().unwrap();
    let address = listener.local_addr().unwrap();
    let limits = Limits {
        max_body: 64,
        head_timeout: TCP_TIMEOUT,
        body_timeout: TCP_TIMEOUT,
        write_timeout: TCP_TIMEOUT,
        cors: cors.map(str::to_string),
        ..Limits::default()
    };
    std::thread::spawn(move || run(listener, limits, stub));
    tcp_connect(address).unwrap()
}

/// Sends `request`, then reads until the server closes.
fn exchange(request: &str) -> String {
    let mut stream = server(None);
    stream.write_all(request.as_bytes()).unwrap();
    let mut out = String::new();
    stream.read_to_string(&mut out).unwrap();
    out
}

#[test]
fn keep_alive_stream() {
    let body = r#"{"stream":true}"#;
    let request = format!(
        "GET /health HTTP/1.1\r\n\r\nPOST /stream HTTP/1.1\r\n\
         Connection: close\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    let out = exchange(&request);
    let (first, second) = out
        .split_once("HTTP/1.1 200 OK\r\n")
        .unwrap()
        .1
        .split_once("\r\n\r\n")
        .unwrap();
    assert!(first.contains("Content-Length: 15"));
    assert!(second.starts_with(r#"{"status":"ok"}HTTP/1.1 200 OK"#));
    assert!(second.contains("Transfer-Encoding: chunked"));
    assert!(second.ends_with("data: [DONE]\n\n\r\n0\r\n\r\n"));
    let audio = exchange("POST /audio HTTP/1.1\r\nConnection: close\r\nContent-Length: 0\r\n\r\n");
    assert!(audio.contains("Content-Type: audio/pcm\r\n"));
    assert!(audio.ends_with("\r\n\r\n4\r\nABCD\r\n2\r\nEF\r\n0\r\n\r\n"));
    for (raw, want) in [
        (&b""[..], ""),
        (b"f", "Zg=="),
        (b"fo", "Zm8="),
        (b"foobar", "Zm9vYmFy"),
    ] {
        assert_eq!(crate::base64(raw), want);
    }
    let big: Vec<u8> = (0..100).map(|i| (i * 37 + 13) as u8).collect();
    assert_eq!(crate::base64(&big).len(), 136);
    let any = crate::base64_decode_any;
    assert_eq!(any(" aGVs\n bG8= ").unwrap(), b"hello");
    assert!(any("ab=c").is_err() && any("abc").is_err());
    assert_eq!(any("-_8=").unwrap(), [0xfb, 0xff]);
    assert!(crate::base64_decode("-_8=").is_err());
    let big: Vec<u8> = (0..300_000usize).map(|i| (i * 31 + 7) as u8).collect();
    assert_eq!(crate::base64_decode(&crate::base64(&big)).unwrap(), big);
    assert_eq!(crate::decode_pct("a%20b%2Fc"), "a b/c");
}

#[test]
fn refused_requests() {
    let cases = [
        (
            "POST /echo HTTP/1.1\r\nContent-Length: 65\r\nExpect: 100-continue\r\n\r\n",
            "413",
        ),
        (
            "POST /echo HTTP/1.1\r\nTransfer-Encoding: gzip\r\n\r\n",
            "501",
        ),
        (
            "POST /echo HTTP/1.1\r\nTransfer-Encoding: chunked\r\nContent-Length: 4\r\n\r\n",
            "400",
        ),
        ("NOT A REQUEST\r\n\r\n", "400"),
    ];
    for (request, status) in cases {
        let out = exchange(request);
        assert!(out.starts_with(&format!("HTTP/1.1 {status} ")), "{out}");
    }
}

#[test]
fn chunked_request_body() {
    let part1 = r#"{"prompt":"#;
    let part2 = r#""hi"}"#;
    let first = format!(
        "POST /echo HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n\
         {:x};ext=1\r\n{part1}\r\n{:x}\r\n{part2}\r\n0\r\nX-End: 1\r\n\r\n",
        part1.len(),
        part2.len()
    );
    let second = "GET /health HTTP/1.1\r\nConnection: close\r\n\r\n";
    let out = exchange(&format!("{first}{second}"));
    assert!(out.starts_with("HTTP/1.1 200 OK"), "{out}");
    assert!(out.contains(r#""len":15"#), "{out}");
    assert_eq!(out.matches("HTTP/1.1 200 OK").count(), 2, "{out}");
    let too_big = format!(
        "POST /echo HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n\
         {:x}\r\n{}\r\n0\r\n\r\n",
        65,
        "a".repeat(65)
    );
    assert!(exchange(&too_big).starts_with("HTTP/1.1 413 "));
}

#[test]
fn cors_preflight() {
    let mut stream = server(Some("https://app.example"));
    let req = "OPTIONS /stream HTTP/1.1\r\n\r\nGET /health HTTP/1.1\r\nConnection: close\r\n\r\n";
    stream.write_all(req.as_bytes()).unwrap();
    let mut out = String::new();
    stream.read_to_string(&mut out).unwrap();
    assert!(out.starts_with("HTTP/1.1 204 No Content\r\n"), "{out}");
    assert!(out.contains("Access-Control-Allow-Origin: https://app.example\r\n"));
    assert!(out.contains("Vary: Origin\r\n"));
    assert!(out.contains("Access-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\n"));
    assert!(out.contains("HTTP/1.1 200 OK\r\n"));
}

#[test]
fn capped_refuses_extra() {
    let gate = Capped::new(2);
    assert!(gate.enter(None) && gate.enter(None));
    assert!(!gate.enter(None));
    gate.leave(None);
    assert!(gate.enter(None));
}

#[test]
fn large_body_reads() {
    let listener = tcp_bind().unwrap();
    let address = listener.local_addr().unwrap();
    let limits = Limits {
        max_body: 2 << 20,
        head_timeout: TCP_TIMEOUT,
        body_timeout: TCP_TIMEOUT,
        write_timeout: TCP_TIMEOUT,
        ..Limits::default()
    };
    std::thread::spawn(move || run(listener, limits, stub));
    let mut stream = tcp_connect(address).unwrap();
    let payload = vec![b'x'; 512 * 1024];
    let head = format!(
        "POST /echo HTTP/1.1\r\nContent-Length: {}\r\n\r\n",
        payload.len()
    );
    stream.write_all(head.as_bytes()).unwrap();
    stream.write_all(&payload).unwrap();
    stream
        .write_all(b"POST /echo HTTP/1.1\r\nConnection: close\r\nContent-Length: 2\r\n\r\nhi")
        .unwrap();
    let mut out = String::new();
    stream.read_to_string(&mut out).unwrap();
    assert!(out.contains(r#"{"len":524288}"#), "{out}");
    assert!(out.contains(r#"{"len":2}"#), "{out}");
}

#[test]
fn drain_waits() {
    let (l, drain) = (tcp_bind().unwrap(), Arc::new(Drain::default()));
    let addr = l.local_addr().unwrap();
    let lim = Limits {
        drain: drain.clone(),
        head_timeout: TCP_TIMEOUT,
        ..Limits::default()
    };
    let ((tx, rx), (go, wait)) = (mpsc::channel(), mpsc::channel());
    let (tx, wait) = (std::sync::Mutex::new(tx), std::sync::Mutex::new(wait));
    std::thread::spawn(move || {
        run(l, lim, move |r| {
            if r.path == "/slow" {
                let _ = tx.lock().unwrap().send(());
                let _ = wait.lock().unwrap().recv_timeout(TCP_TIMEOUT);
                return Response::json(200, &json!({"ok": true}));
            }
            stub(r)
        })
    });
    let ask = move |p| {
        let mut s = tcp_connect(addr).unwrap();
        s.write_all(
            format!(
                "GET {p} HTTP/1.1
Connection: close

"
            )
            .as_bytes(),
        )
        .unwrap();
        let mut o = String::new();
        s.read_to_string(&mut o).unwrap();
        o
    };
    assert!(ask("/health").starts_with("HTTP/1.1 200") && drain.idle());
    let slow = std::thread::spawn(move || ask("/slow"));
    rx.recv_timeout(TCP_TIMEOUT).unwrap();
    assert!(!drain.idle() && drain.close() && !drain.close());
    let (req0, srv0) = (crate::REQUESTS.get(), crate::SERVER.get());
    assert!(ask("/health").starts_with("HTTP/1.1 503"));
    assert!(crate::REQUESTS.get() > req0 && crate::SERVER.get() > srv0);
    let _ = go.send(());
    assert!(slow.join().unwrap().starts_with("HTTP/1.1 200") && drain.idle());
    #[cfg(unix)]
    {
        Drain::catch_stop();
        unsafe { libc::raise(libc::SIGTERM) };
        assert!(Drain::stopped());
    }
}

#[test]
fn events_drop_guard() {
    let (_tx, rx) = mpsc::channel();
    let dropped = Arc::new(std::sync::atomic::AtomicBool::new(false));
    struct Guard(Arc<std::sync::atomic::AtomicBool>);
    impl Drop for Guard {
        fn drop(&mut self) {
            self.0.store(true, std::sync::atomic::Ordering::SeqCst);
        }
    }
    let ev = crate::Events::guarded(rx, Guard(dropped.clone()));
    assert!(!dropped.load(std::sync::atomic::Ordering::SeqCst));
    drop(ev);
    assert!(dropped.load(std::sync::atomic::Ordering::SeqCst));
}

#[test]
fn http_metrics() {
    let mk = |m: &str, p: &str| Request {
        method: m.into(),
        path: p.into(),
        ..Request::default()
    };
    for p in [
        "/health",
        "/v1/health",
        "/v1/health/ready",
        "/ping",
        "/metrics",
        "/version",
    ] {
        assert!(crate::is_probe(&mk("GET", p)));
    }
    assert!(crate::is_probe(&mk("OPTIONS", "/echo")) && !crate::is_probe(&mk("POST", "/echo")));
    let (ttfb0, dur0) = (crate::TTFB.count(), crate::DURATION.count());
    let _ = exchange("POST /echo HTTP/1.1\r\nConnection: close\r\nContent-Length: 2\r\n\r\nhi");
    let _ = exchange("POST /stream HTTP/1.1\r\nConnection: close\r\nContent-Length: 0\r\n\r\n");
    let _ = exchange("POST /audio HTTP/1.1\r\nConnection: close\r\nContent-Length: 0\r\n\r\n");
    assert!(crate::TTFB.count() >= ttfb0 + 3 && crate::DURATION.count() >= dur0 + 3);
    let (l, drain, ab0) = (
        tcp_bind().unwrap(),
        Arc::new(Drain::default()),
        crate::ABORTED.get(),
    );
    let (addr, (hit_tx, hit_rx), (w_tx, w_rx)) =
        (l.local_addr().unwrap(), mpsc::channel(), mpsc::channel());
    let lim = Limits {
        drain: drain.clone(),
        head_timeout: TCP_TIMEOUT,
        keep_alive: std::time::Duration::from_secs(60),
        ..Limits::default()
    };
    let (hit, w_tx) = (std::sync::Mutex::new(hit_tx), std::sync::Mutex::new(w_tx));
    std::thread::spawn(move || {
        run(l, lim, move |r| {
            let cancel = r.peer.cancel();
            let _ = hit.lock().unwrap().send(cancel.clone());
            if r.path == "/whole" {
                while !r.peer.disconnected() {
                    std::thread::yield_now();
                }
                let _ = w_tx.lock().unwrap().send(cancel.is_set());
                return Response::json(200, &json!({}));
            }
            let (_keep, rx) = mpsc::channel::<String>();
            Response {
                status: 200,
                body: Body::Events(crate::Events::guarded(rx, _keep)),
            }
        })
    });
    let mut s = tcp_connect(addr).unwrap();
    s.write_all(b"GET /drop HTTP/1.1\r\nConnection: close\r\n\r\n")
        .unwrap();
    let mut buf = [0u8; 64];
    assert!(s.read(&mut buf).unwrap() > 0);
    let c_sse = hit_rx.recv_timeout(TCP_TIMEOUT).unwrap();
    assert!(!c_sse.is_set());
    drop(s);
    while !drain.idle() {
        std::thread::yield_now();
    }
    assert!(crate::ABORTED.get() > ab0 && c_sse.is_set());
    let mut w = tcp_connect(addr).unwrap();
    w.write_all(b"POST /whole HTTP/1.1\r\nContent-Length: 0\r\n\r\n")
        .unwrap();
    let c_whole = hit_rx.recv_timeout(TCP_TIMEOUT).unwrap();
    drop(w);
    assert!(w_rx.recv_timeout(TCP_TIMEOUT).unwrap() && c_whole.is_set());
}
