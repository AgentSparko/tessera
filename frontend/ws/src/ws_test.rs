use crate::handshake::{accept, accept_key};
use crate::header::{FragmentState, parse_header, valid_close_code};
use crate::utf8::Utf8Validator;
use crate::{Message, WebSocket};
use std::io::{Read, Write};
use std::net::TcpStream;
use tessera_http::{Body, Limits, Response, run};
use tessera_testkit::{TCP_TIMEOUT, tcp_bind, tcp_connect};

fn send_masked(s: &mut TcpStream, op: u8, body: &[u8], mask: [u8; 4]) {
    let mut f = vec![0x80 | op, 0x80 | body.len() as u8];
    f.extend_from_slice(&mask);
    f.extend(body.iter().enumerate().map(|(i, b)| b ^ mask[i & 3]));
    s.write_all(&f).unwrap();
}

fn read_frame(s: &mut TcpStream) -> (u8, Vec<u8>) {
    let mut h = [0u8; 2];
    s.read_exact(&mut h).unwrap();
    let len = match h[1] & 0x7F {
        126 => {
            let mut b = [0u8; 2];
            s.read_exact(&mut b).unwrap();
            u16::from_be_bytes(b) as usize
        }
        n => n as usize,
    };
    let mut data = vec![0u8; len];
    s.read_exact(&mut data).unwrap();
    (h[0] & 0x0F, data)
}

#[test]
fn utf8_and_headers() {
    assert_eq!(
        accept_key("dGhlIHNhbXBsZSBub25jZQ=="),
        "s3pPLMBiTxaQ9kYGzzhZRbK+xOo="
    );
    let mut v = Utf8Validator::new();
    assert!(v.accept(false, &[0xE3, 0x81]).is_ok() && v.accept(true, &[0x82]).is_ok());
    for bad in [
        &[0x80u8][..],
        &[0xC0, 0x80],
        &[0xE0, 0x80, 0x80],
        &[0xF0, 0x80, 0x80, 0x80],
        &[0xED, 0xA0, 0x80],
        &[0xF8, 0x87, 0xBF, 0xBF, 0xBF],
        &[0xC2],
    ] {
        assert!(Utf8Validator::new().accept(true, bad).is_err(), "{bad:x?}");
    }
    let mut mid = Utf8Validator::new();
    assert!(mid.accept(false, &[0xCE, 0xBA, 0xED]).is_ok() && mid.accept(false, &[0xA0]).is_err());

    assert!(valid_close_code(1000) && valid_close_code(3000) && valid_close_code(4999));
    for c in [999, 1004, 1005, 1006, 1015, 2999, 5000] {
        assert!(!valid_close_code(c));
    }
    let mut frag = FragmentState::None;
    assert!(parse_header(&[0x91, 0x80, 0, 0, 0, 0], true, &mut frag).is_err());
    assert!(parse_header(&[0x81, 0x00], true, &mut frag).is_err());
    assert!(parse_header(&[0x09, 0x80, 0, 0, 0, 0], true, &mut frag).is_err());
    assert!(parse_header(&[0x88, 0x81, 0, 0, 0, 0], true, &mut frag).is_err());
    assert!(parse_header(&[0x80, 0x80, 0, 0, 0, 0], true, &mut frag).is_err());
    assert!(parse_header(&[0x88, 0xFE, 0, 2, 0, 0, 0, 0], true, &mut frag).is_err());
    assert!(parse_header(&[0x81, 0xFE, 0, 10, 0, 0, 0, 0], true, &mut frag).is_err());
    let listener = tcp_bind().unwrap();
    let addr = listener.local_addr().unwrap();
    let mut c = tcp_connect(addr).unwrap();
    let (srv, _) = listener.accept().unwrap();
    let mut ws = WebSocket::server(srv, Vec::new(), 1024).unwrap();
    ws.set_read_timeout(Some(std::time::Duration::from_millis(20)))
        .unwrap();
    let mask = [1, 2, 3, 4];
    let body = b"hello world";
    let mut raw = vec![0x81, 0x80 | body.len() as u8];
    raw.extend_from_slice(&mask);
    raw.extend(body.iter().enumerate().map(|(i, b)| b ^ mask[i & 3]));
    c.write_all(&raw[..9]).unwrap();
    let err = ws.recv().unwrap_err();
    assert!(matches!(
        err.kind(),
        std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
    ));
    c.write_all(&raw[9..]).unwrap();
    assert_eq!(
        ws.recv().unwrap(),
        Some(Message::Text("hello world".into()))
    );
}

#[test]
fn server_socket_roundtrip() {
    let listener = tcp_bind().unwrap();
    let addr = listener.local_addr().unwrap();
    let limits = Limits {
        head_timeout: TCP_TIMEOUT,
        write_timeout: TCP_TIMEOUT,
        ..Limits::default()
    };
    std::thread::spawn(move || {
        run(listener, limits, |req| {
            assert_eq!(req.query_param("intent").as_deref(), Some("transcription"));
            let headers = accept(req, &["realtime"]).unwrap();
            Response {
                status: 101,
                body: Body::Upgrade {
                    headers,
                    run: Box::new(|stream, buf| {
                        let mut ws = WebSocket::server(stream, buf, 1 << 20).unwrap();
                        let _ = ws.set_read_timeout(Some(TCP_TIMEOUT));
                        let tx = ws.sender();
                        while let Ok(Some(msg)) = ws.recv() {
                            match msg {
                                Message::Text(t) => _ = tx.send_text(&format!("echo:{t}")),
                                Message::Binary(b) => _ = tx.send_text(&format!("bin:{}", b.len())),
                                Message::Close(_) => {
                                    let _ = ws.close(1000, "bye");
                                    break;
                                }
                            }
                        }
                    }),
                },
            }
        })
    });
    let mut s = tcp_connect(addr).unwrap();
    let mut req = b"GET /v1/realtime?intent=transcription HTTP/1.1\r\n\
        Upgrade: websocket\r\nConnection: keep-alive, Upgrade\r\n\
        Sec-WebSocket-Version: 13\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\
        Sec-WebSocket-Protocol: realtime, openai-beta.realtime-v1\r\n\r\n"
        .to_vec();
    let mask = [0x12, 0x34, 0x56, 0x78];
    let mut f1 = vec![0x01, 0x80 | 3];
    f1.extend_from_slice(&mask);
    f1.extend(b"hel".iter().enumerate().map(|(i, b)| b ^ mask[i & 3]));
    req.extend_from_slice(&f1);
    s.write_all(&req).unwrap();

    let mut head = Vec::new();
    while !head.windows(4).any(|w| w == b"\r\n\r\n") {
        let mut b = [0u8; 1];
        s.read_exact(&mut b).unwrap();
        head.push(b[0]);
    }
    let hs = String::from_utf8(head).unwrap();
    assert!(hs.starts_with("HTTP/1.1 101 ") && hs.contains("Sec-WebSocket-Protocol: realtime\r\n"));
    send_masked(&mut s, 0x9, b"p", mask);
    send_masked(&mut s, 0x0, b"lo", mask);
    send_masked(&mut s, 0x2, b"\x01\x02", mask);
    send_masked(&mut s, 0x8, &1000u16.to_be_bytes(), mask);
    assert_eq!(read_frame(&mut s), (0xA, b"p".to_vec()));
    assert_eq!(read_frame(&mut s), (0x1, b"echo:hello".to_vec()));
    assert_eq!(read_frame(&mut s), (0x1, b"bin:2".to_vec()));
    assert_eq!(read_frame(&mut s).0, 0x8);
}
