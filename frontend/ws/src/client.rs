//! Blocking WebSocket client upgrade over TCP.

use crate::WebSocket;
use crate::handshake::accept_key;
use std::hash::{BuildHasher, RandomState};
use std::io::{self, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::time::Duration;
use tessera_http::base64;

const MAX_HEAD: usize = 16 << 10;

fn io_error(msg: impl Into<String>) -> io::Error {
    io::Error::other(msg.into())
}

fn head_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n").map(|i| i + 4)
}

/// Connects and upgrades to `target`. Reads block with no timeout.
pub fn connect(
    host_port: &str,
    target: &str,
    (protocol, bearer): (&str, Option<&str>),
    timeout: Duration,
    max_msg: usize,
) -> io::Result<WebSocket> {
    if bearer.is_some_and(|t| t.contains(['\r', '\n'])) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "bearer token contains a line break",
        ));
    }
    let addr = host_port
        .to_socket_addrs()?
        .next()
        .ok_or_else(|| io_error(format!("no address for {host_port}")))?;
    let mut stream = TcpStream::connect_timeout(&addr, timeout)?;
    stream.set_nodelay(true)?;
    stream.set_read_timeout(Some(timeout))?;
    let mut raw = [0u8; 16];
    for half in raw.chunks_mut(8) {
        half.copy_from_slice(&RandomState::new().hash_one(0u8).to_le_bytes());
    }
    let key = base64(&raw);
    let auth = bearer.map_or_else(String::new, |t| format!("Authorization: Bearer {t}\r\n"));
    write!(
        stream,
        "GET {target} HTTP/1.1\r\nHost: {host_port}\r\nUpgrade: websocket\r\n\
         Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\n\
         Sec-WebSocket-Version: 13\r\nSec-WebSocket-Protocol: {protocol}\r\n{auth}\r\n"
    )?;
    let mut buf = Vec::new();
    let mut chunk = [0u8; 1024];
    let end = loop {
        if let Some(end) = head_end(&buf) {
            break end;
        }
        if buf.len() > MAX_HEAD {
            return Err(io_error("upgrade response head too large"));
        }
        let n = stream.read(&mut chunk)?;
        if n == 0 {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        buf.extend_from_slice(&chunk[..n]);
    };
    let head = String::from_utf8_lossy(&buf[..end]).into_owned();
    let mut lines = head.lines();
    let status = lines.next().unwrap_or_default();
    if status.split_whitespace().nth(1) != Some("101") {
        let body = String::from_utf8_lossy(&buf[end..]);
        return Err(io_error(format!("upgrade refused: {status} {body}")));
    }
    let want = accept_key(&key);
    let accepted = lines.any(|line| {
        line.split_once(':').is_some_and(|(name, value)| {
            name.eq_ignore_ascii_case("sec-websocket-accept") && value.trim() == want
        })
    });
    if !accepted {
        return Err(io_error("upgrade response has a bad Sec-WebSocket-Accept"));
    }
    stream.set_read_timeout(None)?;
    WebSocket::client(stream, buf.split_off(end), max_msg)
}
