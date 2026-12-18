//! HTTP/1.1 on std threads: one thread per connection.

mod base64;
pub mod client;
#[cfg(test)]
mod client_test;
pub mod form;
#[cfg(test)]
mod lib_test;
mod peer;

pub use base64::{base64_decode_any, decode as base64_decode, encode as base64};
pub use peer::Peer;
use peer::{DISCONNECT_POLL, peer_closed};

/// Decodes `%XX` escapes in a URL path segment.
pub fn decode_pct(raw: &str) -> String {
    String::from_utf8(pct_bytes(raw, false)).unwrap_or_else(|_| raw.to_string())
}

/// Decodes `%XX` escapes. `plus` maps a bare `+` to space.
pub fn pct_bytes(raw: &str, plus: bool) -> Vec<u8> {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 3])
            && let Ok(b) = u8::from_str_radix(hex, 16)
        {
            out.push(b);
            i += 3;
            continue;
        }
        if plus && bytes[i] == b'+' {
            out.push(b' ');
        } else {
            out.push(bytes[i]);
        }
        i += 1;
    }
    out
}

use std::io::{self, ErrorKind, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::time::{Duration, Instant};

tessera_engine::metric_registry!(HTTP = "http");
tessera_engine::metric!(OPEN in HTTP = Gauge "tessera:http_connections_open", "Connections open now.");
tessera_engine::metric!(REFUSED in HTTP = Counter "tessera:http_refused_total", "Connections refused past the limit.");
tessera_engine::metric!(REQUESTS in HTTP = Counter "tessera:http_requests_total", "Requests read and routed.");
tessera_engine::metric!(MALFORMED in HTTP = Counter "tessera:http_malformed_total", "Requests refused before routing.");
tessera_engine::metric!(CLIENT in HTTP = Counter "tessera:http_client_errors_total", "Responses with a 4xx status.");
tessera_engine::metric!(SERVER in HTTP = Counter "tessera:http_server_errors_total", "Responses with a 5xx status.");
tessera_engine::metric!(ABORTED in HTTP = Counter "tessera:http_aborted_total", "Responses aborted during write or stream.");
tessera_engine::metric!(
    TTFB = "tessera:http_ttfb_seconds",
    "Seconds from request read to first response payload written.",
    1_000_000,
    [
        5_000, 10_000, 25_000, 50_000, 100_000, 250_000, 500_000, 1_000_000, 2_500_000, 5_000_000,
        10_000_000, 30_000_000
    ]
);
tessera_engine::metric!(
    DURATION = "tessera:http_request_duration_seconds",
    "Seconds from request read to response completion.",
    1_000_000,
    [
        10_000,
        50_000,
        100_000,
        250_000,
        500_000,
        1_000_000,
        2_500_000,
        5_000_000,
        10_000_000,
        30_000_000,
        60_000_000,
        120_000_000,
        300_000_000
    ]
);

fn observe_us(hist: &tessera_engine::metrics::Histogram, elapsed: Duration) {
    hist.observe(u64::try_from(elapsed.as_micros()).unwrap_or(u64::MAX));
}

fn is_probe(request: &Request) -> bool {
    request.method == "OPTIONS"
        || matches!(
            request.path.as_str(),
            "/health" | "/v1/health" | "/v1/health/ready" | "/ping" | "/metrics" | "/version"
        )
}

/// A request, in the routes' form.
#[derive(Default)]
pub struct Request {
    pub method: String,
    pub path: String,
    pub query: String,
    /// Header names in lower case, and values.
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
    /// Client disconnect tracker for this request.
    pub peer: Peer,
}

impl Request {
    /// The value of header `name`, given in lower case.
    pub fn header(&self, name: &str) -> Option<&str> {
        let mut found = self.headers.iter().filter(|(n, _)| n == name);
        found.next().map(|(_, v)| v.as_str())
    }

    /// Decoded value of query parameter `name`, if present.
    pub fn query_param(&self, name: &str) -> Option<String> {
        for pair in self.query.split('&').filter(|p| !p.is_empty()) {
            let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
            if decode_pct(k) == name {
                return Some(decode_pct(&v.replace('+', " ")));
            }
        }
        None
    }
}

/// Server-sent event stream with an optional drop guard.
pub struct Events {
    rx: Receiver<String>,
    _guard: Option<Box<dyn std::any::Any + Send>>,
}

impl Events {
    /// Wraps `rx` with a stream drop guard.
    pub fn guarded(rx: Receiver<String>, guard: impl std::any::Any + Send) -> Self {
        Self {
            rx,
            _guard: Some(Box::new(guard)),
        }
    }
}

impl From<Receiver<String>> for Events {
    fn from(rx: Receiver<String>) -> Self {
        Self { rx, _guard: None }
    }
}

impl std::ops::Deref for Events {
    type Target = Receiver<String>;
    fn deref(&self) -> &Self::Target {
        &self.rx
    }
}

pub enum Body {
    Full {
        content_type: &'static str,
        bytes: Vec<u8>,
    },
    /// One `data:` line per item, until the sender drops.
    Events(Events),
    /// Raw binary chunks written with chunked transfer encoding.
    Stream {
        content_type: &'static str,
        chunks: Receiver<Vec<u8>>,
    },
    /// Upgrades the TCP connection with HTTP 101 response headers.
    Upgrade {
        headers: Vec<(String, String)>,
        run: Box<dyn FnOnce(TcpStream, Vec<u8>) + Send>,
    },
}

pub struct Response {
    pub status: u16,
    pub body: Body,
}

impl Response {
    pub fn json(status: u16, value: &serde_json::Value) -> Response {
        let bytes = value.to_string().into_bytes();
        let content_type = "application/json";
        Response {
            status,
            body: Body::Full {
                content_type,
                bytes,
            },
        }
    }
}

/// Chooses the connections to serve. Threads share one gate.
pub trait Gate: Send + Sync {
    /// Whether to serve `peer`. A yes counts it open.
    fn enter(&self, peer: Option<SocketAddr>) -> bool;
    /// A served connection from `peer` ended.
    fn leave(&self, peer: Option<SocketAddr>);
}

/// Serves at most `max` connections at once.
pub struct Capped {
    max: usize,
    open: AtomicUsize,
}

impl Capped {
    pub fn new(max: usize) -> Self {
        Self {
            max,
            open: AtomicUsize::new(0),
        }
    }
}

impl Gate for Capped {
    fn enter(&self, _peer: Option<SocketAddr>) -> bool {
        let entered = self.open.fetch_add(1, Ordering::Relaxed) < self.max;
        if !entered {
            self.open.fetch_sub(1, Ordering::Relaxed);
        }
        entered
    }

    fn leave(&self, _peer: Option<SocketAddr>) {
        self.open.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Set by the first SIGTERM or SIGINT.
static STOP: AtomicBool = AtomicBool::new(false);

#[cfg(unix)]
extern "C" fn on_stop(_: libc::c_int) {
    STOP.store(true, Ordering::Release);
}

/// Refuses requests once closed, and counts the ones being answered.
#[derive(Default)]
pub struct Drain {
    closed: AtomicBool,
    busy: AtomicUsize,
}

impl Drain {
    /// Catches one SIGTERM and one SIGINT. A second one kills.
    #[cfg(unix)]
    pub fn catch_stop() {
        let mut action: libc::sigaction = unsafe { std::mem::zeroed() };
        action.sa_sigaction = on_stop as extern "C" fn(libc::c_int) as libc::sighandler_t;
        action.sa_flags = libc::SA_RESETHAND | libc::SA_RESTART;
        for signal in [libc::SIGTERM, libc::SIGINT] {
            unsafe { libc::sigaction(signal, &action, std::ptr::null_mut()) };
        }
    }

    /// Catches Ctrl-C, Ctrl-Break and console close. A second kills.
    #[cfg(windows)]
    pub fn catch_stop() {
        unsafe extern "system" {
            fn SetConsoleCtrlHandler(
                handler: Option<extern "system" fn(u32) -> i32>,
                add: i32,
            ) -> i32;
        }
        extern "system" fn handler(kind: u32) -> i32 {
            // CTRL_C_EVENT, CTRL_BREAK_EVENT, CTRL_CLOSE_EVENT.
            if kind > 2 || STOP.swap(true, Ordering::AcqRel) {
                return 0;
            }
            1
        }
        // SAFETY: `handler` is `extern "system"` and never freed.
        unsafe { SetConsoleCtrlHandler(Some(handler), 1) };
    }

    /// Whether a SIGTERM or SIGINT has arrived.
    pub fn stopped() -> bool {
        STOP.load(Ordering::Acquire)
    }

    /// Refuses new requests from now on. True the first time.
    pub fn close(&self) -> bool {
        !self.closed.swap(true, Ordering::SeqCst)
    }

    /// Whether no request is being answered.
    pub fn idle(&self) -> bool {
        self.busy.load(Ordering::SeqCst) == 0
    }

    /// Drains requests on SIGTERM/SIGINT, then closes GPU queues.
    pub fn wait_stop(
        &self,
        tick: Duration,
        failed: &Receiver<String>,
        running: impl Fn() -> bool,
        ready: impl Fn() -> bool,
        close_gpu: impl FnOnce() -> Result<(), String>,
    ) -> Option<Result<(), String>> {
        while running() {
            if Self::stopped() {
                if self.close() {
                    eprintln!("stop: refusing new requests, waiting for open ones and loads");
                }
                if self.idle() && ready() {
                    eprintln!("stop: closing the GPU queues");
                    let started = Instant::now();
                    let closed = close_gpu();
                    eprintln!("stop: closed in {:.3} s", started.elapsed().as_secs_f64());
                    return Some(closed);
                }
            }
            match failed.recv_timeout(tick) {
                Ok(e) => return Some(Err(e)),
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => std::thread::sleep(tick),
            }
        }
        None
    }

    /// Counts one request until the guard drops. `None` once closed.
    fn enter(self: &Arc<Self>) -> Option<Busy> {
        self.busy.fetch_add(1, Ordering::SeqCst);
        let busy = Busy(self.clone());
        (!self.closed.load(Ordering::SeqCst)).then_some(busy)
    }
}

/// One request being answered.
struct Busy(Arc<Drain>);

impl Drop for Busy {
    fn drop(&mut self) {
        self.0.busy.fetch_sub(1, Ordering::SeqCst);
    }
}

pub struct Limits {
    /// Chooses the connections to serve.
    pub gate: Arc<dyn Gate>,
    /// Stops requests for a shutdown.
    pub drain: Arc<Drain>,
    pub max_body: usize,
    pub max_head: usize,
    /// Time to read one request head, or to wait idle.
    pub head_timeout: Duration,
    pub body_timeout: Duration,
    pub write_timeout: Duration,
    /// Time between `: keep-alive` lines in a quiet stream.
    pub keep_alive: Duration,
    /// Optional `Access-Control-Allow-Origin` header value.
    pub cors: Option<String>,
}

impl Default for Limits {
    fn default() -> Limits {
        Limits {
            gate: Arc::new(Capped::new(64)),
            drain: Arc::default(),
            max_body: 32 << 20,
            max_head: 64 << 10,
            head_timeout: Duration::from_secs(60),
            body_timeout: Duration::from_secs(60),
            write_timeout: Duration::from_secs(60),
            keep_alive: Duration::from_secs(5),
            cors: None,
        }
    }
}

/// A transport failure that ends the connection.
enum Fail {
    /// Answer with this status, then close.
    Status(u16),
    /// Close without an answer.
    Gone,
}

impl From<io::Error> for Fail {
    fn from(e: io::Error) -> Fail {
        match e.kind() {
            ErrorKind::WouldBlock | ErrorKind::TimedOut => Fail::Status(408),
            _ => Fail::Gone,
        }
    }
}

fn reason(status: u16) -> &'static str {
    match status {
        100 => "Continue",
        101 => "Switching Protocols",
        200 => "OK",
        204 => "No Content",
        400 => "Bad Request",
        401 => "Unauthorized",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        413 => "Content Too Large",
        426 => "Upgrade Required",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        501 => "Not Implemented",
        503 => "Service Unavailable",
        _ => "",
    }
}

/// Tells the gate when its connection ends.
struct Held(Arc<dyn Gate>, Option<SocketAddr>);

impl Drop for Held {
    fn drop(&mut self) {
        self.0.leave(self.1);
        OPEN.sub(1);
    }
}

/// Accepts connections until the listener fails.
pub fn run<F>(listener: TcpListener, limits: Limits, route: F)
where
    F: Fn(&Request) -> Response + Send + Sync + 'static,
{
    let limits = Arc::new(limits);
    let route = Arc::new(route);
    for stream in listener.incoming() {
        let mut stream = match stream {
            Ok(stream) => stream,
            Err(e) => {
                eprintln!("tessera-serve: accept: {e}");
                // Too many open files: give the others time to close.
                std::thread::sleep(Duration::from_millis(10));
                continue;
            }
        };
        let peer = stream.peer_addr().ok();
        if !limits.gate.enter(peer) {
            REFUSED.add(1);
            let _ = stream.set_write_timeout(Some(limits.write_timeout));
            let _ = head(
                &mut stream,
                503,
                "text/plain",
                Some(0),
                true,
                limits.cors.as_deref(),
            );
            continue;
        }
        let held = Held(limits.gate.clone(), peer);
        OPEN.add(1);
        let (limits, route) = (limits.clone(), route.clone());
        std::thread::spawn(move || {
            let _held = held;
            connection(stream, &limits, &*route);
        });
    }
}

fn connection(mut stream: TcpStream, limits: &Limits, route: &dyn Fn(&Request) -> Response) {
    let _ = stream.set_write_timeout(Some(limits.write_timeout));
    let _ = stream.set_nodelay(true);
    let mut buffer = Vec::new();
    loop {
        let (mut request, close) = match read(&mut stream, &mut buffer, limits) {
            Ok(Some(read)) => read,
            Ok(None) | Err(Fail::Gone) => return,
            Err(Fail::Status(status)) => {
                MALFORMED.add(1);
                let _ = head(
                    &mut stream,
                    status,
                    "text/plain",
                    Some(0),
                    true,
                    limits.cors.as_deref(),
                );
                return;
            }
        };
        if request.method == "OPTIONS"
            && let Some(origin) = limits.cors.as_deref()
        {
            REQUESTS.add(1);
            if preflight(&mut stream, origin, close).is_err() || close {
                return;
            }
            continue;
        }
        let Some(_busy) = limits.drain.enter() else {
            REQUESTS.add(1);
            SERVER.add(1);
            let _ = head(
                &mut stream,
                503,
                "text/plain",
                Some(0),
                true,
                limits.cors.as_deref(),
            );
            return;
        };
        let started = (!is_probe(&request)).then(Instant::now);
        request.peer.stream = stream.try_clone().ok();
        let cancel = request.peer.cancel();
        let response = route(&request);
        drop(request);
        if cancel.is_set() {
            ABORTED.add(1);
            return;
        }
        REQUESTS.add(1);
        match response.status {
            400..=499 => CLIENT.add(1),
            500..=599 => SERVER.add(1),
            _ => {}
        }
        if let Body::Upgrade { headers, run } = response.body {
            if write_upgrade(&mut stream, &headers).is_ok() {
                let _ = stream.set_read_timeout(None);
                run(stream, std::mem::take(&mut buffer));
            }
            return;
        }
        if answer(&mut stream, response, close, limits, started).is_err() {
            cancel.set();
            ABORTED.add(1);
            return;
        }
        if let Some(t) = started {
            observe_us(&DURATION, t.elapsed());
        }
        if close {
            return;
        }
    }
}

/// Reads `dst` completely from `stream` before `deadline`.
fn read_into(stream: &mut TcpStream, mut dst: &mut [u8], deadline: Instant) -> Result<(), Fail> {
    while !dst.is_empty() {
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(io::Error::from(ErrorKind::TimedOut).into());
        }
        stream.set_read_timeout(Some(left))?;
        let n = stream.read(dst)?;
        if n == 0 {
            return Err(Fail::Gone);
        }
        dst = &mut dst[n..];
    }
    Ok(())
}

/// Reads `length` body bytes from `buffer` and `stream` directly.
fn read_body(
    stream: &mut TcpStream,
    buffer: &mut Vec<u8>,
    length: usize,
    deadline: Instant,
) -> Result<Vec<u8>, Fail> {
    if length == 0 {
        return Ok(Vec::new());
    }
    if buffer.len() >= length {
        if buffer.len() == length {
            return Ok(std::mem::take(buffer));
        }
        return Ok(buffer.drain(..length).collect());
    }
    let mut body = vec![0u8; length];
    let have = buffer.len();
    body[..have].copy_from_slice(buffer);
    buffer.clear();
    read_into(stream, &mut body[have..], deadline)?;
    Ok(body)
}

/// Reads until `deadline`. `Ok(0)`: the peer closed.
fn fill(stream: &mut TcpStream, buffer: &mut Vec<u8>, deadline: Instant) -> io::Result<usize> {
    let left = deadline.saturating_duration_since(Instant::now());
    if left.is_zero() {
        return Err(ErrorKind::TimedOut.into());
    }
    stream.set_read_timeout(Some(left))?;
    let mut chunk = [0u8; 8192];
    let n = stream.read(&mut chunk)?;
    buffer.extend_from_slice(&chunk[..n]);
    Ok(n)
}

/// The next request, and whether to close after it.
fn read(
    stream: &mut TcpStream,
    buffer: &mut Vec<u8>,
    limits: &Limits,
) -> Result<Option<(Request, bool)>, Fail> {
    let deadline = Instant::now() + limits.head_timeout;
    loop {
        let mut headers = [httparse::EMPTY_HEADER; 64];
        let mut parsed = httparse::Request::new(&mut headers);
        let used = match parsed.parse(buffer) {
            Ok(httparse::Status::Complete(used)) => used,
            Ok(httparse::Status::Partial) if buffer.len() >= limits.max_head => {
                return Err(Fail::Status(431));
            }
            Ok(httparse::Status::Partial) => {
                let idle = buffer.is_empty();
                match fill(stream, buffer, deadline) {
                    Ok(0) if idle => return Ok(None),
                    Ok(0) => return Err(Fail::Gone),
                    Ok(_) => continue,
                    // An idle keep-alive connection timed out.
                    Err(_) if idle => return Ok(None),
                    Err(e) => return Err(e.into()),
                }
            }
            Err(_) => return Err(Fail::Status(400)),
        };
        let mut close = parsed.version != Some(1);
        let mut length: Option<usize> = None;
        let mut chunked = false;
        let mut expect = false;
        let mut headers = Vec::with_capacity(parsed.headers.len());
        for header in parsed.headers.iter() {
            let value = std::str::from_utf8(header.value).map_err(|_| Fail::Status(400))?;
            let value = value.trim();
            let name = header.name;
            headers.push((name.to_ascii_lowercase(), value.to_string()));
            if name.eq_ignore_ascii_case("transfer-encoding") {
                if !value.eq_ignore_ascii_case("chunked") || chunked {
                    return Err(Fail::Status(501));
                }
                chunked = true;
            } else if name.eq_ignore_ascii_case("content-length") {
                let n: usize = value.parse().map_err(|_| Fail::Status(400))?;
                if length.is_some_and(|m| m != n) {
                    return Err(Fail::Status(400));
                }
                length = Some(n);
            } else if name.eq_ignore_ascii_case("connection") {
                if value.eq_ignore_ascii_case("close") {
                    close = true;
                } else if value.eq_ignore_ascii_case("keep-alive") {
                    close = false;
                }
            } else if name.eq_ignore_ascii_case("expect") {
                expect = value.eq_ignore_ascii_case("100-continue");
            }
        }
        if chunked && length.is_some() {
            return Err(Fail::Status(400));
        }
        let length = length.unwrap_or(0);
        if length > limits.max_body {
            return Err(Fail::Status(413));
        }
        let target = parsed.path.unwrap_or("/");
        let (path, query) = target.split_once('?').unwrap_or((target, ""));
        let mut request = Request {
            method: parsed.method.unwrap_or("").to_string(),
            path: path.to_string(),
            query: query.to_string(),
            headers,
            body: Vec::new(),
            peer: Peer::default(),
        };
        buffer.drain(..used);
        if expect && (chunked || length > buffer.len()) {
            head(stream, 100, "", None, false, None)?;
        }
        let deadline = Instant::now() + limits.body_timeout;
        request.body = match chunked {
            true => read_chunked(stream, buffer, limits, deadline)?,
            false => read_body(stream, buffer, length, deadline)?,
        };
        return Ok(Some((request, close)));
    }
}

/// Reads one CRLF-terminated line from `buffer`, filling as needed.
fn read_line(
    stream: &mut TcpStream,
    buffer: &mut Vec<u8>,
    max: usize,
    deadline: Instant,
) -> Result<Vec<u8>, Fail> {
    loop {
        if let Some(at) = buffer.windows(2).position(|w| w == b"\r\n") {
            let line = buffer[..at].to_vec();
            buffer.drain(..at + 2);
            return Ok(line);
        }
        if buffer.len() >= max {
            return Err(Fail::Status(400));
        }
        if fill(stream, buffer, deadline)? == 0 {
            return Err(Fail::Gone);
        }
    }
}

/// Decodes an HTTP/1.1 chunked body up to `limits.max_body`.
fn read_chunked(
    stream: &mut TcpStream,
    buffer: &mut Vec<u8>,
    limits: &Limits,
    deadline: Instant,
) -> Result<Vec<u8>, Fail> {
    let mut body = Vec::new();
    loop {
        let line = read_line(stream, buffer, limits.max_head, deadline)?;
        let line = std::str::from_utf8(&line).map_err(|_| Fail::Status(400))?;
        let hex = line.split(';').next().unwrap_or("").trim();
        let size = usize::from_str_radix(hex, 16).map_err(|_| Fail::Status(400))?;
        if size == 0 {
            let mut trailer_bytes = 0usize;
            loop {
                let line = read_line(stream, buffer, limits.max_head, deadline)?;
                if line.is_empty() {
                    return Ok(body);
                }
                trailer_bytes = trailer_bytes.saturating_add(line.len() + 2);
                if trailer_bytes > limits.max_head {
                    return Err(Fail::Status(431));
                }
            }
        }
        let next = body.len().checked_add(size).ok_or(Fail::Status(413))?;
        if next > limits.max_body {
            return Err(Fail::Status(413));
        }
        let start = body.len();
        body.resize(next, 0);
        let take = buffer.len().min(size);
        body[start..start + take].copy_from_slice(&buffer[..take]);
        buffer.drain(..take);
        if take < size {
            read_into(stream, &mut body[start + take..], deadline)?;
        }
        while buffer.len() < 2 {
            if fill(stream, buffer, deadline)? == 0 {
                return Err(Fail::Gone);
            }
        }
        if &buffer[..2] != b"\r\n" {
            return Err(Fail::Status(400));
        }
        buffer.drain(..2);
    }
}

/// Writes HTTP 101 Switching Protocols and upgrade headers.
fn write_upgrade(stream: &mut TcpStream, headers: &[(String, String)]) -> io::Result<()> {
    let mut out = String::from("HTTP/1.1 101 Switching Protocols\r\n");
    for (name, value) in headers {
        out += &format!("{name}: {value}\r\n");
    }
    out += "\r\n";
    stream.write_all(out.as_bytes())?;
    stream.flush()
}

/// Appends CORS origin headers for `origin`.
fn write_cors(out: &mut String, origin: &str) {
    *out += &format!("Access-Control-Allow-Origin: {origin}\r\n");
    if origin != "*" {
        *out += "Vary: Origin\r\n";
    }
}

/// Answers a CORS preflight request with 204 No Content.
fn preflight(stream: &mut TcpStream, origin: &str, close: bool) -> io::Result<()> {
    let mut out = format!("HTTP/1.1 204 {}\r\n", reason(204));
    write_cors(&mut out, origin);
    out += "Access-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\n";
    out += "Access-Control-Allow-Headers: Content-Type, Authorization, x-api-key, anthropic-version\r\n";
    out += "Access-Control-Max-Age: 86400\r\nContent-Length: 0\r\n";
    if close {
        out += "Connection: close\r\n";
    }
    out += "\r\n";
    stream.write_all(out.as_bytes())
}

/// Writes a status line and headers. No length: chunked.
fn head(
    stream: &mut TcpStream,
    status: u16,
    content_type: &str,
    length: Option<usize>,
    close: bool,
    cors: Option<&str>,
) -> io::Result<()> {
    let mut out = format!("HTTP/1.1 {status} {}\r\n", reason(status));
    if status == 100 {
        out += "\r\n";
        return stream.write_all(out.as_bytes());
    }
    out += &format!("Content-Type: {content_type}\r\n");
    if let Some(origin) = cors {
        write_cors(&mut out, origin);
    }
    match length {
        Some(n) => out += &format!("Content-Length: {n}\r\n"),
        None => out += "Cache-Control: no-cache\r\nTransfer-Encoding: chunked\r\n",
    }
    if close {
        out += "Connection: close\r\n";
    }
    out += "\r\n";
    stream.write_all(out.as_bytes())
}

fn chunk(stream: &mut TcpStream, data: &[u8]) -> io::Result<()> {
    let mut out = format!("{:x}\r\n", data.len()).into_bytes();
    out.extend_from_slice(data);
    out.extend_from_slice(b"\r\n");
    stream.write_all(&out)
}

/// Writes the response. A failed write drops the event receiver.
fn answer(
    stream: &mut TcpStream,
    response: Response,
    close: bool,
    limits: &Limits,
    started: Option<Instant>,
) -> io::Result<()> {
    let events = match response.body {
        Body::Full {
            content_type,
            bytes,
        } => {
            head(
                stream,
                response.status,
                content_type,
                Some(bytes.len()),
                close,
                limits.cors.as_deref(),
            )?;
            stream.write_all(&bytes)?;
            if let Some(t) = started {
                observe_us(&TTFB, t.elapsed());
            }
            return Ok(());
        }
        Body::Events(events) => events,
        Body::Stream {
            content_type,
            chunks,
        } => {
            head(
                stream,
                response.status,
                content_type,
                None,
                close,
                limits.cors.as_deref(),
            )?;
            let mut ttfb = started;
            loop {
                match chunks.recv_timeout(DISCONNECT_POLL) {
                    Ok(bytes) => {
                        if !bytes.is_empty() {
                            chunk(stream, &bytes)?;
                            if let Some(t) = ttfb.take() {
                                observe_us(&TTFB, t.elapsed());
                            }
                        }
                    }
                    Err(RecvTimeoutError::Timeout) if peer_closed(stream) => {
                        return Err(ErrorKind::BrokenPipe.into());
                    }
                    Err(RecvTimeoutError::Timeout) => {}
                    Err(RecvTimeoutError::Disconnected) => return stream.write_all(b"0\r\n\r\n"),
                }
            }
        }
        Body::Upgrade { .. } => return Ok(()),
    };
    head(
        stream,
        response.status,
        "text/event-stream",
        None,
        close,
        limits.cors.as_deref(),
    )?;
    let mut ttfb = started;
    let mut next_keep = Instant::now() + limits.keep_alive;
    loop {
        let wait = next_keep
            .saturating_duration_since(Instant::now())
            .min(DISCONNECT_POLL);
        match events.recv_timeout(wait) {
            Ok(data) => {
                let frame = match data.starts_with("event: ") {
                    true => format!("{data}\n\n"),
                    false => format!("data: {data}\n\n"),
                };
                chunk(stream, frame.as_bytes())?;
                if let Some(t) = ttfb.take() {
                    observe_us(&TTFB, t.elapsed());
                }
                next_keep = Instant::now() + limits.keep_alive;
            }
            Err(RecvTimeoutError::Timeout) => {
                if peer_closed(stream) {
                    return Err(ErrorKind::BrokenPipe.into());
                }
                if Instant::now() >= next_keep {
                    chunk(stream, b": keep-alive\n\n")?;
                    next_keep = Instant::now() + limits.keep_alive;
                }
            }
            Err(RecvTimeoutError::Disconnected) => return stream.write_all(b"0\r\n\r\n"),
        }
    }
}
