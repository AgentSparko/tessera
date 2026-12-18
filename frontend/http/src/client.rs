//! HTTP client agents that use graviola for HTTPS.

use std::fmt;
use std::io::{self, Read, Write};
use std::net::TcpStream;
use std::sync::{Arc, LazyLock};

use rustls::pki_types::ServerName;
use rustls::{ClientConfig, ClientConnection, RootCertStore, StreamOwned};

static CONFIG: LazyLock<Arc<ClientConfig>> = LazyLock::new(|| {
    let roots = RootCertStore {
        roots: webpki_roots::TLS_SERVER_ROOTS.to_vec(),
    };
    let config = ClientConfig::builder_with_provider(Arc::new(rustls_graviola::default_provider()))
        .with_safe_default_protocol_versions()
        .expect("graviola supports the default TLS versions")
        .with_root_certificates(roots)
        .with_no_client_auth();
    Arc::new(config)
});

/// Agent with default settings, for one-off requests.
pub static AGENT: LazyLock<ureq::Agent> = LazyLock::new(|| builder().build());

/// Bytes reserved for a range reply before it arrives.
const FIRST_ALLOC: u64 = 65_536;

/// Agent builder that connects HTTPS URLs with graviola.
pub fn builder() -> ureq::AgentBuilder {
    ureq::AgentBuilder::new().tls_connector(Arc::new(Tls))
}

fn ascii_u64(s: &str) -> Option<u64> {
    if s.is_empty() || !s.bytes().all(|c| c.is_ascii_digit()) {
        return None;
    }
    s.parse().ok()
}

/// Parses an HTTP 206 `Content-Range` header.
fn content_range(raw: &str) -> Option<(u64, u64, Option<u64>)> {
    let (unit, rest) = raw.trim().split_once(' ')?;
    if !unit.eq_ignore_ascii_case("bytes") {
        return None;
    }
    let (span, total_str) = rest.trim().split_once('/')?;
    let (lo, hi) = span.split_once('-')?;
    let (start, end) = (ascii_u64(lo)?, ascii_u64(hi)?);
    if start > end {
        return None;
    }
    let total = if total_str == "*" {
        None
    } else {
        let size = ascii_u64(total_str)?;
        if end >= size {
            return None;
        }
        Some(size)
    };
    Some((start, end, total))
}

/// A 206 reply's bytes and the file size it names.
pub struct Range {
    pub bytes: Vec<u8>,
    pub total: Option<u64>,
}

/// A failed range request.
pub enum RangeError {
    Io(io::Error),
    Net(String),
}

/// Bytes `start..start + len` of `url`, or `None` on 404.
pub fn get_range(
    url: &str,
    start: u64,
    len: u64,
    exact: bool,
) -> Result<Option<Range>, RangeError> {
    if len == 0 {
        return Ok(Some(Range {
            bytes: Vec::new(),
            total: None,
        }));
    }
    let net = |e: &dyn fmt::Display| RangeError::Net(format!("{url}: {e}"));
    let last = start
        .checked_add(len)
        .and_then(|end| end.checked_sub(1))
        .ok_or_else(|| net(&"byte range overflow"))?;
    let range = format!("bytes={start}-{last}");
    let resp = match AGENT.get(url).set("Range", &range).call() {
        Ok(resp) => resp,
        Err(ureq::Error::Status(404, _)) => return Ok(None),
        Err(e) => return Err(net(&e)),
    };
    if resp.status() != 206 {
        return Err(net(&format_args!("status {} for {range}", resp.status())));
    }
    let raw_cr = resp
        .header("Content-Range")
        .ok_or_else(|| net(&format_args!("missing Content-Range for {range}")))?;
    let (r_start, r_end, total) = content_range(raw_cr)
        .ok_or_else(|| net(&format_args!("invalid Content-Range {raw_cr}")))?;
    let want_end = match (exact, total) {
        (false, Some(size)) if size > start => last.min(size - 1),
        _ => last,
    };
    if r_start != start || r_end != want_end {
        return Err(net(&format_args!(
            "wrong Content-Range {raw_cr} for {range}"
        )));
    }
    let expected = want_end - start + 1;
    let cap = expected
        .checked_add(1)
        .ok_or_else(|| net(&"byte range overflow"))?;
    if let Some(cl) = resp.header("Content-Length") {
        let declared = ascii_u64(cl.trim())
            .ok_or_else(|| net(&format_args!("invalid Content-Length {cl}")))?;
        if declared != expected {
            return Err(net(&format_args!(
                "Content-Length {declared} != {expected} for {range}"
            )));
        }
    }
    let mut bytes = Vec::with_capacity(expected.min(FIRST_ALLOC) as usize);
    let read = resp.into_reader().take(cap).read_to_end(&mut bytes);
    read.map_err(RangeError::Io)?;
    if (bytes.len() as u64) < expected {
        return Err(net(&format_args!(
            "short byte range: {} of {expected} bytes",
            bytes.len()
        )));
    }
    if bytes.len() as u64 > expected {
        return Err(net(&format_args!(
            "oversized byte range: more than {expected} bytes"
        )));
    }
    Ok(Some(Range { bytes, total }))
}

/// The UTF-8 text at `url`, or `None` on 404.
pub fn get_text(url: &str) -> Result<Option<String>, String> {
    let resp = match AGENT.get(url).call() {
        Ok(resp) => resp,
        Err(ureq::Error::Status(404, _)) => return Ok(None),
        Err(e) => return Err(format!("{url}: {e}")),
    };
    resp.into_string()
        .map(Some)
        .map_err(|e| format!("{url}: {e}"))
}

/// Missing CPU features among those graviola needs.
#[cfg(target_arch = "x86_64")]
fn missing_features() -> Vec<&'static str> {
    macro_rules! needs {
        ($($feature:tt),*) => {
            [$((is_x86_feature_detected!($feature), $feature)),*]
        };
    }
    let needed = needs!("aes", "pclmulqdq", "bmi1", "adx", "avx", "avx2");
    needed.into_iter().filter(|f| !f.0).map(|f| f.1).collect()
}

/// Other CPUs meet graviola's needs.
#[cfg(not(target_arch = "x86_64"))]
fn missing_features() -> Vec<&'static str> {
    Vec::new()
}

/// The error for a CPU graviola cannot run on.
pub(crate) fn refusal(missing: &[&str]) -> Option<io::Error> {
    if missing.is_empty() {
        return None;
    }
    let lacks = missing.join(", ");
    Some(io::Error::new(
        io::ErrorKind::Unsupported,
        format!(
            "HTTPS needs CPU features this CPU lacks: {lacks}. Pass --model <dir> for a local model"
        ),
    ))
}

struct Tls;

impl ureq::TlsConnector for Tls {
    fn connect(
        &self,
        dns_name: &str,
        mut io: Box<dyn ureq::ReadWrite>,
    ) -> Result<Box<dyn ureq::ReadWrite>, ureq::Error> {
        if let Some(refused) = refusal(&missing_features()) {
            return Err(refused.into());
        }
        let host = dns_name
            .strip_prefix('[')
            .and_then(|h| h.strip_suffix(']'))
            .unwrap_or(dns_name);
        let name = ServerName::try_from(host.to_owned())
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
        let mut conn = ClientConnection::new(CONFIG.clone(), name).map_err(io::Error::other)?;
        conn.complete_io(&mut io)?;
        Ok(Box::new(Stream(StreamOwned::new(conn, io))))
    }
}

#[derive(Debug)]
struct Stream(StreamOwned<ClientConnection, Box<dyn ureq::ReadWrite>>);

impl Read for Stream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.0.read(buf)
    }
}

impl Write for Stream {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.0.write(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.0.flush()
    }
}

impl ureq::ReadWrite for Stream {
    fn socket(&self) -> Option<&TcpStream> {
        self.0.sock.socket()
    }
}
