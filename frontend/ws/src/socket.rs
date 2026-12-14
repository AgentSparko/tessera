//! Synchronous full-duplex WebSocket over `std::net::TcpStream`.

use crate::header::{
    FragmentState, FrameType, MAX_HEADER_SIZE, build_header, header_length, is_header_complete,
    parse_header,
};
use crate::mask::Mask;
use crate::ringbuf::RingBuf;
use crate::utf8::Utf8Validator;
use std::io::{self, ErrorKind, Read, Write};
use std::net::TcpStream;
use std::num::NonZeroU16;
use std::sync::{Arc, Mutex};
use std::time::Duration;

const RING_SIZE: usize = 4096;

/// One reassembled WebSocket message delivered to callers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Message {
    Text(String),
    Binary(Vec<u8>),
    Close(Option<(u16, String)>),
}

struct WriterState {
    stream: TcpStream,
    closed: bool,
    /// Client frames carry a mask.
    masked: bool,
}

impl WriterState {
    fn mask(&self) -> Mask {
        if self.masked {
            Mask::random()
        } else {
            Mask::default()
        }
    }

    fn write_frame(&mut self, head: &[u8], mut mask: Mask, payload: &[u8]) -> io::Result<()> {
        self.stream.write_all(head)?;
        if payload.is_empty() {
            return Ok(());
        }
        if !mask.active {
            return self.stream.write_all(payload);
        }
        let mut body = payload.to_vec();
        mask.apply_slice(&mut body);
        self.stream.write_all(&body)
    }
}

/// Cloneable thread-safe sender for outgoing WebSocket frames.
#[derive(Clone)]
pub struct WsSender {
    state: Arc<Mutex<WriterState>>,
}

impl WsSender {
    fn write_typed(&self, frame_type: FrameType, payload: &[u8]) -> io::Result<()> {
        let mut guard = self
            .state
            .lock()
            .map_err(|_| io::Error::other("ws writer poisoned"))?;
        let is_close = matches!(frame_type, FrameType::Close(..));
        if guard.closed && !is_close {
            return Err(ErrorKind::BrokenPipe.into());
        }
        let mut mask = guard.mask();
        let (head, hlen) = build_header(frame_type, payload.len(), &mut mask);
        guard.write_frame(&head[..hlen], mask, payload)?;
        guard.stream.flush()?;
        if is_close {
            guard.closed = true;
        }
        Ok(())
    }

    /// Unblocks a pending `recv` by shutting the socket.
    pub fn shutdown(&self) -> io::Result<()> {
        let guard = self
            .state
            .lock()
            .map_err(|_| io::Error::other("ws writer poisoned"))?;
        guard.stream.shutdown(std::net::Shutdown::Both)
    }

    pub fn send_text(&self, text: &str) -> io::Result<()> {
        self.write_typed(FrameType::Text(true), text.as_bytes())
    }

    pub fn close(&self, code: u16, reason: &str) -> io::Result<()> {
        let mut guard = self
            .state
            .lock()
            .map_err(|_| io::Error::other("ws writer poisoned"))?;
        if guard.closed {
            return Ok(());
        }
        guard.closed = true;
        let mut cut = reason.len().min(123);
        while cut > 0 && !reason.is_char_boundary(cut) {
            cut -= 1;
        }
        let mut mask = guard.mask();
        let ft = FrameType::Close(NonZeroU16::new(code));
        let (head, hlen) = build_header(ft, cut, &mut mask);
        guard.write_frame(&head[..hlen], mask, &reason.as_bytes()[..cut])?;
        guard.stream.flush()
    }
}

struct PendingFrame {
    ft: FrameType,
    mask: Mask,
    buf: Vec<u8>,
    filled: usize,
}

/// Blocking full-duplex RFC 6455 server WebSocket connection.
pub struct WebSocket {
    reader: TcpStream,
    writer: WsSender,
    ring: RingBuf<RING_SIZE>,
    frag: FragmentState,
    utf8: Utf8Validator,
    frag_buf: Vec<u8>,
    pending: Option<PendingFrame>,
    max_msg: usize,
    /// Servers need masked frames in. Clients need unmasked.
    require_mask: bool,
}

impl WebSocket {
    /// Creates a server WebSocket taking ownership of `stream`.
    pub fn server(stream: TcpStream, initial: Vec<u8>, max_msg: usize) -> io::Result<Self> {
        Self::new(stream, initial, max_msg, true)
    }

    /// Creates a client WebSocket on an upgraded stream.
    pub fn client(stream: TcpStream, initial: Vec<u8>, max_msg: usize) -> io::Result<Self> {
        Self::new(stream, initial, max_msg, false)
    }

    fn new(stream: TcpStream, initial: Vec<u8>, max_msg: usize, server: bool) -> io::Result<Self> {
        let clone = stream.try_clone()?;
        let writer = WsSender {
            state: Arc::new(Mutex::new(WriterState {
                stream: clone,
                closed: false,
                masked: !server,
            })),
        };
        Ok(Self {
            reader: stream,
            writer,
            ring: RingBuf::new(initial),
            frag: FragmentState::None,
            utf8: Utf8Validator::new(),
            frag_buf: Vec::new(),
            pending: None,
            max_msg,
            require_mask: server,
        })
    }

    pub fn sender(&self) -> WsSender {
        self.writer.clone()
    }

    pub fn set_read_timeout(&self, timeout: Option<Duration>) -> io::Result<()> {
        self.reader.set_read_timeout(timeout)
    }

    pub fn set_write_timeout(&self, timeout: Option<Duration>) -> io::Result<()> {
        let guard = self
            .writer
            .state
            .lock()
            .map_err(|_| io::Error::other("ws writer poisoned"))?;
        guard.stream.set_write_timeout(timeout)
    }

    pub fn close(&mut self, code: u16, reason: &str) -> io::Result<()> {
        self.writer.close(code, reason)
    }

    fn read_header(&mut self) -> io::Result<Option<(FrameType, usize, Mask)>> {
        while !is_header_complete(&self.ring, self.ring.len()) {
            let at_boundary = self.ring.is_empty();
            let n = self.ring.fill(&mut self.reader)?;
            if n == 0 {
                if at_boundary {
                    return Ok(None);
                }
                return Err(ErrorKind::UnexpectedEof.into());
            }
        }
        let hlen = usize::from(header_length(&self.ring));
        let mut raw = [0u8; MAX_HEADER_SIZE];
        let got = self.ring.take(&mut raw[..hlen]);
        debug_assert_eq!(got, hlen);
        match parse_header(&raw[..hlen], self.require_mask, &mut self.frag) {
            Ok(parsed) => Ok(Some(parsed)),
            Err(e) => {
                let _ = self.writer.close(1002, "protocol error");
                Err(e)
            }
        }
    }

    fn fill_pending(&mut self) -> io::Result<(FrameType, Vec<u8>)> {
        let p = self.pending.as_mut().expect("pending frame");
        while p.filled < p.buf.len() {
            let took = self.ring.take(&mut p.buf[p.filled..]);
            if took > 0 {
                p.filled += took;
                continue;
            }
            let n = loop {
                match self.reader.read(&mut p.buf[p.filled..]) {
                    Ok(n) => break n,
                    Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                    Err(e) => return Err(e),
                }
            };
            if n == 0 {
                return Err(ErrorKind::UnexpectedEof.into());
            }
            p.filled += n;
        }
        let mut done = self.pending.take().expect("pending frame");
        done.mask.apply_slice(&mut done.buf);
        Ok((done.ft, done.buf))
    }

    /// Receives the next complete message, answering pings automatically.
    pub fn recv(&mut self) -> io::Result<Option<Message>> {
        loop {
            if self.pending.is_none() {
                let Some((ft, len, mask)) = self.read_header()? else {
                    return Ok(None);
                };
                if len > self.max_msg {
                    let _ = self.writer.close(1009, "message too large");
                    return Err(io::Error::new(ErrorKind::InvalidData, "message too large"));
                }
                self.pending = Some(PendingFrame {
                    ft,
                    mask,
                    buf: vec![0u8; len],
                    filled: 0,
                });
            }
            let (ft, data) = self.fill_pending()?;
            match ft {
                FrameType::Ping => self.writer.write_typed(FrameType::Pong, &data)?,
                FrameType::Pong => {}
                FrameType::Close(code) => {
                    if Utf8Validator::new().accept(true, &data).is_err() {
                        let _ = self.writer.close(1007, "invalid close UTF-8");
                        return Err(io::Error::new(
                            ErrorKind::InvalidData,
                            "invalid close UTF-8",
                        ));
                    }
                    let reason = String::from_utf8(data).expect("validated UTF-8");
                    let reply = code.map_or(1000, u16::from);
                    let _ = self.writer.close(reply, "");
                    return Ok(Some(Message::Close(code.map(|c| (u16::from(c), reason)))));
                }
                FrameType::Text(fin) | FrameType::ContText(fin) => {
                    if self.utf8.accept(fin, &data).is_err() {
                        let _ = self.writer.close(1007, "invalid UTF-8");
                        return Err(io::Error::new(ErrorKind::InvalidData, "invalid UTF-8"));
                    }
                    if self.frag_buf.len().saturating_add(data.len()) > self.max_msg {
                        let _ = self.writer.close(1009, "message too large");
                        return Err(io::Error::new(ErrorKind::InvalidData, "message too large"));
                    }
                    self.frag_buf.extend_from_slice(&data);
                    if fin {
                        self.utf8 = Utf8Validator::new();
                        let bytes = std::mem::take(&mut self.frag_buf);
                        let text = String::from_utf8(bytes).expect("validated UTF-8");
                        return Ok(Some(Message::Text(text)));
                    }
                }
                FrameType::Binary(fin) | FrameType::ContBinary(fin) => {
                    if self.frag_buf.len().saturating_add(data.len()) > self.max_msg {
                        let _ = self.writer.close(1009, "message too large");
                        return Err(io::Error::new(ErrorKind::InvalidData, "message too large"));
                    }
                    self.frag_buf.extend_from_slice(&data);
                    if fin {
                        let bytes = std::mem::take(&mut self.frag_buf);
                        return Ok(Some(Message::Binary(bytes)));
                    }
                }
            }
        }
    }
}
