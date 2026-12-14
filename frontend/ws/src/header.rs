//! RFC 6455 WebSocket frame header parser and encoder.

use crate::mask::Mask;
use std::io::{self, ErrorKind};
use std::num::NonZeroU16;
use std::ops::Index;

pub(crate) const MAX_HEADER_SIZE: usize = 16;

/// Tracks active multi-frame message fragmentation on a connection.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FragmentState {
    #[default]
    None,
    Text,
    Binary,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum RawOpcode {
    Continuation = 0,
    Text = 1,
    Binary = 2,
    Close = 8,
    Ping = 9,
    Pong = 10,
}

impl TryFrom<u8> for RawOpcode {
    type Error = ();

    fn try_from(value: u8) -> Result<Self, Self::Error> {
        match value {
            0 => Ok(Self::Continuation),
            1 => Ok(Self::Text),
            2 => Ok(Self::Binary),
            8 => Ok(Self::Close),
            9 => Ok(Self::Ping),
            10 => Ok(Self::Pong),
            _ => Err(()),
        }
    }
}

/// Decoded frame opcode and completion/close metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FrameType {
    ContText(bool),
    ContBinary(bool),
    Text(bool),
    Binary(bool),
    Close(Option<NonZeroU16>),
    Ping,
    Pong,
}

impl From<FrameType> for u8 {
    fn from(val: FrameType) -> Self {
        match val {
            FrameType::ContText(..) | FrameType::ContBinary(..) => 0,
            FrameType::Text(..) => 1,
            FrameType::Binary(..) => 2,
            FrameType::Close(..) => 8,
            FrameType::Ping => 9,
            FrameType::Pong => 10,
        }
    }
}

/// Whether `code` is a valid RFC 6455 close code.
pub(crate) fn valid_close_code(code: u16) -> bool {
    !(code < 1000 || (1004..=1006).contains(&code) || (1015..=2999).contains(&code) || code >= 5000)
}

/// Returns whether `buffer[..read]` holds a complete frame header.
pub(crate) fn is_header_complete(buffer: &impl Index<usize, Output = u8>, read: usize) -> bool {
    read >= 2 && read >= usize::from(header_length(buffer))
}

/// Computes the wire header byte length, including close status code.
pub(crate) fn header_length(buffer: &impl Index<usize, Output = u8>) -> u8 {
    let mut len = 2u8;
    let b1 = buffer[1];
    let plen = b1 & 0x7F;
    if plen == 126 {
        len += 2;
    } else if plen == 127 {
        len += 8;
    }
    if (b1 & 0x80) != 0 {
        len += 4;
    }
    if (buffer[0] & 0x0F) == 0x8 && (2..126).contains(&plen) {
        len += 2;
    }
    len
}

fn bad(msg: impl Into<String>) -> io::Error {
    io::Error::new(ErrorKind::InvalidData, msg.into())
}

/// Parses and validates one RFC 6455 frame header from `buf`.
pub(crate) fn parse_header(
    buf: &[u8],
    require_mask: bool,
    frag: &mut FragmentState,
) -> io::Result<(FrameType, usize, Mask)> {
    let Ok(op) = RawOpcode::try_from(buf[0] & 0x0F) else {
        return Err(bad(format!("unknown opcode {}", buf[0] & 0x0F)));
    };
    if (buf[0] & 0x70) != 0 {
        return Err(bad("reserved RSV bits are set"));
    }
    let fin = (buf[0] & 0x80) != 0;
    let masked = (buf[1] & 0x80) != 0;
    if require_mask != masked {
        return Err(bad("invalid frame mask flag"));
    }
    let raw_len = buf[1] & 0x7F;
    let (mut payload_len, mut off) = match raw_len {
        126 => {
            let n = usize::from(u16::from_be_bytes([buf[2], buf[3]]));
            if n < 126 {
                return Err(bad("non-minimal 16-bit frame length"));
            }
            (n, 4usize)
        }
        127 => {
            let raw = u64::from_be_bytes([
                buf[2], buf[3], buf[4], buf[5], buf[6], buf[7], buf[8], buf[9],
            ]);
            if (raw & (1u64 << 63)) != 0 {
                return Err(bad("64-bit payload length high bit set"));
            }
            if raw <= u64::from(u16::MAX) {
                return Err(bad("non-minimal 64-bit frame length"));
            }
            let n = usize::try_from(raw).map_err(|_| bad("frame length overflow"))?;
            (n, 10usize)
        }
        n => (usize::from(n), 2usize),
    };
    let mut mask = if masked {
        let m = Mask::new([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]);
        off += 4;
        m
    } else {
        Mask::default()
    };
    let is_ctrl = matches!(op, RawOpcode::Close | RawOpcode::Ping | RawOpcode::Pong);
    if is_ctrl {
        if !fin {
            return Err(bad("control frames must not be fragmented"));
        }
        if raw_len > 125 || payload_len > 125 {
            return Err(bad("control frame payload exceeds 125 bytes"));
        }
    }
    let frame_type = match op {
        RawOpcode::Continuation => match *frag {
            FragmentState::None => return Err(bad("unexpected continuation frame")),
            FragmentState::Text => {
                if fin {
                    *frag = FragmentState::None;
                }
                FrameType::ContText(fin)
            }
            FragmentState::Binary => {
                if fin {
                    *frag = FragmentState::None;
                }
                FrameType::ContBinary(fin)
            }
        },
        RawOpcode::Text => {
            if *frag != FragmentState::None {
                return Err(bad("nested text frame during fragmentation"));
            }
            if !fin {
                *frag = FragmentState::Text;
            }
            FrameType::Text(fin)
        }
        RawOpcode::Binary => {
            if *frag != FragmentState::None {
                return Err(bad("nested binary frame during fragmentation"));
            }
            if !fin {
                *frag = FragmentState::Binary;
            }
            FrameType::Binary(fin)
        }
        RawOpcode::Close => {
            if payload_len == 1 {
                return Err(bad("close frame payload length cannot be 1"));
            }
            let code = if payload_len >= 2 {
                if buf.len() < off + 2 {
                    return Err(bad("truncated close header"));
                }
                let mut pair = [buf[off], buf[off + 1]];
                mask.apply_slice(&mut pair);
                let code = u16::from_be_bytes(pair);
                if !valid_close_code(code) {
                    return Err(bad(format!("invalid close status code {code}")));
                }
                payload_len -= 2;
                NonZeroU16::new(code)
            } else {
                None
            };
            FrameType::Close(code)
        }
        RawOpcode::Ping => FrameType::Ping,
        RawOpcode::Pong => FrameType::Pong,
    };
    Ok((frame_type, payload_len, mask))
}

/// Encodes one RFC 6455 frame header into a stack buffer.
pub(crate) fn build_header(
    frame_type: FrameType,
    payload_len: usize,
    mask: &mut Mask,
) -> ([u8; MAX_HEADER_SIZE], usize) {
    let mut buf = [0u8; MAX_HEADER_SIZE];
    let fin = !matches!(
        frame_type,
        FrameType::Text(false)
            | FrameType::Binary(false)
            | FrameType::ContText(false)
            | FrameType::ContBinary(false)
    );
    buf[0] = u8::from(frame_type) | if fin { 0x80 } else { 0 };
    let wire_len = match frame_type {
        FrameType::Close(Some(_)) => payload_len + 2,
        _ => payload_len,
    };
    let mut len = 2usize;
    if wire_len < 126 {
        buf[1] = wire_len as u8;
    } else if wire_len <= u16::MAX as usize {
        buf[1] = 126;
        buf[2..4].copy_from_slice(&(wire_len as u16).to_be_bytes());
        len += 2;
    } else {
        buf[1] = 127;
        buf[2..10].copy_from_slice(&(wire_len as u64).to_be_bytes());
        len += 8;
    }
    if mask.active {
        buf[1] |= 0x80;
        buf[len..len + 4].copy_from_slice(&mask.key);
        len += 4;
    }
    if let FrameType::Close(Some(code)) = frame_type {
        let mut pair = u16::from(code).to_be_bytes();
        mask.apply_slice(&mut pair);
        buf[len..len + 2].copy_from_slice(&pair);
        len += 2;
    }
    (buf, len)
}
