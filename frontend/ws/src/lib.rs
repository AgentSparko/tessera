//! Sans-I/O RFC 6455 WebSocket framing, handshake, and TCP transport.

mod client;
mod handshake;
mod header;
mod mask;
mod ringbuf;
mod socket;
mod utf8;
#[cfg(test)]
mod ws_test;

pub use client::connect;
pub use handshake::accept;
pub use socket::{Message, WebSocket, WsSender};
