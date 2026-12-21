//! Sans-I/O RFC 6455 WebSocket framing, handshake, and TCP transport.

tessera_automod::dir!("src", private);

pub use client::connect;
pub use handshake::accept;
pub use socket::{Message, WebSocket, WsSender};
