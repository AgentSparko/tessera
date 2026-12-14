//! Stateful RFC 6455 XOR masking across chunked frame reads.

use std::hash::{BuildHasher, RandomState};

/// Four-byte WebSocket masking key with running byte offset.
#[derive(Clone, Copy, Default, Debug)]
pub(crate) struct Mask {
    pub(crate) key: [u8; 4],
    pub(crate) offset: u8,
    pub(crate) active: bool,
}

impl Mask {
    /// Std hasher key: unpredictable, not a CSPRNG.
    pub(crate) fn random() -> Self {
        let key = RandomState::new().hash_one(0u8).to_le_bytes();
        Self::new([key[0], key[1], key[2], key[3]])
    }

    pub(crate) fn new(key: [u8; 4]) -> Self {
        Self {
            key,
            offset: 0,
            active: true,
        }
    }

    pub(crate) fn apply_slice(&mut self, buf: &mut [u8]) {
        if !self.active {
            return;
        }
        let off = self.offset as usize;
        for (i, byte) in buf.iter_mut().enumerate() {
            *byte ^= self.key[(off + i) & 3];
        }
        self.offset = self.offset.wrapping_add(buf.len() as u8);
    }
}
