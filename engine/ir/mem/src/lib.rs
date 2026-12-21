//! Buffers in zones, typed views onto them, and storage forms.

#![allow(
    clippy::len_without_is_empty,
    reason = "the workspace dead code check removes unused is_empty"
)]

macro_rules! matrix_2d_load_ops {
    ($name:literal) => {
        fn count(&self, bytes: &[u8]) -> Option<usize> {
            let hdr = parse_header(bytes)?;
            let elems = hdr.rows.checked_mul(hdr.cols)?;
            valid_buffer(bytes, None, elems).then_some(elems)
        }

        fn fits(&self, elements: usize, bytes: &[u8]) -> bool {
            valid_buffer(bytes, None, elements)
        }

        fn fits_shape(&self, shape: &[usize], bytes: &[u8]) -> bool {
            let Some(elems) = shape.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d)) else {
                return false;
            };
            valid_buffer(bytes, Some(shape), elems)
        }

        fn pack(&self, data: &[f32]) -> Vec<u8> {
            if data.is_empty() {
                return pack_matrix(&[], 0, 0);
            }
            pack_matrix(data, 1, data.len())
        }

        fn pack_shape(&self, shape: &[usize], data: &[f32]) -> Vec<u8> {
            match *shape {
                [rows, cols] => pack_matrix(data, rows, cols),
                [len] => {
                    assert_eq!(data.len(), len, concat!($name, " element count mismatch"));
                    self.pack(data)
                }
                _ => panic!(
                    concat!($name, " requires a 2D [rows, cols] shape, got {:?}"),
                    shape
                ),
            }
        }
    };
}

pub(crate) use matrix_2d_load_ops;

mod backend;
pub mod block;
mod buffer;
tessera_automod::dir!(
    "src",
    skip = [
        "backend", "block", "buffer", "form", "layout", "tensor", "trellis", "view", "words"
    ]
);
pub mod form;
mod layout;
mod tensor;
pub mod trellis;
mod view;
mod words;

pub use backend::{Backend, ByBackend, Reads};
pub use buffer::{Backing, Buffer, Host};
pub use layout::Layout;
pub use tensor::Tensor;
pub use tessera_graph::DType;
pub use view::{View, ViewMut, copy};
pub use words::{Reader, Writer};

use std::fmt;

#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum Error {
    /// A view and its use disagree on type or size.
    #[error("mismatch: {0}")]
    Mismatch(String),
    /// The backend refused a copy.
    #[error("device: {0}")]
    Device(String),
}

pub(crate) fn mismatch<T>(what: impl fmt::Display) -> Result<T, Error> {
    Err(Error::Mismatch(what.to_string()))
}
