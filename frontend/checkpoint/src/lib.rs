//! Reads weights from safetensors, GGUF and PyTorch files.

mod file;
#[cfg(test)]
mod file_test;
mod gguf;
#[cfg(test)]
mod gguf_test;
mod gguf_write;
pub mod hessian;
#[cfg(test)]
mod hessian_test;
mod marker;
mod offer;
#[cfg(test)]
mod offer_test;
mod pickle;
#[cfg(test)]
mod pickle_test;
mod quant;
mod st_write;
#[cfg(any(test, feature = "testing"))]
pub mod testing;
mod torch;
#[cfg(test)]
mod torch_test;
mod zip;

pub use file::{Error, File, ShardOverrides, Shards, is_fitq_release};
pub use gguf::{Gguf, GgufType, Meta};
pub use gguf_write::{GgufTensor, write_gguf};
pub use marker::{EXLR8_VOCAB, EXLR8_WHOLE, exlr8_index_file, is_exlr8_release};
pub use offer::{
    Offer, OfferOverlay, RawSpan, Slice, Stored, e4m3_lut, for_row_strips, narrow, words,
};
pub use quant::{overlay as quant_overlay, wrap as quant_wrap};
pub use st_write::{StTensor, write_to};
pub use tessera_frontend_registry::scatter;
pub use tessera_pagecache::trim_read_buffers;
pub use torch::Torch;

use std::path::Path;
use tessera_engine::Reads;

/// Extension or marker-checked formats run first.
pub const SPECIFIC: u8 = 0;
/// Fallback formats run when specific loaders decline.
pub(crate) const FALLBACK: u8 = 1;

/// Result of attempting to open a checkpoint with one loader.
pub type Opened = Option<Result<Box<dyn Offer>, Error>>;
/// Opens a checkpoint path if the loader recognizes it.
pub type OpenFn = fn(&Path, Option<&str>, Reads) -> Opened;

/// One checkpoint format that may open a path.
pub struct Loader {
    pub order: u8,
    pub open: OpenFn,
}

tessera_frontend_registry::adopt! {
    /// Every checkpoint format loader linked into this binary.
    pub static LOADERS: Ordered<Loader>, rank |l| l.order;
}

/// Registers a checkpoint format loader.
#[macro_export]
macro_rules! loader {
    ($order:expr, $open:expr $(,)?) => {
        const _: () = {
            $crate::scatter! {
                #[scatter($crate::LOADERS)]
                static LOADER: $crate::Loader = $crate::Loader {
                    order: $order,
                    open: $open,
                };
            }
        };
    };
}
/// Opens a checkpoint file or directory as an `Offer`.
pub fn open(path: &Path, manifest: Option<&str>) -> Result<Box<dyn Offer>, Error> {
    open_with(path, manifest, tessera_frontend_settings::current_reads())
}

/// As `open`, using `reads` for local safetensors reads.
pub fn open_with(
    path: &Path,
    manifest: Option<&str>,
    reads: Reads,
) -> Result<Box<dyn Offer>, Error> {
    let mut loaders: Vec<&'static Loader> = LOADERS.iter().collect();
    loaders.sort_by_key(|l| l.order);
    for loader in loaders {
        if let Some(res) = (loader.open)(path, manifest, reads) {
            return res;
        }
    }
    Err(Error::Format(format!(
        "unsupported checkpoint: {}",
        path.display()
    )))
}
