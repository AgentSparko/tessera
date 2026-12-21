//! Reads weights from safetensors, GGUF and PyTorch files.

tessera_automod::dir!("src", private, skip = ["hessian", "offer", "testing"]);
pub mod hessian;
mod offer;
#[cfg(any(test, feature = "testing"))]
pub mod testing;

pub use file::{Error, File, ShardOverrides, Shards, is_fitq_release};
pub use gguf::{Gguf, GgufType, Meta};
pub use gguf_write::{GgufTensor, write_gguf};
pub use marker::{EXLR8_VOCAB, EXLR8_WHOLE, exlr8_index_file, is_exlr8_release};
pub use offer::{
    Offer, OfferOverlay, RawSpan, Slice, Stored, e4m3_lut, for_row_strips, narrow, words,
};
pub use quant::{overlay as quant_overlay, wrap as quant_wrap};
pub use st_write::{StTensor, write_to};
#[doc(hidden)]
pub use tessera_frontend_registry::register;
pub use tessera_pagecache::trim_read_buffers;
pub use torch::Torch;

use std::path::Path;
use tessera_engine::Reads;

/// Result of attempting to open a checkpoint with one loader.
pub type Opened = Option<Result<Box<dyn Offer>, Error>>;
/// Opens a checkpoint path if the loader recognizes it.
pub type OpenFn = fn(&Path, Option<&str>, Reads) -> Opened;

tessera_frontend_registry::registry! {
    /// Every checkpoint format loader linked into this binary, by rank.
    pub static LOADERS: Ordered<OpenFn>;
}

/// Registers a checkpoint format loader. Lower ranks run first.
#[macro_export]
macro_rules! loader {
    ($key:literal, $rank:expr, $open:expr $(,)?) => {
        $crate::register! {
            [$crate::LOADERS]: Ordered($rank)<$crate::OpenFn>,
            $key => $open
        }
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
    tessera_frontend_registry::ordered(&LOADERS, |open| open(path, manifest, reads))
        .map_err(|_| Error::Format(format!("unsupported checkpoint: {}", path.display())))?
}
