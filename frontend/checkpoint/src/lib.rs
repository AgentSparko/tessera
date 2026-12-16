//! Reads weights from safetensors, GGUF and PyTorch files.

mod disk;
#[cfg(test)]
mod disk_test;
pub mod exlr8;
#[cfg(test)]
mod exlr8_experts_test;
#[cfg(test)]
mod exlr8_fixture;
#[cfg(test)]
mod exlr8_test;
mod file;
#[cfg(test)]
mod file_test;
#[cfg(test)]
mod gemma4_test;
mod gguf;
#[cfg(test)]
mod gguf_test;
mod gguf_write;
pub mod hessian;
#[cfg(test)]
mod hessian_test;
mod offer;
#[cfg(test)]
mod offer_test;
mod pickle;
#[cfg(test)]
mod pickle_test;
mod quant;
mod st_write;
mod torch;
#[cfg(test)]
mod torch_test;
mod zip;

pub use disk::trim_read_buffers;
pub use file::{Error, File, Shards};
pub use gguf::{Gguf, GgufType, Meta};
pub use gguf_write::{GgufTensor, write_gguf};
pub use offer::{Floats, Offer, OfferOverlay, RawSpan, Slice, Stored};
pub(crate) use tessera_frontend_registry::scatter;
pub use torch::Torch;

use std::path::Path;
use tessera_engine::Reads;

/// Extension or marker-checked formats run first.
pub(crate) const SPECIFIC: u8 = 0;
/// Fallback formats run when specific loaders decline.
pub(crate) const FALLBACK: u8 = 1;

/// Result of attempting to open a checkpoint with one loader.
pub(crate) type Opened = Option<Result<Box<dyn Offer>, Error>>;
/// Opens a checkpoint path if the loader recognizes it.
pub(crate) type OpenFn = fn(&Path, Option<&str>, Reads) -> Opened;

/// One checkpoint format that may open a path.
pub(crate) struct Loader {
    pub order: u8,
    pub open: OpenFn,
}

tessera_frontend_registry::adopt! {
    /// Every checkpoint format loader linked into this binary.
    pub(crate) static LOADERS: Ordered<Loader>, rank |l| l.order;
}

/// Registers a checkpoint format loader.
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
pub(crate) use loader;

/// Opens a checkpoint file or directory as an `Offer`.
pub fn open(path: &Path, manifest: Option<&str>) -> Result<Box<dyn Offer>, Error> {
    open_with(path, manifest, tessera_frontend_settings::current_reads())
}

/// Opens weights, replacing an exlr8 vocabulary shard.
pub fn open_with_vocab(
    path: &Path,
    manifest: Option<&str>,
    vocab: Option<&Path>,
) -> Result<Box<dyn Offer>, Error> {
    let Some(vocab) = vocab else {
        return open(path, manifest);
    };
    if !exlr8::is_release(path) {
        return Err(Error::Format(format!(
            "{}: target vocab override ({}) requires an exlr8 target checkpoint",
            path.display(),
            vocab.display()
        )));
    }
    let reads = tessera_frontend_settings::current_reads();
    Ok(Box::new(exlr8::open_with_vocab(
        path,
        manifest,
        Some(vocab),
        reads,
    )?))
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
