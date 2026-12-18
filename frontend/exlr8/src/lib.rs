//! exlr8 v2 to v4 releases: trellis, block and fp8 matrices.

mod experts;
#[cfg(test)]
mod experts_test;
mod format;
#[cfg(test)]
mod gemma4_test;
mod overlay;
#[cfg(test)]
mod overlay_test;
mod pack;
#[cfg(test)]
mod pack_test;
mod release;
#[cfg(test)]
mod release_test;
mod shard;
#[cfg(test)]
mod shard_test;
#[cfg(test)]
mod testing;

pub use experts::Manifest;
pub use overlay::{HEADERS_DIR, is_headers, verify_sha256, vocab_file};
pub use pack::{open_width, open_with_vocab, overlay_dense};
pub use release::{Release, manifest_ple, open_manifest, open_manifest_vocab, open_with};
pub use tessera_checkpoint::is_exlr8_release as is_release;
pub use tessera_engine::trellis::rotated;
