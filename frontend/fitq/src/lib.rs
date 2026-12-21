//! FITQ 1.0 container reader and checkpoint offer.

mod container;
#[cfg(test)]
mod fitq_test;
mod offer;
mod ple;
#[cfg(any(test, feature = "testing"))]
pub mod testing;

pub use container::{FitqFile, is_release};
pub use offer::open;
pub use ple::{host_embed, ple_tables};
