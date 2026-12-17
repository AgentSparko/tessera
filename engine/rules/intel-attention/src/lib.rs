//! Intel Xe2 attention lowering rules.

mod qsa_intel;
mod qsa_keys;

#[cfg(any(test, feature = "testutil"))]
pub mod testutil;
