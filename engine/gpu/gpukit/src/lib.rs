//! GPU compute mechanism. Callers supply all kernel and cache policy.

mod error;
pub use ::tessera_platform::{
    heap,
    limits::Limits,
    platform::{self, LowerPlatform, Platform},
    pressure,
};
pub use error::{Error, is_oom_message};

pub mod attic;
#[cfg(test)]
mod attic_test;
pub mod backend;
#[cfg_attr(
    not(any(feature = "cuda", feature = "rocm", feature = "intel")),
    allow(dead_code)
)]
pub mod cache;
#[cfg(test)]
mod cache_test;
pub mod testing;

#[cfg(target_os = "macos")]
pub mod metal;
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
mod pending;
#[cfg(test)]
mod pending_test;

#[cfg(any(feature = "cuda", feature = "rocm"))]
mod api;
pub mod device;
mod dl;
#[cfg(any(feature = "cuda", feature = "rocm"))]
mod gate;
pub mod launch;
#[cfg_attr(
    not(all(target_os = "linux", any(feature = "cuda", feature = "rocm"))),
    allow(dead_code)
)]
mod numa;
#[cfg(test)]
mod numa_test;
#[cfg(any(feature = "cuda", feature = "rocm"))]
mod rtc;
#[cfg(any(feature = "cuda", feature = "rocm"))]
mod rtc_search;
#[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
mod rtc_search_test;

#[cfg(feature = "cuda")]
pub mod cuda;

#[cfg(feature = "rocm")]
pub mod rocm;

#[cfg(feature = "intel")]
pub mod intel;
