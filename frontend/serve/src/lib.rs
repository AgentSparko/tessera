//! Loads tasks over ranks, then serves them on HTTP.

#[cfg(test)]
mod loading_test;
pub mod ranks;
#[cfg(test)]
mod ranks_test;
pub mod start;
#[cfg(test)]
mod start_test;
pub mod task;
#[cfg(test)]
mod vision_test;

pub(crate) use scattered_collect::declarative::{gather, scatter};
