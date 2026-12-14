//! MiniMax-H3 clips: the pipeline and its route.

mod archive;
mod http;
mod pipeline;

#[cfg(test)]
mod video_test;

pub use http::route;
pub use pipeline::open;
