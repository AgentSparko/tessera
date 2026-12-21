//! Runs a graph one op at a time.

tessera_automod::dir!("src", private);

pub use fold::fold;
pub use run::{Store, bind, run, run_kept, run_parts, run_ranks};
pub use tensor::Error;
pub use tessera_mem::Tensor;
