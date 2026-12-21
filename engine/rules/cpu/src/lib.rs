//! CPU kernels for matmuls, convs, softmax, and views.

use std::sync::OnceLock;

tessera_automod::dir!("src", private);

/// Host hardware thread count, queried once.
pub(crate) fn host_threads() -> usize {
    static THREADS: OnceLock<usize> = OnceLock::new();
    *THREADS.get_or_init(|| std::thread::available_parallelism().map_or(16, |n| n.get()))
}
