//! Pages of kept rows, shared between runs by refcount.

tessera_automod::dir!(
    "src",
    private,
    skip = ["file_at", "ple_io", "read_pool", "uring", "uring_pool"]
);
pub mod file_at;
pub mod ple_io;
pub mod read_pool;
pub mod uring;
pub mod uring_pool;

pub use evict::{Evict, Oldest};
pub use flight::{Move, pair_runs};
pub use lanes::{Lanes, LanesSnapshot};
pub use pool::{Error, PageCopy, Pool, RunId, Stats, Tag};
pub use prefix::Prefixes;
pub use reuse::{Begin, Why, begin};
pub use spec::{Keep, KvConfig, StoreKind, TierSpec};
pub use store::{DiskKv, DiskMsg, PageStore, StoreStats, decode_msg, page_keys};
pub use tier::{RamStore, TieredStore, mem_available};
pub use tiering::{Aged, EVICT_COLD, EVICT_PINNED, Room, Spot, Tiering};
