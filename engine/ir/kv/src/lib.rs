//! Pages of kept rows, shared between runs by refcount.

mod evict;
pub mod file_at;
mod flight;
mod lanes;
pub mod ple_io;
mod pool;
mod prefix;
pub mod read_pool;
mod reuse;
mod spec;
mod store;
mod tier;
mod tiering;
pub mod uring;
pub mod uring_pool;

pub use evict::{Evict, Oldest};
pub use flight::{Move, pair_runs};
pub use lanes::Lanes;
pub use pool::{Error, PageCopy, Pool, RunId, Stats, Tag};
pub use prefix::Prefixes;
pub use reuse::{Begin, Why, begin};
pub use spec::{Keep, KvConfig, StoreKind, TierSpec};
pub use store::{DiskKv, DiskMsg, PageStore, StoreStats, decode_msg, page_keys};
pub use tier::{RamStore, TieredStore, mem_available};
pub use tiering::{Aged, EVICT_COLD, EVICT_PINNED, Room, Spot, Tiering};

#[cfg(test)]
mod file_at_test;
#[cfg(test)]
mod flight_test;
#[cfg(test)]
mod lanes_test;
#[cfg(test)]
mod pool_test;
#[cfg(test)]
mod read_pool_test;
#[cfg(test)]
mod reuse_test;
#[cfg(test)]
mod store_test;
#[cfg(test)]
mod tiering_test;
#[cfg(test)]
mod uring_pool_test;
