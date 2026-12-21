//! Kernel text for every dialect, with its cost counted.

tessera_automod::dir!(
    "src",
    skip = ["count", "dialect", "intrinsic", "kept", "print", "tile"]
);
mod count;
mod dialect;
mod intrinsic;
pub mod kept;
mod print;
mod tile;

pub use dialect::{Dialect, hash};
pub use form::Load;
pub use numerics::{Precision, Terms, terms};
pub use tile::hip as hip_tiles;

/// Lanes the device tile layouts are written for.
pub const TILE_LANES: usize = 32;

/// Tile lanes for `backend` on a device with `lanes`.
pub fn tile_lanes(backend: tessera_mem::Backend, lanes: usize) -> usize {
    match backend {
        tessera_mem::Backend::Rocm if tile::HIP_LANES.contains(&lanes) => lanes,
        _ => TILE_LANES,
    }
}
