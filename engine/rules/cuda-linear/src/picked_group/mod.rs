//! Shared expert grouper values for the CUDA picked matmul rules.

/// Threads of the grouper block.
pub const SORT_THREADS: usize = 256;
/// Static shared bytes of the grouper block.
pub const SORT_SMEM: usize = 2064 * 4;
/// Rows of one expert tile.
pub const GRP_BM: usize = 4;
/// Included text of the grouper for `device_module!` files.
pub const HEADER: (&str, &str) = (
    "picked_group/picked_group.cuh",
    include_str!("picked_group.cuh"),
);

/// Tile bound and meta word count of one grouping.
pub fn tile_layout(rows: usize, count: usize, bm: usize) -> Option<(usize, usize)> {
    let buckets = count.checked_add(1)?;
    let max_tiles = rows.min((rows / bm).checked_add(buckets)?);
    let core = 1usize
        .checked_add(max_tiles.checked_mul(3)?)?
        .checked_add(rows)?;
    let words = if buckets <= 1024 {
        core
    } else {
        core.checked_add(buckets.checked_mul(2)?)?
    };
    Some((max_tiles, words))
}
