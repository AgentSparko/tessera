//! Metal trellis matmul kernels. Linking this crate registers them.

/// Picked trellis entries `tm_{kind}_{book}_t` for books 0 to 4.
macro_rules! book_row {
    ($k:literal) => {
        tessera_lower::names!(["tm_" $k "_"] "mcg_t" "mul1_t" "pmcgx_t" "pmul1xf16_t" "pmul1x_t")
    };
}

tessera_automod::dir!("src", private);

pub use trellis_metal::group_draft;
