//! GPU parity tests for trellis `EPI_COL_SCALE` gated residual.

use tessera_parity::check_col_scale;

#[test]
fn trellis_col_scale_parity() {
    check_col_scale(&[
        (8, 256, false, false),
        (8, 256, true, true),
        (128, 256, false, false),
        (128, 256, true, false),
        (64, 1024, true, true),
    ]);
}
