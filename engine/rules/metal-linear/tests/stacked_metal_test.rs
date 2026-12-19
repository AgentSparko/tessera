//! Stacked matmuls fuse their input and output views.

mod common;

use common::*;
use tessera_graph::DimName::Rows;
use tessera_kernels as _;
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Device, Pins, lower};
use tessera_metal_linear as _;
use tessera_run_device::testing::host;
use tessera_testkit::graphs::{Stacked, stacked};

#[test]
fn stacked_fuses_views() {
    let dev = Device::guess(&host())
        .on(m4_pro(true))
        .pinned(Pins::all(BF16_FORM));
    // Blocks, block rows, slice start and length, extra columns, rows.
    for (turned, [batches, block_rows, start, len, extra_k, rows]) in [
        (false, [4, 64, 16, 32, 0, 1]),
        (false, [3, 37, 5, 29, 11, 3]),
        (false, [3, 70, 2, 66, 0, 33]),
        (true, [8, 192, 0, 128, 64, 1]),
        (true, [4, 96, 16, 64, 32, 4]),
        (true, [4, 96, 3, 64, 32, 33]),
    ] {
        let spec = Stacked {
            batches,
            block_rows,
            width: 128,
            start,
            len,
            extra_k,
            turned,
            rows_first: true,
            out_rows_first: true,
            max_rows: 128,
        };
        let plan = lower(&stacked(&spec), 0, &[(Rows, rows)], &dev).unwrap();
        assert_eq!(plan.steps.len(), 1, "{spec:?}: {:?}", names(&plan));
    }
}
