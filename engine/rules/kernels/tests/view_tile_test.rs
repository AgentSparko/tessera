//! Tile selection for an unaligned slice.

use tessera_graph::Dim;
use tessera_graph::DimName::{Hidden, Rows};
use tessera_kernels as _;
use tessera_lower::{Device, lower};
use tessera_rule_cases::testing::rule_step;
use tessera_run_device::testing::host;
use tessera_testkit::graphs::floats;
use tessera_trace::{EntryKind, Model, Role};

#[test]
fn tile_launch_coverage() {
    let m = Model::new(vec![Dim::fixed(Rows, 3), Dim::fixed(Hidden, 262)]);
    let [x] = m.entry(EntryKind::Forward, [floats([Rows, Hidden])]);
    let g = m.finish([(Role::Logits, &x.slice(1, 1u64, 259u64))]);
    for (tile, min, entry, threads) in [
        (64, 32, "plan_strided_t2", 480),
        (128, 128, "plan_strided_t4", 288),
        (256, 32, "plan_strided_t8", 192),
        (96, 32, "plan_strided_t4", 288),
        (64, 512, "plan_strided", 777),
    ] {
        let mut dev = Device::guess(&host()).favoring("view");
        for (key, value) in [("contiguous_tile", tile), ("dispatch_min_inner", min)] {
            dev.knobs.parse(&format!("view:{key}={value}")).unwrap();
        }
        let p = lower(&g, 0, &[], &dev).unwrap();
        let step = rule_step(&p, "view", None);
        assert_eq!(step.kernel.source().entry(), entry);
        assert!(
            matches!(step.kernel.launches(step)[0].shape, tessera_lower::Shape::Line(n) if n == threads)
        );
    }
}
