//! GPU lowering checks for the Clef-2 joint schema head.

use tessera_lower::form::named;
use tessera_lower::{Compute, Device, Pins, Platform, lower};
use tessera_models_encoders::clef_head::{Config, program};
use tessera_rules as _;
use tessera_trace::DimName;

#[test]
fn lowers_native_gpu_attention() {
    let g = program(&Config::clef2([16_384, 64, 512]));
    let pins = Pins::all(named("bf16").unwrap());
    let cases = [[768, 32, 4, 16], [2048, 128, 8, 32], [16_384, 512, 64, 256]];
    for [rows, spans, fields, opts] in cases {
        let sizes = [
            (DimName::Rows, rows),
            (DimName::named("Spans"), spans),
            (DimName::named("Fields"), fields),
            (DimName::named("Options"), opts),
        ];
        for (be, arch) in [
            ("rocm", "gfx1151"),
            ("cuda", "sm_121"),
            ("metal", "applegpu_g15s"),
        ] {
            let dev = Device::default()
                .on(Platform::preset(be, arch).unwrap())
                .with_compute(Compute::Bf16)
                .pinned(pins.clone());
            let plan = lower(&g, 0, &sizes, &dev).unwrap();
            assert!(
                !plan
                    .steps
                    .iter()
                    .any(|s| s.kernel.name() == "listed_attend"),
                "{be}/{arch} [{rows},{spans},{fields},{opts}] fell back to listed_attend"
            );
            let native = plan
                .steps
                .iter()
                .filter(|s| {
                    let n = s.kernel.name();
                    n.contains("flash_sunk") || n.contains("decode") || n.contains("attn_metal")
                })
                .count();
            assert!(
                native >= 10,
                "{be}/{arch} [{rows},{spans},{fields},{opts}] native attn steps={native}"
            );
        }
    }
}
