//! Verifies `sm_121` CUDA lowering for Nano and Flash step graphs.

use tessera_graph::DimName::{Context, Rows, Seqs};
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Compute, Device, Pins, Platform, Recipe, Settings, lower};
use tessera_models::mistral5::{Config, Moe, stepper};

fn check_cuda_plan(cfg: &Config, want_gdp: usize, want_dsa: usize, want_moe: usize) {
    let g = stepper::<Moe>(cfg);
    let _ = tessera_graph::trim(&g, 0).expect("trim mistral5 stepper");
    let platform = Platform::preset("cuda", "sm_121").expect("sm_121 preset");
    let recipe = Recipe {
        pins: Pins::all(BF16_FORM),
        compute: Compute::Bf16,
        ..Recipe::default()
    };
    let dev = Device::guess(&Settings::default())
        .on(platform)
        .with(&recipe);
    for rows in [1u64, 32] {
        let sizes = [(Seqs, 1), (Rows, rows), (Context, 4096)];
        let plan = lower(&g, 0, &sizes, &dev).unwrap();
        let count = |name: &str| plan.steps.iter().filter(|s| s.rule == name).count();
        assert_eq!(count("cuda_delta_hh"), want_gdp, "rows={rows}");
        assert_eq!(count("conv_silu_rms_cuda"), want_gdp, "rows={rows}");
        assert_eq!(count("cuda_ssm_gate_norm"), want_gdp, "rows={rows}");
        assert_eq!(count("fast_indexer"), want_dsa, "rows={rows}");
        assert_eq!(count("fast_top_k"), want_dsa, "rows={rows}");
        assert!(count("fast_gqa256_attend") >= want_dsa, "rows={rows}");
        assert_eq!(count("cuda_route"), want_moe, "rows={rows}");
    }
}

#[test]
fn cuda_fast_paths() {
    check_cuda_plan(&Config::nano(1, 4096), 32, 8, 28);
    check_cuda_plan(&Config::flash(1, 4096), 40, 12, 36);
}
