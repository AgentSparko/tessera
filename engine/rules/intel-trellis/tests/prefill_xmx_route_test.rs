//! XMX prefill route, pack and lowering checks.

use tessera_graph::Dim;
use tessera_graph::DimName::Rows;
use tessera_intel_trellis as _;
use tessera_intel_trellis::testutil as tu;
use tessera_linear as _;
use tessera_lower::form::F32_FORM;
use tessera_lower::form::{Pins, named};
use tessera_lower::{Device, explain, lower};
use tessera_testkit::graphs::{linear, picked_trellis};

macro_rules! harness_test {
    ($($name:ident),+ $(,)?) => {
        $(
            #[test]
            fn $name() {
                tu::$name();
            }
        )+
    };
}

harness_test!(
    prefill_build_fits,
    prefill_plain_mix_off,
    prefill_prep1_fits,
    prefill_rot_pack,
    prefill_source_mix,
    prefill_te4m3_guarded,
    prefill_te4m3_parity,
    route_build_fits,
    route_meta_serial,
    route_order_stable,
    route_source_parallel,
    unturned_scale_parity,
);

#[test]
fn route_launch_shape() {
    let g = picked_trellis([8, 4, 2048, 4096], true, true, 0);
    let dev = Device::default()
        .on(tu::b70(64 << 30))
        .pinned(Pins::default().pin("w", named("trellis_mix_pmcgx").expect("a form")));
    let plan = lower(&g, 0, &[(Rows, 512)], &dev).expect("a plan");
    tu::check_route_launch(&plan);
}

#[test]
fn dense_unturned_rows() {
    for (rows, want) in [(512u64, true), (200, false)] {
        let g = linear(&[Dim::bounded(Rows, 1024)], 4096, 1408);
        let form = named("trellis_k4_pmul1x").expect("a form");
        let dev = Device::default()
            .on(tu::b70(64 << 30))
            .pinned(Pins::all(form).activations(F32_FORM).outputs(F32_FORM));
        let plan = lower(&g, 0, &[(Rows, rows)], &dev).expect("a plan");
        tu::check_dense_unturned(&tu::names_of(&plan), rows, want);
    }
}

/// GLM-5.3-Flash TP4: 72 rank experts, top_k 8, both hidden/ffn orders.
const GLM_SHAPES: [[u64; 4]; 2] = [[72, 8, 4096, 2048], [72, 8, 2048, 4096]];

/// The plain and mix books, both families GLM ships.
const GLM_FORMS: [&str; 4] = [
    "trellis_k2",
    "trellis_k2_pmcgx",
    "trellis_mix",
    "trellis_mix_pmcgx",
];

/// One GLM picked matmul lowered at `m` tokens.
fn glm_plan(
    dims: [u64; 4],
    turned: bool,
    form: &'static str,
    post: u32,
    m: u64,
) -> tessera_lower::Plan {
    let g = picked_trellis(dims, turned, true, post);
    let dev = Device::default()
        .on(tu::b70(64 << 30))
        .pinned(Pins::default().pin("w", named(form).expect("a trellis form")));
    lower(&g, 0, &[(Rows, m)], &dev).expect("a plan")
}

#[test]
fn glm_prefill_xmx() {
    for dims in GLM_SHAPES {
        for form in GLM_FORMS {
            for post in [0u32, 1] {
                let plan = glm_plan(dims, false, form, post, 512);
                tu::check_glm_prefill(&plan, form, post);
                if post == 0 {
                    let dev = Device::default()
                        .on(tu::b70(64 << 30))
                        .pinned(Pins::default().pin("w", named(form).expect("a trellis form")));
                    let report = explain(
                        &picked_trellis(dims, false, true, post),
                        0,
                        &[(Rows, 512)],
                        &dev,
                    )
                    .expect("a report");
                    assert!(
                        !report.has_fallbacks(),
                        "{dims:?} {form}: {}",
                        report.format(10)
                    );
                }
            }
        }
    }
}

#[test]
fn pair_prefill_gate() {
    let g = picked_trellis([72, 8, 4096, 2048], false, true, 0);
    let form = named("trellis_mix_pmcgx").expect("a trellis form");
    let check = |rows: u64, knob: Option<&str>, want_pair: bool| {
        let mut dev = Device::default()
            .on(tu::b70(64 << 30))
            .pinned(Pins::default().pin("w", form));
        if let Some(k) = knob {
            dev.knobs.parse(k).expect("knob");
        }
        let plan = lower(&g, 0, &[(Rows, rows)], &dev).expect("a plan");
        let pre = plan
            .steps
            .iter()
            .find(|s| s.kernel.name() == "intel_ptr_pre")
            .expect("intel_ptr_pre");
        assert_eq!(pre.kernel.needs().group_bytes, 32768);
        assert_eq!(
            tu::intel_src(&pre.kernel.source()).contains("#define PRE_PAIR 1"),
            want_pair,
            "rows={rows} knob={knob:?}"
        );
    };
    check(64, None, true);
    check(32, None, false);
    check(64, Some("intel_picked_trellis_prefill:pair=0"), false);
}

#[test]
fn half_widths_refused() {
    for form in ["trellis_k1p5_pmul1x_f16", "trellis_k4p5_pmul1x_f16"] {
        let g = linear(&[Dim::bounded(Rows, 1024)], 4096, 1408);
        let pins = Pins::all(named(form).expect("a form"));
        let pins = pins.activations(F32_FORM).outputs(F32_FORM);
        let dev = Device::default().on(tu::b70(64 << 30)).pinned(pins);
        let plan = lower(&g, 0, &[(Rows, 512)], &dev).expect("a plan");
        tu::check_dense_unturned(&tu::names_of(&plan), 512, false);
    }
}
