//! Parity tests for fused CPU `pmul1x-f16` trellis A8 GEMM.

use tessera_cpu as _;

use tessera_codegen::form::named;
use tessera_graph::{Dim, DimName::Rows, F16};
use tessera_interp::Tensor;
use tessera_lower::{Device, Pick, Pins, Settings, form::Weight};
use tessera_testkit::{Noise, cosine_f32};

#[test]
fn cpu_trellis_a8_parity() {
    let cfg = Settings {
        backend: Pick::Cpu,
        ..tessera_run_device::testing::host()
    };
    let cases = [
        ("trellis_k4_pmul1x_f16_rot", 16usize, 0u32, true, 1u64),
        ("trellis_k4_pmul1x_f16_rot", 16, 2, true, 19),
        ("trellis_k4_pmul1x_f16", 16, 0, false, 7),
        ("trellis_k3_pmul1x_f16_rot", 12, 2, true, 5),
        ("trellis_k2_pmul1x_f16_rot", 8, 0, true, 9),
    ];
    for (i, (name, k4, side, rot, m)) in cases.into_iter().enumerate() {
        let mut s = 0x9E37_79B9_7F4A_7C15u64 ^ (100 + i as u64);
        let mut rng = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let mut packed: Vec<u8> = [256u32, 256, side, (1.0f32 / 256.0).to_bits()]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        packed.extend((0..2048 * k4).map(|_| rng() as u8));
        if rot {
            packed.extend((0..512).flat_map(|_| {
                F16::from(0.5 + (rng() & 0xFFFF) as f32 / 65535.0)
                    .0
                    .to_le_bytes()
            }));
        }
        let form = named(name).expect("form");
        let g = tessera_testkit::graphs::linear(&[Dim::bounded(Rows, 32)], 256, 256);
        let sizes = [(Rows, m)];
        let x =
            tessera_testkit::fill(&g, &g.entries[0].inputs[0].ty, &sizes, &mut Noise(41)).unwrap();
        let w_ref = [Tensor::f32(vec![256, 256], form.unpack_all(&packed))];
        let want = tessera_interp::run(&g, &w_ref, 0, std::slice::from_ref(&x)).unwrap();
        let dev = Device::guess(&cfg).pinned(Pins::all(form));
        assert_eq!(
            dev.stored_pins(&g, &sizes).form(&g.weights[0].path).name(),
            name
        );
        let plan = tessera_lower::lower(&g, 0, &sizes, &dev).unwrap();
        assert!(plan.steps.iter().any(|s| s.rule == "cpu_trellis_a8"));
        let w = Weight::Packed(form, packed);
        for mut r in [
            tessera_run::open(plan.clone(), &cfg).unwrap(),
            tessera_run_device::testing::lockstep(plan, &cfg).unwrap(),
        ] {
            r.load_weight(0, &w).unwrap();
            let got = r.run(&[x.view()]).unwrap().remove(0);
            assert!(cosine_f32(got.floats().unwrap(), want[0].floats().unwrap()) > 0.999);
        }
    }
}
