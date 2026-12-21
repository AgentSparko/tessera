//! A8 prefill against a host int8 reference, and its gate.

use tessera_graph::{Dim, DimName::Rows};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::{Backend, Compute, form::Weight, form::named};
use tessera_mem::trellis::INPUT_SIDE;
use tessera_metal_linear as _;
use tessera_metal_trellis_a8::entry;
use tessera_rule_cases::testing::{gpu_runs, int8::int8_turned, trellis::*, tuned};
use tessera_testkit::{Noise, graphs::turned};

/// Per-row k3, per-block k2p5 and per-row k4, each bit-exact.
#[test]
fn a8_turned_parity() {
    let Some(target) = gpu_runs(Backend::Metal) else {
        return;
    };
    let live = probe_platform(&target).unwrap();
    let (g, mut rng) = (turned(&[Dim::bounded(Rows, 256)]), Noise(0xA8A8));
    for (fname, span, m) in [("k3", 512, 70), ("k2p5", 128, 130), ("k4", 512, 200)] {
        let fname = format!("trellis_{fname}_pmul1x_f16");
        let load = named(&fname).unwrap();
        let a8 = |p: &_| entries(p, |_| true).contains(&entry(1 + u32::from(span < 512)));
        let scale = format!("trellis_metal:a8_scale={}", usize::from(span < 512));
        let knobs = [scale];
        // Tensor ops also run on chips the gate declines.
        let (mut plat, mut no_tx) = (live.clone(), live.clone());
        (plat.limits.tensor_ops, no_tx.limits.tensor_ops) = (true, false);
        let [on, gated, off] = [&plat, &live, &no_tx].map(|p| {
            let mut dev = tuned(&pinned(p, Compute::Bf16, &fname), &knobs)
                .without(load.suffixed("trellis_turned"));
            dev.pins.act_dtypes.dense = tessera_lower::form::ActDtype::Int8;
            dev
        });
        assert!(!a8(&low(&g, m as u64, &off)), "{fname}");
        assert_eq!(a8(&low(&g, m as u64, &gated)), live.limits.tensor_ops);
        let plan = low(&g, m as u64, &on);
        assert!(a8(&plan), "{fname}");
        let bytes = pack_form([1, 512, 128], &fname, None, INPUT_SIDE, &mut rng);
        let ts = [vec![512], vec![128], vec![m, 512]].map(|s| fill_f32(s, 1.0, &mut rng));
        let got = run_turned(plan, &target, Weight::Packed(load, bytes.clone()), &ts);
        let [suh, svh, x] = ts.map(|t| t.floats().unwrap().to_vec());
        let want = int8_turned(&x, [&suh, &load.unpack_all(&bytes), &svh], span);
        assert!(got == want, "{fname}");
    }
}
