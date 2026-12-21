//! The multi-row GDN conv walk against the unfused rules.
use tessera_attention as _;
use tessera_cuda_rocm_attention as _;
use tessera_cuda_rocm_qsa as _;
use tessera_gpukit::backend::Backend;
use tessera_interp::Tensor;
use tessera_kernels as _;
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Device, Pins, Settings, Weight};
use tessera_run::{Run, open};
use tessera_testkit::{Noise, max_abs_diff};
mod common;

/// Channels of q, k and v.
const WIDTHS: [usize; 3] = [2048, 2048, 4096];

/// Every output of `batches`, then a three-row verify keeping two.
fn outputs(
    settings: &Settings,
    walk_rows: Option<usize>,
    batches: &[&[(u32, u32)]],
) -> Vec<Vec<f32>> {
    let g = common::build_tri_io(2048, 2048, 4096, 128, false, false, false);
    let mut dev = Device::guess(settings).pinned(Pins::all(BF16_FORM));
    if let Some(n) = walk_rows {
        dev.knobs
            .parse(&format!("conv_silu_rms_cuda:walk_rows={n}"))
            .unwrap();
    }
    let plan = |rows, peek| common::tri_plan(&g, 6, rows, peek, &dev);
    let mut runner: Box<dyn Run> = open(plan(16, false), settings).unwrap();
    let mut rng = Noise(0x6D4C_0001);
    for (idx, w) in WIDTHS.into_iter().enumerate() {
        let vals: Vec<f32> = (0..w * 4).map(|_| rng.draw() * 0.5).collect();
        let packed = Weight::Packed(BF16_FORM, BF16_FORM.pack(&vals));
        runner.load_weight(idx as u32, &packed).unwrap();
    }
    let mut outs = Vec::new();
    for &batch in batches {
        runner.replan(&plan(batch.len(), false)).unwrap();
        let inp = common::tri_inputs(WIDTHS, batch, false, &mut rng);
        let vs: Vec<_> = inp.iter().map(Tensor::view).collect();
        for t in runner.run(&vs).unwrap() {
            outs.push(t.floats().unwrap().to_vec());
        }
    }
    runner.replan(&plan(3, true)).unwrap();
    let inp = common::tri_inputs(WIDTHS, &[(0, 9), (0, 10), (0, 11)], false, &mut rng);
    common::peek_commit(runner.as_mut(), &inp, 2);
    runner.replan(&plan(1, false)).unwrap();
    let inp = common::tri_inputs(WIDTHS, &[(0, 11)], false, &mut rng);
    let vs: Vec<_> = inp.iter().map(Tensor::view).collect();
    for t in runner.run(&vs).unwrap() {
        outs.push(t.floats().unwrap().to_vec());
    }
    outs
}

#[test]
fn walk_matches_unfused() {
    let Some(s) = common::live(Backend::Cuda) else {
        return;
    };
    // Decode batches, a short prefill in one slot, then decode.
    let batches: &[&[(u32, u32)]] = &[
        &[(0, 0), (1, 0)],
        &[(0, 1), (1, 1), (2, 0)],
        &[(0, 2), (0, 3), (0, 4), (1, 2)],
        &(0..9).map(|p| (3, p)).collect::<Vec<_>>(),
        &[(0, 5)],
        &[(3, 9)],
        &[(1, 3), (0, 6), (0, 7), (0, 8)],
    ];
    let fused = outputs(&s, None, batches);
    let unfused = outputs(&s, Some(2), batches);
    for (i, (f, u)) in fused.iter().zip(&unfused).enumerate() {
        let diff = max_abs_diff(f, u);
        let top = u.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        eprintln!("output {i}: max_abs={diff:e} max={top:e}");
        assert!(
            diff <= 4.0 * f32::EPSILON * top,
            "output {i}: diff={diff:e}"
        );
    }
}
