//! Silero VAD v5 framing, lowering, and numerical reference tests.

use std::collections::HashMap;
use tessera_interp::{Tensor, run};
use tessera_lower::form::F32_FORM;
use tessera_lower::{Device, Pins, Recipe, Settings, lower};
use tessera_models_core::keys::{Keys, Offered};
use tessera_models_encoders::silero_vad::{
    CONTEXT_SAMPLES, Config, HIDDEN_SIZE, SAMPLE_RATE, STFT_FILTER, STFT_FRAMES, WINDOW_SAMPLES,
    frame_pcm, program,
};
use tessera_rules as _;
use tessera_testkit::{Noise, max_abs_diff, weights};
use tessera_trace::PathSeg;

fn conv1d_relu(
    x: &[f32],
    t_in: usize,
    c_in: usize,
    w: &[f32],
    b: &[f32],
    c_out: usize,
    stride: usize,
) -> (Vec<f32>, usize) {
    let t_out = t_in.div_ceil(stride);
    let mut out = vec![0.0f32; t_out * c_out];
    for o in 0..t_out {
        let center = o * stride;
        let mut patch = vec![0.0f32; 3 * c_in];
        for ki in 0..3 {
            let pos = center as isize + ki as isize - 1;
            if pos >= 0 && (pos as usize) < t_in {
                let src = &x[pos as usize * c_in..(pos as usize + 1) * c_in];
                patch[ki * c_in..(ki + 1) * c_in].copy_from_slice(src);
            }
        }
        for oc in 0..c_out {
            let mut acc = b[oc];
            let row = &w[oc * 3 * c_in..(oc + 1) * 3 * c_in];
            for (&a, &v) in row.iter().zip(&patch) {
                acc += a * v;
            }
            out[o * c_out + oc] = acc.max(0.0);
        }
    }
    (out, t_out)
}

#[test]
fn config_and_framing() {
    let json = concat!(
        r#"{"architectures":["SileroVad"],"model_type":"silero_vad","sample_rate":16000,"#,
        r#""window_size_samples":512,"context_size_samples":64,"stft_filter_length":256,"#,
        r#""stft_hop_length":128,"encoder_channels":[128,64,64,128],"encoder_kernel_size":3,"#,
        r#""hidden_size":128}"#
    );
    let offered = [Offered::parse("config.json", json).unwrap()];
    let mut keys = Keys::new(&offered);
    let cfg = Config::read(&mut keys);
    keys.finish().unwrap();
    assert_eq!(cfg, Config::release());
    assert_eq!(cfg.sample_rate, u64::from(SAMPLE_RATE));

    let ctx: Vec<f32> = (0..CONTEXT_SAMPLES).map(|i| i as f32).collect();
    let pcm: Vec<f32> = (0..WINDOW_SAMPLES)
        .map(|i| (CONTEXT_SAMPLES + i) as f32)
        .collect();
    let frames = frame_pcm(&cfg, &ctx, &pcm);
    assert_eq!(frames.len(), STFT_FRAMES * STFT_FILTER);
    assert_eq!(frames[0], 0.0);
    assert_eq!(frames[STFT_FILTER], 128.0);
    // Reflected tail mirrors index 574 down to 511.
    let last_frame = &frames[3 * STFT_FILTER..4 * STFT_FILTER];
    assert_eq!(last_frame[191], 575.0);
    assert_eq!(last_frame[192], 574.0);
    assert_eq!(last_frame[255], 511.0);
}

#[test]
fn invalid_stft_geometry() {
    let mut cfg = Config::release();
    cfg.stft_hop = 0;
    assert_eq!(cfg.stft_frames(), 0);
    assert!(frame_pcm(&cfg, &[0.0; CONTEXT_SAMPLES], &[0.0; WINDOW_SAMPLES]).is_empty());

    cfg = Config::release();
    cfg.stft_filter = cfg.context_samples * 2 + cfg.window_samples + 1;
    assert_eq!(cfg.stft_frames(), 0);
    assert!(frame_pcm(&cfg, &[0.0; CONTEXT_SAMPLES], &[0.0; WINDOW_SAMPLES]).is_empty());

    cfg = Config::release();
    assert!(frame_pcm(&cfg, &[], &[]).is_empty());
    cfg.context_samples = u64::MAX;
    assert_eq!(cfg.stft_frames(), 0);
}

#[test]
fn graph_matches_ref() {
    let cfg = Config::release();
    let g = program(&cfg);
    let recipe = Recipe {
        pins: Pins::default().activations(F32_FORM).kept(F32_FORM),
        ..Recipe::default()
    };
    let dev = Device::guess(&Settings::default()).with(&recipe);
    assert!(lower(&g, 0, &[], &dev).is_ok());

    let ws = weights(&g, &mut Noise(7));
    let by_name: HashMap<String, Vec<f32>> = g
        .weights
        .iter()
        .zip(&ws)
        .map(|(w, t)| (PathSeg::dotted(&w.path), t.floats().unwrap().to_vec()))
        .collect();

    // Verify all-zero silence produces finite output without NaN.
    let zero_out = run(
        &g,
        &ws,
        0,
        &[
            Tensor::f32(vec![STFT_FRAMES, STFT_FILTER], vec![0.0; 1024]),
            Tensor::f32(vec![1, HIDDEN_SIZE], vec![0.0; HIDDEN_SIZE]),
            Tensor::f32(vec![1, HIDDEN_SIZE], vec![0.0; HIDDEN_SIZE]),
        ],
    )
    .unwrap();
    let zp = zero_out[0].floats().unwrap()[0];
    assert!(zp.is_finite() && (0.0..=1.0).contains(&zp));

    // Compare graph against manual reference on non-zero input.
    let mut rng = Noise(19);
    let ctx: Vec<f32> = (0..CONTEXT_SAMPLES).map(|_| rng.draw() * 0.2).collect();
    let pcm: Vec<f32> = (0..WINDOW_SAMPLES).map(|_| rng.draw() * 0.2).collect();
    let frames = frame_pcm(&cfg, &ctx, &pcm);
    let h_in: Vec<f32> = (0..HIDDEN_SIZE).map(|_| rng.draw() * 0.1).collect();
    let c_in: Vec<f32> = (0..HIDDEN_SIZE).map(|_| rng.draw() * 0.1).collect();
    let out = run(
        &g,
        &ws,
        0,
        &[
            Tensor::f32(vec![STFT_FRAMES, STFT_FILTER], frames.clone()),
            Tensor::f32(vec![1, HIDDEN_SIZE], h_in.clone()),
            Tensor::f32(vec![1, HIDDEN_SIZE], c_in.clone()),
        ],
    )
    .unwrap();

    let stft_w = &by_name["stft"];
    let mut mag = vec![0.0f32; STFT_FRAMES * 129];
    for t in 0..STFT_FRAMES {
        let fr = &frames[t * STFT_FILTER..(t + 1) * STFT_FILTER];
        let mut raw = vec![0.0f32; 258];
        for r in 0..258 {
            raw[r] = stft_w[r * STFT_FILTER..(r + 1) * STFT_FILTER]
                .iter()
                .zip(fr)
                .fold(0.0, |acc, (a, b)| acc + a * b);
        }
        for f in 0..129 {
            mag[t * 129 + f] = (raw[f] * raw[f] + raw[129 + f] * raw[129 + f]).sqrt();
        }
    }
    let (h0, t0) = conv1d_relu(
        &mag,
        4,
        129,
        &by_name["enc0"],
        &by_name["enc0_bias"],
        128,
        1,
    );
    let (h1, t1) = conv1d_relu(&h0, t0, 128, &by_name["enc1"], &by_name["enc1_bias"], 64, 2);
    let (h2, t2) = conv1d_relu(&h1, t1, 64, &by_name["enc2"], &by_name["enc2_bias"], 64, 2);
    let (h3, _) = conv1d_relu(&h2, t2, 64, &by_name["enc3"], &by_name["enc3_bias"], 128, 1);

    let (ih, hh) = (&by_name["rnn_ih"], &by_name["rnn_hh"]);
    let (bi, bh) = (&by_name["rnn_bias_ih"], &by_name["rnn_bias_hh"]);
    let mut gates = vec![0.0f32; 4 * HIDDEN_SIZE];
    for r in 0..4 * HIDDEN_SIZE {
        let a: f32 = ih[r * 128..(r + 1) * 128]
            .iter()
            .zip(&h3)
            .map(|(u, v)| u * v)
            .sum();
        let b: f32 = hh[r * 128..(r + 1) * 128]
            .iter()
            .zip(&h_in)
            .map(|(u, v)| u * v)
            .sum();
        gates[r] = a + b + bi[r] + bh[r];
    }
    let sig = |x: f32| 1.0 / (1.0 + (-x).exp());
    let mut c_ref = vec![0.0f32; HIDDEN_SIZE];
    let mut h_ref = vec![0.0f32; HIDDEN_SIZE];
    for i in 0..HIDDEN_SIZE {
        let c = sig(gates[128 + i]) * c_in[i] + sig(gates[i]) * gates[256 + i].tanh();
        c_ref[i] = c;
        h_ref[i] = sig(gates[384 + i]) * c.tanh();
    }
    let logit = by_name["head"]
        .iter()
        .zip(&h_ref)
        .fold(by_name["head_bias"][0], |acc, (a, b)| acc + a * b.max(0.0));
    let p_ref = sig(logit);
    assert!((out[0].floats().unwrap()[0] - p_ref).abs() < 1e-5);
    assert!(max_abs_diff(out[1].floats().unwrap(), &h_ref) < 1e-5);
    assert!(max_abs_diff(out[2].floats().unwrap(), &c_ref) < 1e-5);
}
