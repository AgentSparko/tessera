use super::*;

fn tone() -> Vec<f32> {
    let sr = SAMPLE_RATE as usize;
    (0..sr)
        .map(|i| 0.5 * (2.0 * PI * 440.0 * i as f64 / sr as f64).sin() as f32)
        .collect()
}

#[test]
fn whisper_mel_tables() {
    let t = tables();
    let fsum: f64 = t.filters.iter().sum();
    assert!((fsum - 3.190_985_528_5).abs() < 1e-6, "filter sum {fsum}");
    assert!((t.window[0] - 0.0).abs() < 1e-12);
    assert!((t.window[200] - 1.0).abs() < 1e-12);
    assert!((t.window[399] - t.window[1]).abs() < 1e-12);

    let (mel, frames) = log_mel(&tone());
    assert_eq!(frames, 100);
    assert_eq!(mel.len(), N_MELS * frames);
    assert!(mel.iter().all(|v| v.is_finite()));
    let max = mel.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let min = mel.iter().copied().fold(f32::INFINITY, f32::min);
    assert!(max - min <= 2.0001, "dynamic range {}", max - min);
}

#[test]
fn packs_one_second() {
    let (mel, frames) = log_mel(&tone());
    let packed = pack_audio(&mel, frames, 50, 800, 1024, 512).unwrap();
    assert_eq!(packed.real_frames, 13);
    assert_eq!(packed.frames, 13);
    assert_eq!(packed.into_tensors().len(), 8);
}

#[test]
fn rejects_oversized_audio() {
    let (mel, frames) = log_mel(&tone());
    let err = pack_audio(&mel, frames, 50, 800, 1024, 1)
        .err()
        .expect("oversized audio must be rejected");
    assert!(err.to_string().contains("audio needs 13 frames"));
}
