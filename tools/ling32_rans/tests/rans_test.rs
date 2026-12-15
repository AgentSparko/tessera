//! Bit-exact roundtrip and compression tests for `ling32_rans`.

use ling32_rans::{EcMxInt8, MxInt8, Rng, WeightDist, DEFAULT_ROWS_PER_TILE};

#[test]
fn mxint8_zero_block() {
    let mut w = vec![0.0f32; 64];
    for i in 0..32 {
        w[32 + i] = ((i as f32) - 15.5) * 0.01;
    }
    let mx = MxInt8::quantize(&w, 2, 32);
    assert_eq!(mx.s[0], 0);
    assert!(mx.q[..32].iter().all(|&v| v == 0) && mx.s[1] > 0);
    let dq = mx.dequantize();
    assert!(dq[..32].iter().all(|&v| v == 0.0));
    assert!((0..32).all(|i| (dq[32 + i] - w[32 + i]).abs() < 2e-3));
}

#[test]
fn degenerate_tiles_roundtrip() {
    let zero = MxInt8 {
        rows: 17,
        cols: 128,
        q: vec![0; 17 * 128],
        s: vec![0; 68],
    };
    let enc_z = EcMxInt8::encode(&zero, 8);
    assert_eq!(enc_z.decode(), zero);
    assert!(enc_z.q_words.is_empty() && enc_z.s_words.is_empty());

    let mut rng = Rng::new(77);
    let (rows, cols) = (64, 512);
    let q: Vec<i8> = (0..rows * cols)
        .map(|_| match rng.next_u64() % 10 {
            0 => -127,
            1 => 127,
            _ => 0,
        })
        .collect();
    let s: Vec<u8> = (0..rows * cols / 32).map(|i| 115 + (i % 7) as u8).collect();
    let bi = MxInt8 { rows, cols, q, s };
    let enc = EcMxInt8::encode(&bi, 8);
    assert_eq!(enc.decode(), bi);
    assert!(
        enc.bits_per_elem() < 1.8,
        "b/el = {:.3}",
        enc.bits_per_elem()
    );
}

#[test]
fn zero_ulp_roundtrip() {
    let (rows, cols) = (64, 512);
    let mut rng = Rng::new(12345);
    let x: Vec<f32> = (0..3 * cols).map(|_| rng.normal() as f32).collect();
    let dists = [
        WeightDist::Gaussian,
        WeightDist::StudentT6,
        WeightDist::StudentT4,
        WeightDist::Laplace,
        WeightDist::StudentT3,
    ];
    for (idx, dist) in dists.into_iter().enumerate() {
        let orig = MxInt8::quantize(&dist.sample(rows, cols, 1000 + idx as u64), rows, cols);
        let enc = EcMxInt8::encode(&orig, DEFAULT_ROWS_PER_TILE);
        let dec = enc.decode();
        assert_eq!((&dec.q, &dec.s), (&orig.q, &orig.s));
        for (a, b) in orig.dequantize().iter().zip(dec.dequantize()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        for (a, b) in orig.gemv_ref(&x, 3).iter().zip(enc.gemv_f32(&x, 3)) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
}

#[test]
fn leptokurtic_beats_310gbs() {
    let (rows, cols, peak) = (512, 4096, 273.0);
    let specs = [
        (WeightDist::Gaussian, 7.50, 300.0),
        (WeightDist::StudentT4, 7.20, 312.0),
        (WeightDist::Laplace, 7.20, 313.0),
        (WeightDist::StudentT3, 7.10, 317.0),
    ];
    for (idx, (dist, max_bpe, min_gbs)) in specs.into_iter().enumerate() {
        let mx = MxInt8::quantize(&dist.sample(rows, cols, 4242 + idx as u64), rows, cols);
        let enc = EcMxInt8::encode(&mx, DEFAULT_ROWS_PER_TILE);
        assert_eq!(enc.decode(), mx);
        assert!(enc.bits_per_elem() <= max_bpe);
        assert!(enc.effective_gbs(peak) >= min_gbs);
    }
}
