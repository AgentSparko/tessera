//! Roundtrip, E8M0, warp GEMV, and launch contract tests.

use ling32_rans::{
    e8m0_decode, e8m0_encode, max_abs_diff_f32, max_ulp_diff_f32, rel_l2_diff_f32,
    DecodeLaunchSpec, EcMxInt8, GemvLaunchSpec, MxInt8, RansError, RansTileDesc, Rng, WeightDist,
    BLOCK_THREADS, DEFAULT_ROWS_PER_TILE, Q_PROB_SCALE, S_PROB_SCALE,
};
use std::mem::{align_of, offset_of, size_of};

#[test]
fn e8m0_all_patterns() {
    for e in 0u8..=255u8 {
        let got = e8m0_decode(e).to_bits();
        let want = match e {
            0 => 0x0040_0000u32,
            0xFF => 0x7fc0_0000u32,
            n => u32::from(n) << 23,
        };
        assert_eq!(got, want, "E8M0({e}) bits mismatch");
    }
    assert_eq!(e8m0_decode(0), 2.0f32.powi(-127));
    assert!(e8m0_decode(0xFF).is_nan());
    assert_eq!(e8m0_encode(0.0), 0);
    assert_eq!(e8m0_encode(-0.0), 0);
    assert_eq!(e8m0_encode(f32::NAN), 0xFF);
    assert_eq!(e8m0_encode(f32::INFINITY), 254);
    assert_eq!(e8m0_encode(1.0), 127);
    assert_eq!(e8m0_encode(1.5), 128);

    // Compressed MXINT8 exercising all 256 E8M0 byte patterns.
    let rows = 8usize;
    let cols = 1024usize;
    let mut q = vec![1i8; rows * cols];
    for (i, slot) in q.iter_mut().enumerate() {
        *slot = match i % 5 {
            0 => 1,
            1 => -1,
            2 => 0,
            3 => 127,
            _ => -127,
        };
    }
    q[0] = 1;
    q[255 * 32] = 1;
    let s: Vec<u8> = (0..256).map(|i| i as u8).collect();
    let orig = MxInt8 { rows, cols, q, s };

    let enc = EcMxInt8::encode(&orig, 4);
    let dec = enc.decode_checked().unwrap();
    assert_eq!(dec, orig);

    let dq_orig = orig.dequantize();
    let dq_dec = dec.dequantize();
    assert_eq!(dq_dec[0].to_bits(), 0x0040_0000); // S=0, Q=1 => 2^-127
    assert!(dq_dec[255 * 32].is_nan()); // S=255, Q=1 => NaN
    assert_eq!(dq_orig.len(), dq_dec.len());
    for (a, b) in dq_orig.iter().zip(&dq_dec) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
}

#[test]
fn warp_gemv_oracle() {
    let mx = MxInt8 {
        rows: 1,
        cols: 32,
        q: vec![1i8; 32],
        s: vec![127u8],
    };
    let mut x1 = vec![0.0f32; 32];
    x1[0] = 16_777_216.0;
    x1[1] = 1.0;
    x1[16] = -16_777_216.0;

    let y_serial = mx.gemv_serial_ref(&x1, 1);
    assert_eq!(y_serial[0], 0.0);

    // Warp lane FMA cancels lane 0 and lane 16 first.
    let enc = EcMxInt8::encode(&mx, 1);
    for m in [1usize, 3, 4] {
        let mut xm = Vec::with_capacity(m * 32);
        for _ in 0..m {
            xm.extend_from_slice(&x1);
        }
        let y_warp_ref = mx.gemv_warp_ref(&xm, m);
        let y_warp_enc = enc.gemv_warp_checked(&xm, m).unwrap();
        assert_eq!(max_ulp_diff_f32(&y_warp_enc, &y_warp_ref), 0);
        assert!(y_warp_enc.iter().all(|&v| v == 1.0));
    }
}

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
    assert_eq!(enc_z.decode_checked().unwrap(), zero);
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
    assert_eq!(enc.decode_checked().unwrap(), bi);
    assert!(enc.serialized_bits_per_elem() < 1.8);
}

#[test]
fn warp_roundtrip_tolerance() {
    let (rows, cols) = (64, 512);
    let mut rng = Rng::new(12345);
    let x: Vec<f32> = (0..4 * cols).map(|_| rng.normal() as f32).collect();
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
        let dec = enc.decode_checked().unwrap();
        assert_eq!((&dec.q, &dec.s), (&orig.q, &orig.s));
        for (a, b) in orig.dequantize().iter().zip(dec.dequantize()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        for m in [1usize, 3, 4] {
            let xm = &x[..m * cols];
            let y_warp_enc = enc.gemv_warp_checked(xm, m).unwrap();
            let y_warp_ref = orig.gemv_warp_ref(xm, m);
            let y_serial_ref = orig.gemv_serial_ref(xm, m);
            assert_eq!(max_ulp_diff_f32(&y_warp_enc, &y_warp_ref), 0);
            assert!(
                rel_l2_diff_f32(&y_warp_enc, &y_serial_ref) < 1e-6,
                "warp vs serial rel L2 diff too high"
            );
            assert!(
                max_abs_diff_f32(&y_warp_enc, &y_serial_ref) < 1e-5,
                "warp vs serial max abs diff too high"
            );
        }
    }
}

#[test]
fn launch_contract_checks() {
    assert_eq!(size_of::<RansTileDesc>(), 160);
    assert_eq!(align_of::<RansTileDesc>(), 16);
    assert_eq!(offset_of!(RansTileDesc, q_init), 32);

    let mx = MxInt8::quantize(&WeightDist::StudentT4.sample(32, 256, 55), 32, 256);
    let enc = EcMxInt8::encode(&mx, 8);
    let packed = enc.pack_device().unwrap();
    assert_eq!(packed.device_bytes(), enc.device_bytes());
    assert_eq!(packed.decode_checked().unwrap(), mx);

    let ok_decode = DecodeLaunchSpec {
        grid_dim: packed.grid_dim(),
        block_dim: [BLOCK_THREADS, 1, 1],
        q_lut_ptr: 0x1000,
        q_lut_bytes: (Q_PROB_SCALE as u64) * 4,
        s_lut_ptr: 0x10000,
        s_lut_bytes: (S_PROB_SCALE as u64) * 4,
        tiles_ptr: 0x20000,
        tiles_bytes: (packed.tiles.len() as u64) * 160,
        q_words_ptr: 0x30000,
        q_words_bytes: (packed.q_words.len() as u64) * 2,
        s_words_ptr: 0x40000,
        s_words_bytes: (packed.s_words.len() as u64) * 2,
        out_q_ptr: 0x50000,
        out_q_bytes: (32 * 256) as u64,
        out_s_ptr: 0x60000,
        out_s_bytes: (32 * 8) as u64,
    };
    assert_eq!(packed.validate_decode_launch(&ok_decode), Ok(()));

    // Reject 64-thread block (Astra R1 MAJOR #3 counterexample).
    let mut bad_block = ok_decode;
    bad_block.block_dim = [64, 1, 1];
    assert_eq!(
        packed.validate_decode_launch(&bad_block),
        Err(RansError::InvalidBlockDim)
    );

    // Reject unaligned 16-byte tile pointer.
    let mut bad_align = ok_decode;
    bad_align.tiles_ptr = 0x20008;
    assert_eq!(
        packed.validate_decode_launch(&bad_align),
        Err(RansError::UnalignedPointer("tiles"))
    );

    // Reject short output buffer.
    let mut bad_ext = ok_decode;
    bad_ext.out_q_bytes -= 1;
    assert_eq!(
        packed.validate_decode_launch(&bad_ext),
        Err(RansError::BufferTooSmall("out_q"))
    );

    // Reject unsupported M and bad GEMV extents.
    let ok_gemv = GemvLaunchSpec {
        grid_dim: packed.grid_dim(),
        block_dim: [BLOCK_THREADS, 1, 1],
        m_rows: 3,
        q_lut_ptr: 0x1000,
        q_lut_bytes: (Q_PROB_SCALE as u64) * 4,
        s_lut_ptr: 0x10000,
        s_lut_bytes: (S_PROB_SCALE as u64) * 4,
        tiles_ptr: 0x20000,
        tiles_bytes: (packed.tiles.len() as u64) * 160,
        q_words_ptr: 0x30000,
        q_words_bytes: (packed.q_words.len() as u64) * 2,
        s_words_ptr: 0x40000,
        s_words_bytes: (packed.s_words.len() as u64) * 2,
        x_ptr: 0x70000,
        x_bytes: (3 * 256 * 4) as u64,
        y_ptr: 0x80000,
        y_bytes: (3 * 32 * 4) as u64,
    };
    assert_eq!(packed.validate_gemv_launch(&ok_gemv), Ok(()));
    let mut bad_m = ok_gemv;
    bad_m.m_rows = 2;
    assert_eq!(
        packed.validate_gemv_launch(&bad_m),
        Err(RansError::UnsupportedM(2))
    );

    // Reject truncated stream span and corrupt tile partition.
    let mut bad_span = packed.clone();
    bad_span.tiles[0].q_word_len -= 1;
    assert_eq!(
        bad_span.decode_checked(),
        Err(RansError::StreamUnderflow("q_words underflow"))
    );

    let mut bad_oob = packed.clone();
    bad_oob.tiles[0].q_word_off = bad_oob.q_words.len() as u32 + 1;
    assert_eq!(
        bad_oob.validate_metadata(),
        Err(RansError::InvalidStreamSpan("q_word span exceeds q_words"))
    );

    let mut bad_part = packed.clone();
    bad_part.tiles[1].row_start += 1;
    assert_eq!(
        bad_part.validate_metadata(),
        Err(RansError::InvalidTilePartition(
            "tiles must be contiguous with row_count > 0"
        ))
    );

    // Reject aliased output buffers in decode and GEMV specs.
    let (mut ad1, mut ad2, mut ag) = (ok_decode, ok_decode, ok_gemv);
    ad1.out_s_ptr = ad1.out_q_ptr + 64;
    ad2.out_q_ptr = ad2.tiles_ptr;
    ag.y_ptr = ag.x_ptr;
    for res in [
        packed.validate_decode_launch(&ad1),
        packed.validate_decode_launch(&ad2),
        packed.validate_gemv_launch(&ag),
    ] {
        assert!(matches!(res, Err(RansError::AliasedBuffers(_))));
    }
}

#[test]
fn rejects_malformed_metadata() {
    let mx = MxInt8 {
        rows: 1,
        cols: 32,
        q: vec![0i8; 32],
        s: vec![127u8],
    };
    let base = EcMxInt8::encode(&mx, 1).pack_device().unwrap();
    let x = vec![1.0f32; 32];
    let chk_lut = |p: &ling32_rans::PackedDeviceEcMxInt8| {
        assert!(matches!(p.decode_checked(), Err(RansError::InvalidLut(_))));
        assert!(matches!(
            p.gemv_warp_checked(&x, 1),
            Err(RansError::InvalidLut(_))
        ));
    };

    let mut bad_s = base.clone();
    bad_s.tiles[0].s_init = u32::MAX;
    bad_s.s_lut = vec![0x00ff_f000; S_PROB_SCALE as usize];
    chk_lut(&bad_s);
    for entry in [1u32, 10u32 << 12] {
        let mut bad_q = base.clone();
        bad_q.q_lut[0] = entry;
        chk_lut(&bad_q);
    }
    let mut bad_init = base.clone();
    bad_init.tiles[0].s_init = 123;
    assert!(matches!(
        bad_init.decode_checked(),
        Err(RansError::InvalidInitialState(_))
    ));

    // Astra R3 counterexample: rows * cols > isize::MAX and 4 PiB OOM.
    let (mut huge, mut oom) = (base.clone(), base);
    (huge.rows, huge.cols) = (u32::MAX, u32::MAX - 31);
    huge.tiles[0].row_count = huge.rows;
    assert!(matches!(
        huge.decode_checked(),
        Err(RansError::OffsetOverflow(_))
    ));
    (oom.rows, oom.cols) = (1 << 26, 1 << 26);
    oom.tiles[0].row_count = oom.rows;
    assert!(matches!(
        oom.decode_checked(),
        Err(RansError::AllocationFailed(_))
    ));
}

#[test]
fn projected_bw_leptokurtic() {
    let (rows, cols, peak) = (1024, 4096, 273.0);
    let specs = [
        (WeightDist::Gaussian, 7.50, 300.0),
        (WeightDist::StudentT4, 7.20, 312.0),
        (WeightDist::Laplace, 7.15, 314.0),
        (WeightDist::StudentT3, 7.05, 318.0),
    ];
    for (idx, (dist, max_bpe, min_gbs)) in specs.into_iter().enumerate() {
        let mx = MxInt8::quantize(&dist.sample(rows, cols, 4242 + idx as u64), rows, cols);
        let enc = EcMxInt8::encode(&mx, DEFAULT_ROWS_PER_TILE);
        assert_eq!(enc.decode_checked().unwrap(), mx);
        assert!(
            enc.device_bits_per_elem() <= max_bpe,
            "{}: dev b/el {:.4} > {max_bpe}",
            dist.name(),
            enc.device_bits_per_elem()
        );
        assert!(
            enc.projected_effective_gbs(peak) >= min_gbs,
            "{}: proj GB/s {:.1} < {min_gbs}",
            dist.name(),
            enc.projected_effective_gbs(peak)
        );
    }
}
