//! Roundtrip, E8M0, warp GEMV, and launch contract tests.

use ling32_rans::{
    e8m0_decode, e8m0_encode, max_abs_diff_f32, max_ulp_diff_f32, rel_l2_diff_f32,
    DecodeLaunchSpec, EcMxInt8, GemvLaunchSpec, MxInt8, PackedDeviceEcMxInt8, RansError as E,
    RansTileDesc, Rng, WeightDist as W, BLOCK_THREADS, DEFAULT_ROWS_PER_TILE, Q_PROB_SCALE,
    S_PROB_SCALE,
};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::mem::{align_of, offset_of, size_of};
use std::ptr::null_mut;

thread_local! { static ALLOC_CAP: Cell<usize> = const { Cell::new(usize::MAX) }; }
struct CapAlloc;
unsafe impl GlobalAlloc for CapAlloc {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        if l.size() > ALLOC_CAP.with(Cell::get) {
            null_mut()
        } else {
            unsafe { System.alloc(l) }
        }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
}
#[global_allocator]
static ALLOC: CapAlloc = CapAlloc;
struct CapGuard;
impl CapGuard {
    fn limit(b: usize) -> Self {
        ALLOC_CAP.with(|c| c.set(b));
        Self
    }
}
impl Drop for CapGuard {
    fn drop(&mut self) {
        ALLOC_CAP.with(|c| c.set(usize::MAX));
    }
}

macro_rules! err_is {
    ($r:expr, $p:pat) => {
        assert!(matches!($r, Err($p)));
    };
}
fn mk_mx(rows: usize, cols: usize, q: Vec<i8>, s: Vec<u8>) -> MxInt8 {
    MxInt8 { rows, cols, q, s }
}
fn bit_eq(a: &[f32], b: &[f32]) -> bool {
    a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

fn mock_specs(p: &PackedDeviceEcMxInt8) -> (DecodeLaunchSpec, GemvLaunchSpec) {
    let (qlb, slb) = ((Q_PROB_SCALE as u64) * 4, (S_PROB_SCALE as u64) * 4);
    let (tb, g, b) = (
        (p.tiles.len() as u64) * 160,
        p.grid_dim(),
        [BLOCK_THREADS, 1, 1],
    );
    let (qwb, swb) = ((p.q_words.len() as u64) * 2, (p.s_words.len() as u64) * 2);
    let (r, c) = (u64::from(p.rows), u64::from(p.cols));
    let dec = DecodeLaunchSpec {
        grid_dim: g,
        block_dim: b,
        q_lut_ptr: 0x1000,
        q_lut_bytes: qlb,
        s_lut_ptr: 0x10000,
        s_lut_bytes: slb,
        tiles_ptr: 0x20000,
        tiles_bytes: tb,
        q_words_ptr: 0x30000,
        q_words_bytes: qwb,
        s_words_ptr: 0x40000,
        s_words_bytes: swb,
        out_q_ptr: 0x50000,
        out_q_bytes: r * c,
        out_s_ptr: 0x60000,
        out_s_bytes: r * (c / 32),
    };
    let gemv = GemvLaunchSpec {
        grid_dim: g,
        block_dim: b,
        m_rows: 3,
        q_lut_ptr: 0x1000,
        q_lut_bytes: qlb,
        s_lut_ptr: 0x10000,
        s_lut_bytes: slb,
        tiles_ptr: 0x20000,
        tiles_bytes: tb,
        q_words_ptr: 0x30000,
        q_words_bytes: qwb,
        s_words_ptr: 0x40000,
        s_words_bytes: swb,
        x_ptr: 0x70000,
        x_bytes: 3 * c * 4,
        y_ptr: 0x80000,
        y_bytes: 3 * r * 4,
    };
    (dec, gemv)
}

#[test]
fn e8m0_all_patterns() {
    for e in 0u8..=255u8 {
        let want = match e {
            0 => 0x0040_0000u32,
            0xFF => 0x7fc0_0000u32,
            n => u32::from(n) << 23,
        };
        assert_eq!(e8m0_decode(e).to_bits(), want);
    }
    assert!(e8m0_decode(0) == 2.0f32.powi(-127) && e8m0_decode(0xFF).is_nan());
    let cs = [
        (0.0, 0),
        (-0.0, 0),
        (f32::NAN, 0xFF),
        (f32::INFINITY, 254),
        (1.0, 127),
        (1.5, 128),
    ];
    assert!(cs.into_iter().all(|(v, w)| e8m0_encode(v) == w));
    let pat = [1i8, -1, 0, 127, -127];
    let mut q: Vec<i8> = (0..8192).map(|i| pat[i % 5]).collect();
    (q[0], q[255 * 32]) = (1, 1);
    let orig = mk_mx(8, 1024, q, (0..256).map(|i| i as u8).collect());
    let dec = EcMxInt8::encode(&orig, 4).decode_checked().unwrap();
    let (dq_o, dq_d) = (orig.dequantize(), dec.dequantize());
    assert!(dec == orig && dq_d[0].to_bits() == 0x0040_0000 && dq_d[255 * 32].is_nan());
    assert!(bit_eq(&dq_o, &dq_d));
}

#[test]
fn warp_gemv_oracle() {
    let mx = mk_mx(1, 32, vec![1i8; 32], vec![127u8]);
    let mut x1 = vec![0.0f32; 32];
    (x1[0], x1[1], x1[16]) = (16_777_216.0, 1.0, -16_777_216.0);
    assert_eq!(mx.gemv_serial_ref(&x1, 1)[0], 0.0);
    let enc = EcMxInt8::encode(&mx, 1);
    for m in [1usize, 3, 4] {
        let xm: Vec<f32> = std::iter::repeat_n(&x1, m).flatten().copied().collect();
        let y_enc = enc.gemv_warp_checked(&xm, m).unwrap();
        assert_eq!(max_ulp_diff_f32(&y_enc, &mx.gemv_warp_ref(&xm, m)), 0);
        assert!(y_enc.iter().all(|&v| v == 1.0));
    }
}

#[test]
fn mxint8_zero_block() {
    let mut w = vec![0.0f32; 64];
    for i in 0..32 {
        w[32 + i] = ((i as f32) - 15.5) * 0.01;
    }
    let mx = MxInt8::quantize(&w, 2, 32);
    assert!(mx.s[0] == 0 && mx.q[..32].iter().all(|&v| v == 0) && mx.s[1] > 0);
    let dq = mx.dequantize();
    assert!(dq[..32].iter().all(|&v| v == 0.0));
    assert!((0..32).all(|i| (dq[32 + i] - w[32 + i]).abs() < 2e-3));
}

#[test]
fn degenerate_tiles_roundtrip() {
    let zero = mk_mx(17, 128, vec![0; 17 * 128], vec![0; 68]);
    let enc_z = EcMxInt8::encode(&zero, 8);
    assert!(
        enc_z.decode_checked().unwrap() == zero
            && enc_z.q_words.is_empty()
            && enc_z.s_words.is_empty()
    );
    let mut rng = Rng::new(77);
    let q = (0..64 * 512)
        .map(|_| match rng.next_u64() % 10 {
            0 => -127,
            1 => 127,
            _ => 0,
        })
        .collect();
    let bi = mk_mx(64, 512, q, (0..1024).map(|i| 115 + (i % 7) as u8).collect());
    let enc = EcMxInt8::encode(&bi, 8);
    assert!(enc.decode_checked().unwrap() == bi && enc.serialized_bits_per_elem() < 1.8);
}

#[test]
fn warp_roundtrip_tolerance() {
    let (rows, cols) = (64, 512);
    let mut rng = Rng::new(12345);
    let x: Vec<f32> = (0..4 * cols).map(|_| rng.normal() as f32).collect();
    for (i, d) in [
        W::Gaussian,
        W::StudentT6,
        W::StudentT4,
        W::Laplace,
        W::StudentT3,
    ]
    .into_iter()
    .enumerate()
    {
        let orig = MxInt8::quantize(&d.sample(rows, cols, 1000 + i as u64), rows, cols);
        let enc = EcMxInt8::encode(&orig, DEFAULT_ROWS_PER_TILE);
        let dec = enc.decode_checked().unwrap();
        assert!(dec == orig && bit_eq(&orig.dequantize(), &dec.dequantize()));
        for m in [1usize, 3, 4] {
            let xm = &x[..m * cols];
            let (ye, ys) = (
                enc.gemv_warp_checked(xm, m).unwrap(),
                orig.gemv_serial_ref(xm, m),
            );
            assert_eq!(max_ulp_diff_f32(&ye, &orig.gemv_warp_ref(xm, m)), 0);
            assert!(rel_l2_diff_f32(&ye, &ys) < 1e-6 && max_abs_diff_f32(&ye, &ys) < 1e-5);
        }
    }
}

#[test]
fn launch_contract_checks() {
    let abi = (
        size_of::<RansTileDesc>(),
        align_of::<RansTileDesc>(),
        offset_of!(RansTileDesc, q_init),
    );
    assert_eq!(abi, (160, 16, 32));
    let mx = MxInt8::quantize(&W::StudentT4.sample(32, 256, 55), 32, 256);
    let enc = EcMxInt8::encode(&mx, 8);
    let p = enc.pack_device().unwrap();
    assert_eq!(
        (p.device_bytes(), p.decode_checked().unwrap()),
        (enc.device_bytes(), mx)
    );
    let (ok_d, ok_g) = mock_specs(&p);
    let (vd, vg) = (
        |s: &DecodeLaunchSpec| p.validate_decode_launch(s),
        |s: &GemvLaunchSpec| p.validate_gemv_launch(s),
    );
    assert_eq!((vd(&ok_d), vg(&ok_g)), (Ok(()), Ok(())));

    let (mut b1, mut b2, mut b3, mut a1, mut a2) = (ok_d, ok_d, ok_d, ok_d, ok_d);
    (b1.block_dim, b2.tiles_ptr, b3.out_q_bytes) = ([64, 1, 1], 0x20008, ok_d.out_q_bytes - 1);
    (a1.out_s_ptr, a2.out_q_ptr) = (ok_d.out_q_ptr + 64, ok_d.tiles_ptr);
    assert_eq!(vd(&b1), Err(E::InvalidBlockDim));
    assert_eq!(vd(&b2), Err(E::UnalignedPointer("tiles")));
    assert_eq!(vd(&b3), Err(E::BufferTooSmall("out_q")));
    err_is!(vd(&a1), E::AliasedBuffers(_));
    err_is!(vd(&a2), E::AliasedBuffers(_));

    let (mut gm, mut ga) = (ok_g, ok_g);
    (gm.m_rows, ga.y_ptr) = (2, ok_g.x_ptr);
    assert_eq!(vg(&gm), Err(E::UnsupportedM(2)));
    err_is!(vg(&ga), E::AliasedBuffers(_));

    let (mut sp, mut ob, mut pt) = (p.clone(), p.clone(), p);
    (sp.tiles[0].q_word_len, ob.tiles[0].q_word_off) =
        (sp.tiles[0].q_word_len - 1, ob.q_words.len() as u32 + 1);
    pt.tiles[1].row_start += 1;
    err_is!(sp.decode_checked(), E::StreamUnderflow(_));
    err_is!(ob.validate_metadata(), E::InvalidStreamSpan(_));
    err_is!(pt.validate_metadata(), E::InvalidTilePartition(_));
}

#[test]
fn rejects_malformed_metadata() {
    let base = EcMxInt8::encode(&mk_mx(1, 32, vec![0; 32], vec![127]), 1)
        .pack_device()
        .unwrap();
    let x = vec![1.0f32; 32];
    let chk_lut = |p: &PackedDeviceEcMxInt8| {
        err_is!(p.decode_checked(), E::InvalidLut(_));
        err_is!(p.gemv_warp_checked(&x, 1), E::InvalidLut(_));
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
    err_is!(bad_init.decode_checked(), E::InvalidInitialState(_));

    // Astra R3 & R4: capacity overflow and portable injected OOM.
    let mut huge = base;
    (huge.rows, huge.cols) = (u32::MAX, u32::MAX - 31);
    huge.tiles[0].row_count = huge.rows;
    err_is!(huge.decode_checked(), E::OffsetOverflow(_));
    err_is!(huge.gemv_warp_checked(&[], 0), E::OffsetOverflow(_));

    let big = EcMxInt8::encode(&mk_mx(64, 64, vec![0; 4096], vec![127; 128]), 64)
        .pack_device()
        .unwrap();
    let x64 = vec![1.0f32; 64];
    let _cap = CapGuard::limit(128);
    err_is!(big.decode_checked(), E::AllocationFailed(_));
    err_is!(big.gemv_warp_checked(&x64, 1), E::AllocationFailed(_));
}

#[test]
fn projected_bw_leptokurtic() {
    let specs = [
        (W::Gaussian, 7.50, 300.0),
        (W::StudentT4, 7.20, 312.0),
        (W::Laplace, 7.15, 314.0),
        (W::StudentT3, 7.05, 318.0),
    ];
    for (idx, (dist, max_bpe, min_gbs)) in specs.into_iter().enumerate() {
        let mx = MxInt8::quantize(&dist.sample(1024, 4096, 4242 + idx as u64), 1024, 4096);
        let enc = EcMxInt8::encode(&mx, DEFAULT_ROWS_PER_TILE);
        assert!(enc.decode_checked().unwrap() == mx && enc.device_bits_per_elem() <= max_bpe);
        assert!(enc.projected_effective_gbs(273.0) >= min_gbs);
    }
}
